# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 FP8 blockscale (fp32 scale per 1x128 activation block and 128x128 weight block) MoE stages: one wave per
workgroup, no LDS.

Both stages are the GEMM of ``gemm_a8w8_blockscale_1wave.py`` on the sorted rows of ``moe_sorting``: a workgroup is one
wave over ``RT`` 16-row tiles of sorted rows (all of one expert) and ``NI`` 16-column tiles; lane (q, r) reads its own
row's bytes for A straight from global memory, so the gather by ``sorted_token_ids`` costs nothing but the lane's row
offset, and the expert's weight tile is read in the ``shuffle_weight(layout=(16, 16))`` layout. Each 128-K product
goes through ``C += P * (ScaleA * ScaleB)``.

Stage 1 (``stage=1``): A = the quantized activations ``[tokens, K]``, row = token of the sorted row; the workgroup
computes the gate and the up columns of its column tiles (W1 rows ``[0, inter)`` and ``[inter, 2 inter)``) and stores
``silu(gate) * up`` as bf16 to ``out[token, slot]`` (``[tokens, topk, inter]``). With ``doweight`` gate and up are
multiplied by the route weight first, with ``clamp`` the gate is bounded above and the up value on both sides by the
runtime limit (as ``ck::MoeSilu::Run``).

Stage 2 (``stage=2``): A = the quantized stage-1 output ``[tokens * topk, K]``, row = ``token * topk + slot``; the
workgroup's columns are W2 rows, and ``weight * C`` is added to ``out[token]`` (``[tokens, model_dim]`` bf16) with
atomic adds of bf16 pairs (rows of several experts land on one token).

A workgroup whose first sorted row is past ``num_valid_ids[0]`` or is a padding row does nothing; a padding row inside
a live workgroup reads zeros through the buffer bounds and its store is masked.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.act import silu_clamped_mul_batch, silu_mul_batch

# VGPRs held at once before the register allocator starts parking 8-VGPR operands
VGPR_BUDGET = 192
PD = 4  # MFMAs between a product and its four FMAs
LA_MAX = 8
TOKEN_MASK = 0xFFFFFF  # sorted_token_ids: token in the low 24 bits, top-k slot above


def default_lookahead(RT: int, NB: int) -> int:
    """Steps in flight ahead of the MFMAs for ``RT`` A operands and ``NB`` B operands per step."""
    groups = 2 if NB > 8 else 1
    slot = 8 * (RT + NB) + RT + groups
    free = VGPR_BUDGET - 4 * RT * NB - 5 * PD - 2 * (RT + NB) - 8
    return max(1, min(LA_MAX, free // slot - 1))


def kernel_name(stage, RT, NI, N, K, block_m, doweight, clamp, LA):
    flags = ("_dw" if doweight else "") + ("_clamp" if clamp else "")
    return f"moe{stage}_blockscale_1w_{16 * RT}x{16 * NI}_la{LA}_n{N}_k{K}_bm{block_m}{flags}"


def compile_moe_blockscale_1wave(
    *,
    stage: int,
    RT: int,
    NI: int,
    N: int,
    K: int,
    block_m: int,
    doweight: bool = False,
    clamp: bool = False,
    LA: int | None = None,
):
    """Launcher of one stage for the ``16 RT x 16 NI`` tile.

    ``N`` is the stage's output width (stage 1: inter_dim, the weight has ``2 N`` rows; stage 2: model_dim), ``K`` its
    input width, ``block_m`` the row padding of ``moe_sorting`` (a multiple of ``16 RT``). ``doweight``: the stage
    multiplies by the route weight. Grid = ``N / (16 NI) x ceil(sorted rows / (16 RT))`` one-wave workgroups.
    """
    if stage not in (1, 2):
        raise ValueError("moe blockscale 1-wave: stage is 1 or 2")
    if K % 128 or N % 128 or K <= 0 or N <= 0:
        raise ValueError("moe blockscale 1-wave: need K % 128 == 0 and N % 128 == 0")
    if NI not in (1, 2, 4, 8):
        raise ValueError("moe blockscale 1-wave: NI is 1, 2, 4 or 8")
    if block_m % (16 * RT):
        raise ValueError("moe blockscale 1-wave: block_m must be a multiple of 16 RT")
    if clamp and stage != 1:
        raise ValueError("moe blockscale 1-wave: only stage 1 clamps")
    HALVES = 2 if stage == 1 else 1  # stage 1: gate and up
    WN = HALVES * N  # weight rows of one expert
    if WN * K >= 2**31:
        raise ValueError(
            "moe blockscale 1-wave: one expert's weight must be below 2 GB"
        )
    NB = HALVES * NI  # B operands of a step
    if LA is None:
        LA = default_lookahead(RT, NB)
    SW = K // 128  # 128-K steps
    KB = SW
    TILES = RT * NB
    U = LA + 1  # slots of the ring
    NBG = N // (16 * NI)
    name = kernel_name(stage, RT, NI, N, K, block_m, doweight, clamp, LA)

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        i32_m: fx.Int32,  # tokens
        i32_topk: fx.Int32,
        i32_rows: fx.Int32,  # elements of sorted_token_ids
        i32_blocks: fx.Int32,  # elements of sorted_expert_ids
        f32_limit: fx.Float32,
        arg_a: fx.Int64,
        arg_sa: fx.Int64,
        arg_w: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
        arg_sid: fx.Int64,  # sorted_token_ids
        arg_seid: fx.Int64,  # sorted_expert_ids, one per block_m rows
        arg_nv: fx.Int64,  # num_valid_ids
        arg_wt: fx.Int64,  # sorted_weights
    ):
        lane = fx.thread_idx.x
        nb, mb = fx.block_idx.x, fx.block_idx.y
        l16, q16 = lane % 16, lane // 16
        row0 = mb * (16 * RT)

        sid_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sid, num_records_bytes=i32_rows * 4
        )
        nv_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_nv, num_records_bytes=4
        )
        seid_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_seid, num_records_bytes=i32_blocks * 4
        )

        def load_i32(rsrc, idx):
            return fx.Int32(
                buffer_ops.buffer_load(rsrc, idx, vec_width=1, dtype=fx.Int32)
            )

        def uniform(v):
            # FlyDSL has no typed broadcast: without v_readfirstlane_b32 a value loaded per lane is not wave-uniform
            # for LLVM, and a buffer resource built from it costs a waterfall loop around every load
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(v))))

        n_valid = uniform(load_i32(nv_rsrc, fx.Int32(0)))
        fused0 = uniform(load_i32(sid_rsrc, row0))
        tok0 = (row0 < n_valid).select(fused0 & TOKEN_MASK, i32_m)
        if tok0 < i32_m:
            expert = uniform(load_i32(seid_rsrc, row0 // block_m))
            w_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_w + fx.Int64(expert) * (WN * K), num_records_bytes=WN * K
            )
            sw_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_sw + fx.Int64(expert) * ((WN // 128) * KB * 4),
                num_records_bytes=(WN // 128) * KB * 4,
            )
            # rows of A: stage 1 reads [tokens, K], stage 2 [tokens * topk, K]
            a_rows = i32_m if const_expr(stage == 1) else i32_m * i32_topk
            a_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_a, num_records_bytes=a_rows * K
            )
            sa_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arg_sa, num_records_bytes=a_rows * (KB * 4)
            )

            rows = [row0 + rt * 16 + l16 for rt in range_constexpr(RT)]
            fused = [load_i32(sid_rsrc, rows[rt]) for rt in range_constexpr(RT)]
            # a row past the id buffer reads id 0 through the bound: it is not token 0
            valid = [
                (rows[rt] < n_valid)
                & (rows[rt] < i32_rows)
                & ((fused[rt] & TOKEN_MASK) < i32_m)
                for rt in range_constexpr(RT)
            ]
            tok = [fused[rt] & TOKEN_MASK for rt in range_constexpr(RT)]
            slot = [fused[rt] >> 24 for rt in range_constexpr(RT)]
            # the row of A; a padding row reads row `a_rows`, which is past the bound: zeros
            if const_expr(stage == 1):
                arow = [valid[rt].select(tok[rt], a_rows) for rt in range_constexpr(RT)]
            else:
                arow = [
                    valid[rt].select(tok[rt] * i32_topk + slot[rt], a_rows)
                    for rt in range_constexpr(RT)
                ]

            n16 = [nb * NI + ni for ni in range_constexpr(NI)]
            # 16-row tiles of the expert's weight: the column tiles, for stage 1 once in the gate and once in the up half
            w16 = [
                h * (N // 16) + n16[ni]
                for h in range_constexpr(HALVES)
                for ni in range_constexpr(NI)
            ]
            # dword offsets of a lane's 16 bytes in step 0
            w_dw = [w16[j] * (4 * K) + q16 * 64 + l16 * 4 for j in range_constexpr(NB)]
            a_dw = [arow[rt] * (K // 4) + q16 * 4 for rt in range_constexpr(RT)]
            sa_dw = [arow[rt] * KB for rt in range_constexpr(RT)]
            # the NI column tiles of a workgroup share one 128-column scale block (NI divides 8)
            sw_dw = [(w16[h * NI] // 8) * KB for h in range_constexpr(HALVES)]

            def load_pair(rsrc, dw, off, half):
                h0 = Vec(
                    buffer_ops.buffer_load(
                        rsrc, dw, vec_width=4, dtype=fx.Int32, soffset_bytes=off
                    )
                )
                h1 = Vec(
                    buffer_ops.buffer_load(
                        rsrc, dw, vec_width=4, dtype=fx.Int32, soffset_bytes=off + half
                    )
                )
                return Vec.from_elements(
                    [h0[i] for i in range(4)] + [h1[i] for i in range(4)], fx.Int32
                )

            def load_scale(rsrc, dw, off):
                return fx.Float32(
                    buffer_ops.buffer_load(
                        rsrc, dw, vec_width=1, dtype=fx.Float32, soffset_bytes=off
                    )
                )

            def load_step(s):
                """Operands and scales of step ``s`` (a trace-time int or an i32): NB B operands, RT A operands, RT
                A scales, HALVES B scales."""
                w = [
                    load_pair(w_rsrc, w_dw[j], s * 2048, 1024)
                    for j in range_constexpr(NB)
                ]
                a = [
                    load_pair(a_rsrc, a_dw[rt], s * 128, 64)
                    for rt in range_constexpr(RT)
                ]
                sa = [
                    load_scale(sa_rsrc, sa_dw[rt], s * 4) for rt in range_constexpr(RT)
                ]
                sw = [
                    load_scale(sw_rsrc, sw_dw[h], s * 4)
                    for h in range_constexpr(HALVES)
                ]
                return w + a + sa + sw

            SLOT = NB + 2 * RT + HALVES  # values of a slot

            def retire(acc, fifo):
                """C += P * scale for the oldest pending product."""
                p, sc, tgt = fifo.pop(0)
                pv, cv = Vec(p), Vec(acc[tgt])
                acc[tgt] = Vec.from_elements(
                    [fx.fma(pv[e], sc, cv[e]) for e in range(4)], fx.Float32
                )

            def compute_step(slot_vals, acc, fifo):
                w, a = slot_vals[:NB], slot_vals[NB : NB + RT]
                sa, sw = slot_vals[NB + RT : NB + 2 * RT], slot_vals[NB + 2 * RT :]
                for rt in range_constexpr(RT):
                    sc = [sa[rt] * sw[h] for h in range_constexpr(HALVES)]
                    # sched_barrier fences keep "four FMAs, one MFMA", as in gemm_a8w8_blockscale_1wave.py
                    rocdl.sched_barrier(0)
                    for j in range_constexpr(NB):
                        retire(acc, fifo)
                        rocdl.sched_barrier(0)
                        # scale operands 0: selects the unscaled v_mfma_f32_16x16x128_f8f6f4
                        p = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.vec(4, T.f32),
                            [
                                w[j],
                                a[rt],
                                Vec.filled(4, 0.0, fx.Float32),
                                0,
                                0,
                                0,
                                fx.Int32(0),
                                0,
                                fx.Int32(0),
                            ],
                        )
                        rocdl.sched_barrier(0)
                        fifo.append((p, sc[j // NI], rt * NB + j))

            # ---- state: accumulators, pending products (oldest first), a ring of U = LA + 1 slots ----
            acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TILES)]
            fifo = [
                (Vec.filled(4, 0.0, fx.Float32), fx.Float32(0.0), (i - PD) % TILES)
                for i in range_constexpr(PD)
            ]
            slots = [None] * U
            for s in range_constexpr(min(LA, SW)):
                slots[s] = load_step(s)

            def pack(acc, fifo, slots):
                flat = list(acc) + [f[0] for f in fifo] + [f[1] for f in fifo]
                for sl in slots[:LA]:
                    flat += sl
                return [fx.as_ir_value(v) for v in flat]

            def unpack(st):
                acc = [Vec(v) for v in st[:TILES]]
                fifo = [
                    (
                        Vec(st[TILES + i]),
                        fx.Float32(st[TILES + PD + i]),
                        (i - PD) % TILES,
                    )
                    for i in range_constexpr(PD)
                ]
                slots = []
                o = TILES + 2 * PD
                for _ in range_constexpr(LA):
                    vals = st[o : o + SLOT]
                    slots.append(
                        [Vec(v) for v in vals[: NB + RT]]
                        + [fx.Float32(v) for v in vals[NB + RT :]]
                    )
                    o += SLOT
                return acc, fifo, slots + [None]

            # runtime loop over whole rings while every refill is inside K
            LOOP = (SW - LA) // U
            if const_expr(LOOP < 2):
                LOOP = 0
            if const_expr(LOOP):
                init = [fx.as_ir_value(fx.Int32(0))] + pack(acc, fifo, slots)
                for _i, st in range(0, LOOP, 1, init=init):
                    base = fx.Int32(st[0])
                    acc, fifo, slots = unpack(st[1:])
                    for j in range_constexpr(U):
                        slots[(j + LA) % U] = load_step(base + (j + LA))
                        compute_step(slots[j], acc, fifo)
                    results = yield [fx.as_ir_value(base + U)] + pack(acc, fifo, slots)
                acc, fifo, slots = unpack(results[1:])
            for s in range_constexpr(LOOP * U, SW):
                if const_expr(s + LA < SW):
                    slots[(s + LA) % U] = load_step(s + LA)
                compute_step(slots[s % U], acc, fifo)
            for _ in range_constexpr(PD):
                retire(acc, fifo)

            # ---- epilogue: lane (q, r) holds C[row r, columns 4 q .. 4 q + 3] of each tile ----
            if const_expr(doweight):
                wt_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_wt, num_records_bytes=i32_rows * 4
                )
                weight = [
                    fx.Float32(
                        buffer_ops.buffer_load(
                            wt_rsrc, rows[rt], vec_width=1, dtype=fx.Float32
                        )
                    )
                    for rt in range_constexpr(RT)
                ]

            def to_bf16_pairs(v):
                return [
                    fx.Int32(rocdl.cvt_pk_bf16_f32(v[0], v[1])),
                    fx.Int32(rocdl.cvt_pk_bf16_f32(v[2], v[3])),
                ]

            if const_expr(stage == 1):
                out_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    arg_out, num_records_bytes=i32_m * i32_topk * (N * 2)
                )
                neg_limit = -f32_limit
                for rt in range_constexpr(RT):
                    orow = tok[rt] * i32_topk + slot[rt]
                    for ni in range_constexpr(NI):
                        gate = Vec(acc[rt * NB + ni])
                        up = Vec(acc[rt * NB + NI + ni])
                        gs = [gate[e] for e in range(4)]
                        us = [up[e] for e in range(4)]
                        if const_expr(doweight):
                            gs = [g * weight[rt] for g in gs]
                            us = [u * weight[rt] for u in us]
                        if const_expr(clamp):
                            v = silu_clamped_mul_batch(gs, us, neg_limit)
                        else:
                            v = silu_mul_batch(gs, us)
                        col = n16[ni] * 16 + q16 * 4
                        buffer_ops.buffer_store(
                            Vec.from_elements(to_bf16_pairs(v), fx.Int32),
                            out_rsrc,
                            (orow * N + col) * 2,
                            offset_is_bytes=True,
                            mask=valid[rt],
                        )
            else:
                pair_ptr = fx.PointerType.get(
                    fx.BFloat16.ir_type, fx.AddressSpace.Global, 4
                )
                for rt in range_constexpr(RT):
                    if valid[rt]:
                        row_addr = arg_out + fx.Int64(tok[rt]) * (N * 2)
                        for ni in range_constexpr(NI):
                            c = Vec(acc[rt * NB + ni])
                            v = [c[e] for e in range(4)]
                            if const_expr(doweight):
                                v = [x * weight[rt] for x in v]
                            col = n16[ni] * 16 + q16 * 4
                            addr = row_addr + fx.Int64(col) * 2
                            bf = [x.to(fx.BFloat16) for x in v]
                            for p in range_constexpr(2):
                                # the route outputs of a token come from several workgroups: atomic bf16 pair adds
                                fx.atomic_add(
                                    fx.inttoptr(pair_ptr, addr + p * 4),
                                    Vec.from_elements(
                                        [bf[2 * p], bf[2 * p + 1]], fx.BFloat16
                                    ),
                                    syncscope="agent",
                                )

    @flyc.jit
    def launch(
        arg_a: fx.Int64,
        arg_sa: fx.Int64,
        arg_w: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
        arg_sid: fx.Int64,
        arg_seid: fx.Int64,
        arg_nv: fx.Int64,
        arg_wt: fx.Int64,
        i32_m: fx.Int32,
        i32_topk: fx.Int32,
        i32_rows: fx.Int32,
        i32_blocks: fx.Int32,
        f32_limit: fx.Float32,
        n_mb: fx.Int32,
        stream: fx.Stream,
    ):
        value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
        kernel(
            i32_m,
            i32_topk,
            i32_rows,
            i32_blocks,
            f32_limit,
            arg_a,
            arg_sa,
            arg_w,
            arg_sw,
            arg_out,
            arg_sid,
            arg_seid,
            arg_nv,
            arg_wt,
            value_attrs=value_attrs,
        ).launch(grid=(NBG, fx.Int64(n_mb), 1), block=(64, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = {
        "opt_level": 2,
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 16,
        },
    }
    return launch
