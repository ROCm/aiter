# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 FP8 blockscale GEMM for small and medium M: one wave per workgroup, no LDS.

    C[m, n] = sum_kb ScaleA[m, kb] * ScaleB[n // 128, kb] * sum_{k in block kb} A[m, k] * B[n, k]

A workgroup is one wave over ``RT`` 16-row tiles and ``NI`` 16-column tiles. Neither operand is staged in LDS: lane
(q, r) of a wave reads 16 bytes of row r of its tile for K ``[16 q, +16)`` and for K ``[64 + 16 q, +16)`` of a 128-K
step straight from global memory, for A and for B, and the two reads are one 8-VGPR operand of
``v_mfma_f32_16x16x128_f8f6f4`` (both operands use the same K order inside a step, so the dot product is unchanged).
With ``aiter.shuffle_weight(B, layout=(16, 16))`` a B tile's 64-K block is one contiguous 1 KB read, with plain B it is
16 bytes of each of 16 rows. This is the decode technique of ``mxfp8_gemm_decode_splitk.py`` applied to fp32 block
scales: the scales cannot ride in the MFMA, so each 128-K product P goes through ``C += P * (ScaleA * ScaleB)`` as four
scalar FMAs, retired ``PD`` MFMAs later so that they run under the MFMAs that follow (as in
``gemm_a8w8_blockscale_8wave.py``).

The loads of ``LA`` steps are in flight ahead of the MFMAs, in a ring of ``LA + 1`` register slots. Long K runs as a
runtime loop over whole rings; the steps whose refill would pass K are emitted at trace time without it. Rows past M
read zeros through the buffer bound and their stores fall outside the output's bound; a column tile past N is masked
at the store.

ScaleA is read in the layout the caller holds: ``[M, K / 128]`` row-major with plain B, ``[K / 128, M]`` (the bytes
of the transposed scale) with preshuffled B. ScaleB is ``[ceil(N / 128), K / 128]``.

Row-major ScaleA costs one cache line per row for every load, as much as an operand load, and a row's scales of four
consecutive steps are 16 contiguous bytes: every tile reads them with one 4-dword load per row tile and 4 steps
(``SA4``), each step taking its element at trace time. The steps of a last group that would pass K keep the
per-step load (a 4-dword load past the end of the scale buffer reads zeros for the last row).
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import ceildiv

# Non-temporal B loads (a one-m-block GEMM reads every weight byte once)
W_CACHE_MOD = 2
# VGPRs held at once before the register allocator starts parking 8-VGPR operands (see qkv_chain_cooperative.py)
VGPR_BUDGET = 192
PD = 4  # MFMAs between a product and its four FMAs (the 8-wave kernel's distance: no hazard nops)
LA_MAX = 8
VMCNT_MAX = 63  # the vmcnt field of s_waitcnt is 6 bits


def scale_groups(NI: int) -> int:
    """ScaleB values a workgroup needs per step: its column tiles share one 128-column block when NI divides 8."""
    return 1 if 8 % NI == 0 else NI


def slot_vgprs(RT: int, NI: int) -> int:
    """VGPRs of one step's operands and scales."""
    return 8 * (RT + NI) + RT + scale_groups(NI)


def default_lookahead(RT: int, NI: int) -> int:
    """Steps in flight ahead of the MFMAs: as many as fit next to the accumulators, the pending products, the step in
    use and the per-tile offset vectors."""
    free = VGPR_BUDGET - 4 * RT * NI - 5 * PD - 2 * (RT + NI) - 4
    return max(1, min(LA_MAX, free // slot_vgprs(RT, NI) - 1))


def loads_in_flight(RT: int, NI: int, K: int, preshuffle_b: bool, LA: int) -> int:
    """Most buffer loads outstanding at once: step ``s + LA`` is issued before the wait for step ``s``, so the loads
    of ``LA + 1`` consecutive steps. A step is two loads per operand and one per ScaleB group, plus its ScaleA: one
    load per row tile on every step (preshuffled B, or a last 4-step group that would pass K), else on the first
    step of each 4-step group. ``s_waitcnt`` counts at most ``VMCNT_MAX`` of them."""
    SW = K // 128
    per_step = []
    for t in range(SW):
        whole_group = not preshuffle_b and t - t % 4 + 4 <= SW
        scale_a = RT if not whole_group or t % 4 == 0 else 0
        per_step.append(2 * (RT + NI) + scale_groups(NI) + scale_a)
    return max(sum(per_step[s : s + LA + 1]) for s in range(SW))


def kernel_name(RT, NI, LA, N, K, preshuffle_b, out_bf16, w_nt=False):
    tile = f"1w_{16 * RT}x{16 * NI}_la{LA}_n{N}_k{K}"
    scale = f"ps{int(preshuffle_b)}_sa{'km' if preshuffle_b else 'mk'}"
    out = "bf16" if out_bf16 else "f16"
    return f"gemm_a8w8_blockscale_{tile}_{scale}_{out}" + ("_nt" if w_nt else "")


def compile_gemm_fp8_1wave(
    *,
    RT: int,
    NI: int,
    N: int,
    K: int,
    preshuffle_b: bool,
    out_bf16: bool = True,
    w_nt: bool = False,
    LA: int | None = None,
):
    """Launcher of the ``16 RT x 16 NI`` tile for one (N, K). Grid = ``ceil(N / (16 NI)) x ceil(M / (16 RT))``
    one-wave workgroups; the launch takes device addresses (a tensor argument ends the kernarg preload).
    """
    if K % 128 or K <= 0:
        raise ValueError("blockscale 1-wave: need K % 128 == 0")
    if N % (16 if preshuffle_b else 4) or N <= 0:
        raise ValueError(
            "blockscale 1-wave: need N % 16 == 0 (preshuffled B) or N % 4 == 0"
        )
    if N * K >= 2**31:
        raise ValueError("blockscale 1-wave: need N * K < 2**31")
    if LA is None:
        LA = default_lookahead(RT, NI)
    SW = K // 128  # 128-K steps
    KB = SW
    SG = scale_groups(NI)
    TILES = RT * NI
    U = LA + 1  # slots of the ring
    SA4 = not preshuffle_b
    NBG = ceildiv(N, 16 * NI)
    n_tail = N % (16 * NI) != 0
    # B: bytes between two steps, and between the two 64-K halves of a step
    w_step, w_half = (2048, 1024) if preshuffle_b else (128, 64)
    w_kw = {"cache_modifier": W_CACHE_MOD} if w_nt else {}
    name = kernel_name(RT, NI, LA, N, K, preshuffle_b, out_bf16, w_nt)

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_sa: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
    ):
        lane = fx.thread_idx.x
        nb, mb = fx.block_idx.x, fx.block_idx.y
        l16, q16 = lane % 16, lane // 16

        a_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_a, num_records_bytes=i32_m * K
        )
        w_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_w, num_records_bytes=N * K
        )
        sa_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sa, num_records_bytes=i32_m * (KB * 4)
        )
        sw_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_sw, num_records_bytes=ceildiv(N, 128) * KB * 4
        )
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=i32_m * (N * 2)
        )

        n16 = [nb * NI + ni for ni in range_constexpr(NI)]
        rows = [(mb * RT + rt) * 16 + l16 for rt in range_constexpr(RT)]
        # dword offsets of a lane's 16 bytes in step 0
        if const_expr(preshuffle_b):
            w_dw = [
                n16[ni] * (4 * K) + q16 * 64 + l16 * 4 for ni in range_constexpr(NI)
            ]
        else:
            w_dw = [
                (n16[ni] * 16 + l16) * (K // 4) + q16 * 4 for ni in range_constexpr(NI)
            ]
        a_dw = [rows[rt] * (K // 4) + q16 * 4 for rt in range_constexpr(RT)]
        if const_expr(preshuffle_b):
            # [KB, M]: a row past M would read the next step's scales, and past the buffer in the last step (the
            # step offset rides in soffset, outside the bound check), so it reads row M - 1 (its product is zero)
            sa_dw = [
                (rows[rt] < i32_m).select(rows[rt], i32_m - 1)
                for rt in range_constexpr(RT)
            ]
            # bytes between two steps: one [M] row of the [KB, M] scale
            sa_step = i32_m * 4
        else:
            sa_dw = [rows[rt] * KB for rt in range_constexpr(RT)]
            sa_step = 4
        sw_dw = [(n16[g if SG > 1 else 0] // 8) * KB for g in range_constexpr(SG)]

        def load_pair(rsrc, dw, off, half, kw):
            h0 = Vec(
                buffer_ops.buffer_load(
                    rsrc, dw, vec_width=4, dtype=fx.Int32, soffset_bytes=off, **kw
                )
            )
            h1 = Vec(
                buffer_ops.buffer_load(
                    rsrc,
                    dw,
                    vec_width=4,
                    dtype=fx.Int32,
                    soffset_bytes=off + half,
                    **kw,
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

        def load_scale4(rsrc, dw, off):
            return Vec(
                buffer_ops.buffer_load(
                    rsrc, dw, vec_width=4, dtype=fx.Float32, soffset_bytes=off
                )
            )

        def in_sa4(t):
            """Step ``t`` takes ScaleA from its 4-step group's load: the whole group is inside K."""
            return SA4 and t - t % 4 + 4 <= SW

        def load_step(s, t=0, bat=None):
            """Operands and scales of step ``s`` (a trace-time int or an i32): NI B operands, RT A operands, RT A
            scales, SG B scales. ``t`` is the trace-time part of ``s`` (``s - t`` is a multiple of 4): a step of a
            ScaleA group has no A scales of its own, and the group's first step loads them into ``bat[t]``.
            """
            w = [
                load_pair(w_rsrc, w_dw[ni], s * w_step, w_half, w_kw)
                for ni in range_constexpr(NI)
            ]
            a = [
                load_pair(a_rsrc, a_dw[rt], s * 128, 64, {})
                for rt in range_constexpr(RT)
            ]
            if const_expr(in_sa4(t)):
                sa = []
                if const_expr(t % 4 == 0):
                    bat[t] = [
                        load_scale4(sa_rsrc, sa_dw[rt], s * 4)
                        for rt in range_constexpr(RT)
                    ]
            else:
                sa = [
                    load_scale(sa_rsrc, sa_dw[rt], s * sa_step)
                    for rt in range_constexpr(RT)
                ]
            sw = [load_scale(sw_rsrc, sw_dw[g], s * 4) for g in range_constexpr(SG)]
            return w + a + sa + sw

        # values of a slot inside the runtime loop (every ScaleA group there is whole)
        SLOT = NI + RT + (0 if SA4 else RT) + SG

        def retire(acc, fifo):
            """C += P * scale for the oldest pending product."""
            p, sc, tgt = fifo.pop(0)
            pv, cv = Vec(p), Vec(acc[tgt])
            acc[tgt] = Vec.from_elements(
                [fx.fma(pv[e], sc, cv[e]) for e in range(4)], fx.Float32
            )

        def compute_step(slot, acc, fifo, t=0, bat=None):
            w, a = slot[:NI], slot[NI : NI + RT]
            if const_expr(in_sa4(t)):
                sa = [bat[t - t % 4][rt][t % 4] for rt in range_constexpr(RT)]
                sw = slot[NI + RT :]
            else:
                sa, sw = slot[NI + RT : NI + 2 * RT], slot[NI + 2 * RT :]
            for rt in range_constexpr(RT):
                sc = [sa[rt] * sw[g] for g in range_constexpr(SG)]
                # sched_barrier fences keep "four FMAs, one MFMA": the FMAs of the product issued PD MFMAs ago run
                # under this MFMA (the launch's -packed-fp32-ops keeps them scalar, as in the 8-wave kernel)
                rocdl.sched_barrier(0)
                for ni in range_constexpr(NI):
                    retire(acc, fifo)
                    rocdl.sched_barrier(0)
                    # scale operands 0: selects the unscaled v_mfma_f32_16x16x128_f8f6f4
                    p = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        T.vec(4, T.f32),
                        [
                            w[ni],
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
                    fifo.append((p, sc[ni if SG > 1 else 0], rt * NI + ni))

        # ---- state: accumulators, pending products (oldest first), a ring of U = LA + 1 slots ----
        # Step s uses slot s % U. Before it is computed, the slot of step s - 1 (dead by then) is refilled with step
        # s + LA: LA steps are in flight, and a slot's next value is defined after its last use, so the runtime
        # loop's carried slots need no register copies at the back edge.
        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TILES)]
        # an empty pipeline is PD zero products: their FMAs add nothing
        fifo = [
            (Vec.filled(4, 0.0, fx.Float32), fx.Float32(0.0), (i - PD) % TILES)
            for i in range_constexpr(PD)
        ]
        slots = [None] * U
        bat = {}  # ScaleA of a 4-step group, by the group's first step
        for s in range_constexpr(min(LA, SW)):
            slots[s] = load_step(s, s, bat)
            # keep the prologue loads in issue order (step 0 first): without the fence the scheduler issues step 0
            # last, and the wait before the first MFMAs of every ring trip then drains all the lookahead loads.
            # With LA == 1 there is one prologue step and the waits are already exact: no fence, same code as before.
            # The 16-row tiles on preshuffled B with several m-blocks (w_nt off) also keep the unfenced code: fenced,
            # they lose on cold B.
            if const_expr(LA >= 2 and (not preshuffle_b or w_nt or RT >= 2)):
                rocdl.sched_barrier(0)

        def pack(acc, fifo, slots, bat, t0):
            flat = list(acc) + [f[0] for f in fifo] + [f[1] for f in fifo]
            for sl in slots[:LA]:
                flat += sl
            if const_expr(SA4):
                # the ScaleA groups of the steps in flight at a trip boundary, t0 .. t0 + LA - 1
                for t in range_constexpr(t0, t0 + LA, 4):
                    flat += bat[t]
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
                    [Vec(v) for v in vals[: NI + RT]]
                    + [fx.Float32(v) for v in vals[NI + RT :]]
                )
                o += SLOT
            bat = {}
            if const_expr(SA4):
                for t in range_constexpr(0, LA, 4):
                    bat[t] = [Vec(v) for v in st[o : o + RT]]
                    o += RT
            return acc, fifo, slots + [None], bat

        # runtime loop over trips of UL steps (whole rings) while every refill is inside K: trip c refills steps
        # c UL + LA .. c UL + LA + UL - 1. With ScaleA groups a trip is also whole groups, every group it loads is
        # inside K, and it is long enough (UL > LA + 3) that a group carried in is dead before the group carried out
        # in its place is loaded: no register copies at the back edge
        if const_expr(SA4):
            UL = math.lcm(U, 4)
            UL *= ceildiv(LA + 4, UL)
            LOOP = (SW - 4 * ceildiv(LA, 4)) // UL
        else:
            UL = U
            LOOP = (SW - LA) // U
        if const_expr(LOOP < 2):
            LOOP = 0
        if const_expr(LOOP):
            init = [fx.as_ir_value(fx.Int32(0))] + pack(acc, fifo, slots, bat, 0)
            for _i, st in range(0, LOOP, 1, init=init):
                base = fx.Int32(st[0])
                acc, fifo, slots, bat = unpack(st[1:])
                for j in range_constexpr(UL):
                    slots[(j + LA) % U] = load_step(base + (j + LA), j + LA, bat)
                    compute_step(slots[j % U], acc, fifo, j, bat)
                results = yield [fx.as_ir_value(base + UL)] + pack(
                    acc, fifo, slots, bat, UL
                )
            acc, fifo, slots, bat = unpack(results[1:])
            bat = {t + LOOP * UL: v for t, v in bat.items()}
        for s in range_constexpr(LOOP * UL, SW):
            if const_expr(s + LA < SW):
                slots[(s + LA) % U] = load_step(s + LA, s + LA, bat)
            compute_step(slots[s % U], acc, fifo, s, bat)
        for _ in range_constexpr(PD):
            retire(acc, fifo)

        # ---- store: lane (q, r) holds C[row r, columns 4 q .. 4 q + 3] of each tile ----
        for rt in range_constexpr(RT):
            for ni in range_constexpr(NI):
                v = Vec(acc[rt * NI + ni])
                if const_expr(out_bf16):
                    packed = Vec.from_elements(
                        [
                            fx.Int32(rocdl.cvt_pk_bf16_f32(v[0], v[1])),
                            fx.Int32(rocdl.cvt_pk_bf16_f32(v[2], v[3])),
                        ],
                        fx.Int32,
                    )
                else:
                    packed = v.to(fx.Float16).bitcast(fx.Int32)
                col = n16[ni] * 16 + q16 * 4
                buffer_ops.buffer_store(
                    packed,
                    out_rsrc,
                    (rows[rt] * N + col) * 2,
                    offset_is_bytes=True,
                    mask=(col < N) if n_tail else None,
                )

    @flyc.jit
    def launch(
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_sa: fx.Int64,
        arg_sw: fx.Int64,
        arg_out: fx.Int64,
        i32_m: fx.Int32,
        n_mb: fx.Int32,
        stream: fx.Stream,
    ):
        value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
        kernel(
            i32_m, arg_a, arg_w, arg_sa, arg_sw, arg_out, value_attrs=value_attrs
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
