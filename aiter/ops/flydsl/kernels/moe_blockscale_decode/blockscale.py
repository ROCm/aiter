# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The fp8 128-block-scale MoE layer for a decode step on gfx950: two kernels, bf16 activations.

DeepSeek-style fp8 checkpoints (GLM-5.x, Qwen3.x FP8) keep each expert's W1 [2*inter, model] and
W2 [model, inter] in fp8 (E4M3) with one f32 scale per 128x128 block. A decode step routes at most
16 tokens, so every expert's routes fit one 16-row sorted block and the layer is bound by reading
the routed experts' weights once. ``compile_moe_blockscale`` returns a launcher that runs it in
two launches over moe_sorting's routes:

1. stage 1 zeroes ``out`` and writes ``h = silu(x W1_gate^T) * (x W1_up^T)`` per route in bf16;
2. stage 2 adds ``w * (h W2^T)`` per route into ``out`` with packed bf16 atomics.

Neither stage quantizes its activations: each lane converts its fp8 weights to bf16 in registers
(``v_cvt_scalef32_pk_bf16_fp8``), runs ``mfma_f32_16x16x32_bf16`` with fp32 accumulation and
applies the weight block's scale once per 128-wide K block.

A CTA owns one sorted block (one expert, 16 rows) and 16 (stage 1) or 32 to 128 (stage 2) output
columns; its waves split the 128-wide K blocks and reduce through LDS. The grid covers an upper
bound of the sorted blocks known on the host, and CTAs past the device-side block count exit, so
neither launch depends on the routing and both can be captured in a graph. CTAs never wait on
each other: stage 2 reads ``h`` only after stage 1 has finished, in stream order.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from aiter.jit.utils.chip_info import get_gfx

from .. import buffer_ops as bo
from ..kernels_common import LOG2E

#: Routing block: one 16-row MFMA tile per sorted block.
BLOCK_M = 16
#: Most tokens per call: with at most 16 routes per expert, each expert has one sorted block.
MAX_TOKENS = 16
#: Non-temporal weight loads: each expert's weights are read once per call.
WEIGHT_CACHE = 2
#: Stage-1 CTAs that also zero ``out`` (a [16, model_dim] bf16 tile at most).
_ZERO_CTAS = 32


def stage1_waves(model_dim: int) -> tuple[int, bool]:
    """Stage-1 waves (<= 8, an even K-block count each if possible) and whether to double-buffer."""
    k_blocks = int(model_dim) // 128
    for waves in range(8, 0, -1):
        if k_blocks % (2 * waves) == 0:
            return waves, True
    return min(8, k_blocks), False


def stage2_k_waves(inter_dim: int) -> int:
    """Waves along K in a 4-wave stage-2 CTA; the other waves split its columns, 32 per wave."""
    k_blocks = int(inter_dim) // 128
    for waves_k in (4, 2):
        if k_blocks % waves_k == 0:
            return waves_k
    return 1


def max_sorted_blocks(tokens: int, topk: int, experts: int, capacity: int) -> int:
    """Host-side bound on moe_sorting's 16-row blocks (an expert with c routes takes ceil(c/16))."""
    routes = int(tokens) * int(topk)
    active = min(int(experts), routes)
    return max(1, min(int(capacity), active + (routes - active) // BLOCK_M))


def _fp8x8_to_bf16x8(dw0, dw1, one):
    """Eight E4M3 values (two dwords) to a bf16x8 MFMA operand."""
    parts = []
    for dw in (dw0, dw1):
        for high in range_constexpr(2):
            pair = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), as_ir_value(dw), one, bool(high)
                )
            )
            parts.append(pair[0])
            parts.append(pair[1])
    return fx.Vector.from_elements(parts, fx.BFloat16)


def _wave_id():
    return fx.Int32(
        rocdl.readfirstlane(T.i32, as_ir_value(fx.Int32(gpu.thread_idx.x) >> 6))
    )


def _load_uniform(rsrc, offset):
    """A wave-uniform i32 (scalar load into an SGPR)."""
    return fx.Int32(bo.buffer_load(rsrc, offset, vec_width=1, is_scalar=True))


def _load_uniform_f32(rsrc, offset):
    return _load_uniform(rsrc, offset).bitcast(fx.Float32)


def _load_dwordx4(rsrc, offset, cache=0):
    return fx.Vector(
        bo.buffer_load(rsrc, offset, vec_width=4, dtype=T.i32, cache_modifier=cache)
    )


def _load_weights(rsrc, offset):
    """A lane's 32 fp8 weights of a K block: K ``16g + [0, 16)`` and ``64 + 16g + [0, 16)``."""
    lo = _load_dwordx4(rsrc, offset, WEIGHT_CACHE)
    hi = _load_dwordx4(rsrc, offset + fx.Int32(256), WEIGHT_CACHE)
    return [lo[i] for i in range_constexpr(4)] + [hi[i] for i in range_constexpr(4)]


def _load_bf16x32(rsrc, offset):
    """The lane's 32 bf16 activations at the K positions of ``_load_weights``."""
    return [_load_dwordx4(rsrc, offset + fx.Int32(off)) for off in (0, 4, 32, 36)]


def _dot_block(weight_sets, acts, one):
    """MFMAs over one 128-wide K block, one fp32 result per weight set."""
    accs = [fx.full(4, 0.0, fx.Float32) for _ in weight_sets]
    for q in range_constexpr(4):
        act = acts[q].bitcast(fx.BFloat16)
        for i, w in enumerate(weight_sets):
            accs[i] = fx.Vector(
                rocdl.mfma_f32_16x16x32_bf16(
                    T.vec(4, T.f32),
                    [
                        _fp8x8_to_bf16x8(w[2 * q], w[2 * q + 1], one),
                        act,
                        accs[i],
                        0,
                        0,
                        0,
                    ],
                )
            )
    return accs


def _accumulate(acc, part, scale=None):
    """``acc += part * scale`` (``+= part`` without a scale) on a 4-float register tensor."""
    c = acc.load()
    acc.store(
        fx.Vector.from_elements(
            [
                c[v] + (part[v] if scale is None else part[v] * scale)
                for v in range_constexpr(4)
            ],
            fx.Float32,
        )
    )


@functools.lru_cache(maxsize=64)
def compile_decode_stage1(*, model_dim: int, inter_dim: int, topk: int):
    """Stage 1: zero ``out``; ``h[route] = silu(x W1_gate^T) * (x W1_up^T)`` in bf16.

    One CTA per (sorted block, 16 inter columns); lane ``l`` holds row ``l % 16`` and K elements
    ``16 * (l // 16)`` onward of each 64-wide half of a K block (the preshuffled weight order).
    """
    K, N, TOPK = int(model_dim), int(inter_dim), int(topk)
    if K % 128 or N % 128:
        raise ValueError(
            f"model_dim and inter_dim must be multiples of 128, got {K}, {N}"
        )
    W, PIPE = stage1_waves(K)
    KB = K // 128
    THREADS = W * 64
    N_TILES = N // 16
    UP_SCALE_ROW = (N // 128) * KB
    LDS_FLOATS = max(1, (W - 1) * 2 * 64 * 4)

    @fx.struct
    class Stage1Lds:
        red: fx.Array[fx.Float32, LDS_FLOATS, 16]

    @flyc.kernel(
        name=f"moe_bs_decode_s1_k{K}_n{N}_t{TOPK}_w{W}",
        known_block_size=[THREADS, 1, 1],
    )
    def stage1(
        arg_h: fx.Tensor,
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w1: fx.Tensor,
        arg_w1_scale: fx.Tensor,
        arg_sorted_ids: fx.Tensor,
        arg_sorted_experts: fx.Tensor,
        arg_num_valid: fx.Tensor,
        i32_tokens: fx.Int32,
        i32_grid: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        bid = fx.Int32(gpu.block_idx.x)
        lane = tid & fx.Int32(63)
        wave = _wave_id()
        r = lane & fx.Int32(15)
        g = lane >> fx.Int32(4)

        # Stage 2 accumulates into ``out``; the first CTAs zero it.
        out_vecs = i32_tokens * fx.Int32(K // 8)
        zero_ctas = fx.min(
            fx.min(
                fx.Int32(_ZERO_CTAS),
                (out_vecs + fx.Int32(THREADS - 1)) // fx.Int32(THREADS),
            ),
            i32_grid,
        )
        if bid < zero_ctas:
            rsrc_out = bo.create_buffer_resource(
                arg_out, num_records_bytes=fx.Int64(i32_tokens) * fx.Int64(K * 2)
            )
            zero4 = fx.Vector.filled(4, 0, fx.Int32)
            idx = bid * fx.Int32(THREADS) + tid
            while idx < out_vecs:
                bo.buffer_store(zero4, rsrc_out, idx * fx.Int32(4))
                idx = idx + zero_ctas * fx.Int32(THREADS)

        num_valid = _load_uniform(bo.create_buffer_resource(arg_num_valid), fx.Int32(0))
        blocks = num_valid >> fx.Int32(4)
        if bid < blocks * fx.Int32(N_TILES):
            blk = bid // fx.Int32(N_TILES)
            col = (bid - blk * fx.Int32(N_TILES)) * fx.Int32(16)
            expert = _load_uniform(bo.create_buffer_resource(arg_sorted_experts), blk)
            rsrc_ids = bo.create_buffer_resource(arg_sorted_ids)
            packed = fx.Int32(
                bo.buffer_load(
                    rsrc_ids, blk * fx.Int32(16) + r, vec_width=1, dtype=T.i32
                )
            )
            tok = packed & fx.Int32(0xFFFFFF)
            slot = packed.shrui(fx.Int32(24)) & fx.Int32(0xFF)

            # Padding rows carry token == tokens: their loads fall outside the buffer and read 0.
            rsrc_x = bo.create_buffer_resource(
                arg_x, num_records_bytes=fx.Int64(i32_tokens) * fx.Int64(K * 2)
            )
            x_row = tok * fx.Int32(K // 2) + g * fx.Int32(8)
            gate_addr = (
                fx.Int64(fx.ptrtoint(fx.get_iter(arg_w1)))
                + fx.Int64(expert) * fx.Int64(2 * N * K)
                + fx.Int64(col) * fx.Int64(K)
            )
            rsrc_gate = bo.create_buffer_resource_from_addr(
                gate_addr, num_records_bytes=16 * K
            )
            rsrc_up = bo.create_buffer_resource_from_addr(
                gate_addr + fx.Int64(N * K), num_records_bytes=16 * K
            )
            rsrc_scale = bo.create_buffer_resource(arg_w1_scale)
            gate_scale_row = expert * fx.Int32(2 * N // 128 * KB) + (
                col // fx.Int32(128)
            ) * fx.Int32(KB)
            up_scale_row = gate_scale_row + fx.Int32(UP_SCALE_ROW)
            w_off = lane * fx.Int32(4)
            one = as_ir_value(fx.Float32(1.0))
            zero_acc = fx.full(4, 0.0, fx.Float32)
            acc_gate = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
            acc_up = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
            acc_gate.store(zero_acc)
            acc_up.store(zero_acc)

            def load_block(kb):
                """One 128-wide K block: gate and up weights, two scales, tokens."""
                wb = kb * fx.Int32(512) + w_off
                wg = _load_weights(rsrc_gate, wb)
                wu = _load_weights(rsrc_up, wb)
                sg = _load_uniform_f32(rsrc_scale, gate_scale_row + kb)
                su = _load_uniform_f32(rsrc_scale, up_scale_row + kb)
                xs = _load_bf16x32(rsrc_x, x_row + kb * fx.Int32(64))
                return wg, wu, sg, su, xs

            def multiply(block):
                wg, wu, sg, su, xs = block
                tg, tu = _dot_block([wg, wu], xs, one)
                _accumulate(acc_gate, tg, sg)
                _accumulate(acc_up, tu, su)

            if const_expr(PIPE):
                # Each wave has an even number of blocks: load block i+1 while multiplying i.
                regs = [
                    [
                        fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Int32)
                        for _ in range(2)
                    ]
                    + [fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Float32)]
                    + [
                        fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        for _ in range(4)
                    ]
                    for _ in range(2)
                ]

                def stash(kb, s):
                    wg, wu, sg, su, xs = load_block(kb)
                    regs[s][0].store(fx.Vector.from_elements(wg, fx.Int32))
                    regs[s][1].store(fx.Vector.from_elements(wu, fx.Int32))
                    regs[s][2].store(fx.Vector.from_elements([sg, su], fx.Float32))
                    for q in range_constexpr(4):
                        regs[s][3 + q].store(xs[q])

                def unstash(s):
                    wg = regs[s][0].load()
                    wu = regs[s][1].load()
                    sc = regs[s][2].load()
                    return (
                        [wg[i] for i in range_constexpr(8)],
                        [wu[i] for i in range_constexpr(8)],
                        sc[0],
                        sc[1],
                        [regs[s][3 + q].load() for q in range_constexpr(4)],
                    )

                stash(wave, 0)
                rocdl.sched_barrier(0)
                for kb in range(wave, fx.Int32(KB), fx.Int32(2 * W)):
                    stash(kb + fx.Int32(W), 1)
                    rocdl.sched_barrier(0)
                    multiply(unstash(0))
                    rocdl.sched_barrier(0)
                    if kb + fx.Int32(2 * W) < fx.Int32(KB):
                        stash(kb + fx.Int32(2 * W), 0)
                        rocdl.sched_barrier(0)
                    multiply(unstash(1))
                    rocdl.sched_barrier(0)
            else:
                for kb in range(wave, fx.Int32(KB), fx.Int32(W)):
                    block = load_block(kb)
                    rocdl.sched_barrier(0)
                    multiply(block)

            if const_expr(W > 1):
                red = fx.SharedAllocator().allocate(Stage1Lds).peek().red.ptr
                if wave > fx.Int32(0):
                    base = (wave - fx.Int32(1)) * fx.Int32(512) + lane * fx.Int32(4)
                    fx.ptr_store(acc_gate.load(), red + base)
                    fx.ptr_store(acc_up.load(), red + base + fx.Int32(256))
                gpu.barrier()
                if wave == fx.Int32(0):
                    for other in range_constexpr(W - 1):
                        base = fx.Int32(other * 512) + lane * fx.Int32(4)
                        og, ou = (
                            fx.Vector(
                                fx.ptr_load(red + off, result_type=T.vec(4, T.f32))
                            )
                            for off in (base, base + fx.Int32(256))
                        )
                        _accumulate(acc_gate, og)
                        _accumulate(acc_up, ou)

            if wave == fx.Int32(0) and tok < i32_tokens:
                # Lane (r, g) holds h[token r][col + 4g .. 4g + 3].
                rsrc_h = bo.create_buffer_resource(
                    arg_h,
                    num_records_bytes=fx.Int64(i32_tokens) * fx.Int64(TOPK * N * 2),
                )
                cg = acc_gate.load()
                cu = acc_up.load()
                vals = []
                for v in range_constexpr(4):
                    e = rocdl.exp2(T.f32, as_ir_value(cg[v] * fx.Float32(-LOG2E)))
                    sig = fx.Float32(
                        rocdl.rcp(T.f32, as_ir_value(fx.Float32(1.0) + fx.Float32(e)))
                    )
                    vals.append(cg[v] * sig * cu[v])
                p01 = fx.Int32(
                    rocdl.cvt_pk_bf16_f32(as_ir_value(vals[0]), as_ir_value(vals[1]))
                )
                p23 = fx.Int32(
                    rocdl.cvt_pk_bf16_f32(as_ir_value(vals[2]), as_ir_value(vals[3]))
                )
                h_off = (tok * fx.Int32(TOPK) + slot) * fx.Int32(N // 2) + (
                    (col + g * fx.Int32(4)) >> fx.Int32(1)
                )
                bo.buffer_store(
                    fx.Vector.from_elements([p01, p23], fx.Int32), rsrc_h, h_off
                )

    @flyc.jit
    def launch(
        arg_h: fx.Tensor,
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w1: fx.Tensor,
        arg_w1_scale: fx.Tensor,
        arg_sorted_ids: fx.Tensor,
        arg_sorted_experts: fx.Tensor,
        arg_num_valid: fx.Tensor,
        i32_tokens: fx.Int32,
        i32_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        grid = i32_blocks * fx.Int32(N_TILES)
        stage1(
            arg_h,
            arg_out,
            arg_x,
            arg_w1,
            arg_w1_scale,
            arg_sorted_ids,
            arg_sorted_experts,
            arg_num_valid,
            i32_tokens,
            grid,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@functools.lru_cache(maxsize=64)
def compile_decode_stage2(*, model_dim: int, inter_dim: int, topk: int):
    """Stage 2: ``out[token] += w * (h[route] W2^T)``; ``waves_k`` of 4 waves split K."""
    N_OUT, K_IN, TOPK = int(model_dim), int(inter_dim), int(topk)
    if N_OUT % 128 or K_IN % 128:
        raise ValueError(
            f"model_dim and inter_dim must be multiples of 128, got {N_OUT}, {K_IN}"
        )
    WK = stage2_k_waves(K_IN)
    WN = 4 // WK
    KB = K_IN // 128
    PIPE = KB % (2 * WK) == 0
    BN = WN * 32
    THREADS = 256
    N_TILES = N_OUT // BN
    LDS_FLOATS = max(1, (WK - 1) * WN * 2 * 64 * 4)

    @fx.struct
    class Stage2Lds:
        red: fx.Array[fx.Float32, LDS_FLOATS, 16]

    @flyc.kernel(
        name=f"moe_bs_decode_s2_n{N_OUT}_k{K_IN}_t{TOPK}_wk{WK}",
        known_block_size=[THREADS, 1, 1],
    )
    def stage2(
        arg_out: fx.Tensor,
        arg_h: fx.Tensor,
        arg_w2: fx.Tensor,
        arg_w2_scale: fx.Tensor,
        arg_sorted_ids: fx.Tensor,
        arg_sorted_experts: fx.Tensor,
        arg_sorted_weights: fx.Tensor,
        arg_num_valid: fx.Tensor,
        i32_tokens: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        bid = fx.Int32(gpu.block_idx.x)
        lane = tid & fx.Int32(63)
        wave = _wave_id()
        wn = wave // fx.Int32(WK)
        wk = wave - wn * fx.Int32(WK)
        r = lane & fx.Int32(15)
        g = lane >> fx.Int32(4)

        num_valid = _load_uniform(bo.create_buffer_resource(arg_num_valid), fx.Int32(0))
        blocks = num_valid >> fx.Int32(4)
        if bid < blocks * fx.Int32(N_TILES):
            blk = bid // fx.Int32(N_TILES)
            col = (bid - blk * fx.Int32(N_TILES)) * fx.Int32(BN) + wn * fx.Int32(32)
            expert = _load_uniform(bo.create_buffer_resource(arg_sorted_experts), blk)
            rsrc_ids = bo.create_buffer_resource(arg_sorted_ids)
            packed = fx.Int32(
                bo.buffer_load(
                    rsrc_ids, blk * fx.Int32(16) + r, vec_width=1, dtype=T.i32
                )
            )
            tok = packed & fx.Int32(0xFFFFFF)
            slot = packed.shrui(fx.Int32(24)) & fx.Int32(0xFF)
            valid = tok < i32_tokens

            # Padding rows (token == tokens) read past the end of h and get 0.
            rsrc_h = bo.create_buffer_resource(
                arg_h,
                num_records_bytes=fx.Int64(i32_tokens) * fx.Int64(TOPK * K_IN * 2),
            )
            route = tok * fx.Int32(TOPK) + slot
            h_row = route * fx.Int32(K_IN // 2) + g * fx.Int32(8)
            w_addr = (
                fx.Int64(fx.ptrtoint(fx.get_iter(arg_w2)))
                + fx.Int64(expert) * fx.Int64(N_OUT * K_IN)
                + fx.Int64(col) * fx.Int64(K_IN)
            )
            rsrc_w = [
                bo.create_buffer_resource_from_addr(
                    w_addr + fx.Int64(rep * 16 * K_IN), num_records_bytes=16 * K_IN
                )
                for rep in range_constexpr(2)
            ]
            rsrc_scale = bo.create_buffer_resource(arg_w2_scale)
            scale_row = expert * fx.Int32(N_OUT // 128 * KB) + (
                col // fx.Int32(128)
            ) * fx.Int32(KB)
            w_off = lane * fx.Int32(4)
            one = as_ir_value(fx.Float32(1.0))
            zero_acc = fx.full(4, 0.0, fx.Float32)
            acc = [
                fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
                for _ in range_constexpr(2)
            ]
            for rep in range_constexpr(2):
                acc[rep].store(zero_acc)

            def load_block(kb):
                wb = kb * fx.Int32(512) + w_off
                ws = [_load_weights(rsrc_w[rep], wb) for rep in range_constexpr(2)]
                sw = _load_uniform_f32(rsrc_scale, scale_row + kb)
                return ws, sw, _load_bf16x32(rsrc_h, h_row + kb * fx.Int32(64))

            def multiply(block):
                ws, sw, hs = block
                for rep in range_constexpr(2):
                    _accumulate(acc[rep], _dot_block([ws[rep]], hs, one)[0], sw)

            if const_expr(PIPE):
                for kb in range(wk, fx.Int32(KB), fx.Int32(2 * WK)):
                    b0 = load_block(kb)
                    rocdl.sched_barrier(0)
                    b1 = load_block(kb + fx.Int32(WK))
                    rocdl.sched_barrier(0)
                    multiply(b0)
                    multiply(b1)
            else:
                for kb in range(wk, fx.Int32(KB), fx.Int32(WK)):
                    block = load_block(kb)
                    rocdl.sched_barrier(0)
                    multiply(block)

            if const_expr(WK > 1):
                red = fx.SharedAllocator().allocate(Stage2Lds).peek().red.ptr
                if wk > fx.Int32(0):
                    base = ((wk - fx.Int32(1)) * fx.Int32(WN) + wn) * fx.Int32(
                        512
                    ) + lane * fx.Int32(4)
                    for rep in range_constexpr(2):
                        fx.ptr_store(acc[rep].load(), red + base + fx.Int32(rep * 256))
                gpu.barrier()
                if wk == fx.Int32(0):
                    for other in range_constexpr(WK - 1):
                        base = (fx.Int32(other * WN) + wn) * fx.Int32(
                            512
                        ) + lane * fx.Int32(4)
                        for rep in range_constexpr(2):
                            _accumulate(
                                acc[rep],
                                fx.Vector(
                                    fx.ptr_load(
                                        red + base + fx.Int32(rep * 256),
                                        result_type=T.vec(4, T.f32),
                                    )
                                ),
                            )

            if wk == fx.Int32(0) and valid:
                rsrc_wt = bo.create_buffer_resource(arg_sorted_weights)
                weight = fx.Float32(
                    bo.buffer_load(
                        rsrc_wt, blk * fx.Int32(16) + r, vec_width=1, dtype=T.f32
                    )
                )
                rsrc_out = bo.create_buffer_resource(
                    arg_out,
                    num_records_bytes=fx.Int64(i32_tokens) * fx.Int64(N_OUT * 2),
                )
                # Lane (r, g) holds out[token r][col + 16 * rep + 4g .. 4g + 3].
                base = (tok * fx.Int32(N_OUT) + col + g * fx.Int32(4)) * fx.Int32(2)
                zero = fx.Int32(0)
                for rep in range_constexpr(2):
                    c = acc[rep].load()
                    for pair in range_constexpr(2):
                        packed_bf16 = fx.Vector.from_elements(
                            [
                                fx.Int32(
                                    rocdl.cvt_pk_bf16_f32(
                                        as_ir_value(c[2 * pair] * weight),
                                        as_ir_value(c[2 * pair + 1] * weight),
                                    )
                                )
                            ],
                            fx.Int32,
                        ).bitcast(fx.BFloat16)
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            as_ir_value(packed_bf16),
                            rsrc_out,
                            as_ir_value(base + fx.Int32(rep * 32 + pair * 4)),
                            as_ir_value(zero),
                            as_ir_value(zero),
                        )

    @flyc.jit
    def launch(
        arg_out: fx.Tensor,
        arg_h: fx.Tensor,
        arg_w2: fx.Tensor,
        arg_w2_scale: fx.Tensor,
        arg_sorted_ids: fx.Tensor,
        arg_sorted_experts: fx.Tensor,
        arg_sorted_weights: fx.Tensor,
        arg_num_valid: fx.Tensor,
        i32_tokens: fx.Int32,
        i32_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        grid = i32_blocks * fx.Int32(N_TILES)
        stage2(
            arg_out,
            arg_h,
            arg_w2,
            arg_w2_scale,
            arg_sorted_ids,
            arg_sorted_experts,
            arg_sorted_weights,
            arg_num_valid,
            i32_tokens,
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@functools.lru_cache(maxsize=64)
def compile_moe_blockscale(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
):
    """Launcher ``(out, x, w1, w1_scale, w2, w2_scale, sorted_ids, sorted_weights,
    sorted_expert_ids, num_valid_ids, tokens, stream)``; weights in ``shuffle_weight(w, (16, 16))``
    layout (w1 gate rows, then up rows), f32 128x128 block scales, moe_sorting 16-row blocks.
    """
    arch = get_gfx()
    if not arch.startswith("gfx95"):
        raise ValueError(
            f"compile_moe_blockscale needs gfx95* (bf16 fp8 conversion); got arch={arch!r}"
        )
    stage1 = compile_decode_stage1(model_dim=model_dim, inter_dim=inter_dim, topk=topk)
    stage2 = compile_decode_stage2(model_dim=model_dim, inter_dim=inter_dim, topk=topk)

    def launch(
        out,
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        sorted_token_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        tokens,
        stream=None,
    ):
        tokens = int(tokens)
        if not 1 <= tokens <= MAX_TOKENS:
            raise ValueError(f"tokens must be in [1, {MAX_TOKENS}], got {tokens}")
        stream = stream if stream is not None else torch.cuda.current_stream()
        blocks = max_sorted_blocks(tokens, topk, experts, sorted_expert_ids.numel())
        h = torch.empty(
            (tokens, topk, inter_dim), dtype=torch.bfloat16, device=x.device
        )
        stage1(
            h,
            out,
            x,
            w1,
            w1_scale,
            sorted_token_ids,
            sorted_expert_ids,
            num_valid_ids,
            tokens,
            blocks,
            stream,
        )
        stage2(
            out,
            h,
            w2,
            w2_scale,
            sorted_token_ids,
            sorted_expert_ids,
            sorted_weights,
            num_valid_ids,
            tokens,
            blocks,
            stream,
        )
        return out

    return launch
