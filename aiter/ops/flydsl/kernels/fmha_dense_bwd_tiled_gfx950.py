# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tiled full and causal dense backward on gfx950.

A wave keeps a tile of Q and dO (dQ) or K and V (dK/dV) in registers.
Both variants form S^T = K Q^T so the lane mapping of the probabilities
matches forward. Transposing LDS reads feed the gradient MFMAs. Grouped
queries produce independent FP32 dK/dV partials for a fixed-order reduction.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .fmha_dense_bwd_gfx950 import _bwd_view, _dropout_word, _dropout_words
from .tensor_shim import torch_to_fx_dtype


@functools.lru_cache(maxsize=128)
def build_tiled_bwd(
    heads: int,
    kv_heads: int,
    head_dim: int,
    value_dim: int,
    causal: bool,
    dtype: torch.dtype,
    scale: float,
    dropout_p: float,
    forward_m: int,
    forward_n: int,
    kv: bool,
    m: int,
    device_index: int,
):
    elem = torch_to_fx_dtype(dtype)
    D, V_DIM = head_dim, value_dim
    H, HK, G = heads, kv_heads, heads // kv_heads
    # M is the number of stationary rows, N the rows streamed per iteration.
    M, N = m, 2 * m
    KD = 512 // M
    ACC = M * M // 64
    LANES = 64 // M
    D_TILES, V_TILES = D // M, V_DIM // M
    BLOCKS = N // M
    # One extra vector per row spreads transposed LDS reads across banks.
    STRIDE, V_STRIDE = D + 8, V_DIM + 8
    STEPS = N // KD
    WRITE_PARTIAL = kv and G > 1
    FORWARD_LANES = 64 // forward_m
    NUM_ACC = D_TILES + (V_TILES if kv else 0)
    LOG2E = math.log2(math.e)
    keep = math.floor(255 * (1 - dropout_p))
    rescale = 1 / (1 - dropout_p)
    assert M == 16 or (not kv and M == 32 and forward_m == 32)
    assert D % KD == V_DIM % KD == 0
    # The D192/V128 dK/dV wave uses 32 * (200 + 136 + 2 * 16)
    # 16-bit elements, 23 KiB of LDS.

    @fx.struct
    class Storage:
        x: fx.Array[elem, N * STRIDE, 16]
        y: fx.Array[elem, N * V_STRIDE if kv else 8, 16]
        ps: fx.Array[elem, N * M if kv else 8, 16]
        ds: fx.Array[elem, N * M if kv else 8, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def tiled_dense_bwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        DO: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        Seed: fx.Pointer,
        DQ: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
    ):

        def load(ptr, off, n=8, ty=elem):
            return Vec(_bwd_view(ptr, off, n, ty).load())

        sm = fx.SharedAllocator().allocate(Storage).peek()
        atom = fx.make_mma_atom(fx.rocdl.MFMA(M, M, KD, elem))
        a_reg = fx.make_rmem_tensor(8, elem)
        b_reg = fx.make_rmem_tensor(8, elem)
        c_reg = fx.make_rmem_tensor(ACC, fx.Float32)
        tr = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem)

        def mma(a, b, c):
            a_reg.store(a)
            b_reg.store(b)
            c_reg.store(c)
            fx.gemm(atom, c_reg, a_reg, b_reg, c_reg)
            return Vec(c_reg.load())

        lane = fx.Int32(gpu.thread_idx.x)
        lm = lane % M
        g = lane // M
        l16 = lane % 16
        head_pos = fx.Int32(gpu.block_idx.x)
        head = (head_pos % HK) * G + head_pos // HK
        kv_head = head // G
        start = fx.Int32(gpu.block_idx.y) * M
        if const_expr(causal and not kv):
            # Launch long reductions first in both directions.
            start = sq - M - start
        b = fx.Int32(gpu.block_idx.z)
        bh = b * H + head
        q0 = b * sq * H + head
        k0 = b * sk * HK + kv_head
        first = fx.Int32(0)
        if const_expr(kv):
            fixed_base = k0 + (start + lm) * HK
            steps = sq // N
            if const_expr(causal):
                first = start // N
            dest = DK
            size = sk
            moving_base = q0
            mov_h = H
        else:
            fixed_base = q0 + (start + lm) * H
            steps = sk // N
            if const_expr(causal):
                steps = start // N + 1
            dest = DQ
            size = sq
            moving_base = k0
            mov_h = HK
        if const_expr(dropout_p > 0):
            seed = load(Seed, 0, 1, fx.Int64)[0]
            offset = load(Seed, 1, 1, fx.Int64)[0]
        fixed_x = [
            load(K if kv else Q, fixed_base * D + g * 8 + j * KD)
            for j in range_constexpr(D // KD)
        ]
        fixed_y = [
            load(V if kv else DO, fixed_base * V_DIM + g * 8 + j * KD)
            for j in range_constexpr(V_DIM // KD)
        ]
        zero = fx.Float32(0.0)
        zeros = Vec.filled(ACC, 0.0, fx.Float32)

        # Four consecutive rows per lane group in the accumulator.
        def col(i):
            return (i // 4) * 4 * LANES + i % 4

        def trans4(ptr, stride, row, dt):
            off = (row + l16 // 4) * stride + (lm // 16) * 16 + (l16 % 4) * 4 + dt * M
            frag = fx.make_rmem_tensor(4, elem)
            fx.copy(tr, fx.make_view(ptr + off, fx.make_layout(4, 1)), frag)
            return Vec(frag.load())

        # The dQ weights retain the MFMA accumulator order, so gather
        # matching groups of four K rows. dK/dV use a natural-order
        # reduction over Q after both operands have passed through LDS.
        def trans(ptr, stride, c, dt):
            parts = []
            for j in range_constexpr(2):
                if const_expr(kv):
                    row = c * KD + g * 8 + j * 4
                else:
                    f = c * 8 + j * 4
                    row = (f // ACC) * M + 4 * g + col(f % ACC)
                parts.append(trans4(ptr, stride, row, dt))
            return Vec.from_elements(
                [v[r] for v in parts for r in range_constexpr(4)], elem
            )

        def stage(ptr, tiles, dim, stride):
            for i in range_constexpr(BLOCKS):
                for j in range_constexpr(dim // KD):
                    off = (lm + i * M) * stride + g * 8 + j * KD
                    fx.make_view(ptr + off, fx.make_layout(8, 1)).store(tiles[i][j])

        def product(moving, fixed, i, dim):
            res = zeros
            for j in range_constexpr(dim // KD):
                if const_expr(kv):
                    res = mma(fixed[j], moving[i][j], res)
                else:
                    res = mma(moving[i][j], fixed[j], res)
            return res

        def apply_dropout(pd, dp, row, key0):
            # Reconstruct the draw for this forward lane. M=32 consumes
            # all four words. M=16 needs only one four-key group.
            words, index = _dropout_words(
                seed, offset, row, key0 + g * 4, sk, forward_n, FORWARD_LANES
            )
            for j in range_constexpr(ACC // 4):
                if const_expr(M == 16):
                    word = _dropout_word(words, index)
                else:
                    word = fx.Int32(words[j])
                for r in range_constexpr(4):
                    byte = (word >> fx.Int32(8 * r)) & fx.Int32(255)
                    factor = fx.Float32(
                        (byte <= keep).select(fx.Float32(rescale), zero)
                    )
                    pd[4 * j + r] = pd[4 * j + r] * factor
                    dp[4 * j + r] = dp[4 * j + r] * factor

        def store_scores(ptr, i, vals):
            for j in range_constexpr(ACC // 4):
                off = (lm + i * M) * M + g * 4 + col(j * 4)
                fx.make_view(ptr + off, fx.make_layout(4, 1)).store(
                    Vec.from_elements(vals[j * 4 : j * 4 + 4], fx.Float32).to(elem)
                )

        def get_tiles(ptr, base, dim):
            return [
                [
                    load(ptr, (base + (lm + i * M) * mov_h) * dim + g * 8 + j * KD)
                    for j in range_constexpr(dim // KD)
                ]
                for i in range_constexpr(BLOCKS)
            ]

        def update(acc, ptr, weight, offset_acc, tiles, stride):
            for j in range_constexpr(tiles):
                a = acc[j + offset_acc]
                for c in range_constexpr(STEPS):
                    a = mma(trans(ptr, stride, c, j), weight[c], a)
                acc[j + offset_acc] = a

        # Hold dQ or dK/dV in FP32 across the complete reduction.
        init = [zeros for _ in range_constexpr(NUM_ACC)]

        for step, state in range(first, steps, fx.Int32(1), init=init):
            acc = [Vec(state[i]) for i in range_constexpr(NUM_ACC)]
            base = fx.Int32(step) * N
            off = moving_base + base * mov_h
            moving_x = get_tiles(Q if kv else K, off, D)
            moving_y = get_tiles(DO if kv else V, off, V_DIM)
            rows = [
                bh * sq + lm + (base + i * M if kv else start)
                for i in range_constexpr(BLOCKS)
            ]
            logs = [fx.Float32(load(LSE, idx, 1, fx.Float32)[0]) for idx in rows]
            deltas = [fx.Float32(load(Delta, idx, 1, fx.Float32)[0]) for idx in rows]
            # Do not overwrite the previous iteration's transpose tiles
            # until the wave has finished all outstanding reads.
            gpu.barrier()
            stage(sm.x.ptr, moving_x, D, STRIDE)
            if const_expr(kv):
                stage(sm.y.ptr, moving_y, V_DIM, V_STRIDE)
            weights = []
            for i in range_constexpr(BLOCKS):
                scores = product(moving_x, fixed_x, i, D)
                dp = product(moving_y, fixed_y, i, V_DIM)
                logits2 = [
                    fx.math.fma(
                        scores[j],
                        fx.Float32(scale * LOG2E),
                        logs[i] * fx.Float32(-LOG2E),
                    )
                    for j in range_constexpr(ACC)
                ]
                if const_expr(causal):
                    # The fast causal path is square. Mask before exp2 to
                    # keep scores outside the triangle out of both gradients.
                    query = lm + (base + i * M if kv else start)
                    key = g * 4 + (start if kv else base + i * M)
                    logits2 = [
                        fx.Float32(
                            (key + col(j) <= query).select(
                                logits2[j], fx.Float32(float("-inf"))
                            )
                        )
                        for j in range_constexpr(ACC)
                    ]
                probs = [fx.Float32(fx.exp2(x, fastmath="afn")) for x in logits2]
                ds = [fx.Float32(dp[j]) for j in range_constexpr(ACC)]
                pd = probs.copy()
                if const_expr(dropout_p > 0):
                    apply_dropout(pd, ds, rows[i], start if kv else base + i * M)
                grad = [probs[j] * (ds[j] - deltas[i]) for j in range_constexpr(ACC)]
                if const_expr(kv):
                    store_scores(sm.ps.ptr, i, pd)
                    store_scores(sm.ds.ptr, i, grad)
                else:
                    weights.extend(grad)
            # Each transposed fragment reads values written by other lanes.
            gpu.barrier()
            if const_expr(kv):
                wt = [trans(sm.ds.ptr, M, c, 0) for c in range_constexpr(STEPS)]
                pt = [trans(sm.ps.ptr, M, c, 0) for c in range_constexpr(STEPS)]
                update(acc, sm.x.ptr, wt, 0, D_TILES, STRIDE)
                update(acc, sm.y.ptr, pt, D_TILES, V_TILES, V_STRIDE)
            else:
                wt = [
                    Vec.from_elements(weights[c * 8 : c * 8 + 8], fx.Float32).to(elem)
                    for c in range_constexpr(STEPS)
                ]
                update(acc, sm.x.ptr, wt, 0, D_TILES, STRIDE)
            result = yield acc

        def store_grad(ptr, idx, mul, dim):
            row = (b * size + start + lm) * H + head
            for j in range_constexpr(dim // M):
                vals = Vec(result[idx + j])
                for x in range_constexpr(ACC // 4):
                    out = Vec.from_elements(
                        [vals[x * 4 + r] for r in range_constexpr(4)], fx.Float32
                    ) * Vec.filled(4, mul, fx.Float32)
                    dst = row * dim + j * M + g * 4 + col(x * 4)
                    if const_expr(WRITE_PARTIAL):
                        _bwd_view(ptr, dst, 4, fx.Float32).store(out)
                    else:
                        _bwd_view(ptr, dst, 4, elem).store(out.to(elem))

        store_grad(dest, 0, scale, D)
        if const_expr(kv):
            store_grad(DV, D_TILES, 1.0, V_DIM)

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        DO: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        Seed: fx.Pointer,
        DQ: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        size = sk if kv else sq
        tiled_dense_bwd_kernel(
            Q, K, V, DO, LSE, Delta, Seed, DQ, DK, DV, sq, sk
        ).launch(
            grid=(H, fx.Int64(size // M), fx.Int64(batch)),
            block=(64, 1, 1),
            stream=stream,
        )

    return launch


@functools.lru_cache(maxsize=128)
def build_reduce_kv(
    groups: int, d: int, dv: int, dtype: torch.dtype, device_index: int
):
    """Reduce the per-query-head dK and dV partials in a fixed order."""
    elem = torch_to_fx_dtype(dtype)
    assert d >= dv

    @flyc.kernel(known_block_size=[256, 1, 1])
    def reduce_kv_kernel(
        PartK: fx.Pointer,
        PartV: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        v_count: fx.Int32,
    ):

        i = (fx.Int32(gpu.block_idx.x) * 256 + fx.Int32(gpu.thread_idx.x)) * 4

        def reduce_one(src, dst, dim):
            base = (i // dim) * groups * dim + i % dim
            out = Vec(_bwd_view(src, base, 4, fx.Float32).load())
            for g in range_constexpr(groups - 1):
                out = out + Vec(
                    _bwd_view(src, base + (g + 1) * dim, 4, fx.Float32).load()
                )
            _bwd_view(dst, i, 4, elem).store(out.to(elem))

        reduce_one(PartK, DK, d)
        if const_expr(d == dv):
            reduce_one(PartV, DV, dv)
        else:
            if i < v_count:
                reduce_one(PartV, DV, dv)

    @flyc.jit
    def launch(
        PartK: fx.Pointer,
        PartV: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        blocks: fx.Int32,
        v_count: fx.Int32,
        stream: fx.Stream,
    ):
        reduce_kv_kernel(PartK, PartV, DK, DV, v_count).launch(
            grid=(fx.Int64(blocks), 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch
