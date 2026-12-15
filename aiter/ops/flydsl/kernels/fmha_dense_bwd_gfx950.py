# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Deterministic dense flash attention backward on gfx950.

A wave owns 16 queries (dQ) or 16 keys (dK and dV) and walks the other
axis. Recompute 16x16 probabilities from the saved LSE, with the same
bottom-right masks and Philox coordinates as forward. Each output has
one writer, including grouped-query K/V gradients.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .tensor_shim import torch_to_fx_dtype

LOG2E = math.log2(math.e)


def _bwd_view(ptr, idx, n, ty):
    t = fx.PointerType.get(
        ty.ir_type,
        address_space=fx.AddressSpace.Global,
        alignment=n * ty.width // 8,
    )
    addr = fx.Int64(ptrtoint(ptr)) + fx.Int64(idx) * fx.Int64(ty.width // 8)
    return fx.make_view(fx.inttoptr(t, addr), fx.make_layout(n, 1))


def _dropout_words(seed, offset, row, key4, sk, forward_n, lanes):
    """Replay the forward Philox draw containing four keys starting at key4."""
    tile = key4 // forward_n
    position = (key4 % forward_n) // (4 * lanes)
    draws = forward_n // lanes // 16
    counter = (
        (fx.Int64(row) * fx.Int64((sk + forward_n - 1) // forward_n) + fx.Int64(tile))
        * lanes
        + fx.Int64((key4 // 4) % lanes)
    ) * draws + fx.Int64(position // 4)
    return fx.random.randint4x(seed, offset + counter), position % 4


def _dropout_word(words, position):
    word = fx.Int32(words[0])
    for j in range(1, 4):
        word = fx.Int32((position == j).select(fx.Int32(words[j]), word))
    return word


@functools.lru_cache(maxsize=128)
def build_dense_delta(heads, dv, dtype, has_dlse, write_sink, device_index):
    """Compute the row sum of O*dO and the optional virtual sink gradient."""
    elem = torch_to_fx_dtype(dtype)

    # Each wave works on one row. Adjacent lanes read contiguous elements.
    @flyc.kernel(known_block_size=[256, 1, 1])
    def dense_delta_kernel(
        O: fx.Pointer,
        DO: fx.Pointer,
        LSE: fx.Pointer,
        DLSE: fx.Pointer,
        Sink: fx.Pointer,
        Delta: fx.Pointer,
        DSink: fx.Pointer,
        sq: fx.Int32,
    ):
        def view(ptr, off, ty=fx.Float32):
            pt = fx.PointerType.get(
                ty.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=ty.width // 8,
            )
            addr = fx.Int64(ptrtoint(ptr)) + fx.Int64(off) * fx.Int64(ty.width // 8)
            return fx.make_view(fx.inttoptr(pt, addr), fx.make_layout(1, 1))

        tid = fx.Int32(gpu.thread_idx.x)
        lane = tid % 64
        block = fx.Int32(gpu.block_idx.x)
        tiles = (sq + 3) // 4
        i = (block % tiles) * 4 + tid // 64
        head = (block // tiles) % heads
        batch = (block // tiles) // heads
        if i < sq:
            row = (fx.Int64(batch) * heads + fx.Int64(head)) * fx.Int64(sq) + fx.Int64(
                i
            )
            offset = (
                (fx.Int64(batch) * fx.Int64(sq) + fx.Int64(i)) * heads + fx.Int64(head)
            ) * dv
            value = fx.Float32(0.0)
            for j in range_constexpr((dv + 63) // 64):
                col = lane + j * 64
                idx = offset + fx.Int64(col % dv)
                o = fx.Float32(Vec(view(O, idx, elem).load())[0])
                do = fx.Float32(Vec(view(DO, idx, elem).load())[0])
                value = value + fx.Float32((col < dv).select(o * do, fx.Float32(0.0)))
            for shift in (32, 16, 8, 4, 2, 1):
                value = value + value.shuffle_xor(fx.Int32(shift), fx.Int32(64))
            if lane == 0:
                if const_expr(has_dlse):
                    value = value - fx.Float32(Vec(view(DLSE, row).load())[0])
                view(Delta, row).store(Vec.from_elements([value], fx.Float32))
                if const_expr(write_sink):
                    sink = fx.Float32(Vec(view(Sink, head).load())[0])
                    lse = fx.Float32(Vec(view(LSE, row).load())[0])
                    valid = (lse > fx.Float32(float("-inf"))) & (
                        lse < fx.Float32(float("inf"))
                    )
                    mass = fx.exp2((sink - lse) * fx.Float32(LOG2E), fastmath="afn")
                    grad = fx.Float32(
                        valid.select((fx.Float32(0.0) - value) * mass, fx.Float32(0.0))
                    )
                    view(DSink, row).store(Vec.from_elements([grad], fx.Float32))

    @flyc.jit
    def launch(
        O: fx.Pointer,
        DO: fx.Pointer,
        LSE: fx.Pointer,
        DLSE: fx.Pointer,
        Sink: fx.Pointer,
        Delta: fx.Pointer,
        DSink: fx.Pointer,
        sq: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        dense_delta_kernel(O, DO, LSE, DLSE, Sink, Delta, DSink, sq).launch(
            grid=(fx.Int64((sq + 3) // 4) * heads * fx.Int64(batch), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    return launch


@functools.lru_cache(maxsize=256)
def build_dense_bwd(
    heads: int,
    kv_heads: int,
    d: int,
    dv: int,
    dtype: torch.dtype,
    scale: float,
    dropout: float,
    forward_m: int,
    forward_n: int,
    has_left: bool,
    has_right: bool,
    has_prefix: bool,
    has_bias: bool,
    alibi: bool,
    vertical: bool,
    padded_q: bool,
    padded_k: bool,
    write_dbias: bool,
    write_dslopes: bool,
    kv: bool,
    device_index: int,
):
    elem = torch_to_fx_dtype(dtype)
    fp32 = dtype == torch.float32
    groups = heads // kv_heads
    # Forward accumulators distribute each row over 64 / MFMA_M lanes.
    lanes = 64 // forward_m
    q_tiles, v_tiles = d // 16, dv // 16
    # Keep the loop state a tuple even for a single 16-wide dQ fragment.
    g_tiles = max(2, q_tiles + (v_tiles if kv else 0))
    slope_grad = write_dslopes and not kv
    owners = kv_heads if kv else heads
    keep = math.floor(255 * (1 - dropout))
    rp = 1 / (1 - dropout)

    @fx.struct
    class Transpose:
        ds: fx.Array[elem, 256, 16]
        p: fx.Array[elem, 256, 16]

    @flyc.kernel(known_block_size=[64, 1, 1])
    def dense_bwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        DO: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        Seed: fx.Pointer,
        Bias: fx.Pointer,
        Slopes: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        DQ: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        DB: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
        left: fx.Int32,
        right: fx.Int32,
        prefix: fx.Int32,
        bs_b: fx.Int64,
        bs_h: fx.Int64,
        bs_q: fx.Int64,
        bs_k: fx.Int64,
    ):
        def read(ptr, idx, ty=fx.Float32):
            return Vec(_bwd_view(ptr, idx, 1, ty).load())[0]

        def read4(ptr, idx):
            return Vec(_bwd_view(ptr, idx, 4, elem).load())

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        def imax(a, b):
            return fx.Int32((a > b).select(a, b))

        lane = fx.Int32(gpu.thread_idx.x)
        lm = lane % 16
        g = lane // 16
        block = fx.Int32(gpu.block_idx.x)
        tiles = ((sk if kv else sq) + 15) // 16
        batch = (block // tiles) // owners
        owner = (block // tiles) % owners
        start = (block % tiles) * 16
        zero = fx.Int32(0)
        fzero = fx.Float32(0.0)
        zeros = Vec.filled(4, 0.0, fx.Float32)

        def length(ptr, limit):
            size = read(ptr, batch + 1, fx.Int64) - read(ptr, batch, fx.Int64)
            return imax(zero, imin(fx.Int32(size), limit))

        q_len, k_len = sq, sk
        if const_expr(padded_q):
            q_len = length(CuQ, sq)
        if const_expr(padded_k):
            k_len = length(CuK, sk)

        if const_expr(kv):
            exchange = fx.SharedAllocator().allocate(Transpose).peek()
            kh = owner
            steps = ((q_len + 15) // 16) * groups
            size = sk
        else:
            kh = owner // groups
            steps = (k_len + 15) // 16
            size = sq

        if const_expr(dropout > 0):
            seed = read(Seed, 0, fx.Int64)
            offset_rng = read(Seed, 1, fx.Int64)

        atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 4 if fp32 else 16, elem))
        a_reg = fx.make_rmem_tensor(1 if fp32 else 4, elem)
        b_reg = fx.make_rmem_tensor(1 if fp32 else 4, elem)
        c_reg = fx.make_rmem_tensor(4, fx.Float32)

        def mma(a, b, c):
            c_reg.store(c)
            if const_expr(fp32):
                # Each lane owns four matching products. FP32 MFMA consumes
                # one per instruction while retaining the same output layout.
                for i in range_constexpr(4):
                    a_reg[0] = a[i]
                    b_reg[0] = b[i]
                    fx.gemm(atom, c_reg, a_reg, b_reg, c_reg)
            else:
                a_reg.store(a)
                b_reg.store(b)
                fx.gemm(atom, c_reg, a_reg, b_reg, c_reg)
            return Vec(c_reg.load())

        def dot(a, a_off, b, b_off, count):
            acc = zeros
            for j in range_constexpr(count):
                col = fx.Int64(j * 16 + 4 * g)
                acc = mma(read4(a, a_off + col), read4(b, b_off + col), acc)
            return acc

        def token(idx, size, n_head, head):
            return (
                fx.Int64(batch) * fx.Int64(size) + fx.Int64(idx)
            ) * n_head + fx.Int64(head)

        def transposed(ptr, base, length_, size_, nh, hd, width, col):
            vals = []
            for i in range_constexpr(4):
                idx = imin(base + 4 * g + i, imax(zero, length_ - 1))
                val = read(
                    ptr, token(idx, size_, nh, hd) * width + fx.Int64(lm + col), elem
                )
                vals.append(val)
            return Vec.from_elements(vals, elem)

        def exchange_tile(ptr, vals):
            # Lane lm writes four scores of query lm. The same lane reads
            # four queries at key lm for the transposed product.
            fx.make_view(ptr + lm * 16 + 4 * g, fx.make_layout(4, 1)).store(vals)
            gpu.barrier()
            trans = Vec(
                fx.make_view(ptr + 4 * g * 16 + lm, fx.make_layout(4, 16)).load()
            )
            gpu.barrier()
            return trans

        def write_param_grad(row, key, grad):
            idx = row * fx.Int64(sk) + fx.Int64(key)
            _bwd_view(DB, idx, 1, fx.Float32).store(
                Vec.from_elements([grad], fx.Float32)
            )

        init = [zeros for _ in range_constexpr(g_tiles)]
        if const_expr(slope_grad):
            init += [fzero, fzero, fzero]
        for step, state in range(zero, steps, fx.Int32(1), init=init):
            step = fx.Int32(step)
            acc = [Vec(state[i]) for i in range_constexpr(g_tiles)]
            if const_expr(slope_grad):
                dp_sum = fx.Float32(state[g_tiles])
                dp_pos = fx.Float32(state[g_tiles + 1])
                p_pos = fx.Float32(state[g_tiles + 2])
            if const_expr(kv):
                q0 = (step // groups) * 16
                k0 = start
                head = kh * groups + step % groups
            else:
                q0 = start
                k0 = step * 16
                head = owner
            bh = fx.Int64(batch) * heads + fx.Int64(head)
            qi = q0 + lm
            qi_safe = imin(qi, imax(zero, q_len - 1))
            ki_safe = imin(k0 + lm, imax(zero, k_len - 1))
            q_tok = token(qi_safe, sq, heads, head)
            k_tok = token(ki_safe, sk, kv_heads, kh)
            scores = dot(K, k_tok * d, Q, q_tok * d, q_tiles)
            dp = dot(V, k_tok * dv, DO, q_tok * dv, v_tiles)
            row = bh * fx.Int64(sq) + fx.Int64(qi_safe)
            logsum = fx.Float32(read(LSE, row))
            delta = fx.Float32(read(Delta, row))
            center = qi + k_len - q_len
            if const_expr(alibi):
                slope = fx.Float32(read(Slopes, bh))
            if const_expr(dropout > 0):
                words, index = _dropout_words(
                    seed, offset_rng, row, k0 + g * 4, sk, forward_n, lanes
                )
                word = _dropout_word(words, index)
            ds, prob = [], []
            for i in range_constexpr(4):
                key = k0 + 4 * g + i
                valid = (
                    (qi < q_len) & (key < k_len) & (logsum != fx.Float32(float("-inf")))
                )
                if const_expr(has_right):
                    valid = valid & (key <= center + right)
                if const_expr(has_left):
                    inside = key >= center - left
                    if const_expr(has_prefix):
                        inside = inside | (
                            (key < prefix) & (qi < k_len) & (left + 1 < k_len)
                        )
                    valid = valid & inside
                score = fx.Float32(scores[i]) * fx.Float32(scale)
                if const_expr(has_bias):
                    index = (
                        fx.Int64(batch) * bs_b
                        + fx.Int64(head) * bs_h
                        + fx.Int64(qi_safe) * bs_q
                        + fx.Int64(imin(key, sk - 1)) * bs_k
                    )
                    score = score + fx.Float32(read(Bias, index))
                if const_expr(alibi):
                    dist = key if vertical else zero - imax(key - center, center - key)
                    score = score + slope * fx.Float32(dist)
                arg = valid.select(
                    (score - logsum) * fx.Float32(LOG2E), fx.Float32(float("-inf"))
                )
                p = fx.Float32(fx.exp2(fx.Float32(arg), fastmath="afn"))
                factor = fx.Float32(1.0)
                if const_expr(dropout > 0):
                    byte = (word >> fx.Int32(8 * i)) & fx.Int32(255)
                    factor = fx.Float32((byte <= keep).select(fx.Float32(rp), fzero))
                grad = fx.Float32(
                    valid.select(p * (fx.Float32(dp[i]) * factor - delta), fzero)
                )
                if const_expr(not kv and write_dbias):  # noqa: SIM102
                    if (qi < q_len) & (key < k_len):
                        write_param_grad(row, key, grad)
                if const_expr(slope_grad):
                    # Accumulate position moments in FP32. The usual
                    # rounded O dot dO is too noisy when weighted by Sk.
                    value = fx.Float32(
                        valid.select(p * fx.Float32(dp[i]) * factor, fzero)
                    )
                    dp_sum = dp_sum + value
                    dp_pos = dp_pos + value * fx.Float32(dist)
                    p_pos = p_pos + p * fx.Float32(dist)
                ds.append(grad)
                prob.append(p * factor)
            weights = Vec.from_elements(ds, fx.Float32)
            if const_expr(not fp32):
                weights = weights.to(elem)
            if const_expr(kv):
                weights = exchange_tile(exchange.ds.ptr, weights)
                p_t = Vec.from_elements(prob, fx.Float32)
                if const_expr(not fp32):
                    p_t = p_t.to(elem)
                p_t = exchange_tile(exchange.p.ptr, p_t)
                for j in range_constexpr(q_tiles):
                    a = transposed(Q, q0, q_len, sq, heads, head, d, j * 16)
                    acc[j] = mma(a, weights, acc[j])
                for j in range_constexpr(v_tiles):
                    a = transposed(DO, q0, q_len, sq, heads, head, dv, j * 16)
                    acc[q_tiles + j] = mma(a, p_t, acc[q_tiles + j])
            else:
                for j in range_constexpr(q_tiles):
                    a = transposed(K, k0, k_len, sk, kv_heads, kh, d, j * 16)
                    acc[j] = mma(a, weights, acc[j])
            if const_expr(slope_grad):
                acc += [dp_sum, dp_pos, p_pos]
            result = yield acc

        def store_grad(ptr, tok, width, count, offset, mul):
            multiplier = Vec.filled(4, mul, fx.Float32)
            for j in range_constexpr(count):
                val = Vec(result[j + offset]) * multiplier
                if const_expr(not fp32):
                    val = val.to(elem)
                _bwd_view(ptr, tok * width + fx.Int64(16 * j + 4 * g), 4, elem).store(
                    val
                )

        if const_expr(slope_grad):
            moments = []
            for i in range_constexpr(3):
                value = fx.Float32(result[g_tiles + i])
                for sh in (16, 32):
                    value = value + value.shuffle_xor(fx.Int32(sh), fx.Int32(64))
                moments.append(value)
            if ((start + lm) < q_len) & (g == 0):
                idx = (fx.Int64(batch) * heads + fx.Int64(owner)) * fx.Int64(
                    sq
                ) + fx.Int64(start + lm)
                _bwd_view(DB, idx * 4, 4, fx.Float32).store(
                    Vec.from_elements(moments + [fzero], fx.Float32)
                )

        if start + lm < size:
            if const_expr(kv):
                tok = token(start + lm, sk, kv_heads, owner)
                store_grad(DK, tok, d, q_tiles, 0, scale)
                store_grad(DV, tok, dv, v_tiles, q_tiles, 1.0)
            else:
                tok = token(start + lm, sq, heads, owner)
                store_grad(DQ, tok, d, q_tiles, 0, scale)

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        DO: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        Seed: fx.Pointer,
        Bias: fx.Pointer,
        Slopes: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        DQ: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        DB: fx.Pointer,
        sq: fx.Int32,
        sk: fx.Int32,
        left: fx.Int32,
        right: fx.Int32,
        prefix: fx.Int32,
        bs_b: fx.Int64,
        bs_h: fx.Int64,
        bs_q: fx.Int64,
        bs_k: fx.Int64,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        tiles = ((sk if kv else sq) + 15) // 16
        grid = (fx.Int64(tiles) * owners * fx.Int64(batch), 1, 1)
        dense_bwd_kernel(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            Seed,
            Bias,
            Slopes,
            CuQ,
            CuK,
            DQ,
            DK,
            DV,
            DB,
            sq,
            sk,
            left,
            right,
            prefix,
            bs_b,
            bs_h,
            bs_q,
            bs_k,
        ).launch(grid=grid, block=(64, 1, 1), stream=stream)

    return launch
