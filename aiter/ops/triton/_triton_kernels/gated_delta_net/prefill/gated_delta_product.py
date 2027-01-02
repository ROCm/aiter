# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaProduct prefill kernels that process one sequence in parallel.

For each token, the state ``S`` [V, K] of a head decays one time. Then it gets
``N_UPDATES`` updates ``S += beta * (v - S k) k^T``. The output is ``scale * S q``.

Each update is linear in ``S``. Thus a run of tokens is an affine map
``S^T -> A S^T + B``. Each output in the run is ``p S^T + r``, where ``S`` is the state
at the start of the run. The kernels use this to process all runs at the same time:

1. ``_gdp_solve_kernel`` makes the matrices of each chunk of ``BLOCK`` updates.
2. ``_gdp_run_kernel`` makes ``A``, ``B``, ``p`` and ``r`` of each run.
3. ``_gdp_chain_kernel`` makes the state at the start of each run and the final state.
4. ``_gdp_output_kernel`` makes ``p S^T + r``, then an optional gate and RMSNorm.

Intermediate tensors are FP32. A product uses each FP32 matrix as two BF16 matrices,
the rounded value and the remainder, because the BF16 matrix instructions are faster.
"""

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.activation import _silu
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_gdp_solve_repr = make_kernel_repr(
    "_gdp_solve_kernel", ["H", "N_UPDATES", "K", "BLOCK"]
)
_gdp_run_repr = make_kernel_repr(
    "_gdp_run_kernel", ["H", "N_UPDATES", "K", "V", "BLOCK", "NUM_XCDS"]
)
_gdp_chain_repr = make_kernel_repr("_gdp_chain_kernel", ["H", "K", "V", "BV"])
_gdp_output_repr = make_kernel_repr(
    "_gdp_output_kernel", ["H", "K", "V", "BM", "HAS_GATE", "HAS_NORM"]
)


@triton.jit
def _split_even_odd(x):
    """[2 B, M, N] -> the even and the odd blocks, each [B, M, N]."""
    B: tl.constexpr = x.shape[0] // 2
    x = tl.reshape(x, (B, 2, x.shape[1], x.shape[2]))
    return tl.split(tl.permute(x, (0, 2, 3, 1)))


@triton.jit
def _split_even_odd_1d(x, B: tl.constexpr, N: tl.constexpr):
    """[2 B N] -> the values of the even and the odd blocks, each [B, N]."""
    return tl.split(tl.permute(tl.reshape(x, (B, 2, N)), (0, 2, 1)))


@triton.jit
def _transpose(x):
    return tl.permute(x, (0, 2, 1))


@triton.jit
def _split_bf16(x):
    """An FP32 matrix as two BF16 matrices: the rounded value and the remainder."""
    high = x.to(tl.bfloat16)
    return high, (x - high.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _dot_split(a_high, a_low, b_high, b_low):
    """The product of two split matrices. The product of the remainders is too small."""
    x = tl.dot(a_high, b_low)
    x = tl.dot(a_low, b_high, x)
    return tl.dot(a_high, b_high, x)


@triton.jit
def _lower_blocks(a, b, c):
    """[B, 2 N, 2 N] with ``a`` and ``b`` on the diagonal and ``c`` below them."""
    x = tl.join(tl.join(a, tl.zeros_like(a)), tl.join(c, b))  # [B, N, N, col, row]
    N: tl.constexpr = a.shape[1] * 2
    return tl.reshape(tl.permute(x, (0, 4, 1, 3, 2)), (a.shape[0], N, N))


@triton.jit(repr=_gdp_solve_repr, do_not_specialize_on_alignment=["chunks_ptr"])
def _gdp_solve_kernel(
    q_ptr,
    k_ptr,
    g_ptr,
    beta_ptr,
    chunks_ptr,
    y_ptr,
    z_ptr,
    d_ptr,
    scale,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    G_STRIDE: tl.constexpr,
    BETA_STRIDE: tl.constexpr,
    H: tl.constexpr,
    N_UPDATES: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    BQ: tl.constexpr,
):
    """The matrices of one chunk and head that do not depend on the state."""
    program = tl.program_id(0)
    chunk, head = program // H, program % H
    first = tl.load(chunks_ptr + chunk * 3)
    end = tl.load(chunks_ptr + chunk * 3 + 1)
    start = tl.load(chunks_ptr + chunk * 3 + 2) * BLOCK

    # The decay of a token is part of its first update. Updates after the end of the
    # run repeat the last token with beta = 0.
    step = start + tl.arange(0, BLOCK)
    token, update = first + step // N_UPDATES, step % N_UPDATES
    live = token < end
    token = tl.minimum(token, end - 1).to(tl.int64)
    g = tl.load(g_ptr + token * G_STRIDE + head)
    g = tl.where(live & (update == 0), g, 0.0)
    beta = tl.load(beta_ptr + token * BETA_STRIDE + update * H + head)
    beta = tl.where(live, beta, 0.0)
    cum = tl.cumsum(g, axis=0)
    total = tl.sum(g, axis=0)

    # Four blocks of 16 updates.
    ob, oi, ok = tl.arange(0, 4), tl.arange(0, 16), tl.arange(0, K)
    oq = tl.arange(0, BQ)
    step = start + ob[:, None] * 16 + oi[None, :]
    token = tl.minimum(first + step // N_UPDATES, end - 1).to(tl.int64)
    row = k_ptr + token * K_STRIDE + (step % N_UPDATES * H + head) * K
    k = tl.load(row[:, :, None] + ok[None, None, :])

    # Two updates in sibling blocks of 2^level have that bit as their first difference.
    apart = (oi[:, None] ^ oi[None, :])[None, :, :]
    below = (oi[:, None] > oi[None, :])[None, :, :]
    # x is the inverse of 1 + tril(beta_i n_i n_j k_i k_j^T, -1), where n = 1 / |k|.
    # The loop joins its diagonal blocks of b updates to blocks of 2 b with x - x t x.
    t = tl.dot(k, _transpose(k))
    n = tl.rsqrt(tl.sum(tl.where(apart == 0, t, 0.0), axis=2) + 1e-6)
    left = tl.reshape(beta, (4, 16)) * n
    t = tl.where(below, t * left[:, :, None] * n[:, None, :], 0.0)
    x = tl.where(apart == 0, 1.0, 0.0) - tl.where(apart == 1, t, 0.0)
    for level in tl.static_range(1, 4):
        join = tl.where((apart >> level) == 1, t, 0.0)
        x -= tl.dot(x, tl.dot(join, x))
    # Join the blocks of 16 in pairs, then the two blocks of 32.
    n = tl.reshape(n, (BLOCK,))
    left = tl.reshape(left, (BLOCK,))
    k_a, k_b = _split_even_odd(k)
    x_a, x_b = _split_even_odd(x)
    n_a, n_b = _split_even_odd_1d(n, 2, 16)
    _, left_b = _split_even_odd_1d(left, 2, 16)
    t = tl.dot(k_b, _transpose(k_a)) * left_b[:, :, None] * n_a[:, None, :]
    x = _lower_blocks(x_a, x_b, -tl.dot(x_b, tl.dot(t, x_a)))
    k_a, k_b = _split_even_odd(tl.reshape(k, (2, 32, K)))
    x_a, x_b = _split_even_odd(x)
    n_a, n_b = _split_even_odd_1d(n, 1, 32)
    _, left_b = _split_even_odd_1d(left, 1, 32)
    t = tl.dot(k_b, _transpose(k_a)) * left_b[:, :, None] * n_a[:, None, :]
    x_c = -tl.dot(x_b, tl.dot(t, x_a))

    # y = n x beta D_end / D, where D is the decay from the start of the chunk. The
    # residuals w add k^T y w to the state.
    beta_a, beta_b = _split_even_odd_1d(beta, 1, 32)
    cum_a, cum_b = _split_even_odd_1d(cum, 1, 32)
    y_a = (beta_a * tl.exp(total - cum_a))[:, None, :]
    y_b = (beta_b * tl.exp(total - cum_b))[:, None, :]
    place = program.to(tl.int64)
    o = tl.arange(0, 32)
    at = y_ptr + place * (BLOCK * BLOCK) + (o[:, None] * BLOCK + o[None, :])[None, :, :]
    tl.store(at, n_a[:, :, None] * x_a * y_a)
    tl.store(at + 32, tl.zeros([1, 32, 32], dtype=tl.float32))
    tl.store(at + 32 * BLOCK, n_b[:, :, None] * x_c * y_a)
    tl.store(at + 32 * BLOCK + 32, n_b[:, :, None] * x_b * y_b)

    # The tokens that have their last update in this chunk.
    tq = start // N_UPDATES + oq
    live_q = (tq < (start + BLOCK) // N_UPDATES) & (first + tq < end)
    token = tl.minimum(first + tq, end - 1).to(tl.int64)
    row = q_ptr + token * Q_STRIDE + head * K
    q = tl.load(row[None, :, None] + ok[None, None, :])
    q_fp32 = tl.reshape(q, (BQ, K)).to(tl.float32)
    m = tl.rsqrt(tl.sum(q_fp32 * q_fp32, axis=1) + 1e-6) * scale
    last = tq * N_UPDATES + N_UPDATES - 1 - start
    # A token that started in the previous chunk decayed there.
    g = tl.load(g_ptr + token * G_STRIDE + head)
    g = tl.where(live_q & (tq * N_UPDATES >= start), g, 0.0)
    cum_q = tl.cumsum(g, axis=0)
    # Defined before the products it scales, so that LLVM keeps it as the first factor.
    # gfx950 does not support a swapped second factor in packed FP32 products.
    ends = (m * tl.exp(cum_q))[None, :, None]
    # z = m tril(q k^T) n x beta D_q / D, where m = scale / |q| and D_q is the decay at
    # the end of a token. The residuals w add z w to the outputs.
    causal_a = (o[None, :] <= last[:, None])[None, :, :]
    causal_b = (o[None, :] + 32 <= last[:, None])[None, :, :]
    c_a = tl.where(causal_a, tl.dot(q, _transpose(k_a)) * n_a[:, None, :], 0.0)
    c_b = tl.where(causal_b, tl.dot(q, _transpose(k_b)) * n_b[:, None, :], 0.0)
    z_a = tl.dot(c_a, x_a) + tl.dot(c_b, x_c)
    z_b = tl.dot(c_b, x_b)
    if total > -80.0:
        z_a = ends * z_a * (beta_a * tl.exp(-cum_a))[:, None, :]
        z_b = ends * z_b * (beta_b * tl.exp(-cum_b))[:, None, :]
    else:
        # One factor alone can overflow or become zero. Each token decides from its
        # own decay, so that the tokens after it do not change its bits.
        fits = (cum_q > -80.0)[None, :, None]
        whole = m[None, :, None] * tl.exp(cum_q[None, :, None] - cum_a[:, None, :])
        split = ends * z_a * (beta_a * tl.exp(-cum_a))[:, None, :]
        z_a = tl.where(fits, split, z_a * whole * beta_a[:, None, :])
        whole = m[None, :, None] * tl.exp(cum_q[None, :, None] - cum_b[:, None, :])
        split = ends * z_b * (beta_b * tl.exp(-cum_b))[:, None, :]
        z_b = tl.where(fits, split, z_b * whole * beta_b[:, None, :])
    at = z_ptr + place * (BQ * BLOCK) + (oq[:, None] * BLOCK + o[None, :])[None, :, :]
    tl.store(at, tl.where(causal_a, z_a, 0.0))
    tl.store(at + 32, tl.where(causal_b, z_b, 0.0))
    # The residuals are w = v - n D k S^T. The state S adds m D_q q S^T to the outputs.
    at = d_ptr + place * (BLOCK + 2 * BQ)
    tl.store(at + tl.arange(0, BLOCK), n * tl.exp(cum))
    tl.store(at + BLOCK + oq, m * tl.exp(cum_q))
    tl.store(at + BLOCK + BQ, tl.exp(total))


@triton.jit
def _load_chunk(
    q_ptr,
    k_ptr,
    v_ptr,
    y_ptr,
    z_ptr,
    d_ptr,
    first,
    end,
    chunk,
    head,
    place,
    is_constant,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    H: tl.constexpr,
    N_UPDATES: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
    BQ: tl.constexpr,
):
    """k, v and q of one chunk and its matrices from ``_gdp_solve_kernel``."""
    o, ok, ov = tl.arange(0, BLOCK), tl.arange(0, K), tl.arange(0, V)
    oq = tl.arange(0, BQ)
    step = chunk * BLOCK + o
    token = tl.minimum(first + step // N_UPDATES, end - 1).to(tl.int64)
    column = step % N_UPDATES * H + head
    k = tl.load((k_ptr + token * K_STRIDE + column * K)[:, None] + ok[None, :])
    if is_constant:
        v = tl.load((v_ptr + token * V_STRIDE + column * V)[:, None] + ov[None, :])
    else:
        v = tl.zeros([BLOCK, V], dtype=tl.bfloat16)
    token = tl.minimum(first + (chunk * BLOCK) // N_UPDATES + oq, end - 1).to(tl.int64)
    q = tl.load((q_ptr + token * Q_STRIDE + head * K)[:, None] + ok[None, :])
    y = tl.load(y_ptr + place * (BLOCK * BLOCK) + o[:, None] * BLOCK + o[None, :])
    z = tl.load(z_ptr + place * (BQ * BLOCK) + oq[:, None] * BLOCK + o[None, :])
    d = d_ptr + place * (BLOCK + 2 * BQ)
    keep = tl.load(d + BLOCK + BQ)
    return k, v, q, y, z, tl.load(d + o), tl.load(d + BLOCK + oq), keep


@triton.jit(
    repr=_gdp_run_repr,
    do_not_specialize=["num_run_heads", "num_tokens"],
    do_not_specialize_on_alignment=["runs_ptr", "state_indices_ptr"],
)
def _gdp_run_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    runs_ptr,
    y_ptr,
    z_ptr,
    d_ptr,
    a_ptr,
    b_ptr,
    p_ptr,
    r_ptr,
    states_ptr,
    state_indices_ptr,
    state_stride,
    num_run_heads,
    num_tokens,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    H: tl.constexpr,
    N_UPDATES: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BLOCK: tl.constexpr,
    BQ: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    RUN_COLUMNS: tl.constexpr,
):
    """V columns of [A | B] of one run and head: K // V parts of A, or B.

    The first run of a sequence has only the B part. It starts from the state, so that
    B is the next state and r is the output.
    """
    # The parts of a run are NUM_XCDS programs apart, so that they use the same L2.
    PARTS: tl.constexpr = K // V + 1
    pid = tl.program_id(0)
    part = (pid // NUM_XCDS) % PARTS
    run_head = pid // (NUM_XCDS * PARTS) * NUM_XCDS + pid % NUM_XCDS
    if run_head >= num_run_heads:
        return
    run, head = run_head // H, run_head % H
    runs_ptr += run * RUN_COLUMNS
    first, end = tl.load(runs_ptr), tl.load(runs_ptr + 1)
    base, own_map = tl.load(runs_ptr + 3), tl.load(runs_ptr + 4)
    snapshot_after = tl.load(runs_ptr + 5)
    is_first = tl.load(runs_ptr + 6) != 0
    num_chunks = tl.cdiv((end - first) * N_UPDATES, BLOCK)
    is_constant = part == PARTS - 1
    if is_first and not is_constant:
        return
    ok, ov, oq = tl.arange(0, K), tl.arange(0, V), tl.arange(0, BQ)
    out_row = head.to(tl.int64) * num_tokens + first
    place = (own_map * H + head).to(tl.int64) * K + ok[:, None]

    s = tl.where((ok[:, None] == ov[None, :] + part * V) & (not is_constant), 1.0, 0.0)
    if is_first:
        index = tl.load(state_indices_ptr + tl.load(runs_ptr + 2)).to(tl.int64)
        if index >= 0:
            at = index * state_stride + head * (V * K) + ok[:, None] + ov[None, :] * K
            s = tl.load(states_ptr + at).to(tl.float32)
    k, v, q, y, z, decay, decay_q, keep = _load_chunk(
        q_ptr, k_ptr, v_ptr, y_ptr, z_ptr, d_ptr, first, end, 0, head,
        (base * H + head).to(tl.int64), is_constant,
        Q_STRIDE, K_STRIDE, V_STRIDE, H, N_UPDATES, K, V, BLOCK, BQ,
    )  # fmt: skip
    for c in range(num_chunks):
        s_high, s_low = _split_bf16(s)
        w = tl.dot(k, s_high, tl.dot(k, s_low))
        w_high, w_low = _split_bf16(v.to(tl.float32) - w * decay[:, None])
        out = tl.dot(q, s_high, tl.dot(q, s_low)) * decay_q[:, None]
        z_high, z_low = _split_bf16(z)
        out += _dot_split(z_high, z_low, w_high, w_low)
        y_high, y_low = _split_bf16(y)
        u_high, u_low = _split_bf16(_dot_split(y_high, y_low, w_high, w_low))
        k_t = tl.trans(k)
        s = tl.dot(k_t, u_high, tl.dot(k_t, u_low, s * keep))

        # The tokens that have their last update in this chunk.
        tq = (c * BLOCK) // N_UPDATES + oq
        live = (tq < ((c + 1) * BLOCK) // N_UPDATES) & (first + tq < end)
        at = (out_row + tq)[:, None]
        if is_constant:
            tl.store(r_ptr + at * V + ov[None, :], out, mask=live[:, None])
        else:
            tl.store(p_ptr + at * K + part * V + ov[None, :], out, mask=live[:, None])
        # Load the next chunk only now: with two chunks in registers, only one wave
        # would fit on a SIMD.
        c1 = tl.minimum(c + 1, num_chunks - 1)
        k, v, q, y, z, decay, decay_q, keep = _load_chunk(
            q_ptr, k_ptr, v_ptr, y_ptr, z_ptr, d_ptr, first, end, c1, head,
            ((base + c1) * H + head).to(tl.int64), is_constant,
            Q_STRIDE, K_STRIDE, V_STRIDE, H, N_UPDATES, K, V, BLOCK, BQ,
        )  # fmt: skip
        if c + 1 == snapshot_after:
            before = place - H * K
            if is_constant:
                tl.store(b_ptr + before * V + ov[None, :], s)
            else:
                tl.store(a_ptr + before * K + part * V + ov[None, :], s)
    if is_constant:
        tl.store(b_ptr + place * V + ov[None, :], s)
    else:
        tl.store(a_ptr + place * K + part * V + ov[None, :], s)


@triton.jit(
    repr=_gdp_chain_repr,
    do_not_specialize_on_alignment=[
        "state_indices_ptr",
        "maps_ptr",
        "first_maps_ptr",
        "snapshot_maps_ptr",
        "snapshot_indices_ptr",
    ],
)
def _gdp_chain_kernel(
    a_ptr,
    b_ptr,
    s_ptr,
    states_ptr,
    state_indices_ptr,
    maps_ptr,
    first_maps_ptr,
    snapshot_maps_ptr,
    snapshot_indices_ptr,
    state_stride,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    """The state at the start of each run and the final state, for BV rows of a state.

    ``maps_ptr[m]`` is the run of map m, or -1 when the map goes only to a snapshot.
    The state before map ``snapshot_maps_ptr[i]`` is a snapshot of sequence i too.
    """
    program = tl.program_id(0)
    block = program % (V // BV)
    head = program // (V // BV) % H
    sequence = program // (V // BV * H)
    index = tl.load(state_indices_ptr + sequence).to(tl.int64)
    first = tl.load(first_maps_ptr + sequence)
    end = tl.load(first_maps_ptr + sequence + 1)
    snapshot = tl.load(snapshot_maps_ptr + sequence)
    if index < 0:
        return
    ok, ov = tl.arange(0, K), block * BV + tl.arange(0, BV)
    # The state is [V, K] in memory. Here it is [K, BV].
    part = head * (V * K) + ok[:, None] + ov[None, :] * K
    s = tl.load(states_ptr + index * state_stride + part).to(tl.float32)
    copy = tl.load(snapshot_indices_ptr + sequence).to(tl.int64) * state_stride
    copy = states_ptr + copy + part
    if first < end:
        # The maps of the first run have no A: their B is the state.
        known = first + (tl.load(maps_ptr + first) < 0).to(tl.int32)
        place = (first * H + head).to(tl.int64) * K + ok[:, None]
        a = tl.zeros([K, K], dtype=tl.float32)
        b = tl.load(b_ptr + place * V + ov[None, :])
        for m in range(first, end):
            # Load the next map before the product, to hide its latency.
            after = (tl.minimum(m + 1, end - 1) * H + head).to(tl.int64)
            after = after * K + ok[:, None]
            a1 = tl.load(a_ptr + after * K + ok[None, :], mask=m + 1 > known, other=0.0)
            b1 = tl.load(b_ptr + after * V + ov[None, :])
            run = tl.load(maps_ptr + m)
            if m == snapshot:
                tl.store(copy, s)
            if run >= 0:
                before = (run * H + head).to(tl.int64) * K + ok[:, None]
                tl.store(s_ptr + before * V + ov[None, :], s)
            a_high, a_low = _split_bf16(a)
            s_high, s_low = _split_bf16(s)
            mapped = _dot_split(a_high, a_low, s_high, s_low) + b
            if run < 0:
                tl.store(copy, mapped)
            s = tl.where(run < 0, s, mapped)
            a, b = a1, b1
    if snapshot == end:
        tl.store(copy, s)
    tl.store(states_ptr + index * state_stride + part, s)


@triton.jit(
    repr=_gdp_output_repr,
    do_not_specialize=["num_tokens"],
    do_not_specialize_on_alignment=["runs_ptr", "blocks_ptr", "state_indices_ptr"],
)
def _gdp_output_kernel(
    p_ptr,
    r_ptr,
    s_ptr,
    runs_ptr,
    blocks_ptr,
    state_indices_ptr,
    gate_ptr,
    norm_weight_ptr,
    o_ptr,
    num_tokens,
    norm_eps,
    GATE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BM: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_NORM: tl.constexpr,
    RUN_COLUMNS: tl.constexpr,
):
    """``p S^T + r`` of BM tokens and one head, times SiLU(gate), then RMSNorm."""
    program = tl.program_id(0)
    block, head = program // H, program % H
    first, run = tl.load(blocks_ptr + block * 2), tl.load(blocks_ptr + block * 2 + 1)
    runs_ptr += run * RUN_COLUMNS
    end = tl.load(runs_ptr + 1)
    index = tl.load(state_indices_ptr + tl.load(runs_ptr + 2))
    is_first = tl.load(runs_ptr + 6) != 0  # Then r is the output.
    ot, ok, ov = tl.arange(0, BM), tl.arange(0, K), tl.arange(0, V)
    live = (first + ot < end)[:, None]
    place = (run * H + head).to(tl.int64)
    at = (head.to(tl.int64) * num_tokens + first + ot)[:, None]
    p = tl.load(p_ptr + at * K + ok[None, :], mask=live & (not is_first), other=0.0)
    r = tl.load(r_ptr + at * V + ov[None, :], mask=live, other=0.0)
    s = tl.load(s_ptr + (place * K + ok[:, None]) * V + ov[None, :])
    p_high, p_low = _split_bf16(p)
    s_high, s_low = _split_bf16(s)
    x = _dot_split(p_high, p_low, s_high, s_low) + r
    row = tl.minimum(first + ot, end - 1).to(tl.int64)[:, None]
    if HAS_GATE:
        gate = tl.load(gate_ptr + row * GATE_STRIDE + head * V + ov[None, :])
        x = x * _silu(gate.to(tl.float32))
    if HAS_NORM:
        weight = tl.load(norm_weight_ptr + head * V + ov).to(tl.float32)
        norm = tl.rsqrt(tl.sum(x * x, axis=1) / V + norm_eps)
        x = x * norm[:, None] * weight[None, :]
    x = x.to(tl.bfloat16)
    if index < 0:  # Padding.
        x = tl.zeros([BM, V], dtype=tl.bfloat16)
    tl.store(o_ptr + row * (H * V) + head * V + ov[None, :], x, mask=live)
