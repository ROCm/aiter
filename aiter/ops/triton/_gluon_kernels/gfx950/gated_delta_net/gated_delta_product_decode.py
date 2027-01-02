# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaProduct decode in one launch, gfx950.

One program has the state ``S [V, K]`` of one head of one sequence. For each token of
the sequence it does::

    S = exp(g) * S
    S = S + beta[n] * (v[n] - S k[n]) k[n]^T    for n = 0 .. N - 1
    o = scale * S q

First the warps do the convolution of q, k and v. With k and v multiplied by sqrt(beta),
an update is ``S + (v - S k) k^T``. Thus only these vectors and exp(g) go through LDS,
one time. Then each lane has some columns of one row of S, and each product with S is a
sum in one warp.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.common.utils import softplus
from aiter.ops.triton._triton_kernels.common.activation import _silu_exp2_fast
from aiter.ops.triton._triton_kernels.common.rmsnorm import _inverse_rms
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_decode_repr = make_kernel_repr(
    "_gated_delta_product_decode_kernel", ["H", "N", "W", "NUM_WARPS"]
)


@gluon.constexpr_function
def _next_power_of_2(n):
    return 1 << (n - 1).bit_length()


@gluon.jit
def _taps(
    qkv_ptr,
    past_ptr,
    channel,
    token,
    qkv_stride,
    CHANNEL_STRIDE: gl.constexpr,
    TAP_STRIDE: gl.constexpr,
    W: gl.constexpr,
):
    """The four inputs of the convolution for the token of each row, its own last."""
    taps = ()
    for j in gl.static_range(4):
        new = qkv_ptr + (token + j - 3)[:, None] * qkv_stride + channel
        old = past_ptr + (token + j)[:, None] * TAP_STRIDE + channel * CHANNEL_STRIDE
        if j == 3:
            ptr = new
        elif W == 1:
            ptr = old
        else:
            ptr = gl.where((token + j >= 3)[:, None], new, old)
        taps = taps + (gl.load(ptr),)
    return taps


@gluon.jit
def _convolution(taps, weight):
    """Convolution and SiLU in fp32. Do not round these values to bf16: when one update
    removes a large value that the update before it wrote, the rounding error of the key
    stays in the state."""
    low = weight.to(gl.int32)
    high = (weight >> 32).to(gl.int32)
    acc = 0.0
    for j in gl.static_range(4):
        half = low if j < 2 else high
        bits = half << 16 if j % 2 == 0 else half & -65536
        acc = acc + taps[j].to(gl.float32) * bits.to(gl.float32, bitcast=True)
    return _silu_exp2_fast(acc)


@gluon.jit
def _store_tokens(
    conv_ptr,
    taps,
    channel,
    token,
    CHANNEL_STRIDE: gl.constexpr,
    TAP_STRIDE: gl.constexpr,
):
    """New convolution state: two tokens before the window, then the window."""
    ptr = conv_ptr + channel * CHANNEL_STRIDE
    gl.store(ptr + (token + 2)[:, None] * TAP_STRIDE, taps[3])
    for j in gl.static_range(2):
        gl.store(ptr + j * TAP_STRIDE, taps[j + 1], mask=(token == 0)[:, None])


@gluon.jit(
    repr=_decode_repr,
    do_not_specialize=["num_seqs", "num_tokens", "indices_stride"],
)
def _gated_delta_product_decode_kernel(
    qkv_ptr,  # [T, C]
    decay_ptr,  # [T, H]
    update_ptr,  # [T, H * N]
    a_log_ptr,  # [H]
    dt_bias_ptr,  # [H]
    conv_ptr,  # [S, C, >= W + 2]
    weight_ptr,  # [C], four bf16 values each
    state_ptr,  # [S, H, V, K]
    indices_ptr,  # [B, W]
    starts_ptr,  # [B + 1], or None: each sequence has W tokens
    accepted_ptr,  # [B] or None
    gate_ptr,  # [T, H, V] or None
    norm_ptr,  # [H, V] or None
    o_ptr,  # [T, H, V]
    num_seqs,
    num_tokens,
    log_decay_min,
    scale,
    eps,
    qkv_stride,
    decay_stride,
    update_stride,
    conv_stride,
    state_stride,
    indices_stride,
    gate_stride,
    H: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    W: gl.constexpr,
    FIRST_Q: gl.constexpr,  # First channel of q, of k and of v.
    FIRST_K: gl.constexpr,
    FIRST_V: gl.constexpr,
    HEAD_STEP: gl.constexpr,  # Vectors from one head or one update to the next.
    UPDATE_STEP: gl.constexpr,
    CHANNEL_STRIDE: gl.constexpr,
    TAP_STRIDE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # R rows for each token. Row 0 has q, and exp(g) in place of v. Row n has k and v of
    # update n - 1.
    R: gl.constexpr = _next_power_of_2(N + 1)
    TOKENS: gl.constexpr = _next_power_of_2(W)
    ROWS: gl.constexpr = R * TOKENS
    key_rows: gl.constexpr = gl.BlockedLayout(
        [1, K // 64], [1, 64], [NUM_WARPS, 1], [1, 0]
    )
    value_rows: gl.constexpr = gl.BlockedLayout(
        [1, V // 64], [1, 64], [NUM_WARPS, 1], [1, 0]
    )
    # Four columns are one 16-byte access of a lane.
    state_tile: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NUM_WARPS, 1], [1, 0])
    lds: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])

    pid = gl.program_id(0)
    seq = pid // H
    head = pid % H
    if starts_ptr is None:
        start = seq * W
        tokens = W
        end = num_seqs * W
    else:
        start = gl.load(starts_ptr + seq)
        tokens = gl.load(starts_ptr + seq + 1) - start
        end = gl.load(starts_ptr + num_seqs)
    slots = ()
    for t in gl.static_range(W):
        slot_t = gl.load(indices_ptr + seq * indices_stride + t)
        slots = slots + (slot_t.to(gl.int64),)
    first = 0
    slot = slots[0]
    if accepted_ptr is not None:
        first = gl.load(accepted_ptr + seq) - 1
        for t in gl.static_range(1, W):
            slot = gl.where(first == t, slots[t], slot)

    o_row = gl.arange(0, TOKENS, layout=gl.SliceLayout(1, value_rows))
    v_col = gl.arange(0, V, layout=gl.SliceLayout(0, value_rows))
    head_v = head * V + v_col
    o_ptrs = o_ptr + (start + o_row).to(gl.int64)[:, None] * (H * V) + head_v[None, :]
    is_token = (o_row < tokens)[:, None]
    if (slots[0] >= 0) & (slot >= 0) & (tokens > 0):
        s_row = gl.arange(0, V, layout=gl.SliceLayout(1, state_tile))
        s_col = gl.arange(0, K, layout=gl.SliceLayout(0, state_tile))
        states = state_ptr + (head * V + s_row)[:, None] * K + s_col[None, :]
        s = gl.load(states + slot * state_stride)

        # The convolution state is always in the first slot of the window.
        conv = conv_ptr + slots[0] * conv_stride
        past = conv + first * TAP_STRIDE
        tokens_ptr = qkv_ptr + start.to(gl.int64) * qkv_stride
        # A row without a token or an update uses the inputs of another row, and stores
        # the same values as that row.
        k_row = gl.arange(0, ROWS, layout=gl.SliceLayout(1, key_rows))
        k_token = gl.minimum(k_row // R, tokens - 1)
        part = gl.minimum(k_row % R, N)
        vector = head * HEAD_STEP + (part - 1) * UPDATE_STEP
        k_first = gl.where(part == 0, FIRST_Q + head * K, FIRST_K + vector * K)
        k_col = gl.arange(0, K, layout=gl.SliceLayout(0, key_rows))
        k_channel = k_first[:, None] + k_col[None, :]
        k_taps = _taps(
            tokens_ptr,
            past,
            k_channel,
            k_token,
            qkv_stride,
            CHANNEL_STRIDE,
            TAP_STRIDE,
            W,
        )
        k_weight = gl.load(weight_ptr + k_channel)
        v_row = gl.arange(0, ROWS, layout=gl.SliceLayout(1, value_rows))
        v_token = gl.minimum(v_row // R, tokens - 1)
        v_part = gl.minimum(gl.maximum(v_row % R, 1), N)
        v_first = FIRST_V + (head * HEAD_STEP + (v_part - 1) * UPDATE_STEP) * V
        v_channel = v_first[:, None] + v_col[None, :]
        v_taps = _taps(
            tokens_ptr,
            past,
            v_channel,
            v_token,
            qkv_stride,
            CHANNEL_STRIDE,
            TAP_STRIDE,
            W,
        )
        v_weight = gl.load(weight_ptr + v_channel)
        line = (start + k_token).to(gl.int64)
        logit = gl.load(
            gl.where(
                part == 0,
                decay_ptr + line * decay_stride + head,
                update_ptr + line * update_stride + vector,
            )
        ).to(gl.float32)

        g = softplus(logit + gl.load(dt_bias_ptr + head))
        g = gl.maximum(-gl.exp(gl.load(a_log_ptr + head)) * g, log_decay_min)
        decay = gl.exp(g)
        root_beta = gl.rsqrt(1.0 + gl.exp(-logit))
        k = _convolution(k_taps, k_weight)
        norm = gl.rsqrt(gl.sum(k * k, 1) + 1e-6)
        k = k * (norm * gl.where(part == 0, scale, root_beta))[:, None]
        v = _convolution(v_taps, v_weight)
        slice_rows: gl.constexpr = gl.SliceLayout(1, value_rows)
        decay = gl.convert_layout(decay, slice_rows, assert_trivial=True)
        root_beta = gl.convert_layout(root_beta, slice_rows, assert_trivial=True)
        v = gl.where((v_row % R == 0)[:, None], decay[:, None], v * root_beta[:, None])
        keys = gl.allocate_shared_memory(gl.float32, (ROWS, K), lds)
        values = gl.allocate_shared_memory(gl.float32, (ROWS, V), lds)
        keys.store(k)
        values.store(v)
        # After the barrier, all warps have read the convolution state.
        gl.barrier()
        _store_tokens(conv, k_taps, k_channel, k_token, CHANNEL_STRIDE, TAP_STRIDE)
        _store_tokens(conv, v_taps, v_channel, v_token, CHANNEL_STRIDE, TAP_STRIDE)

        o_col = gl.arange(0, TOKENS, layout=gl.SliceLayout(0, state_tile))[None, :]
        o = gl.zeros((V, TOKENS), gl.float32, state_tile)
        for t in gl.static_range(W):
            if t < tokens:
                s = s * values.slice(t * R, 1, 0).permute((1, 0)).load(state_tile)
                for n in gl.static_range(1, N + 1):
                    k_n = gl.sum(keys.slice(t * R + n, 1, 0).load(state_tile), 0)
                    v_n = values.slice(t * R + n, 1, 0).permute((1, 0)).load(state_tile)
                    rest = gl.sum(v_n, 1) - gl.sum(s * k_n[None, :], 1)
                    s = s + rest[:, None] * k_n[None, :]
                q = gl.sum(keys.slice(t * R, 1, 0).load(state_tile), 0)
                o = gl.where(o_col == t, gl.sum(s * q[None, :], 1)[:, None], o)
                if slots[t] >= 0:
                    gl.store(states + slots[t] * state_stride, s)

        o = gl.convert_layout(gl.permute(o, (1, 0)), value_rows)
        # If the line above can use this memory again, it needs one more barrier.
        keys._keep_alive()
        values._keep_alive()
        if gate_ptr is not None:
            o_line = (start + gl.minimum(o_row, tokens - 1)).to(gl.int64)
            gate = gl.load(gate_ptr + o_line[:, None] * gate_stride + head_v[None, :])
            o = o * _silu_exp2_fast(gate.to(gl.float32))
        if norm_ptr is not None:
            weight = gl.load(norm_ptr + head_v).to(gl.float32)
            o = o * _inverse_rms(o, V, eps, True)[:, None] * weight[None, :]
        gl.store(o_ptrs, o.to(gl.bfloat16), mask=is_token)
    else:
        gl.store(o_ptrs, 0.0, mask=is_token)

    # The rows after the last sequence are padding.
    for t in range(end + seq, num_tokens, num_seqs):
        gl.store(o_ptr + t.to(gl.int64) * (H * V) + head_v, 0.0)
