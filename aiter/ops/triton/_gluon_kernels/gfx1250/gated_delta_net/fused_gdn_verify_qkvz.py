# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon kernels of fused_gdn_verify_qkvz for gfx1250: the Gated DeltaNet
speculative-verify step on ReplaySSM state, token by token on the rebuilt state
(``_fused_gdn_verify``) and in chunk form (``_fused_gdn_verify_chunk``). The
wrapper docstring describes the inputs and the ReplaySSM protocol."""

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.common.utils import exp_scaled, l2norm, softplus
from aiter.ops.triton._triton_kernels.common.activation import (
    _sigmoid,
    _silu,
    _silu_fast,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_verify_repr = make_kernel_repr(
    "_fused_gdn_verify", ["RATIO", "T_MAX", "CAP", "NW", "KL", "KS"]
)


@gluon.constexpr_function
def _row_layout(rows, num_warps):
    """A ``[rows, 128]`` layout with each row in one wave."""
    waves = min(rows, num_warps)
    return gl.BlockedLayout([1, 4], [1, 32], [waves, num_warps // waves], [1, 0])


@gluon.jit
def _gating_inputs(BA, ALog, DtBias, ba_row, head, VH: gl.constexpr):
    """The gating inputs of one value head of one token. ``BA`` rows are ``b|a``."""
    b = gl.load(BA + ba_row + head).to(gl.float32)
    a = gl.load(BA + ba_row + VH + head).to(gl.float32)
    a_log = gl.load(ALog + head).to(gl.float32)
    dt_bias = gl.load(DtBias + head).to(gl.float32)
    return b, a, a_log, dt_bias


@gluon.jit(repr=_verify_repr)
def _fused_gdn_verify(
    # Only the first 30 argument dwords arrive in SGPRs, so the pointers of the
    # first two round trips come first.
    QueryStartLoc,
    SlotIdx,
    ConvIndices,
    NumAccepted,
    WritePos,
    Checkpoint,
    ConvState,
    Projection,
    ConvWeight,
    BA,
    ALog,
    DtBias,
    RecordG,
    RecordK,
    RecordU,
    NormWeight,
    Output,
    ConvBias,
    scale,
    eps,
    proj_token_stride: gl.constexpr,
    ba_token_stride: gl.constexpr,
    conv_index_stride: gl.constexpr,
    conv_slot_stride: gl.constexpr,
    conv_channel_stride: gl.constexpr,
    conv_width_stride: gl.constexpr,
    ckpt_slot_stride: gl.constexpr,
    rk_slot_stride: gl.constexpr,
    rk_head_stride: gl.constexpr,
    rk_pos_stride: gl.constexpr,
    ru_slot_stride: gl.constexpr,
    ru_head_stride: gl.constexpr,
    ru_pos_stride: gl.constexpr,
    rg_slot_stride: gl.constexpr,
    rg_head_stride: gl.constexpr,
    rg_pos_stride: gl.constexpr,
    KH: gl.constexpr,
    VH: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    RATIO: gl.constexpr,
    T_MAX: gl.constexpr,
    CAP: gl.constexpr,
    NW: gl.constexpr,
    KL: gl.constexpr,
    KS: gl.constexpr,
    PAD_SLOT_ID: gl.constexpr,
    HAS_BIAS: gl.constexpr,
):
    """One program per (sequence, key-head group). ``Projection`` holds the
    ``q|k|v|z`` columns and ``BA`` the ``b|a`` columns of each token. The kernel
    stores nothing for a sequence without tokens or with a ``PAD_SLOT_ID`` slot. The
    strides are element strides. They are fixed for a deployment, so they compile in."""
    gl.static_assert(VH == RATIO * KH, "VH must be RATIO * KH")
    gl.static_assert(K == V, "the record tiles share one column index")
    gl.static_assert(K % (KL * KS) == 0, "KL lanes x KS elements must tile K")
    gl.static_assert(CAP >= 2 * T_MAX, "the records must hold two windows")
    seq_group = gl.program_id(0)
    seq = seq_group // KH
    group = seq_group % KH
    conv_width: gl.constexpr = 2 * K + RATIO * V
    CONV_P2: gl.constexpr = triton.next_power_of_2(conv_width)
    T_P2: gl.constexpr = triton.next_power_of_2(T_MAX)
    CAP_P2: gl.constexpr = triton.next_power_of_2(CAP)
    RATIO_P2: gl.constexpr = triton.next_power_of_2(RATIO)

    # The indices of the sequence, in one round trip. A padded sequence runs on slot
    # 0 and row 0 and stores nothing, so no load waits behind an early exit.
    bos = gl.load(QueryStartLoc + seq)
    tokens = gl.load(QueryStartLoc + seq + 1) - bos
    slot = gl.load(SlotIdx + seq)
    conv_slot = gl.load(ConvIndices + seq * conv_index_stride)
    accepted = gl.load(NumAccepted + seq)
    valid = (tokens > 0) & (slot != PAD_SLOT_ID) & (conv_slot != PAD_SLOT_ID)
    tokens = gl.where(valid, tokens, 0)
    bos = gl.where(valid, bos, 0)
    slot = gl.where(valid, slot, 0).to(gl.int64)
    conv_slot = gl.where(valid, conv_slot, 0).to(gl.int64)
    accepted = gl.where(valid, accepted, 1)
    # A token t >= tokens reads a valid row. Its records and outputs are not stored,
    # and no stored value depends on it.
    last = gl.maximum(tokens, 1) - 1
    # The flush rule must match the commit, which derives it again from the cursor.
    committed = gl.maximum(gl.load(WritePos + slot), 0)
    flush = committed + 2 * T_MAX > CAP
    first = gl.where(flush, 0, committed)

    # The [V, K] state tile keeps K in a wave, so the reductions of the token loop
    # stay in the wave. The K-major checkpoint moves with 16 B of V on each lane.
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [1, KS], [32 // KL, KL], [NW, 1], [1, 0]
    )
    krow = gl.arange(0, K, layout=gl.SliceLayout(1, tile_layout))
    vcol = gl.arange(0, V, layout=gl.SliceLayout(0, tile_layout))
    ckpt_offset = krow[:, None] * V + vcol[None, :]
    # The records of a head move as [CAP, K] tiles. The rebuild reads them back from
    # LDS one row at a time.
    rec_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [NW // 4, 4], [1, 0])
    rec_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    rec_shared_2d: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    jrec = gl.arange(0, CAP_P2, layout=gl.SliceLayout(1, rec_layout))
    crec = gl.arange(0, K, layout=gl.SliceLayout(0, rec_layout))
    # Each thread sums the gate pairs of a head, so the record weights need no other
    # thread. Above 64 gates for the group, a scan takes its place to save registers.
    PAIRS: gl.constexpr = CAP_P2 * RATIO <= 64
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [1, CAP_P2], [4, 8], [NW // 4, 4], [1, 0]
    )
    later_idx = gl.arange(0, CAP_P2, layout=gl.SliceLayout(0, pair_layout))
    rec_idx = gl.arange(0, CAP_P2, layout=gl.SliceLayout(1, pair_layout))
    # The scan keeps all gates of a head in each thread.
    scan_layout: gl.constexpr = gl.BlockedLayout([CAP_P2], [32], [NW], [0])
    jall = gl.arange(0, CAP_P2, layout=scan_layout)

    # Phase 1 loads: the conv operands, one lane per conv channel of the group. The
    # previous step accepted NumAccepted tokens, so the three inputs before the
    # window start at NumAccepted - 1. The channel and row are clamped, so the loads
    # need no mask.
    conv_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    c = gl.arange(0, CONV_P2, layout=conv_layout)
    cc = gl.minimum(c, conv_width - 1)
    channel = gl.where(
        cc < K,
        group * K + cc,
        gl.where(
            cc < 2 * K,
            KH * K + group * K + cc - K,
            2 * KH * K + group * RATIO * V + cc - 2 * K,
        ),
    )
    live = c < conv_width
    w0 = gl.load(ConvWeight + channel * 4).to(gl.float32)
    w1 = gl.load(ConvWeight + channel * 4 + 1).to(gl.float32)
    w2 = gl.load(ConvWeight + channel * 4 + 2).to(gl.float32)
    w3 = gl.load(ConvWeight + channel * 4 + 3).to(gl.float32)
    if HAS_BIAS:
        conv_bias = gl.load(ConvBias + channel).to(gl.float32)
    else:
        conv_bias = gl.zeros_like(w0)
    window = ConvState + conv_slot * conv_slot_stride + channel * conv_channel_stride
    history = window + (accepted - 1) * conv_width_stride
    h0 = gl.load(history)
    h1 = gl.load(history + conv_width_stride)
    h2 = gl.load(history + 2 * conv_width_stride)
    inputs = (h0, h1, h2)
    for t in gl.static_range(T_MAX):
        row = bos + gl.minimum(t, last)
        inputs = inputs + (gl.load(Projection + row * proj_token_stride + channel),)

    # The outputs leave as [WIN, V] tiles with one row per (value head, token), so
    # the stores are vectors and the RMSNorm of a row stays in its wave.
    WIN: gl.constexpr = RATIO_P2 * T_P2
    win_layout: gl.constexpr = _row_layout(WIN, NW)
    wrow = gl.arange(0, WIN, layout=gl.SliceLayout(1, win_layout))
    wcol = gl.arange(0, V, layout=gl.SliceLayout(0, win_layout))
    whead = group * RATIO + wrow // T_P2
    wtoken = wrow % T_P2
    wlive = (wtoken < tokens)[:, None] & (wcol < V)[None, :]
    if RATIO_P2 != RATIO:
        wlive = wlive & (wrow // T_P2 < RATIO)[:, None]

    # Phase 2 loads: all that the value heads read from global memory. They are
    # issued before any of it is used, so that the round trips overlap.
    weight = gl.load(NormWeight + wcol).to(gl.float32)
    z_gate = gl.load(
        Projection
        + (bos + wtoken)[:, None] * proj_token_stride
        + 2 * KH * K
        + VH * V
        + whead[:, None] * V
        + wcol[None, :],
        mask=wlive,
        other=0.0,
    )
    rec_live = (jrec < committed)[:, None] & (crec < K)[None, :]
    heads = ()
    for i in gl.static_range(RATIO):
        head = group * RATIO + i
        record_g = RecordG + slot * rg_slot_stride + head * rg_head_stride
        if not PAIRS:
            g_rec = gl.load(record_g + jrec * rg_pos_stride, mask=jrec < CAP, other=0.0)
        elif CAP_P2 != CAP:
            g_rec = gl.load(
                record_g + later_idx * rg_pos_stride, mask=later_idx < CAP, other=0.0
            )
        else:
            g_rec = gl.load(record_g + later_idx * rg_pos_stride)
        k_rec = gl.load(
            RecordK
            + slot * rk_slot_stride
            + head * rk_head_stride
            + jrec[:, None] * rk_pos_stride
            + crec[None, :],
            mask=rec_live,
            other=0.0,
        )
        u_rec = gl.load(
            RecordU
            + slot * ru_slot_stride
            + head * ru_head_stride
            + jrec[:, None] * ru_pos_stride
            + crec[None, :],
            mask=rec_live,
            other=0.0,
        )
        ckpt_raw = gl.amd.gfx1250.buffer_load(
            Checkpoint + slot * ckpt_slot_stride + head * K * V,
            ckpt_offset,
            cache=".cg",
        )
        gates = ()
        decays = ()
        betas = ()
        for t in gl.static_range(T_MAX):
            row = bos + gl.minimum(t, last)
            b, a, a_log, dt_bias = _gating_inputs(
                BA, ALog, DtBias, row * ba_token_stride, head, VH
            )
            g = -exp_scaled(1.0, a_log) * softplus(a + dt_bias)
            gates = gates + (g,)
            decays = decays + (exp_scaled(1.0, g),)
            betas = betas + (_sigmoid(b).to(gl.bfloat16).to(gl.float32),)
        heads = heads + ((g_rec, k_rec, u_rec, ckpt_raw, gates, decays, betas),)

    # Phase 1: the conv of the window, one row of conv_out per token.
    conv_out = gl.allocate_shared_memory(gl.float32, [T_P2, CONV_P2], rec_shared)
    for t in gl.static_range(T_MAX):
        acc = gl.fma(inputs[t].to(gl.float32), w0, conv_bias)
        acc = gl.fma(inputs[t + 1].to(gl.float32), w1, acc)
        acc = gl.fma(inputs[t + 2].to(gl.float32), w2, acc)
        acc = gl.fma(inputs[t + 3].to(gl.float32), w3, acc)
        # q, k and v round to bf16, as the unfused chain stores them.
        conv_out.index(t).store(_silu(acc).to(gl.bfloat16).to(gl.float32))
    # The new window is [h1, h2, x_0 .. x_{tokens-1}]. Each lane writes only the
    # channel that it read, and one program owns all the channels of its group.
    gl.store(window, h1, mask=live & valid)
    gl.store(window + conv_width_stride, h2, mask=live & valid)
    for t in gl.static_range(T_MAX):
        gl.store(
            window + (2 + t) * conv_width_stride,
            inputs[3 + t].to(h2.dtype),
            mask=live & (t < tokens),
        )

    # q and k of each token, L2-normalized once for all value heads.
    norm_layout: gl.constexpr = _row_layout(T_P2, NW)
    conv_rows = conv_out.reinterpret(gl.float32, [T_P2, CONV_P2], rec_shared_2d)
    q_rows = conv_rows.slice(0, K, dim=1).load(norm_layout)
    k_rows = conv_rows.slice(K, K, dim=1).load(norm_layout)
    q_rows = q_rows * (gl.rsqrt(gl.sum(q_rows * q_rows, 1) + 1.0e-6) * scale)[:, None]
    k_rows = l2norm(k_rows)
    q_norm = gl.allocate_shared_memory(gl.float32, [T_P2, K], rec_shared)
    q_norm.reinterpret(gl.float32, [T_P2, K], rec_shared_2d).store(q_rows)
    k_norm = gl.allocate_shared_memory(gl.float32, [T_P2, K], rec_shared)
    k_norm.reinterpret(gl.float32, [T_P2, K], rec_shared_2d).store(k_rows)

    # The window rows: the residual of each token (its u record) and the readout.
    # The token loops write them, and phase 4 stores them.
    u_win = gl.allocate_shared_memory(gl.float32, [WIN, V], rec_shared)
    o_win = gl.allocate_shared_memory(gl.float32, [WIN, V], rec_shared)

    # Phase 3: the value heads of the group. All heads stage first, so the LDS round
    # trips of a head do not wait behind the token loop of the head before it.
    staged = ()
    for i in gl.static_range(RATIO):
        g_rec, k_rec, u_rec, ckpt_raw, gates, decays, betas = heads[i]
        # S = exp(sum g) S_0 + sum_j exp(sum of the gates after j) k_j u_j^T.
        if PAIRS:
            g_live = gl.where(later_idx < committed, g_rec, 0.0)
            after = gl.sum(
                gl.where(later_idx[None, :] > rec_idx[:, None], g_live[None, :], 0.0), 1
            )
            w_rec = gl.convert_layout(
                gl.where(rec_idx < committed, exp_scaled(1.0, after), 0.0),
                gl.SliceLayout(1, rec_layout),
            )
        else:
            g_live = gl.convert_layout(
                gl.where(jrec < committed, g_rec, 0.0), scan_layout
            )
            after = gl.sum(g_live, 0) - gl.cumsum(g_live, 0)
            w_rec = gl.convert_layout(
                gl.where(jall < committed, exp_scaled(1.0, after), 0.0),
                gl.SliceLayout(1, rec_layout),
            )
        # Rows past the cursor are staged but not read.
        k_shared = gl.allocate_shared_memory(gl.float32, [CAP_P2, K], rec_shared)
        k_shared.reinterpret(gl.float32, [CAP_P2, K], rec_shared_2d).store(
            k_rec.to(gl.float32)
        )
        u_shared = gl.allocate_shared_memory(gl.float32, [CAP_P2, V], rec_shared)
        u_shared.reinterpret(gl.float32, [CAP_P2, V], rec_shared_2d).store(
            u_rec.to(gl.float32) * w_rec[:, None]
        )
        start = gl.convert_layout(gl.permute(ckpt_raw, [1, 0]), tile_layout)
        staged = staged + (
            (k_shared, u_shared, start, exp_scaled(1.0, gl.sum(g_live, 0))),
        )

    for i in gl.static_range(RATIO):
        head = group * RATIO + i
        gates, decays, betas = heads[i][4], heads[i][5], heads[i][6]
        k_shared, u_shared, start, start_decay = staged[i]
        ckpt = Checkpoint + slot * ckpt_slot_stride + head * K * V
        record_g = RecordG + slot * rg_slot_stride + head * rg_head_stride
        state = start_decay * start.to(gl.float32)
        for j in range(committed):
            k_j = k_shared.index(j).load(gl.SliceLayout(0, tile_layout))
            u_j = u_shared.index(j).load(gl.SliceLayout(1, tile_layout))
            state = gl.fma(u_j[:, None], k_j[None, :], state)
        if flush & valid:
            # All waves have read the checkpoint and the records before any wave
            # writes the new checkpoint and writes records from position 0.
            gl.barrier()
            flushed = gl.convert_layout(
                gl.permute(state.to(Checkpoint.dtype.element_ty), [1, 0]), tile_layout
            )
            gl.amd.gfx1250.buffer_store(flushed, ckpt, ckpt_offset, cache=".wt")

        # The tokens of the window, in order. No step of the chain crosses waves or
        # stores to global memory.
        for t in gl.static_range(T_MAX):
            q = q_norm.index(t).load(gl.SliceLayout(0, tile_layout))
            key = k_norm.index(t).load(gl.SliceLayout(0, tile_layout))
            value = (
                conv_out.index(t)
                .slice(2 * K + i * V, V)
                .load(gl.SliceLayout(1, tile_layout))
            )
            decayed = state * decays[t]
            predicted = gl.sum(decayed * key[None, :], 1)
            residual = (value - predicted) * betas[t]
            state = gl.fma(residual[:, None], key[None, :], decayed)
            u_win.index(i * T_P2 + t).store(residual)
            o_win.index(i * T_P2 + t).store(gl.sum(state * q[None, :], 1))
            gl.store(record_g + (first + t) * rg_pos_stride, gates[t], mask=t < tokens)

    # Phase 4: the records of the window and the gated RMSNorm of the readout. The
    # value heads of a group share the keys of the window.
    nrow = gl.arange(0, T_P2, layout=gl.SliceLayout(1, norm_layout))
    ncol = gl.arange(0, K, layout=gl.SliceLayout(0, norm_layout))
    keys = k_rows.to(RecordK.dtype.element_ty)
    key_ptr = (
        RecordK
        + slot * rk_slot_stride
        + (first + nrow)[:, None] * rk_pos_stride
        + ncol[None, :]
    )
    key_live = (nrow < tokens)[:, None] & (ncol < K)[None, :]
    for i in gl.static_range(RATIO):
        gl.store(key_ptr + (group * RATIO + i) * rk_head_stride, keys, mask=key_live)
    position = (first + wtoken)[:, None]
    residuals = u_win.reinterpret(gl.float32, [WIN, V], rec_shared_2d).load(win_layout)
    gl.store(
        RecordU
        + slot * ru_slot_stride
        + whead[:, None] * ru_head_stride
        + position * ru_pos_stride
        + wcol[None, :],
        residuals.to(RecordU.dtype.element_ty),
        mask=wlive,
    )
    # The readout rounds to bf16 before the norm, as the unfused chain stores it.
    core = o_win.reinterpret(gl.float32, [WIN, V], rec_shared_2d).load(win_layout)
    core = core.to(gl.bfloat16).to(gl.float32)
    rms = gl.rsqrt(gl.sum(core * core, 1) / V + eps)
    normalized = core * rms[:, None] * weight[None, :] * _silu(z_gate.to(gl.float32))
    gl.store(
        Output + ((bos + wtoken) * VH + whead)[:, None] * V + wcol[None, :],
        normalized.to(gl.bfloat16),
        mask=wlive,
    )


@gluon.jit
def _conv_operands(
    ConvWeight,
    ConvBias,
    ConvState,
    Projection,
    channel,
    conv_slot,
    accepted,
    bos,
    last,
    conv_slot_stride: gl.constexpr,
    conv_channel_stride: gl.constexpr,
    conv_width_stride: gl.constexpr,
    proj_token_stride: gl.constexpr,
    T_MAX: gl.constexpr,
    HAS_BIAS: gl.constexpr,
):
    """The conv taps, bias and inputs of one lane per channel: the three inputs
    before the window (from NumAccepted - 1) and the window's tokens."""
    w0 = gl.load(ConvWeight + channel * 4).to(gl.float32)
    w1 = gl.load(ConvWeight + channel * 4 + 1).to(gl.float32)
    w2 = gl.load(ConvWeight + channel * 4 + 2).to(gl.float32)
    w3 = gl.load(ConvWeight + channel * 4 + 3).to(gl.float32)
    if HAS_BIAS:
        conv_bias = gl.load(ConvBias + channel).to(gl.float32)
    else:
        conv_bias = gl.zeros_like(w0)
    window = ConvState + conv_slot * conv_slot_stride + channel * conv_channel_stride
    history = window + (accepted - 1) * conv_width_stride
    inputs = (
        gl.load(history),
        gl.load(history + conv_width_stride),
        gl.load(history + 2 * conv_width_stride),
    )
    for t in gl.static_range(T_MAX):
        row = bos + gl.minimum(t, last)
        inputs = inputs + (gl.load(Projection + row * proj_token_stride + channel),)
    return (w0, w1, w2, w3, conv_bias, window, inputs)


@gluon.jit
def _conv_window(
    ops,
    T_MAX: gl.constexpr,
    T_P2: gl.constexpr,
    WIDTH: gl.constexpr,
    valid,
    tokens,
    conv_width_stride: gl.constexpr,
    OUT_DTYPE: gl.constexpr = gl.float32,
    STORE_STATE: gl.constexpr = True,
    FAST_SILU: gl.constexpr = False,
):
    """The conv of the window into a [T_P2, WIDTH] LDS buffer (one row per token,
    rounded to bf16 as the unfused chain stores q, k and v), and the new window
    [h1, h2, x_0 .. x_{tokens-1}] into the conv state (or later by
    _conv_state_store, without STORE_STATE)."""
    w0, w1, w2, w3, conv_bias, _, inputs = ops
    out = gl.allocate_shared_memory(
        OUT_DTYPE, [T_P2, WIDTH], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    for t in gl.static_range(T_MAX):
        acc = gl.fma(inputs[t].to(gl.float32), w0, conv_bias)
        acc = gl.fma(inputs[t + 1].to(gl.float32), w1, acc)
        acc = gl.fma(inputs[t + 2].to(gl.float32), w2, acc)
        acc = gl.fma(inputs[t + 3].to(gl.float32), w3, acc)
        if FAST_SILU:
            act = _silu_fast(acc)
        else:
            act = _silu(acc)
        out.index(t).store(act.to(gl.bfloat16).to(OUT_DTYPE))
    if STORE_STATE:
        # A channel can sit on several lanes (the layout repeats over the waves), so
        # every lane has read the old window before any lane writes the new one.
        gl.barrier()
        _conv_state_store(ops, T_MAX, valid, tokens, conv_width_stride)
    return out


@gluon.jit
def _conv_state_store(
    ops, T_MAX: gl.constexpr, valid, tokens, conv_width_stride: gl.constexpr
):
    """The new conv window [h1, h2, x_0 .. x_{tokens-1}] into the conv state. Every
    lane must have read the old window first."""
    _, _, _, _, _, window, inputs = ops
    gl.store(window, inputs[1], mask=valid)
    gl.store(window + conv_width_stride, inputs[2], mask=valid)
    for t in gl.static_range(T_MAX):
        gl.store(
            window + (2 + t) * conv_width_stride,
            inputs[3 + t].to(inputs[2].dtype),
            mask=t < tokens,
        )


@gluon.constexpr_function
def _window_layout(t_p2, ratio, num_warps):
    """A ``[T_P2, RATIO, V]`` layout with each (token, value head) row in one wave,
    as ``_row_layout`` lays out the rows of ``[WIN, V]``."""
    wt = min(t_p2, num_warps)
    wr = min(ratio, num_warps // wt)
    return gl.BlockedLayout(
        [1, 1, 4], [1, 1, 32], [wt, wr, num_warps // (wt * wr)], [2, 1, 0]
    )


_verify_chunk_repr = make_kernel_repr(
    "_fused_gdn_verify_chunk", ["RATIO", "T_MAX", "CAP", "NW"]
)


@gluon.constexpr_function
def _wmma_layout(num_warps, k_per_instr):
    """A WMMA layout with all waves side by side along N."""
    bases = [[0, 1 << i] for i in range(num_warps.bit_length() - 1)]
    return gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=bases, instr_shape=[16, 16, k_per_instr]
    )


@gluon.constexpr_function
def _rv_layout(ratio, num_warps):
    """``[RATIO, V]`` vectors of the window loop: a row of 128 over one wave's
    lanes, the heads over the waves."""
    wr = min(ratio, num_warps)
    return gl.BlockedLayout([1, 1], [1, 32], [wr, num_warps // wr], [1, 0])


@gluon.jit
def _pick(m, ti, ii, t: gl.constexpr, i: gl.constexpr):
    """Element (t, i) of a small matrix that each thread holds whole."""
    return gl.sum(
        gl.sum(gl.where((ti[:, None] == t) & (ii[None, :] == i), m, 0.0), 1), 0
    )


@gluon.jit
def _pick_rt(m, ti, ii, t, i):
    """Element (t, i) of a small matrix that each thread holds whole, at runtime indices."""
    return gl.sum(
        gl.sum(gl.where((ti[:, None] == t) & (ii[None, :] == i), m, 0.0), 1), 0
    )


@gluon.jit(repr=_verify_chunk_repr)
def _fused_gdn_verify_chunk(
    QueryStartLoc,
    SlotIdx,
    ConvIndices,
    NumAccepted,
    WritePos,
    Checkpoint,
    ConvState,
    Projection,
    ConvWeight,
    BA,
    ALog,
    DtBias,
    RecordG,
    RecordK,
    RecordU,
    NormWeight,
    Output,
    ConvBias,
    scale,
    eps,
    proj_token_stride: gl.constexpr,
    ba_token_stride: gl.constexpr,
    conv_index_stride: gl.constexpr,
    conv_slot_stride: gl.constexpr,
    conv_channel_stride: gl.constexpr,
    conv_width_stride: gl.constexpr,
    ckpt_slot_stride: gl.constexpr,
    rk_slot_stride: gl.constexpr,
    rk_head_stride: gl.constexpr,
    rk_pos_stride: gl.constexpr,
    ru_slot_stride: gl.constexpr,
    ru_head_stride: gl.constexpr,
    ru_pos_stride: gl.constexpr,
    rg_slot_stride: gl.constexpr,
    rg_head_stride: gl.constexpr,
    rg_pos_stride: gl.constexpr,
    KH: gl.constexpr,
    VH: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    RATIO: gl.constexpr,
    T_MAX: gl.constexpr,
    CAP: gl.constexpr,
    NW: gl.constexpr,
    PAD_SLOT_ID: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    OUT_MX32: gl.constexpr = False,
    N32K4: gl.constexpr = False,
    OutScale=None,
):
    """The verify step with the window in chunk form.

    One program per (sequence, key-head group). The state S0 that the checkpoint
    and the committed records describe is never formed (only to flush it): the
    window needs only ``q_t S0`` and ``k_t S0``. Those come from one matrix
    product of the window's q|k rows with the checkpoint and the records' part
    through the Gram matrix of the rows with the record keys (bf16 WMMA, the fp32
    rows split into three bf16 terms), then the record values (fp32 WMMA). The window's tokens
    then follow the delta rule on [RATIO, V] vectors:

        u_t = beta_t (v_t - G_t k_t S0 - sum_{i<t} G_t/G_i (k_t . k_i) u_i)
        o_t = G_t q_t S0 + sum_{i<=t} G_t/G_i (q_t . k_i) u_i

    with G_t the product of the window's decays up to t."""
    gl.static_assert(VH == RATIO * KH, "VH must be RATIO * KH")
    gl.static_assert(K == V, "the record tiles share one column index")
    gl.static_assert(RATIO == triton.next_power_of_2(RATIO), "RATIO: a power of 2")
    gl.static_assert(CAP >= 2 * T_MAX, "the records must hold two windows")
    T_P2: gl.constexpr = triton.next_power_of_2(T_MAX)
    CAP_P2: gl.constexpr = triton.next_power_of_2(CAP)
    gl.static_assert(2 * T_P2 <= 16, "the q|k rows of the window fill one WMMA tile")
    RB: gl.constexpr = 32  # checkpoint rows per block of the flush product
    seq_group = gl.program_id(0)
    seq = seq_group // KH
    group = seq_group % KH
    bos = gl.load(QueryStartLoc + seq)
    tokens = gl.load(QueryStartLoc + seq + 1) - bos
    slot = gl.load(SlotIdx + seq)
    conv_slot = gl.load(ConvIndices + seq * conv_index_stride)
    accepted = gl.load(NumAccepted + seq)
    valid = (tokens > 0) & (slot != PAD_SLOT_ID) & (conv_slot != PAD_SLOT_ID)
    tokens = gl.where(valid, tokens, 0)
    bos = gl.where(valid, bos, 0)
    slot = gl.where(valid, slot, 0).to(gl.int64)
    conv_slot = gl.where(valid, conv_slot, 0).to(gl.int64)
    accepted = gl.where(valid, accepted, 1)
    last = gl.maximum(tokens, 1) - 1
    # The checkpoints of the group: one TDM copy of the [RATIO * K, V] rows, each
    # row padded by 16 B for the transposed operand reads.
    ckpt_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[V, 8]], [RATIO * K, V], [1, 0]
    )
    ckpt_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=Checkpoint + slot * ckpt_slot_stride + group * RATIO * K * V,
        shape=[RATIO * K, V],
        strides=[V, 1],
        block_shape=[RATIO * K, V],
        layout=ckpt_shared,
    )
    ckpt_lds = gl.allocate_shared_memory(
        Checkpoint.dtype.element_ty, [RATIO * K, V], ckpt_shared
    )
    gl.amd.gfx1250.tdm.async_load(ckpt_desc, [0, 0], ckpt_lds)
    # Every load that needs only the indices goes out before the cursor is used.
    write_pos = gl.load(WritePos + slot)
    rows_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # The window's q|k rows X [16, K] (q_t in rows 0.., k_t in rows T_P2..), zeros
    # below.
    x_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 4]], [16, K], [1, 0]
    )
    zeros_x: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
    x_lds = gl.allocate_shared_memory(
        gl.float32, [16, K], x_shared, gl.zeros([16, K], gl.float32, layout=zeros_x)
    )
    vec_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    # Phase 1 loads: the conv operands (q|k channels, then the heads' v channels).
    conv_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    cq = gl.arange(0, 2 * K, layout=conv_layout)
    qk_channel = gl.where(cq < K, group * K + cq, KH * K + group * K + cq - K)
    cv = gl.arange(0, RATIO * V, layout=conv_layout)
    v_channel = 2 * KH * K + group * RATIO * V + cv
    qk_ops = _conv_operands(
        ConvWeight,
        ConvBias,
        ConvState,
        Projection,
        qk_channel,
        conv_slot,
        accepted,
        bos,
        last,
        conv_slot_stride,
        conv_channel_stride,
        conv_width_stride,
        proj_token_stride,
        T_MAX,
        HAS_BIAS,
    )
    v_ops = _conv_operands(
        ConvWeight,
        ConvBias,
        ConvState,
        Projection,
        v_channel,
        conv_slot,
        accepted,
        bos,
        last,
        conv_slot_stride,
        conv_channel_stride,
        conv_width_stride,
        proj_token_stride,
        T_MAX,
        HAS_BIAS,
    )
    # Phase 2 loads: the norm's z and weight, the gates, the records.
    win_layout: gl.constexpr = _window_layout(T_P2, RATIO, NW)
    wt = gl.arange(0, T_P2, layout=gl.SliceLayout(1, gl.SliceLayout(2, win_layout)))
    wh = gl.arange(0, RATIO, layout=gl.SliceLayout(0, gl.SliceLayout(2, win_layout)))
    wv = gl.arange(0, V, layout=gl.SliceLayout(0, gl.SliceLayout(1, win_layout)))
    wt3 = wt[:, None, None]
    whead3 = group * RATIO + wh[None, :, None]
    wv3 = wv[None, None, :]
    wlive = (wt3 < tokens) & (whead3 >= 0) & (wv3 < V)
    weight = gl.load(NormWeight + wv3).to(gl.float32)
    z_gate = gl.load(
        Projection
        + (bos + wt3) * proj_token_stride
        + 2 * KH * K
        + VH * V
        + whead3 * V
        + wv3,
        mask=wlive,
        other=0.0,
    )
    rv_layout: gl.constexpr = _rv_layout(RATIO, NW)
    r_layout: gl.constexpr = gl.SliceLayout(1, rv_layout)
    hr = gl.arange(0, RATIO, layout=r_layout)
    head_r = group * RATIO + hr
    a_log = gl.load(ALog + head_r).to(gl.float32)
    dt_bias = gl.load(DtBias + head_r).to(gl.float32)
    gates = ()
    betas = ()
    for t in gl.static_range(T_MAX):
        ba_row = (bos + gl.minimum(t, last)) * ba_token_stride
        b = gl.load(BA + ba_row + head_r).to(gl.float32)
        a = gl.load(BA + ba_row + VH + head_r).to(gl.float32)
        gates = gates + (-exp_scaled(1.0, a_log) * softplus(a + dt_bias),)
        betas = betas + (_sigmoid(b).to(gl.bfloat16).to(gl.float32),)
    # The records' gates of each head.
    PAIRS: gl.constexpr = CAP_P2 * RATIO <= 64
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [1, CAP_P2], [4, 8], [NW // 4, 4], [1, 0]
    )
    later_idx = gl.arange(0, CAP_P2, layout=gl.SliceLayout(0, pair_layout))
    rec_idx = gl.arange(0, CAP_P2, layout=gl.SliceLayout(1, pair_layout))
    scan_layout: gl.constexpr = gl.BlockedLayout([CAP_P2], [32], [NW], [0])
    jall = gl.arange(0, CAP_P2, layout=scan_layout)
    g_recs = ()
    for i in gl.static_range(RATIO):
        record_g = (
            RecordG + slot * rg_slot_stride + (group * RATIO + i) * rg_head_stride
        )
        if PAIRS:
            if CAP_P2 != CAP:
                g_rec = gl.load(
                    record_g + later_idx * rg_pos_stride,
                    mask=later_idx < CAP,
                    other=0.0,
                )
            else:
                g_rec = gl.load(record_g + later_idx * rg_pos_stride)
        else:
            g_rec = gl.load(record_g + jall * rg_pos_stride, mask=jall < CAP, other=0.0)
        g_recs = g_recs + (g_rec,)
    committed = gl.maximum(write_pos, 0)
    flush = committed + 2 * T_MAX > CAP
    first = gl.where(flush, 0, committed)
    # The committed records of each head, by TDM: the rows past the cursor are out
    # of the descriptor's bounds, so they arrive as zeros.
    rec_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [CAP_P2, K], [1, 0]
    )
    kr_lds = ()
    ur_lds = ()
    for i in gl.static_range(RATIO):
        head = group * RATIO + i
        kr_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=RecordK + slot * rk_slot_stride + head * rk_head_stride,
            shape=[committed, K],
            strides=[rk_pos_stride, 1],
            block_shape=[CAP_P2, K],
            layout=rec_shared,
        )
        ur_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=RecordU + slot * ru_slot_stride + head * ru_head_stride,
            shape=[committed, V],
            strides=[ru_pos_stride, 1],
            block_shape=[CAP_P2, V],
            layout=rec_shared,
        )
        k_buf = gl.allocate_shared_memory(
            RecordK.dtype.element_ty, [CAP_P2, K], rec_shared
        )
        u_buf = gl.allocate_shared_memory(
            RecordU.dtype.element_ty, [CAP_P2, V], rec_shared
        )
        gl.amd.gfx1250.tdm.async_load(kr_desc, [0, 0], k_buf)
        gl.amd.gfx1250.tdm.async_load(ur_desc, [0, 0], u_buf)
        kr_lds = kr_lds + (k_buf,)
        ur_lds = ur_lds + (u_buf,)
    # Record weights: w_j = exp(sum of the gates after j), and the checkpoint's
    # decay exp(sum of all committed gates), as _fused_gdn_verify sums them.
    rec_w = ()
    ckpt_decay = ()
    for i in gl.static_range(RATIO):
        if PAIRS:
            g_live = gl.where(later_idx < committed, g_recs[i], 0.0)
            after = gl.sum(
                gl.where(later_idx[None, :] > rec_idx[:, None], g_live[None, :], 0.0), 1
            )
            w_i = gl.where(rec_idx < committed, exp_scaled(1.0, after), 0.0)
        else:
            g_live = gl.where(jall < committed, g_recs[i], 0.0)
            after = gl.sum(g_live, 0) - gl.cumsum(g_live, 0)
            w_i = gl.where(jall < committed, exp_scaled(1.0, after), 0.0)
        rec_w = rec_w + (w_i,)
        ckpt_decay = ckpt_decay + (exp_scaled(1.0, gl.sum(g_live, 0)),)
    # Phase 1: the conv of the window and the new conv window.
    # bf16 holds the conv outputs exactly (they are rounded to bf16).
    conv_qk = _conv_window(
        qk_ops, T_MAX, T_P2, 2 * K, valid, tokens, conv_width_stride, gl.bfloat16
    )
    conv_v = _conv_window(
        v_ops, T_MAX, T_P2, RATIO * V, valid, tokens, conv_width_stride, gl.bfloat16
    )
    norm_layout: gl.constexpr = _row_layout(T_P2, NW)
    conv_rows = conv_qk.reinterpret(gl.bfloat16, [T_P2, 2 * K], rows_shared)
    q_rows = conv_rows.slice(0, K, dim=1).load(norm_layout).to(gl.float32)
    k_rows = conv_rows.slice(K, K, dim=1).load(norm_layout).to(gl.float32)
    q_rows = q_rows * (gl.rsqrt(gl.sum(q_rows * q_rows, 1) + 1.0e-6) * scale)[:, None]
    k_rows = l2norm(k_rows)
    x_lds.slice(0, T_P2, dim=0).store(q_rows)
    x_lds.slice(T_P2, T_P2, dim=0).store(k_rows)
    # Phase 3: P = X S0 for each head, [16, V], into LDS: rows q_t S0 and k_t S0.
    mma16: gl.constexpr = _wmma_layout(NW, 32)
    a16: gl.constexpr = gl.DotOperandLayout(0, mma16, 8)
    b16: gl.constexpr = gl.DotOperandLayout(1, mma16, 8)
    mma32: gl.constexpr = _wmma_layout(NW, 4)
    a32: gl.constexpr = gl.DotOperandLayout(0, mma32, 2)
    b32: gl.constexpr = gl.DotOperandLayout(1, mma32, 2)
    p_lds = gl.allocate_shared_memory(gl.float32, [16, RATIO * V], vec_shared)
    gl.amd.gfx1250.tdm.async_wait(0)
    gl.barrier()
    KC: gl.constexpr = 32
    for h in gl.static_range(RATIO):
        acc = gl.zeros([16, V], gl.float32, mma16)
        gram = gl.zeros([16, CAP_P2], gl.float32, mma16)
        for kc in gl.static_range(K // KC):
            # X as three bf16 terms (to 2^-27 of X): the checkpoints and the record
            # keys are bf16, so the products carry fp32 precision.
            x_c = x_lds.slice(kc * KC, KC, dim=1).load(a16)
            x_hi = x_c.to(gl.bfloat16)
            x_rest = x_c - x_hi.to(gl.float32)
            x_mid = x_rest.to(gl.bfloat16)
            x_lo = (x_rest - x_mid.to(gl.float32)).to(gl.bfloat16)
            c_b = ckpt_lds.slice(h * K + kc * KC, KC, dim=0).load(b16)
            acc = gl.amd.gfx1250.wmma(x_lo, c_b, acc)
            acc = gl.amd.gfx1250.wmma(x_mid, c_b, acc)
            acc = gl.amd.gfx1250.wmma(x_hi, c_b, acc)
            kr_b = kr_lds[h].slice(kc * KC, KC, dim=1).permute([1, 0]).load(b16)
            gram = gl.amd.gfx1250.wmma(x_lo, kr_b, gram)
            gram = gl.amd.gfx1250.wmma(x_mid, kr_b, gram)
            gram = gl.amd.gfx1250.wmma(x_hi, kr_b, gram)
        # (X K_rec^T) diag(w) U_rec: the records past the cursor are zero rows.
        gram = gram * gl.convert_layout(rec_w[h], gl.SliceLayout(0, mma16))[None, :]
        ur_b = ur_lds[h].load(b32).to(gl.float32)
        rec = gl.amd.gfx1250.wmma(
            gl.convert_layout(gram, a32), ur_b, gl.zeros([16, V], gl.float32, mma32)
        )
        p_h = ckpt_decay[h] * acc + gl.convert_layout(rec, mma16)
        p_lds.reinterpret(gl.float32, [16, RATIO * V], rows_shared).slice(
            h * V, V, dim=1
        ).store(p_h)
    # The window's Gram scalars q_t . k_i and k_t . k_i, whole in every thread.
    gram_layout: gl.constexpr = gl.BlockedLayout(
        [T_P2, T_P2, 1], [1, 1, 32], [1, 1, NW], [2, 1, 0]
    )
    gl.barrier()
    qg = x_lds.slice(0, T_P2, dim=0).load(gl.SliceLayout(1, gram_layout))
    kg_i = x_lds.slice(T_P2, T_P2, dim=0).load(gl.SliceLayout(0, gram_layout))
    kg_t = x_lds.slice(T_P2, T_P2, dim=0).load(gl.SliceLayout(1, gram_layout))
    dot_qk = gl.sum(qg[:, None, :] * kg_i[None, :, :], 2)
    dot_kk = gl.sum(kg_t[:, None, :] * kg_i[None, :, :], 2)
    gti = gl.arange(0, T_P2, layout=gl.SliceLayout(1, gl.SliceLayout(2, gram_layout)))
    gii = gl.arange(0, T_P2, layout=gl.SliceLayout(0, gl.SliceLayout(2, gram_layout)))
    # The window's tokens on [RATIO, V] vectors.
    # bf16: the records and the norm's input are rounded to bf16.
    u_win = gl.allocate_shared_memory(gl.bfloat16, [T_P2, RATIO, V], rows_shared)
    o_win = gl.allocate_shared_memory(gl.bfloat16, [T_P2, RATIO, V], rows_shared)
    gl.barrier()
    cum = ()
    total = gl.zeros([RATIO], gl.float32, layout=r_layout)
    for t in gl.static_range(T_MAX):
        total = total + gates[t]
        cum = cum + (total,)
    us = ()
    for t in gl.static_range(T_MAX):
        decay_t = exp_scaled(1.0, cum[t])[:, None]
        p_q = p_lds.index(t).reshape([RATIO, V]).load(rv_layout)
        p_k = p_lds.index(T_P2 + t).reshape([RATIO, V]).load(rv_layout)
        value = conv_v.index(t).reshape([RATIO, V]).load(rv_layout).to(gl.float32)
        predicted = decay_t * p_k
        readout = decay_t * p_q
        for i in gl.static_range(t):
            ratio_ti = exp_scaled(1.0, cum[t] - cum[i])
            predicted = (
                predicted + (ratio_ti * _pick(dot_kk, gti, gii, t, i))[:, None] * us[i]
            )
            readout = (
                readout + (ratio_ti * _pick(dot_qk, gti, gii, t, i))[:, None] * us[i]
            )
        residual = (value - predicted) * betas[t][:, None]
        readout = readout + _pick(dot_qk, gti, gii, t, t) * residual
        us = us + (residual,)
        u_win.index(t).store(residual.to(gl.bfloat16))
        o_win.index(t).store(readout.to(gl.bfloat16))
        gl.store(
            RecordG
            + slot * rg_slot_stride
            + head_r * rg_head_stride
            + (first + t) * rg_pos_stride,
            gates[t],
            mask=(t < tokens) & (hr >= 0),
        )
    # Phase 4: the records of the window and the gated RMSNorm of the readout.
    nrow = gl.arange(0, T_P2, layout=gl.SliceLayout(1, norm_layout))
    ncol = gl.arange(0, K, layout=gl.SliceLayout(0, norm_layout))
    keys = k_rows.to(RecordK.dtype.element_ty)
    key_ptr = (
        RecordK
        + slot * rk_slot_stride
        + (first + nrow)[:, None] * rk_pos_stride
        + ncol[None, :]
    )
    key_live = (nrow < tokens)[:, None] & (ncol < K)[None, :]
    for i in gl.static_range(RATIO):
        gl.store(key_ptr + (group * RATIO + i) * rk_head_stride, keys, mask=key_live)
    residuals = u_win.reinterpret(gl.bfloat16, [T_P2, RATIO, V], flat3).load(win_layout)
    gl.store(
        RecordU
        + slot * ru_slot_stride
        + whead3 * ru_head_stride
        + (first + wt3) * ru_pos_stride
        + wv3,
        residuals.to(RecordU.dtype.element_ty),
        mask=wlive,
    )
    core = o_win.reinterpret(gl.bfloat16, [T_P2, RATIO, V], flat3).load(win_layout)
    core = core.to(gl.float32)
    rms = gl.rsqrt(gl.sum(core * core, 2) / V + eps)
    normalized = core * rms[:, :, None] * weight * _silu(z_gate.to(gl.float32))
    if OUT_MX32:
        # 1x32 MXFP8 for the out projection: fp8 e4m3 values and one e8m0 scale per 32
        # columns (four per value head), bit-identical to storing bf16 and running the
        # standalone 1x32 quant (per_group_quant_hip(group_size=32, fp8_e8m0,
        # scale_layout_m32k4=True) for >= 32 GEMM rows, per_1x32_mx_quant_hip below):
        # amax of the bf16-rounded group from the 1e-10 floor (capped at 448 * 2^119),
        # RoundUp ceil_pow2(amax / 448) as the e8m0 byte e, RNE(x * 2^(127 - e)) to e4m3.
        # The scale of (row m, group g) of the [rows, VH * V] GEMM input goes to
        #   N32K4: OutScale[(m // 32) * VH * V + (g // 4) * 128 + (m % 32) * 4 + g % 4]
        #   else:  OutScale[m * (VH * V // 32) + g]
        gl.static_assert(V % 32 == 0, "whole 32-column groups per value head")
        KG: gl.constexpr = VH * V // 32
        y = normalized.to(gl.bfloat16).to(gl.float32)
        ay = gl.abs(y)
        grp = wv3 // 32
        inv_full = gl.zeros([T_P2, RATIO, V], gl.float32, layout=win_layout)
        wt2 = wt[:, None]
        whead2 = group * RATIO + wh[None, :]
        m2 = bos + wt2
        live2 = (wt2 < tokens) & (whead2 >= 0)
        for j in gl.static_range(V // 32):
            amax = gl.max(gl.where(grp == j, ay, 0.0), 2)
            amax = gl.minimum(gl.maximum(amax, 1.0e-10), 448.0 * 6.646139978924579e35)
            bits = (amax * (1.0 / 448.0)).to(gl.uint32, bitcast=True)
            expo = ((bits >> 23) & 0xFF).to(gl.int32)
            expo = expo + (((bits & 0x7FFFFF) != 0) & (expo < 0xFF)).to(gl.int32)
            inv = ((254 - gl.minimum(expo, 253)).to(gl.uint32) << 23).to(
                gl.float32, bitcast=True
            )
            inv_full = gl.where(grp == j, inv[:, :, None], inv_full)
            gcol = whead2 * (V // 32) + j
            if N32K4:
                s_off = (
                    (m2 // 32) * (KG * 32)
                    + (gcol // 4) * 128
                    + (m2 % 32) * 4
                    + gcol % 4
                )
            else:
                s_off = m2 * KG + gcol
            gl.store(OutScale + s_off, expo.to(gl.uint8), mask=live2)
        q8 = gl.minimum(gl.maximum(y * inv_full, -448.0), 448.0)
        gl.store(
            Output + ((bos + wt3) * VH + whead3) * V + wv3,
            q8.to(gl.float8e4nv),
            mask=wlive,
        )
    else:
        gl.store(
            Output + ((bos + wt3) * VH + whead3) * V + wv3,
            normalized.to(gl.bfloat16),
            mask=wlive,
        )
    if flush & valid:
        # S0 = d C + K_rec^T diag(w) U_rec, one block of checkpoint rows at a time,
        # back into the LDS rows it came from and out by TDM. Last, so that no
        # later LDS buffer can take the rows while the copy reads them.
        uw_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
        uw_lds = gl.allocate_shared_memory(gl.float32, [CAP_P2, V], rows_shared)
        gl.barrier()
        for h in gl.static_range(RATIO):
            w_h = gl.convert_layout(rec_w[h], gl.SliceLayout(1, uw_layout))
            uw_lds.store(ur_lds[h].load(uw_layout).to(gl.float32) * w_h[:, None])
            gl.barrier()
            uw_b = uw_lds.load(b32)
            for rb in gl.static_range(K // RB):
                kr_a = (
                    kr_lds[h].slice(rb * RB, RB, dim=1).permute([1, 0]).load(a32)
                ).to(gl.float32)
                s0 = gl.amd.gfx1250.wmma(
                    kr_a, uw_b, gl.zeros([RB, V], gl.float32, mma32)
                )
                rows = ckpt_lds.slice(h * K + rb * RB, RB, dim=0)
                s0 = ckpt_decay[h] * rows.load(mma32).to(gl.float32) + s0
                rows.store(s0.to(Checkpoint.dtype.element_ty))
            gl.barrier()
        gl.amd.gfx1250.tdm.async_store(ckpt_desc, [0, 0], ckpt_lds)
    gl.amd.gfx1250.tdm.async_wait(0)


@gluon.jit
def _store_split(xh_lds, xm_lds, xl_lds, rows, R0: gl.constexpr):
    """``rows`` as three bf16 terms hi + mid + lo, into the three buffers from row R0."""
    T: gl.constexpr = rows.shape[0]
    hi = rows.to(gl.bfloat16)
    rest = rows - hi.to(gl.float32)
    mid = rest.to(gl.bfloat16)
    xh_lds.slice(R0, T, dim=0).store(hi)
    xm_lds.slice(R0, T, dim=0).store(mid)
    xl_lds.slice(R0, T, dim=0).store((rest - mid.to(gl.float32)).to(gl.bfloat16))


@gluon.jit
def _load_replay_keys(
    base,
    committed,
    stride: gl.constexpr,
    K: gl.constexpr,
    CAP_P2: gl.constexpr,
    layout: gl.constexpr,
    dst,
):
    """Fill one head tile, zeroing rows beyond the committed cursor."""
    desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=base,
        shape=[committed, K],
        strides=[stride, 1],
        block_shape=[CAP_P2, K],
        layout=layout,
    )
    gl.amd.gfx1250.tdm.async_load(desc, [0, 0], dst)


@gluon.jit
def _project_head(
    xh_lds,
    xm_lds,
    xl_lds,
    c_h,
    k_h,
    u_h,
    w_h,
    d_h,
    p_h,
    K: gl.constexpr,
    V: gl.constexpr,
    CAP_P2: gl.constexpr,
    NW: gl.constexpr,
    shared_gram=None,
    REGISTER_REPLAY: gl.constexpr = False,
):
    """P = X S0 of one head into ``p_h`` [16, V], S0 = d C + K_rec^T diag(w) U_rec:
    the checkpoint ``c_h``, the records ``k_h`` and ``u_h``, the weights ``w_h`` and
    the decay ``d_h`` (one value repeated) in LDS."""
    mma16: gl.constexpr = _wmma_layout(NW, 32)
    a16: gl.constexpr = gl.DotOperandLayout(0, mma16, 8)
    b16: gl.constexpr = gl.DotOperandLayout(1, mma16, 8)
    mma32: gl.constexpr = _wmma_layout(NW, 4)
    a32: gl.constexpr = gl.DotOperandLayout(0, mma32, 2)
    b32: gl.constexpr = gl.DotOperandLayout(1, mma32, 2)
    KC: gl.constexpr = 32
    acc = gl.zeros([16, V], gl.float32, mma16)
    if shared_gram is None:
        gram = gl.zeros([16, CAP_P2], gl.float32, mma16)
    else:
        gram = shared_gram
    for kc in gl.static_range(K // KC):
        x_hi = xh_lds.slice(kc * KC, KC, dim=1).load(a16)
        x_mid = xm_lds.slice(kc * KC, KC, dim=1).load(a16)
        x_lo = xl_lds.slice(kc * KC, KC, dim=1).load(a16)
        c_b = c_h.slice(kc * KC, KC, dim=0).load(b16)
        acc = gl.amd.gfx1250.wmma(x_lo, c_b, acc)
        acc = gl.amd.gfx1250.wmma(x_mid, c_b, acc)
        acc = gl.amd.gfx1250.wmma(x_hi, c_b, acc)
        if shared_gram is None:
            kr_b = k_h.slice(kc * KC, KC, dim=1).permute([1, 0]).load(b16)
            gram = gl.amd.gfx1250.wmma(x_lo, kr_b, gram)
            gram = gl.amd.gfx1250.wmma(x_mid, kr_b, gram)
            gram = gl.amd.gfx1250.wmma(x_hi, kr_b, gram)
    # (X K_rec^T) diag(w) U_rec: the records past the cursor are zero rows.
    gram = gram * w_h.load(gl.SliceLayout(0, mma16))[None, :]
    if REGISTER_REPLAY:
        residual = gl.convert_layout(u_h, b32)
    else:
        residual = u_h.load(b32)
    rec = gl.amd.gfx1250.wmma(
        gl.convert_layout(gram, a32),
        residual.to(gl.float32),
        gl.zeros([16, V], gl.float32, mma32),
    )
    decay = gl.max(d_h.load(gl.BlockedLayout([CAP_P2], [32], [NW], [0])), 0)
    projection = decay * acc + gl.convert_layout(rec, mma16)
    if REGISTER_REPLAY:
        # Only the first eight WMMA rows carry k or q projections.
        halves = gl.permute(gl.reshape(projection, (2, 8, V)), (1, 2, 0))
        pair: gl.constexpr = gl.BlockedLayout([1, 1, 2], [1, 32, 1], [NW, 1, 1], [1, 0, 2])
        lower, _ = gl.split(gl.convert_layout(halves, pair))
        p_h.store(lower)
    else:
        p_h.store(projection)


@gluon.jit
def _flush_block(kt_b, uw_b, rows, decay, NW: gl.constexpr):
    """One block of checkpoint rows of the flush: rows = d rows + K_rec^T[rows] (W U),
    with ``kt_b`` the block's [RB, CAP] view of the record keys."""
    RB: gl.constexpr = rows.shape[0]
    V: gl.constexpr = rows.shape[1]
    mma32: gl.constexpr = _wmma_layout(NW, 4)
    a32: gl.constexpr = gl.DotOperandLayout(0, mma32, 2)
    s0 = gl.amd.gfx1250.wmma(
        kt_b.load(a32).to(gl.float32), uw_b, gl.zeros([RB, V], gl.float32, mma32)
    )
    s0 = decay * rows.load(mma32).to(gl.float32) + s0
    rows.store(s0.to(rows.dtype))


@gluon.jit
def _flush_block16(kt_b, uw_b, rows, decay, NW: gl.constexpr):
    """_flush_block by bf16 WMMA: ``kt_b`` the block's [RB, 2 * CAP] view of the record
    keys twice, ``uw_b`` the operand of W U as [hi; lo] bf16 rows."""
    RB: gl.constexpr = rows.shape[0]
    V: gl.constexpr = rows.shape[1]
    mma16: gl.constexpr = _wmma_layout(NW, 32)
    a16: gl.constexpr = gl.DotOperandLayout(0, mma16, 8)
    s0 = gl.amd.gfx1250.wmma(
        kt_b.load(a16), uw_b, gl.zeros([RB, V], gl.float32, mma16)
    )
    s0 = decay * rows.load(mma16).to(gl.float32) + s0
    rows.store(s0.to(rows.dtype))


@gluon.constexpr_function
def _mx32_layout(groups, num_warps):
    """A ``[groups, 32]`` layout of the 1x32 scale groups: a group over ``lanes``
    lanes of one wave (``32 // lanes`` columns a lane), the groups over the rest, as
    few lanes as the groups allow without repeating rows."""
    lanes = min(32, max(1, 32 * num_warps // groups))
    return gl.BlockedLayout(
        [1, 32 // lanes], [32 // lanes, lanes], [num_warps, 1], [1, 0]
    )


@gluon.jit
def _mx32_store(
    y, row, gcol, live, Output, OutScale, KG: gl.constexpr, N32K4: gl.constexpr
):
    """1x32 MXFP8 of bf16-valued ``y`` ``[groups, 32]``, each row one 32-column group
    (row ``row``, group column ``gcol`` of the ``[rows, KG * 32]`` GEMM input), as
    _fused_gdn_verify_chunk's OUT_MX32 epilogue: amax from the 1e-10 floor (capped at
    448 * 2^119), RoundUp ceil_pow2(amax / 448) as the e8m0 byte e, RNE(x * 2^(127 - e))
    to e4m3; the codes into Output and the byte into OutScale (n32k4 or row-major)."""
    amax = gl.max(gl.abs(y), 1)
    amax = gl.minimum(gl.maximum(amax, 1.0e-10), 448.0 * 6.646139978924579e35)
    bits = (amax * (1.0 / 448.0)).to(gl.uint32, bitcast=True)
    expo = ((bits >> 23) & 0xFF).to(gl.int32)
    expo = expo + (((bits & 0x7FFFFF) != 0) & (expo < 0xFF)).to(gl.int32)
    inv = ((254 - gl.minimum(expo, 253)).to(gl.uint32) << 23).to(
        gl.float32, bitcast=True
    )
    q8 = gl.minimum(gl.maximum(y * inv[:, None], -448.0), 448.0)
    col = gl.arange(0, 32, layout=gl.SliceLayout(0, y.type.layout))[None, :]
    gl.store(
        Output + row[:, None] * (KG * 32) + gcol[:, None] * 32 + col,
        q8.to(Output.dtype.element_ty),
        mask=live[:, None] & (col < 32),
    )
    if N32K4:
        s_off = (row // 32) * (KG * 32) + (gcol // 4) * 128 + (row % 32) * 4 + gcol % 4
    else:
        s_off = row * KG + gcol
    gl.store(OutScale + s_off, expo.to(gl.uint8), mask=live)


@gluon.jit
def _verify_dot4(coefficients, values, result_layout: gl.constexpr):
    """Reproduce the reference eight-wave FP32 reduction for four tokens."""
    terms = coefficients[:, :, :, None] * values[:, None, :, :]
    t = gl.permute(terms, (0, 1, 3, 2))
    pairs = gl.reshape(t, (terms.shape[0], terms.shape[1], terms.shape[3], 2, 2))
    even, odd = gl.split(pairs)
    p0, p2 = gl.split(even)
    p1, p3 = gl.split(odd)
    return gl.convert_layout((p0 + p2) + (p1 + p3), result_layout)


@gluon.jit
def _load_replay_residual(base, committed, stride, layout: gl.constexpr):
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, layout))[:, None]
    col = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))[None, :]
    return gl.load(base + row * stride + col, mask=row < committed, other=0)


@gluon.jit
def _verify_fold_residual(uw, key_head, decay_head, ckpt_blocks, uw2_lds, kr2_lds, h,
                          CAP_P2: gl.constexpr, NB: gl.constexpr, RB: gl.constexpr,
                          NW: gl.constexpr, uw_layout: gl.constexpr, one_layout: gl.constexpr,
                          b16: gl.constexpr):
    uw_hi = uw.to(gl.bfloat16)
    uw2_lds.slice(0, CAP_P2, dim=0).store(uw_hi)
    uw2_lds.slice(CAP_P2, CAP_P2, dim=0).store(
        (uw - uw_hi.to(gl.float32)).to(gl.bfloat16)
    )
    k_h = key_head.load(uw_layout)
    kr2_lds.slice(0, CAP_P2, dim=0).store(k_h)
    kr2_lds.slice(CAP_P2, CAP_P2, dim=0).store(k_h)
    decay_h = gl.max(decay_head.load(one_layout), 0)
    gl.barrier()
    uw_b = uw2_lds.load(b16)
    for rb in gl.static_range(NB):
        _flush_block16(
            kr2_lds.slice(rb * RB, RB, dim=1).permute([1, 0]),
            uw_b,
            ckpt_blocks.index(h * NB + rb),
            decay_h,
            NW,
        )


_verify_chunk_mat_repr = make_kernel_repr(
    "_fused_gdn_verify_chunk_mat", ["RATIO", "T_MAX", "CAP", "NW"]
)


@gluon.jit(repr=_verify_chunk_mat_repr)
def _fused_gdn_verify_chunk_mat(
    QueryStartLoc,
    SlotIdx,
    ConvIndices,
    NumAccepted,
    WritePos,
    Checkpoint,
    ConvState,
    Projection,
    ConvWeight,
    BA,
    ALog,
    DtBias,
    RecordG,
    RecordK,
    RecordU,
    NormWeight,
    Output,
    ConvBias,
    scale,
    eps,
    proj_token_stride: gl.constexpr,
    ba_token_stride: gl.constexpr,
    conv_index_stride: gl.constexpr,
    conv_slot_stride: gl.constexpr,
    conv_channel_stride: gl.constexpr,
    conv_width_stride: gl.constexpr,
    ckpt_slot_stride: gl.constexpr,
    rk_slot_stride: gl.constexpr,
    rk_head_stride: gl.constexpr,
    rk_pos_stride: gl.constexpr,
    ru_slot_stride: gl.constexpr,
    ru_head_stride: gl.constexpr,
    ru_pos_stride: gl.constexpr,
    rg_slot_stride: gl.constexpr,
    rg_head_stride: gl.constexpr,
    rg_pos_stride: gl.constexpr,
    KH: gl.constexpr,
    VH: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    RATIO: gl.constexpr,
    T_MAX: gl.constexpr,
    CAP: gl.constexpr,
    NW: gl.constexpr,
    PAD_SLOT_ID: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    UNROLL_HEADS: gl.constexpr = False,
    SPLIT: gl.constexpr = 1,
    Tickets=None,
    TICKET_SEM: gl.constexpr = "release",
    OUT_MX32: gl.constexpr = False,
    N32K4: gl.constexpr = False,
    OutScale=None,
    FLUSH_BF16: gl.constexpr = False,
    GROUPED_REPLAY: gl.constexpr = False,
    REGISTER_REPLAY: gl.constexpr = False,
    DEFER_TICKET: gl.constexpr = False,
    DIRECT_OUT_U: gl.constexpr = False,
):
    """The verify step of _fused_gdn_verify_chunk with the window in matrix form.

    P = X S0 is as in _fused_gdn_verify_chunk. The window's tokens then run as small
    matrix products: with Gamma[t, i] = G_t / G_i (i <= t), L_k = Gamma * (k_t . k_i)
    for i < t and L_q = Gamma * (q_t . k_i) for i <= t,

        u = beta * (v - G k S0 - L_k u)    (fixed point, exact after T_MAX steps)
        o = G q S0 + L_q u

    A thread holds a (value head, column) pair with the token matrices whole. The
    heads and the checkpoint row blocks run as loops over plain views of the LDS."""
    # SPLIT programs share a key head, RATIO value heads each (RATIO * SPLIT in
    # the group): the q|k side runs in each, and the last to arrive writes the
    # q|k conv window (an atomic ticket, after every program has read it).
    gl.static_assert(VH == RATIO * KH * SPLIT, "VH must be RATIO * SPLIT * KH")
    gl.static_assert(SPLIT == triton.next_power_of_2(SPLIT), "SPLIT: a power of 2")
    gl.static_assert(K == V, "the record tiles share one column index")
    gl.static_assert(RATIO == triton.next_power_of_2(RATIO), "RATIO: a power of 2")
    gl.static_assert(CAP >= 2 * T_MAX, "the records must hold two windows")
    T_P2: gl.constexpr = triton.next_power_of_2(T_MAX)
    CAP_P2: gl.constexpr = triton.next_power_of_2(CAP)
    gl.static_assert(2 * T_P2 <= 16, "the q|k rows of the window fill one WMMA tile")
    gl.static_assert(CAP_P2 <= 32, "the record gates of a head fit in one wave")
    RB: gl.constexpr = 32  # checkpoint rows per block of the flush product
    NB: gl.constexpr = K // RB
    seq_group = gl.program_id(0)
    seq = seq_group // (KH * SPLIT)
    group = seq_group % (KH * SPLIT)  # of RATIO value heads
    kgroup = group // SPLIT  # the key head
    bos = gl.load(QueryStartLoc + seq)
    tokens = gl.load(QueryStartLoc + seq + 1) - bos
    slot = gl.load(SlotIdx + seq)
    conv_slot = gl.load(ConvIndices + seq * conv_index_stride)
    accepted = gl.load(NumAccepted + seq)
    valid = (tokens > 0) & (slot != PAD_SLOT_ID) & (conv_slot != PAD_SLOT_ID)
    if not valid:
        # A padded sequence (graph padding) or an empty window changes nothing.
        return
    tokens = gl.where(valid, tokens, 0)
    bos = gl.where(valid, bos, 0)
    slot = gl.where(valid, slot, 0).to(gl.int64)
    conv_slot = gl.where(valid, conv_slot, 0).to(gl.int64)
    accepted = gl.where(valid, accepted, 1)
    last = gl.maximum(tokens, 1) - 1
    # The window in matrix form: L4 is [RATIO, t, i, v], a thread holds one (value
    # head, column) pair with the t x i token matrices whole.
    # The waves split the heads, then V (at most V / 32 waves); the rest repeat.
    gl.static_assert(RATIO <= NW, "a wave per value head at least")
    VW: gl.constexpr = min(NW // RATIO, V // 32)
    SV: gl.constexpr = V // (32 * VW)
    gl.static_assert(SV * 32 * VW == V, "V over the lanes of VW waves")
    cols_per_lane: gl.constexpr = 1 if REGISTER_REPLAY else SV
    L4: gl.constexpr = gl.BlockedLayout(
        [1, T_P2, T_P2, cols_per_lane], [1, 1, 1, 32], [NW // VW, 1, 1, VW], [3, 2, 1, 0]
    )
    MAT: gl.constexpr = gl.SliceLayout(3, L4)  # [RATIO, t, i]
    ROWT: gl.constexpr = gl.SliceLayout(2, L4)  # [RATIO, t, v]
    ROWI: gl.constexpr = gl.SliceLayout(1, L4)  # [RATIO, i, v]
    VT: gl.constexpr = gl.SliceLayout(2, MAT)  # [RATIO, t]
    VI: gl.constexpr = gl.SliceLayout(1, MAT)  # [RATIO, i]
    VR: gl.constexpr = gl.SliceLayout(2, ROWT)  # [RATIO, t], broadcast over v
    # Plain LDS layouts; a buffer indexed by a loop carries one rank less than its
    # shape (the multibuffer form).
    vec_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    rows_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    flat3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    # The checkpoints of the group: one TDM copy of the [RATIO * K, V] rows, each
    # row padded by 16 B. The loops index them as [RATIO, K, V] and as blocks of RB
    # rows (the padding follows the flat offset, so the views agree).
    ckpt_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[V, 8]], [RATIO * K, V], [1, 0]
    )
    ckpt_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=Checkpoint + slot * ckpt_slot_stride + group * RATIO * K * V,
        shape=[RATIO * K, V],
        strides=[V, 1],
        block_shape=[RATIO * K, V],
        layout=ckpt_shared,
    )
    ckpt_lds = gl.allocate_shared_memory(
        Checkpoint.dtype.element_ty, [RATIO * K, V], ckpt_shared
    )
    gl.amd.gfx1250.tdm.async_load(ckpt_desc, [0, 0], ckpt_lds)
    ckpt_heads = ckpt_lds.reinterpret(
        Checkpoint.dtype.element_ty,
        [RATIO, K, V],
        gl.PaddedSharedLayout.with_identity_for([[V, 8]], [K, V], [1, 0]),
    )
    ckpt_blocks = ckpt_lds.reinterpret(
        Checkpoint.dtype.element_ty,
        [RATIO * NB, RB, V],
        gl.PaddedSharedLayout.with_identity_for([[V, 8]], [RB, V], [1, 0]),
    )
    # Every load that needs only the indices goes out before the cursor is used.
    write_pos = gl.load(WritePos + slot)
    # The window's k|q rows X [16, K] (k_t in rows 0.., q_t in rows T_P2..), zeros
    # below: fp32, and as three bf16 terms hi + mid + lo (to 2^-27 of X) for the
    # WMMAs against the bf16 checkpoints and record keys.
    x_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 4]], [16, K], [1, 0]
    )
    xs_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [16, K], [1, 0]
    )
    zeros_x: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
    if REGISTER_REPLAY:
        # The conv phase overwrites all eight live rows before any load.
        x_lds = gl.allocate_shared_memory(gl.float32, [16, K], x_shared)
        xh_lds = gl.allocate_shared_memory(gl.bfloat16, [16, K], xs_shared)
        xm_lds = gl.allocate_shared_memory(gl.bfloat16, [16, K], xs_shared)
        xl_lds = gl.allocate_shared_memory(gl.bfloat16, [16, K], xs_shared)
        x_lds.slice(8, 8, dim=0).store(gl.full((8, K), 0, gl.float32, layout=zeros_x))
        zeros_upper = gl.full((8, K), 0, gl.bfloat16, layout=zeros_x)
        xh_lds.slice(8, 8, dim=0).store(zeros_upper)
        xm_lds.slice(8, 8, dim=0).store(zeros_upper)
        xl_lds.slice(8, 8, dim=0).store(zeros_upper)
    else:
        x_lds = gl.allocate_shared_memory(
            gl.float32, [16, K], x_shared, gl.zeros([16, K], gl.float32, layout=zeros_x)
        )
        zeros_xs = gl.zeros([16, K], gl.bfloat16, layout=zeros_x)
        xh_lds = gl.allocate_shared_memory(gl.bfloat16, [16, K], xs_shared, zeros_xs)
        xm_lds = gl.allocate_shared_memory(gl.bfloat16, [16, K], xs_shared, zeros_xs)
        xl_lds = gl.allocate_shared_memory(gl.bfloat16, [16, K], xs_shared, zeros_xs)
    # Phase 1 loads: the conv operands (q|k channels, then the heads' v channels).
    channels_per_lane: gl.constexpr = 2 if GROUPED_REPLAY and (NW == 8 or REGISTER_REPLAY) else 1
    conv_layout: gl.constexpr = gl.BlockedLayout([channels_per_lane], [32], [NW], [0])
    cq = gl.arange(0, 2 * K, layout=conv_layout)
    qk_channel = gl.where(cq < K, kgroup * K + cq, KH * K + kgroup * K + cq - K)
    cv = gl.arange(0, RATIO * V, layout=conv_layout)
    v_channel = 2 * KH * K + group * RATIO * V + cv
    qk_ops = _conv_operands(
        ConvWeight,
        ConvBias,
        ConvState,
        Projection,
        qk_channel,
        conv_slot,
        accepted,
        bos,
        last,
        conv_slot_stride,
        conv_channel_stride,
        conv_width_stride,
        proj_token_stride,
        T_MAX,
        HAS_BIAS,
    )
    v_ops = _conv_operands(
        ConvWeight,
        ConvBias,
        ConvState,
        Projection,
        v_channel,
        conv_slot,
        accepted,
        bos,
        last,
        conv_slot_stride,
        conv_channel_stride,
        conv_width_stride,
        proj_token_stride,
        T_MAX,
        HAS_BIAS,
    )
    # The norm's z and weight, in the window's [RATIO, t, v] layout.
    oh = gl.arange(0, RATIO, layout=gl.SliceLayout(1, VR))[:, None, None]
    ot = gl.arange(0, T_P2, layout=gl.SliceLayout(0, VR))[None, :, None]
    ov = gl.arange(0, V, layout=gl.SliceLayout(0, gl.SliceLayout(1, ROWT)))
    ov = ov[None, None, :]
    live3 = (ot < tokens) & (oh >= 0) & (ov < V)
    z = gl.load(
        Projection
        + (bos + ot) * proj_token_stride
        + 2 * KH * K
        + VH * V
        + (group * RATIO + oh) * V
        + ov,
        mask=live3,
        other=0.0,
    )
    weight = gl.load(NormWeight + ov).to(gl.float32)
    # Phase 2 loads: the gates of the window, one (head, token) a lane, and the
    # records' gates, one (head, record) a lane with the head's gates whole.
    gt_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1], [32 // T_P2, T_P2], [NW, 1], [1, 0]
    )
    gh = gl.arange(0, RATIO, layout=gl.SliceLayout(1, gt_layout))[:, None]
    gt = gl.arange(0, T_P2, layout=gl.SliceLayout(0, gt_layout))[None, :]
    g_live = (gt < tokens) & (gh >= 0)
    g_row = (bos + gl.minimum(gt, last)) * ba_token_stride
    g_head = group * RATIO + gh
    b = gl.load(BA + g_row + g_head).to(gl.float32)
    a = gl.load(BA + g_row + VH + g_head).to(gl.float32)
    a_log = gl.load(ALog + g_head).to(gl.float32)
    dt_bias = gl.load(DtBias + g_head).to(gl.float32)
    rg_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, CAP_P2], [32 // CAP_P2, CAP_P2, 1], [NW, 1, 1], [2, 1, 0]
    )
    rw_layout: gl.constexpr = gl.SliceLayout(2, rg_layout)  # [RATIO, CAP_P2]
    rh = gl.arange(0, RATIO, layout=gl.SliceLayout(1, rw_layout))[:, None]
    rj = gl.arange(0, CAP_P2, layout=gl.SliceLayout(0, rw_layout))[None, :]
    rl = gl.arange(0, CAP_P2, layout=gl.SliceLayout(0, gl.SliceLayout(1, rg_layout)))
    rl = rl[None, None, :]
    g_rec = gl.load(
        RecordG
        + slot * rg_slot_stride
        + (group * RATIO + rh[:, :, None]) * rg_head_stride
        + rl * rg_pos_stride,
        mask=(rl < CAP) & (rh[:, :, None] >= 0),
        other=0.0,
    )
    committed = gl.maximum(write_pos, 0)
    flush = committed + 2 * T_MAX > CAP
    first = gl.where(flush, 0, committed)
    # The committed records of each head, by TDM: the rows past the cursor are out
    # of the descriptor's bounds, so they arrive as zeros. Rows padded as the
    # checkpoints.
    rec_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [CAP_P2, K], [1, 0]
    )
    kr_heads = gl.allocate_shared_memory(
        RecordK.dtype.element_ty,
        [1 if GROUPED_REPLAY else RATIO, CAP_P2, K],
        rec_shared,
    )
    if GROUPED_REPLAY:
        _load_replay_keys(
            RecordK + slot * rk_slot_stride + group * RATIO * rk_head_stride,
            committed,
            rk_pos_stride,
            K,
            CAP_P2,
            rec_shared,
            kr_heads.index(0),
        )
    if REGISTER_REPLAY:
        gl.static_assert((GROUPED_REPLAY or SPLIT > 1) and UNROLL_HEADS)
        gl.static_assert((CAP_P2, K, V, T_P2, NW) == (16, 128, 128, 4, 4))
        gl.static_assert(RATIO == 1 or RATIO == 2)
        if not GROUPED_REPLAY:
            for hr in gl.static_range(RATIO):
                _load_replay_keys(
                    RecordK + slot * rk_slot_stride + (group * RATIO + hr) * rk_head_stride,
                    committed,
                    rk_pos_stride,
                    K,
                    CAP_P2,
                    rec_shared,
                    kr_heads.index(hr),
                )
        replay_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
        residual_heads = ()
        for h in gl.static_range(RATIO):
            residual = _load_replay_residual(
                RecordU + slot * ru_slot_stride + (group * RATIO + h) * ru_head_stride,
                committed, ru_pos_stride, replay_layout,
            )
            residual_heads += (residual,)
    else:
        ur_heads = gl.allocate_shared_memory(
            RecordU.dtype.element_ty, [RATIO, CAP_P2, V], rec_shared
        )
        for h in range(RATIO):
            head = group * RATIO + h
            ur_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=RecordU + slot * ru_slot_stride + head * ru_head_stride,
                shape=[committed, V],
                strides=[ru_pos_stride, 1],
                block_shape=[CAP_P2, V],
                layout=rec_shared,
            )
            if not GROUPED_REPLAY:
                _load_replay_keys(
                    RecordK + slot * rk_slot_stride + head * rk_head_stride,
                    committed,
                    rk_pos_stride,
                    K,
                    CAP_P2,
                    rec_shared,
                    kr_heads.index(h),
                )
            gl.amd.gfx1250.tdm.async_load(ur_desc, [0, 0], ur_heads.index(h))
    # Record weights w_j = exp(sum of the gates after j) and the checkpoint's decay
    # d = exp(sum of the committed gates), per head into LDS for the loops.
    g_rec = gl.where(rl < committed, g_rec, 0.0)
    after = gl.sum(gl.where(rl > rj[:, :, None], g_rec, 0.0), 2)
    rec_w = gl.where(rj < committed, exp_scaled(1.0, after), 0.0)
    ckpt_decay = exp_scaled(1.0, gl.sum(g_rec, 2)) + gl.zeros_like(rec_w)
    w_lds = gl.allocate_shared_memory(gl.float32, [RATIO, CAP_P2], rows_shared, rec_w)
    d_lds = gl.allocate_shared_memory(
        gl.float32, [RATIO, CAP_P2], rows_shared, ckpt_decay
    )
    w_lds = w_lds.reinterpret(gl.float32, [RATIO, CAP_P2], vec_shared)
    d_lds = d_lds.reinterpret(gl.float32, [RATIO, CAP_P2], vec_shared)
    one_layout: gl.constexpr = gl.BlockedLayout([CAP_P2], [32], [NW], [0])
    # The window's gates g and betas.
    g = gl.where(g_live, -exp_scaled(1.0, a_log) * softplus(a + dt_bias), 0.0)
    beta = _sigmoid(b).to(gl.bfloat16).to(gl.float32)
    # Phase 1: the conv of the window (the new conv window goes out at the end).
    # bf16 holds the conv outputs exactly (they are rounded to bf16).
    conv_qk = _conv_window(
        qk_ops,
        T_MAX,
        T_P2,
        2 * K,
        valid,
        tokens,
        conv_width_stride,
        gl.bfloat16,
        False,
        True,
    )
    conv_v = _conv_window(
        v_ops,
        T_MAX,
        T_P2,
        RATIO * V,
        valid,
        tokens,
        conv_width_stride,
        gl.bfloat16,
        False,
        True,
    )
    if SPLIT > 1 and not DEFER_TICKET:
        gl.barrier()
        lane = gl.arange(0, 32 * NW, layout=conv_layout)
        ticket = gl.atomic_add(
            Tickets + conv_slot * KH + kgroup + lane * 0,
            gl.full([32 * NW], 1, gl.int32, layout=conv_layout),
            mask=(lane == 0) & valid,
            sem=TICKET_SEM,
            scope="gpu",
        )
        ticket = gl.max(gl.where(lane == 0, ticket, 0), 0)
        qk_owner = (ticket & (SPLIT - 1)) == SPLIT - 1
    norm_layout: gl.constexpr = _row_layout(T_P2, NW)
    conv_rows = conv_qk.reinterpret(gl.bfloat16, [T_P2, 2 * K], rows_shared)
    q_rows = conv_rows.slice(0, K, dim=1).load(norm_layout).to(gl.float32)
    k_rows = conv_rows.slice(K, K, dim=1).load(norm_layout).to(gl.float32)
    q_rows = q_rows * (gl.rsqrt(gl.sum(q_rows * q_rows, 1) + 1.0e-6) * scale)[:, None]
    k_rows = l2norm(k_rows)
    x_lds.slice(0, T_P2, dim=0).store(k_rows)
    x_lds.slice(T_P2, T_P2, dim=0).store(q_rows)
    _store_split(xh_lds, xm_lds, xl_lds, k_rows, 0)
    _store_split(xh_lds, xm_lds, xl_lds, q_rows, T_P2)
    keys_lds = gl.allocate_shared_memory(
        RecordK.dtype.element_ty,
        [T_P2, K],
        rows_shared,
        k_rows.to(RecordK.dtype.element_ty),
    )
    # Phase 3: P = X S0 for each head, [16, V], into LDS: rows k_t S0 and q_t S0,
    # with S0 = d C + K_rec^T diag(w) U_rec.
    mma32: gl.constexpr = _wmma_layout(NW, 4)
    a32: gl.constexpr = gl.DotOperandLayout(0, mma32, 2)
    b32: gl.constexpr = gl.DotOperandLayout(1, mma32, 2)
    P_ROWS: gl.constexpr = 8 if REGISTER_REPLAY else 16
    p_lds = gl.allocate_shared_memory(gl.float32, [RATIO, P_ROWS, V], rows_shared)
    gl.amd.gfx1250.tdm.async_wait(0)
    gl.barrier()
    if SPLIT > 1 and DEFER_TICKET:
        t_lane = gl.arange(0, 32 * NW, layout=conv_layout)
        t_raw = gl.atomic_add(
            Tickets + conv_slot * KH + kgroup + t_lane * 0,
            gl.full([32 * NW], 1, gl.int32, layout=conv_layout),
            mask=(t_lane == 0) & valid,
            sem=TICKET_SEM,
            scope="gpu",
        )
    if DIRECT_OUT_U and not GROUPED_REPLAY:
        for hk in gl.static_range(RATIO):
            k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=RecordK
                + slot * rk_slot_stride
                + (group * RATIO + hk) * rk_head_stride
                + first * rk_pos_stride,
                shape=[tokens, K],
                strides=[rk_pos_stride, 1],
                block_shape=[T_P2, K],
                layout=rows_shared,
            )
            gl.amd.gfx1250.tdm.async_store(k_desc, [0, 0], keys_lds)
    if GROUPED_REPLAY:
        _conv_state_store(qk_ops, T_MAX, valid, tokens, conv_width_stride)
        _conv_state_store(v_ops, T_MAX, valid, tokens, conv_width_stride)
        kt = gl.arange(0, T_P2, layout=gl.SliceLayout(1, norm_layout))[:, None]
        ki = gl.arange(0, K, layout=gl.SliceLayout(0, norm_layout))[None, :]
        for head_offset in gl.static_range(RATIO):
            key_dst = (
                RecordK
                + slot * rk_slot_stride
                + (group * RATIO + head_offset) * rk_head_stride
            )
            gl.store(
                key_dst + (first + kt) * rk_pos_stride + ki,
                k_rows.to(RecordK.dtype.element_ty),
                mask=kt < tokens,
            )
        gl.store(
            RecordG
            + slot * rg_slot_stride
            + g_head * rg_head_stride
            + (first + gt) * rg_pos_stride,
            g,
            mask=g_live,
        )
    # The window's Gram X X^T by f32 WMMA: k_t . k_i in rows t, columns i, and
    # q_t . k_i in rows T_P2 + t.
    xx = gl.amd.gfx1250.wmma(
        x_lds.load(a32),
        x_lds.permute([1, 0]).load(b32),
        gl.zeros([16, 16], gl.float32, mma32),
    )
    xx_lds = gl.allocate_shared_memory(gl.float32, [16, 16], rows_shared, xx)
    if GROUPED_REPLAY:
        # Both value heads consume the same committed normalized key rows.
        # Compute their Gram matrix once in the exact stock accumulation order.
        shared_a16: gl.constexpr = gl.DotOperandLayout(0, _wmma_layout(NW, 32), 8)
        shared_b16: gl.constexpr = gl.DotOperandLayout(1, _wmma_layout(NW, 32), 8)
        gram = gl.zeros([16, CAP_P2], gl.float32, _wmma_layout(NW, 32))
        for kc in gl.static_range(K // 32):
            kb = (
                kr_heads.index(0)
                .slice(kc * 32, 32, dim=1)
                .permute([1, 0])
                .load(shared_b16)
            )
            gram = gl.amd.gfx1250.wmma(
                xl_lds.slice(kc * 32, 32, dim=1).load(shared_a16), kb, gram
            )
            gram = gl.amd.gfx1250.wmma(
                xm_lds.slice(kc * 32, 32, dim=1).load(shared_a16), kb, gram
            )
            gram = gl.amd.gfx1250.wmma(
                xh_lds.slice(kc * 32, 32, dim=1).load(shared_a16), kb, gram
            )
    else:
        gram = None
    if UNROLL_HEADS:
        # The heads unrolled, so that their WMMA chains (and the Gram's) interleave;
        # each product sums in the same order, so the results are the loop's bits.
        for hu in gl.static_range(RATIO):
            _project_head(
                xh_lds,
                xm_lds,
                xl_lds,
                ckpt_heads.index(hu),
                kr_heads.index(0 if GROUPED_REPLAY else hu),
                residual_heads[hu] if REGISTER_REPLAY else ur_heads.index(hu),
                w_lds.index(hu),
                d_lds.index(hu),
                p_lds.index(hu),
                K,
                V,
                CAP_P2,
                NW,
                gram,
                REGISTER_REPLAY,
            )
    else:
        for h in range(RATIO):
            _project_head(
                xh_lds,
                xm_lds,
                xl_lds,
                ckpt_heads.index(h),
                kr_heads.index(h),
                ur_heads.index(h),
                w_lds.index(h),
                d_lds.index(h),
                p_lds.index(h),
                K,
                V,
                CAP_P2,
                NW,
            )
    if flush & valid:
        # S0 = d C + K_rec^T diag(w) U_rec, one head and one block of checkpoint rows
        # at a time, back into the LDS rows it came from and out by TDM. Right after
        # P (the last reader of C), so the store overlaps the window.
        uw_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
        if FLUSH_BF16:
            # K_rec^T (W U) as one bf16 WMMA a tile: [K_rec^T | K_rec^T] [hi; lo],
            # with W U = hi + lo to 2^-17 (the checkpoint is bf16).
            mma16: gl.constexpr = _wmma_layout(NW, 32)
            b16: gl.constexpr = gl.DotOperandLayout(1, mma16, 8)
            rec2_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
                [[K, 8]], [2 * CAP_P2, K], [1, 0]
            )
            uw2_lds = gl.allocate_shared_memory(
                gl.bfloat16, [2 * CAP_P2, V], rec2_shared
            )
            kr2_lds = gl.allocate_shared_memory(
                RecordK.dtype.element_ty, [2 * CAP_P2, K], rec2_shared
            )
            if REGISTER_REPLAY:
                for h in gl.static_range(RATIO):
                    gl.barrier()
                    w_h = w_lds.index(h).load(gl.SliceLayout(1, uw_layout))
                    uw = gl.convert_layout(residual_heads[h], uw_layout).to(gl.float32) * w_h[:, None]
                    _verify_fold_residual(
                        uw, kr_heads.index(0 if GROUPED_REPLAY else h), d_lds.index(h),
                        ckpt_blocks, uw2_lds, kr2_lds, h, CAP_P2, NB, RB, NW, uw_layout, one_layout, b16,
                    )
            else:
                for h in range(RATIO):
                    gl.barrier()
                    w_h = w_lds.index(h).load(gl.SliceLayout(1, uw_layout))
                    uw = ur_heads.index(h).load(uw_layout).to(gl.float32) * w_h[:, None]
                    _verify_fold_residual(
                        uw, kr_heads.index(0 if GROUPED_REPLAY else h), d_lds.index(h),
                        ckpt_blocks, uw2_lds, kr2_lds, h, CAP_P2, NB, RB, NW, uw_layout, one_layout, b16,
                    )
        elif REGISTER_REPLAY:
            # The FP32 flush on the residuals held in registers (the bits of the
            # LDS form below).
            uw_lds = gl.allocate_shared_memory(gl.float32, [CAP_P2, V], rows_shared)
            for h in gl.static_range(RATIO):
                gl.barrier()
                w_h = w_lds.index(h).load(gl.SliceLayout(1, uw_layout))
                u_h = gl.convert_layout(residual_heads[h], uw_layout)
                uw_lds.store(u_h.to(gl.float32) * w_h[:, None])
                decay_h = gl.max(d_lds.index(h).load(one_layout), 0)
                gl.barrier()
                uw_b = uw_lds.load(b32)
                k_h = kr_heads.index(0)
                for rb in gl.static_range(NB):
                    _flush_block(
                        k_h.slice(rb * RB, RB, dim=1).permute([1, 0]),
                        uw_b,
                        ckpt_blocks.index(h * NB + rb),
                        decay_h,
                        NW,
                    )
        else:
            uw_lds = gl.allocate_shared_memory(gl.float32, [CAP_P2, V], rows_shared)
            for h in range(RATIO):
                gl.barrier()
                w_h = w_lds.index(h).load(gl.SliceLayout(1, uw_layout))
                u_h = ur_heads.index(h).load(uw_layout)
                uw_lds.store(u_h.to(gl.float32) * w_h[:, None])
                decay_h = gl.max(d_lds.index(h).load(one_layout), 0)
                gl.barrier()
                uw_b = uw_lds.load(b32)
                k_h = kr_heads.index(0 if GROUPED_REPLAY else h)
                for rb in gl.static_range(NB):
                    _flush_block(
                        k_h.slice(rb * RB, RB, dim=1).permute([1, 0]),
                        uw_b,
                        ckpt_blocks.index(h * NB + rb),
                        decay_h,
                        NW,
                    )
        gl.barrier()
        gl.amd.gfx1250.tdm.async_store(ckpt_desc, [0, 0], ckpt_lds)
    tt = gl.arange(0, T_P2, layout=gl.SliceLayout(0, VT))[None, :]
    ii = gl.arange(0, T_P2, layout=gl.SliceLayout(0, VI))[None, :]
    t3 = tt[:, :, None]
    i3 = ii[:, None, :]
    # cum_t = sum of g up to t: the tokens sit whole in a thread, so a masked sum.
    g_i = gl.convert_layout(g, VI)
    cum = gl.sum(gl.where(i3 <= t3, g_i[:, None, :], 0.0), 2)
    gamma = exp_scaled(1.0, cum[:, :, None] - gl.convert_layout(cum, VI)[:, None, :])
    gl.barrier()
    TI: gl.constexpr = gl.SliceLayout(0, MAT)  # [t, i]
    dot_kk = xx_lds.slice(0, T_P2, dim=0).slice(0, T_P2, dim=1).load(TI)
    dot_qk = xx_lds.slice(T_P2, T_P2, dim=0).slice(0, T_P2, dim=1).load(TI)
    l_k = gl.where(i3 < t3, gamma * dot_kk[None, :, :], 0.0)
    l_q = gl.where(i3 <= t3, gamma * dot_qk[None, :, :], 0.0)
    # P rows k_t S0 and q_t S0, and v, as [RATIO, t, v].
    p3 = p_lds.reinterpret(gl.float32, [RATIO, P_ROWS, V], flat3)
    p_k = p3.slice(0, T_P2, dim=1).load(ROWT)
    p_q = p3.slice(T_P2, T_P2, dim=1).load(ROWT)
    v3 = conv_v.reinterpret(gl.bfloat16, [T_P2, RATIO, V], flat3).permute([1, 0, 2])
    value = v3.load(ROWT).to(gl.float32)
    decay = gl.convert_layout(exp_scaled(1.0, cum), VR)[:, :, None]
    beta_r = gl.convert_layout(beta, VR)[:, :, None]
    # u = beta (v - G k S0 - L_k u): row t is exact after t + 1 steps. A runtime
    # trip count keeps the loop rolled. The rows past the tokens stay zero (their
    # inputs can be stale LDS), so the products over i never meet a NaN.
    u_live = ot < tokens
    rhs = gl.where(u_live, value - decay * p_k, 0.0)
    u = beta_r * rhs
    for _ in range(tokens - 1):
        u_i = gl.convert_layout(u, ROWI)
        if REGISTER_REPLAY:
            delta = _verify_dot4(l_k, u_i, ROWT)
        else:
            delta = gl.sum(l_k[:, :, :, None] * u_i[:, None, :, :], 2)
        u = beta_r * (rhs - delta)
        u = gl.where(u_live, u, 0.0)
    u_i = gl.convert_layout(u, ROWI)
    if REGISTER_REPLAY:
        delta_q = _verify_dot4(l_q, u_i, ROWT)
    else:
        delta_q = gl.sum(l_q[:, :, :, None] * u_i[:, None, :, :], 2)
    readout = decay * p_q + delta_q
    # Phase 4: the gated RMSNorm of the readout (rounded to bf16 first); the output
    # [t, RATIO * V] and the records u [RATIO, t, V] into LDS for TDM stores.
    core = readout.to(gl.bfloat16).to(gl.float32)
    if REGISTER_REPLAY:
        # Preserve stock rounding with one wave per 32-column partial sum.
        parts: gl.constexpr = gl.BlockedLayout(
            [1, T_P2, 1, 1], [1, 1, 1, 32], [NW // VW, 1, VW, 1], [3, 2, 1, 0]
        )
        core4 = gl.convert_layout(gl.reshape(core, (RATIO, T_P2, 4, 32)), parts)
        partial = gl.sum(core4 * core4, 3)
        rms = gl.convert_layout(gl.rsqrt(gl.sum(partial, 2) / V + eps), VR)
    else:
        rms = gl.rsqrt(gl.sum(core * core, 2) / V + eps)
    normalized = core * rms[:, :, None] * weight * _silu_fast(z.to(gl.float32))
    USE_DIRECT_OUT_U: gl.constexpr = DIRECT_OUT_U and OUT_MX32 and (RATIO == 1) and (VW == 4) and (SV == 1)
    if USE_DIRECT_OUT_U:
        gl.static_assert(V == 128)
        y_reg = gl.reshape(
            gl.permute(
                gl.reshape(normalized.to(gl.bfloat16).to(gl.float32), [T_P2, 4, 32]),
                [1, 0, 2],
            ),
            [4 * T_P2, 32],
        )
        r_reg = gl.arange(0, 4 * T_P2, layout=gl.SliceLayout(1, y_reg.type.layout))
        _mx32_store(
            y_reg,
            bos + (r_reg % T_P2),
            group * 4 + (r_reg // T_P2),
            (r_reg % T_P2) < tokens,
            Output,
            OutScale,
            VH * V // 32,
            N32K4,
        )
        u_2d = gl.reshape(u.to(RecordU.dtype.element_ty), [T_P2, V])
        ut = gl.arange(0, T_P2, layout=gl.SliceLayout(1, u_2d.type.layout))[:, None]
        uv = gl.arange(0, V, layout=gl.SliceLayout(0, u_2d.type.layout))[None, :]
        gl.store(
            RecordU
            + slot * ru_slot_stride
            + group * ru_head_stride
            + (first + ut) * ru_pos_stride
            + uv,
            u_2d,
            mask=valid & (ut < tokens),
        )
    else:
        o_dtype: gl.constexpr = gl.bfloat16 if OUT_MX32 else Output.dtype.element_ty
        o_lds = gl.allocate_shared_memory(o_dtype, [T_P2, RATIO, V], flat3)
        o_lds.permute([1, 0, 2]).store(normalized.to(o_dtype))
        u_lds = gl.allocate_shared_memory(
            RecordU.dtype.element_ty,
            [RATIO, T_P2, V],
            flat3,
            u.to(RecordU.dtype.element_ty),
        )
        gl.barrier()
        if OUT_MX32:
            gl.static_assert(V % 32 == 0, "whole 32-column groups per value head")
            HG: gl.constexpr = RATIO * V // 32
            G: gl.constexpr = T_P2 * HG
            mx_layout: gl.constexpr = _mx32_layout(G, NW)
            y = o_lds.reinterpret(gl.bfloat16, [G, 32], rows_shared).load(mx_layout)
            r = gl.arange(0, G, layout=gl.SliceLayout(1, mx_layout))
            _mx32_store(
                y.to(gl.float32),
                bos + r // HG,
                group * HG + r % HG,
                r // HG < tokens,
                Output,
                OutScale,
                VH * V // 32,
                N32K4,
            )
        else:
            o_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                base=Output + bos * VH * V + group * RATIO * V,
                shape=[tokens, RATIO * V],
                strides=[VH * V, 1],
                block_shape=[T_P2, RATIO * V],
                layout=rows_shared,
            )
            gl.amd.gfx1250.tdm.async_store(
                o_desc,
                [0, 0],
                o_lds.reinterpret(o_dtype, [T_P2, RATIO * V], rows_shared),
            )
        u_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=RecordU
            + slot * ru_slot_stride
            + group * RATIO * ru_head_stride
            + first * ru_pos_stride,
            shape=[RATIO, tokens, V],
            strides=[ru_head_stride, ru_pos_stride, 1],
            block_shape=[RATIO, T_P2, V],
            layout=flat3,
        )
        gl.amd.gfx1250.tdm.async_store(u_desc, [0, 0, 0], u_lds)
    if not GROUPED_REPLAY:
        if not DIRECT_OUT_U:
            for h in range(RATIO):
                k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                    base=RecordK
                    + slot * rk_slot_stride
                    + (group * RATIO + h) * rk_head_stride
                    + first * rk_pos_stride,
                    shape=[tokens, K],
                    strides=[rk_pos_stride, 1],
                    block_shape=[T_P2, K],
                    layout=rows_shared,
                )
                gl.amd.gfx1250.tdm.async_store(k_desc, [0, 0], keys_lds)
        if SPLIT > 1:
            if DEFER_TICKET:
                ticket = gl.max(gl.where(t_lane == 0, t_raw, 0), 0)
                qk_owner = (ticket & (SPLIT - 1)) == SPLIT - 1
            _conv_state_store(
                qk_ops,
                T_MAX,
                valid & qk_owner,
                gl.where(qk_owner, tokens, 0),
                conv_width_stride,
            )
        else:
            _conv_state_store(qk_ops, T_MAX, valid, tokens, conv_width_stride)
        _conv_state_store(v_ops, T_MAX, valid, tokens, conv_width_stride)
        gl.store(
            RecordG
            + slot * rg_slot_stride
            + g_head * rg_head_stride
            + (first + gt) * rg_pos_stride,
            g,
            mask=g_live,
        )
    gl.amd.gfx1250.tdm.async_wait(0)
    # Keeps the checkpoint rows allocated to the end: the flush's TDM store reads
    # them while the window runs, so no later buffer or scratch may take them. The
    # cursor is never below -1, so the branch never runs.
    if write_pos < -2:
        ckpt_lds.slice(0, 16, dim=0).store(
            gl.zeros([16, V], Checkpoint.dtype.element_ty, layout=zeros_x)
        )


_verify_chunk_compact_repr = make_kernel_repr(
    "_fused_gdn_verify_chunk_compact", ["RATIO", "T_MAX", "CAP", "NW"]
)


@gluon.jit(repr=_verify_chunk_compact_repr)
def _fused_gdn_verify_chunk_compact(
    QueryStartLoc,
    SlotIdx,
    ConvIndices,
    NumAccepted,
    WritePos,
    Checkpoint,
    ConvState,
    Projection,
    ConvWeight,
    BA,
    ALog,
    DtBias,
    RecordG,
    RecordK,
    RecordU,
    NormWeight,
    Output,
    ConvBias,
    scale,
    eps,
    proj_token_stride: gl.constexpr,
    ba_token_stride: gl.constexpr,
    conv_index_stride: gl.constexpr,
    conv_slot_stride: gl.constexpr,
    conv_channel_stride: gl.constexpr,
    conv_width_stride: gl.constexpr,
    ckpt_slot_stride: gl.constexpr,
    rk_slot_stride: gl.constexpr,
    rk_head_stride: gl.constexpr,
    rk_pos_stride: gl.constexpr,
    ru_slot_stride: gl.constexpr,
    ru_head_stride: gl.constexpr,
    ru_pos_stride: gl.constexpr,
    rg_slot_stride: gl.constexpr,
    rg_head_stride: gl.constexpr,
    rg_pos_stride: gl.constexpr,
    KH: gl.constexpr,
    VH: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    RATIO: gl.constexpr,
    T_MAX: gl.constexpr,
    CAP: gl.constexpr,
    NW: gl.constexpr,
    PAD_SLOT_ID: gl.constexpr,
    HAS_BIAS: gl.constexpr,
):
    """The verify step with the window in chunk form.

    One program per (sequence, key-head group). The state S0 that the checkpoint
    and the committed records describe is never formed (only to flush it): the
    window needs only ``q_t S0`` and ``k_t S0``. Those come from one matrix
    product of the window's q|k rows with the checkpoint and the records' part
    through the Gram matrix of the rows with the record keys (bf16 WMMA, the fp32
    rows split into three bf16 terms), then the record values (fp32 WMMA). The window's tokens
    then follow the delta rule on [RATIO, V] vectors:

        u_t = beta_t (v_t - G_t k_t S0 - sum_{i<t} G_t/G_i (k_t . k_i) u_i)
        o_t = G_t q_t S0 + sum_{i<=t} G_t/G_i (q_t . k_i) u_i

    with G_t the product of the window's decays up to t."""
    gl.static_assert(VH == RATIO * KH, "VH must be RATIO * KH")
    gl.static_assert(K == V, "the record tiles share one column index")
    gl.static_assert(RATIO == triton.next_power_of_2(RATIO), "RATIO: a power of 2")
    gl.static_assert(CAP >= 2 * T_MAX, "the records must hold two windows")
    T_P2: gl.constexpr = triton.next_power_of_2(T_MAX)
    CAP_P2: gl.constexpr = triton.next_power_of_2(CAP)
    gl.static_assert(2 * T_P2 <= 16, "the q|k rows of the window fill one WMMA tile")
    RB: gl.constexpr = 32  # checkpoint rows per block of the flush product
    seq_group = gl.program_id(0)
    seq = seq_group // KH
    group = seq_group % KH
    bos = gl.load(QueryStartLoc + seq)
    tokens = gl.load(QueryStartLoc + seq + 1) - bos
    slot = gl.load(SlotIdx + seq)
    conv_slot = gl.load(ConvIndices + seq * conv_index_stride)
    accepted = gl.load(NumAccepted + seq)
    valid = (tokens > 0) & (slot != PAD_SLOT_ID) & (conv_slot != PAD_SLOT_ID)
    tokens = gl.where(valid, tokens, 0)
    bos = gl.where(valid, bos, 0)
    slot = gl.where(valid, slot, 0).to(gl.int64)
    conv_slot = gl.where(valid, conv_slot, 0).to(gl.int64)
    accepted = gl.where(valid, accepted, 1)
    last = gl.maximum(tokens, 1) - 1
    # The checkpoints of the group: one TDM copy of the [RATIO * K, V] rows, each
    # row padded by 16 B for the transposed operand reads.
    ckpt_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    ckpt_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=Checkpoint + slot * ckpt_slot_stride + group * RATIO * K * V,
        shape=[RATIO * K // RB, RB, V],
        strides=[RB * V, V, 1],
        block_shape=[RATIO * K // RB, RB, V],
        layout=ckpt_shared,
    )
    ckpt_lds = gl.allocate_shared_memory(
        Checkpoint.dtype.element_ty, [RATIO * K // RB, RB, V], ckpt_shared
    )
    gl.amd.gfx1250.tdm.async_load(ckpt_desc, [0, 0, 0], ckpt_lds)
    # The checkpoint as RB-row tiles, indexable at runtime.
    ckpt_blocks = ckpt_lds.reinterpret(
        Checkpoint.dtype.element_ty,
        [RATIO * K // RB, RB, V],
        gl.SwizzledSharedLayout(1, 1, 1, [1, 0]),
    )
    # Every load that needs only the indices goes out before the cursor is used.
    write_pos = gl.load(WritePos + slot)
    rows_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # The window's q|k rows X [16, K] (q_t in rows 0.., k_t in rows T_P2..), zeros
    # below.
    x_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 4]], [16, K], [1, 0]
    )
    zeros_x: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
    x_lds = gl.allocate_shared_memory(
        gl.float32, [16, K], x_shared, gl.zeros([16, K], gl.float32, layout=zeros_x)
    )
    vec_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    # Phase 1 loads: the conv operands (q|k channels, then the heads' v channels).
    conv_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    cq = gl.arange(0, 2 * K, layout=conv_layout)
    qk_channel = gl.where(cq < K, group * K + cq, KH * K + group * K + cq - K)
    cv = gl.arange(0, RATIO * V, layout=conv_layout)
    v_channel = 2 * KH * K + group * RATIO * V + cv
    qk_ops = _conv_operands(
        ConvWeight,
        ConvBias,
        ConvState,
        Projection,
        qk_channel,
        conv_slot,
        accepted,
        bos,
        last,
        conv_slot_stride,
        conv_channel_stride,
        conv_width_stride,
        proj_token_stride,
        T_MAX,
        HAS_BIAS,
    )
    v_ops = _conv_operands(
        ConvWeight,
        ConvBias,
        ConvState,
        Projection,
        v_channel,
        conv_slot,
        accepted,
        bos,
        last,
        conv_slot_stride,
        conv_channel_stride,
        conv_width_stride,
        proj_token_stride,
        T_MAX,
        HAS_BIAS,
    )
    # Phase 2 loads: the norm's z and weight, the gates, the records.
    # The window's z rows of the group's heads by TDM: rows past the window are zeros.
    z_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    z_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=Projection
        + bos * proj_token_stride
        + 2 * KH * K
        + VH * V
        + group * RATIO * V,
        shape=[tokens, RATIO, V],
        strides=[proj_token_stride, V, 1],
        block_shape=[T_P2, RATIO, V],
        layout=z_shared,
    )
    z_lds = gl.allocate_shared_memory(
        Projection.dtype.element_ty, [T_P2, RATIO, V], z_shared
    )
    gl.amd.gfx1250.tdm.async_load(z_desc, [0, 0, 0], z_lds)
    rv_layout: gl.constexpr = _rv_layout(RATIO, NW)
    r_layout: gl.constexpr = gl.SliceLayout(1, rv_layout)
    hr = gl.arange(0, RATIO, layout=r_layout)
    head_r = group * RATIO + hr
    a_log = gl.load(ALog + head_r).to(gl.float32)
    dt_bias = gl.load(DtBias + head_r).to(gl.float32)
    gates = ()
    betas = ()
    for t in gl.static_range(T_MAX):
        ba_row = (bos + gl.minimum(t, last)) * ba_token_stride
        b = gl.load(BA + ba_row + head_r).to(gl.float32)
        a = gl.load(BA + ba_row + VH + head_r).to(gl.float32)
        gates = gates + (-exp_scaled(1.0, a_log) * softplus(a + dt_bias),)
        betas = betas + (_sigmoid(b).to(gl.bfloat16).to(gl.float32),)
    # The records' gates of each head.
    PAIRS: gl.constexpr = CAP_P2 * RATIO <= 64
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [1, CAP_P2], [4, 8], [NW // 4, 4], [1, 0]
    )
    later_idx = gl.arange(0, CAP_P2, layout=gl.SliceLayout(0, pair_layout))
    rec_idx = gl.arange(0, CAP_P2, layout=gl.SliceLayout(1, pair_layout))
    scan_layout: gl.constexpr = gl.BlockedLayout([CAP_P2], [32], [NW], [0])
    jall = gl.arange(0, CAP_P2, layout=scan_layout)
    g_recs = ()
    for i in gl.static_range(RATIO):
        record_g = (
            RecordG + slot * rg_slot_stride + (group * RATIO + i) * rg_head_stride
        )
        if PAIRS:
            if CAP_P2 != CAP:
                g_rec = gl.load(
                    record_g + later_idx * rg_pos_stride,
                    mask=later_idx < CAP,
                    other=0.0,
                )
            else:
                g_rec = gl.load(record_g + later_idx * rg_pos_stride)
        else:
            g_rec = gl.load(record_g + jall * rg_pos_stride, mask=jall < CAP, other=0.0)
        g_recs = g_recs + (g_rec,)
    committed = gl.maximum(write_pos, 0)
    flush = committed + 2 * T_MAX > CAP
    first = gl.where(flush, 0, committed)
    # The committed records of each head, by TDM: the rows past the cursor are out
    # of the descriptor's bounds, so they arrive as zeros.
    rec_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [CAP_P2, K], [1, 0]
    )
    # The record keys as K blocks of RB columns (unpadded: a runtime-indexed view).
    kblk_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    kr_lds = ()
    ur_lds = ()
    for i in gl.static_range(RATIO):
        head = group * RATIO + i
        kr_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=RecordK + slot * rk_slot_stride + head * rk_head_stride,
            shape=[K // RB, committed, RB],
            strides=[RB, rk_pos_stride, 1],
            block_shape=[K // RB, CAP_P2, RB],
            layout=kblk_shared,
        )
        ur_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=RecordU + slot * ru_slot_stride + head * ru_head_stride,
            shape=[committed, V],
            strides=[ru_pos_stride, 1],
            block_shape=[CAP_P2, V],
            layout=rec_shared,
        )
        k_buf = gl.allocate_shared_memory(
            RecordK.dtype.element_ty, [K // RB, CAP_P2, RB], kblk_shared
        )
        u_buf = gl.allocate_shared_memory(
            RecordU.dtype.element_ty, [CAP_P2, V], rec_shared
        )
        gl.amd.gfx1250.tdm.async_load(kr_desc, [0, 0, 0], k_buf)
        gl.amd.gfx1250.tdm.async_load(ur_desc, [0, 0], u_buf)
        kr_lds = kr_lds + (
            k_buf.reinterpret(
                RecordK.dtype.element_ty, [K // RB, CAP_P2, RB], rows_shared
            ),
        )
        ur_lds = ur_lds + (u_buf,)
    # Record weights: w_j = exp(sum of the gates after j), and the checkpoint's
    # decay exp(sum of all committed gates), as _fused_gdn_verify sums them.
    rec_w = ()
    ckpt_decay = ()
    for i in gl.static_range(RATIO):
        if PAIRS:
            g_live = gl.where(later_idx < committed, g_recs[i], 0.0)
            after = gl.sum(
                gl.where(later_idx[None, :] > rec_idx[:, None], g_live[None, :], 0.0), 1
            )
            w_i = gl.where(rec_idx < committed, exp_scaled(1.0, after), 0.0)
        else:
            g_live = gl.where(jall < committed, g_recs[i], 0.0)
            after = gl.sum(g_live, 0) - gl.cumsum(g_live, 0)
            w_i = gl.where(jall < committed, exp_scaled(1.0, after), 0.0)
        rec_w = rec_w + (w_i,)
        ckpt_decay = ckpt_decay + (exp_scaled(1.0, gl.sum(g_live, 0)),)
    # Phase 1: the conv of the window and the new conv window.
    # bf16 holds the conv outputs exactly (they are rounded to bf16).
    conv_qk = _conv_window(
        qk_ops, T_MAX, T_P2, 2 * K, valid, tokens, conv_width_stride, gl.bfloat16
    )
    conv_v = _conv_window(
        v_ops, T_MAX, T_P2, RATIO * V, valid, tokens, conv_width_stride, gl.bfloat16
    )
    norm_layout: gl.constexpr = _row_layout(T_P2, NW)
    conv_rows = conv_qk.reinterpret(gl.bfloat16, [T_P2, 2 * K], rows_shared)
    q_rows = conv_rows.slice(0, K, dim=1).load(norm_layout).to(gl.float32)
    k_rows = conv_rows.slice(K, K, dim=1).load(norm_layout).to(gl.float32)
    q_rows = q_rows * (gl.rsqrt(gl.sum(q_rows * q_rows, 1) + 1.0e-6) * scale)[:, None]
    k_rows = l2norm(k_rows)
    x_lds.slice(0, T_P2, dim=0).store(q_rows)
    x_lds.slice(T_P2, T_P2, dim=0).store(k_rows)
    # Phase 3: P = X S0 for each head, [16, V], into LDS: rows q_t S0 and k_t S0.
    mma16: gl.constexpr = _wmma_layout(NW, 32)
    a16: gl.constexpr = gl.DotOperandLayout(0, mma16, 8)
    b16: gl.constexpr = gl.DotOperandLayout(1, mma16, 8)
    mma32: gl.constexpr = _wmma_layout(NW, 4)
    a32: gl.constexpr = gl.DotOperandLayout(0, mma32, 2)
    b32: gl.constexpr = gl.DotOperandLayout(1, mma32, 2)
    p_lds = gl.allocate_shared_memory(gl.float32, [16, RATIO * V], vec_shared)
    gl.amd.gfx1250.tdm.async_wait(0)
    gl.barrier()
    KC: gl.constexpr = 32
    gl.static_assert(KC == RB, "phase 3 reads the record keys a K block at a time")
    for h in gl.static_range(RATIO):
        acc = gl.zeros([16, V], gl.float32, mma16)
        gram = gl.zeros([16, CAP_P2], gl.float32, mma16)
        for kc in gl.static_range(K // KC):
            # X as three bf16 terms (to 2^-27 of X): the checkpoints and the record
            # keys are bf16, so the products carry fp32 precision.
            x_c = x_lds.slice(kc * KC, KC, dim=1).load(a16)
            x_hi = x_c.to(gl.bfloat16)
            x_rest = x_c - x_hi.to(gl.float32)
            x_mid = x_rest.to(gl.bfloat16)
            x_lo = (x_rest - x_mid.to(gl.float32)).to(gl.bfloat16)
            c_b = ckpt_blocks.index(h * (K // RB) + kc).load(b16)
            acc = gl.amd.gfx1250.wmma(x_lo, c_b, acc)
            acc = gl.amd.gfx1250.wmma(x_mid, c_b, acc)
            acc = gl.amd.gfx1250.wmma(x_hi, c_b, acc)
            kr_b = kr_lds[h].index(kc).permute([1, 0]).load(b16)
            gram = gl.amd.gfx1250.wmma(x_lo, kr_b, gram)
            gram = gl.amd.gfx1250.wmma(x_mid, kr_b, gram)
            gram = gl.amd.gfx1250.wmma(x_hi, kr_b, gram)
        # (X K_rec^T) diag(w) U_rec: the records past the cursor are zero rows.
        gram = gram * gl.convert_layout(rec_w[h], gl.SliceLayout(0, mma16))[None, :]
        ur_b = ur_lds[h].load(b32).to(gl.float32)
        rec = gl.amd.gfx1250.wmma(
            gl.convert_layout(gram, a32), ur_b, gl.zeros([16, V], gl.float32, mma32)
        )
        p_h = ckpt_decay[h] * acc + gl.convert_layout(rec, mma16)
        p_lds.reinterpret(gl.float32, [16, RATIO * V], rows_shared).slice(
            h * V, V, dim=1
        ).store(p_h)
    # The window's q and k rows, every token's in each thread (K on the lanes and waves, as
    # the [T_P2, T_P2, K] Gram product lays them out): a token's dot products are one row.
    dot_layout: gl.constexpr = gl.BlockedLayout([T_P2, 1], [1, 32], [1, NW], [1, 0])
    gl.barrier()
    q_all = x_lds.slice(0, T_P2, dim=0).load(dot_layout)
    k_all = x_lds.slice(T_P2, T_P2, dim=0).load(dot_layout)
    trow = gl.arange(0, T_P2, layout=gl.SliceLayout(1, dot_layout))
    # The window's tokens on [RATIO, V] vectors.
    # bf16: the records and the norm's input are rounded to bf16.
    u_win = gl.allocate_shared_memory(gl.bfloat16, [T_P2, RATIO, V], rows_shared)
    o_win = gl.allocate_shared_memory(gl.bfloat16, [T_P2, RATIO, V], rows_shared)
    gl.barrier()
    # The window's gates, betas and gate prefix sums, and each token's residual (fp32)
    # through LDS, so that the token loop runs rolled.
    g_lds = gl.allocate_shared_memory(gl.float32, [T_P2, RATIO], vec_shared)
    b_lds = gl.allocate_shared_memory(gl.float32, [T_P2, RATIO], vec_shared)
    c_lds = gl.allocate_shared_memory(gl.float32, [T_P2, RATIO], vec_shared)
    us_lds = gl.allocate_shared_memory(gl.float32, [T_P2, RATIO, V], rows_shared)
    total = gl.zeros([RATIO], gl.float32, layout=r_layout)
    for t in gl.static_range(T_MAX):
        total = total + gates[t]
        g_lds.index(t).store(gates[t])
        b_lds.index(t).store(betas[t])
        c_lds.index(t).store(total)
    gl.barrier()
    for tw in range(T_MAX):
        q_t = gl.sum(gl.where((trow == tw)[:, None], q_all, 0.0), 0)
        k_t = gl.sum(gl.where((trow == tw)[:, None], k_all, 0.0), 0)
        dqk = gl.sum(q_t[None, :] * k_all, 1)
        dkk = gl.sum(k_t[None, :] * k_all, 1)
        cum_t = c_lds.index(tw).load(r_layout)
        decay_t = exp_scaled(1.0, cum_t)[:, None]
        p_q = p_lds.index(tw).reshape([RATIO, V]).load(rv_layout)
        p_k = p_lds.index(T_P2 + tw).reshape([RATIO, V]).load(rv_layout)
        value = conv_v.index(tw).reshape([RATIO, V]).load(rv_layout).to(gl.float32)
        predicted = decay_t * p_k
        readout = decay_t * p_q
        for jw in range(tw):
            ratio_ti = exp_scaled(1.0, cum_t - c_lds.index(jw).load(r_layout))
            u_i = us_lds.index(jw).load(rv_layout)
            predicted = (
                predicted
                + (ratio_ti * gl.sum(gl.where(trow == jw, dkk, 0.0), 0))[:, None] * u_i
            )
            readout = (
                readout
                + (ratio_ti * gl.sum(gl.where(trow == jw, dqk, 0.0), 0))[:, None] * u_i
            )
        residual = (value - predicted) * b_lds.index(tw).load(r_layout)[:, None]
        readout = readout + gl.sum(gl.where(trow == tw, dqk, 0.0), 0) * residual
        us_lds.index(tw).store(residual)
        u_win.index(tw).store(residual.to(gl.bfloat16))
        o_win.index(tw).store(readout.to(gl.bfloat16))
        gl.store(
            RecordG
            + slot * rg_slot_stride
            + head_r * rg_head_stride
            + (first + tw) * rg_pos_stride,
            g_lds.index(tw).load(r_layout),
            mask=(tw < tokens) & (hr >= 0),
        )
    # Phase 4: the records of the window and the gated RMSNorm of the readout.
    nrow = gl.arange(0, T_P2, layout=gl.SliceLayout(1, norm_layout))
    ncol = gl.arange(0, K, layout=gl.SliceLayout(0, norm_layout))
    keys = k_rows.to(RecordK.dtype.element_ty)
    key_ptr = (
        RecordK
        + slot * rk_slot_stride
        + (first + nrow)[:, None] * rk_pos_stride
        + ncol[None, :]
    )
    key_live = (nrow < tokens)[:, None] & (ncol < K)[None, :]
    for i in gl.static_range(RATIO):
        gl.store(key_ptr + (group * RATIO + i) * rk_head_stride, keys, mask=key_live)
    # Each token's records and gated RMSNorm, a [RATIO, V] row a step: V on one wave's
    # lanes (4 a thread), as the [T_P2, RATIO, V] form reduces it.
    nl: gl.constexpr = gl.BlockedLayout(
        [1, 4], [1, 32], [min(RATIO, NW), NW // min(RATIO, NW)], [1, 0]
    )
    nh = gl.arange(0, RATIO, layout=gl.SliceLayout(1, nl))
    nv = gl.arange(0, V, layout=gl.SliceLayout(0, nl))
    nhead = (group * RATIO + nh)[:, None]
    weight = gl.load(NormWeight + nv[None, :]).to(gl.float32)
    gl.amd.gfx1250.tdm.async_wait(0)
    gl.barrier()
    for tn in range(T_MAX):
        live = (tn < tokens) & (nhead >= 0) & (nv[None, :] < V)
        gl.store(
            RecordU
            + slot * ru_slot_stride
            + nhead * ru_head_stride
            + (first + tn) * ru_pos_stride
            + nv[None, :],
            u_win.index(tn).load(nl).to(RecordU.dtype.element_ty),
            mask=live,
        )
        core = o_win.index(tn).load(nl).to(gl.float32)
        rms = gl.rsqrt(gl.sum(core * core, 1) / V + eps)
        z_t = (
            z_lds.reinterpret(
                Projection.dtype.element_ty, [T_P2, RATIO, V], rows_shared
            )
            .index(tn)
            .load(nl)
            .to(gl.float32)
        )
        normalized = core * rms[:, None] * weight * _silu(z_t)
        gl.store(
            Output + ((bos + tn) * VH + nhead) * V + nv[None, :],
            normalized.to(gl.bfloat16),
            mask=live,
        )
    if flush & valid:
        # S0 = d C + K_rec^T diag(w) U_rec, one block of checkpoint rows at a time,
        # back into the LDS rows it came from and out by TDM. Last, so that no
        # later LDS buffer can take the rows while the copy reads them.
        uw_layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
        uw_lds = gl.allocate_shared_memory(gl.float32, [CAP_P2, V], rows_shared)

        gl.barrier()
        for h in gl.static_range(RATIO):
            w_h = gl.convert_layout(rec_w[h], gl.SliceLayout(1, uw_layout))
            uw_lds.store(ur_lds[h].load(uw_layout).to(gl.float32) * w_h[:, None])
            gl.barrier()
            uw_b = uw_lds.load(b32)
            for rb in range(K // RB):
                kr_a = (kr_lds[h].index(rb).permute([1, 0]).load(a32)).to(gl.float32)
                s0 = gl.amd.gfx1250.wmma(
                    kr_a, uw_b, gl.zeros([RB, V], gl.float32, mma32)
                )
                rows = ckpt_blocks.index(h * (K // RB) + rb)
                s0 = ckpt_decay[h] * rows.load(mma32).to(gl.float32) + s0
                rows.store(s0.to(Checkpoint.dtype.element_ty))
            gl.barrier()
        gl.amd.gfx1250.tdm.async_store(ckpt_desc, [0, 0, 0], ckpt_lds)
    gl.amd.gfx1250.tdm.async_wait(0)
