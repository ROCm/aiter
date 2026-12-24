# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sage attention quantization for the gfx1201 FlyDSL kernel.

Two kernels replace ``sage_quant`` plus its eager K smoothing and V scale on
that path:

- ``_sage_colstats_kernel``: per (batch, kv head) column sums of K (for the
  smoothing mean) and column abs-max of V (for the per-channel FP8 scale), in
  one read of K and V. The abs-max is accumulated with atomic max, which does
  not depend on order; the K sums are written per block of ``ROWS`` rows and
  ``_sage_ksum_kernel`` adds them in block order, so the mean, and with it the
  int8 K, is the same on every run (fp32 atomics would add in a varying order).
- ``_sage_quant_gfx1201_kernel``: Q blocks of ``BLK_Q`` rows (softmax_scale *
  log2 e folded in, one INT8 scale per block, and with ``RETURN_LSE`` the
  per-row ``softmax_scale * q . mean(K)`` that K smoothing removes from the
  attention kernel's log-sum-exp); K in groups of ``KB`` blocks of
  ``BLK_K`` rows (mean subtracted in fp32, one INT8 scale per block); V in the
  same groups, divided by the channel scale, cast to FP8 and stored transposed
  as ``[batch, kv_heads, head_dim, row_len]`` rows, zero past the sequence.

The rounding matches ``sage_quant``: x / scale, +-0.5 away from zero, cast.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_sage_colstats_kernel_repr = make_kernel_repr(
    "_sage_colstats_kernel", ["SMOOTH_K", "ROWS", "D", "num_warps"]
)


@triton.jit(repr=_sage_colstats_kernel_repr)
def _sage_colstats_kernel(
    K,
    V,
    k_partial,
    v_amax,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    seq_len,
    num_heads,
    SMOOTH_K: tl.constexpr,
    ROWS: tl.constexpr,
    D: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    b = pid_bh // num_heads
    h = pid_bh % num_heads
    offs_s = pid_s * ROWS + tl.arange(0, ROWS)
    offs_d = tl.arange(0, D)
    mask = offs_s[:, None] < seq_len
    v = tl.load(
        V
        + b * stride_vb
        + h * stride_vh
        + offs_s[:, None] * stride_vs
        + offs_d[None, :] * stride_vd,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    tl.atomic_max(v_amax + pid_bh * D + offs_d, tl.max(tl.abs(v), axis=0))
    if SMOOTH_K:
        k = tl.load(
            K
            + b * stride_kb
            + h * stride_kh
            + offs_s[:, None] * stride_ks
            + offs_d[None, :] * stride_kd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            k_partial + (pid_bh * tl.num_programs(1) + pid_s) * D + offs_d,
            tl.sum(k, axis=0),
        )


_sage_ksum_kernel_repr = make_kernel_repr("_sage_ksum_kernel", ["D", "num_warps"])


@triton.jit(repr=_sage_ksum_kernel_repr)
def _sage_ksum_kernel(k_partial, k_sum, num_blocks, D: tl.constexpr):
    """Per (batch, kv head): the column sum of K as the fixed-order sum of the
    per-block sums written by ``_sage_colstats_kernel``."""
    pid_bh = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, D)
    base = k_partial + pid_bh * num_blocks * D
    acc = tl.zeros([D], dtype=tl.float32)
    for i in range(num_blocks):
        acc += tl.load(base + i * D + offs_d)
    tl.store(k_sum + pid_bh * D + offs_d, acc)


@triton.jit
def _quant_int8_block(x, INT8_MAX: tl.constexpr):
    """One INT8 scale for the block, rounding half away from zero like sage_quant."""
    scale = tl.max(tl.abs(x)) / INT8_MAX
    scale = tl.where(scale == 0.0, 1.0, scale)
    x_q = x / scale
    x_q += 0.5 * tl.where(x_q >= 0, 1.0, -1.0)
    return x_q.to(tl.int8), scale


_sage_quant_gfx1201_kernel_repr = make_kernel_repr(
    "_sage_quant_gfx1201_kernel",
    [
        "INT8_MAX",
        "FP8_MAX",
        "D",
        "BLK_Q",
        "BLK_K",
        "KB",
        "SMOOTH_K",
        "RETURN_LSE",
        "num_warps",
    ],
)


@triton.jit(repr=_sage_quant_gfx1201_kernel_repr)
def _sage_quant_gfx1201_kernel(
    Q,
    K,
    V,
    Q_out,
    K_out,
    V_t,
    q_scale,
    k_scale,
    v_scale,
    delta_lse,
    k_sum,
    v_amax,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_qob,
    stride_qoh,
    stride_qos,
    stride_qod,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_kob,
    stride_koh,
    stride_kos,
    stride_kod,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    seq_q,
    seq_k,
    v_t_row_len,
    num_q_heads,
    num_kv_heads,
    q_heads_per_kv,
    inv_seq_k,
    sm_scale,
    sm_scale_log2e,
    Q_NUM_BLKS,
    K_NUM_GROUPS,
    q_task_count,
    k_task_count,
    INT8_MAX: tl.constexpr,
    FP8_MAX: tl.constexpr,
    D: tl.constexpr,
    BLK_Q: tl.constexpr,
    BLK_K: tl.constexpr,
    KB: tl.constexpr,
    SMOOTH_K: tl.constexpr,
    RETURN_LSE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, D)
    if pid < q_task_count:
        blk = pid % Q_NUM_BLKS
        bh = pid // Q_NUM_BLKS
        b = bh // num_q_heads
        h = bh % num_q_heads
        rows = blk * BLK_Q + tl.arange(0, BLK_Q)
        mask = rows[:, None] < seq_q
        x = tl.load(
            Q
            + b * stride_qb
            + h * stride_qh
            + rows[:, None] * stride_qs
            + offs_d[None, :] * stride_qd,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if RETURN_LSE:
            # The attention kernel sees K - mean(K): its log-sum-exp is short
            # of the un-smoothed one by sm_scale * q . mean(K) per row.
            if SMOOTH_K:
                kv_bh = b * num_kv_heads + h // q_heads_per_kv
                mean = tl.load(k_sum + kv_bh * D + offs_d) * inv_seq_k
                shift = tl.sum(x * mean[None, :], axis=1) * sm_scale
            else:
                shift = tl.zeros([BLK_Q], dtype=tl.float32)
            tl.store(delta_lse + bh * seq_q + rows, shift, mask=rows < seq_q)
        x = x * sm_scale_log2e
        x_q, scale = _quant_int8_block(x, INT8_MAX)
        tl.store(
            Q_out
            + b * stride_qob
            + h * stride_qoh
            + rows[:, None] * stride_qos
            + offs_d[None, :] * stride_qod,
            x_q,
            mask=mask,
        )
        tl.store(q_scale + bh * Q_NUM_BLKS + blk, scale)
    elif pid < q_task_count + k_task_count:
        kpid = pid - q_task_count
        grp = kpid % K_NUM_GROUPS
        bh = kpid // K_NUM_GROUPS
        b = bh // num_kv_heads
        h = bh % num_kv_heads
        if SMOOTH_K:
            mean = tl.load(k_sum + bh * D + offs_d) * inv_seq_k
        else:
            mean = tl.zeros([D], dtype=tl.float32)
        num_blocks = (seq_k + BLK_K - 1) // BLK_K
        for i in tl.static_range(KB):
            blk = grp * KB + i
            if blk < num_blocks:
                rows = blk * BLK_K + tl.arange(0, BLK_K)
                mask = rows[:, None] < seq_k
                x = tl.load(
                    K
                    + b * stride_kb
                    + h * stride_kh
                    + rows[:, None] * stride_ks
                    + offs_d[None, :] * stride_kd,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                x = tl.where(mask, x - mean[None, :], 0.0)
                x_q, scale = _quant_int8_block(x, INT8_MAX)
                tl.store(
                    K_out
                    + b * stride_kob
                    + h * stride_koh
                    + rows[:, None] * stride_kos
                    + offs_d[None, :] * stride_kod,
                    x_q,
                    mask=mask,
                )
                tl.store(k_scale + bh * num_blocks + blk, scale)
    else:
        vpid = pid - q_task_count - k_task_count
        grp = vpid % K_NUM_GROUPS
        bh = vpid // K_NUM_GROUPS
        b = bh // num_kv_heads
        h = bh % num_kv_heads
        vs = tl.load(v_amax + bh * D + offs_d) / FP8_MAX
        vs = tl.where(vs == 0.0, 1.0, vs)
        if grp == 0:
            tl.store(v_scale + bh * D + offs_d, vs)
        rows = grp * (KB * BLK_K) + tl.arange(0, KB * BLK_K)
        v = tl.load(
            V
            + b * stride_vb
            + h * stride_vh
            + rows[:, None] * stride_vs
            + offs_d[None, :] * stride_vd,
            mask=rows[:, None] < seq_k,
            other=0.0,
        ).to(tl.float32)
        v_q = (v / vs[None, :]).to(V_t.dtype.element_ty)
        # transposed store; rows past the sequence but inside the padded row
        # store zeros
        tl.store(
            V_t + bh * D * v_t_row_len + offs_d[None, :] * v_t_row_len + rows[:, None],
            v_q,
            mask=rows[:, None] < v_t_row_len,
        )
