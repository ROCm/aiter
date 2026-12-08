# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sage attention quantization for the gfx11 FlyDSL kernel (int8 Q and K; V stays 16-bit).

Four kernels replace ``sage_quant`` plus its eager K smoothing on that path:

- ``_sage_k_colsum_kernel``: per (batch, kv head) and block of ``ROWS`` rows,
  the fp32 column sums of K (for the smoothing mean), written per block.
- ``_sage_ksum_kernel``: adds the blocks in block order, so the mean, and with
  it the int8 K, is the same on every run (fp32 atomics would add in a
  scheduling-dependent order).
- ``_sage_v_transpose_kernel``: V to ``[batch, kv_heads, head_dim, seq_pad]`` in
  the 16-bit type the attention kernel reads, zero past the sequence.
- ``_sage_quant_qk_gfx11_kernel``: Q blocks of ``BLK_Q`` rows (softmax_scale *
  log2 e folded in, one INT8 scale per block, and with ``RETURN_LSE`` the
  per-row ``softmax_scale * q . mean(K)`` that K smoothing removes from the
  attention kernel's log-sum-exp); K in groups of ``KB`` blocks of ``BLK_K``
  rows (mean subtracted in fp32, one INT8 scale per block).

The rounding matches ``sage_quant``: x / scale, +-0.5 away from zero, cast.
"""

import triton
import triton.language as tl


@triton.jit
def _sage_k_colsum_kernel(
    K,
    k_partial,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    seq_len,
    num_heads,
    ROWS: tl.constexpr,
    D: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    b = pid_bh // num_heads
    h = pid_bh % num_heads
    offs_s = pid_s * ROWS + tl.arange(0, ROWS)
    offs_d = tl.arange(0, D)
    k = tl.load(
        K
        + b * stride_kb
        + h * stride_kh
        + offs_s[:, None] * stride_ks
        + offs_d[None, :] * stride_kd,
        mask=offs_s[:, None] < seq_len,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        k_partial + (pid_bh * tl.num_programs(1) + pid_s) * D + offs_d,
        tl.sum(k, axis=0),
    )


@triton.jit
def _sage_ksum_kernel(k_partial, k_sum, num_blocks, D: tl.constexpr):
    """Per (batch, kv head): the column sum of K as the fixed-order sum of the
    per-block sums written by ``_sage_k_colsum_kernel``."""
    pid_bh = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, D)
    base = k_partial + pid_bh * num_blocks * D
    acc = tl.zeros([D], dtype=tl.float32)
    for i in range(num_blocks):
        acc += tl.load(base + i * D + offs_d)
    tl.store(k_sum + pid_bh * D + offs_d, acc)


@triton.jit
def _sage_v_transpose_kernel(
    V,
    V_t,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    seq_len,
    row_len,
    num_heads,
    ROWS: tl.constexpr,
    DC: tl.constexpr,
):
    """V [batch, seq, kv_heads, D] -> V^T [batch, kv_heads, D, row_len] in V_t's
    type; rows at or past seq_len (up to row_len) are stored as zero. One program
    writes ``DC`` rows of ``ROWS`` consecutive keys, so every row write is one
    long contiguous run (the transposed stores are otherwise scattered over
    ``row_len``-strided pages)."""
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    pid_d = tl.program_id(2).to(tl.int64)
    b = pid_bh // num_heads
    h = pid_bh % num_heads
    offs_s = pid_s * ROWS + tl.arange(0, ROWS)
    offs_d = pid_d * DC + tl.arange(0, DC)
    d_total = tl.num_programs(2) * DC
    v = tl.load(
        V
        + b * stride_vb
        + h * stride_vh
        + offs_s[:, None] * stride_vs
        + offs_d[None, :] * stride_vd,
        mask=offs_s[:, None] < seq_len,
        other=0.0,
    )
    tl.store(
        V_t + pid_bh * d_total * row_len + offs_d[None, :] * row_len + offs_s[:, None],
        v.to(V_t.dtype.element_ty),
        mask=offs_s[:, None] < row_len,
    )


@triton.jit
def _quant_int8_block(x, INT8_MAX: tl.constexpr):
    """One INT8 scale for the block, rounding half away from zero like sage_quant."""
    scale = tl.max(tl.abs(x)) / INT8_MAX
    scale = tl.where(scale == 0.0, 1.0, scale)
    x_q = x / scale
    x_q += 0.5 * tl.where(x_q >= 0, 1.0, -1.0)
    return x_q.to(tl.int8), scale


@triton.jit
def _sage_quant_qk_gfx11_kernel(
    Q,
    K,
    Q_out,
    K_out,
    q_scale,
    k_scale,
    delta_lse,
    k_sum,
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
    seq_q,
    seq_k,
    num_q_heads,
    num_kv_heads,
    q_heads_per_kv,
    inv_seq_k,
    sm_scale,
    sm_scale_log2e,
    Q_NUM_BLKS,
    K_NUM_GROUPS,
    q_task_count,
    INT8_MAX: tl.constexpr,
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
    else:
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
