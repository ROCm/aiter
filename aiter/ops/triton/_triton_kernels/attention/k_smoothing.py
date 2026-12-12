# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernels of a group-wide K smoothing mean: the statistics of sampled K rows, which the
ranks sum, and the gated per-head mean taken from the sums.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_k_stats_kernel_repr = make_kernel_repr("_k_stats_kernel", ["BLOCK_R", "HEAD_DIM"])
_k_mean_kernel_repr = make_kernel_repr("_k_mean_kernel", ["HEAD_DIM"])


@triton.jit(repr=_k_stats_kernel_repr, do_not_specialize=["rows"])
def _k_stats_kernel(
    k_ptr,
    stats_ptr,
    rows,
    stride_row,
    stride_h,
    heads,
    BLOCK_R: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Each program sums one head's `rows` rows, `stride_row` apart, into stats[h * D:][:D], and
    their squared norms into stats[heads * D + h]; program 0 writes the row count after them.
    """
    head = tl.program_id(0)
    cols = tl.arange(0, HEAD_DIM)
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    sq = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    base = k_ptr + head.to(tl.int64) * stride_h
    for start in range(0, rows, BLOCK_R):
        r = start + tl.arange(0, BLOCK_R)
        x = tl.load(
            base + r.to(tl.int64)[:, None] * stride_row + cols[None, :],
            mask=(r < rows)[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x, axis=0)
        sq += tl.sum(x * x, axis=0)
    tl.store(stats_ptr + head * HEAD_DIM + cols, acc)
    tl.store(stats_ptr + heads * HEAD_DIM + head, tl.sum(sq, axis=0))
    if head == 0:
        tl.store(stats_ptr + heads * (HEAD_DIM + 1), rows.to(tl.float32))


@triton.jit(repr=_k_mean_kernel_repr)
def _k_mean_kernel(
    stats_ptr,
    mean_ptr,
    heads,
    min_common_sq,
    HEAD_DIM: tl.constexpr,
):
    """Each program writes one head's mean of the summed stats, where its squared norm exceeds
    min_common_sq times the mean squared row norm, else zeros."""
    head = tl.program_id(0)
    cols = tl.arange(0, HEAD_DIM)
    count = tl.load(stats_ptr + heads * (HEAD_DIM + 1))
    mean = tl.load(stats_ptr + head * HEAD_DIM + cols) / count
    rms_sq = tl.load(stats_ptr + heads * HEAD_DIM + head) / count
    keep = tl.sum(mean * mean, axis=0) > min_common_sq * rms_sq
    tl.store(mean_ptr + head * HEAD_DIM + cols, tl.where(keep, mean, 0.0))
