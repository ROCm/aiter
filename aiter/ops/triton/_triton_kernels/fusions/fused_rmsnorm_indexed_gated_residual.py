# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.fusions.indexed_table import (
    _gather_indexed_rows,
    _load_block_indices,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_fused_rmsnorm_indexed_gated_residual_repr = make_kernel_repr(
    "_fused_rmsnorm_indexed_gated_residual_kernel",
    ["BLOCK_M", "BLOCK_N", "ROUND_INTERMEDIATE"],
)


@triton.jit(repr=_fused_rmsnorm_indexed_gated_residual_repr)
def _fused_rmsnorm_indexed_gated_residual_kernel(
    out_ptr,
    residual_ptr,
    x_ptr,
    weight_ptr,
    gate_ptr,
    idx_ptr,
    M,
    N,
    stride_residual_row,
    stride_x_row,
    stride_out_row,
    stride_gate_row,
    eps,
    ROUND_INTERMEDIATE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """out[m] = residual[m] + gate[idx[m]] * rmsnorm(x[m], weight)."""
    row_block = tl.program_id(0)
    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    rows64 = rows.to(tl.int64)

    idx, first, uniform = _load_block_indices(
        idx_ptr, row_block, rows, row_mask, BLOCK_M
    )

    sum_squares = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        x = tl.load(
            x_ptr + rows64[:, None] * stride_x_row + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_squares += tl.sum(x * x, axis=1)

    inverse_rms = tl.rsqrt(sum_squares / N + eps)

    for start in tl.range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        mask = row_mask[:, None] & col_mask[None, :]

        x = tl.load(
            x_ptr + rows64[:, None] * stride_x_row + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        normed = x * inverse_rms[:, None] * weight[None, :]
        if ROUND_INTERMEDIATE:
            normed = normed.to(out_ptr.dtype.element_ty).to(tl.float32)

        gate = _gather_indexed_rows(
            gate_ptr,
            stride_gate_row,
            idx,
            first,
            uniform,
            cols,
            row_mask,
            col_mask,
            BLOCK_M,
            BLOCK_N,
        )
        gated = gate * normed
        if ROUND_INTERMEDIATE:
            gated = gated.to(out_ptr.dtype.element_ty).to(tl.float32)

        residual = tl.load(
            residual_ptr + rows64[:, None] * stride_residual_row + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            out_ptr + rows64[:, None] * stride_out_row + cols[None, :],
            (residual + gated).to(out_ptr.dtype.element_ty),
            mask=mask,
        )
