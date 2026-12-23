# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.fusions.indexed_table import (
    _gather_indexed_rows,
    _load_block_indices,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_fused_layernorm_indexed_adaln_repr = make_kernel_repr(
    "_fused_layernorm_indexed_adaln_kernel",
    ["BLOCK_M", "BLOCK_N", "HAS_SHIFT", "ROUND_INTERMEDIATE"],
)


@triton.jit(repr=_fused_layernorm_indexed_adaln_repr)
def _fused_layernorm_indexed_adaln_kernel(
    out_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    idx_ptr,
    M,
    N,
    stride_x_row,
    stride_out_row,
    stride_shift_row,
    stride_scale_row,
    eps,
    HAS_SHIFT: tl.constexpr,
    ROUND_INTERMEDIATE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """out[m] = layernorm(x[m]) * (1 + scale[idx[m]]) + shift[idx[m]]

    One program owns BLOCK_M rows and walks them in BLOCK_N column tiles twice:
    once for the mean and the variance, once to normalise and modulate.
    """
    row_block = tl.program_id(0)
    rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M

    idx, first, uniform = _load_block_indices(
        idx_ptr, row_block, rows, row_mask, BLOCK_M
    )

    # Tile moments are merged (Chan et al.): E[x^2] - E[x]^2 cancels for a large mean.
    mean = tl.zeros((BLOCK_M,), dtype=tl.float32)
    m2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        x = tl.load(
            x_ptr + rows[:, None] * stride_x_row + cols[None, :],
            mask=row_mask[:, None] & col_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        # Every tile before this one is full, so `start` columns are merged.
        count = start.to(tl.float32)
        tile_count = tl.minimum(N - start, BLOCK_N).to(tl.float32)
        total = count + tile_count
        tile_mean = tl.sum(x, axis=1) / tile_count
        centered = tl.where(col_mask[None, :], x - tile_mean[:, None], 0.0)
        delta = tile_mean - mean
        mean += delta * (tile_count / total)
        m2 += tl.sum(centered * centered, axis=1) + delta * delta * (
            count * tile_count / total
        )

    # The biased variance, in fp32 for reduced-precision input too.
    rstd = tl.rsqrt(m2 / N + eps)

    for start in tl.range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        mask2d = row_mask[:, None] & col_mask[None, :]

        x = tl.load(
            x_ptr + rows[:, None] * stride_x_row + cols[None, :],
            mask=mask2d,
            other=0.0,
        ).to(tl.float32)
        normed = (x - mean[:, None]) * rstd[:, None]
        if ROUND_INTERMEDIATE:
            # The eager path stores the normalised activation here.
            normed = normed.to(out_ptr.dtype.element_ty).to(tl.float32)

        scale = _gather_indexed_rows(
            scale_ptr,
            stride_scale_row,
            idx,
            first,
            uniform,
            cols,
            row_mask,
            col_mask,
            BLOCK_M,
            BLOCK_N,
        )
        out = normed * (1.0 + scale)
        if HAS_SHIFT:
            if ROUND_INTERMEDIATE:
                out = out.to(out_ptr.dtype.element_ty).to(tl.float32)
            shift = _gather_indexed_rows(
                shift_ptr,
                stride_shift_row,
                idx,
                first,
                uniform,
                cols,
                row_mask,
                col_mask,
                BLOCK_M,
                BLOCK_N,
            )
            out = out + shift

        tl.store(
            out_ptr + rows[:, None] * stride_out_row + cols[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask2d,
        )
