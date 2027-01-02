# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.fp8_per_token import (
    _store_fp8_per_token_row,
)
from aiter.ops.triton._triton_kernels.fusions.indexed_table import (
    _gather_indexed_rows,
    _load_block_indices,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_fused_rmsnorm_indexed_adaln_repr = make_kernel_repr(
    "_fused_rmsnorm_indexed_adaln_kernel",
    ["BLOCK_M", "BLOCK_N", "ROUND_INTERMEDIATE", "QUANT_FP8_PER_TOKEN"],
)

_fused_gated_residual_rmsnorm_indexed_adaln_fp8_per_token_quant_repr = make_kernel_repr(
    "_fused_gated_residual_rmsnorm_indexed_adaln_fp8_per_token_quant_kernel",
    ["N", "BLOCK_N"],
)


@triton.jit
def _indexed_adaln_modulate_row(
    x,
    w_ptr,
    shift_ptr,
    scale_ptr,
    index,
    cols,
    mask,
    stride_shift_row,
    stride_scale_row,
    N,
    eps,
    ROUND_DTYPE: tl.constexpr,
):
    """RMSNorm and table-indexed AdaLN modulation for one row in registers."""
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps) * w
    scale = tl.load(
        scale_ptr + index * stride_scale_row + cols, mask=mask, other=0.0
    ).to(tl.float32)
    shift = tl.load(
        shift_ptr + index * stride_shift_row + cols, mask=mask, other=0.0
    ).to(tl.float32)
    # Quantize what the unfused op would have stored.
    return (normed * (1.0 + scale) + shift).to(ROUND_DTYPE).to(tl.float32)


@triton.jit(repr=_fused_rmsnorm_indexed_adaln_repr)
def _fused_rmsnorm_indexed_adaln_kernel(
    out_ptr,
    x_ptr,
    w_ptr,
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
    ROUND_INTERMEDIATE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    out_scale_ptr=None,
    QUANT_FP8_PER_TOKEN: tl.constexpr = False,
    FP8_MAX: tl.constexpr = 448.0,
    MIN_SCALE: tl.constexpr = 1e-12,
):
    """out[m] = rmsnorm(x[m]) * (1 + scale[idx[m]]) + shift[idx[m]]

    When ``QUANT_FP8_PER_TOKEN`` is False, one program owns ``BLOCK_M`` rows and
    walks the row in ``BLOCK_N`` column tiles: once to accumulate the sum of
    squares, once to normalise and modulate.

    When ``QUANT_FP8_PER_TOKEN`` is True, one program owns one row in registers
    so its amax is known before quantizing and storing ``out_ptr`` +
    ``out_scale_ptr``.
    """
    if QUANT_FP8_PER_TOKEN:
        # int64: row * stride overflows int32 past 2**31 elements.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        index = tl.load(idx_ptr + row)
        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        y = _indexed_adaln_modulate_row(
            x,
            w_ptr,
            shift_ptr,
            scale_ptr,
            index,
            cols,
            mask,
            stride_shift_row,
            stride_scale_row,
            N,
            eps,
            x_ptr.dtype.element_ty,
        )
        _store_fp8_per_token_row(
            y,
            row,
            cols,
            mask,
            out_ptr,
            out_scale_ptr,
            stride_out_row,
            1,
            FP8_MAX,
            MIN_SCALE,
        )
    else:
        row_block = tl.program_id(0)

        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M

        idx, first, uniform = _load_block_indices(
            idx_ptr, row_block, rows, row_mask, BLOCK_M
        )

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start in tl.range(0, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            col_mask = cols < N
            x = tl.load(
                x_ptr + rows[:, None] * stride_x_row + cols[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(x * x, axis=1)

        # torch.nn.RMSNorm reduces in fp32 for reduced-precision input; match that
        # rather than the storage dtype, or the norm drifts on long rows.
        rstd = tl.rsqrt(acc / N + eps)

        for start in tl.range(0, N, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            col_mask = cols < N
            mask2d = row_mask[:, None] & col_mask[None, :]

            x = tl.load(
                x_ptr + rows[:, None] * stride_x_row + cols[None, :],
                mask=mask2d,
                other=0.0,
            ).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            normed = x * rstd[:, None] * w[None, :]
            if ROUND_INTERMEDIATE:
                # The eager path stores the normalised activation before modulating
                # it, so it rounds here. Reproduce that when bit-comparability with
                # an unfused reference matters more than the extra precision.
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

            modulated = normed * (1.0 + scale)
            if ROUND_INTERMEDIATE:
                modulated = modulated.to(out_ptr.dtype.element_ty).to(tl.float32)
            out = modulated + shift

            tl.store(
                out_ptr + rows[:, None] * stride_out_row + cols[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=mask2d,
            )


@triton.jit(repr=_fused_gated_residual_rmsnorm_indexed_adaln_fp8_per_token_quant_repr)
def _fused_gated_residual_rmsnorm_indexed_adaln_fp8_per_token_quant_kernel(
    residual_out_ptr,
    q_ptr,
    s_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    w_ptr,
    shift_ptr,
    scale_ptr,
    idx_ptr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
):
    """residual_out[m] = residual[m] + gate[idx[m]] * branch[m]
    q[m], s[m] = per-token fp8 of rmsnorm(residual_out[m]) * (1 + scale[idx[m]]) + shift[idx[m]]
    """
    # int64: row * N overflows int32 past 2**31 elements.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    index = tl.load(idx_ptr + row)

    residual = tl.load(
        residual_ptr + row * stride_residual_row + cols, mask=mask, other=0.0
    ).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    branch = tl.load(
        branch_ptr + row * stride_branch_row + cols, mask=mask, other=0.0
    ).to(tl.float32)
    # The norm reads the residual as stored, so round it first.
    updated = (
        (residual + gate * branch).to(residual_ptr.dtype.element_ty).to(tl.float32)
    )
    tl.store(
        residual_out_ptr + row * N + cols,
        updated.to(residual_out_ptr.dtype.element_ty),
        mask=mask,
    )

    y = _indexed_adaln_modulate_row(
        updated,
        w_ptr,
        shift_ptr,
        scale_ptr,
        index,
        cols,
        mask,
        stride_shift_row,
        stride_scale_row,
        N,
        eps,
        residual_ptr.dtype.element_ty,
    )
    _store_fp8_per_token_row(y, row, cols, mask, q_ptr, s_ptr, N, 1, FP8_MAX, MIN_SCALE)
