# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shared Triton dynamic per-token FP8 quantization epilogue."""

import triton
import triton.language as tl


@triton.jit
def _store_fp8_per_token_row(
    y,
    row,
    cols,
    mask,
    q_ptr,
    s_ptr,
    out_row_stride,
    out_col_stride,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
):
    """Quantize one row ``y`` dynamically to FP8 and store codes + per-row scale."""
    # Same arithmetic as eager dynamic per-token quantization:
    # scale = amax * fp32(1 / FP8_MAX), values times an IEEE reciprocal of it.
    amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
    s = tl.maximum(amax * tl.math.div_rn(1.0, FP8_MAX), MIN_SCALE)
    q = tl.clamp(y * tl.math.div_rn(1.0, s), -FP8_MAX, FP8_MAX)
    tl.store(
        q_ptr + row * out_row_stride + cols * out_col_stride,
        q.to(q_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(s_ptr + row, s)
