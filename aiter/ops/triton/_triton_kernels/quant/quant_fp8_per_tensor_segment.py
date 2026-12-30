# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.segment_tile import (
    _find_segment_tile_range,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_segment_tile_amax_repr = make_kernel_repr(
    "_segment_tile_amax_kernel", ["BLOCK_SIZE_M", "BLOCK_SIZE_K"]
)
_segment_fp8_scale_repr = make_kernel_repr(
    "_segment_fp8_scale_kernel", ["FORCE_POW_2", "BLOCK_SIZE_T"]
)
_segment_fp8_cast_repr = make_kernel_repr(
    "_segment_fp8_cast_kernel",
    ["FP8_INF", "TRANSPOSE", "BLOCK_SIZE_M", "BLOCK_SIZE_K"],
)


@triton.jit(repr=_segment_tile_amax_repr)
def _segment_tile_amax_kernel(
    x_ptr,
    seg_indptr,
    tile_seg_indptr,
    tile_amax_ptr,
    batch_size,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Largest absolute value of each tile of rows. A tile has rows of one segment."""
    tile = tl.program_id(0)
    if tile >= tl.load(tile_seg_indptr + batch_size):
        return
    row0, row_end, _ = _find_segment_tile_range(
        tile, batch_size, seg_indptr, tile_seg_indptr, BLOCK_SIZE_M
    )
    rows = row0 + tl.arange(0, BLOCK_SIZE_M)
    amax = tl.zeros([BLOCK_SIZE_M, BLOCK_SIZE_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_SIZE_K):
        cols = k0 + tl.arange(0, BLOCK_SIZE_K)
        x = tl.load(
            x_ptr + rows[:, None].to(tl.int64) * K + cols[None, :],
            mask=(rows[:, None] < row_end) & (cols[None, :] < K),
            other=0.0,
        )
        amax = tl.maximum(amax, tl.abs(x.to(tl.float32)))
    tl.store(tile_amax_ptr + tile, tl.max(tl.max(amax, axis=1), axis=0))


@triton.jit(repr=_segment_fp8_scale_repr)
def _segment_fp8_scale_kernel(
    tile_seg_indptr,
    tile_amax_ptr,
    amax_ptr,
    scale_ptr,
    scale_inv_ptr,
    fp8_max,
    epsilon,
    FORCE_POW_2: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    """amax, scale and 1 / scale of each segment, from the amax of its tiles."""
    seg = tl.program_id(0)
    end = tl.load(tile_seg_indptr + seg + 1)
    acc = tl.zeros([BLOCK_SIZE_T], dtype=tl.float32)
    for t0 in range(tl.load(tile_seg_indptr + seg), end, BLOCK_SIZE_T):
        tiles = t0 + tl.arange(0, BLOCK_SIZE_T)
        acc = tl.maximum(
            acc, tl.load(tile_amax_ptr + tiles, mask=tiles < end, other=0.0)
        )
    amax = tl.max(acc, axis=0)

    a = tl.where(amax < epsilon, epsilon, amax)
    scale = tl.math.div_rn(a * 0.0 + fp8_max, a)
    # The quotient overflows for a very small amax. FLT_MAX keeps the scale finite.
    scale = tl.where(scale == float("inf"), 3.4028234663852886e38, scale)
    if FORCE_POW_2:
        # Clear the mantissa: round down to a power of two.
        scale = (scale.to(tl.int32, bitcast=True) & -8388608).to(
            tl.float32, bitcast=True
        )
    scale = tl.where((a > 0.0) & (a < float("inf")), scale, 1.0)

    tl.store(amax_ptr + seg, amax)
    tl.store(scale_ptr + seg, scale)
    tl.store(scale_inv_ptr + seg, tl.math.div_rn(scale * 0.0 + 1.0, scale))


@triton.jit(repr=_segment_fp8_cast_repr)
def _segment_fp8_cast_kernel(
    x_ptr,
    seg_indptr,
    tile_seg_indptr,
    scale_ptr,
    x_fp8_ptr,
    x_fp8_t_ptr,
    batch_size,
    K,
    FP8_INF: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Cast each tile with the scale of its segment. TRANSPOSE also writes the
    transpose of the segment. FP8_INF is the byte of +inf."""
    tile = tl.program_id(0)
    if tile >= tl.load(tile_seg_indptr + batch_size):
        return
    row0, row_end, seg = _find_segment_tile_range(
        tile, batch_size, seg_indptr, tile_seg_indptr, BLOCK_SIZE_M
    )
    fp8 = x_fp8_ptr.dtype.element_ty
    scale = tl.load(scale_ptr + seg)
    seg_start = tl.load(seg_indptr + seg)
    seg_rows = (tl.load(seg_indptr + seg + 1) - seg_start).to(tl.int64)
    rows = row0 + tl.arange(0, BLOCK_SIZE_M)
    rows64 = rows[:, None].to(tl.int64)
    for k0 in range(0, K, BLOCK_SIZE_K):
        cols = k0 + tl.arange(0, BLOCK_SIZE_K)
        mask = (rows[:, None] < row_end) & (cols[None, :] < K)
        x = tl.load(x_ptr + rows64 * K + cols[None, :], mask=mask, other=0.0)
        v = x.to(tl.float32) * scale
        q = v.to(fp8).to(tl.uint8, bitcast=True)
        # The cast changes an infinity to the largest value. Keep it visible instead.
        inf = tl.where(v < 0.0, FP8_INF + 128, FP8_INF).to(tl.uint8)
        q = tl.where(tl.abs(v) == float("inf"), inf, q).to(fp8, bitcast=True)
        tl.store(x_fp8_ptr + rows64 * K + cols[None, :], q, mask=mask)
        if TRANSPOSE:
            t_ptrs = x_fp8_t_ptr + seg_start.to(tl.int64) * K + (rows64 - seg_start)
            tl.store(t_ptrs + cols[None, :].to(tl.int64) * seg_rows, q, mask=mask)
