# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_block_local_dynamic_conv1d_kernel_repr = make_kernel_repr(
    "_block_local_dynamic_conv1d_kernel",
    [
        "BLOCK_SIZE",
        "num_warps",
        "channels",
        "row_block_size",
        "group_size",
    ],
)


@triton.jit(repr=_block_local_dynamic_conv1d_kernel_repr)
def _block_local_dynamic_conv1d_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    output_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    output_stride_row,
    channels: tl.constexpr,
    row_block_size: tl.constexpr,
    group_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    channels_offset = tl.program_id(1).to(tl.int64) * BLOCK_SIZE + tl.arange(
        0, BLOCK_SIZE
    ).to(tl.int64)
    channel_mask = channels_offset < channels
    groups_offset = channels_offset // group_size
    delta_row = delta_ptr + row * delta_stride_row

    current = tl.load(
        x_ptr + row * x_stride_row + channels_offset,
        mask=channel_mask,
        other=0.0,
    ).to(tl.float32)
    current_coefficient = tl.load(
        base_ptr + channels_offset,
        mask=channel_mask,
        other=0.0,
    ).to(tl.float32)
    current_coefficient += tl.load(
        delta_row + groups_offset,
        mask=channel_mask,
        other=0.0,
    ).to(tl.float32)
    accumulator = current_coefficient * current

    previous_mask = channel_mask & (row % row_block_size != 0)
    previous = tl.load(
        x_ptr + (row - 1) * x_stride_row + channels_offset,
        mask=previous_mask,
        other=0.0,
    ).to(tl.float32)
    previous_coefficient = tl.load(
        base_ptr + base_stride_tap + channels_offset,
        mask=previous_mask,
        other=0.0,
    ).to(tl.float32)
    previous_coefficient += tl.load(
        delta_row + delta_stride_tap + groups_offset,
        mask=previous_mask,
        other=0.0,
    ).to(tl.float32)
    accumulator += previous_coefficient * previous

    tl.store(
        output_ptr + row * output_stride_row + channels_offset,
        accumulator,
        mask=channel_mask,
    )
