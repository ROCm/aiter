# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernel copying [heads, sequence, head_dim] views with any head and sequence strides,
for example token-major attention inputs into a head-major buffer.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_copy_heads_kernel_repr = make_kernel_repr(
    "_copy_heads_kernel",
    [
        "BLOCK_S",
        "HEAD_DIM",
    ],
)


@triton.jit(repr=_copy_heads_kernel_repr)
def _copy_heads_kernel(
    src_ptr,
    dst_ptr,
    sequence,
    stride_src_h,
    stride_src_s,
    stride_dst_h,
    stride_dst_s,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Each program copies BLOCK_S rows of one head."""
    head = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0) * BLOCK_S + tl.arange(0, BLOCK_S)
    valid = rows < sequence
    rows = rows.to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    values = tl.load(
        src_ptr + head * stride_src_h + rows[:, None] * stride_src_s + cols[None, :],
        mask=valid[:, None],
    )
    tl.store(
        dst_ptr + head * stride_dst_h + rows[:, None] * stride_dst_s + cols[None, :],
        values,
        mask=valid[:, None],
    )
