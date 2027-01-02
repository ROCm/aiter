# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@triton.jit(repr=make_kernel_repr("_masked_mla_ids", ["BLOCK"]))
def _masked_mla_ids(ids, out, count, stride, num_slots, BLOCK: tl.constexpr):
    """Check each ID in its original type before the int32 store."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = off < count
    slot = tl.load(ids + off.to(tl.int64) * stride, mask=keep, other=-1)
    valid = (slot >= 0) & (slot < num_slots)
    tl.store(out + off, tl.where(valid, slot, -1), mask=keep)
