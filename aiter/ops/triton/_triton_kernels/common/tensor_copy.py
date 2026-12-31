# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_BLOCK = 4096


@triton.jit(repr=make_kernel_repr("_copy_kernel", ["BLOCK"]))
def _copy_kernel(src, dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + i, tl.load(src + i, mask=i < n), mask=i < n)


def copy_into(dst, src):
    """Copy contiguous ``src`` into contiguous ``dst`` of the same size and dtype
    with a Triton launch, not a PyTorch device copy, and return ``dst``."""
    n = src.numel()
    _copy_kernel[(triton.cdiv(n, _BLOCK),)](src, dst, n, BLOCK=_BLOCK)
    return dst
