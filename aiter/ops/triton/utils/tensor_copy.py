# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the device copy in _triton_kernels/common/tensor_copy.py."""

import torch
import triton

from aiter.ops.triton._triton_kernels.common.tensor_copy import _copy_kernel

_BLOCK = 4096


def copy_into(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Copy contiguous ``src`` into contiguous ``dst`` of the same size and dtype
    with a Triton launch, not a PyTorch device copy, and return ``dst``."""
    n = src.numel()
    _copy_kernel[(triton.cdiv(n, _BLOCK),)](src, dst, n, BLOCK=_BLOCK)
    return dst


def copy_if_shared(x: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    """``x``, or a copy of contiguous ``x`` when ``out`` is not None and shares its
    storage: what a kernel must read when it reads ``x`` after a launch that
    wrote ``out``."""
    if (
        out is None
        or out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    ):
        return x
    return copy_into(torch.empty_like(x), x)
