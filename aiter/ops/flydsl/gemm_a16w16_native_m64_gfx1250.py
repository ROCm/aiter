# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Default caller for the exact captured M64 full-main BF16 specialization."""

import functools

import torch
import flydsl.expr as fx

from .aot_launch import aot_factory
from .kernels.tensor_shim import _run_compiled, ptr_arg


@aot_factory("gemm_a16w16_native_m64_gfx1250")
@functools.lru_cache(maxsize=1)
def _cached_native_m64_launcher(M, N, K):
    from .kernels.gemm_a16w16_native_m64_gfx1250 import compile_native_m64_gemm

    return compile_native_m64_gemm(M=M, N=N, K=K)


def gemm_a16w16(x, w, y=None):
    """Keep the normal output, raw11 caller and aggregate64 GPU interface."""
    if tuple(x.shape) != (64, 5120) or tuple(w.shape) != (32320, 5120):
        raise ValueError("The native M64 specialization requires its exact tuned shape")
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("The native M64 specialization requires BF16 operands")
    if not x.is_contiguous() or not w.is_contiguous():
        raise ValueError("The native M64 specialization requires row-major operands")
    if y is None:
        y = torch.empty((64, 32320), device=x.device, dtype=torch.bfloat16)
    elif (tuple(y.shape) != (64, 32320) or y.dtype != torch.bfloat16
          or not y.is_contiguous()):
        raise ValueError("The native M64 output must be contiguous BF16 with the tuned shape")
    bias = torch.empty(0, device=x.device, dtype=torch.bfloat16)
    pointer = lambda tensor: ptr_arg(tensor, fx.BFloat16)
    stream = torch.cuda.current_stream(device=x.device)
    _run_compiled(
        _cached_native_m64_launcher.lazy(64, 32320, 5120),
        pointer(y), pointer(x), pointer(w), pointer(bias), pointer(y), pointer(y),
        64, y.stride(0), x.stride(0), w.stride(0), fx.Stream(stream.cuda_stream),
    )
    return y


__all__ = ["gemm_a16w16"]
