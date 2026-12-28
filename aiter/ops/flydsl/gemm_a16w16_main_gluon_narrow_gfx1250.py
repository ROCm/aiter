# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete main Gluon BF16 GEMMs for the captured N32/N512, K5120 dispatches."""

import functools

import torch
import flydsl.expr as fx

from .aot_launch import aot_factory
from .kernels.tensor_shim import _run_compiled, ptr_arg


_CAPTURED_M = frozenset((1, 2, 4, 8, 16, 32, 64, 4224, 4352, 4480, 4608, 4736, 5248, 6016, 6400, 6656, 7040, 7168, 7296, 7424, 7680, 7936, 8064, 8192))


@aot_factory("gemm_a16w16_main_gluon_narrow_gfx1250")
@functools.lru_cache(maxsize=256)
def _cached_main_gluon_narrow_launcher(M, N, K, device):
    # torch.device separates live handles by device; AOT normalizes it on disk.
    from .kernels.gemm_a16w16_main_gluon_narrow_gfx1250 import compile_main_gluon_narrow_gemm

    return compile_main_gluon_narrow_gemm(M=M, N=N, K=K)


def gemm_a16w16(x, w, y=None):
    """Write row-major BF16 output with the original raw11 host call contract."""
    if x.ndim != 2 or x.shape[0] not in _CAPTURED_M or x.shape[1] != 5120:
        raise ValueError("The complete Gluon specialization requires a captured M/K")
    if w.ndim != 2 or tuple(w.shape) not in ((32, 5120), (512, 5120)):
        raise ValueError("The complete Gluon specialization requires N32/N512, K5120 weights")
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("The complete Gluon specialization requires BF16 operands")
    if not x.is_cuda or x.device != w.device:
        raise ValueError("The complete Gluon operands must be on the same GPU")
    if not x.is_contiguous() or not w.is_contiguous():
        raise ValueError("The complete Gluon specialization requires row-major operands")
    m, n = x.shape[0], w.shape[0]
    if y is None:
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    elif (tuple(y.shape) != (m, n) or y.dtype != torch.bfloat16
          or not y.is_contiguous() or y.device != x.device):
        raise ValueError("The complete Gluon output must be contiguous BF16 on the input GPU")
    # The captured main call has no bias and does not read scratch/profile.
    bias = torch.empty(0, device=x.device, dtype=torch.bfloat16)
    _run_compiled(
        _cached_main_gluon_narrow_launcher.lazy(m, n, 5120, x.device),
        ptr_arg(y, fx.BFloat16), ptr_arg(x, fx.BFloat16), ptr_arg(w, fx.BFloat16),
        ptr_arg(bias, fx.BFloat16), ptr_arg(y, fx.BFloat16), ptr_arg(y, fx.BFloat16),
        m, y.stride(0), x.stride(0), w.stride(0),
        fx.Stream(torch.cuda.current_stream(device=x.device).cuda_stream),
    )
    return y


__all__ = ["gemm_a16w16"]
