# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete main Gluon BF16 GEMMs for the captured N1024/K5120 dispatches."""

import functools

import torch
import flydsl.expr as fx

from .aot_launch import aot_factory
from .kernels.tensor_shim import _run_compiled, ptr_arg


_CAPTURED_M = frozenset((1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 896, 1024, 1280, 1408, 1536, 1920, 2048, 2176, 2304, 2688, 2944, 3072, 3328, 3456, 3584, 3712, 3840, 3968, 4224, 4352, 4480, 4608, 4736, 5120, 5248, 6016, 6400, 6656, 7040, 7168, 7296, 7424, 7680, 7936, 8064, 8192, 8448, 8704, 8960, 9088, 9216, 9344, 9600, 9984, 10112, 10240, 10368, 10624, 10752, 10880, 11008, 11136, 11264, 11392, 11520, 11776, 11904, 12288, 12416, 12544, 12672, 12800, 13056, 13440, 13568, 13696, 13952, 14080, 14464, 14592, 14848, 14976, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384))


@aot_factory("gemm_a16w16_main_gluon_band_gfx1250")
@functools.lru_cache(maxsize=256)
def _cached_main_gluon_band_launcher(M, N, K, device):
    # torch.device separates live handles by device; AOT normalizes it on disk.
    from .kernels.gemm_a16w16_main_gluon_band_gfx1250 import compile_main_gluon_band_gemm

    return compile_main_gluon_band_gemm(M=M, N=N, K=K)


def gemm_a16w16(x, w, y=None):
    """Write row-major BF16 output with the original raw11 host call contract."""
    if x.ndim != 2 or x.shape[0] not in _CAPTURED_M or x.shape[1] != 5120:
        raise ValueError("The complete Gluon specialization requires a captured M/K")
    if tuple(w.shape) != (1024, 5120):
        raise ValueError("The complete Gluon specialization requires N1024/K5120 weights")
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("The complete Gluon specialization requires BF16 operands")
    if not x.is_cuda or x.device != w.device:
        raise ValueError("The complete Gluon operands must be on the same GPU")
    if not x.is_contiguous() or not w.is_contiguous():
        raise ValueError("The complete Gluon specialization requires row-major operands")
    m = x.shape[0]
    if y is None:
        y = torch.empty((m, 1024), device=x.device, dtype=torch.bfloat16)
    elif (tuple(y.shape) != (m, 1024) or y.dtype != torch.bfloat16
          or not y.is_contiguous() or y.device != x.device):
        raise ValueError("The complete Gluon output must be contiguous BF16 on the input GPU")
    # The captured main call has no bias and does not read scratch/profile.
    bias = torch.empty(0, device=x.device, dtype=torch.bfloat16)
    _run_compiled(
        _cached_main_gluon_band_launcher.lazy(m, 1024, 5120, x.device),
        ptr_arg(y, fx.BFloat16), ptr_arg(x, fx.BFloat16), ptr_arg(w, fx.BFloat16),
        ptr_arg(bias, fx.BFloat16), ptr_arg(y, fx.BFloat16), ptr_arg(y, fx.BFloat16),
        m, y.stride(0), x.stride(0), w.stride(0),
        fx.Stream(torch.cuda.current_stream(device=x.device).cuda_stream),
    )
    return y


__all__ = ["gemm_a16w16"]
