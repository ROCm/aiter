# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Torch launch wrapper for the gfx1250 batched BF16 TDM GEMM."""

import functools

import torch

from .aot_launch import aot_factory


@aot_factory("batched_gemm_bf16_tdm_gfx1250")
@functools.cache  # an evicted launcher would break the CUDA graphs that captured it
def _launcher(device: torch.device, *config):
    """``build_batched_gemm_bf16_tdm_gfx1250(*config)`` for ``device``. The device keeps one
    launcher per device on the JIT path; an AOT entry serves every device."""
    from .kernels.batched_gemm_bf16_tdm_gfx1250 import (
        build_batched_gemm_bf16_tdm_gfx1250,
    )

    return build_batched_gemm_bf16_tdm_gfx1250(*config, device_id=device.index)


@functools.lru_cache(maxsize=1024)
def _has_plan(*config):
    from .kernels.batched_gemm_bf16_tdm_gfx1250 import BatchedPlan

    try:
        BatchedPlan(*config)
    except ValueError:
        return False
    return True


def batched_gemm_bf16_tdm(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
    tile_m: int,
    tile_n: int,
    waves_m: int,
    slots: int,
) -> torch.Tensor | None:
    """Y[B,M,N] = X[B,M,K] @ W[B,K,N], or None if the call does not fit the kernel.

    All three are BF16 with 16-byte-aligned strides (Y: 128); X is contiguous along K, Y along N
    and W along K or N. A workgroup owns ``tile_n`` columns of one batch, keeps their W in its
    registers and goes through its rows ``tile_m`` at a time with ``slots`` tiles in flight, so
    it needs a small N x K. ``waves_m`` of its 4 waves split the rows, the others the columns.
    """
    launch = batched_gemm_bf16_tdm_plan(x, w, y, tile_m, tile_n, waves_m, slots)
    return None if launch is None else launch(x, w, y)


def batched_gemm_bf16_tdm_plan(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
    tile_m: int,
    tile_n: int,
    waves_m: int,
    slots: int,
):
    """``launch(x, w, y)`` for ``batched_gemm_bf16_tdm``, or None if the call does not fit.
    It serves all calls with these shapes, strides, dtypes and this device, and returns None
    if their addresses do not fit."""
    import flydsl.expr as fx

    from aiter.jit.utils.chip_info import get_gfx_runtime

    from .kernels.batched_gemm_bf16_tdm_gfx1250 import CUS
    from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

    if any(t.ndim != 3 for t in (x, w, y)):
        return None
    batches, m, k = x.shape
    n = w.shape[2]
    dims = (tile_m, tile_n, waves_m, slots)
    if any(type(v) is not int or v <= 0 for v in dims) or waves_m not in (1, 2):
        return None
    k_contiguous = w.stride(1) == 1
    w_row = w.stride(2) if k_contiguous else w.stride(1)
    strides = [x.stride(1), x.stride(0), w_row, w.stride(0), y.stride(1), y.stride(0)]
    strides = [2 * v for v in strides]
    if (
        any(t.dtype is not torch.bfloat16 for t in (x, w, y))
        or any(t.device != x.device for t in (w, y))
        or w.shape != (batches, k, n)
        or y.shape != (batches, m, n)
        or min(batches, m) < 1
        or x.stride(2) != 1
        or y.stride(2) != 1
        or not (k_contiguous or w.stride(2) == 1)
        or y.stride(1) < n  # overlapping rows
        or not x.is_cuda
        or any(v % 16 or not 0 < v < 1 << 31 for v in strides)
        or any(t.data_ptr() % 16 for t in (x, w))
        or any(
            v % 128 for v in (y.data_ptr(), *strides[4:])
        )  # stores write whole blocks
        or not _has_plan(n, k, *dims, k_contiguous)
        or m >= 1 << 20
        or get_gfx_runtime() != "gfx1250"
        or torch.cuda.get_device_properties(x.device).multi_processor_count != CUS
    ):
        return None
    groups = batches * (n // tile_n)
    if groups > CUS:
        return None
    workgroups = min(CUS, groups * -(-m // tile_m))
    launcher = _launcher.lazy(x.device, n, k, *dims, k_contiguous)

    def launch(x, w, y):
        if (x.data_ptr() | w.data_ptr()) % 16 or y.data_ptr() % 128:
            return None
        with torch.cuda.device(x.device):
            _run_compiled(
                launcher,
                ptr_arg(x, fx.BFloat16),
                ptr_arg(w, fx.BFloat16),
                ptr_arg(y, fx.BFloat16),
                m,
                groups,
                workgroups,
                *strides,
                current_stream_arg(x.device),
            )
        return y

    return launch
