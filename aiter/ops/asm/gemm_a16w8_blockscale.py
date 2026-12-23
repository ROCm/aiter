# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import os

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)
from aiter.utility import dtypes

_NAME = "gemm_a16w8_blockscale"
_DIR = os.path.join(AITER_ASM_DIR, "gfx942", _NAME)
_CUS, _BLOCK, _COLS = 304, 128, 32
_THREADS = {4: 256, 8: 1024, 16: 1024}
_SHAPES = {(n, 3072) for n in (6144, 8704, 10240)}


class GemmA16W8BlockscaleArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("weight", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("weight_scale", ctypes.c_void_p),
        ("reserved0", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("x_stride", ctypes.c_uint32),
        ("weight_stride", ctypes.c_uint32),
        ("reserved1", ctypes.c_void_p),
    ]


def gemm_a16w8_blockscale_max_m(n: int, k: int) -> int:
    if (n, k) in _SHAPES and get_gfx_runtime() == "gfx942" and get_cu_num() == _CUS:
        return max(_THREADS)
    return 0


def gemm_a16w8_blockscale(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor | None:
    """Same bits as get_hip_quant + gemm_a8w8_blockscale if |x| <= 2^121; None if not covered."""
    if x.dim() != 2 or weight.dim() != 2:
        return None
    (m, k), n = x.shape, weight.shape[0]
    if not (
        0 < m <= gemm_a16w8_blockscale_max_m(n, k)
        and weight.shape[1] == k
        and x.dtype == dtypes.bf16
        and weight.dtype == dtypes.fp8
        and weight_scale.dtype == dtypes.fp32
        and tuple(weight_scale.shape) == (n // _BLOCK, k // _BLOCK)
        and x.is_contiguous()
        and weight.stride(1) == 1
        and weight.stride(0) >= k
        and weight_scale.is_contiguous()
        and x.is_cuda
        and x.device == weight.device == weight_scale.device
    ):
        return None
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    args = GemmA16W8BlockscaleArgs(
        x=x.data_ptr(),
        weight=weight.data_ptr(),
        y=y.data_ptr(),
        weight_scale=weight_scale.data_ptr(),
        m=m,
        n=n,
        x_stride=k * x.element_size(),
        weight_stride=weight.stride(0),
    )
    dev = x.device.index
    rows = min(r for r in _THREADS if m <= r)
    symbol = f"{_NAME}_m{rows}_k{k}"
    with device_guard(dev):
        launch_co(
            get_function(os.path.join(_DIR, f"{symbol}.co"), symbol, dev),
            (n // _COLS, 1, 1),
            (_THREADS[rows], 1, 1),
            args,
            stream=current_raw_stream(dev),
        )
    return y
