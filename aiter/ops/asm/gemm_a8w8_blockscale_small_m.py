# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import os

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)
from aiter.utility import dtypes

_CO = os.path.join(
    AITER_ASM_DIR,
    "gfx942",
    "gemm_a8w8_blockscale_small_m",
    "gemm_a8w8_blockscale_small_m.co",
)
_KERNEL = "gemm_a8w8_blockscale_small_m_k4096"
_K, _COLS, _THREADS = 4096, 8, 1024


class GemmA8W8BlockscaleSmallMArgs(ctypes.Structure):
    _fields_ = [
        ("xq", ctypes.c_void_p),
        ("x_scale", ctypes.c_void_p),
        ("wq", ctypes.c_void_p),
        ("w_scale", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("m", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("wq_stride", ctypes.c_int32),
    ]


def gemm_a8w8_blockscale_small_m(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    Y: torch.Tensor,
) -> None:
    """Y = XQ @ WQ^T with 128 x 128 block scales; raises for anything else."""
    m, k = XQ.shape
    n = WQ.shape[0]
    if not (
        XQ.dtype == WQ.dtype == dtypes.fp8
        and x_scale.dtype == w_scale.dtype == dtypes.fp32
        and Y.dtype == dtypes.bf16
        and 1 <= m <= 16
        and k == _K
        and n % 128 == 0
        and WQ.shape[1] == k
        and tuple(Y.shape) == (m, n)
        and tuple(x_scale.shape) == (m, k // 128)
        and tuple(w_scale.shape) == (n // 128, k // 128)
        and XQ.is_contiguous()
        and WQ.stride(1) == 1
        and WQ.stride(0) >= k
        and WQ.stride(0) * n < 2**31
        and Y.is_contiguous()
        and x_scale.is_contiguous()
        and w_scale.is_contiguous()
        and XQ.is_cuda
        and XQ.device == WQ.device == x_scale.device == w_scale.device == Y.device
    ):
        raise RuntimeError(
            "gemm_a8w8_blockscale_small_m: needs FP8 XQ [M, 4096] and WQ [N, 4096], "
            "FP32 block scales, BF16 Y [M, N], M 1-16, N % 128 == 0, one GPU, WQ row-major "
            "with a row stride >= 4096 and stride * N < 2^31, all others contiguous"
        )
    dev = XQ.device.index
    args = GemmA8W8BlockscaleSmallMArgs(
        XQ.data_ptr(),
        x_scale.data_ptr(),
        WQ.data_ptr(),
        w_scale.data_ptr(),
        Y.data_ptr(),
        m,
        n,
        WQ.stride(0),
    )
    with device_guard(dev):
        launch_co(
            get_function(_CO, _KERNEL, dev),
            (n // _COLS, 1, 1),
            (_THREADS, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )
