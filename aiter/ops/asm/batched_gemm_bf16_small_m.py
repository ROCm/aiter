# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import os
from typing import ClassVar

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)

_NAME = "batched_gemm_bf16_small_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_MAX_M = 16
_KERNELS = {(8, 1024, 4096): ("g8_n1024_k4096", 512, 34603008)}


class _Args(ctypes.Structure):
    _fields_: ClassVar = [
        ("weight", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("x_stride", ctypes.c_uint32),
        ("out_stride", ctypes.c_uint32),
    ]


class _PackArgs(ctypes.Structure):
    _fields_: ClassVar = [
        ("weight", ctypes.c_void_p),
        ("packed", ctypes.c_void_p),
        ("inexact", ctypes.c_void_p),
    ]


def _launch(kernel: str, groups: int, args: ctypes.Structure, device: int):
    with device_guard(device):
        launch_co(
            get_function(_CO, f"{_NAME}_{kernel}", device),
            (groups, 1, 1),
            (256, 1, 1),
            args,
            stream=current_raw_stream(device),
        )


def _plain(t: torch.Tensor, shape: tuple) -> bool:
    return (
        tuple(t.shape) == shape
        and t.dtype == torch.bfloat16
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def batched_gemm_bf16_small_m_supports(m: int, g: int, n: int, k: int) -> bool:
    return (
        1 <= m <= _MAX_M
        and (g, n, k) in _KERNELS
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def batched_gemm_bf16_small_m_pack(weight: torch.Tensor) -> torch.Tensor | None:
    """None unless every entry is FP8 times the power of two its 32 columns share."""
    shape = tuple(weight.shape)
    if len(shape) != 3 or not batched_gemm_bf16_small_m_supports(1, *shape):
        return None
    if not _plain(weight, shape):
        return None
    kernel, _, size = _KERNELS[shape]
    packed = torch.empty(size, dtype=torch.uint8, device=weight.device)
    inexact = torch.zeros(1, dtype=torch.int32, device=weight.device)
    args = _PackArgs(weight.data_ptr(), packed.data_ptr(), inexact.data_ptr())
    _launch(f"{kernel}_pack", weight.numel() >> 15, args, weight.device.index)
    return None if inexact.item() else packed


def batched_gemm_bf16_small_m(
    x: torch.Tensor, packed: torch.Tensor, n: int, out: torch.Tensor | None = None
) -> torch.Tensor:
    m, g, k = x.shape
    if out is None:
        out = torch.empty(m, g, n, dtype=x.dtype, device=x.device)
    if not (
        batched_gemm_bf16_small_m_supports(m, g, n, k)
        and _plain(x, (m, g, k))
        and _plain(out, (m, g, n))
        and packed.device == out.device == x.device
        and packed.numel() == _KERNELS[g, n, k][2]
    ):
        raise ValueError(f"{_NAME}: unsupported x {tuple(x.shape)} {x.dtype}, n {n}")
    kernel, groups, _ = _KERNELS[g, n, k]
    if m > 4:
        kernel, groups = f"{kernel}_m16", groups // 2
    ptrs = (packed.data_ptr(), x.data_ptr(), out.data_ptr())
    _launch(kernel, groups, _Args(*ptrs, m, g * k, g * n), x.device.index)
    return out
