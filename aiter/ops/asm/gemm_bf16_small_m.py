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

_NAME = "gemm_bf16_small_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_KERNELS = {
    (32768, 1280): ((1, 4, 16), 256, 512, 43515904),
    (5120, 8192): ((16,), 160, 192, 44728320),
}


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


def _launch(kernel: str, groups: int, threads: int, args, device: int):
    with device_guard(device):
        launch_co(
            get_function(_CO, f"{_NAME}_{kernel}", device),
            (groups, 1, 1),
            (threads, 1, 1),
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


def gemm_bf16_small_m_supports(m: int, n: int, k: int) -> bool:
    return (
        (n, k) in _KERNELS
        and 1 <= m <= _KERNELS[n, k][0][-1]
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def gemm_bf16_small_m_pack(weight: torch.Tensor) -> torch.Tensor | None:
    """None unless every entry is FP8 times the power of two its 32 columns share."""
    shape = tuple(weight.shape)
    if len(shape) != 2 or not gemm_bf16_small_m_supports(1, *shape):
        return None
    if not _plain(weight, shape):
        return None
    n, k = shape
    packed = torch.zeros(_KERNELS[shape][3], dtype=torch.uint8, device=weight.device)
    inexact = torch.zeros(1, dtype=torch.int32, device=weight.device)
    args = _PackArgs(weight.data_ptr(), packed.data_ptr(), inexact.data_ptr())
    _launch(f"n{n}_k{k}_pack", n * k >> 15, 256, args, weight.device.index)
    return None if inexact.item() else packed


def gemm_bf16_small_m(
    x: torch.Tensor, packed: torch.Tensor, n: int, out: torch.Tensor | None = None
) -> torch.Tensor:
    m, k = x.shape
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if not (
        gemm_bf16_small_m_supports(m, n, k)
        and _plain(x, (m, k))
        and _plain(out, (m, n))
        and packed.device == out.device == x.device
        and packed.numel() == _KERNELS[n, k][3]
    ):
        raise ValueError(f"{_NAME}: unsupported x {tuple(x.shape)} {x.dtype}, n {n}")
    sizes, groups, threads, _ = _KERNELS[n, k]
    kernel = f"n{n}_k{k}_m{next(size for size in sizes if m <= size)}"
    args = _Args(packed.data_ptr(), x.data_ptr(), out.data_ptr(), m, k, n)
    _launch(kernel, groups, threads, args, x.device.index)
    return out
