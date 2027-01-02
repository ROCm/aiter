# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 linear layers with a large weight [n, k] and up to 16 rows on gfx942."""

import ctypes
import os
from typing import ClassVar, NamedTuple

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)

_NAME = "gemm_a16w16_large_nk"
_DIR = os.path.join(AITER_ASM_DIR, "gfx942", _NAME)
_ITEMS = 512


class _Kernel(NamedTuple):
    first_row: int
    last_row: int
    co: str
    groups: int


_KERNELS = {
    (7168, 12288): (
        _Kernel(1, 1, f"{_NAME}_m4.co", 299),
        _Kernel(3, 4, f"{_NAME}_m4.co", 299),
        _Kernel(6, 16, f"{_NAME}.co", 299),
    ),
    (14400, 7168): (_Kernel(6, 16, f"{_NAME}.co", 300),),
    (49376, 7168): (_Kernel(2, 16, f"{_NAME}.co", 1029),),
}


class _Args(ctypes.Structure):
    _fields_: ClassVar = [
        ("weight", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
    ]


def _find(m: int, n: int, k: int) -> _Kernel | None:
    return next(
        (c for c in _KERNELS.get((n, k), ()) if c.first_row <= m <= c.last_row), None
    )


def _plain(t: torch.Tensor, shape: tuple[int, int]) -> bool:
    return (
        tuple(t.shape) == shape
        and t.dtype == torch.bfloat16
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def gemm_a16w16_large_nk_supports(m: int, n: int, k: int) -> bool:
    return (
        _find(m, n, k) is not None
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def gemm_a16w16_large_nk(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    (m, k), n = x.shape, weight.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    if not (
        gemm_a16w16_large_nk_supports(m, n, k)
        and _plain(x, (m, k))
        and _plain(weight, (n, k))
        and _plain(out, (m, n))
        and x.device == weight.device == out.device
    ):
        raise ValueError(
            f"{_NAME}: unsupported x {tuple(x.shape)} {x.dtype}, "
            f"weight {tuple(weight.shape)} {weight.dtype}"
        )
    kernel, dev = _find(m, n, k), x.device.index
    with device_guard(dev):
        launch_co(
            get_function(
                os.path.join(_DIR, kernel.co),
                f"{_NAME}_{n}x{k}_m{kernel.last_row}",
                dev,
            ),
            (kernel.groups, 1, 1),
            (_ITEMS, 1, 1),
            _Args(weight.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k),
            stream=current_raw_stream(dev),
        )
    return out
