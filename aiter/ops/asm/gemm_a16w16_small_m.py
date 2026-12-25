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

_CO = os.path.join(
    AITER_ASM_DIR, "gfx942", "gemm_a16w16_small_m", "gemm_a16w16_small_m.co"
)
_CO_LARGE_N = os.path.join(
    AITER_ASM_DIR, "gfx942", "gemm_a16w16_small_m", "gemm_a16w16_small_m_large_n.co"
)

_BY_NK = {
    (1024, 4096): ((1, 8, "n1024_k4096", 4, 640),),
    (4096, 384): ((1, 16, "n4096_k384", 16, 256),),
    (4096, 3456): (
        (1, 2, "n4096_k3456_m2", 16, 256),
        (3, 16, "n4096_k3456", 16, 256),
    ),
    (6144, 7168): ((6, 16, "n6144_k7168", 32, 192),),
    (6288, 7168): ((6, 16, "n6288_k7168", 32, 192),),
    (7168, 1536): ((6, 16, "n7168_k1536", 32, 128),),
}
_BY_K = {
    2048: (2, 8),
    3072: (1, 8),
    4096: (1, 8),
    5120: (1, 8),
    6144: (1, 4),
    7168: (1, 4),
    8192: (1, 4),
}


def select_kernel(m: int, n: int, k: int):
    for lo, hi, name, rows, threads in _BY_NK.get((n, k), ()):
        if lo <= m <= hi:
            return name, (n + rows - 1) // rows, threads
    lo, hi = _BY_K.get(k, (1, 0))
    if lo <= m <= hi and 64 <= n <= (608 if m == 1 else 304):
        return f"k{k}_m{m}", n, k // 8
    return None


class _RowArgs(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int32),
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
    ]


class _TileArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("m", ctypes.c_int32),
    ]


def gemm_a16w16_small_m_supports(A, B, out=None) -> bool:
    if get_gfx_runtime() != "gfx942" or get_cu_num() != 304:
        return False
    if A.dim() != 2 or B.dim() != 2 or A.shape[1] != B.shape[1]:
        return False
    m, k = A.shape
    n = B.shape[0]
    tensors = [A, B]
    if out is not None:
        if tuple(out.shape) != (m, n):
            return False
        tensors.append(out)
    return select_kernel(m, n, k) is not None and all(
        t.dtype == dtypes.bf16
        and t.is_cuda
        and t.device == A.device
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in tensors
    )


def gemm_a16w16_small_m(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    if not gemm_a16w16_small_m_supports(A, B, out):
        raise RuntimeError(
            f"gemm_a16w16_small_m: unsupported A {tuple(A.shape)} {A.dtype}, "
            f"B {tuple(B.shape)} {B.dtype}"
        )
    m, k = A.shape
    n = B.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=A.dtype, device=A.device)
    name, groups, threads = select_kernel(m, n, k)
    ptrs = (A.data_ptr(), B.data_ptr(), out.data_ptr())
    args = _RowArgs(n, *ptrs) if name.startswith("k") else _TileArgs(*ptrs, m)
    dev = A.device.index
    with device_guard(dev):
        launch_co(
            get_function(
                _CO_LARGE_N if n > 4096 else _CO, f"gemm_a16w16_small_m_{name}", dev
            ),
            (groups, 1, 1),
            (threads, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )
    return out
