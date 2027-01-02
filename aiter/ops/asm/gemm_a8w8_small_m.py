# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FP8 linear layers with 1 to 16 rows and BF16 output on gfx942. Calls not covered return None."""

import ctypes
import functools
import os
from typing import NamedTuple

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)

_NAME = "gemm_a8w8_small_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_CUS, _MAX_M = 304, 16


class _Kernel(NamedTuple):
    symbol: str
    waves: int
    cols: int


_BLOCK = {
    (20480, 4096): ((4, _Kernel("block_n20480", 1, 16)),),
    (4096, 8192): ((16, _Kernel("block_k8192", 4, 16)),),
}
_CHANNEL = {
    (20480, 4096): (
        (4, _Kernel("channel_n20480_m4", 1, 16)),
        (16, _Kernel("channel_n20480", 5, 80)),
    ),
    (17408, 4096): ((16, _Kernel("channel_n17408", 4, 64)),),
    (4096, 8192): (
        (1, _Kernel("channel_k8192_m1", 4, 16)),
        (13, _Kernel("channel_k8192", 4, 16)),
    ),
}


class _Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "x_scale", "w", "w_scale", "y")]
    _fields_ += [(n, ctypes.c_int32) for n in ("m", "n", "w_stride")]


def _on_mi300x() -> bool:
    return get_gfx_runtime() == "gfx942" and get_cu_num() == _CUS


@functools.cache
def gemm_a8w8_blockscale_small_m_max_rows(n: int, k: int) -> int:
    return _BLOCK[n, k][-1][0] if (n, k) in _BLOCK and _on_mi300x() else 0


def gemm_a8w8_channel_small_m_max_rows(n: int, k: int) -> int:
    return _CHANNEL[n, k][-1][0] if (n, k) in _CHANNEL and _on_mi300x() else 0


def _run(table, x, w, x_scale, w_scale, scale_shapes) -> torch.Tensor | None:
    (m, k), n = x.shape, w.shape[0]
    kernel = next((kn for hi, kn in table.get((n, k), ()) if 0 < m <= hi), None)
    if kernel is None or not _on_mi300x():
        return None
    fp8, fp32 = torch.float8_e4m3fnuz, torch.float32
    if (
        (x.dtype, w.dtype, x_scale.dtype, w_scale.dtype) != (fp8, fp8, fp32, fp32)
        or (tuple(x_scale.shape), tuple(w_scale.shape)) != scale_shapes
        or not all(t.is_contiguous() for t in (x, x_scale, w_scale))
        or w.shape[1] != k
        or w.stride(1) != 1
        or w.stride(0) < k
        or not x.is_cuda
        or any(t.device != x.device for t in (w, x_scale, w_scale))
    ):
        return None
    y = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    args = _Args(
        x=x.data_ptr(),
        x_scale=x_scale.data_ptr(),
        w=w.data_ptr(),
        w_scale=w_scale.data_ptr(),
        y=y.data_ptr(),
        m=m,
        n=n,
        w_stride=w.stride(0),
    )
    index = x.device.index
    with device_guard(index):
        launch_co(
            get_function(_CO, f"fp8_small_m_{kernel.symbol}", index),
            (-(-n // kernel.cols), 1, 1),
            (64 * kernel.waves, 1, 1),
            args,
            stream=current_raw_stream(index),
        )
    return y


def gemm_a8w8_blockscale_small_m(
    x: torch.Tensor, w: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor
) -> torch.Tensor | None:
    (m, k), n = x.shape, w.shape[0]
    shapes = (m, k // 128), (n // 128, k // 128)
    return _run(_BLOCK, x, w, x_scale, w_scale, shapes)


def gemm_a8w8_channel_small_m(
    x: torch.Tensor, w: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor
) -> torch.Tensor | None:
    x_scale, w_scale = x_scale.flatten(), w_scale.flatten()
    return _run(_CHANNEL, x, w, x_scale, w_scale, ((x.shape[0],), (w.shape[0],)))
