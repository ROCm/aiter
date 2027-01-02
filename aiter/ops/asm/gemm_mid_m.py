# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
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

_NAME = "gemm_mid_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_BLOCK = 128


class _Kernel(NamedTuple):
    first_row: int
    last_row: int
    max_rows: int
    cols: int
    items: int = 512


_KERNELS = {
    ("bf16", 20480, 4096): (_Kernel(6, 16, 16, 72), _Kernel(33, 64, 64, 72)),
    ("bf16", 17408, 4096): (_Kernel(6, 16, 16, 64), _Kernel(49, 64, 64, 64)),
    ("bf16", 4096, 8192): (_Kernel(6, 16, 16, 16), _Kernel(25, 64, 64, 16)),
    ("block", 20480, 4096): (_Kernel(5, 16, 16, 80), _Kernel(17, 64, 64, 72)),
    ("block", 4096, 8192): (_Kernel(5, 16, 16, 16), _Kernel(17, 64, 64, 16)),
    ("channel", 20480, 4096): (_Kernel(17, 32, 64, 72, 768),),
    ("channel", 17408, 4096): (
        _Kernel(5, 16, 16, 64),
        _Kernel(17, 32, 64, 64),
        _Kernel(49, 64, 64, 64),
    ),
    ("channel", 4096, 8192): (_Kernel(5, 16, 16, 16),),
    ("tensor", 20480, 4096): (_Kernel(5, 16, 16, 80), _Kernel(17, 32, 64, 72)),
    ("tensor", 17408, 4096): (
        _Kernel(5, 16, 16, 64),
        _Kernel(17, 32, 64, 64),
        _Kernel(49, 64, 64, 64),
    ),
    ("tensor", 4096, 8192): (_Kernel(5, 16, 16, 16), _Kernel(17, 32, 64, 16)),
}


class _Bf16Args(ctypes.Structure):
    _fields_: ClassVar = [(n, ctypes.c_void_p) for n in ("weight", "x", "out")] + [
        (n, ctypes.c_uint32) for n in ("m", "n", "stride")
    ]


class _Fp8Args(ctypes.Structure):
    _fields_: ClassVar = [
        (n, ctypes.c_void_p) for n in ("x", "x_scale", "weight", "weight_scale", "out")
    ] + [(n, ctypes.c_int32) for n in ("m", "n", "stride")]


def _find(kind: str, m: int, n: int, k: int) -> _Kernel | None:
    return next(
        (c for c in _KERNELS.get((kind, n, k), ()) if c.first_row <= m <= c.last_row),
        None,
    )


def gemm_mid_m_supports(kind: str, m: int, n: int, k: int) -> bool:
    return (
        _find(kind, m, n, k) is not None
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def _plain(
    t: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, align: int = 16
) -> bool:
    return (
        tuple(t.shape) == shape
        and t.dtype == dtype
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % align == 0
    )


def _rows_apart(t: torch.Tensor, shape: tuple[int, int], dtype: torch.dtype) -> bool:
    step = t.stride(0) * t.element_size() if t.dim() == 2 else 0
    return (
        tuple(t.shape) == shape
        and t.dtype == dtype
        and t.is_cuda
        and t.stride(1) == 1
        and t.data_ptr() % 16 == step % 16 == 0
        and shape[1] * t.element_size() <= step < 1 << 16
    )


def gemm_mid_m(
    kind: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """x @ weight.T. kind: "bf16", or FP8 scales per "block", "channel" or "tensor"."""
    (m, k), n = x.shape, weight.shape[0]
    bf16, dtype = torch.bfloat16, torch.float8_e4m3fnuz
    if out is None:
        out = torch.empty(m, n, dtype=bf16, device=x.device)
    if kind == "bf16":
        dtype, scales = bf16, ()
        ok = x_scale is None and weight_scale is None
    else:
        scales = (x_scale, weight_scale)
        shapes = {
            "block": ((m, k // _BLOCK), (n // _BLOCK, k // _BLOCK)),
            "channel": ((m,), (n,)),
            "tensor": ((1,), (1,)),
        }.get(kind, ())
        ok = len(shapes) == 2 and all(
            s is not None and _plain(s, shape, torch.float32, 4)
            for s, shape in zip(scales, shapes)
        )
    if not (
        ok
        and gemm_mid_m_supports(kind, m, n, k)
        and _plain(x, (m, k), dtype)
        and _rows_apart(weight, (n, k), dtype)
        and _plain(out, (m, n), bf16)
        and all(t.device == x.device for t in (weight, out, *scales))
    ):
        raise ValueError(
            f"{_NAME}: unsupported {kind} call, x {tuple(x.shape)} {x.dtype}, "
            f"weight {tuple(weight.shape)} {weight.dtype}, or their layout"
        )
    kernel, dev, stride = _find(kind, m, n, k), x.device.index, weight.stride(0)
    ptrs = [t.data_ptr() for t in (x, *scales[:1], weight, *scales[1:], out)]
    args = (
        _Bf16Args(ptrs[1], ptrs[0], ptrs[2], m, n, stride)
        if kind == "bf16"
        else _Fp8Args(*ptrs, m, n, stride)
    )
    with device_guard(dev):
        launch_co(
            get_function(_CO, f"{_NAME}_{kind}_{n}x{k}_m{kernel.max_rows}", dev),
            (-(-n // kernel.cols), 1, 1),
            (kernel.items, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )
    return out
