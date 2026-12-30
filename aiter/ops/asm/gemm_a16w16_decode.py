# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a16w16_decode_load, called at weight load, returns the row counts with the bits of F.linear. gemm_a16w16_decode_wide is not bit-identical to it and reads weight as well as packed."""

import contextlib
import ctypes
import os
from typing import NamedTuple

import torch
import torch.nn.functional as F

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    _get_hip,
    current_raw_stream,
    device_guard,
    get_function,
    get_gfx_from_device,
    hip_check,
    launch_co,
)
from aiter.utility import dtypes

_CO = os.path.join(
    AITER_ASM_DIR, "gfx942", "gemm_a16w16_decode", "gemm_a16w16_decode.co"
)
_CO_PACKED = os.path.join(os.path.dirname(_CO), "gemm_a16w16_decode_packed.co")
_GROUPS = 256
_KERNELS = {
    (6144, 3072): {
        8: (128, 128, 192),
        16: (128, 128, 192),
        24: (192, 128, 128),
        32: (128, 128, 192),
        40: (128, 128, 192),
    },
    (3072, 6144): {
        8: (128, 128),
        16: (128, 128),
        24: (128, 128),
        32: (128, 128),
        40: (128, 128),
        48: (128, 128),
    },
}


class _Kernel(NamedTuple):
    groups: int
    items: int
    packed_bytes: int
    max_rows: int


_PACKED = {
    (1280, 6144): _Kernel(80, 192, 8110080, 4),
    (2304, 6144): _Kernel(144, 512, 14745600, 8),
    (4608, 6144): _Kernel(288, 64, 29196288, 16),
    (6144, 1024): _Kernel(384, 64, 6488064, 16),
    (6144, 2048): _Kernel(192, 128, 12976128, 16),
    (6144, 4096): _Kernel(192, 192, 26836992, 16),
    (6144, 8192): _Kernel(192, 192, 53673984, 16),
    (9216, 6144): _Kernel(576, 64, 58392576, 16),
}


class _Wide(NamedTuple):
    first_row: int
    last_row: int
    groups: int
    items: int
    scratch_bytes: int


_WIDE = {
    (6144, 8192): (_Wide(49, 64, 288, 512, 4721664),),
    (9216, 6144): (
        _Wide(49, 64, 288, 256, 9439488),
        _Wide(193, 256, 288, 256, 0),
    ),
}
_loaded = {}
_packed_rows = {}


class _Args(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p), ("w", ctypes.c_void_p), ("y", ctypes.c_void_p)]


class _PackArgs(ctypes.Structure):
    _fields_ = [
        ("w", ctypes.c_void_p),
        ("packed", ctypes.c_void_p),
        ("inexact", ctypes.c_void_p),
    ]


class _PackedArgs(ctypes.Structure):
    _fields_ = [
        ("packed", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("ldx", ctypes.c_uint32),
        ("ldy", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
    ]


class _WideArgs(ctypes.Structure):
    _fields_ = [
        ("packed", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("ldx", ctypes.c_uint32),
        ("ldy", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _WideWeightArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("m", ctypes.c_int),
        ("scratch", ctypes.c_void_p),
    ]


def _launch(x: torch.Tensor, weight: torch.Tensor, index: int) -> torch.Tensor:
    m, (n, k), dev = x.shape[0], weight.shape, x.device.index
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    with device_guard(dev):
        launch_co(
            get_function(_CO, f"gemm_a16w16_decode_{n}x{k}_m{m}_{index}", dev),
            (_GROUPS, 1, 1),
            (_KERNELS[n, k][m][index], 1, 1),
            _Args(x.data_ptr(), weight.data_ptr(), y.data_ptr()),
            stream=current_raw_stream(dev),
        )
    return y


def _check_inputs(m: int, n: int, k: int, device: torch.device):
    g = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(m, k, device=device, generator=g)
    w = torch.randn(n, k, device=device, generator=g)
    p = torch.randperm(k, device=device, generator=g)
    rest, a, b = p[: k // 8], p[k // 8 :: 2], p[k // 8 + 1 :: 2]
    x[:, b], w[:, b] = -x[:, a], w[:, a]
    x[:, rest] *= 2.0**-8
    return x.to(dtypes.bf16), w.to(dtypes.bf16)


def _full_gfx942(device: torch.device) -> bool:
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    return get_gfx_from_device(device) == "gfx942" and cus == 304


def gemm_a16w16_decode_load(weight: torch.Tensor) -> tuple[int, ...]:
    shape = tuple(weight.shape)
    if not weight.is_cuda or weight.dtype != dtypes.bf16 or shape not in _KERNELS:
        return ()
    key = (weight.device.index, *shape)
    if key not in _loaded:
        table, found = _KERNELS[shape], {}
        if _full_gfx942(weight.device):
            x, w = _check_inputs(max(table), *shape, weight.device)
            for m, kernels in table.items():
                want = F.linear(x[:m], w).view(torch.int16)
                for i in range(len(kernels)):
                    if torch.equal(_launch(x[:m], w, i).view(torch.int16), want):
                        found[m] = i
                        break
        _loaded[key] = found
    return tuple(_loaded[key])


def gemm_a16w16_decode_supports(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dim() == weight.dim() == 2
        and x.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
        and x.shape[0] in _loaded.get((x.device.index, *weight.shape), ())
        and all(
            t.dtype == dtypes.bf16 and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (x, weight)
        )
    )


def gemm_a16w16_decode(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not gemm_a16w16_decode_supports(x, weight):
        raise RuntimeError(
            f"gemm_a16w16_decode: unsupported x {tuple(x.shape)} {x.dtype}, "
            f"weight {tuple(weight.shape)} {weight.dtype}"
        )
    index = _loaded[(x.device.index, *weight.shape)][x.shape[0]]
    return _launch(x, weight, index)


_STREAM_CAPTURE_MODE_RELAXED = 2


@contextlib.contextmanager
def _outside_capture(device: torch.device):
    set_mode = _get_hip().hipThreadExchangeStreamCaptureMode
    mode = ctypes.c_int(_STREAM_CAPTURE_MODE_RELAXED)
    hip_check(set_mode(ctypes.byref(mode)), "hipThreadExchangeStreamCaptureMode")
    try:
        with torch.cuda.stream(torch.cuda.Stream(device)):
            yield
    finally:
        set_mode(ctypes.byref(mode))


def _pack(weight: torch.Tensor) -> torch.Tensor | None:
    (n, k), dev = weight.shape, weight.device.index
    packed = torch.zeros(
        _PACKED[n, k].packed_bytes, dtype=torch.uint8, device=weight.device
    )
    inexact = torch.zeros(1, dtype=torch.int32, device=weight.device)
    with device_guard(dev):
        launch_co(
            get_function(_CO_PACKED, f"gemm_a16w16_decode_pack_{n}x{k}", dev),
            (-(-n * k // 32768), 1, 1),
            (256, 1, 1),
            _PackArgs(weight.data_ptr(), packed.data_ptr(), inexact.data_ptr()),
            stream=current_raw_stream(dev),
        )
    return packed if inexact.item() == 0 else None


def _launch_packed(
    x: torch.Tensor, packed: torch.Tensor, n: int, fill: float | None = None
) -> torch.Tensor:
    (m, k), dev = x.shape, x.device.index
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if fill is not None:
        y.fill_(fill)
    groups, items = _PACKED[n, k][:2]
    with device_guard(dev):
        launch_co(
            get_function(_CO_PACKED, f"gemm_a16w16_decode_packed_{n}x{k}", dev),
            (groups, 1, 1),
            (items, 1, 1),
            _PackedArgs(packed.data_ptr(), x.data_ptr(), y.data_ptr(), m, k, n, m),
            stream=current_raw_stream(dev),
        )
    return y


def gemm_a16w16_decode_pack_load(weight: torch.Tensor) -> tuple[int, ...]:
    shape = tuple(weight.shape)
    if (
        shape not in _PACKED
        or not weight.is_cuda
        or weight.dtype != dtypes.bf16
        or not weight.is_contiguous()
        or not _full_gfx942(weight.device)
    ):
        return ()
    key = (weight.device.index, *shape)
    if key not in _packed_rows:
        if torch.cuda.is_current_stream_capturing():
            return ()
        x, w = _check_inputs(_PACKED[shape].max_rows, *shape, weight.device)
        w = w.to(dtypes.fp8).to(dtypes.bf16)
        packed = _pack(w)
        _packed_rows[key] = tuple(
            m
            for m in range(1, _PACKED[shape].max_rows + 1)
            if packed is not None
            and torch.equal(
                _launch_packed(x[:m], packed, shape[0], float("nan")).view(torch.int16),
                F.linear(x[:m], w).view(torch.int16),
            )
        )
    return _packed_rows[key]


def gemm_a16w16_decode_pack(weight: torch.Tensor) -> torch.Tensor | None:
    if not gemm_a16w16_decode_pack_load(weight):
        return None
    if torch.cuda.is_current_stream_capturing():
        with _outside_capture(weight.device):
            return _pack(weight)
    return _pack(weight)


def gemm_a16w16_decode_packed_supports(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor
) -> bool:
    return (
        x.dim() == weight.dim() == 2
        and x.is_cuda
        and x.device == weight.device == packed.device
        and x.shape[1] == weight.shape[1]
        and x.dtype == weight.dtype == dtypes.bf16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.shape[0] in _packed_rows.get((x.device.index, *weight.shape), ())
        and packed.dtype == torch.uint8
        and packed.numel() == _PACKED[tuple(weight.shape)].packed_bytes
        and packed.is_contiguous()
    )


def gemm_a16w16_decode_packed(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor
) -> torch.Tensor:
    if not gemm_a16w16_decode_packed_supports(x, weight, packed):
        raise RuntimeError(
            f"gemm_a16w16_decode_packed: unsupported x {tuple(x.shape)} {x.dtype}, "
            f"weight {tuple(weight.shape)} {weight.dtype}"
        )
    return _launch_packed(x, packed, weight.shape[0])


def _wide_kernel(m: int, shape: tuple[int, int]) -> _Wide | None:
    return next(
        (k for k in _WIDE.get(shape, ()) if k.first_row <= m <= k.last_row), None
    )


def gemm_a16w16_decode_wide_supports(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor
) -> bool:
    shape = tuple(weight.shape)
    return (
        x.dim() == weight.dim() == 2
        and x.is_cuda
        and x.device == weight.device == packed.device
        and x.shape[1] == weight.shape[1]
        and x.dtype == weight.dtype == dtypes.bf16
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (x, weight))
        and _wide_kernel(x.shape[0], shape) is not None
        and _full_gfx942(x.device)
        and packed.dtype == torch.uint8
        and packed.numel() == _PACKED[shape].packed_bytes
        and packed.is_contiguous()
    )


def gemm_a16w16_decode_wide(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor
) -> torch.Tensor:
    if not gemm_a16w16_decode_wide_supports(x, weight, packed):
        raise RuntimeError(
            f"gemm_a16w16_decode_wide: unsupported x {tuple(x.shape)} {x.dtype}, "
            f"weight {tuple(weight.shape)} {weight.dtype}"
        )
    (m, k), n, dev = x.shape, weight.shape[0], x.device.index
    kernel = _wide_kernel(m, (n, k))
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    scratch = torch.empty(kernel.scratch_bytes, dtype=torch.uint8, device=x.device)
    if n == 6144:
        args = _WideWeightArgs(
            x.data_ptr(), weight.data_ptr(), y.data_ptr(), m, scratch.data_ptr()
        )
    else:
        args = _WideArgs(
            packed.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            scratch.data_ptr(),
            *(m, k, n, 0),
        )
    co = f"gemm_a16w16_decode_wide_{n}x{k}.co"
    with device_guard(dev):
        launch_co(
            get_function(
                os.path.join(os.path.dirname(_CO), co),
                f"gemm_a16w16_decode_wide_{n}x{k}_m{kernel.last_row}",
                dev,
            ),
            (kernel.groups, 1, 1),
            (kernel.items, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )
    return y
