# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import ctypes
import os

import torch
import torch.nn.functional as F

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    get_gfx_from_device,
    launch_co,
)
from aiter.utility import dtypes

_CO = os.path.join(
    AITER_ASM_DIR, "gfx942", "gemm_a16w16_decode", "gemm_a16w16_decode.co"
)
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
_loaded = {}


class _Args(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p), ("w", ctypes.c_void_p), ("y", ctypes.c_void_p)]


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
    """Call at weight load. Returns the row counts whose output has the bits of F.linear."""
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
