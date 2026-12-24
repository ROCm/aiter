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

_NAME = "gemm_a16w16_large_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_THREADS = 256
_KERNELS = {
    (512, 5120): {
        36064: (0, 282, 141, 30460761, 282, 0),
    },
    (640, 6144): {
        24576: (1, 288, 12, 357913942, 288, 1073741824),
    },
    (1024, 5120): {
        18432: (2, 288, 16, 268435457, 288, 1073741824),
    },
    (1024, 7168): {
        18432: (2, 288, 16, 268435457, 288, 1073741824),
    },
    (1536, 7168): {
        12288: (2, 288, 24, 178956971, 288, 1073741824),
    },
    (2048, 512): {
        65536: (3, 296, 32, 134217729, 2048, 37),
    },
    (2880, 512): {
        16384: (4, 280, 52, 82595525, 832, 35),
        65536: (5, 296, 60, 71582789, 3840, 37),
    },
    (2880, 1024): {
        16384: (1, 280, 52, 82595525, 832, 35),
        49152: (1, 280, 52, 82595525, 2496, 35),
    },
    (2880, 2048): {
        6144: (6, 300, 60, 71582789, 300, 1073741824),
    },
    (3584, 512): {
        25600: (3, 280, 56, 76695845, 1400, 35),
        65536: (7, 304, 112, 38347923, 3584, 38),
    },
    (4096, 256): {
        16384: (3, 256, 64, 67108865, 1024, 32),
    },
    (4096, 512): {
        16384: (3, 256, 64, 67108865, 1024, 32),
    },
    (4480, 7168): {
        4096: (8, 288, 144, 29826162, 288, 1073741824),
    },
    (6144, 1536): {
        3072: (0, 288, 12, 357913942, 288, 0),
    },
    (6144, 2048): {
        3072: (9, 288, 12, 357913942, 288, 1073741824),
    },
    (6144, 3072): {
        3072: (9, 288, 12, 357913942, 288, 1073741824),
    },
    (6144, 6144): {
        3072: (0, 288, 12, 357913942, 288, 0),
    },
    (6144, 12288): {
        3072: (9, 288, 12, 357913942, 288, 1073741824),
    },
    (7168, 512): {
        16384: (3, 304, 112, 38347923, 1792, 38),
        25600: (3, 280, 112, 38347923, 2800, 35),
        65536: (3, 304, 112, 38347923, 7168, 38),
    },
    (8080, 7168): {
        2048: (8, 256, 256, 16777217, 256, 1073741824),
        2304: (0, 288, 9, 477218589, 288, 0),
        10776: (10, 304, 57, 75350304, 1824, 38),
    },
    (8192, 512): {
        16384: (3, 296, 128, 33554433, 2048, 37),
        65536: (3, 304, 128, 33554433, 8192, 38),
    },
    (9216, 6144): {
        2048: (0, 288, 8, 536870913, 288, 0),
    },
    (12288, 7168): {
        1536: (0, 288, 6, 715827883, 288, 0),
    },
    (16160, 7168): {
        1024: (0, 256, 4, 1073741825, 256, 0),
    },
    (16384, 512): {
        14080: (11, 296, 344, 12485371, 3784, 37),
        65536: (2, 304, 256, 16777217, 16384, 38),
    },
    (16768, 7168): {
        1024: (1, 300, 300, 14316558, 300, 1073741824),
    },
    (17408, 4096): {
        1024: (0, 272, 4, 1073741825, 272, 0),
    },
    (18432, 1536): {
        1024: (0, 288, 4, 1073741825, 288, 0),
        4096: (2, 1152, 288, 14913081, 1152, 1073741824),
    },
    (24576, 1536): {
        12288: (7, 288, 768, 5592406, 4608, 36),
        49152: (3, 304, 384, 11184811, 18432, 38),
    },
    (24576, 6144): {
        12288: (7, 288, 768, 5592406, 4608, 36),
        16384: (3, 6144, 384, 11184811, 6144, 1073741824),
    },
    (32768, 512): {
        46080: (3, 304, 512, 8388609, 23040, 38),
    },
    (36864, 7168): {
        1024: (0, 576, 4, 1073741825, 576, 0),
    },
}
_loaded = {}


class _Args(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("reserved0", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("p0", ctypes.c_uint32),
        ("p1", ctypes.c_uint32),
        ("blocks", ctypes.c_uint32),
        ("p2", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32),
        ("reserved2", ctypes.c_void_p),
    ]


def _launch(x: torch.Tensor, weight: torch.Tensor, entry: tuple) -> torch.Tensor:
    index, groups, p0, p1, blocks, p2 = entry
    m, (n, k), dev = x.shape[0], weight.shape, x.device.index
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    args = _Args(
        x.data_ptr(), weight.data_ptr(), y.data_ptr(), None, m, n, k, p0, p1, blocks, p2
    )
    with device_guard(dev):
        launch_co(
            get_function(_CO, f"{_NAME}_{index}", dev),
            (groups, 1, 1),
            (_THREADS, 1, 1),
            args,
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


def gemm_a16w16_large_m_load(weight: torch.Tensor) -> tuple[int, ...]:
    """Call at weight load. Returns the row counts whose output has the bits of F.linear."""
    shape = tuple(weight.shape)
    if not weight.is_cuda or weight.dtype != dtypes.bf16 or shape not in _KERNELS:
        return ()
    key = (weight.device.index, *shape)
    if key not in _loaded:
        table, found = _KERNELS[shape], {}
        if _full_gfx942(weight.device):
            x, w = _check_inputs(max(table), *shape, weight.device)
            for m, entry in table.items():
                want = F.linear(x[:m], w).view(torch.int16)
                if torch.equal(_launch(x[:m], w, entry).view(torch.int16), want):
                    found[m] = entry
        _loaded[key] = found
    return tuple(_loaded[key])


def gemm_a16w16_large_m_supports(x: torch.Tensor, weight: torch.Tensor) -> bool:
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


def gemm_a16w16_large_m(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not gemm_a16w16_large_m_supports(x, weight):
        raise RuntimeError(
            f"gemm_a16w16_large_m: unsupported x {tuple(x.shape)} {x.dtype}, "
            f"weight {tuple(weight.shape)} {weight.dtype}"
        )
    return _launch(x, weight, _loaded[x.device.index, *weight.shape][x.shape[0]])
