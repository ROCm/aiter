# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import functools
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

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "gemm_w8a16")
_SPLIT_MAX_ROWS = 256
_MID = {
    "ls8_m2": (32, 16),
    "c22p5": (32, 32),
    "c24p3": (32, 64),
    "c42p2": (64, 32),
    "c42p4": (64, 32),
    "c44p2": (64, 64),
}
_TILES = {
    "n64L2": (64, 128, 0),
    "n128L2": (128, 64, 0),
    "n128L4h": (128, 64, 0),
    "m128x128": (128, 128, 0),
    "m128x256": (128, 256, 0),
    "m256x256qh2": (256, 256, 2),
}
_KERNELS = {
    (4608, 5120): (
        (1, 16, 4, 256, 4, ""),
        (17, 32, 4, 256, 1, ""),
        (33, 39, 4, 256, 1, "ls8_m2"),
        (40, 78, 4, 256, 1, "c22p5"),
        (79, 156, 4, 256, 1, "c42p2"),
        (157, 192, 4, 256, 1, "c44p2"),
        (193, 256, 2, 128, 1, "n128L2"),
        (257, 288, 4, 128, 1, ""),
        (289, 384, 2, 128, 1, "n128L2"),
        (433, 448, 2, 128, 1, "n128L2"),
        (449, 480, 1, 256, 1, "m128x128"),
        (481, 512, 2, 128, 1, "n128L2"),
        (513, 576, 1, 256, 1, "m128x128"),
        (577, 768, 2, 128, 1, "n128L2"),
        (897, 1024, 1, 256, 1, "m128x128"),
        (3853, 4096, 1, 256, 1, "m256x256qh2"),
    ),
    (5120, 2304): (
        (1, 16, 4, 256, 3, ""),
        (17, 24, 4, 256, 1, ""),
        (25, 39, 4, 256, 1, "c22p5"),
        (40, 48, 4, 256, 1, "c24p3"),
        (49, 64, 2, 256, 1, "c42p4"),
        (65, 110, 4, 256, 1, "c24p3"),
        (111, 144, 4, 256, 1, "c44p2"),
        (145, 221, 2, 128, 1, "n128L2"),
        (222, 443, 2, 128, 1, "n64L2"),
        (444, 464, 2, 128, 1, "n128L2"),
        (465, 480, 1, 256, 1, "m128x256"),
        (481, 544, 2, 128, 1, "n128L2"),
        (545, 672, 1, 256, 1, "m128x256"),
        (673, 768, 4, 128, 1, "n128L4h"),
        (769, 896, 1, 256, 1, "m128x256"),
        (897, 960, 2, 128, 1, "n128L2"),
        (961, 1024, 1, 256, 1, "m128x256"),
    ),
}


def gemm_w8a16_supports(n: int, k: int) -> bool:
    return (n, k) in _KERNELS and get_gfx_runtime() == "gfx942" and get_cu_num() == 304


def _struct(pointers: str, ints: str):
    fields = [(f, ctypes.c_void_p) for f in pointers.split()]
    fields += [(f, ctypes.c_uint32) for f in ints.split()]
    return type("_Args", (ctypes.Structure,), {"_fields_": fields})


_Rows = _struct("x w s y", "m n k lanes unroll segments")
_Expand = _struct("w s y", "blocks")


class _Tiles(ctypes.Structure):
    _fields_ = [
        *((f, ctypes.c_void_p) for f in ("x", "w", "y", "unused")),
        *((f, ctypes.c_uint32) for f in ("m", "n", "k", "per", "magic", "count")),
        *((f, ctypes.c_uint32) for f in ("segment", "pad")),
        ("s", ctypes.c_void_p),
    ]


def _launch(co: str, name: str, groups: int, args, dev: int):
    func = get_function(os.path.join(_DIR, f"gemm_w8a16_{co}.co"), name, dev)
    stream = current_raw_stream(dev)
    launch_co(func, (groups, 1, 1), (256, 1, 1), args, stream=stream)


@functools.cache
def _pick(m: int, n: int, k: int):
    for first, last, *kernel in _KERNELS[n, k]:
        if first <= m <= last:
            return kernel
    return None


def _gemm(kernel, m: int, n: int, k: int, x: int, w: int, s: int, y: int, dev: int):
    lanes, unroll, segments, name = kernel
    halves = 1
    if m <= _SPLIT_MAX_ROWS and (m, n) != (1, 4608):
        halves = 2
    cols = n // halves
    for c in range(0, n, cols):
        ptrs = (x, w + c * k, s + c * (k // 32), y + 2 * c)
        if name in _TILES:
            bm, bn, shift = _TILES[name]
            a, b = -(-m // bm), -(-cols // bn)
            count = a * b
            per = b << shift if shift else a
            magic = 0 if per == 1 else (1 << 32) // per + 1
            dims = (m, n, k, per, magic, count, k // 256 // segments, 0)
            args = _Tiles(ptrs[0], ptrs[1], ptrs[3], None, *dims, ptrs[2])
            _launch("tiles", f"gemm_w8a16_{name}", count, args, dev)
            continue
        args = _Rows(*ptrs, m, n, k, lanes, unroll, segments)
        if name:
            bm, bn = _MID[name]
            _launch("mid", f"gemm_w8a16_{name}", -(-m // bm) * (cols // bn), args, dev)
        else:
            b = 1 if m <= 16 else 2 if m <= 32 else 4
            groups = -(-m // (16 * b)) * (cols // 16)
            _launch("few", f"gemm_w8a16_few_{b}", groups, args, dev)


def gemm_w8a16(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """`F.linear` of BF16 `x` on MXFP8 `w` without NaN; scales are 16 to 134, shared by 32 rows."""
    m, (n, k) = x.shape[0], w.shape
    ok = gemm_w8a16_supports(n, k) and x.shape == (m, k) and m > 0
    ok = ok and x.dtype == torch.bfloat16 and w_scale.shape == (n, k // 32)
    ok = ok and w.dtype in (torch.uint8, torch.float8_e4m3fn)
    ok = ok and w_scale.dtype == torch.uint8
    ok = ok and x.is_cuda and x.device == w.device == w_scale.device
    for t in (x, w, w_scale):
        ok = ok and t.is_contiguous() and t.data_ptr() % 4 == 0
    if not ok:
        raise ValueError("gemm_w8a16: operand shape, dtype or layout not supported")
    dev = x.device.index
    kernel = _pick(m, n, k)
    with device_guard(dev):
        if kernel is None:
            wide = torch.empty((n, k), dtype=torch.bfloat16, device=x.device)
            blocks = n * k // 32
            ptrs = (t.data_ptr() for t in (w, w_scale, wide))
            args = _Expand(*ptrs, blocks)
            _launch("expand", "mxfp8_to_bf16", -(-blocks // 256), args, dev)
            return torch.nn.functional.linear(x, wide)
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        ptrs = (t.data_ptr() for t in (x, w, w_scale, out))
        _gemm(kernel, m, n, k, *ptrs, dev)
    return out
