# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import functools
import os
from typing import NamedTuple

import torch

from aiter.jit.core import AITER_ASM_DIR, AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)
from aiter.utility import dtypes

_NAME = "gemm_a16w8_blockscale_large_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_CUS, _DIES, _HEADER = 304, 8, 8192


class _Kernel(NamedTuple):
    m: int
    n: int
    k_step: int
    alt: bool = False


class _Plan(NamedTuple):
    symbol: str
    groups: int
    tiles_n: int
    tiles: int
    info: int
    band: int


_KERNELS = {
    "64x128r": _Kernel(64, 128, 1024, True),
    "128x128": _Kernel(128, 128, 512),
    "128x192": _Kernel(128, 192, 512),
    "128x192p": _Kernel(128, 192, 512),
    "256x192p": _Kernel(256, 192, 512),
}

_SHAPES = {
    (512, 4096): {
        3072: ("64x128r", 0, "ck_v3"),
    },
    (512, 7168): {
        3072: ("64x128r", 0, "ck_v3"),
    },
    (1024, 4096): {
        1536: ("64x128r", 0, "ck_v3"),
        2048: ("64x128r", 0, "ck_v3"),
        3072: ("128x128", 0, "ck_v3"),
        4096: ("128x128", 0, "ck_v3"),
    },
    (1536, 4096): {
        768: ("64x128r", 1, "ck_v3"),
        1024: ("64x128r", 1, "ck_v3"),
        1536: ("128x128", 0, "ck_v3"),
        2048: ("128x128", 0, "ck_v3"),
        3072: ("128x128", 0, "ck_v3"),
        4096: ("128x192p", 0, "ck_v3"),
    },
    (1536, 7168): {
        1024: ("64x128r", 1, "ck_v3"),
        1744: ("128x128", 0, "ck_v3"),
        1792: ("128x128", 0, "ck_v3"),
        2048: ("128x128", 0, "ck_v3"),
        3072: ("128x128", 0, "ck_v3"),
    },
    (2560, 5120): {
        512: ("64x128r", 2, "ck_v3"),
        768: ("64x128r", 1, "ck_v3"),
        1024: ("128x128", 0, "ck_v3"),
        1536: ("128x128", 0, "ck_v3"),
        2048: ("128x192p", 0, "ck_v3"),
    },
    (3072, 1536): {
        512: ("128x128", 0, "ck_v3"),
        768: ("128x128", 1, "ck_v3"),
        1024: ("128x128", 0, "ck_v3"),
        1536: ("128x128", 1, "ck_v3"),
        2048: ("128x192", 0, "ck_v3"),
        3072: ("128x128", 1, "flydsl"),
        4096: ("256x192p", 0, "flydsl"),
    },
    (3072, 4096): {
        1024: ("128x128", 0, "ck_v3"),
        1536: ("128x128", 0, "ck_v3"),
        2048: ("128x192", 0, "ck_v3"),
    },
    (3072, 6144): {
        1024: ("128x128", 0, "ck_v3"),
        1536: ("128x128", 1, "ck_v3"),
        2048: ("128x192", 0, "ck_v3"),
    },
    (3584, 5120): {
        512: ("64x128r", 2, "ck_v3"),
        768: ("128x128", 0, "ck_v3"),
        1024: ("128x128", 0, "ck_v3"),
        1536: ("128x192", 1, "ck_v3"),
    },
    (4096, 1536): {
        576: ("128x128", 1, "ck_v3"),
        640: ("128x128", 0, "ck_v3"),
        768: ("128x128", 1, "ck_v3"),
        896: ("128x128", 1, "ck_v3"),
        1536: ("128x192", 1, "ck_v3"),
        1792: ("128x128", 1, "ck_v3"),
        2048: ("128x128", 0, "ck_v3"),
        3072: ("256x192p", 0, "ck_v3"),
        4096: ("128x192", 0, "flydsl"),
    },
    (4608, 4096): {
        1536: ("128x192p", 1, "ck_v3"),
    },
    (4608, 7168): {
        512: ("128x128", 0, "ck_v3"),
        1536: ("128x192p", 1, "ck_v3"),
    },
    (5120, 1536): {
        512: ("128x128", 0, "ck_v3"),
        768: ("128x128", 2, "ck_v3"),
        1024: ("128x192", 0, "ck_v3"),
        1536: ("128x128", 1, "ck_v3"),
        1984: ("256x192p", 0, "flydsl"),
        4096: ("128x192p", 0, "ck_v3"),
    },
    (5120, 12800): {
        512: ("128x128", 1, "ck_v3"),
        768: ("128x128", 1, "ck_v3"),
        1024: ("128x192", 1, "ck_v3"),
    },
    (6144, 1536): {
        768: ("128x128", 2, "ck_v3"),
        1024: ("128x192", 1, "ck_v3"),
        1536: ("128x128", 1, "ck_v3"),
        2048: ("256x192p", 1, "flydsl"),
    },
    (6144, 2048): {
        768: ("128x128", 2, "ck_v3"),
        1024: ("128x192", 1, "ck_v3"),
        1536: ("128x128", 1, "ck_v3"),
        1600: ("256x192p", 1, "flydsl"),
    },
    (6144, 3072): {
        512: ("128x128", 1, "ck_v3"),
        768: ("128x128", 1, "ck_v3"),
        1024: ("128x192p", 1, "ck_v3"),
    },
    (7168, 2048): {
        512: ("128x128", 1, "ck_v3"),
        768: ("128x192", 2, "ck_v3"),
        832: ("128x192", 2, "ck_v3"),
        896: ("128x192", 2, "ck_v3"),
        1024: ("128x128", 0, "ck_v3"),
        1152: ("128x128", 0, "flydsl"),
        1280: ("128x128", 1, "flydsl"),
        1536: ("128x192p", 1, "flydsl"),
    },
    (8192, 1536): {
        512: ("128x128", 2, "ck_v3"),
        576: ("128x192", 3, "ck_v3"),
        768: ("128x192", 2, "ck_v3"),
        896: ("128x128", 2, "ck_v3"),
        1024: ("128x128", 2, "ck_v3"),
        1152: ("128x128", 2, "flydsl"),
        1280: ("128x192", 1, "flydsl"),
        1408: ("256x192p", 2, "flydsl"),
        2048: ("128x128", 1, "flydsl"),
        4096: ("256x192p", 0, "flydsl"),
    },
}


class GemmA16W8BlockscaleLargeMArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("weight", ctypes.c_void_p),
        ("weight_scale", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("weight_stride", ctypes.c_uint32),
        ("tiles_n", ctypes.c_uint32),
        ("tiles_n_inv", ctypes.c_uint32),
        ("tiles", ctypes.c_uint32),
        ("info", ctypes.c_uint32),
        ("band_inv", ctypes.c_uint32),
        ("band", ctypes.c_uint32),
        ("split", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


def _bits_of(m: int, n: int, k: int) -> str | None:
    from aiter.ops.gemm_op_a8w8 import get_CKGEMM_config

    path = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE
    row = get_CKGEMM_config(m, n, k, path) or {}
    name = str(row.get("kernelName", ""))
    if row.get("libtype") == "flydsl":
        return "flydsl"
    v3 = "_32x32_" in name and name.endswith("_v3") and not int(row.get("splitK", 0))
    return "ck_v3" if row.get("libtype") == "ck" and v3 else None


@functools.lru_cache(maxsize=1024)
def _plan(m: int, n: int, name: str, split: int, bits: str) -> _Plan:
    kernel, cus = _KERNELS[name], _CUS // _DIES
    tiles_m, tiles_n = -(-m // kernel.m), -(-(-(-n // kernel.n)) // (1 << split))
    dies_m = _DIES >> split
    tiles = -(-tiles_m * tiles_n // dies_m)
    c = 0
    if kernel.alt:
        left = cus - min(tiles, cus - 3)
        c = min(left - 2, (n >> split) // 88)
        a = min(16, left - c)
    else:
        a = max(1, cus - tiles)
    b = cus - a - c
    groups = a + min(tiles, b) + c
    band = -(-tiles_m // dies_m)
    return _Plan(
        symbol=f"{_NAME}_{name}_{bits}" + ("_ftz" if bits == "ck_v3" else ""),
        groups=groups,
        tiles_n=tiles_n,
        tiles=tiles_m * tiles_n,
        info=b | a << 8 | groups << 16 | 1 << 24,
        band=band,
    )


def _run(x, weight, weight_scale, name, split, bits):
    (m, k), n, dev = x.shape, weight.shape[0], x.device
    plan = _plan(m, n, name, split, bits)
    y = torch.empty((m, n), dtype=x.dtype, device=dev)
    size = _HEADER + m * k + m * k // 32
    scratch = torch.empty(size, dtype=torch.uint8, device=dev)
    args = GemmA16W8BlockscaleLargeMArgs(
        x=x.data_ptr(),
        scratch=scratch.data_ptr(),
        weight=weight.data_ptr(),
        weight_scale=weight_scale.data_ptr(),
        y=y.data_ptr(),
        m=m,
        n=n,
        k=k,
        weight_stride=weight.stride(0),
        tiles_n=plan.tiles_n,
        tiles_n_inv=(1 << 32) // plan.tiles_n + 1 if plan.tiles_n > 1 else 0,
        tiles=plan.tiles,
        info=plan.info,
        band_inv=-(-65536 // plan.band),
        band=plan.band | (255 << 8 if _KERNELS[name].alt else 0),
        split=split,
    )
    with device_guard(dev.index):
        launch_co(
            get_function(_CO, plan.symbol, dev.index),
            (_DIES * plan.groups, 1, 1),
            (256, 1, 1),
            args,
            stream=current_raw_stream(dev.index),
        )
    return y


def gemm_a16w8_blockscale_large_m(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor | None:
    """Same bits as get_hip_quant + gemm_a8w8_blockscale, or None if not covered."""
    if x.dim() != 2 or weight.dim() != 2:
        return None
    (m, k), n = x.shape, weight.shape[0]
    pick = _SHAPES.get((n, k), {}).get(m)
    if pick is None or get_gfx_runtime() != "gfx942" or get_cu_num() != _CUS:
        return None
    if not (
        weight.shape[1] == k
        and x.dtype == dtypes.bf16
        and weight.dtype == dtypes.fp8
        and weight_scale.dtype == dtypes.fp32
        and tuple(weight_scale.shape) == (-(-n // 128), k // 128)
        and x.is_contiguous()
        and weight_scale.is_contiguous()
        and weight.stride(1) == 1
        and weight.stride(0) >= k
        and n * weight.stride(0) < 1 << 32
        and x.is_cuda
        and x.device == weight.device == weight_scale.device
    ):
        return None
    bits = _bits_of(m, n, k)
    if bits != pick[2]:
        return None
    return _run(x, weight, weight_scale, *pick)
