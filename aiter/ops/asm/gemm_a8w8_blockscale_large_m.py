# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import functools
import math
import os
from typing import NamedTuple

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import current_raw_stream, get_function, launch_co
from aiter.utility import dtypes

_NAME = "gemm_a8w8_blockscale_large_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_CO_V3 = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}_v3.co")
_CUS, _DIES = 304, 8


class _Tile(NamedTuple):
    m: int
    n: int
    waves: int
    round_us: float
    idle_us_per_k128: float
    full_us_per_k128: float


_TILES = (
    _Tile(256, 192, 4, 4.8, 2.5, 3.8),
    _Tile(192, 256, 4, 3.2, 2.5, 3.6),
    _Tile(128, 256, 4, 1.9, 2.2, 2.8),
    _Tile(128, 128, 4, 0.5, 1.4, 1.6),
    _Tile(64, 64, 1, 0.2, 0.9, 2.2),
)
_CK_FALLBACK = _Tile(16, 128, 4, 1.1, 0.37, 0.53)
_CALL_US = 10.0

_FASTER_THAN_TUNED = {
    "ck_v3": {
        (512, 4096): (13824,),
        (512, 7168): (10776, 13824),
        (1024, 4096): (5144, 7112),
        (1536, 7168): (1614, 1744, 1792, 1920, 2048, 3226),
        (3072, 6144): (1024,),
        (4096, 1536): (576, 640, 1536, 1792, 3072),
        (6144, 1536): (1024, 4096),
        (6144, 3072): (512,),
        (7168, 2048): (768, 832, 896, 1024),
        (7168, 2304): (307, 320, 644, 768, 896, 960, 1024),
        (8192, 1536): (576, 768, 896),
    },
    "flydsl": {
        (512, 7168): (18432,),
        (576, 7168): (9216,),
        (1024, 4096): (9864, 10776, 12288, 13824),
        (1536, 4096): (16384,),
        (1536, 7168): (4608, 5144, 5430, 6144, 12926, 13824, 14784, 15360, 16384),
        (2560, 5120): (3904, 16384),
        (3072, 1536): (3072, 4096),
        (3072, 4096): (3264, 3648, 8192),
        (3072, 6144): (8192,),
        (3584, 512): (8192, 16384),
        (3584, 5120): (2752,),
        (4096, 512): (
            3072,
            4096,
            6144,
            8192,
            9216,
            10240,
            12288,
            16384,
            18432,
            24576,
            27648,
            32768,
        ),
        (4096, 1536): (2944, 3584, 5144, 5376, 6144, 7112, 9864, 10776),
        (4608, 4096): (2112, 8704),
        (4608, 7168): (2150,),
        (5120, 768): (2880, 13312, 16384),
        (5120, 1536): (1984, 8832, 16384),
        (5120, 12800): (4608,),
        (6144, 1536): (2048, 16384),
        (6144, 2048): (1600, 4736),
        (6144, 3072): (1536, 2048, 4096),
        (7168, 2048): (
            1152,
            1280,
            1408,
            1536,
            1744,
            1792,
            1920,
            2048,
            2944,
            3072,
            3584,
            4096,
            6144,
        ),
        (7168, 2304): (1075, 1152, 1536, 2816, 3072, 3456, 4096, 6144),
        (8192, 1536): (
            1152,
            1280,
            1408,
            1536,
            1744,
            1792,
            2420,
            2944,
            3072,
            3584,
            5144,
            5376,
            9864,
            12288,
        ),
    },
}


class _Plan(NamedTuple):
    symbol: str
    groups: int
    threads: int
    tiles_m: int
    tiles: int
    groups_per_die: int


class GemmA8W8BlockscaleLargeMArgs(ctypes.Structure):
    _fields_ = [
        ("xq", ctypes.c_void_p),
        ("x_scale", ctypes.c_void_p),
        ("wq", ctypes.c_void_p),
        ("w_scale", ctypes.c_void_p),
        ("y", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("w_stride", ctypes.c_uint32),
        ("tiles_m", ctypes.c_uint32),
        ("tiles_m_inv", ctypes.c_uint32),
        ("tiles", ctypes.c_uint32),
        ("groups_per_die", ctypes.c_uint32),
    ]


def _triton_order_matches(m: int, n: int, k: int) -> bool:
    from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

    config, _ = get_gemm_config("GEMM-A8W8_BLOCKSCALE", m, n, k)
    return (
        config.get("kpack") == 2
        and config.get("matrix_instr_nonkdim") == 16
        and config.get("NUM_KSPLIT", 1) == 1
    )


def _tuned_kind(row: dict) -> str | None:
    if row["libtype"] == "flydsl":
        return "flydsl"
    name = str(row.get("kernelName", ""))
    v3 = "_32x32_" in name and name.endswith("_v3") and not int(row.get("splitK", 0))
    return "ck_v3" if row["libtype"] == "ck" and v3 else None


def _groups_per_die(tile: _Tile) -> int:
    return _CUS // _DIES * 4 // tile.waves


def _estimate_us(m: int, n: int, k: int, tile: _Tile) -> float:
    left = -(-(-(-m // tile.m) * -(-n // tile.n)) // _DIES)
    slots = _groups_per_die(tile)
    us = _CALL_US
    while left > 0:
        full = tile.full_us_per_k128 * min(left / slots, 1)
        us += tile.round_us + k / 128 * max(tile.idle_us_per_k128, full)
        left -= slots
    return us


@functools.lru_cache(maxsize=1024)
def _plan(
    m: int, n: int, k: int, triton: bool, tuned: str | None = None
) -> _Plan | None:
    body = 512 if k % 512 == 0 else 384 if k % 384 == 0 else 0
    fits = {
        tile: _estimate_us(m, n, k, tile)
        for tile in _TILES
        if m >= tile.m and n >= tile.n and n % math.gcd(tile.n, 128) == 0
    }
    if m < 128 or not body or not fits or max(m * k, n * k, 2 * m * n) >= 1 << 32:
        return None
    tile = min(fits, key=fits.get)
    order = "" if triton else "_ftz"
    if tuned is not None:
        if m not in _FASTER_THAN_TUNED[tuned].get((n, k), ()):
            return None
        order = {"ck_v3": "_v3_ftz", "flydsl": ""}[tuned]
    elif triton:
        if not _triton_order_matches(m, n, k):
            return None
    elif fits[tile] > 0.8 * _estimate_us(m, n, k, _CK_FALLBACK):
        return None
    tiles_m = -(-m // tile.m)
    tiles = tiles_m * -(-n // tile.n)
    slots = _groups_per_die(tile)
    symbol = f"{_NAME}_{tile.m}x{tile.n}_k{body}{'' if k == body else 'n'}"
    return _Plan(
        symbol=symbol + order,
        groups=min(tiles, slots * _DIES),
        threads=64 * tile.waves,
        tiles_m=tiles_m,
        tiles=tiles,
        groups_per_die=slots,
    )


def gemm_a8w8_blockscale_large_m(
    XQ: torch.Tensor,
    WQ: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    triton: bool,
    tuned_row: dict | None = None,
) -> torch.Tensor | None:
    """XQ @ WQ^T with the bits of the kernel it replaces, or None if not covered."""
    tuned = None
    if tuned_row is not None and (tuned := _tuned_kind(tuned_row)) is None:
        return None
    flydsl_aot_dry_run = "COMPILE_ONLY" in os.environ
    if flydsl_aot_dry_run or get_gfx_runtime() != "gfx942" or get_cu_num() != _CUS:
        return None
    m, k = XQ.shape
    n, w_stride = WQ.shape[0], WQ.stride(0)
    dev = XQ.device
    if not (
        XQ.dtype == WQ.dtype == dtypes.fp8
        and x_scale.dtype == w_scale.dtype == dtypes.fp32
        and WQ.shape[1] == k
        and tuple(x_scale.shape) == (m, k // 128)
        and tuple(w_scale.shape) == (-(-n // 128), k // 128)
        and all(t.is_contiguous() for t in (XQ, x_scale, w_scale))
        and WQ.stride(1) == 1
        and w_stride >= k
        and n * w_stride < 1 << 32
        and dev.type == "cuda"
        and dev == WQ.device == x_scale.device == w_scale.device
        and dev.index == torch.cuda.current_device()
    ):
        return None
    plan = _plan(m, n, k, triton, tuned)
    if plan is None:
        return None
    Y = torch.empty(m, n, dtype=dtypes.bf16, device=dev)
    args = GemmA8W8BlockscaleLargeMArgs(
        XQ.data_ptr(),
        x_scale.data_ptr(),
        WQ.data_ptr(),
        w_scale.data_ptr(),
        Y.data_ptr(),
        m,
        n,
        k,
        w_stride,
        plan.tiles_m,
        (1 << 32) // plan.tiles_m + 1 if plan.tiles_m > 1 else 0,
        plan.tiles,
        plan.groups_per_die,
    )
    launch_co(
        get_function(_CO_V3 if tuned == "ck_v3" else _CO, plan.symbol, dev.index),
        (plan.groups, 1, 1),
        (plan.threads, 1, 1),
        args,
        stream=current_raw_stream(dev.index),
    )
    return Y
