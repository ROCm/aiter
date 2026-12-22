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
def _plan(m: int, n: int, k: int, triton: bool) -> _Plan | None:
    body = 512 if k % 512 == 0 else 384 if k % 384 == 0 else 0
    fits = {
        tile: _estimate_us(m, n, k, tile)
        for tile in _TILES
        if m >= tile.m and n >= tile.n and n % math.gcd(tile.n, 128) == 0
    }
    if m < 128 or not body or not fits or max(m * k, n * k, 2 * m * n) >= 1 << 32:
        return None
    tile = min(fits, key=fits.get)
    if triton:
        if not _triton_order_matches(m, n, k):
            return None
    elif fits[tile] > 0.8 * _estimate_us(m, n, k, _CK_FALLBACK):
        return None
    tiles_m = -(-m // tile.m)
    tiles = tiles_m * -(-n // tile.n)
    slots = _groups_per_die(tile)
    symbol = f"{_NAME}_{tile.m}x{tile.n}_k{body}{'' if k == body else 'n'}"
    return _Plan(
        symbol=symbol if triton else f"{symbol}_ftz",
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
) -> torch.Tensor | None:
    """XQ @ WQ^T with the bits of the default kernel, or None if not covered."""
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
    plan = _plan(m, n, k, triton)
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
        get_function(_CO, plan.symbol, dev.index),
        (plan.groups, 1, 1),
        (plan.threads, 1, 1),
        args,
        stream=current_raw_stream(dev.index),
    )
    return Y
