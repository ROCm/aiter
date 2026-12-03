# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-side choice of the blockscale kernel variant for one launch.

The adapter plans every (M, N, K, B layout) it is called with and keeps one
compiled launcher per plan, so launches whose plans are equal share a kernel.
Planning is pure Python and needs no GPU. Large M runs the 256x256 tile; M <=
128 runs it with 32, 64 or 128 live rows. Grids that fill at most half the
256 CUs run narrow 256x128 tiles, and mid shapes that leave even those
under-filled run short 32, 64 or 128-row tiles of 128 columns.
"""

import functools
from dataclasses import dataclass

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_M,
    TILE_N,
)

NUM_CUS = 256
BLOCK_M = TILE_M // 2
BLOCK_N = TILE_N // 2


@dataclass(frozen=True)
class Plan:
    """The kernel variant of a launch."""

    tile_m: int = TILE_M  # C rows per workgroup
    tile_n: int = TILE_N  # C columns per workgroup
    # Tile rows that can hold output. Below TILE_M with tile_m == TILE_M, the
    # kernel launches only for M <= live_rows (one M tile) and skips the
    # padding rows' work; short tiles have tile_m == live_rows.
    live_rows: int = TILE_M


FULL_TILE = Plan()
LIVE_ROWS = (32, 64, 128)


def _ceildiv(a: int, b: int) -> int:
    return -(-a // b)


def _narrow(M: int, N: int) -> bool:
    """256x128 tiles (half-N body) when 256x256 tiles fill at most half the
    CUs and the 256x128 grid still fits one round."""
    grid = _ceildiv(M, TILE_M) * _ceildiv(N, TILE_N)
    return (
        M > 64
        and N > BLOCK_N
        and _ceildiv(M, TILE_M) * _ceildiv(N, BLOCK_N) <= NUM_CUS
        and grid * 2 <= NUM_CUS
    )


def _short_rows(M: int, N: int) -> int:
    """Rows of the short tiles (128 columns) for mid shapes that narrow tiles
    leave under-filled: M > 128 and the 128x128 grid fits one round. The
    shortest tile whose grid fits one round, else 128; 0 for none."""
    if not (
        M > BLOCK_M
        and _narrow(M, N)
        and _ceildiv(M, BLOCK_M) * _ceildiv(N, BLOCK_N) <= NUM_CUS
    ):
        return 0
    return next(
        (
            rows
            for rows in (BLOCK_M // 4, BLOCK_M // 2)
            if _ceildiv(M, rows) * _ceildiv(N, BLOCK_N) <= NUM_CUS
        ),
        BLOCK_M,
    )


@functools.lru_cache(maxsize=8192)
def plan_gemm(M: int, N: int, K: int, preshuffle_b: bool) -> Plan:
    """The plan of one launch; memoised, as serving repeats a few M per shape."""
    short = _short_rows(M, N)
    if short:
        return Plan(tile_m=short, tile_n=BLOCK_N, live_rows=short)
    live = next((rows for rows in LIVE_ROWS if M <= rows), TILE_M)
    if _narrow(M, N):
        return Plan(tile_n=BLOCK_N, live_rows=live)
    return Plan(live_rows=live)
