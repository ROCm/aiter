# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-side choice of the blockscale kernel variant for one launch.

The adapter plans every (M, N, K, B layout) it is called with and keeps one
compiled launcher per plan, so launches whose plans are equal share a kernel.
Planning is pure Python and needs no GPU. Every M runs the 256x256 tile; M <=
128 runs it with 32, 64 or 128 live rows.
"""

import functools
from dataclasses import dataclass

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_M,
    TILE_N,
)


@dataclass(frozen=True)
class Plan:
    """The kernel variant of a launch."""

    tile_m: int = TILE_M  # C rows per workgroup
    tile_n: int = TILE_N  # C columns per workgroup
    # Tile rows that can hold output. Below TILE_M the kernel launches only for
    # M <= live_rows (one M tile) and skips the padding rows' work.
    live_rows: int = TILE_M


FULL_TILE = Plan()
LIVE_ROWS = (32, 64, 128)


@functools.lru_cache(maxsize=8192)
def plan_gemm(M: int, N: int, K: int, preshuffle_b: bool) -> Plan:
    """The plan of one launch; memoised, as serving repeats a few M per shape."""
    live = next((rows for rows in LIVE_ROWS if M <= rows), TILE_M)
    return Plan(live_rows=live)
