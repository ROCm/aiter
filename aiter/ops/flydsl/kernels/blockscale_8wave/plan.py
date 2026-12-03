# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-side choice of the blockscale kernel variant for one launch.

The adapter plans every (M, N, K, B layout) it is called with and keeps one
compiled launcher per plan, so launches whose plans are equal share a kernel.
Planning is pure Python and needs no GPU. Large M runs the 256x256 tile; M <=
128 runs it with 32, 64 or 128 live rows. Grids that fill at most half the
256 CUs run narrow 256x128 tiles, and mid shapes that leave even those
under-filled run short 32, 64 or 128-row tiles of 128 columns. A long-K
full-tile grid whose last round is partial runs that round in 256x128 tiles
(a mixed grid). Grids of 256-row tiles under half a round at M <= 256 split
K across up to 8 WGs a tile (split-K).
"""

import functools
from dataclasses import dataclass

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_K,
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
    # Mixed grid (full tiles only): (r1, mt), 256x256 tiles over M tiles
    # [0, r1), then 256x128 tiles over M tiles [r1, mt). Compiled per M-tile
    # count, so the grid and its two id ranges are constants.
    mixed: tuple[int, int] | None = None
    # Split-K degree (256-row tiles only): each tile's K pairs are dealt to
    # this many WGs, whose fp32 partials the last arrival folds in order.
    splits: int = 1


FULL_TILE = Plan()
LIVE_ROWS = (32, 64, 128)
MAX_SPLITS = 8
# One ticket word per 128-byte line, NUM_CUS tiles a half; the kernel counts on
# one half and zeroes the other, and the host alternates them per launch.
TICKET_STRIDE = 32
TICKET_HALF = NUM_CUS * TICKET_STRIDE


def _ceildiv(a: int, b: int) -> int:
    return -(-a // b)


def split_ws_groups(plan: Plan, N: int) -> list[int]:
    """The (quadrant, row repeat, n0) groups of 512 lanes x 16 bytes a split
    publishes: the live ones only, so a tile's partials are one dense run."""
    quadrants = (0, 2) if plan.tile_n == BLOCK_N or N <= BLOCK_N else (0, 1, 2, 3)
    return [
        (q * 4 + m) * 2 + n0
        for q in quadrants
        for m in range(4)
        if q // 2 * BLOCK_M + m * 32 < plan.live_rows
        for n0 in range(2)
    ]


def split_ws_bytes(plan: Plan, M: int, N: int) -> int:
    """fp32 partial workspace of a split-K launch (0 without split-K)."""
    if plan.splits == 1:
        return 0
    tiles = _ceildiv(M, plan.tile_m) * _ceildiv(N, plan.tile_n)
    return tiles * plan.splits * len(split_ws_groups(plan, N)) * 512 * 16


def _split_degree(grid: int, M: int, N: int, K: int, s_max: int, budget: float):
    """The most splits (powers of two up to s_max) with the split grid within
    one round of CUs, a K pair a split, and every split's fp32 partial
    (M x N, at least 16 rows) under budget x the operand bytes."""
    pairs = K // TILE_K // 2
    s = 1
    while (
        s * 2 <= s_max
        and grid * s * 2 <= NUM_CUS
        and s * 2 <= pairs
        and max(M, 16) * N * 4 * s * 2 <= budget * (M + N) * K
    ):
        s *= 2
    # Fewest splits with the same longest split (28 pairs: 7 x 4, not
    # 8 x 3-4): fewer partials to fold.
    while s > 1 and _ceildiv(pairs, s - 1) == _ceildiv(pairs, s):
        s -= 1
    return s


def _decode_narrow_splits(M: int, N: int, K: int) -> int:
    """M <= 64: split-K over 256x128 tiles whenever it splits at all, else 0.

    It beat the full-width split on every timed decode shape (64x8192x8192
    S=4 21.4 against 26.6 us, 1x7168x7168 S=4 16.3 against 18.2): more WGs
    stream B, and the folder reads half-width partials. One WG per CU:
    1x7168x7168 at S=7 on 392 WGs ran 17.3 us.
    """
    if M > 64 or N <= BLOCK_N:
        return 0
    s = _split_degree(_ceildiv(N, BLOCK_N), M, N, K, MAX_SPLITS, 0.3)
    return s if s > 1 else 0


def _narrow_splits(M: int, N: int, K: int) -> int:
    """2 on top of 256x128 tiles when the K tiles it saves the longest WG
    (~0.93 us each) outweigh the partial write, ticket and fold (~5 us, plus
    ~5 us more as the split grid approaches all CUs), else 1."""
    pairs = K // TILE_K // 2
    grid = _ceildiv(M, TILE_M) * _ceildiv(N, BLOCK_N)
    if pairs < 2 or grid * 2 > NUM_CUS:
        return 1
    saved_us = (pairs - _ceildiv(pairs, 2)) * 2 * 0.93
    cost_us = 5.0 + 5.0 * grid * 2 / NUM_CUS
    return 2 if saved_us > cost_us else 1


def _splits(M: int, N: int, K: int) -> int:
    """Split-K degree of a 256x256 grid under one round of CUs: up to 8 for
    M <= 128, 2 for one full-height M tile when its partials stay under half
    the operand bytes. At M > 256 the partial traffic and the fold cost more
    than the K tiles saved."""
    grid = _ceildiv(M, TILE_M) * _ceildiv(N, TILE_N)
    if M > TILE_M or K // TILE_K // 2 < 2 or grid * 2 > NUM_CUS:
        return 1
    s_max, budget = (MAX_SPLITS, 0.3) if M <= BLOCK_M else (2, 0.5)
    return _split_degree(grid, M, N, K, s_max, budget)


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


def _mixed_split(M: int, N: int, K: int) -> int:
    """M tiles of a mixed grid's 256x256 part, or 0 for none.

    A full-tile grid of more than one round whose last round is partial
    (20464x3392x6144: 1120 WGs = 4.375 rounds of 256 CUs, one WG per CU) runs
    its last round with most CUs idle. A mixed grid keeps 256x256 tiles on the
    M tiles that fill whole rounds and runs the rest as 256x128 tiles (about
    0.8 of a full tile's time), dispatched last, when they fit one round. Long
    K only (measured at K = 6144).
    """
    m_tiles, n_tiles = _ceildiv(M, TILE_M), _ceildiv(N, TILE_N)
    grid = m_tiles * n_tiles
    if K < 4096 or grid <= NUM_CUS or grid % NUM_CUS == 0:
        return 0
    r1 = grid // NUM_CUS * NUM_CUS // n_tiles
    if r1 < 1 or r1 >= m_tiles or (m_tiles - r1) * _ceildiv(N, BLOCK_N) > NUM_CUS:
        return 0
    return r1


@functools.lru_cache(maxsize=8192)
def plan_gemm(M: int, N: int, K: int, preshuffle_b: bool) -> Plan:
    """The plan of one launch; memoised, as serving repeats a few M per shape."""
    short = _short_rows(M, N)
    if short:
        return Plan(tile_m=short, tile_n=BLOCK_N, live_rows=short)
    live = next((rows for rows in LIVE_ROWS if M <= rows), TILE_M)
    decode_splits = _decode_narrow_splits(M, N, K)
    if decode_splits or _narrow(M, N):
        splits = decode_splits or _narrow_splits(M, N, K)
        return Plan(tile_n=BLOCK_N, live_rows=live, splits=splits)
    splits = _splits(M, N, K)
    if live == TILE_M and splits == 1:
        r1 = _mixed_split(M, N, K)
        if r1:
            return Plan(mixed=(r1, _ceildiv(M, TILE_M)))
    return Plan(live_rows=live, splits=splits)
