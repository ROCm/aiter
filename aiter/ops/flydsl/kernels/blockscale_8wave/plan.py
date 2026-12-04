# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-side choice of the blockscale kernel variant for one launch.

The adapter plans every (M, N, K, B layout) it is called with and keeps one
compiled launcher per plan, so launches whose plans are equal share a kernel.
Planning is pure Python and needs no GPU. plan_gemm takes the first that
applies (grids count WGs against the 256 CUs; speed-ups are against the plan
the shape ran before, B rotated out of cache unless noted):

| Plan | When | Measured |
|---|---|---|
| 16x16 C blocks (skinny.py, m_blocks) | 16 < M <= 512, N <= 512, K <= 512; preshuffled B from 512x512 C | small squares 1.05x |
| skinny (skinny.py) | M <= 16, N >= 2048, A reads under SKINNY_A_MIB; plain B at N <= 16384 | decode 3392x6144 1.16x, 1x7168x7168 1.12-1.23x |
| short tiles (32/64/128 x 128) | M > 128 and the narrow tiles' grid leaves CUs idle, while the 128x128 grid fits one round | with narrow tiles: small squares 2.0x, small rectangles 1.9x |
| 256x128, split-K | M <= 64 whenever a split fits one round | decode 3392x6144 3.0x, 6144x16384 2.9x |
| 256x128, unsplit, live rows | M <= 64, the 256x128 grid fills more than half a round | decode 32768x6144 1.08x, up to 1.21x |
| narrow 256x128 (split 2 when it pays) | M > 64, 256x256 tiles fill at most half the CUs, the 256x128 grid fits one round | 128x32768x6144 1.34-1.41x |
| 256x256, split-K | M <= 256, the grid under half a round | M = 128 1.48-1.62x |
| mixed grid | K >= 4096, a partial last round that fits one round of 256x128 tiles | 19104 / 20464 x 3392 x 6144 1.03x |
| 256x256, live rows 32 / 64 / 128 | otherwise; M <= 128 skips the padding rows | M <= 128 1.10-1.70x in-situ |

The 256x256 and 256x128 bodies take N % 256 <= 128 tails in a half-N body
(TAIL_HN), and N <= 128 runs the half-N body throughout.

Known limits:
- The skinny A-read rule gives up skinny wins on preshuffled B at K = 16384
  (N 3392-32768, 16-128 MiB of A reads: 1.04-1.20x), as a larger limit loses
  4-8x6144x16384 to its 4-split plan (0.82-0.96x); 2x6144x16384 keeps skinny
  at 0.96x.
- Plain B at N > 16384 and M <= 2 runs the tile plan: 1.10x with B out of
  cache, 0.95x with it in cache (1-2x32768x6144).
- TAIL_HN costs about 0.8% on 20464x3392x6144 against the full tail tile (as
  in r8b); the mixed grid's runtime M-tile split about 0.3% warm against a
  split compiled per M.
- 64x24576x16384 preshuffled runs unsplit 256x128 tiles at 0.97x of
  256x256 tiles split twice; 64x32896x4096 fills only 129 of the CUs.
- 608x65536x1536 preshuffled runs at 0.93x of the former kernel: M groups of
  2 over its 3 M tiles leave the last group half full (groups of 4 give
  1.07-1.13x there but lose overall on 178 sampled shapes).
- Thresholds were timed on MI355X (256 CUs); other CU counts are rejected.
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
    # Mixed grid (full tiles only): 256x256 tiles over the first
    # mixed_full_rows M tiles, then 256x128 tiles over the rest. The kernel
    # derives both parts from M, so one kernel serves every M.
    mixed: bool = False
    # Split-K degree (256-row tiles only): each tile's K pairs are dealt to
    # this many WGs, whose fp32 partials the last arrival folds in order.
    splits: int = 1


@dataclass(frozen=True)
class SkinnyPlan:
    """The skinny kernel (skinny.py): one WG per 16 C columns, no LDS ring."""

    waves: int  # waves a WG, each over K / 128 / waves K blocks
    depth: int  # K blocks of loads in flight per wave
    # 1, 2 or 4 (M <= a_rows): A through a wave-private LDS slice; 0: from global.
    a_rows: int = 0
    # One wave a WG per 16x16 C block, for 16 < M <= 512 (small squares).
    m_blocks: bool = False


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
    """M <= 64: split-K over 256x128 tiles whenever it splits at all, 1 for
    unsplit 256x128 tiles, else 0.

    It beat the full-width split on every timed decode shape (64x8192x8192
    S=4 21.4 against 26.6 us, 1x7168x7168 S=4 16.3 against 18.2): more WGs
    stream B, and the folder reads half-width partials. One WG per CU:
    1x7168x7168 at S=7 on 392 WGs ran 17.3 us.

    Unsplit when a split grid would pass one round but the 256x128 grid fills
    more than half of it: it beat 256x256 tiles split twice (the same WG
    count, plus a fold) or unsplit at N 17408-32768, M 16-64, K 256-16384 by
    1.02-1.80x, except 64x24576x16384 ps (0.97x).
    """
    if M > 64 or N <= BLOCK_N:
        return 0
    grid = _ceildiv(N, BLOCK_N)
    s = _split_degree(grid, M, N, K, MAX_SPLITS, 0.3)
    if s == 1 and NUM_CUS // 2 < grid <= NUM_CUS:
        return 1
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


def mixed_full_rows(m_tiles, n_tiles: int):
    """M tiles of a mixed grid's 256x256 part: those that fill whole rounds of
    the CUs. Host ints or the kernel's runtime M-tile count."""
    return m_tiles * n_tiles // NUM_CUS * NUM_CUS // n_tiles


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
    r1 = mixed_full_rows(m_tiles, n_tiles)
    if r1 < 1 or r1 >= m_tiles or (m_tiles - r1) * _ceildiv(N, BLOCK_N) > NUM_CUS:
        return 0
    return r1


# (N, K) -> (waves, depth) overrides for the timed decode shapes.
SKINNY_TABLE = {
    # 1x7168x7168: all 7 K blocks of a wave in flight.
    (7168, 7168): (8, 7),
}
# preshuffle_b -> MiB of A reads up to which the skinny kernel runs, with at
# most / more than 8 K blocks a wave.
SKINNY_A_MIB = {False: (24, 0), True: (56, 16)}


def _skinny_plan(M: int, N: int, K: int, preshuffle_b: bool) -> SkinnyPlan | None:
    """The skinny kernel for M <= 16 over at least 128 16-column tiles and
    small A reads, or 16x16 C blocks for small squares; None for the tile
    kernel."""
    KB = K // TILE_K
    if (
        (not preshuffle_b or M * N >= 512 * 512)
        and 16 < M <= 512
        and N <= 512
        and N % 16 == 0
        and KB <= 4
    ):
        # 256x256x256 and 512x512x512: every K block from global into
        # registers. Preshuffled 256^3 measured 0.989x with it (6.20 us
        # against 6.10).
        return SkinnyPlan(waves=1, depth=KB, m_blocks=True)
    if M > 16 or N % 16 or N * K >= 2**31:
        return None
    cfg = SKINNY_TABLE.get((N, K))
    if cfg is None:
        # Under 128 WGs (N < 2048) the live-row split-K tiles keep the shape.
        if N // 16 < 128:
            return None
        # No cross-WG split: 2 splits lost 3-4 us on 1x7168x7168 and
        # 16x4096x4096 (plain B) to the ticket fold.
        waves = next(w for w in (8, 4, 2, 1) if KB % w == 0)
        # Fully unrolled K loop: measured up to 7 K blocks a wave.
        if KB // waves > 16:
            return None
        cfg = (waves, 4)
    waves, depth = cfg
    # Each of the N / 16 WGs reads all of A. Past SKINNY_A_MIB of A reads the
    # tile plans ran faster (M 1-16, N 2048-32768, K 1024-16384, B rotated
    # out of cache): 16x32768x6144 ps 0.85x, 1x6144x16384 plain 0.92x,
    # 16x7168x16384 ps 0.88x. With plain B the unsplit 256x128 grid over more
    # than half the CUs also beat it at small A reads (1x32768x6144 0.91x).
    # Skinny won 1.04-1.20x on preshuffled B at K = 16384 up to 128 MiB, but
    # 4-8x6144x16384 lost 0.82-0.96x to its 4-split plan, hence 16 MiB there.
    if N // 16 * M * K > SKINNY_A_MIB[preshuffle_b][KB // waves > 8] * 2**20:
        return None
    if not preshuffle_b and _ceildiv(N, BLOCK_N) > NUM_CUS // 2:
        return None
    # M <= 4: A through an LDS slice, ceil(KPW / 2) loads instead of 2 * KPW.
    a_rows = next((m for m in (1, 2, 4) if M <= m), 0) if KB // waves <= 8 else 0
    return SkinnyPlan(waves=waves, depth=depth, a_rows=a_rows)


def plan_fits(
    plan: Plan | SkinnyPlan, M: int, N: int, K: int, preshuffle_b: bool
) -> bool:
    """Whether plan's kernel compiles for (N, K) and launches for M: the
    kernels' variant checks plus the launch limits only the planner keeps."""
    KB = K // TILE_K
    if isinstance(plan, SkinnyPlan):
        W, A_ROWS = plan.waves, plan.a_rows
        return (
            W in (1, 2, 4, 8)
            and KB % W == 0
            and plan.depth >= 1
            and N % 16 == 0
            and A_ROWS in (0, 1, 2, 4)
            and (A_ROWS == 0 or KB // W * TILE_K <= 1024)
            and ((W == 1 and A_ROWS == 0) if plan.m_blocks else M <= (A_ROWS or 16))
            # Whole-matrix descriptors (the 16-row block's with m_blocks).
            and max(N * K, M * K, M * N * 2, M * KB * 4) < 2**31
        )
    tm, tn, live, mixed, splits = (
        plan.tile_m,
        plan.tile_n,
        plan.live_rows,
        plan.mixed,
        plan.splits,
    )
    tiles = _ceildiv(M, tm) * _ceildiv(N, tn)
    return (
        live in (*LIVE_ROWS, TILE_M)
        and tn in (BLOCK_N, TILE_N)
        and (tm == TILE_M or (tm == live and tn == BLOCK_N))
        # Below TILE_M rows of a 256-row tile: one M tile.
        and (tm != TILE_M or live == TILE_M or M <= live)
        and (
            not mixed
            or (
                live == tm == TILE_M
                and tn == TILE_N
                and 0
                < mixed_full_rows(_ceildiv(M, TILE_M), _ceildiv(N, TILE_N))
                < _ceildiv(M, TILE_M)
            )
        )
        and (
            splits == 1
            or (
                1 < splits <= MAX_SPLITS
                and splits <= KB // 2
                and tm == TILE_M
                and not mixed
                # One ticket a tile in a half of NUM_CUS tickets.
                and tiles <= NUM_CUS
            )
        )
    )


def plan_gemm(M: int, N: int, K: int, preshuffle_b: bool) -> Plan | SkinnyPlan:
    """The plan of one launch. Shapes may be numpy integers (the tuners read
    them from CSVs); the plan math needs Python ints and bools."""
    return _plan_gemm(int(M), int(N), int(K), bool(preshuffle_b))


@functools.lru_cache(maxsize=8192)
def _plan_gemm(M: int, N: int, K: int, preshuffle_b: bool) -> Plan | SkinnyPlan:
    """plan_gemm, memoised, as serving repeats a few M per shape."""
    skinny = _skinny_plan(M, N, K, preshuffle_b)
    if skinny:
        return skinny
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
            return Plan(mixed=True)
    return Plan(live_rows=live, splits=splits)
