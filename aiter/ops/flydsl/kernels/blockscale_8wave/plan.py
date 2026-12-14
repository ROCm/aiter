# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host-side choice of the blockscale kernel variant for one launch.

The adapter plans every (M, N, K, B layout) it is called with and keeps one
compiled launcher per plan, so launches whose plans are equal share a kernel.
Planning is pure Python and needs no GPU. A round is one WG on each of the
NUM_CUS CUs; grids are counted in rounds. plan_gemm takes the first plan that
applies:

| Plan | When | Why |
|---|---|---|
| 16x16 C blocks (skinny.py, m_blocks) | 16 < M <= 512, N <= 512, K <= 512; preshuffled B from 512x512 C | too few 256-row tiles to occupy the CUs; one wave per 16x16 block gives the most WGs |
| skinny (skinny.py) | M <= 16, N >= 2048, A reads under SKINNY_A_MIB; plain B at N <= 16384 | B streams straight to registers, one WG per 16 columns: no LDS ring, no barrier pairs |
| short tiles (32/64/128 x 128) | M >= 128 and the narrow tiles' grid leaves CUs idle, the 128x128 grid fits one round, and K is short enough that split-K does not fill them better | more, shorter WGs on the idle CUs |
| 256x128, split-K | M <= 64 whenever a split fits one round | streaming B is the cost: splitting K puts more WGs on it, and the folder reads half-width partials |
| 256x128, unsplit, live rows | M <= 64, the 256x128 grid fills more than half a round | the grid already fills the CUs; a split would only add the fold |
| narrow 256x128 (split-K when it pays) | M > 64, 256x256 tiles fill at most half the CUs, the 256x128 grid fits one round | twice the WGs of 256x256 tiles |
| 256x256, split-K | M <= 256, the grid under half a round | the K tiles saved on the longest WG outweigh the partial write and fold |
| mixed grid | K >= 4096, a partial last round that fits one round of 256x128 tiles | the partial last round runs as 256x128 tiles, about 0.8 of a full tile's time |
| 256x256, live rows 32 / 64 / 128 | otherwise; M <= 128 skips the padding rows | the default; padding rows issue no MFMA |

The 256x256 and 256x128 bodies take N % 256 <= 128 tails in a half-N body
(TAIL_HN), and N <= 128 runs the half-N body throughout.

Known limits (MI355X, B out of cache):
- Mid M (65-512) at N = 3392-6144 launches 54-135 WGs on 256 CUs, and CK and
  asm hold most of those tuned rows. Timed against them head to head (not
  against the us their rows record, which is 15-25% pessimistic): over
  3392x6144 the narrow split-K plan wins M 72-160 except 96 and 128
  (1.11-1.36x, CK 1.38x ahead at 128), while over 6144x16384 asm wins M 72-320
  except 256 (up to 1.54x at 160) and FlyDSL takes 256 and 384 by 1.13-1.16x.
  M = 160 at K = 16384 was the short-tile gate, since fixed; M = 128 at both N
  now takes 32-row tiles, which were 1.24-1.38x faster than its split plan.
- Of 140 timed mid-M shapes (M 65-512, N 2048-8192, K 4096-16384) the planner
  is within 3% of the fastest plan the kernel compiles on 137, and 1.09x off
  at worst (1x6144x16384, the skinny limit below). Short tiles and the narrow
  split budget were set on those shapes with B in cache, so they are a fit,
  not a prediction; 15 held-out shapes (N 2560-12288, K 5120-14336) take the
  fastest plan on 14 and are 1.03x off on 272x12288x14336. Out of cache the
  deep-K split still gains (1.27-1.33x on 256x6144x16384), but 128x3392x6144's
  32-row tiles turn 1.25x faster into 1.02-1.05x slower.
- Mid M: where another plan beats the planner's with B out of cache but
  loses with B in cache, or the reverse, the planner keeps its plan.
- The skinny A-read rule gives up skinny wins on preshuffled B at K = 16384
  (N 3392-32768, 16-128 MiB of A reads: 1.04-1.20x), as a larger limit loses
  4-8x6144x16384 to its 4-split plan (0.82-0.96x); 2x6144x16384 keeps skinny
  at 0.96x.
- Plain B at N > 16384 and M <= 2 runs the tile plan: 1.10x faster than
  skinny with B out of cache, 0.95x with it in cache (1-2x32768x6144).
- TAIL_HN costs about 0.8% on 20464x3392x6144 against a full-width tail tile;
  the mixed grid's runtime M-tile split about 0.3% warm against a split
  compiled per M (it keeps one kernel for every M).
- 64x24576x16384 preshuffled runs unsplit 256x128 tiles at 0.97x of
  256x256 tiles split twice; 64x32896x4096 fills only 129 of the CUs.
- 608x65536x1536 preshuffled: M groups of 2 over its 3 M tiles leave the last
  group half full. Groups of 4 are 1.07-1.13x faster there but slower over
  178 sampled shapes.
- Thresholds were timed on MI355X. MI350X (256 CUs, lower clock) runs the same
  plans untimed; other CU counts are rejected (see VALIDATED_CU_NUM).
"""

import functools
from dataclasses import dataclass

from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    TILE_K,
    TILE_M,
    TILE_N,
    VALIDATED_CU_NUM,
)

NUM_CUS = VALIDATED_CU_NUM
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
# K tiles past which K is deep at every M (see _deep_k).
DEEP_K_TILES = 64
# One ticket word per 128-byte line, NUM_CUS tiles a half; the kernel counts on
# one half and zeroes the other, and the host alternates them per launch.
TICKET_STRIDE = 32
TICKET_HALF = NUM_CUS * TICKET_STRIDE


def _ceildiv(a: int, b: int) -> int:
    return -(-a // b)


def split_ws_groups(plan: Plan, N: int) -> list[int]:
    """The (quadrant, row repeat, n0) groups of 512 lanes x 16 bytes a split
    publishes: the live ones only, so a tile's partials are one dense run.
    Split-K bodies are half-N exactly when the plan is narrow or N <= 128."""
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

    Against a full-width split, more WGs stream B and the folder reads
    half-width partials. The split grid stays within one round: a second
    round of WGs costs more than the split saves.

    Unsplit when a split grid would pass one round but the 256x128 grid fills
    more than half of it: that is the WG count of 256x256 tiles split twice,
    without the fold.
    """
    if M > 64 or N <= BLOCK_N:
        return 0
    grid = _ceildiv(N, BLOCK_N)
    s = _split_degree(grid, M, N, K, MAX_SPLITS, 0.3)
    if s == 1 and NUM_CUS // 2 < grid <= NUM_CUS:
        return 1
    return s if s > 1 else 0


def _deep_k(M: int, N: int, K: int) -> bool:
    """Whether K is deep: long enough that a split's shorter K walk outweighs
    its partial traffic and beats short tiles (see _narrow_splits and
    _short_rows).

    Past DEEP_K_TILES at every M. From M = 128, also at 0.45 K tiles a row or
    more, unless 4 splits of the 256x128 grid fill every CU: the split then
    has no idle CUs to gain over short tiles."""
    k_tiles = K // TILE_K
    return k_tiles > DEEP_K_TILES or (
        M >= BLOCK_M
        and 20 * k_tiles >= 9 * M
        and _ceildiv(M, TILE_M) * _ceildiv(N, BLOCK_N) * 4 < NUM_CUS
    )


def _narrow_splits(M: int, N: int, K: int) -> int:
    """Split-K degree on top of 256x128 tiles, 1 when no split pays.

    A split pays when the K tiles it saves the longest WG (~0.93 us each)
    outweigh the partial write, ticket and fold (~5 us, plus ~5 us more as the
    split grid approaches all CUs). The degree is then the one the M <= 64 path
    picks, which the grid and the partial traffic bound: capping it at 2 left
    M 72-112 over N 3392-6144 at K 6144 running 1.33-1.43x slower than the
    4-split plan those bounds allow.

    Deep K (_deep_k) triples the partial budget. The K walk is long enough
    there that the partials pay for themselves: the 0.3 budget held N
    2048-4096 at K 12288-16384 to 4 splits where 8 are 1.05-1.25x faster, and
    N 3392-4096 to 2 where 4 are 1.07-1.16x faster.

    Below M = 128 (no short tiles), a budget that allows only 2 splits gets
    4 where the grid and K allow them: the budget is too tight there, and 4
    splits are faster than 2 with B both in and out of cache.
    """
    pairs = K // TILE_K // 2
    grid = _ceildiv(M, TILE_M) * _ceildiv(N, BLOCK_N)
    if pairs < 2 or grid * 2 > NUM_CUS:
        return 1
    saved_us = (pairs - _ceildiv(pairs, 2)) * 2 * 0.93
    cost_us = 5.0 + 5.0 * grid * 2 / NUM_CUS
    if saved_us <= cost_us:
        return 1
    budget = 0.9 if _deep_k(M, N, K) else 0.3
    s = _split_degree(grid, M, N, K, MAX_SPLITS, budget)
    if s == 2 and M < BLOCK_M:
        s = _split_degree(grid, M, N, K, 4, float("inf"))
    return s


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


def _short_rows(M: int, N: int, K: int) -> int:
    """Rows of the short tiles (128 columns) for mid shapes that narrow tiles
    leave under-filled: M >= 128 and the 128x128 grid fits one round. The
    shortest tile whose grid fits one round, else 128; 0 for none.

    A shorter tile buys WGs on the idle CUs and pays a pass over B for them,
    so it only wins while the CUs are idle:
    - 32 rows need the 64-row grid to leave half the CUs idle. Taking the
      shortest grid that merely fits one round gave 32 rows where the 64-row
      grid already held 135-144 of the CUs (M 144-160 at N 5120-6144, M 288 at
      N 3392, K 4096-6144), which runs 1.13-1.20x slower.
    - At deep K (_deep_k) a split-K plan of at least 4 splits takes the shape
      instead: its 256-row tiles stream a quarter of the B per output row and
      the splits fill the CUs that the short tiles were there for. Short tiles
      ran 1.03-1.54x slower over M 144-512, N 2048-8192 at K 12288-16384.
    """
    if not (
        M >= BLOCK_M
        and _narrow(M, N)
        and _ceildiv(M, BLOCK_M) * _ceildiv(N, BLOCK_N) <= NUM_CUS
    ):
        return 0
    if _deep_k(M, N, K) and _narrow_splits(M, N, K) >= 4:
        return 0
    n_blocks = _ceildiv(N, BLOCK_N)
    grid_32, grid_64 = (_ceildiv(M, rows) * n_blocks for rows in (32, 64))
    if grid_32 <= NUM_CUS and grid_64 <= NUM_CUS // 2:
        rows = 32
    else:
        rows = 64 if grid_64 <= NUM_CUS else BLOCK_M
    # A tile no shorter than M is the narrow plan's live rows with the same
    # grid and no split-K to fall back on.
    return rows if rows < M else 0


def mixed_full_rows(m_tiles, n_tiles: int):
    """M tiles of a mixed grid's 256x256 part: those that fill whole rounds of
    the CUs. Host ints or the kernel's runtime M-tile count."""
    return m_tiles * n_tiles // NUM_CUS * NUM_CUS // n_tiles


def _mixed(M: int, N: int, K: int) -> bool:
    """Whether a mixed grid pays.

    A full-tile grid of more than one round whose last round is partial
    (20464x3392x6144: 1120 WGs = 4.375 rounds) runs its last round with most
    CUs idle. A mixed grid keeps 256x256 tiles on the M tiles that fill whole
    rounds and runs the rest as 256x128 tiles (about 0.8 of a full tile's
    time), dispatched last, when they fit one round. Long K only: validated at
    K = 6144, untimed below K = 4096.
    """
    m_tiles, n_tiles = _ceildiv(M, TILE_M), _ceildiv(N, TILE_N)
    grid = m_tiles * n_tiles
    if K < 4096 or grid <= NUM_CUS or grid % NUM_CUS == 0:
        return False
    r1 = mixed_full_rows(m_tiles, n_tiles)
    return 1 <= r1 < m_tiles and (m_tiles - r1) * _ceildiv(N, BLOCK_N) <= NUM_CUS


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
        # registers. Preshuffled B below 512x512 C is faster on the tile plan.
        return SkinnyPlan(waves=1, depth=KB, m_blocks=True)
    if M > 16 or N % 16 or N * K >= 2**31:
        return None
    cfg = SKINNY_TABLE.get((N, K))
    if cfg is None:
        # Under 128 WGs (N < 2048) the live-row split-K tiles keep the shape.
        if N // 16 < 128:
            return None
        # No cross-WG split: at M <= 16 the ticket fold costs more than the
        # shorter K walk saves.
        waves = next(w for w in (8, 4, 2, 1) if KB % w == 0)
        # The K loop is fully unrolled: at most 16 K blocks a wave.
        if KB // waves > 16:
            return None
        cfg = (waves, 4)
    waves, depth = cfg
    # Each of the N / 16 WGs reads all of A, so A traffic grows with N. Past
    # SKINNY_A_MIB of A reads the tile plans are faster (crossovers over M
    # 1-16, N 2048-32768, K 1024-16384, B out of cache). Preshuffled B with
    # more than 8 K blocks a wave (K = 16384) stops at 16 MiB: skinny is faster
    # there up to 128 MiB, except against 4-8x6144x16384's 4-split plan.
    # Plain B also yields to the unsplit 256x128 grid once that fills more
    # than half the CUs.
    if N // 16 * M * K > SKINNY_A_MIB[preshuffle_b][KB // waves > 8] * 2**20:
        return None
    if not preshuffle_b and _ceildiv(N, BLOCK_N) > NUM_CUS // 2:
        return None
    # M <= 4: A through an LDS slice, ceil(KPW / 2) loads instead of 2 * KPW.
    a_rows = next((m for m in (1, 2, 4) if M <= m), 0) if KB // waves <= 8 else 0
    return SkinnyPlan(waves=waves, depth=depth, a_rows=a_rows)


def skinny_plan_ok(plan: SkinnyPlan, N: int, K: int) -> bool:
    """Whether the skinny kernel has plan's variant for (N, K), at any M."""
    W, A_ROWS, KB = plan.waves, plan.a_rows, K // TILE_K
    return (
        W in (1, 2, 4, 8)
        and KB % W == 0
        # One lane of the ScaleB register per K block of a wave.
        and KB // W <= 64
        and plan.depth >= 1
        and N % 16 == 0
        and A_ROWS in (0, 1, 2, 4)
        and (A_ROWS == 0 or KB // W * TILE_K <= 1024)
        and (not plan.m_blocks or (W == 1 and A_ROWS == 0))
    )


def tile_plan_ok(plan: Plan, K: int) -> bool:
    """Whether the tile kernel has plan's variant at K, for any N and M."""
    tm, tn, live, splits = plan.tile_m, plan.tile_n, plan.live_rows, plan.splits
    return (
        live in (*LIVE_ROWS, TILE_M)
        and tn in (BLOCK_N, TILE_N)
        and (tm == TILE_M or (tm == live and tn == BLOCK_N))
        and (not plan.mixed or (live == tm == TILE_M and tn == TILE_N))
        and (
            splits == 1
            or (
                1 < splits <= MAX_SPLITS
                and splits <= K // TILE_K // 2
                and tm == TILE_M
                and not plan.mixed
            )
        )
    )


def plan_fits(
    plan: Plan | SkinnyPlan, M: int, N: int, K: int, preshuffle_b: bool
) -> bool:
    """Whether plan's kernel compiles for (N, K) and launches for M: the
    kernels' variant checks plus the launch limits only the planner keeps."""
    if isinstance(plan, SkinnyPlan):
        return (
            skinny_plan_ok(plan, N, K)
            and (plan.m_blocks or M <= (plan.a_rows or 16))
            # Whole-matrix descriptors (the 16-row block's with m_blocks).
            and max(N * K, M * K, M * N * 2, M * (K // TILE_K) * 4) < 2**31
        )
    m_tiles = _ceildiv(M, plan.tile_m)
    return (
        tile_plan_ok(plan, K)
        # Below TILE_M rows of a 256-row tile: one M tile.
        and (plan.tile_m != TILE_M or plan.live_rows == TILE_M or M <= plan.live_rows)
        and (
            not plan.mixed
            or 0 < mixed_full_rows(m_tiles, _ceildiv(N, TILE_N)) < m_tiles
        )
        # One ticket a tile in a half of NUM_CUS tickets.
        and (plan.splits == 1 or m_tiles * _ceildiv(N, plan.tile_n) <= NUM_CUS)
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
    short = _short_rows(M, N, K)
    if short:
        return Plan(tile_m=short, tile_n=BLOCK_N, live_rows=short)
    live = next((rows for rows in LIVE_ROWS if M <= rows), TILE_M)
    decode_splits = _decode_narrow_splits(M, N, K)
    if decode_splits or _narrow(M, N):
        splits = decode_splits or _narrow_splits(M, N, K)
        return Plan(tile_n=BLOCK_N, live_rows=live, splits=splits)
    splits = _splits(M, N, K)
    if live == TILE_M and splits == 1 and _mixed(M, N, K):
        return Plan(mixed=True)
    return Plan(live_rows=live, splits=splits)
