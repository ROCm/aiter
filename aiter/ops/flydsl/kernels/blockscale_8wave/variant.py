# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tile kernel's compile-time variant: every feature flag tile.py traces,
derived from (N, K, B layout, plan) in one place. Pure Python, no GPU, so
tests can list the variants that tuned shapes reach.

Vocabulary (tile.py): the WG tile is 256x256, read as four 128x128 quadrants,
top/bottom (A_t / A_b, 128 rows each) x left/right (B_l / B_r). A K tile
(128 deep) runs in phases TL, TR, BL, BR (quadrant products), each issued
once per 64-row M slice s0 / s1 of its half. The half-N body drops TR / BR.
"""

from dataclasses import dataclass

from aiter.ops.flydsl.kernels.blockscale_8wave.plan import (
    BLOCK_M,
    BLOCK_N,
    TILE_K,
    TILE_M,
    TILE_N,
    Plan,
    tile_plan_ok,
)

# M slices of a 128-row half, and 32-row MFMA groups (m0) of a slice.
M_SLICES = 2
PHASE_M_REP = BLOCK_M // 32 // M_SLICES


@dataclass(frozen=True)
class TileVariant:
    """Compile-time flags of one tile kernel. The tile.py names in caps."""

    # NARROW: 256x128 or short tiles (plan.tile_n == 128).
    narrow: bool
    # HALF_M: rows 128-255 are padding (live_rows <= 128): no BL / BR work.
    half_m: bool
    # SLICES_LIVE / M0_LIVE: live 64-row M slices of the top half / live
    # 32-row groups of a slice.
    slices_live: int
    m0_live: int
    # ONE_M_TILE: live rows below 256 at the 256-row stride, so only M <=
    # live_rows launches: every block id is an N tile.
    one_m_tile: bool
    # HALF_N_STATIC: the half-N body everywhere (N <= 128, narrow, short).
    half_n_static: bool
    # RING4 / SLOTS / DIST: LDS slots of the A_t / B_l ring and the prefetch
    # distance (tile k + DIST goes to slot (k + DIST) % SLOTS).
    ring4: bool
    slots: int
    dist: int
    # SHORT_SA / FULL_SA: ScaleA staged in fragment order, one ds_read_b128
    # per K tile (SHORT_SA) or per M slice (FULL_SA) instead of ds_read2_b32s.
    short_sa: bool
    full_sa: bool
    # DIRECT_C: the last split stores C straight from registers.
    direct_c: bool
    # FAST_GROUP: grouped pid math by reciprocal multiply (short tiles).
    fast_group: bool
    # group_m: M rows per pid group (1: row order).
    group_m: int
    # KROT / KROT_X: K walk rotated per N tile / per XCD.
    krot: bool
    krot_x: bool
    # ONE_TRIP: one loop trip; DMAs past K are not issued.
    one_trip: bool
    # FEWER_BAR / BAR4 / EARLY_S1_RD / SA_IN_R: RING4 schedule refinements.
    fewer_bar: bool
    bar4: bool
    early_s1_rd: bool
    sa_in_r: bool
    # TAIL_HN / TAIL_NQ: the last N tile runs the half-N body / also drops
    # its second 64-column repeat.
    tail_hn: bool
    tail_nq: bool
    # SKIP_ROWS: the epilogue skips 32-row blocks past M by a branch.
    skip_rows: bool
    # a_aux / b_aux: cache policy bits of the A / B DMAs (2: non-temporal).
    a_aux: int
    b_aux: int

    @property
    def early_dma(self) -> bool:
        """EARLY_DMA: some k+2 DMAs issue a phase earlier (no bottom-half
        reads, so their WAR guards are met after TL s0)."""
        return self.half_m


def tile_variant(N: int, K: int, preshuffle_b: bool, plan: Plan) -> TileVariant:
    """The variant tile.py compiles for (N, K, preshuffle_b, plan)."""
    if not tile_plan_ok(plan, K):
        raise ValueError(f"FlyDSL blockscale tile kernel has no variant {plan}")
    m_live, tm, tn, splits = plan.live_rows, plan.tile_m, plan.tile_n, plan.splits
    split = splits > 1
    num_k_tiles = K // TILE_K
    n_tiles = -(-N // tn)
    narrow = tn == BLOCK_N
    half_m = m_live <= BLOCK_M
    slices_live = 1 if m_live <= BLOCK_M // M_SLICES else M_SLICES
    m0_live = 1 if m_live <= 32 else PHASE_M_REP
    one_m_tile = half_m and tm == TILE_M
    half_n_static = narrow or N <= BLOCK_N

    # RING4 (half-M half-N bodies, which use only A_t and B_l): the idle A_b /
    # B_r tiles become LDS slots 2 and 3 of a four-slot ring, so each tile's
    # DMAs get two K tiles of latency cover instead of one. Needs whole 4-tile
    # trips, from K = 512 with one live M slice and K = 1024 with two
    # (crossovers measured on MI355X). Split-K: every split's pairs divide
    # evenly and it holds at least 4 tiles.
    ring4 = (
        half_m
        and half_n_static
        and (
            not split
            or ((num_k_tiles // 2) % splits == 0 and num_k_tiles // splits >= 4)
        )
        and num_k_tiles % 4 == 0
        and K >= (512 if slices_live == 1 else 1024)
    )
    slots = 4 if ring4 else 2
    # Distance 3 rather than 4: faster on both B layouts.
    dist = 3 if ring4 else slots
    # SHORT_SA: two live M slices and both m0, on RING4 or the two-slot
    # half-M half-N body at K >= 512.
    short_body2 = (
        half_m and half_n_static and slices_live == 2 and K >= 512 and not split
    )
    short_sa = (ring4 or short_body2) and slices_live == 2 and m0_live == 2
    # FULL_SA: full-height bodies past one trip. The half-N body has no
    # DMA-only interval (TR / BR) for M slice 1's read; at K = 256 the single
    # trip is bound by the prologue and epilogue.
    full_sa = not half_m and K > 2 * TILE_K and not half_n_static and not split

    # group_m: M rows per pid group, so that an XCD's concurrent WGs share B
    # tiles in L2. Row order at K = 256, groups of 2 up to K = 2048, 4 above.
    group_m = 1 if K == 2 * TILE_K else (2 if K <= 2048 else 4)
    if tm != TILE_M and K <= 2048:
        # Short tiles at K <= 2048: every operand fits the L2s, and the grouped
        # order's division by the last group's height sits on the path to the
        # first DMA, so row order, except over many N tiles, where a row-order
        # XCD run spans few M rows and many B tiles.
        group_m = 1
        if tm < BLOCK_M and n_tiles > 8:
            group_m = 4
        if tm == BLOCK_M and n_tiles > 16:
            group_m = 4
        if preshuffle_b and tm == BLOCK_M // 4 and n_tiles > 4:
            group_m = 8

    # KROT_X (N <= 128 at K >= 1024, and 128-row short tiles at K >= 4096):
    # every XCD walks the K tiles rotated by 1/8 of them, so concurrent
    # requests fall on eight K offsets of B instead of one, while the WGs of
    # an XCD still share B in lockstep.
    krot_x = num_k_tiles % 8 == 0 and (
        (not split and not half_m and N <= BLOCK_N and K >= 1024)
        or (tm == BLOCK_M and K >= 4096)
    )
    # KROT (one M tile, plain B): B is streamed once, and every WG would read
    # the same K offset of its B rows at the same time; each WG walks the K
    # tiles rotated by its N tile instead. Preshuffled B (16-row blocks,
    # contiguous per WG) and split-K are faster unrotated.
    krot = one_m_tile and not preshuffle_b and not split

    # Last-trip and ring schedule flags; see their uses in tile.py.
    one_trip = num_k_tiles == slots and not split
    fewer_bar = ring4
    bar4 = fewer_bar and slices_live == 2
    early_s1_rd = short_sa
    sa_in_r = ring4 and slices_live == 1

    # TAIL_HN: the last N tile holds at most 128 live columns (N = 3392: 64);
    # TAIL_NQ: at most 64.
    tail_hn = (
        not half_n_static and not half_m and not split and 0 < N % TILE_N <= BLOCK_N
    )
    tail_nq = tail_hn and N % TILE_N <= BLOCK_N // 2

    # A tile read by one WG only (one N tile with preshuffled B, or N <= 128)
    # is loaded non-temporal. Plain B over several N tiles shows no stable gain.
    a_aux = 2 if (N <= tn and preshuffle_b) or N <= BLOCK_N else 0
    # One M tile: each B tile is read by one WG only. Short tiles share B.
    b_aux = 2 if one_m_tile else 0

    return TileVariant(
        narrow=narrow,
        half_m=half_m,
        slices_live=slices_live,
        m0_live=m0_live,
        one_m_tile=one_m_tile,
        half_n_static=half_n_static,
        ring4=ring4,
        slots=slots,
        dist=dist,
        short_sa=short_sa,
        full_sa=full_sa,
        direct_c=split and half_n_static and m_live <= 32,
        fast_group=half_m and tm != TILE_M,
        group_m=group_m,
        krot=krot,
        krot_x=krot_x,
        one_trip=one_trip,
        fewer_bar=fewer_bar,
        bar4=bar4,
        early_s1_rd=early_s1_rd,
        sa_in_r=sa_in_r,
        tail_hn=tail_hn,
        tail_nq=tail_nq,
        skip_rows=(split or narrow) and tm != BLOCK_M,
        a_aux=a_aux,
        b_aux=b_aux,
    )
