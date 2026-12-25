# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL decode TopK-per-row kernel, with a per-row candidate buffer

Computes an unordered Top-K index set per decode row from one persistent launch,
grid=(blocks_per_row, num_rows), picking a per-row strategy by valid length --
which is what a decode batch needs, since its sequences differ in length. Each row
derives how many of its blocks_per_row workgroups cooperate (active_parts); the
rest return immediately. A per-row candidate buffer holds the elements that
survive the settled digit, and the passes behind it read those instead of the row.

Inputs/outputs:
  - logits: fp32, logical shape (num_rows, L), strides (stride0, stride1) with
    stride1 == 1 (contiguous within a row).
  - seq_lens: int32 causal lengths per sequence; row r scores sequence r // next_n at
    decode slot r % next_n, valid length seq_len - next_n + slot + 1 clamped to
    [0, L].
  - row_starts: int32 element offset of each row in a flat logits buffer, read only
    under packed_rows (stride0 is then ignored).
  - indices: flattened int32 output with shape (num_rows, top_k); each row writes its
    unordered Top-K index set. A row with fewer than top_k valid entries is
    identity-filled and padded with -1.
  - values: fp32 (num_rows, top_k), each index's logit and -inf beside a -1; written
    only under write_values.
  - control: int32, decode_control_slots(num_rows), CONTROL_ROW_SLOTS per row. The
    multi-block tiers merge per-block LDS histograms into its pass-private global
    histograms over an inter-workgroup acquire/release barrier and coordinate
    through its counters; the single-workgroup tier never touches it.
  - scratch: int32, decode_scratch_slots(num_rows, ...), the candidate buffer under
    compact; any contents, since every entry is written before it is read.

Paths (per row, by valid length row_len; blocks_per_row, short_max and long_parts
are launch arguments, so one build serves every grid width and cap):
  - short (row_len <= short_max): active_parts = 1; part 0 runs the whole radix-select
    in one workgroup — LDS-only histograms, no inter-workgroup barrier, no workspace
    round-trip.
  - multi-part (row_len > short_max): active_parts = long_parts, at most
    blocks_per_row.

Constraints:
  - logits are fp32; the order-preserving radix key twiddle is fp32-specific.
  - BLOCK_THREADS is fixed at 1024 (wave64); the histogram/scan layout relies on it.
  - control must be all zero at launch, and is left all zero on exit: the last part
    out of each row clears the row. Allocate it zeroed once and reuse it only on
    the same stream; a launch that does not finish leaves it dirty.
  - The row barrier spins (s_sleep) in a regular launch, not a cooperative one,
    which FlyDSL does not offer. A part still waiting at pass 0's merge takes over
    the parts no workgroup has started, so a row never waits on a workgroup that
    is not resident; other work holding the CUs only delays it.
"""

import math
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import (
    arith,
    const_expr,
    gpu,
    range_constexpr,
    rocdl,
)
from flydsl.expr.typing import ReductionOp, T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    ptr_buf_tensor,
)

# A row's parts run on different CUs and meet only in the workspace, so its
# atomics are agent-scoped; the LDS histogram is private to one workgroup.
_AGENT = rocdl.SyncScope.Agent
_WORKGROUP = rocdl.SyncScope.Workgroup

# HW max block size; also assumed by the bucket scan (2 bins/thread -> 2048 bins).
BLOCK_THREADS = 1024
# Radix digit width. The short tier's LDS histogram is the 2048-bin scan above.
BITS_PER_PASS = 11
NUM_PASSES = -(-32 // BITS_PER_PASS)
NUM_BUCKETS = 1 << BITS_PER_PASS
WARP_SIZE = 64
LOAD_VEC = 4
# log2(LOAD_VEC); LOAD_VEC must be a power of two. vec_blocks = ceil(row_len/LOAD_VEC)
# is a right shift, so the shift amount must track LOAD_VEC, not a hardcoded width.
LOAD_VEC_LOG2 = LOAD_VEC.bit_length() - 1
# Load staging width for ordered emit (matches unordered last-pass unroll).
ORDERED_STAGES = 4
# vec-loads a thread takes per compact-fill tile. The fill's block scan costs two
# barriers and drains the loads in flight, so it wants to be paid as rarely as the
# register budget allows; each step holds COMPACT_FILL_VECS * LOAD_VEC keys live.
COMPACT_FILL_VECS = 4
# Under `narrow_fill`: few enough registers for two workgroups a CU.
NARROW_FILL_VECS = 2
# Fewest parts at which an unordered compact row scan walks its own run.
COMPACT_WALK_MIN_PARTS = 5
# Fused fill: tiles between running-bound updates, a power of two, or 0 for tiles
# 0, 1, 3, 7, ...
FUSED_BOUND_EVERY = 0
# A part fuses its fill into pass 0 only when its share of the row is at least this many k.
FUSED_MIN_SLICE_K = 64
# Under `fuse_alone`: the same on a row that runs on one part. A split row's parts each
# write at least k and lose the certificate past the fill; a row on one part pays neither.
FUSED_MIN_SLICE_ALONE_K = 32
# Candidates a thread histograms per step of a fused build's buffer rescan.
RESCAN_VEC = 4
# LDS candidates the short tier keeps, (key, column) each. Every build that has them
# pays the LDS, also on rows that never take the short tier; a row whose boundary
# bucket overflows them re-reads the row instead.
SHORT_CAND_CAP = 4096
# The short tier's fused first pass: the shortest row it fuses (shorter ones re-read
# cheaply from cache), vec-loads per thread a step, and the largest k whose looser
# running bound still fits the candidates.
SHORT_FUSED_MIN_LEN = 16384
SHORT_FUSED_VECS = 4
SHORT_FUSED_CANDS_PER_K = 4
SHORT_FUSED_MAX_K = SHORT_CAND_CAP // SHORT_FUSED_CANDS_PER_K
# A half-row defer starts appending at a quarter of the row's steps, at least 2, and
# at most this many: past it the looser bound costs less than re-reading the span.
SHORT_DEFER_CAP = 4
# Candidate buffer slots per row, in units of k. Trades workspace for how often the
# buffer path is taken, never correctness: a part that overflows rescans instead.
COMPACT_CAP_MULT = 16
# Under `ordered_short`: the longest ordered row the short tier takes; it writes the
# picks in one column-order walk of the row.
ORDERED_SHORT_MAX = 16384
# Under `ordered_bitmap`: one bit per column over the dead pass histogram, the most a
# unique top k is written through instead of the walk, and so the ordered reach.
ORDERED_BITMAP_COLS = NUM_BUCKETS * 32
# Under `bitmap_chunks`: the tie cut ranks a column by two digits (11 + 10 bits).
BITMAP_CHUNKS_MAX_COLS = 1 << 21

# 128B-spaced inter-workgroup counter groups (32 int32 == 128B each), kept in the int32 workspace.
COUNTER_STRIDE = 32
# s_sleep units between barrier polls, about 64 clocks each.
SPIN_SLEEP = 1
# buffer_load cache policy: sc0 (bit 0) and sc1 (bit 4) together, so the load is
# system-scope coherent and reads past both L1 and L2. The certificate's re-read is
# the only thing that needs it -- every other read of the histogram follows a
# barrier, which has already made it visible.
CACHE_BYPASS_L1_L2 = 17
COUNTER_GROUPS = 8
COUNTER_SLOTS = COUNTER_GROUPS * COUNTER_STRIDE
# Counter groups. Each is one slot, except the ordered emit's, which hold one per part.
# Parts of the row that have finished with its control slots; the last clears them.
COUNTER_EXIT = 0
COUNTER_ARRIVALS = 1
COUNTER_OUT_FRONT = 2
COUNTER_OUT_BACK = 3
COUNTER_PASS_DONE = 4
# Per-workgroup selected/tied counts for ordered emit (reserved for both modes).
COUNTER_ORDERED_ABOVE = 5
COUNTER_ORDERED_EQUAL = 6
# Bit p set once some workgroup owns part p. A workgroup claims its own part on
# arrival; one still waiting on pass 0's merge takes one part nobody has claimed at
# a time, and waits without a cap only once none is left, so that wait only ever
# waits on parts some running workgroup owns.
COUNTER_CLAIM = 7
# Polls of pass 0's merge before a waiting part takes its first unclaimed one; a
# part still unclaimed by then is taken to have no owner coming, so later takes
# follow each other with one poll between. Taking one early is still correct, only
# slower: the owner arriving late then idles.
STEAL_GRACE = 32

# Columns of `s_scan`: each wave's total, then its exclusive offset in the block.
SCAN_TOTAL = 0
SCAN_OFFSET = 1

SMEM_META_K = 0
SMEM_META_LEN = 1
SMEM_META_THRESHOLD = 2
SMEM_META_ABOVE = 3
# tid 0's COUNTER_EXIT arrival, broadcast so the whole part agrees it is the last.
SMEM_META_EXIT = 4
# The live length a certified merge has to see the histogram sum to. In LDS rather
# than an SSA value because it is written by the region that knows the count and
# read by the re-read loop, which that value would not dominate.
SMEM_META_TOTAL = 5
# The parts this workgroup owns, as a bitmask; 0 when it arrived to find its own
# part taken.
SMEM_META_OWNED = 6
# tid 0's read of a merge wait's progress, so the whole workgroup leaves together.
SMEM_META_POLL = 7
# The parts a pass-0 wait just took over; free until the exit reuses the slot.
SMEM_META_STOLEN = SMEM_META_EXIT
# The parts still unclaimed when a pass-0 wait last tried to take one. Multi-part
# rows only, so it shares slot 8 with the short tier.
SMEM_META_FREE = 8

# Compact candidate buffer, one region per row in `scratch`. Entry i is the pair
# (column, twiddled key), so the later passes read a candidate without touching
# the row.
COMPACT_COL = 0
COMPACT_KEY = 1

# Short-tier one-workgroup metadata reuses the same 8-int LDS block after zeroing.
SMEM_META_SHORT_FIRST_ABOVE = 0
SMEM_META_SHORT_FIRST_THRESHOLD = 1
SMEM_META_SHORT_SECOND_ABOVE = 2
SMEM_META_SHORT_SECOND_THRESHOLD = 3
SMEM_META_SHORT_THIRD_ABOVE = 4
SMEM_META_SHORT_THIRD_THRESHOLD = 5
SMEM_META_SHORT_FRONT_COUNT = 6
SMEM_META_SHORT_BACK_COUNT = 7
# Size of the boundary bucket each of the first two passes settled on. When it
# equals the count still needed, the whole bucket is the rest of the top k.
SMEM_META_SHORT_FIRST_LEN = 8
SMEM_META_SHORT_SECOND_LEN = 9
SMEM_META_SLOTS = 10
# Candidates the short tier found in its first boundary bucket, stored or not.
SMEM_META_SHORT_CAND_COUNT = SMEM_META_SLOTS
# Under `ordered_bitmap`: keys equal to the k-th. When that is the count still needed,
# the top k is unique.
SMEM_META_SHORT_THIRD_LEN = SMEM_META_SHORT_CAND_COUNT + 1

# `s_run`, this workgroup's running output counts.
# Where the current tile's selected / tied outputs start.
SMEM_RUN_TILE_SELECTED = 0
SMEM_RUN_TILE_TIED = 1
# Selected / tied totals of the parts before this one.
SMEM_RUN_PART_SELECTED = 2
SMEM_RUN_PART_TIED = 3
# This part's own selected / tied totals.
SMEM_RUN_SELECTED = 4
SMEM_RUN_TIED = 5
# Compact only: candidates this part wrote, and whether its slice overflowed.
SMEM_RUN_COMPACT_COUNT = 6
SMEM_RUN_COMPACT_SPILLED = 7


# --- the host-side rule -----------------------------------------------------
#
# Everything below picks the launch width and path from the batch shape alone.
# Every number was measured against this kernel, so callers take them from
# `decode_adaptive_config` rather than choosing their own.

PARTS_CAP = 32
# A row shorter than this reads its candidates from the row, not the buffer.
# Fitted jointly with `MEASURED_PARTS`; neither can be re-fitted alone.
COMPACT_MIN = ((32, 262144), (1, 1048576))

# Per part, the row length past which compacting pays when the bound overstates the row.
COMPACT_ROW_PER_PART = 10240

COMPACT_SLICE = 40960
"""Past 32 rows, the slice length a part needs before compacting it pays.

There a row has at most four parts, so the floor moves from the row
(`COMPACT_MIN`) onto each part's slice.
"""
# Unordered: a lower `COMPACT_SLICE`, so 64-row batches compact from 128K columns.
WIDE_COMPACT_SLICE = 32768
# Unordered: from this width a batch of at most 32 rows takes every CU.
WIDE_GRID_MIN_W = 131072

# parts = sqrt(c2 * seq / (c1 * rows)); only the ratio decides a width. Fitted
# with the barrier polling monotonically and acquiring once.
PARTS_C1 = {False: 187.979e-3, True: 153.875e-3}
PARTS_C2 = {False: 1.87979e-3, True: 464.695e-6}

# The measured best width per (rows, seq), read at every admitted k. A table
# because no smooth model reproduces it; off the grid the square root above runs,
# which is poor at narrow rows. (32, 32768) only sets the launch width, since its
# rows are all short-tier; keep it, or the fallback widens and recompiles.
MEASURED_PARTS = {
    (1, 32768): 8,
    (1, 65536): 16,
    (1, 131072): 32,
    (1, 262144): 32,
    (1, 1048576): 32,
    (2, 32768): 8,
    (2, 65536): 16,
    (2, 131072): 32,
    (2, 262144): 32,
    (2, 1048576): 32,
    (4, 32768): 8,
    (4, 65536): 16,
    (4, 131072): 16,
    (4, 262144): 24,
    (4, 1048576): 32,
    (8, 32768): 8,
    (8, 65536): 16,
    (8, 131072): 16,
    (8, 262144): 24,
    (8, 1048576): 24,
    (16, 32768): 8,
    (16, 65536): 8,
    (16, 131072): 12,
    (16, 262144): 14,
    (16, 1048576): 14,
    (32, 32768): 2,
    (32, 65536): 6,
    (32, 131072): 7,
    (32, 262144): 6,
    (32, 1048576): 7,
}
# Only `decode_adaptive_config`'s default k; the table is read at every k.
MEASURED_PARTS_K = 2048

WIDE_SPLIT_WORK = 28416
"""Elements a split must take off a row's critical path to pay for its barrier.

Splitting G ways removes seq*(G-1)/G; below this, past 32 rows, the row runs alone.
"""

# The CU count the tables were fitted at. A default, not a device read: the
# caller passes `get_cu_num_device()`, as the gate does.
FITTED_CU = 256


def decode_adaptive_grid(
    rows: int, want: int, seq: int | None = None, cu_count: int = FITTED_CU
) -> int:
    """The launch width, from the batch size and the width the row wants.

    A narrowed width is odd so each row starts on the next XCD while its parts stay
    contiguous. Overshooting `cu_count` leaves parts for a waiting peer to take
    over, which is correct but slower. Always pass
    `seq`; without it a short row past 32 rows takes a split it should not.
    """
    widest = min(32, cu_count // max(1, rows))
    if widest < 2:
        return 1
    grid = (
        widest if want >= widest else max(3, widest - 1 if widest % 2 == 0 else widest)
    )
    if (
        seq is not None
        and rows > 32
        and grid > 1
        and seq * (grid - 1) <= WIDE_SPLIT_WORK * grid
    ):
        return 1
    return grid


def decode_compact_uses_buffer(rows: int, seq: int) -> bool:
    """`COMPACT_MIN` read as a floor on the row. The width table is fitted to it."""
    floor = next(f for at, f in COMPACT_MIN if rows >= at)
    return seq >= floor


def decode_compact_compacts(
    rows: int, seq: int, parts: int, short_max: int, slice_len: int = COMPACT_SLICE
) -> bool:
    """Whether the passes behind the first read candidates back from the buffer.

    `COMPACT_MIN` on the row up to 32 rows, `COMPACT_SLICE` on each part past it;
    the short tier keeps no buffer. `decode_adaptive_want` must keep reading
    `decode_compact_uses_buffer` instead, the floor the width table was fitted on.
    """
    if seq <= short_max:
        return False
    if rows > 32:
        return seq >= slice_len * parts
    return decode_compact_uses_buffer(rows, seq)


def decode_adaptive_want(rows: int, seq: int) -> int:
    """The width the row wants, before the grid gets a say."""
    if (rows, seq) in MEASURED_PARTS:
        return MEASURED_PARTS[(rows, seq)]
    compact = decode_compact_uses_buffer(rows, seq)
    ratio = PARTS_C2[compact] / PARTS_C1[compact]
    # Floored at two: a row that wants one workgroup is already on the short tier.
    return max(2, min(PARTS_CAP, round(math.sqrt(ratio * seq / rows))))


def decode_adaptive_parts(rows: int, seq: int, cu_count: int = FITTED_CU) -> int:
    """How many of the grid's workgroups per row actually take part."""
    want = decode_adaptive_want(rows, seq)
    return min(decode_adaptive_grid(rows, want, seq, cu_count), want)


SHORT_MAX_BASE, SHORT_MAX_SLOPE, SHORT_MAX_CAP = 28416, 160, 40960


@dataclass(frozen=True)
class OverFusedPlan:
    """One arch's fused short tier for rows past one a CU."""

    cap: int  # LDS candidate slots; two workgroups a CU must still fit
    fused_max_k: int  # largest k whose 4k-slot fill fits the LDS beside the histograms
    defer_min_k: int  # k from which the fill defers its first steps
    reach: tuple[
        tuple[int, int], ...
    ] = ()  # (k at most, short_max) once the fill compacts
    wide_cap: int = (
        0  # LDS candidate slots one workgroup a CU holds beside both histograms
    )


# Fitted per arch on the full A1-A4 grid; a missing arch keeps the plain short tier.
OVER_FUSED = {
    "gfx950": OverFusedPlan(
        8192, 4096, 2048, ((1024, 1 << 20), (2048, 262144), (4096, 262144)), 16384
    ),
    "gfx942": OverFusedPlan(4096, 1024, 1024, wide_cap=4096),
}
OVER_FUSED_MIN_W = 32768
OVER_FUSED_SHORT = 131072
# A deferred fill keeps about 2k candidates, so the cap must hold that many.
OVER_FUSED_CANDS_PER_K = 2
# Two 1024-thread workgroups a CU leave 64 VGPRs, which two vec-loads a step fit.
OVER_FUSED_WAVES, OVER_FUSED_VECS = 8, 2
OVER_FUSED_DEFER = 2
# From this k the fill defers half the row (all of it past HALF_FULL without compaction).
OVER_FUSED_HALF_MIN_K, OVER_FUSED_HALF_SHORT, OVER_FUSED_HALF_FULL = (
    4096,
    262144,
    163840,
)
# Past this width the fill drops stored candidates below each new bound, and from
# UPDATE_MIN_K also moves the bound every UPDATE steps.
OVER_FUSED_COMPACT, OVER_FUSED_COMPACT_MIN_W = 4096, 131073
OVER_FUSED_UPDATE, OVER_FUSED_UPDATE_MIN_K = 4, 4096
# Rows up to one a CU: the fused short tier skips the re-read, so it outruns a split row
# further the fewer parts that row gets, and a build whose whole width it covers drops the
# long path and reaches further still.
SHORT_FUSED_SLOPE, SHORT_BUILD_SLOPE = 560, 600
# Unordered rows up to this stay on one workgroup while k is at most the second value: a
# 32K row split eight ways pays more in barriers than it saves.
UNORDERED_SHORT_FLOOR, UNORDERED_SHORT_FLOOR_K = 33536, 1024
# Under `ArchRules.full_vecs`, a fused short build at one row a CU takes two vec-loads a step.
FULL_VECS_MAX_K, FULL_VECS_MIN_W, FULL_VECS_MAX_W = 512, 65536, 262144
# Past 32 rows a compacting row up to `alone_max` runs on one part, since its split would
# save less than the barrier costs. Two-wide grids by `ordered`; wider ones keep a part only
# while it takes ALONE_SPLIT_WORK off the row.
ALONE_MAX_TWO_WIDE = {False: 65536, True: 98304}
ALONE_SPLIT_WORK = 28416
# An ordered compacting row past 32 rows stays on one part up to here on any split grid,
# where the cross-part exchange costs more than the parts save.
ALONE_ORDERED_COMPACT_MAX = 49152


@dataclass(frozen=True)
class ArchRules:
    """The plan rules one arch measured faster with; a missing arch takes none."""

    ordered_fused: bool = (
        False  # ordered rows past one a CU take the over-fused tier too
    )
    full_vecs: bool = False  # see FULL_VECS_MAX_K
    cap_by_k: bool = False  # an unordered row the candidate buffer holds stays short
    ordered_all: bool = False  # every ordered build keeps the ordered short tier


ARCH_RULES = {
    "gfx950": ArchRules(ordered_fused=True),
    "gfx942": ArchRules(full_vecs=True, cap_by_k=True, ordered_all=True),
}
# Where `ordered_all` holds the unfused tier to SHORT_FUSED_MIN_LEN: everywhere unless a
# part measured otherwise, past one row a CU only, or nowhere.
ORDERED_ALL_HOLD = {("gfx942", 228): "past_cu", ("gfx942", 80): "never"}

# Kernel build flags, each measured per card against the build without it: every build
# takes the first set, then its mode's, its arch's in that mode and its part's. The plan
# drops the ones a shape cannot use, and its own choices win over these.
BUILD_FLAGS = ("row_order", "order_wave", "rcp_row")
MODE_BUILD_FLAGS = {
    False: ("short_cand", "short_fused"),
    True: ("narrow_fill", "ordered_short", "ordered_bitmap"),
}
ARCH_BUILD_FLAGS = {
    ("gfx950", False): ("narrow_fill", "fuse_alone", "zero_on_read"),
    ("gfx950", True): ("fuse_alone", "zero_on_read"),
}
# `fuse_alone` was never measured at 80 CUs.
PART_BUILD_FLAGS = {("gfx942", 228): ("fuse_alone",)}


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def decode_adaptive_short_max(rows: int) -> int:
    """The length below which a row runs on the single-workgroup short tier.

    Not `_ONE_WORKGROUP_MAX_ROW_WIDTH`, which is the single-launch path's own
    crossover; do not reconcile the two without re-measuring. k does not enter: the crossover
    barely moves.
    """
    return min(SHORT_MAX_CAP, SHORT_MAX_BASE + _next_pow2(rows) * SHORT_MAX_SLOPE)


def _short_reach(rows: int, slope: int) -> int:
    """`decode_adaptive_short_max` without the cap, at `slope`."""
    return SHORT_MAX_BASE + _next_pow2(rows) * slope


def _unordered_short_max(rows: int, k: int) -> int:
    """The unordered short cut up to one row a CU, before the build's own reach."""
    short_max = _short_reach(rows, SHORT_MAX_SLOPE)
    return (
        max(short_max, UNORDERED_SHORT_FLOOR)
        if k <= UNORDERED_SHORT_FLOOR_K
        else short_max
    )


def _short_build_reach(rows: int, seq: int) -> int:
    """How far a fused short build reaches, further when it covers the whole buffer."""
    build = _short_reach(rows, SHORT_BUILD_SLOPE)
    return build if seq <= build else _short_reach(rows, SHORT_FUSED_SLOPE)


def _build_flags(
    arch: str | None, cu_count: int, rows: int, ordered: bool
) -> dict[str, bool]:
    """The measured build flags a shape can use, as kernel keywords."""
    flags = dict.fromkeys(
        (
            *BUILD_FLAGS,
            *MODE_BUILD_FLAGS[ordered],
            *ARCH_BUILD_FLAGS.get((arch, ordered), ()),
            *PART_BUILD_FLAGS.get((arch, cu_count), ()),
        ),
        True,
    )
    # Past one workgroup per CU, the fused short pass's registers cost the occupancy,
    # and only there do the narrow fill's extra barriers pay back. The ordered short
    # tier slows every row there, long ones too. Only there do two rows share a CU,
    # which is what the row order spreads.
    if rows > cu_count:
        dropped = ("short_fused", "ordered_short", "ordered_bitmap")
    else:
        dropped = ("narrow_fill", "row_order", "order_wave")
    # The reciprocal row index is exact below 2**21 rows only.
    if rows >= 1 << 21:
        dropped += ("rcp_row",)
    for flag in dropped:
        flags.pop(flag, None)
    return flags


def decode_adaptive_alone_max(
    rows: int, grid: int, short_max: int, ordered: bool, compact: bool
) -> int:
    """The longest row a launch runs on one part; without `compact` one part re-reads the row."""
    if rows <= 32 or grid < 2 or not compact:
        return short_max
    if grid == 2:
        return max(short_max, ALONE_MAX_TWO_WIDE[ordered])
    return max(short_max, ALONE_SPLIT_WORK * grid // (grid - 1))


def decode_adaptive_certificate(seq: int, parts: int) -> bool:
    """Whether pass 0 settles its digit from the histogram's own total.

    Trades the contended arrival counter for a fixed 2048-bin uncached re-read.
    """
    if seq >= 65536:
        return True
    return seq >= 32768 and parts >= 4


@dataclass(frozen=True)
class DecodeAdaptiveConfig:
    """One shape's build and launch plan, so the host recomputes none of it."""

    kw: dict[str, Any]  # create_topk_per_row_decode_adaptive_kernel keywords
    grid: int
    parts: int
    short_max: int
    compact: bool
    scratch_slots: int  # 0 when the build keeps no candidate buffer
    # Under `compact`, a row shorter than this reads the row, not the buffer.
    compact_min: int = 0
    # Rows up to this run on one part; above `short_max` only under `alone_parts`.
    alone_max: int = 0

    @property
    def parts_magic(self) -> int:
        """ceil(2**32 / parts) as a signed int32, which the kernel divides by."""
        if self.parts < 2:
            return 0
        magic = -(-(1 << 32) // self.parts)
        return magic - (1 << 32) if magic >= 1 << 31 else magic


def decode_adaptive_config(
    rows: int,
    seq: int,
    k: int = MEASURED_PARTS_K,
    *,
    short_max: int | None = None,
    ordered: bool = True,
    early_stop: bool = True,
    cu_count: int = FITTED_CU,
    arch: str | None = None,
) -> DecodeAdaptiveConfig:
    """Everything `create_topk_per_row_decode_adaptive_kernel` and its launch need.

    Pass `cu_count` and `arch` for the device that will run it: the tiers past the fitted
    short cap, the plan rules and the build flags are all chosen per arch and part. Only
    `kw` keys the build; `grid`, `parts`, `short_max` and `alone_max` are launch arguments.
    """
    if seq >= 1 << 29:
        raise ValueError(f"seq must be below 2**29 for parts_magic, got {seq}")
    rules = ARCH_RULES.get(arch, ArchRules())
    want = decode_adaptive_want(rows, seq)
    if not ordered and rows <= 32 and seq >= WIDE_GRID_MIN_W:
        want = PARTS_CAP
    grid = decode_adaptive_grid(rows, want, seq, cu_count)
    parts = min(grid, want)
    plan = OVER_FUSED.get(arch)
    # The ordered emit marks columns from the fill's candidates, so it needs the fused fill.
    over = (
        plan is not None
        and (not ordered or (rules.ordered_fused and k <= plan.fused_max_k))
        and rows > cu_count
        and seq >= OVER_FUSED_MIN_W
        and plan.cap >= OVER_FUSED_CANDS_PER_K * k
    )
    if over:
        half = k >= OVER_FUSED_HALF_MIN_K
        over_compact = seq >= OVER_FUSED_COMPACT_MIN_W
        reach = OVER_FUSED_HALF_SHORT if half else OVER_FUSED_SHORT
        if over_compact:
            reach = next((r for at, r in plan.reach if k <= at), reach)
    # Up to one row a CU, at every k whose fill fits the LDS beside the histograms.
    fused_reach = plan is not None and rows <= cu_count and k <= plan.fused_max_k
    reach_cut = fused_reach and short_max is None
    if short_max is None:
        short_max = decode_adaptive_short_max(rows)
        if reach_cut and not ordered:
            short_max = _unordered_short_max(rows, k)
        if over:
            short_max = max(short_max, reach)
        # An unordered row no bigger than the candidate buffer (8 B a slot, 4 B an element)
        # gains nothing from compacting, so it stays on the short tier.
        if rules.cap_by_k and not fused_reach and not ordered:
            by_k = min(_short_reach(rows, SHORT_MAX_SLOPE), 2 * COMPACT_CAP_MULT * k)
            short_max = max(short_max, by_k)
    # An unordered row on one part keeps in LDS what the long path's buffer would, so it
    # stays on the fused short tier at any length.
    wide = (
        fused_reach
        and not ordered
        and parts == 1
        and seq > short_max
        and seq >= SHORT_FUSED_MIN_LEN
        and plan.wide_cap >= COMPACT_CAP_MULT * k
    )
    if wide:
        short_max = seq
    compact = decode_compact_compacts(
        rows, seq, parts, short_max, COMPACT_SLICE if ordered else WIDE_COMPACT_SLICE
    )
    alone_max = decode_adaptive_alone_max(rows, grid, short_max, ordered, compact)
    if ordered and compact and grid > 1 and rows > 32:
        alone_max = max(alone_max, ALONE_ORDERED_COMPACT_MAX)
    # Unordered rows that would run on one part anyway take the fused short tier instead,
    # with the wide cap where it fits.
    if fused_reach and not ordered and seq > short_max and alone_max > short_max:
        short_max = min(alone_max, seq)
        wide = plan.wide_cap >= COMPACT_CAP_MULT * k
        if seq <= short_max:
            grid = parts = 1
            compact = False
    # The launch shape stays the one the fitted reach chose; only the per-row cut moves.
    if reach_cut and not ordered:
        short_max = max(short_max, _short_build_reach(rows, seq))
    elif reach_cut:
        # Writing a unique top k through the bitmap makes the ordered tier as fast as the
        # unordered one, so it reaches as far, up to the bitmap's columns.
        unordered = max(_unordered_short_max(rows, k), _short_build_reach(rows, seq))
        ordered_reach = min(unordered, ORDERED_BITMAP_COLS)
        if ordered_reach > short_max:
            short_max = ordered_reach
            if seq <= short_max:
                grid = parts = 1
                compact = False
    alone_max = max(alone_max, short_max) if grid > 1 else short_max
    kw = {
        "single_workgroup": grid == 1,
        # Not "auto" when every row fits: at one part the cooperating path folds
        # away at compile time and "auto" has nowhere to send a long row.
        "tier_mode": "short" if seq <= short_max else "auto",
        "ordered": ordered,
    }
    # Every build reaches it under `compact` too: unordered short rows on the short
    # tier, ordered ones on the rows that keep no buffer.
    if early_stop:
        kw["early_stop"] = True
    if decode_adaptive_certificate(seq, parts):
        kw["histogram_certificate"] = True
    if compact:
        kw["compact"] = True
    if alone_max > short_max and seq > short_max:
        kw["alone_parts"] = True
    if over:
        fused = k <= plan.fused_max_k
        kw.update(short_cand=True, short_fused=fused, waves_per_eu=OVER_FUSED_WAVES)
        if ordered:
            kw.update(ordered_short=True, ordered_bitmap=True, bitmap_chunks=True)
        # Room for twice what an undeferred fill keeps, or the whole budget to compact in.
        kw["short_cap"] = (
            plan.cap
            if over_compact
            else min(plan.cap, max(SHORT_CAND_CAP, 2 * SHORT_FUSED_CANDS_PER_K * k))
        )
        if fused:
            kw["short_vecs"] = OVER_FUSED_VECS
            if half:
                kw["short_defer"] = -1 if over_compact else -OVER_FUSED_HALF_FULL
            elif k >= plan.defer_min_k:
                kw["short_defer"] = OVER_FUSED_DEFER
            if over_compact:
                kw["short_compact"] = min(OVER_FUSED_COMPACT, plan.cap // 2)
                if k >= OVER_FUSED_UPDATE_MIN_K:
                    kw["short_update"] = OVER_FUSED_UPDATE
    if fused_reach:
        # A buffer narrower than SHORT_FUSED_MIN_LEN has no row that fuses.
        fuse = seq >= SHORT_FUSED_MIN_LEN
        kw["short_fused"] = fuse
        if fuse:
            kw["short_cand"] = True
            if k > SHORT_FUSED_MAX_K and not over:
                kw["short_cap"] = SHORT_FUSED_CANDS_PER_K * k
            if wide:
                kw["short_cap"] = max(
                    kw.get("short_cap", SHORT_CAND_CAP), COMPACT_CAP_MULT * k
                )
            if (
                rules.full_vecs
                and not over
                and rows >= cu_count
                and k <= FULL_VECS_MAX_K
                and FULL_VECS_MIN_W <= seq <= FULL_VECS_MAX_W
            ):
                kw["short_vecs"] = OVER_FUSED_VECS
        if ordered:
            kw.update(ordered_short=True, ordered_bitmap=True)
    # The ordered short tier on every ordered build, past one row a CU too, held to
    # SHORT_FUSED_MIN_LEN where it does not fuse; ORDERED_ALL_HOLD says where it holds.
    if rules.ordered_all and ordered:
        if "ordered_short" not in kw:
            kw.update(ordered_short=True, ordered_bitmap=True)
        hold = ORDERED_ALL_HOLD.get((arch, cu_count), "always")
        hold = hold == "always" or (hold == "past_cu" and rows > cu_count)
        if (
            hold
            and not kw.get("short_fused")
            and min(short_max, seq) > SHORT_FUSED_MIN_LEN
        ):
            kw["ordered_all"] = True
    # Below a row a CU the next step's registers cost more than its early loads save.
    if kw.get("short_fused") and rows >= cu_count:
        kw["short_prefetch"] = True
    kw = {**_build_flags(arch, cu_count, rows, ordered), **kw}
    # Up to 32 rows a row compacts from COMPACT_ROW_PER_PART per part, capped at the
    # floor that compacts this build so a row as long as the bound still does. Past
    # 32 rows compacting already pays above `short_max`.
    compact_min = short_max + 1
    if rows <= 32:
        build_floor = next(f for at, f in COMPACT_MIN if rows >= at)
        compact_min = max(compact_min, min(COMPACT_ROW_PER_PART * parts, build_floor))
    scratch_slots = decode_scratch_slots(rows, compact, COMPACT_CAP_MULT * k)
    # The fused fill gives each part of a multi-part row a whole candidate cap.
    if compact and grid > 1 and seq > short_max:
        scratch_slots *= parts
    return DecodeAdaptiveConfig(
        kw=kw,
        grid=grid,
        parts=parts,
        short_max=short_max,
        compact=compact,
        scratch_slots=scratch_slots,
        compact_min=compact_min,
        alone_max=alone_max,
    )


CONTROL_ROW_SLOTS = COUNTER_SLOTS + NUM_PASSES * NUM_BUCKETS


def decode_control_slots(num_rows: int) -> int:
    """int32 slots of the control buffer, which every launch leaves all zero."""
    return int(num_rows) * CONTROL_ROW_SLOTS


def decode_scratch_slots(num_rows: int, compact: bool, compact_cap: int) -> int:
    """int32 slots of the candidate buffer, (column, key) pairs per row."""
    return int(num_rows) * 2 * int(compact_cap) if compact else 0


@cache
def create_topk_per_row_decode_adaptive_kernel(
    top_k: int,
    *,
    single_workgroup: bool = False,
    tier_mode: Literal["auto", "short"] = "auto",
    early_stop: bool = False,
    ordered: bool = False,
    compact: bool = False,
    histogram_certificate: bool = False,
    packed_rows: bool = False,
    short_cand: bool = False,
    short_fused: bool = False,
    narrow_fill: bool = False,
    ordered_short: bool = False,
    ordered_bitmap: bool = False,
    row_order: bool = False,
    order_wave: bool = False,
    short_cap: int = 0,
    waves_per_eu: int = 0,
    short_vecs: int = 0,
    short_defer: int = 0,
    short_compact: int = 0,
    short_update: int = 0,
    bitmap_chunks: bool = False,
    short_prefetch: bool = False,
    alone_parts: bool = False,
    ordered_all: bool = False,
    fuse_alone: bool = False,
    zero_on_read: bool = False,
    rcp_row: bool = False,
    write_values: bool = False,
) -> Any:
    """Build a launcher selecting the Top-K largest values' column indices per decode
    row, matching torch.topk by value -- an unordered set by default, ascending with
    deterministic tie-breaking under ``ordered``. The launcher is cached.

    Prefer `decode_adaptive_config` to choosing these by hand; it answers every knob
    from the shape. Constraints a caller can otherwise get wrong:

    - `early_stop` is silently dropped from the multi-block tiers under `compact`,
      where the last pass reads the candidate buffer rather than the row, but
      for ordered rows short enough to keep no buffer. The short tier takes it
      whenever it is compiled in.
    - `single_workgroup` builds launch one workgroup per row whatever
      `blocks_per_row` says; others take it in [2, 32] and `long_parts` in
      [2, blocks_per_row], with `parts_magic` from `DecodeAdaptiveConfig`; the
      division it stands for is exact only while `width` < 2**29.
    - `packed_rows` reads row r from element row_starts[r] of a flat input, with
      `width` then the plane's; otherwise row_starts is not read.
    - `short_cand` through `rcp_row` are what `decode_adaptive_config` measured per arch
      and shape; a positive `short_defer` must be a power of two, and `rcp_row` is exact
      below 2**21 rows only.
    - `alone_parts` runs rows up to the launch's `alone_max`, which is at least
      `short_max`, on one part of the cooperating path; without it `alone_max` is not read.
    - `write_values` also writes each index's logit to `values`, -inf where the index
      is -1; without it `values` is not read.

    The module docstring describes what each tier, the candidate buffer and the
    histogram certificate actually do.
    """
    if tier_mode not in ("auto", "short"):
        raise ValueError(f"tier_mode must be auto or short, got {tier_mode!r}")

    # ordered=True drops the short tier, whose emit is unordered, unless
    # `ordered_short` gives it a column-order one; `ordered_bitmap` writes a unique top
    # k through a column bitmap instead, which reaches as far as the unordered tier.
    ordered_short = bool(ordered_short) and ordered
    ordered_bitmap = bool(ordered_bitmap) and ordered_short
    # `bitmap_chunks` walks the bitmap one histogram's worth of columns at a time, and
    # cuts ties by column over the candidates, so a fused row of any length emits from LDS.
    bitmap_chunks = bool(bitmap_chunks) and ordered_bitmap
    if bitmap_chunks:
        ordered_reach = BITMAP_CHUNKS_MAX_COLS
    elif ordered_bitmap:
        ordered_reach = ORDERED_BITMAP_COLS
    else:
        ordered_reach = ORDERED_SHORT_MAX
    short_tier = not ordered or ordered_short
    # The short tier reads the row on every pass, so it can stop after any pass whose
    # boundary bucket falls whole.
    short_early_stop = bool(early_stop) and short_tier
    meta_slots = SMEM_META_SLOTS if short_early_stop else SMEM_META_FREE + 1
    # The short tier keeps its first boundary bucket in LDS for the passes after it,
    # and with `short_fused` fills them in its first pass against the running k-th bucket.
    short_cand = bool(short_cand) and short_tier
    cand_cap = short_cap or SHORT_CAND_CAP
    # An ordered walk re-reads the row anyway; only the bitmap emits from the candidates.
    # With `short_cap` the config has already checked that the fill fits.
    short_fused = (
        bool(short_fused)
        and short_cand
        and (top_k <= SHORT_FUSED_MAX_K or bool(short_cap))
        and (not ordered or ordered_bitmap)
    )
    short_prefetch = bool(short_prefetch) and short_fused
    # Unfused, every pass re-reads the row, which stays cheap only this short.
    ordered_all = bool(ordered_all) and ordered_short and not short_fused
    ordered_all = ordered_all and ordered_reach > SHORT_FUSED_MIN_LEN
    if ordered_all:
        ordered_reach = SHORT_FUSED_MIN_LEN
    fused_vecs = short_vecs or SHORT_FUSED_VECS
    if short_defer > 0 and short_defer & (short_defer - 1):
        raise ValueError(f"short_defer must be a power of two, got {short_defer}")
    if short_cand:
        meta_slots = SMEM_META_SHORT_CAND_COUNT + 1
    if ordered_bitmap:
        meta_slots = SMEM_META_SHORT_THIRD_LEN + 1
    # Rows below `compact_min` read the row rather than the candidate buffer:
    # ordered short rows at one part, and any row the bound overstates.
    short_rows_read_row = compact and tier_mode == "auto"
    # Early stop replaces the last pass with one row walk, so it needs that pass to
    # be reading the row: under `compact` it reads the candidate buffer instead,
    # except on the ordered short rows, which alone take it there.
    early_stop = early_stop and (not compact or short_rows_read_row)
    ordered_early_stop = early_stop and ordered
    # Ordered rows that keep a candidate buffer take the early stop too; the emit
    # then compares buffered keys by the prefix the row settled.
    buffer_early_stop = ordered_early_stop and compact
    # Unordered rows that keep a candidate buffer take it too, emitting from the buffer.
    compact_early = early_stop and compact and not ordered
    # At one block per row "auto" cannot tell a short row from a row the grid could
    # only give one workgroup: `active_parts` folds to a compile-time one either
    # way, so a long row has nowhere to go but the single-workgroup tier. Only
    # there is the length read at runtime; every other build keeps its
    # cooperating path fixed at compile time. An ordered short row is also held to
    # `ordered_reach`, so it is always read at runtime.
    alone_parts = bool(alone_parts) and tier_mode == "auto" and not single_workgroup
    short_tier_by_len = short_tier and (
        ordered_short or (tier_mode == "auto" and (single_workgroup or alone_parts))
    )
    block_threads = BLOCK_THREADS
    red_slots = (block_threads + WARP_SIZE - 1) // WARP_SIZE
    num_passes = NUM_PASSES
    num_buckets = NUM_BUCKETS
    # Pass 0 settles the digit that defines a candidate, so pass 1 is the earliest
    # that can fill the buffer; every pass after it reads the buffer instead of the row.
    compact_fill_pass = 1

    def certified_pass(pass_id: int) -> bool:
        """Whether this pass's merge can prove its own completion.

        A pass histograms exactly the count its predecessor settled on, so the
        conservation argument carries past pass 0. The candidate buffer is what
        ends it: from the pass after the fill, a part whose slice overflowed
        histograms its row slice instead of its candidates, and the row's total is
        then no longer the count anyone expects. An overflowing part at the fill
        itself still counts every candidate it found, it just cannot store them
        all, so the fill's histogram is conserved and the fill can certify.
        """
        if not histogram_certificate:
            return False
        if not compact:
            return True
        return pass_id <= compact_fill_pass

    def barrier_token_for(pass_id: int) -> int:
        # The token a pass waits on is a count of the barriers actually reached,
        # not of the passes behind it: a certified pass never arrives, so it must
        # not advance the counter the uncertified ones agree on.
        return 1 + sum(not certified_pass(q) for q in range(pass_id))

    # The emit waits behind every barrier the passes reached, for the same reason.
    emit_barrier_token = 1 + sum(not certified_pass(q) for q in range(num_passes))

    compact_cap = COMPACT_CAP_MULT * top_k if compact else 0
    scratch_row_slots = 2 * compact_cap
    # Pass 0 fills the buffer against the running k-th bucket, so pass 1 reads no row.
    fused_fill = compact
    fuse_alone = bool(fuse_alone) and fused_fill
    fuse_min_vblks = FUSED_MIN_SLICE_K * top_k // LOAD_VEC
    fuse_alone_vblks = FUSED_MIN_SLICE_ALONE_K * top_k // LOAD_VEC
    # A build whose rows all take the short tier runs no pass.
    zero_on_read = bool(zero_on_read) and not (
        short_tier
        and not short_tier_by_len
        and (tier_mode == "short" or single_workgroup)
    )
    # The choose zeroes the bin pair each thread reads, which is every bin only here.
    assert not zero_on_read or num_buckets == 2 * block_threads
    # A row whose parts all read the row certifies the passes past the fill at runtime.
    # It acts only on split rows, which a one-part build never has.
    rt_cert = (
        ordered
        and histogram_certificate
        and short_rows_read_row
        and not single_workgroup
    )
    # A row that certifies every pass at runtime reaches only the emit's barrier.
    read_emit_token = barrier_token_for(compact_fill_pass + 1)
    # Each part then owns a whole `compact_cap`, since its writes do not shrink with
    # its share of the row; a row takes `long_parts` of them.
    part_strided_scratch = fused_fill and not (single_workgroup or tier_mode == "short")
    # One-wide compact builds halve the fill's step, for a second workgroup a CU.
    narrow_fill = bool(narrow_fill) and compact and single_workgroup
    fill_vecs = NARROW_FILL_VECS if narrow_fill else COMPACT_FILL_VECS
    # A one-wide launch runs a CU's rows side by side, so it takes long rows first.
    row_order = bool(row_order) and single_workgroup
    order_wave = bool(order_wave) and row_order
    order_slots = block_threads + 3 * red_slots + 1
    # `s_run` per part: a workgroup that takes over parts keeps each one's counts.
    run_slots = 8 if compact else 6
    run_parts = 1 if (single_workgroup or tier_mode == "short") else PARTS_CAP

    kernel_name = (
        f"topk_per_row_decode_adaptive_k{top_k}"
        f"{'_g1' if single_workgroup else ''}"
        f"_{tier_mode}"
        f"{'_1wg' if short_tier else ''}"
        f"{'_es' if early_stop else ''}"
        f"{'_ses' if short_early_stop else ''}"
        f"{'_ord' if ordered else ''}"
        f"{'_compact' if compact else ''}"
        f"{'_cert' if histogram_certificate else ''}"
        f"{'_packed' if packed_rows else ''}"
        f"{'_sc' if short_cand else ''}"
        f"{'_sf' if short_fused else ''}"
        f"{'_nf' if narrow_fill else ''}"
        f"{'_os' if ordered_short else ''}"
        f"{'_ob' if ordered_bitmap else ''}"
        f"{'_bmc' if bitmap_chunks else ''}"
        f"{'_lo' if row_order else ''}"
        f"{'_ow' if order_wave else ''}"
        f"{'_pf' if short_prefetch else ''}"
        f"{'_al' if alone_parts else ''}"
        f"{'_oa' if ordered_all else ''}"
        f"{'_fa' if fuse_alone else ''}"
        f"{'_zr' if zero_on_read else ''}"
        f"{'_rr' if rcp_row else ''}"
        f"{'_val' if write_values else ''}"
        f"{f'_cap{short_cap}' if short_cap else ''}"
        f"{f'_wpe{waves_per_eu}' if waves_per_eu else ''}"
        f"{f'_v{short_vecs}' if short_vecs else ''}"
        f"{f'_d{short_defer}' if short_defer > 0 else ''}"
        f"{'_dq' if short_defer == -1 else ''}"
        f"{f'_dh{-short_defer}' if short_defer < -1 else ''}"
        f"{f'_cmp{short_compact}' if short_compact else ''}"
        f"{f'_upd{short_update}' if short_update else ''}"
    )

    @fx.struct
    class SharedStorage:
        s_hist: fx.Array[fx.Int32, num_buckets, 16]
        s_scan: fx.Array[fx.Int32, red_slots * 2, 16]
        s_meta: fx.Array[fx.Int32, meta_slots, 16]
        # 0..5 ordered emit carry / run bases; 6..7 compact append carry / overflow
        s_run: fx.Array[fx.Int32, run_parts * run_slots, 16]
        s_own_hist: fx.Array[fx.Int32, num_buckets if ordered else 1, 16]
        if short_cand:
            s_cand_key: fx.Array[fx.Int32, cand_cap, 16]
            s_cand_col: fx.Array[fx.Int32, cand_cap, 16]
        if row_order:
            # Row lengths, then per-wave max, min and long-row count, then the chosen row.
            s_order: fx.Array[fx.Int32, order_slots, 16]

    @flyc.kernel(name=kernel_name, known_block_size=[block_threads, 1, 1])
    def topk_per_row_decode_adaptive_kernel(
        logits: fx.Tensor,
        next_n: fx.Int32,
        seq_lens: fx.Tensor,
        row_starts: fx.Tensor,
        indices: fx.Tensor,
        values: fx.Tensor,
        control: fx.Tensor,
        scratch: fx.Tensor,
        stride0: fx.Int64,
        width: fx.Int32,
        long_parts: fx.Int32,
        parts_magic: fx.Int32,
        short_max: fx.Int32,
        compact_min: fx.Int32,
        alone_max: fx.Int32,
    ) -> None:
        block_x = gpu.block_id("x")
        block_y = gpu.block_id("y")
        thread_x = gpu.thread_id("x")
        part = fx.Int32(block_x)
        row = fx.Int32(block_y)
        tid = fx.Int32(thread_x)
        tid_idx = fx.Index(thread_x)
        lane = tid % fx.Int32(WARP_SIZE)
        wave = tid // fx.Int32(WARP_SIZE)

        c_zero = fx.Int32(0)
        c_one = fx.Int32(1)
        c_red_slots = fx.Int32(red_slots)
        c_last_wave = fx.Int32(red_slots - 1)
        c_last_lane = fx.Int32(WARP_SIZE - 1)
        c_vec = fx.Int32(LOAD_VEC)
        c_top_k = fx.Int32(top_k)
        c_block_i32 = fx.Int32(block_threads)
        c_bins_i32 = fx.Int32(num_buckets)
        c_sign_bit = fx.Int32(-2147483648)
        c_nan_turn = fx.Int32(0x7FFFFF)  # keys from -inf past the -NaNs
        c_nan_key = fx.Int32(0xFFFFFD)  # every NaN keys at or below; +inf one above
        c_row_ws = fx.Int32(CONTROL_ROW_SLOTS)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        s_hist = lds.s_hist.view(fx.make_layout(num_buckets, 1))
        s_scan = lds.s_scan.view(fx.make_layout((red_slots, 2), (1, red_slots)))
        s_meta = lds.s_meta.view(fx.make_layout(meta_slots, 1))
        s_runs = lds.s_run.view(fx.make_layout((run_parts, run_slots), (run_slots, 1)))
        s_own_hist = lds.s_own_hist.view(
            fx.make_layout(num_buckets if ordered else 1, 1)
        )

        indices_bytes = fx.Int64(gpu.grid_dim.y) * fx.Int64(top_k) * fx.Int64(4)
        indices_buf = ptr_buf_tensor(indices, fx.Int32, num_records_bytes=indices_bytes)
        hist_ptr = lds.s_hist.ptr
        meta_ptr = lds.s_meta.ptr
        if const_expr(short_cand):
            s_cand_key = lds.s_cand_key.view(fx.make_layout(cand_cap, 1))
            s_cand_col = lds.s_cand_col.view(fx.make_layout(cand_cap, 1))
            c_cand_cap = fx.Int32(cand_cap)
        if const_expr(row_order):
            s_order = lds.s_order.view(fx.make_layout(order_slots, 1))

        # Decode row geometry.
        def row_length(r):
            if const_expr(rcp_row):
                # (2r + 1) / (2 next_n) sits at least 1 / (2 next_n) from an integer and
                # the reciprocal errs by under half that while r < 2**21, so the cast
                # truncates exactly; the host keeps larger launches on the divide.
                num = (r * fx.Int32(2) + c_one).to(fx.Float32)
                den = (next_n * fx.Int32(2)).to(fx.Float32)
                inv = fx.Float32(rocdl.rcp(T.f32, den))
                seq_row = fx.Float32(num * inv).to(fx.Int32)
            else:
                seq_row = r // next_n
            slot = r - seq_row * next_n
            seq_len = ptr_buf_tensor(seq_lens, fx.Int32)[seq_row]
            length = seq_len - next_n + slot + c_one
            length = (length > c_zero).select(length, c_zero)
            return (length < width).select(length, width)

        def put_order(at, value):
            s_order[at] = value

        def lengths_spread(row):
            """`longest_first`'s spread test on 63 evenly strided rows, by each wave alone;
            the last lane reads `row`'s length in the same load."""
            c_rows = fx.Int32(gpu.grid_dim.y)
            stride = c_rows // fx.Int32(WARP_SIZE)
            stride = (stride > c_one).select(stride, c_one)
            probe = lane * stride
            own_lane = lane == c_last_lane
            sampled = (probe < c_rows) & ~own_lane
            v = row_length(own_lane.select(row, sampled.select(probe, c_zero)))
            length = fx.Int32(rocdl.readlane(T.i32, v, c_last_lane))
            g_max = fx.coop.warp_reduce(sampled.select(v, c_zero), ReductionOp.MAX)
            g_min = fx.coop.warp_reduce(
                sampled.select(v, fx.Int32(0x7FFFFFFF)), ReductionOp.MIN
            )
            g_max = fx.Int32(rocdl.readfirstlane(T.i32, g_max))
            g_min = fx.Int32(rocdl.readfirstlane(T.i32, g_min))
            return (c_rows <= c_block_i32) & (g_min * fx.Int32(2) < g_max), length

        def rank_rows(row, have, t_len, g_max, at_long, at_row):
            """Workgroup `row`'s row once rows over half of `g_max` go first; `t_len` in LDS."""
            is_long = (have & (t_len * fx.Int32(2) >= g_max)).select(c_one, c_zero)
            incl = fx.coop.warp_inclusive_scan(is_long, ReductionOp.ADD)
            if lane == c_last_lane:
                put_order(at_long + wave, incl)
            gpu.barrier()
            before = c_zero
            total = c_zero
            for w in range_constexpr(red_slots):
                v = s_order[at_long + fx.Int32(w)]
                total = total + v
                before = before + (fx.Int32(w) < wave).select(v, c_zero)
            long_before = before + incl - is_long
            rank = (is_long == c_one).select(long_before, total + tid - long_before)
            if have & (rank == row):
                put_order(at_row, tid)
            gpu.barrier()
            row = fx.Int32(rocdl.readfirstlane(T.i32, s_order[at_row]))
            row_len = fx.Int32(rocdl.readfirstlane(T.i32, s_order[row]))
            return row, row_len

        def longest_first(row, row_len):
            """The row of rank `row` once rows over half the longest go first, index order within each."""
            c_rows = fx.Int32(gpu.grid_dim.y)
            c_big = fx.Int32(0x7FFFFFFF)
            at_max = c_block_i32
            at_min = at_max + c_red_slots
            at_long = at_min + c_red_slots
            at_row = at_long + c_red_slots
            have = tid < c_rows
            t_len = have.select(row_length(have.select(tid, c_zero)), c_zero)
            put_order(tid, t_len)
            w_max = fx.coop.warp_reduce(t_len, ReductionOp.MAX)
            w_min = fx.coop.warp_reduce(have.select(t_len, c_big), ReductionOp.MIN)
            if lane == c_zero:
                put_order(at_max + wave, w_max)
                put_order(at_min + wave, w_min)
            gpu.barrier()
            g_max = c_zero
            g_min = c_big
            for w in range_constexpr(red_slots):
                v_max = s_order[at_max + fx.Int32(w)]
                v_min = s_order[at_min + fx.Int32(w)]
                g_max = (v_max > g_max).select(v_max, g_max)
                g_min = (v_min < g_min).select(v_min, g_min)
            # Similar lengths keep launch order, which costs only the barrier above.
            # Every wave reads the same slots, and the branch is on scalars, so all
            # waves take it or none do.
            g_max = fx.Int32(rocdl.readfirstlane(T.i32, g_max))
            g_min = fx.Int32(rocdl.readfirstlane(T.i32, g_min))
            if const_expr(order_wave):
                # The caller saw a spread in a sample of the rows, and all rows hold it too.
                row, row_len = rank_rows(row, have, t_len, g_max, at_long, at_row)
            else:
                spread = (c_rows <= c_block_i32) & (g_min * fx.Int32(2) < g_max)
                if spread:
                    row, row_len = rank_rows(row, have, t_len, g_max, at_long, at_row)
            return row, row_len

        if const_expr(order_wave):
            spread_rows, row_len = lengths_spread(row)
            # Alike lengths skip the LDS pass and its barriers; the branch is on scalars.
            if spread_rows:
                row, row_len = longest_first(row, row_len)
        else:
            row_len = row_length(row)
            if const_expr(row_order):
                row, row_len = longest_first(row, row_len)
        if const_expr(row_order):
            # Uniform, so the row's buffer descriptors stay in SGPRs.
            row = fx.Int32(rocdl.readfirstlane(T.i32, row))
            row_len = fx.Int32(rocdl.readfirstlane(T.i32, row_len))
        # One view per row, based at the row and sized to its live length, so no
        # stride0 can move the bound and the vec4 tail reads zeros past the row.
        # The base is 64-bit, which keeps a tensor past 4 GiB addressable, and the
        # unit stride is one element because a packed row is only dword-aligned.
        if const_expr(packed_rows):
            row_base = fx.Int64(ptr_buf_tensor(row_starts, fx.Int32)[row])
        else:
            row_base = fx.Int64(row) * fx.Int64(stride0)
        row_vecs = ptr_buf_tensor(
            buf_base_i64(logits) + row_base * fx.Int64(4),
            fx.Float32,
            unit_elems=LOAD_VEC,
            unit_stride=1,
            num_records_bytes=fx.Int64(row_len) * fx.Int64(4),
        )
        row_indices = fx.make_view(
            fx.get_iter(indices_buf) + row * c_top_k, fx.make_layout(top_k, 1)
        )
        if const_expr(write_values):
            values_buf = ptr_buf_tensor(
                values, fx.Float32, num_records_bytes=indices_bytes
            )
            row_values = fx.make_view(
                fx.get_iter(values_buf) + row * c_top_k, fx.make_layout(top_k, 1)
            )
            row_elems = ptr_buf_tensor(
                buf_base_i64(logits) + row_base * fx.Int64(4),
                fx.Float32,
                num_records_bytes=fx.Int64(row_len) * fx.Int64(4),
            )
        row_ws_base = row * c_row_ws
        row_scratch_base = row * fx.Int32(scratch_row_slots)
        if const_expr(part_strided_scratch):
            row_scratch_base = row_scratch_base * long_parts
        row_control_ptr = fx.get_iter(control) + row_ws_base
        row_control = fx.rocdl.make_buffer_tensor(
            fx.make_view(row_control_ptr, fx.make_layout(CONTROL_ROW_SLOTS, 1))
        )
        counters = fx.make_view(
            row_control_ptr,
            fx.make_layout((COUNTER_GROUPS, COUNTER_STRIDE), (COUNTER_STRIDE, 1)),
        )
        counters_buf = fx.rocdl.make_buffer_tensor(counters)
        histograms_layout = fx.make_layout((num_passes, num_buckets), (num_buckets, 1))
        histograms = fx.make_view(
            row_control_ptr + fx.Int32(COUNTER_SLOTS), histograms_layout
        )
        # Based at `control`, not the row: a second row-based descriptor spills SGPRs.
        histograms_buf = fx.make_view(
            fx.get_iter(fx.rocdl.make_buffer_tensor(control))
            + (row_ws_base + fx.Int32(COUNTER_SLOTS)),
            histograms_layout,
        )
        if const_expr(compact):
            # Based at `scratch` for the same reason as `histograms_buf`.
            candidates = fx.make_view(
                fx.get_iter(fx.rocdl.make_buffer_tensor(scratch)) + row_scratch_base,
                fx.make_layout(
                    (compact_cap * (PARTS_CAP if part_strided_scratch else 1), 2),
                    (2, 1),
                ),
            )

        # Active cooperating workgroups per row over the fixed grid (excess blocks
        # return immediately). "auto" picks per row by length; "short" gives every
        # row one part, and so does a one-wide grid, at compile time.
        if const_expr(tier_mode == "short" or single_workgroup):
            active_parts = c_one
        else:  # "auto": pick per row by valid length
            one_part_max = alone_max if alone_parts else short_max
            active_parts = (row_len <= one_part_max).select(c_one, long_parts)
        active_threads = active_parts * c_block_i32
        single_part_active = active_parts == c_one
        if const_expr(ordered_short):
            short_row = (row_len <= short_max) & (row_len <= fx.Int32(ordered_reach))
        elif const_expr(short_tier_by_len):
            short_row = row_len <= short_max
        else:
            short_row = single_part_active

        def div_parts(n):
            """`n // active_parts` for 0 <= n < 2**27, without an integer divide."""
            if const_expr(tier_mode == "short" or single_workgroup):
                return n
            wide = fx.Uint64(fx.Uint32(n)) * fx.Uint64(fx.Uint32(parts_magic))
            quotient = fx.Int32(fx.Uint32(wide >> fx.Uint64(32)))
            return single_part_active.select(n, quotient)

        def active_stride_idx(mult: int = 1):
            """Vec-block stride covering `mult` rounds of the active workgroups."""
            return fx.Index(active_threads * fx.Int32(mult))

        def scan_run_stride_idx(mult: int = 1):
            """Vec-block stride within one workgroup's ordered run."""
            return fx.Index(c_block_i32 * fx.Int32(mult))

        def runtime_stride_idx(step_i32):
            """Vec-block stride for a step chosen at runtime."""
            return lambda mult=1: fx.Index(step_i32 * fx.Int32(mult))

        def counter_ptr(group: int):
            return fx.get_iter(fx.slice(counters, (group, None)))

        # Every index store sits under a dynamic `if` or loop, and a subscript store
        # rebinds its view there; storing through a parameter keeps `row_indices` out.
        def store_value(out, pos, col_i32):
            pad = col_i32 < c_zero
            v = row_elems[pad.select(c_zero, col_i32)]
            out[pos] = pad.select(fx.Float32(float("-inf")), v)

        def store_index(out, pos, col_i32):
            out[pos] = col_i32
            if const_expr(write_values):
                store_value(row_values, pos, col_i32)

        def histogram_ptr(pass_id: int, bin_i32):
            offset = fx.crd2idx((fx.Int32(pass_id), bin_i32), histograms_layout)
            return fx.get_iter(histograms) + fx.get_scalar(offset)

        def ws_poll(ptr, ordering):
            # Volatile, so the spin re-reads the slot rather than a hoisted value;
            # a load rather than an RMW, so polling peers do not contend on it.
            return fx.generic_load(
                ptr,
                memory_order=ordering,
                syncscope=_AGENT,
                volatile=True,
            )

        def spin_until_ge(ptr, target, max_polls=None):
            """Wait for `ptr` to reach `target`; given `max_polls`, give up after that
            many and return whether it got there."""
            cur = c_zero
            if const_expr(max_polls is None):
                while cur < target:
                    rocdl.s_sleep(SPIN_SLEEP)
                    cur = ws_poll(ptr, fx.AtomicOrdering.Monotonic)
            else:
                polls = c_zero
                while (cur < target) & (polls < fx.Int32(max_polls)):
                    rocdl.s_sleep(SPIN_SLEEP)
                    cur = ws_poll(ptr, fx.AtomicOrdering.Monotonic)
                    polls = polls + c_one
            # The loop's monotonic observation only decides when to stop. This
            # acquire re-reads the same monotonically increasing token and pairs
            # with the last workgroup's release publish before any histogram
            # data is consumed.
            ws_poll(ptr, fx.AtomicOrdering.Acquire)
            return cur >= target

        # A subscript store inside a dynamic region goes through a helper, so the
        # view is not taken for a result of that region.
        def put(view, slot, value):
            view[slot] = value

        def put2(view, i, j, value):
            view[i, j] = value

        def bit_count(mask):
            return fx.Int32(fx.math.ctpop(mask))

        def owns(mask, p):
            return (mask.shrui(p) & c_one) == c_one

        def owned_mask():
            return s_meta[SMEM_META_OWNED]

        # Every part of the row; a shift by 32 would be poison, so it builds 2**P - 1
        # from 2**(P-1).
        full_mask = (((c_one << (active_parts - c_one)) - c_one) << c_one) | c_one

        def arrive(weight, token_value):
            """tid 0 only: count `weight` parts in; the last publishes the token."""
            prev = fx.atomic_add(
                counter_ptr(COUNTER_ARRIVALS),
                weight,
                syncscope=_AGENT,
                ordering=fx.AtomicOrdering.AcqRel,
            )
            last = (prev + weight) == token_value * active_parts
            if last:
                fx.atomic_xchg(
                    counter_ptr(COUNTER_PASS_DONE),
                    token_value,
                    syncscope=_AGENT,
                    ordering=fx.AtomicOrdering.Release,
                )
            return last

        def take_unclaimed(after):
            """Own the lowest part no workgroup has claimed and run its pass 0.

            Only pass 0's merge waits on a part that may not be running: a part is
            claimed by the workgroup running it, and that merge completes only once
            every part is claimed. One part per take spreads the parts left over
            across every waiting workgroup instead of handing them all to the first.
            Leaves SMEM_META_FREE at the parts unclaimed before the take; a lost race
            takes nothing with some still free. `after(n)` runs on the part's
            flushed histogram.
            """
            if tid == c_zero:
                free = full_mask & ~ws_poll(
                    counter_ptr(COUNTER_CLAIM), fx.AtomicOrdering.Monotonic
                )
                bit = free & (c_zero - free)
                taken = c_zero
                if bit != c_zero:
                    prev = fx.atomic_or(
                        counter_ptr(COUNTER_CLAIM), bit, syncscope=_AGENT
                    )
                    taken = ((prev & bit) == c_zero).select(bit, c_zero)
                put(s_meta, SMEM_META_STOLEN, taken)
                put(s_meta, SMEM_META_FREE, free)
                put(s_meta, SMEM_META_OWNED, s_meta[SMEM_META_OWNED] | taken)
            gpu.barrier()
            taken = s_meta[SMEM_META_STOLEN]
            if taken != c_zero:
                clear_local_histogram(s_hist)
                for p in range(c_zero, active_parts, c_one):
                    if owns(taken, p):
                        pass_scan(p, 0, c_zero)
                flush_local_histogram(0)
                after(c_one)
            gpu.barrier()

        def row_barrier(token, take=False, skip=None):
            # Waves 1-15 do not drain their flush atomics before gpu.barrier(); peers
            # still see them because the barrier's workgroup release and tid 0's
            # agent-scope arrival are cumulative under the LLVM AMDGPU memory model.
            # The token doubles as the arrival count, so it may be a value the
            # row settles at runtime: skip a barrier and every later token has to
            # come down by one, or the last arrival never lands and the row hangs.
            # Arrivals count parts, so a workgroup arrives once for each it owns.
            # A row-uniform `skip` keeps the workgroup barriers and drops the arrival.
            token_value = fx.Int32(token) if isinstance(token, int) else token
            weight = bit_count(owned_mask())
            gpu.barrier()
            if const_expr(skip is not None):
                assert not take, "only pass 0 takes over, and it never skips"
                if tid == c_zero:  # noqa: SIM102 - device values cannot `and`
                    if ~skip:
                        last = arrive(weight, token_value)
                        if ~last:
                            spin_until_ge(counter_ptr(COUNTER_PASS_DONE), token_value)
            if const_expr(skip is None):  # noqa: SIM102 - device values cannot `and`
                if tid == c_zero:
                    last = arrive(weight, token_value)
                    if const_expr(not take):
                        if ~last:
                            spin_until_ge(counter_ptr(COUNTER_PASS_DONE), token_value)
                    else:
                        done = last
                        if ~last:
                            done = spin_until_ge(
                                counter_ptr(COUNTER_PASS_DONE), token_value, STEAL_GRACE
                            )
                        put(s_meta, SMEM_META_POLL, done.select(c_one, c_zero))
            gpu.barrier()
            if const_expr(take):

                def arrive_taken(n):
                    if tid == c_zero:
                        arrive(n, token_value)
                    gpu.barrier()

                # POLL: 0 still waiting, 1 merged. Once no part is left to take,
                # every part has a running owner and the wait drops its cap.
                while s_meta[SMEM_META_POLL] == c_zero:
                    take_unclaimed(arrive_taken)
                    if tid == c_zero:
                        if s_meta[SMEM_META_FREE] == c_zero:
                            spin_until_ge(counter_ptr(COUNTER_PASS_DONE), token_value)
                            put(s_meta, SMEM_META_POLL, c_one)
                        elif s_meta[SMEM_META_STOLEN] != c_zero:
                            done = spin_until_ge(
                                counter_ptr(COUNTER_PASS_DONE), token_value, 1
                            )
                            put(s_meta, SMEM_META_POLL, done.select(c_one, c_zero))
                    gpu.barrier()

        def radix_twiddle_key(val):
            # Map larger fp32 values to smaller unsigned keys so ascending bucket
            # scans select descending values -- the bitwise complement of the
            # ascending twiddle, which is why the mask is a nor rather than an or.
            # Signed zero is left alone: torch.topk and the C++ one-block kernel
            # both rank -0.0 strictly below +0.0, so collapsing the two here would
            # change which tied index is emitted.
            # The wrapping add rotates the -NaNs, which twiddle past -inf, round to
            # the top, so every NaN ranks above +inf as torch.topk ranks it.
            bits = val.bitcast(fx.Int32)
            key = (bits ^ ~((bits >> 31) | c_sign_bit)) + c_nan_turn
            if const_expr(ordered):
                # torch.topk ties every NaN, so a stable call breaks NaN ties by
                # column; distinct keys would rank them by sign and payload.
                key = fx.Int32(arith.maxui(key.ir_value(), c_nan_key.ir_value()))
            return key

        def bucket_for_key(key, start_bit: int):
            return (key.shrui(fx.Int32(start_bit))) & fx.Int32(num_buckets - 1)

        def prefix_for_key(key, previous_start_bit: int):
            return key.shrui(fx.Int32(previous_start_bit)) << previous_start_bit

        def load_row_vec(col_base_i32):
            return buf_copy_load(row_vecs, col_base_i32, fx.Float32, LOAD_VEC)

        def clear_local_histogram(hist):
            for hist_idx in range(tid, c_bins_i32, c_block_i32):
                hist[hist_idx] = c_zero
            gpu.barrier()

        def wave_inclusive_scan_i32(value):
            return fx.coop.warp_inclusive_scan(fx.Int32(value), ReductionOp.ADD)

        # Not fx.coop.BlockScan: it folds the wave totals linearly in every thread,
        # where here wave 0 scans them once.
        def block_exclusive_scan_i32(
            scan, value, *, leading_barrier=False, with_total=False, wave0_last=None
        ):
            """Exclusive prefix over tid of one i32 per thread, and the block total.

            `wave0_last = (fn, view)` runs `fn(view, block_total)` on one lane of wave 0
            before the closing barrier. A scan following a `with_total` one with no barrier between
            needs `leading_barrier`, since that read of TOTAL may still be in flight.
            """
            if const_expr(leading_barrier):
                gpu.barrier()
            wave_incl = wave_inclusive_scan_i32(value)
            wave_excl_thread = wave_incl - value
            if lane == c_last_lane:
                scan[wave, SCAN_TOTAL] = wave_incl
            gpu.barrier()
            if wave == c_zero:
                in_slots = lane < c_red_slots
                lane_safe = in_slots.select(lane, c_zero)
                wtot = in_slots.select(scan[lane_safe, SCAN_TOTAL], c_zero)
                wincl = wave_inclusive_scan_i32(wtot)
                if in_slots:
                    scan[lane, SCAN_OFFSET] = wincl - wtot
                if const_expr(wave0_last is not None) and lane == c_last_wave:
                    wave0_last[0](wave0_last[1], wincl)
            gpu.barrier()
            wave_off = scan[wave, SCAN_OFFSET]
            total = (
                scan[c_last_wave, SCAN_OFFSET] + scan[c_last_wave, SCAN_TOTAL]
                if with_total
                else None
            )
            exclusive = wave_off + wave_excl_thread
            return (exclusive, total) if with_total else exclusive

        def block_scan_one_barrier(scan, value):
            """Exclusive prefix over tid and the block total, behind one barrier.

            Every wave folds the wave totals itself, so the caller must reach a barrier
            before anything writes `scan` again.
            """
            wave_incl = wave_inclusive_scan_i32(value)
            wave_excl_thread = wave_incl - value
            if lane == c_last_lane:
                scan[wave, SCAN_TOTAL] = wave_incl
            gpu.barrier()
            in_slots = lane < c_red_slots
            lane_safe = in_slots.select(lane, c_zero)
            wtot = in_slots.select(scan[lane_safe, SCAN_TOTAL], c_zero)
            wincl = wave_inclusive_scan_i32(wtot)
            wave_s = fx.Int32(rocdl.readfirstlane(T.i32, wave))
            wave_off = fx.Int32(rocdl.readlane(T.i32, wincl - wtot, wave_s))
            total = fx.Int32(rocdl.readlane(T.i32, wincl, c_last_wave))
            return wave_off + wave_excl_thread, total

        def load_global_pair(pass_id: int, coherent: bool = False):
            """This thread's bin pair of the merged histogram, straight into registers."""
            load_atom = fx.make_copy_atom(
                fx.rocdl.BufferCopy(2 * 32, CACHE_BYPASS_L1_L2 if coherent else 0),
                fx.Int32,
            )
            pass_pairs = fx.logical_divide(
                fx.slice(histograms_buf, (pass_id, None)),
                fx.make_layout(2, 1),
            )
            frag = fx.make_rmem_tensor(2, fx.Int32)
            fx.copy(load_atom, fx.slice(pass_pairs, (None, tid)), frag)
            vec = frag.load()
            return vec[0], vec[1]

        def choose_bucket_prefix(hist, meta, target_k, pair=None, zero=False):
            # Multi-block ascending block scan over the histogram; each thread owns a bin
            # pair, read from LDS or handed in from the global merge.
            first_bin = tid * fx.Int32(2)
            bin1 = first_bin + c_one
            if const_expr(pair is None):
                c0 = hist[first_bin]
                c1 = hist[bin1]
                if const_expr(zero):
                    hist[first_bin] = c_zero
                    hist[bin1] = c_zero
            else:
                c0, c1 = pair

            # The scan already carries the histogram's grand total, so the
            # certificate's test costs a store here and a compare there, not a
            # second pass over the bins. The barrier closing this function is the
            # one the scan asks for.
            excl0, grand_total = block_scan_one_barrier(s_scan, c0 + c1)
            if const_expr(histogram_certificate):  # noqa: SIM102 - constexpr guard
                if tid == c_zero:
                    put(meta, SMEM_META_TOTAL, grand_total)
            incl0 = excl0 + c0
            incl1 = incl0 + c1

            def emit_find(meta, bucket, excl, incl, count):
                crosses = (excl < target_k) & (incl >= target_k)
                if crosses:
                    meta[SMEM_META_K] = target_k - excl
                    meta[SMEM_META_LEN] = count
                    meta[SMEM_META_THRESHOLD] = bucket
                    meta[SMEM_META_ABOVE] = excl

            emit_find(meta, first_bin, excl0, incl0, c0)
            emit_find(meta, bin1, incl0, incl1, c1)
            gpu.barrier()

        def certified_merge(pass_id: int, target_k, expected_total, take=False):
            """Merge without a row barrier, using the histogram's own total as proof.

            Re-reads the bins and re-runs the bucket scan until the scan's total
            equals the row's live cardinality.

            Waits without a cap, as `row_barrier` does: the total gets there once
            every part of the row has flushed. A cap would settle the digit from a
            partial histogram on a long stall. `take` lets pass 0's wait own the
            parts nobody claimed, so the total never waits on a part not running.
            """
            choose_from_global(pass_id, target_k, coherent=True)
            total = s_meta[SMEM_META_TOTAL]
            polls = c_zero
            while total != expected_total:
                rocdl.s_sleep(SPIN_SLEEP)
                if const_expr(take):
                    polls = polls + c_one
                    if polls == fx.Int32(STEAL_GRACE):
                        take_unclaimed(lambda n: None)
                        # The next take follows on the next poll; none left, never.
                        polls = (s_meta[SMEM_META_FREE] == c_zero).select(
                            fx.Int32(STEAL_GRACE), fx.Int32(STEAL_GRACE - 1)
                        )
                choose_from_global(pass_id, target_k, coherent=True)
                total = s_meta[SMEM_META_TOTAL]

        def merge_or_certify(pass_id: int, target_k, expected_total, certify):
            """The read-back after `row_barrier(skip=certify)`: once and cached on a row
            that waited, uncached until the total proves every part flushed on one that
            did not.

            Both loops run on every row with a row-uniform trip count, zero where they
            do not apply, so no barrier sits under a data branch.
            """
            for _ in range(c_zero, certify.select(c_zero, c_one), c_one):
                choose_from_global(pass_id, target_k)
            # -1 is no count, so a certifying row reads at least once.
            total = certify.select(fx.Int32(-1), expected_total)
            polls = c_zero
            while total != expected_total:
                if polls != c_zero:
                    rocdl.s_sleep(SPIN_SLEEP)
                choose_from_global(pass_id, target_k, coherent=True)
                total = s_meta[SMEM_META_TOTAL]
                polls = polls + c_one

        def choose_from_global(pass_id: int, target_k, coherent: bool = False):
            pair = load_global_pair(pass_id, coherent=coherent)
            choose_bucket_prefix(None, s_meta, target_k, pair=pair)

        def flush_local_histogram(pass_id: int):
            for hist_i32 in range(tid, c_bins_i32, c_block_i32):
                count = s_hist[hist_i32]
                if count != c_zero:
                    fx.atomic_add(
                        histogram_ptr(pass_id, hist_i32),
                        count,
                        syncscope=_AGENT,
                    )
                    if const_expr(zero_on_read):
                        put(s_hist, hist_i32, c_zero)
            # A thread still walking its bins must not see them overwritten by what
            # follows, which on the certified path brings no barrier of its own.
            gpu.barrier()

        def over_chunk(col_base, body):
            """Run `body(j, col_base + j)` on each element of the vec inside the row.

            A chunk wholly inside the row, which is every chunk but the last,
            skips the per-element bounds test.
            """
            if col_base + c_vec <= row_len:
                for j in range_constexpr(LOAD_VEC):
                    body(j, col_base + fx.Int32(j))
            else:
                for j in range_constexpr(LOAD_VEC):
                    col_i32 = col_base + fx.Int32(j)
                    if col_i32 < row_len:
                        body(j, col_i32)

        def process_loaded_scan_vec(
            col_base,
            vec,
            pass_id: int,
            start_bit: int,
            previous_start_bit: int,
            current_bits,
        ):
            def body(j, col_i32):
                val = vec[j]
                key = radix_twiddle_key(val)
                matches_prefix = True
                if const_expr(pass_id != 0):
                    matches_prefix = (
                        prefix_for_key(key, previous_start_bit) == current_bits
                    )
                if matches_prefix:
                    fx.atomic_add(
                        hist_ptr + bucket_for_key(key, start_bit),
                        c_one,
                        syncscope=_WORKGROUP,
                    )

            over_chunk(col_base, body)

        def compact_scan_append_tile(
            col_base, vecs, start_bit: int, previous_start_bit: int, current_bits
        ):
            """Histogram this tile and append its candidates in column order.

            A candidate is any element ranking at or above pass 0's digit, not only
            the ties: the elements strictly better are already in the top-k and the
            emit still has to place them, so a buffer of ties alone would lose them.
            Only the ties feed the next histogram.

            The emit reads this buffer back in column order, so the append must
            preserve it. That is why each thread takes `fill_vecs`
            *contiguous* vec-loads rather than a strided share -- one scan over
            per-thread totals orders candidates by thread, and only a contiguous
            share makes thread order the same thing as column order.
            """
            biased_current = current_bits ^ c_sign_bit
            keeps = []
            n_keep = c_zero
            for v in range_constexpr(fill_vecs):
                vec = vecs[v]
                for j in range_constexpr(LOAD_VEC):
                    col_i32 = col_base + fx.Int32(v * LOAD_VEC + j)
                    # Bound by the run, not the row: the tile count is rounded up to
                    # whole blocks, so the last tile of a part reaches past its run
                    # into the next part's columns, which would append and histogram
                    # them twice.
                    in_run = col_i32 < geo.run_col_hi
                    val = vec[j]
                    key = radix_twiddle_key(val)
                    prefix = prefix_for_key(key, previous_start_bit)
                    keep = in_run.select(
                        ((prefix ^ c_sign_bit) <= biased_current).select(c_one, c_zero),
                        c_zero,
                    )
                    if (prefix == current_bits) & in_run:
                        fx.atomic_add(
                            hist_ptr + bucket_for_key(key, start_bit),
                            c_one,
                            syncscope=_WORKGROUP,
                        )
                    keeps.append((col_i32, key, keep))
                    n_keep = n_keep + keep

            carried = geo.run[SMEM_RUN_COMPACT_COUNT]

            def publish_next_carry(run, tile_total):
                total = carried + tile_total
                run[SMEM_RUN_COMPACT_COUNT] = total
                if total > part_slice_cap:
                    run[SMEM_RUN_COMPACT_SPILLED] = c_one

            my_excl = block_exclusive_scan_i32(
                s_scan, n_keep, wave0_last=(publish_next_carry, geo.run)
            )

            def store_candidate(cands, entry, col_i32, key):
                cands[entry, COMPACT_COL] = col_i32
                cands[entry, COMPACT_KEY] = key

            slot = geo.part_slice_base + carried + my_excl
            for col_i32, key, keep in keeps:
                if (keep == c_one) & (slot < geo.part_slice_end):
                    store_candidate(candidates, slot, col_i32, key)
                slot = slot + keep

        def scan_vec_block(
            vblk, pass_id: int, start_bit: int, previous_start_bit: int, current_bits
        ):
            col_base = fx.Int32(vblk) * c_vec
            process_loaded_scan_vec(
                col_base,
                load_row_vec(col_base),
                pass_id,
                start_bit,
                previous_start_bit,
                current_bits,
            )

        def staged_scan_vec_blocks(
            vblk,
            pass_id: int,
            start_bit: int,
            previous_start_bit: int,
            current_bits,
            stride_idx=None,
        ):
            stride_idx = stride_idx or active_stride_idx
            strides = [fx.Index(0), stride_idx()]
            cols_v = [fx.Int32(vblk + s) * c_vec for s in strides]
            vecs = [load_row_vec(cb) for cb in cols_v]
            for cb, vc in zip(cols_v, vecs):
                process_loaded_scan_vec(
                    cb, vc, pass_id, start_bit, previous_start_bit, current_bits
                )

        # Bins each thread owns when reducing a whole histogram. num_buckets is
        # 1024 or 2048 against 1024 threads, so this divides exactly.
        bins_per_thread = num_buckets // block_threads

        def save_own_histogram(own, zero=False):
            """Copy this workgroup's histogram before the row-wide merge."""
            for i in range_constexpr(bins_per_thread):
                bin_i32 = tid + fx.Int32(i * block_threads)
                own[bin_i32] = s_hist[bin_i32]
                if const_expr(zero):
                    s_hist[bin_i32] = c_zero

        def accumulate_run_counts(run, pass_id: int, chosen_bucket):
            """Fold s_own_hist lower bins into this run's selected/tied totals."""
            if ~single_part_active:
                mine = c_zero
                for i in range_constexpr(bins_per_thread):
                    bin_i32 = tid + fx.Int32(i * block_threads)
                    count = s_own_hist[bin_i32]
                    mine = mine + (bin_i32 < chosen_bucket).select(count, c_zero)
                _, run_total = block_exclusive_scan_i32(
                    s_scan, mine, leading_barrier=True, with_total=True
                )
                if tid == c_zero:
                    carried = (
                        c_zero if const_expr(pass_id == 0) else run[SMEM_RUN_SELECTED]
                    )
                    run[SMEM_RUN_SELECTED] = carried + run_total
                    # The early stop emits after the pass before the last, taking
                    # that pass's whole bucket as the ties.
                    if const_expr(
                        pass_id == num_passes - 1
                        or (ordered_early_stop and pass_id == num_passes - 2)
                    ):
                        run[SMEM_RUN_TIED] = s_own_hist[chosen_bucket]
                gpu.barrier()

        def ordered_classify(col_base, vec, col_hi, kth_bits, key_mask=None):
            """Classify one loaded vec-block vs the settled kth key.

            A `key_mask` that clears the unsettled low bits compares key prefixes
            instead, so every key in the boundary bucket counts as tied.
            """
            biased_kth = kth_bits ^ c_sign_bit
            cols = []
            n_selected = c_zero
            n_tied = c_zero
            for j in range_constexpr(LOAD_VEC):
                col_i32 = col_base + fx.Int32(j)
                val = vec[j]
                key = radix_twiddle_key(val)
                if const_expr(key_mask is not None):
                    key = key & key_mask
                in_run = col_i32 < col_hi
                selected = in_run.select(
                    ((key ^ c_sign_bit) < biased_kth).select(c_one, c_zero), c_zero
                )
                tied = in_run.select((key == kth_bits).select(c_one, c_zero), c_zero)
                cols.append((col_i32, selected, tied))
                n_selected = n_selected + selected
                n_tied = n_tied + tied
            return cols, n_selected, n_tied

        def ordered_emit(
            need, kth_bits, key_mask=None, barrier_token=emit_barrier_token
        ):
            """Write k ascending indices; ties on the kth value keep smallest column.

            Under compact this emits both a buffer-sourced and a row-sourced placement
            loop and gives the unused one zero trips, rather than branching around
            them. Both would otherwise have to run the cross-part base exchange, and
            that exchange contains a row barrier every part must reach exactly once.

            The early stop passes, as runtime values, a mask of the bits its row has
            settled and the token of the barriers that row actually reached.
            """
            assert short_rows_read_row or not (
                compact and key_mask is not None
            ), "early stop reads the row"
            ordered_emit_bases(barrier_token)
            for_each_owned(lambda p: ordered_emit_place(p, need, kth_bits, key_mask))

        def ordered_emit_place(p, need, kth_bits, key_mask):
            """Part `p`'s placement, from the bases `ordered_emit_bases` left it."""
            point_at(p)
            if tid == c_zero:
                reset_tile_counts(geo.run)
            c_block_log2 = fx.Int32(int.bit_length(block_threads) - 1)
            # Trip count is uniform across workgroups; tail runs predicate columns away.
            row_steps_all = fx.Index(
                (vblks_per_run + c_block_i32 - c_one).shrui(c_block_log2)
            )
            steps_idx = row_steps_all
            if const_expr(compact):
                # A part that overflowed its slice has no usable buffer, so it falls
                # back to its row and the buffer loop is skipped; a part that fits
                # skips the row.
                spilled = geo.run[SMEM_RUN_COMPACT_SPILLED] == c_one
                steps_idx = spilled.select(fx.Int32(row_steps_all), c_zero)
                steps_idx = fx.Index(steps_idx)
            col_hi = geo.run_col_hi

            stages = ORDERED_STAGES
            c_stage_idx = fx.Index(stages)
            staged_limit_idx = steps_idx - fx.Index(stages - 1)

            def stage_col_base(step_i32, stage: int):
                return (
                    geo.run_first_vblk
                    + (step_i32 + fx.Int32(stage)) * c_block_i32
                    + tid
                ) * c_vec

            def stage_loads(step_i32):
                bases = [stage_col_base(step_i32, s) for s in range_constexpr(stages)]
                return bases, [load_row_vec(b) for b in bases]

            base_selected = geo.run[SMEM_RUN_PART_SELECTED]
            base_tied = geo.run[SMEM_RUN_PART_TIED]

            # Phase 2: place.
            def place_tile(col_base, vec):
                cols, n_selected, n_tied = ordered_classify(
                    col_base, vec, col_hi, kth_bits, key_mask
                )
                ordered_place(
                    geo.run, cols, n_selected, n_tied, base_selected, base_tied, need
                )

            if const_expr(not compact):
                for step_b, place_state in range(
                    fx.Index(0), staged_limit_idx, c_stage_idx, init=[fx.Index(0)]
                ):
                    bases, vecs = stage_loads(fx.Int32(step_b))
                    for s in range_constexpr(stages):
                        place_tile(bases[s], vecs[s])
                    place_results = yield [step_b + c_stage_idx]
                for step_b, place_state in range(
                    place_results, steps_idx, fx.Index(1), init=[c_zero]
                ):
                    col_base = stage_col_base(fx.Int32(step_b), 0)
                    place_tile(col_base, load_row_vec(col_base))
                    place_results = yield [place_state[0]]
            else:
                # Staging is dropped here: the trip count is usually zero, and a
                # staged prologue would have to be predicated against that anyway.
                for step_b, place_state in range(
                    fx.Index(0), steps_idx, fx.Index(1), init=[c_zero]
                ):
                    col_base = stage_col_base(fx.Int32(step_b), 0)
                    place_tile(col_base, load_row_vec(col_base))
                    place_results = yield [place_state[0]]

                count = geo.run[SMEM_RUN_COMPACT_COUNT]
                count_hi = geo.part_slice_base + count
                c_tile = c_block_i32 * c_vec
                buf_steps = spilled.select(c_zero, (count + c_tile - c_one) // c_tile)
                for step_b, buf_state in range(
                    fx.Index(0), fx.Index(buf_steps), fx.Index(1), init=[c_zero]
                ):
                    entry_base = (
                        geo.part_slice_base
                        + (fx.Int32(step_b) * c_block_i32 + tid) * c_vec
                    )
                    cols, n_selected, n_tied = compact_ordered_classify(
                        entry_base,
                        count_hi,
                        kth_bits,
                        key_mask if buffer_early_stop else None,
                    )
                    ordered_place(
                        geo.run,
                        cols,
                        n_selected,
                        n_tied,
                        base_selected,
                        base_tied,
                        need,
                    )
                    yield [buf_state[0]]

        # A subscript store rebinds its view, so one nested in `if exchange` would
        # make `run` a result of that scf.if; storing through a helper keeps it out.
        def publish_part_counts(ctrs, runs, p):
            ctrs[COUNTER_ORDERED_ABOVE, p] = runs[p, SMEM_RUN_SELECTED]
            ctrs[COUNTER_ORDERED_EQUAL, p] = runs[p, SMEM_RUN_TIED]

        def publish_owned_counts(owned):
            """tid 0 only: put every owned part's run counts where its peers read them."""
            if owned == (c_one << part):
                publish_part_counts(counters_buf, s_runs, part)
            else:
                for p in range(c_zero, active_parts, c_one):
                    if owns(owned, p):
                        publish_part_counts(counters_buf, s_runs, p)

        def store_part_bases(runs, p, selected_base, tied_base):
            runs[p, SMEM_RUN_PART_SELECTED] = selected_base
            runs[p, SMEM_RUN_PART_TIED] = tied_base

        def reset_tile_counts(run):
            run[SMEM_RUN_TILE_SELECTED] = c_zero
            run[SMEM_RUN_TILE_TIED] = c_zero

        def ordered_emit_bases(barrier_token):
            """Each owned part's exclusive scan of selected/tied over the parts before it."""
            # Single-workgroup rows skip the cross-part exchange; bases stay zero.
            if tid == c_zero:  # noqa: SIM102 - device values, `and` cannot join them
                if single_part_active:
                    store_part_bases(s_runs, c_zero, c_zero, c_zero)

            exchange = ~single_part_active

            if exchange:
                owned = owned_mask()
                if tid == c_zero:
                    publish_owned_counts(owned)
                row_barrier(barrier_token)
                if wave == c_zero:
                    in_runs = lane < active_parts
                    lane_safe = in_runs.select(lane, c_zero)
                    peer_selected = in_runs.select(
                        counters_buf[COUNTER_ORDERED_ABOVE, lane_safe], c_zero
                    )
                    peer_tied = in_runs.select(
                        counters_buf[COUNTER_ORDERED_EQUAL, lane_safe], c_zero
                    )
                    selected_incl = wave_inclusive_scan_i32(peer_selected)
                    tied_incl = wave_inclusive_scan_i32(peer_tied)
                    if in_runs & owns(owned, lane_safe):
                        store_part_bases(
                            s_runs,
                            lane_safe,
                            selected_incl - peer_selected,
                            tied_incl - peer_tied,
                        )
            gpu.barrier()

        def ordered_place(
            run, cols, n_selected, n_tied, base_selected, base_tied, need
        ):
            """Place one classified tile at its column-ordered output positions."""
            packed_excl, packed_total = block_exclusive_scan_i32(
                s_scan,
                (n_selected << 16) + n_tied,
                leading_barrier=True,
                with_total=True,
            )
            carried_selected = run[SMEM_RUN_TILE_SELECTED]
            carried_tied = run[SMEM_RUN_TILE_TIED]
            gpu.barrier()

            my_selected = (
                base_selected + carried_selected + packed_excl.shrui(fx.Int32(16))
            )
            my_tied = base_tied + carried_tied + (packed_excl & fx.Int32(0xFFFF))
            for col_i32, selected, tied in cols:
                accepted = (my_tied < need).select(my_tied, need)
                out_pos = my_selected + accepted
                keep = selected + tied * (my_tied < need).select(c_one, c_zero)
                if (keep == c_one) & (out_pos < c_top_k):
                    store_index(row_indices, out_pos, col_i32)
                my_selected = my_selected + selected
                my_tied = my_tied + tied

            if tid == c_zero:
                run[SMEM_RUN_TILE_SELECTED] = carried_selected + packed_total.shrui(
                    fx.Int32(16)
                )
                run[SMEM_RUN_TILE_TIED] = carried_tied + (
                    packed_total & fx.Int32(0xFFFF)
                )
            gpu.barrier()

        def unordered_place(run, cols, n_selected, n_tied, need):
            """Place one classified tile, reserving its output range in one atomic.

            The counters stay global and per-row, which is what lets parts emit
            without agreeing on who owns which slot; the tile scans its own counts
            so only the block total costs an atomic.

            Winners and ties share one scan as high and low halves. That is safe
            because a tile holds at most block_threads * LOAD_VEC * ORDERED_STAGES
            of either, far inside 16 bits -- raising any of the three has to be
            checked against that bound.
            """
            packed_excl, packed_total = block_exclusive_scan_i32(
                s_scan,
                (n_selected << 16) + n_tied,
                leading_barrier=True,
                with_total=True,
            )
            # Lane t reserves group OUT_FRONT + t into slot TILE_SELECTED + t.
            assert COUNTER_OUT_BACK == COUNTER_OUT_FRONT + 1
            assert SMEM_RUN_TILE_TIED == SMEM_RUN_TILE_SELECTED + 1
            if tid < fx.Int32(2):
                amount = (tid == c_zero).select(
                    packed_total.shrui(fx.Int32(16)),
                    packed_total & fx.Int32(0xFFFF),
                )
                prev = fx.atomic_add(
                    counter_ptr(COUNTER_OUT_FRONT) + tid * fx.Int32(COUNTER_STRIDE),
                    amount,
                    syncscope=_AGENT,
                )
                put(run, fx.Int32(SMEM_RUN_TILE_SELECTED) + tid, prev)
            gpu.barrier()
            my_selected = run[SMEM_RUN_TILE_SELECTED] + packed_excl.shrui(fx.Int32(16))
            my_tied = run[SMEM_RUN_TILE_TIED] + (packed_excl & fx.Int32(0xFFFF))
            for col_i32, selected, tied in cols:
                if (selected == c_one) & (my_selected < c_top_k):
                    store_index(row_indices, my_selected, col_i32)
                if (tied == c_one) & (my_tied < need):
                    store_index(row_indices, c_top_k - c_one - my_tied, col_i32)
                my_selected = my_selected + selected
                my_tied = my_tied + tied

        def run_tile_spans(tile_vblk, stages: int):
            """(col_base, col_hi) per stage of a tile inside this part's own run.

            Walking the part's contiguous run keeps every stage offset a constant;
            an interleaved walk would hold `s * active_threads` in SGPRs.
            """
            spans = []
            for s in range_constexpr(stages):
                vblk_i32 = fx.Int32(tile_vblk) + tid + fx.Int32(s * BLOCK_THREADS)
                in_row = vblk_i32 < geo.run_end_vblk
                spans.append(
                    (
                        in_row.select(vblk_i32 * c_vec, c_zero),
                        in_row.select(row_len, c_zero),
                    )
                )
            return spans

        def unordered_emit(p, need, kth_bits):
            """Row walk for the unordered emit, over a uniform number of tiles.

            The block scan inside is a barrier every thread must reach, so every
            thread runs the same tile count and `col_hi` predicates the tail away,
            as in `ordered_emit`.
            """
            point_at(p)
            stages = ORDERED_STAGES
            for tile_vblk, place_state in range(
                geo.run_first_idx,
                geo.run_end_idx,
                fx.Index(BLOCK_THREADS * stages),
                init=[c_zero],
            ):
                # The whole tile is classified under one scan, so the staging also
                # amortises the scan and the atomic over `stages` times the columns.
                spans = run_tile_spans(tile_vblk, stages)
                vecs = [load_row_vec(col_base) for col_base, _ in spans]
                cols = []
                n_selected = c_zero
                n_tied = c_zero
                for (col_base, col_hi), vec in zip(spans, vecs):
                    stage_cols, stage_selected, stage_tied = ordered_classify(
                        col_base, vec, col_hi, kth_bits
                    )
                    cols = cols + stage_cols
                    n_selected = n_selected + stage_selected
                    n_tied = n_tied + stage_tied
                unordered_place(geo.run, cols, n_selected, n_tied, need)
                yield [place_state[0]]

        vec_blocks_i32 = (row_len + c_vec - c_one).shrui(fx.Int32(LOAD_VEC_LOG2))
        vec_blocks_idx = fx.Index(vec_blocks_i32)
        vblks_per_run = div_parts(vec_blocks_i32 + active_parts - c_one)
        # Compact: each part appends only into its own equal slice of the candidate
        # buffer. Parts own ascending column runs, so slice order is column order and
        # the emit needs no cross-part compaction step -- each part reads back exactly
        # the slice it wrote.
        if const_expr(fused_fill):
            part_slice_cap = fx.Int32(compact_cap)
            # Past this share of the row per k, the fused fill's extra writes cost less
            # than the row read they save. Row-uniform, so a row's parts agree.
            if const_expr(fuse_alone):
                fused_row = vblks_per_run >= single_part_active.select(
                    fx.Int32(fuse_alone_vblks), fx.Int32(fuse_min_vblks)
                )
            else:
                fused_row = vblks_per_run >= fx.Int32(fuse_min_vblks)
        else:
            part_slice_cap = c_zero
        if const_expr(short_rows_read_row):
            # A short row that fuses keeps its buffer, so its passes and emit read that.
            row_reads_row = (row_len < compact_min) & (~fused_row)

        class PartGeometry:
            """Where one part's work lies. A workgroup that owns more than one part
            points this at each in turn; every reader takes it at the time it runs,
            so re-point it inside the region that uses it, never across one."""

        geo = PartGeometry()

        def point_at(p):
            geo.part = p
            geo.run = fx.slice(s_runs, (p, None))
            geo.global_vec_tid = p * c_block_i32 + tid
            geo.global_vec_tid_idx = fx.Index(geo.global_vec_tid)
            # One contiguous vec-block range per part, walked by the emits and the
            # ordered or multi-part row scans.
            geo.run_first_vblk = p * vblks_per_run
            run_last_vblk = geo.run_first_vblk + vblks_per_run
            geo.run_end_vblk = (run_last_vblk < vec_blocks_i32).select(
                run_last_vblk, vec_blocks_i32
            )
            run_end_col = geo.run_end_vblk * c_vec
            geo.run_col_hi = (run_end_col < row_len).select(run_end_col, row_len)
            geo.run_first_idx = fx.Index(geo.run_first_vblk)
            geo.run_end_idx = fx.Index(geo.run_end_vblk)
            geo.part_slice_base = p * part_slice_cap if compact else c_zero
            geo.part_slice_end = (
                geo.part_slice_base + part_slice_cap if compact else c_zero
            )

        point_at(part)

        def compact_ordered_classify(entry_base, count_hi, kth_bits, key_mask=None):
            """Classify LOAD_VEC consecutive candidates against the settled kth key.

            A `key_mask` compares key prefixes, as in `ordered_classify`.
            """
            biased_kth = kth_bits ^ c_sign_bit
            cols = []
            n_selected = c_zero
            n_tied = c_zero
            for j in range_constexpr(LOAD_VEC):
                entry = entry_base + fx.Int32(j)
                in_buf = entry < count_hi
                # Clamp rather than predicate the load: out-of-slice entries would
                # otherwise read a neighbouring part's candidates.
                safe = in_buf.select(entry, geo.part_slice_base)
                col_i32 = candidates[safe, COMPACT_COL]
                key = candidates[safe, COMPACT_KEY]
                if const_expr(key_mask is not None):
                    key = key & key_mask
                selected = in_buf.select(
                    ((key ^ c_sign_bit) < biased_kth).select(c_one, c_zero), c_zero
                )
                tied = in_buf.select((key == kth_bits).select(c_one, c_zero), c_zero)
                cols.append((col_i32, selected, tied))
                n_selected = n_selected + selected
                n_tied = n_tied + tied
            return cols, n_selected, n_tied

        def compact_steps_idx():
            """Tile count over a part's run, uniform across threads.

            The append block-scans, so every thread has to reach every barrier the
            same number of times. A tid-keyed loop bound would not; this walks a
            uniform trip count and predicates the tail columns away instead.
            """
            # A shift, not `//`: a signed quotient leaves the loop compare as a signed
            # i64 one, which only VALU has.
            tile_log2 = int.bit_length(block_threads * fill_vecs) - 1
            tile_mask = fx.Int32((1 << tile_log2) - 1)
            return fx.Index((vblks_per_run + tile_mask).shrui(fx.Int32(tile_log2)))

        def mark_compact_spilled(run):
            if tid == c_zero:
                run[SMEM_RUN_COMPACT_COUNT] = c_zero
                run[SMEM_RUN_COMPACT_SPILLED] = c_one

        def append_kept(keeps, n_keep):
            """Append the kept (col, key, keep) triples after this part's earlier tiles."""
            carried = geo.run[SMEM_RUN_COMPACT_COUNT]

            def publish_next_carry(run, tile_total):
                total = carried + tile_total
                run[SMEM_RUN_COMPACT_COUNT] = total
                if total > part_slice_cap:
                    run[SMEM_RUN_COMPACT_SPILLED] = c_one

            my_excl = block_exclusive_scan_i32(
                s_scan, n_keep, wave0_last=(publish_next_carry, geo.run)
            )

            def store_candidate(cands, entry, col_i32, key):
                cands[entry, COMPACT_COL] = col_i32
                cands[entry, COMPACT_KEY] = key

            slot = geo.part_slice_base + carried + my_excl
            for col_i32, key, keep in keeps:
                if (keep == c_one) & (slot < geo.part_slice_end):
                    store_candidate(candidates, slot, col_i32, key)
                slot = slot + keep

        def fused_fill_tile(step, col_base, vecs):
            """Histogram one pass-0 tile, then keep what ranks at or above the running k-th bucket.

            The k-th largest of the elements seen so far never ranks above the row's,
            so every element at or above the bucket pass 0 settles is kept.
            """
            start_bit = 32 - BITS_PER_PASS
            elems = []
            for v in range_constexpr(fill_vecs):
                for j in range_constexpr(LOAD_VEC):
                    col_i32 = col_base + fx.Int32(v * LOAD_VEC + j)
                    in_run = col_i32 < geo.run_col_hi
                    key = radix_twiddle_key(vecs[v][j])
                    bucket = bucket_for_key(key, start_bit)
                    if in_run:
                        fx.atomic_add(hist_ptr + bucket, c_one, syncscope=_WORKGROUP)
                    elems.append((col_i32, key, bucket, in_run))
            # A skipped update keeps an older bound, which is looser but still safe.
            if const_expr(FUSED_BOUND_EVERY == 1):
                update = True
            elif const_expr(FUSED_BOUND_EVERY == 0):
                update = (step & (step + c_one)) == c_zero
            else:
                update = (step & fx.Int32(FUSED_BOUND_EVERY - 1)) == c_zero
            if update:
                gpu.barrier()
                choose_bucket_prefix(s_hist, s_meta, c_top_k)
            bound = s_meta[SMEM_META_THRESHOLD]
            keeps = []
            n_keep = c_zero
            for col_i32, key, bucket, in_run in elems:
                keep = in_run.select((bucket <= bound).select(c_one, c_zero), c_zero)
                keeps.append((col_i32, key, keep))
                n_keep = n_keep + keep
            append_kept(keeps, n_keep)

        def reset_fill(run, meta):
            run[SMEM_RUN_COMPACT_COUNT] = c_zero
            run[SMEM_RUN_COMPACT_SPILLED] = c_zero
            # Keeps everything until the part has seen k elements.
            meta[SMEM_META_THRESHOLD] = fx.Int32(num_buckets - 1)

        def fused_fill_pass0():
            if tid == c_zero:
                reset_fill(geo.run, s_meta)
            gpu.barrier()
            c_fill_span = fx.Int32(fill_vecs) * c_vec

            def tile_base(step):
                return (
                    geo.run_first_vblk * c_vec
                    + (step * c_block_i32 + tid) * c_fill_span
                )

            def load_tile(col_base):
                return [
                    load_row_vec(col_base + fx.Int32(v * LOAD_VEC))
                    for v in range_constexpr(fill_vecs)
                ]

            # The next step's loads go out before this step's barriers. The last
            # step re-loads its own tile, a cache hit rather than a read past the run.
            steps = fx.Int32(compact_steps_idx())
            for step_b, fill_state in range(
                fx.Index(0),
                compact_steps_idx(),
                fx.Index(1),
                init=load_tile(tile_base(c_zero)),
            ):
                step = fx.Int32(step_b)
                vecs = [Vec(fill_state[v]) for v in range_constexpr(fill_vecs)]
                after = (step + c_one < steps).select(step + c_one, step)
                next_vecs = load_tile(tile_base(after))
                fused_fill_tile(step, tile_base(step), vecs)
                yield next_vecs
            gpu.barrier()

        def restart_fill(run, spilled):
            run[SMEM_RUN_COMPACT_COUNT] = spilled.select(
                c_zero, run[SMEM_RUN_COMPACT_COUNT]
            )
            run[SMEM_RUN_COMPACT_SPILLED] = c_zero

        def fused_pass1(start_bit: int, previous_start_bit: int, current_bits):
            """Pass 1 from the buffer pass 0 filled, or from the row if that overflowed.

            Both loops are emitted and the unused one takes zero trips, so every
            thread reaches the refill's scan barriers the same number of times.
            """
            spilled = geo.run[SMEM_RUN_COMPACT_SPILLED] == c_one
            count = geo.run[SMEM_RUN_COMPACT_COUNT]
            gpu.barrier()
            if tid == c_zero:
                restart_fill(geo.run, spilled)
            gpu.barrier()
            c_fill_span = fx.Int32(fill_vecs) * c_vec
            refill_steps = spilled.select(fx.Int32(compact_steps_idx()), c_zero)
            for step_b, fill_state in range(
                fx.Index(0), fx.Index(refill_steps), fx.Index(1), init=[c_zero]
            ):
                col_base = (
                    geo.run_first_vblk * c_vec
                    + (fx.Int32(step_b) * c_block_i32 + tid) * c_fill_span
                )
                vecs = [
                    load_row_vec(col_base + fx.Int32(v * LOAD_VEC))
                    for v in range_constexpr(fill_vecs)
                ]
                compact_scan_append_tile(
                    col_base, vecs, start_bit, previous_start_bit, current_bits
                )
                yield [fill_state[0]]
            rescan_entries(
                spilled.select(c_zero, count),
                start_bit,
                previous_start_bit,
                current_bits,
            )
            gpu.barrier()

        def rescan_entries(
            count, start_bit: int, previous_start_bit: int, current_bits
        ):
            """Histogram the first `count` candidates of this part's slice that match the prefix.

            Each thread takes `RESCAN_VEC` entries a block apart per step, so the loads
            overlap and each stays coalesced.
            """
            c_span = fx.Int32(RESCAN_VEC)
            c_step = c_block_i32 * c_span
            count_hi = geo.part_slice_base + count
            steps = (count + c_step - c_one) // c_step
            for step_b, rescan_state in range(
                fx.Index(0), fx.Index(steps), fx.Index(1), init=[c_zero]
            ):
                entry_base = geo.part_slice_base + fx.Int32(step_b) * c_step + tid
                keys = []
                for j in range_constexpr(RESCAN_VEC):
                    entry = entry_base + fx.Int32(j * block_threads)
                    in_buf = entry < count_hi
                    keys.append(
                        (
                            in_buf,
                            candidates[
                                in_buf.select(entry, geo.part_slice_base), COMPACT_KEY
                            ],
                        )
                    )
                for in_buf, key in keys:
                    if in_buf & (
                        prefix_for_key(key, previous_start_bit) == current_bits
                    ):
                        fx.atomic_add(
                            hist_ptr + bucket_for_key(key, start_bit),
                            c_one,
                            syncscope=_WORKGROUP,
                        )
                yield [rescan_state[0]]

        def compact_rescan(
            pass_id: int, start_bit: int, previous_start_bit: int, current_bits
        ):
            """Histogram this part's candidates, or its row if the slice overflowed.

            Both loops are always emitted and the unused one is given zero trips, so
            that a part which spilled and a part which did not stay in lockstep at
            the barrier that follows.
            """
            spilled = geo.run[SMEM_RUN_COMPACT_SPILLED] == c_one
            count = spilled.select(c_zero, geo.run[SMEM_RUN_COMPACT_COUNT])
            rescan_entries(count, start_bit, previous_start_bit, current_bits)

            row_stop = spilled.select(
                fx.Int32(geo.run_end_idx), fx.Int32(geo.run_first_idx)
            )
            for vblk, fallback_state in range(
                geo.run_first_idx + tid_idx,
                fx.Index(row_stop),
                scan_run_stride_idx(),
                init=[c_zero],
            ):
                scan_vec_block(
                    vblk, pass_id, start_bit, previous_start_bit, current_bits
                )
                yield [fallback_state[0]]
            gpu.barrier()

        def compact_write_entries(p, local_k, kth_bits, key_mask=None):
            """Unordered last-pass emit over this part's candidate slice.

            The buffer holds everything ranking at or above pass 0's digit, which is
            why this never looks at the row again. Parts partition the row and both
            output counters are global, so no part needs to know what another wrote.
            A `key_mask` emits the early stop's whole boundary bucket, as in `ordered_classify`.

            A part that overflowed its slice walks its run instead. Both loops are
            always emitted with the unused one given zero trips, and both step by
            whole tiles: `unordered_place` scans the block, and a scan is a barrier
            every thread must reach the same number of times. `spilled` is
            row-uniform within a part, which is what keeps the two trip counts
            block-uniform even when one is zero.
            """
            point_at(p)
            spilled = geo.run[SMEM_RUN_COMPACT_SPILLED] == c_one
            count = spilled.select(c_zero, geo.run[SMEM_RUN_COMPACT_COUNT])
            count_hi = geo.part_slice_base + count
            c_tile = c_block_i32 * c_vec
            buf_steps = spilled.select(c_zero, (count + c_tile - c_one) // c_tile)
            for step_b, write_state in range(
                fx.Index(0), fx.Index(buf_steps), fx.Index(1), init=[c_zero]
            ):
                entry_base = (
                    geo.part_slice_base + (fx.Int32(step_b) * c_block_i32 + tid) * c_vec
                )
                cols, n_selected, n_tied = compact_ordered_classify(
                    entry_base, count_hi, kth_bits, key_mask
                )
                unordered_place(geo.run, cols, n_selected, n_tied, local_k)
                yield [write_state[0]]

            c_block_log2 = fx.Int32(int.bit_length(block_threads) - 1)
            row_steps = spilled.select(
                (vblks_per_run + c_block_i32 - c_one).shrui(c_block_log2), c_zero
            )
            for step_b, fallback_state in range(
                fx.Index(0), fx.Index(row_steps), fx.Index(1), init=[c_zero]
            ):
                col_base = (
                    geo.run_first_vblk + fx.Int32(step_b) * c_block_i32 + tid
                ) * c_vec
                cols, n_selected, n_tied = ordered_classify(
                    col_base, load_row_vec(col_base), geo.run_col_hi, kth_bits, key_mask
                )
                unordered_place(geo.run, cols, n_selected, n_tied, local_k)
                yield [fallback_state[0]]

        def early_classify(col_base, vec, col_hi, previous_start_bit: int, kth_bits):
            """Classify one loaded vec-block against the previous pass's prefix.

            The boundary bucket is taken whole, so `prefix <= kth_bits` is exactly
            the top-k and nothing ties. The bias makes the DSL's signed compare
            answer the unsigned one, as `ordered_classify` does, and the arms are
            swapped because the test is the complement of a `<`.
            """
            biased_kth = kth_bits ^ c_sign_bit
            cols = []
            n_selected = c_zero
            for j in range_constexpr(LOAD_VEC):
                col_i32 = col_base + fx.Int32(j)
                val = vec[j]
                prefix = prefix_for_key(radix_twiddle_key(val), previous_start_bit)
                above = biased_kth < (prefix ^ c_sign_bit)
                selected = (col_i32 < col_hi).select(
                    above.select(c_zero, c_one), c_zero
                )
                cols.append((col_i32, selected, c_zero))
                n_selected = n_selected + selected
            return cols, n_selected

        def early_write_all(p, previous_start_bit: int, kth_bits, need):
            # Same tiled walk and block scan as `unordered_emit`, which is what
            # keeps the scan's barrier at a uniform trip count and costs one atomic
            # per tile rather than one per winner -- the winners are exactly top_k,
            # so a per-winner atomic would scale with k.
            point_at(p)
            stages = ORDERED_STAGES
            for tile_vblk, place_state in range(
                geo.run_first_idx,
                geo.run_end_idx,
                fx.Index(BLOCK_THREADS * stages),
                init=[c_zero],
            ):
                spans = run_tile_spans(tile_vblk, stages)
                vecs = [load_row_vec(col_base) for col_base, _ in spans]
                cols = []
                n_selected = c_zero
                for (col_base, col_hi), vec in zip(spans, vecs):
                    stage_cols, stage_selected = early_classify(
                        col_base, vec, col_hi, previous_start_bit, kth_bits
                    )
                    cols = cols + stage_cols
                    n_selected = n_selected + stage_selected
                unordered_place(geo.run, cols, n_selected, c_zero, need)
                yield [place_state[0]]

        def for_each_other(fn):
            """`fn(p)` for every part this workgroup owns besides its own."""
            if const_expr(run_parts > 1):
                owned = owned_mask()
                if owned != (c_one << part):
                    for p in range(c_zero, active_parts, c_one):
                        if owns(owned, p) & (p != part):
                            fn(p)

        def for_each_owned(fn):
            fn(part)
            for_each_other(fn)

        def scan_pass(
            pass_id: int,
            current_k,
            current_bits,
            barrier_token: int,
            current_len,
            scanned=False,
        ):
            if const_expr(not scanned):
                # Past pass 0, the previous pass's readers left the bins zero.
                if const_expr(not (zero_on_read and pass_id > 0)):
                    clear_local_histogram(s_hist)
                pass_scan(part, pass_id, current_bits)
            return finish_pass(
                pass_id, current_k, current_bits, barrier_token, current_len
            )

        def pass_scan(p, pass_id: int, current_bits):
            """Add part `p`'s histogram for this pass into s_hist."""
            point_at(p)
            start_bit = max(32 - (pass_id + 1) * BITS_PER_PASS, 0)
            previous_start_bit = max(32 - pass_id * BITS_PER_PASS, 0)

            if const_expr(fused_fill and pass_id < compact_fill_pass):
                # A row that does not fuse reads as one whose fill overflowed, so pass 1
                # refills it from the row as the unfused build does.
                if fused_row:
                    fused_fill_pass0()
                else:
                    mark_compact_spilled(geo.run)
                    row_scan(pass_id, start_bit, previous_start_bit, current_bits)
            elif const_expr(fused_fill and pass_id == compact_fill_pass):
                if const_expr(short_rows_read_row):
                    # Marked spilled in pass 0, so the rescans and the emit read the row.
                    if row_reads_row:
                        row_scan(pass_id, start_bit, previous_start_bit, current_bits)
                    else:
                        fused_pass1(start_bit, previous_start_bit, current_bits)
                else:
                    fused_pass1(start_bit, previous_start_bit, current_bits)
            elif const_expr(compact and pass_id > compact_fill_pass):
                compact_rescan(pass_id, start_bit, previous_start_bit, current_bits)
            else:
                row_scan(pass_id, start_bit, previous_start_bit, current_bits)

        def recount(p, pass_id: int, current_bits, chosen_bucket):
            """Part `p`'s own run counts, when its histogram went out merged with others.

            Reads only: the fill pass takes the row, since its buffer is written.
            """
            point_at(p)
            start_bit = max(32 - (pass_id + 1) * BITS_PER_PASS, 0)
            previous_start_bit = max(32 - pass_id * BITS_PER_PASS, 0)
            # The merge, or the recount before, left the bins zero; the barriers
            # in `accumulate_run_counts` order those zeros before this scan.
            if const_expr(not zero_on_read):
                clear_local_histogram(s_hist)
            if const_expr(compact and pass_id > compact_fill_pass):
                compact_rescan(pass_id, start_bit, previous_start_bit, current_bits)
            else:
                row_scan(pass_id, start_bit, previous_start_bit, current_bits)
            save_own_histogram(s_own_hist, zero=zero_on_read)
            accumulate_run_counts(geo.run, pass_id, chosen_bucket)

        def row_scan(
            pass_id: int, start_bit: int, previous_start_bit: int, current_bits
        ):
            """Histogram this part's share of the row."""
            # Multi-part rows walk the same run the emit re-reads, so it hits this part's L2.
            walk_run = ordered or not (tier_mode == "short" or single_workgroup)
            scan_step_idx = scan_run_stride_idx if walk_run else active_stride_idx
            scan_start_idx = (
                geo.run_first_idx + tid_idx if walk_run else geo.global_vec_tid_idx
            )
            scan_stop_idx = geo.run_end_idx if walk_run else vec_blocks_idx
            if const_expr(walk_run and compact and not ordered):
                # Unordered compact rows split in 4 or fewer parts measured slower
                # walking runs on gfx950 and gfx942, so they keep the interleave.
                interleave = active_parts <= fx.Int32(COMPACT_WALK_MIN_PARTS - 1)
                scan_step_idx = runtime_stride_idx(
                    interleave.select(active_threads, c_block_i32)
                )
                scan_start_idx = fx.Index(
                    interleave.select(geo.global_vec_tid, geo.run_first_vblk + tid)
                )
                scan_stop_idx = fx.Index(
                    interleave.select(vec_blocks_i32, geo.run_end_vblk)
                )
            staged_walk(
                scan_start_idx,
                scan_stop_idx,
                scan_step_idx,
                pass_id,
                start_bit,
                previous_start_bit,
                current_bits,
            )
            gpu.barrier()

        def staged_walk(
            scan_start_idx,
            scan_stop_idx,
            scan_step_idx,
            pass_id: int,
            start_bit: int,
            previous_start_bit: int,
            current_bits,
        ):
            # Two loads in flight per step; the loop below takes the odd one out.
            unroll_limit_idx = scan_stop_idx - scan_step_idx()
            staged_stride_idx = scan_step_idx(2)
            for vblk, pass_state in range(
                scan_start_idx,
                unroll_limit_idx,
                staged_stride_idx,
                init=[scan_start_idx],
            ):
                staged_scan_vec_blocks(
                    vblk,
                    pass_id,
                    start_bit,
                    previous_start_bit,
                    current_bits,
                    scan_step_idx,
                )
                pass_results = yield [vblk + staged_stride_idx]
            for vblk, pass_state in range(
                pass_results,
                scan_stop_idx,
                scan_step_idx(),
                init=[c_zero],
            ):
                scan_vec_block(
                    vblk, pass_id, start_bit, previous_start_bit, current_bits
                )
                pass_results = yield [pass_state[0]]

        def finish_pass(
            pass_id: int, current_k, current_bits, barrier_token: int, current_len
        ):
            """Merge the pass histogram, settle its digit, and emit on the last one.

            Separate from scan_pass because the compact passes reach it after reading
            the candidate buffer rather than the row; everything from the merge on is
            the same work either way.
            """
            start_bit = max(32 - (pass_id + 1) * BITS_PER_PASS, 0)

            merged_locally = single_part_active
            certified = certified_pass(pass_id)
            # A method call's base enters each enclosing `if` as region state, and a
            # closure arrives there as None: `.select` must run on a local.
            reads_row = row_reads_row if const_expr(rt_cert) else None

            if merged_locally:
                choose_bucket_prefix(s_hist, s_meta, current_k, zero=zero_on_read)
            if ~merged_locally:
                if const_expr(ordered):
                    save_own_histogram(s_own_hist)
                # Pass 0 is the only one entered owning just the part it started on.
                if const_expr(pass_id > 0):

                    def scan_other(p):
                        # The copy into s_own_hist above reads bins this scan adds to.
                        if const_expr(ordered):
                            gpu.barrier()
                        pass_scan(p, pass_id, current_bits)

                    for_each_other(scan_other)
                flush_local_histogram(pass_id)
                # A certified pass proves the merge finished instead of waiting to
                # be told, so it takes neither the barrier nor the read-back after
                # it -- certified_merge does its own, uncached.
                if const_expr(certified):
                    certified_merge(
                        pass_id,
                        current_k,
                        current_len,
                        take=pass_id == 0,
                    )
                if const_expr(not certified and rt_cert):
                    # A row whose parts all read the row histograms exactly the count
                    # the last pass settled, so its total certifies the merge.
                    row_barrier(barrier_token, skip=row_reads_row)
                    merge_or_certify(pass_id, current_k, current_len, row_reads_row)
                if const_expr(not certified and not rt_cert):
                    row_barrier(barrier_token, take=pass_id == 0)
                    choose_from_global(pass_id, current_k)

            chosen_bucket = s_meta[SMEM_META_THRESHOLD]
            next_k = s_meta[SMEM_META_K]
            next_len = s_meta[SMEM_META_LEN]
            if const_expr(ordered):
                point_at(part)
                accumulate_run_counts(geo.run, pass_id, chosen_bucket)
                for_each_other(
                    lambda p: recount(p, pass_id, current_bits, chosen_bucket)
                )
            next_bits = current_bits | fx.Int32(chosen_bucket << start_bit)
            if const_expr(pass_id == num_passes - 1):
                if const_expr(ordered_early_stop):
                    pass  # the driver emits once for both of its exits
                elif const_expr(ordered and rt_cert):
                    ordered_emit(
                        next_k,
                        next_bits,
                        barrier_token=reads_row.select(
                            fx.Int32(read_emit_token), fx.Int32(emit_barrier_token)
                        ),
                    )
                elif const_expr(ordered):
                    ordered_emit(next_k, next_bits)
                elif const_expr(compact and pass_id > compact_fill_pass):
                    for_each_owned(
                        lambda p: compact_write_entries(p, next_k, next_bits)
                    )
                else:
                    for_each_owned(lambda p: unordered_emit(p, next_k, next_bits))
            return next_k, next_len, next_bits

        def one_workgroup_short_tier():
            # Part 0 selects the whole row alone and emits unordered, or in column order
            # under `ordered_short`. Its keys ascend
            # (`ordered_key`), the reverse of `radix_twiddle_key`, so the two never mix.
            c_shift = fx.Int32(32 - 11)
            c_mid_shift = fx.Int32(10)
            c_bin_mask = fx.Int32((1 << 11) - 1)
            c_low_mask = fx.Int32((1 << 10) - 1)
            c_bin_bits = fx.Int32(11)
            c_low_bits = fx.Int32(10)

            def ordered_key(val):
                # The arithmetic shift broadcasts the sign, so the mask flips only
                # the sign bit of a positive value and every bit of a negative one.
                # An unsigned compare of two keys then orders the floats, which is
                # what makes the histogram's bins ascend.
                # The same NaN rotation as `radix_twiddle_key`, mirrored.
                bits = val.bitcast(fx.Int32)
                return (bits ^ ((bits >> 31) | c_sign_bit)) - c_nan_turn

            def signed_key(val):
                # `ordered_key` biased by the sign bit, so a *signed* compare
                # answers the same ordering. Keep the two in step: the scatter
                # compares this against a threshold assembled from digits the
                # histogram produced under `ordered_key`.
                return ordered_key(val) ^ c_sign_bit

            def ordered_bucket(val):
                return ordered_key(val).shrui(c_shift)

            def radix_bucket(val, shift, mask):
                return ordered_key(val).shrui(shift) & mask

            def clear_hist(hist):
                for h in range(tid, c_bins_i32, c_block_i32):
                    hist[h] = c_zero
                gpu.barrier()

            def choose_threshold(
                hist, meta, target_k, above_slot, threshold_slot, len_slot=None
            ):
                # Hierarchical inclusive block scan over the 2048-bin histogram;
                # each thread owns the contiguous bin pair (2*tid, 2*tid+1). The
                # kth-largest boundary is the first bucket whose inclusive prefix
                # passes ``K' = total - target_k`` (excl <= K' < incl).
                two_tid = tid * fx.Int32(2)
                c0 = hist[two_tid]
                c1 = hist[two_tid + c_one]
                excl0, total = block_scan_one_barrier(s_scan, c0 + c1)
                kprime = total - target_k
                incl0 = excl0 + c0
                incl1 = incl0 + c1

                def emit_find(meta, b, excl, incl):
                    crosses = (excl <= kprime) & (incl > kprime)
                    if crosses:
                        meta[threshold_slot] = b
                        meta[above_slot] = total - incl
                        if const_expr(len_slot is not None):
                            meta[len_slot] = incl - excl

                emit_find(meta, two_tid, excl0, incl0)
                emit_find(meta, two_tid + c_one, incl0, incl1)
                gpu.barrier()

            def clear_meta(meta):
                if tid == c_zero:
                    for meta_slot in range_constexpr(8):
                        meta[fx.Int32(meta_slot)] = c_zero
                    if const_expr(short_cand):
                        meta[fx.Int32(SMEM_META_SHORT_CAND_COUNT)] = c_zero
                gpu.barrier()

            clear_meta(s_meta)

            # Per-chunk bodies for the three radix passes plus the final scatter.
            # Each takes the chunk's first column index and its already-loaded
            # vec4 and feeds a fresh HBM load through the exact same logic.
            def hist_pass1_chunk(col_base, vec):
                def body(j, col_i32):
                    val = vec[j]
                    fx.atomic_add(
                        hist_ptr + ordered_bucket(val), c_one, syncscope=_WORKGROUP
                    )

                over_chunk(col_base, body)

            def store_cand(slot, key, col_i32):
                s_cand_key[slot] = key
                s_cand_col[slot] = col_i32

            def append_cand(key, col_i32):
                slot = fx.atomic_add(
                    meta_ptr + SMEM_META_SHORT_CAND_COUNT, c_one, syncscope=_WORKGROUP
                )
                if slot < c_cand_cap:
                    store_cand(slot, key, col_i32)

            def take_cand(key, col_i32):
                fx.atomic_add(
                    hist_ptr + (key.shrui(c_mid_shift) & c_bin_mask),
                    c_one,
                    syncscope=_WORKGROUP,
                )
                append_cand(key, col_i32)

            def take_front(col_i32):
                pos = fx.atomic_add(
                    meta_ptr + SMEM_META_SHORT_FRONT_COUNT, c_one, syncscope=_WORKGROUP
                )
                store_index(row_indices, pos, col_i32)

            def reset_cands(meta):
                meta[fx.Int32(SMEM_META_SHORT_CAND_COUNT)] = c_zero

            def compact_cands(due, held, new_bound):
                """Keep the stored candidates at or above `new_bound`, in place.

                A survivor of the block at `base` lands below the survivors counted so
                far, so never in a block not yet read. Not `due`, the loop takes zero
                trips, so its barriers sit under no data-dependent branch.
                """
                gpu.barrier()
                if (tid == c_zero) & due:
                    reset_cands(s_meta)
                gpu.barrier()
                for base in range(c_zero, due.select(held, c_zero), c_block_i32):
                    entry = base + tid
                    key = s_cand_key[entry]
                    col_i32 = s_cand_col[entry]
                    gpu.barrier()
                    if (entry < held) & (key.shrui(c_shift) >= new_bound):
                        append_cand(key, col_i32)
                gpu.barrier()

            def short_fused_pass1(fuses):
                """Pass 1 over the row, keeping what ranks at or above the running k-th bucket.

                The k-th largest of the elements seen so far never ranks above the
                row's, so the candidates hold every key at or above the bucket pass 1
                settles. The second-pass slots carry the running bound until pass 2.
                A row that does not fuse takes zero trips. Under `short_defer` the
                first steps only count, and are read again against the last bound.
                """
                span_log2 = int.bit_length(block_threads * fused_vecs) - 1
                steps = fuses.select(
                    (vec_blocks_i32 + fx.Int32((1 << span_log2) - 1)).shrui(
                        fx.Int32(span_log2)
                    ),
                    c_zero,
                )
                if const_expr(short_defer < -1):
                    # Half the row's steps, and all of them past -short_defer columns.
                    defer_steps = (row_len > fx.Int32(-short_defer)).select(
                        steps, steps.shrui(c_one)
                    )
                elif const_expr(short_defer < 0):
                    # A quarter of the steps, at least 2, at most half and the defer cap.
                    half_steps = steps.shrui(c_one)
                    quarter = (steps + fx.Int32(3)).shrui(fx.Int32(2))
                    quarter = (quarter < fx.Int32(2)).select(fx.Int32(2), quarter)
                    defer_steps = (quarter < half_steps).select(quarter, half_steps)
                    c_defer_cap = fx.Int32(SHORT_DEFER_CAP)
                    defer_steps = (defer_steps > c_defer_cap).select(
                        c_defer_cap, defer_steps
                    )
                elif const_expr(short_defer):
                    # Clamped, so a row that does not fuse re-reads nothing.
                    c_defer = fx.Int32(short_defer)
                    defer_steps = (c_defer < steps).select(c_defer, steps)
                fill_from = c_zero
                if const_expr(short_defer):
                    fill_from = defer_steps

                def step_bases(step):
                    return [
                        (
                            (step * fx.Int32(fused_vecs) + fx.Int32(v)) * c_block_i32
                            + tid
                        )
                        * c_vec
                        for v in range_constexpr(fused_vecs)
                    ]

                def fused_step(step, bases, vecs):
                    elems = []
                    for col_base, vec in zip(bases, vecs):
                        for j in range_constexpr(LOAD_VEC):
                            col_i32 = col_base + fx.Int32(j)
                            valid = col_i32 < row_len
                            key = ordered_key(vec[j])
                            bucket = key.shrui(c_shift)
                            if valid:
                                fx.atomic_add(
                                    hist_ptr + bucket, c_one, syncscope=_WORKGROUP
                                )
                            elems.append((col_i32, key, bucket, valid))
                    # A skipped update keeps an older bound, looser but still safe.
                    update = (step & (step + c_one)) == c_zero
                    if const_expr(short_defer < 0):
                        # The first appending step and the deferred re-read each start
                        # from a bound over everything counted before them.
                        update = (
                            update
                            | (step + c_one == defer_steps)
                            | (step + c_one == steps)
                        )
                    if const_expr(short_update):
                        every = fx.Int32(short_update - 1)
                        update = update | (
                            (step >= fill_from)
                            & (((step - fill_from) & every) == every)
                        )
                    if update:
                        gpu.barrier()
                        choose_threshold(
                            s_hist,
                            s_meta,
                            c_top_k,
                            SMEM_META_SHORT_SECOND_ABOVE,
                            SMEM_META_SHORT_SECOND_THRESHOLD,
                        )
                        if const_expr(short_compact):
                            held = s_meta[SMEM_META_SHORT_CAND_COUNT]
                            # Past the cap some were dropped, and the row re-reads anyway.
                            due = (held > fx.Int32(short_compact)) & (
                                held <= c_cand_cap
                            )
                            compact_cands(
                                due, held, s_meta[SMEM_META_SHORT_SECOND_THRESHOLD]
                            )
                    bound = s_meta[SMEM_META_SHORT_SECOND_THRESHOLD]
                    for col_i32, key, bucket, valid in elems:
                        keep = valid & (bucket >= bound)
                        if const_expr(short_defer):
                            keep = keep & (step >= fill_from)
                        if keep:
                            append_cand(key, col_i32)

                # Under `short_prefetch` a step's loads go out a step early. A row that
                # does not fuse still loads step 0, which its re-read then hits in cache.
                fill_init = (
                    [load_row_vec(b) for b in step_bases(c_zero)]
                    if const_expr(short_prefetch)
                    else [c_zero]
                )
                for step_b, fill_state in range(
                    fx.Index(0), fx.Index(steps), fx.Index(1), init=fill_init
                ):
                    step = fx.Int32(step_b)
                    bases = step_bases(step)
                    if const_expr(short_prefetch):
                        vecs = [Vec(fill_state[v]) for v in range_constexpr(fused_vecs)]
                        after = (step + c_one < steps).select(step + c_one, step)
                        next_vecs = [load_row_vec(b) for b in step_bases(after)]
                    else:
                        vecs = [load_row_vec(b) for b in bases]
                    fused_step(step, bases, vecs)
                    yield next_vecs if const_expr(short_prefetch) else [fill_state[0]]
                if const_expr(short_defer):
                    # The last update ended on a barrier and nothing wrote the bound since.
                    bound = s_meta[SMEM_META_SHORT_SECOND_THRESHOLD]
                    deferred = defer_steps * fx.Int32(fused_vecs) * c_block_i32
                    deferred = (deferred < vec_blocks_i32).select(
                        deferred, vec_blocks_i32
                    )
                    for vblk in range(tid, deferred, c_block_i32):
                        col_base = vblk * c_vec
                        vec = load_row_vec(col_base)
                        for j in range_constexpr(LOAD_VEC):
                            col_i32 = col_base + fx.Int32(j)
                            key = ordered_key(vec[j])
                            if (col_i32 < row_len) & (key.shrui(c_shift) >= bound):
                                append_cand(key, col_i32)

            def cand_pass(count, body):
                for entry in range(tid, count, c_block_i32):
                    body(s_cand_key[entry], s_cand_col[entry])

            def hist_pass2_cand(key, col_i32, first_threshold):
                if key.shrui(c_shift) == first_threshold:
                    fx.atomic_add(
                        hist_ptr + (key.shrui(c_mid_shift) & c_bin_mask),
                        c_one,
                        syncscope=_WORKGROUP,
                    )

            def hist_pass3_cand(key, col_i32, high_mid_prefix):
                if key.shrui(c_mid_shift) == high_mid_prefix:
                    fx.atomic_add(
                        hist_ptr + (key & c_low_mask), c_one, syncscope=_WORKGROUP
                    )

            def hist_pass2_chunk(col_base, vec, first_threshold):
                if const_expr(short_cand):
                    # Everything above the first boundary bucket is top k already, so
                    # it is written out here unless the emit orders it; the bucket
                    # itself goes to LDS.
                    def body(j, col_i32):
                        key = ordered_key(vec[j])
                        bucket = key.shrui(c_shift)
                        if bucket == first_threshold:
                            take_cand(key, col_i32)
                        if const_expr(not ordered):  # noqa: SIM102 - constexpr guard
                            if bucket > first_threshold:
                                take_front(col_i32)

                else:

                    def body(j, col_i32):
                        val = vec[j]
                        if ordered_bucket(val) == first_threshold:
                            fx.atomic_add(
                                hist_ptr + radix_bucket(val, c_mid_shift, c_bin_mask),
                                c_one,
                                syncscope=_WORKGROUP,
                            )

                over_chunk(col_base, body)

            def hist_pass3_chunk(col_base, vec, high_mid_prefix):
                def body(j, col_i32):
                    val = vec[j]
                    key = ordered_key(val)
                    if key.shrui(c_mid_shift) == high_mid_prefix:
                        fx.atomic_add(
                            hist_ptr + (key & c_low_mask), c_one, syncscope=_WORKGROUP
                        )

                over_chunk(col_base, body)

            def final_scatter_chunk(col_base, vec, kth_signed, num_needed):
                def body(j, col_i32):
                    val = vec[j]
                    key = signed_key(val)
                    strictly_above = key > kth_signed
                    at_boundary = key == kth_signed
                    if strictly_above:
                        pos = fx.atomic_add(
                            meta_ptr + SMEM_META_SHORT_FRONT_COUNT,
                            c_one,
                            syncscope=_WORKGROUP,
                        )
                        store_index(row_indices, pos, col_i32)
                    if at_boundary:
                        back = fx.atomic_add(
                            meta_ptr + SMEM_META_SHORT_BACK_COUNT,
                            c_one,
                            syncscope=_WORKGROUP,
                        )
                        if back < num_needed:
                            out_pos = c_top_k - c_one - back
                            store_index(row_indices, out_pos, col_i32)

                over_chunk(col_base, body)

            def scatter_one(key, col_i32, kth_signed, num_needed, eligible):
                strictly_above = (key > kth_signed) & eligible
                at_boundary = key == kth_signed
                if strictly_above:
                    take_front(col_i32)
                if at_boundary:
                    back = fx.atomic_add(
                        meta_ptr + SMEM_META_SHORT_BACK_COUNT,
                        c_one,
                        syncscope=_WORKGROUP,
                    )
                    if back < num_needed:
                        out_pos = c_top_k - c_one - back
                        store_index(row_indices, out_pos, col_i32)

            def final_scatter_rest(col_base, vec, kth_signed, num_needed, rest):
                # Once pass 2 has read the row, only the first boundary bucket is
                # left to place: the keys above it went out during that pass.
                def body(j, col_i32):
                    key = ordered_key(vec[j])
                    eligible = (~rest) | (key.shrui(c_shift) == first_threshold)
                    scatter_one(
                        key ^ c_sign_bit, col_i32, kth_signed, num_needed, eligible
                    )

                over_chunk(col_base, body)

            # Reread driver: stream the whole valid row from HBM once per pass.
            # This keeps the short tier's VGPR footprint low while sharing the
            # same per-chunk logic across radix passes and final scatter.
            def reread_pass(chunk_fn):
                for vblk in range(tid, vec_blocks_i32, c_block_i32):
                    col_base = vblk * c_vec
                    chunk_fn(col_base, load_row_vec(col_base))

            def ordered_walk(kth_signed, num_needed, active):
                """Write the picks in column order, ties keeping the smallest columns.

                An inactive walk takes zero trips, so its barriers stay out of any branch.
                """
                run = fx.slice(s_runs, (c_zero, None))
                if tid == c_zero:
                    reset_tile_counts(run)
                gpu.barrier()
                c_block_log2 = fx.Int32(int.bit_length(block_threads) - 1)
                steps = active.select(
                    (vec_blocks_i32 + c_block_i32 - c_one).shrui(c_block_log2), c_zero
                )
                for step_b, walk_state in range(
                    fx.Index(0), fx.Index(steps), fx.Index(1), init=[c_zero]
                ):
                    col_base = (fx.Int32(step_b) * c_block_i32 + tid) * c_vec
                    vec = load_row_vec(col_base)
                    cols = []
                    n_selected = c_zero
                    n_tied = c_zero
                    for j in range_constexpr(LOAD_VEC):
                        col_i32 = col_base + fx.Int32(j)
                        key = signed_key(vec[j])
                        in_row = col_i32 < row_len
                        selected = (in_row & (key > kth_signed)).select(c_one, c_zero)
                        tied = (in_row & (key == kth_signed)).select(c_one, c_zero)
                        cols.append((col_i32, selected, tied))
                        n_selected = n_selected + selected
                        n_tied = n_tied + tied
                    ordered_place(
                        run, cols, n_selected, n_tied, c_zero, c_zero, num_needed
                    )
                    yield [walk_state[0]]

            def bitmap_emit(kth_signed, num_needed, cands_whole, active, tie_len=None):
                """Write the top k in column order through a bitmap over the dead histogram.

                Without `bitmap_chunks` the top k must be unique. Inactive, it marks and
                stores nothing but still reaches its barriers.
                """
                words_per_thread = num_buckets // block_threads
                c_word_bits = fx.Int32(5)
                c_word_mask = fx.Int32(31)

                def place(chunk_len, base, offset):
                    """Write the marked columns of one bitmap's worth of the row, in order."""
                    # Each thread owns the smallest power-of-two column span that covers
                    # the row across the block, so a short row keeps every thread busy.
                    span_cols = (chunk_len + c_block_i32 - c_one).shrui(
                        fx.Int32(int.bit_length(block_threads) - 1)
                    )
                    c_max_span_log2 = fx.Int32(5 + words_per_thread.bit_length() - 1)
                    span_log2 = fx.Int32(32) - fx.Int32(fx.math.ctlz(span_cols - c_one))
                    span_log2 = (span_log2 > c_max_span_log2).select(
                        c_max_span_log2, span_log2
                    )
                    span = c_one << span_log2
                    low_mask = (span >= fx.Int32(32)).select(
                        fx.Int32(-1), (c_one << (span & c_word_mask)) - c_one
                    )
                    first_col = tid << span_log2
                    cols = []
                    count = c_zero
                    for w in range_constexpr(words_per_thread):
                        col_base = first_col + fx.Int32(32 * w)
                        owned = active & (fx.Int32(32 * w) < span)
                        raw = s_hist[col_base.shrui(c_word_bits)]
                        bits = owned.select(
                            raw.shrui(col_base & c_word_mask) & low_mask, c_zero
                        )
                        if const_expr(base is not None):
                            col_base = base + col_base
                        cols.append((col_base, bits))
                        count = count + fx.Int32(fx.math.ctpop(bits))
                    pos, total = block_exclusive_scan_i32(
                        s_scan, count, with_total=True
                    )
                    if const_expr(offset is not None):
                        pos = pos + offset
                    for col_base, word in cols:
                        while word != c_zero:
                            store_index(
                                row_indices,
                                pos,
                                col_base + fx.Int32(fx.math.cttz(word)),
                            )
                            pos = pos + c_one
                            word = word & (word - c_one)
                    return total

                if const_expr(not bitmap_chunks):
                    clear_hist(s_hist)

                    def mark(key_signed, col_i32):
                        picked = (key_signed > kth_signed) | (
                            (key_signed == kth_signed) & (num_needed > c_zero)
                        )
                        if picked:
                            fx.atomic_or(
                                hist_ptr + col_i32.shrui(c_word_bits),
                                c_one << (col_i32 & c_word_mask),
                                syncscope=_WORKGROUP,
                            )

                    def mark_chunk(col_base, vec):
                        over_chunk(
                            col_base,
                            lambda j, col_i32: mark(signed_key(vec[j]), col_i32),
                        )

                    if const_expr(short_fused):
                        if active & cands_whole:
                            cand_pass(
                                s_meta[SMEM_META_SHORT_CAND_COUNT],
                                lambda key, col: mark(key ^ c_sign_bit, col),
                            )
                        if active & ~cands_whole:
                            reread_pass(mark_chunk)
                    else:
                        if active:
                            reread_pass(mark_chunk)
                    gpu.barrier()
                    place(row_len, None, None)
                    return

                cand_total = s_meta[SMEM_META_SHORT_CAND_COUNT]
                # Ties not all taken keep the smallest columns. Two digits of the
                # reversed column (11 + 10 bits) over the candidates find the last one,
                # the way `choose_threshold` finds the k-th key.
                c_rev = fx.Int32(BITMAP_CHUNKS_MAX_COLS - 1)
                c_rev_low = fx.Int32(10)
                need_tie = (
                    active
                    & cands_whole
                    & (num_needed > c_zero)
                    & (tie_len != num_needed)
                )

                def tie_hist_high(key, col_i32):
                    if (key ^ c_sign_bit) == kth_signed:
                        fx.atomic_add(
                            hist_ptr + (c_rev - col_i32).shrui(c_rev_low),
                            c_one,
                            syncscope=_WORKGROUP,
                        )

                def tie_hist_low(key, col_i32, tie_high):
                    rev = c_rev - col_i32
                    if ((key ^ c_sign_bit) == kth_signed) & (
                        rev.shrui(c_rev_low) == tie_high
                    ):
                        fx.atomic_add(
                            hist_ptr + (rev & fx.Int32(1023)),
                            c_one,
                            syncscope=_WORKGROUP,
                        )

                # Zero trips unless ties must be cut, so no barrier sits under a branch.
                for _ in range(
                    fx.Index(0), fx.Index(need_tie.select(c_one, c_zero)), fx.Index(1)
                ):
                    clear_hist(s_hist)
                    cand_pass(cand_total, tie_hist_high)
                    gpu.barrier()
                    choose_threshold(
                        s_hist,
                        s_meta,
                        num_needed,
                        SMEM_META_SHORT_FIRST_ABOVE,
                        SMEM_META_SHORT_FIRST_THRESHOLD,
                    )
                    tie_high = s_meta[SMEM_META_SHORT_FIRST_THRESHOLD]
                    need_low = num_needed - s_meta[SMEM_META_SHORT_FIRST_ABOVE]
                    clear_hist(s_hist)
                    cand_pass(
                        cand_total,
                        lambda key, col: tie_hist_low(
                            key, col, tie_high  # noqa: B023 - called in this iteration
                        ),
                    )
                    gpu.barrier()
                    choose_threshold(
                        s_hist,
                        s_meta,
                        need_low,
                        SMEM_META_SHORT_SECOND_ABOVE,
                        SMEM_META_SHORT_SECOND_THRESHOLD,
                    )
                tie_cut = c_rev - (
                    (s_meta[SMEM_META_SHORT_FIRST_THRESHOLD] << c_rev_low)
                    | s_meta[SMEM_META_SHORT_SECOND_THRESHOLD]
                )
                tie_col_max = need_tie.select(
                    tie_cut,
                    (num_needed > c_zero).select(fx.Int32(0x7FFFFFFF), fx.Int32(-1)),
                )
                c_chunk = fx.Int32(ORDERED_BITMAP_COLS)
                c_chunk_log2 = fx.Int32(ORDERED_BITMAP_COLS.bit_length() - 1)
                c_chunk_vecs = fx.Int32(ORDERED_BITMAP_COLS // LOAD_VEC)

                def mark_in(key_signed, col_i32, base):
                    rel = col_i32 - base
                    picked = (
                        (rel >= c_zero)
                        & (rel < c_chunk)
                        & (
                            (key_signed > kth_signed)
                            | ((key_signed == kth_signed) & (col_i32 <= tie_col_max))
                        )
                    )
                    if picked:
                        fx.atomic_or(
                            hist_ptr + rel.shrui(c_word_bits),
                            c_one << (rel & c_word_mask),
                            syncscope=_WORKGROUP,
                        )

                def reread_in(base):
                    """Mark from one chunk's columns of the row only."""
                    vbase = base.shrui(fx.Int32(LOAD_VEC_LOG2))
                    vend = vbase + c_chunk_vecs
                    vend = (vend > vec_blocks_i32).select(vec_blocks_i32, vend)
                    for vblk in range(vbase + tid, vend, c_block_i32):
                        col_base = vblk * c_vec
                        vec = load_row_vec(col_base)
                        over_chunk(
                            col_base,
                            lambda j, col_i32: mark_in(
                                signed_key(vec[j]),  # noqa: B023 - called here
                                col_i32,
                                base,
                            ),
                        )

                n_chunks = active.select(
                    (row_len + c_chunk - c_one).shrui(c_chunk_log2), c_zero
                )
                for chunk_b, chunk_state in range(
                    fx.Index(0), fx.Index(n_chunks), fx.Index(1), init=[c_zero]
                ):
                    base = fx.Int32(chunk_b) << c_chunk_log2
                    clear_hist(s_hist)
                    if const_expr(short_fused):
                        if cands_whole:
                            cand_pass(
                                cand_total,
                                lambda key, col: mark_in(
                                    key ^ c_sign_bit,
                                    col,
                                    base,  # noqa: B023 - called in this iteration
                                ),
                            )
                        if ~cands_whole:
                            reread_in(base)
                    else:
                        reread_in(base)
                    gpu.barrier()
                    rest = row_len - base
                    total = place(
                        (rest > c_chunk).select(c_chunk, rest), base, chunk_state[0]
                    )
                    yield [chunk_state[0] + total]

            # Pass 1: high 11 bits over the whole valid row.
            clear_hist(s_hist)
            if const_expr(short_fused):
                fuses = row_len >= fx.Int32(SHORT_FUSED_MIN_LEN)
                # Both loops are emitted and the unused one takes zero trips, so the
                # running bound's barriers sit under no data-dependent branch.
                short_fused_pass1(fuses)
                if ~fuses:
                    reread_pass(lambda cb, v: hist_pass1_chunk(cb, v))
            else:
                reread_pass(lambda cb, v: hist_pass1_chunk(cb, v))
            gpu.barrier()
            choose_threshold(
                s_hist,
                s_meta,
                c_top_k,
                SMEM_META_SHORT_FIRST_ABOVE,
                SMEM_META_SHORT_FIRST_THRESHOLD,
                SMEM_META_SHORT_FIRST_LEN if short_early_stop else None,
            )
            first_threshold = s_meta[SMEM_META_SHORT_FIRST_THRESHOLD]
            # A boundary bucket holding exactly the count still needed ends the
            # selection: every key from the bucket's first one up is top k and none
            # ties, so the scatter takes the key below it and no boundary slots.
            # That first key is never zero, since the short tier has row_len > top_k.
            # The test reads LDS after the scan's barrier, so the workgroup agrees
            # and the barriers in the passes it skips stay uniform.
            never = c_one == c_zero
            first_settled = never
            # Whether the candidates hold every key the scatter needs (never, for a row
            # that stops after an unfused pass 1). Bound in every build: the dynamic
            # `if ~first_settled` below assigns both, so its rewrite yields them.
            compacted = never
            cand_count = c_zero
            if const_expr(short_fused):
                compacted = fuses & (s_meta[SMEM_META_SHORT_CAND_COUNT] <= c_cand_cap)
            # Only the fused fill's candidates hold the keys above the boundary bucket too.
            cands_whole = compacted
            kth_signed = c_zero
            num_needed = c_zero
            tie_len = c_zero
            if const_expr(short_early_stop):
                need_after_first = c_top_k - s_meta[SMEM_META_SHORT_FIRST_ABOVE]
                first_settled = s_meta[SMEM_META_SHORT_FIRST_LEN] == need_after_first
                kth_signed = ((first_threshold << c_shift) ^ c_sign_bit) - c_one
            if ~first_settled:
                # Pass 2: mid 11 bits within the high boundary bucket.
                clear_hist(s_hist)
                if const_expr(short_fused):
                    # An overflowed fill restarts from the row, as the unfused tier
                    # does. Every thread read `compacted` before clear_hist's barrier,
                    # so tid 0 may reset the count now.
                    if (tid == c_zero) & fuses & ~compacted:
                        reset_cands(s_meta)
                    gpu.barrier()
                    if compacted:
                        cand_pass(
                            s_meta[SMEM_META_SHORT_CAND_COUNT],
                            lambda key, col: hist_pass2_cand(key, col, first_threshold),
                        )
                    if ~compacted:
                        reread_pass(
                            lambda cb, v: hist_pass2_chunk(cb, v, first_threshold)
                        )
                else:
                    reread_pass(lambda cb, v: hist_pass2_chunk(cb, v, first_threshold))
                gpu.barrier()
                if const_expr(not short_early_stop):
                    need_after_first = c_top_k - s_meta[SMEM_META_SHORT_FIRST_ABOVE]
                choose_threshold(
                    s_hist,
                    s_meta,
                    need_after_first,
                    SMEM_META_SHORT_SECOND_ABOVE,
                    SMEM_META_SHORT_SECOND_THRESHOLD,
                    SMEM_META_SHORT_SECOND_LEN if short_early_stop else None,
                )
                second_threshold = s_meta[SMEM_META_SHORT_SECOND_THRESHOLD]
                # Bits 10..31 of the key that pass 3 must match, assembled once so
                # the scan compares one field instead of two digits.
                high_mid_prefix = (first_threshold << c_bin_bits) | second_threshold
                if const_expr(short_cand):
                    cand_count = s_meta[SMEM_META_SHORT_CAND_COUNT]
                    compacted = cand_count <= c_cand_cap
                second_settled = never
                if const_expr(short_early_stop):
                    need_after_second = (
                        need_after_first - s_meta[SMEM_META_SHORT_SECOND_ABOVE]
                    )
                    second_settled = (
                        s_meta[SMEM_META_SHORT_SECOND_LEN] == need_after_second
                    )
                    kth_signed = ((high_mid_prefix << c_low_bits) ^ c_sign_bit) - c_one
                if ~second_settled:
                    # Pass 3: low 10 bits within the high+mid boundary.
                    clear_hist(s_hist)
                    if const_expr(short_cand):
                        if compacted:
                            cand_pass(
                                cand_count,
                                lambda key, col: hist_pass3_cand(
                                    key, col, high_mid_prefix
                                ),
                            )
                        if ~compacted:
                            reread_pass(
                                lambda cb, v: hist_pass3_chunk(cb, v, high_mid_prefix)
                            )
                    else:
                        reread_pass(
                            lambda cb, v: hist_pass3_chunk(cb, v, high_mid_prefix)
                        )
                    gpu.barrier()
                    if const_expr(not short_early_stop):
                        need_after_second = (
                            need_after_first - s_meta[SMEM_META_SHORT_SECOND_ABOVE]
                        )
                    choose_threshold(
                        s_hist,
                        s_meta,
                        need_after_second,
                        SMEM_META_SHORT_THIRD_ABOVE,
                        SMEM_META_SHORT_THIRD_THRESHOLD,
                        SMEM_META_SHORT_THIRD_LEN if ordered_bitmap else None,
                    )
                    third_threshold = s_meta[SMEM_META_SHORT_THIRD_THRESHOLD]
                    third_above = s_meta[SMEM_META_SHORT_THIRD_ABOVE]
                    num_needed = need_after_second - third_above
                    if const_expr(ordered_bitmap):
                        tie_len = s_meta[SMEM_META_SHORT_THIRD_LEN]
                    # The three settled digits are the three fields of one key.
                    # Biasing it the way `signed_key` biases an element turns the
                    # scatter's ranking test into a single compare.
                    kth_signed = (
                        (high_mid_prefix << c_low_bits) | third_threshold
                    ) ^ c_sign_bit

            if const_expr(ordered_bitmap):
                # A unique top k needs no tie order. Both emits run; the unused one
                # takes zero trips, so no barrier sits under the choice.
                unique = (num_needed == c_zero) | (tie_len == num_needed)
                if const_expr(bitmap_chunks):
                    # The tie cut needs every tied key in LDS; past that the walk orders ties.
                    use_bitmap = (unique | cands_whole) & (
                        row_len <= fx.Int32(BITMAP_CHUNKS_MAX_COLS)
                    )
                else:
                    use_bitmap = unique & (row_len <= fx.Int32(ORDERED_BITMAP_COLS))
                bitmap_emit(kth_signed, num_needed, cands_whole, use_bitmap, tie_len)
                ordered_walk(kth_signed, num_needed, ~use_bitmap)
            elif const_expr(ordered_short):
                ordered_walk(kth_signed, num_needed, ~never)
            # Final phase: direct atomic-append write (LDS counters only).
            elif const_expr(short_cand):
                if compacted:
                    cand_pass(
                        s_meta[SMEM_META_SHORT_CAND_COUNT],
                        lambda key, col: scatter_one(
                            key ^ c_sign_bit, col, kth_signed, num_needed, ~never
                        ),
                    )
                if ~compacted:
                    reread_pass(
                        lambda cb, v: final_scatter_rest(
                            cb, v, kth_signed, num_needed, ~first_settled
                        )
                    )
            else:
                reread_pass(
                    lambda cb, v: final_scatter_chunk(cb, v, kth_signed, num_needed)
                )

        # Direct-fill: rows with row_len <= top_k (part 0 only) emit identity indices + -1.
        direct_fill = row_len <= c_top_k
        direct_fill_active = (part == c_zero) & direct_fill
        direct_fill_iters = direct_fill_active.select(c_top_k, c_zero)
        for out_col_i32 in range(tid, direct_fill_iters, c_block_i32):
            valid = out_col_i32 < row_len
            out_val = valid.select(out_col_i32, fx.Int32(-1))
            store_index(row_indices, out_col_i32, out_val)

        if const_expr(short_tier):
            short_active = short_row & (part == c_zero) & (row_len > c_top_k)
            if short_active:
                one_workgroup_short_tier()
            if const_expr(short_tier_by_len):
                persistent_active = (
                    (row_len > c_top_k) & (part < active_parts) & (~short_active)
                )
            else:
                persistent_active = (
                    (row_len > c_top_k) & (part < active_parts) & (~single_part_active)
                )
        else:
            persistent_active = (row_len > c_top_k) & (part < active_parts)

        def claim_own_part(meta):
            """tid 0 only: own this workgroup's part unless a waiting peer took it."""
            my_bit = c_one << part
            put(meta, SMEM_META_OWNED, my_bit)
            if ~single_part_active:
                prev = fx.atomic_or(
                    counter_ptr(COUNTER_CLAIM), my_bit, syncscope=_AGENT
                )
                put(meta, SMEM_META_OWNED, owns(prev, part).select(c_zero, my_bit))

        def select_row():
            """Every pass and the emit, for the parts this workgroup owns.

            Pass 0's scan of its own part has already run.
            """
            local_k = c_top_k
            local_len = row_len
            kth_bits = c_zero
            # A local for the same reason as in finish_pass.
            reads_row = row_reads_row if const_expr(rt_cert) else None
            if early_stop:
                # `early` is read off the row's merged histogram, so every block on
                # the row computes the same value and they skip the last pass
                # together. Nothing here may make it block-local: where the
                # certificate is off that last pass carries a row_barrier, and a row
                # whose blocks disagreed about reaching it would hang.
                for pass_id in range_constexpr(num_passes - 1):
                    local_k, local_len, kth_bits = scan_pass(
                        pass_id,
                        local_k,
                        kth_bits,
                        barrier_token_for(pass_id),
                        local_len,
                        scanned=pass_id == 0,
                    )
                last_pass = num_passes - 1
                settled_bit = max(32 - last_pass * BITS_PER_PASS, 0)
                early = local_len == local_k
                if const_expr(compact and not (buffer_early_stop or compact_early)):
                    # Row-uniform, so the row's blocks still agree on `early`.
                    if const_expr(short_rows_read_row):
                        early = early & row_reads_row
                    else:
                        early = early & (row_len < compact_min)
                if const_expr(compact_early):
                    # A part without a buffer is marked spilled and walks its run, so
                    # one writer serves both, one row-uniform branch deep.
                    if early:
                        for_each_owned(
                            lambda p: compact_write_entries(
                                p, local_k, kth_bits, fx.Int32(-(1 << settled_bit))
                            )
                        )
                elif const_expr(not ordered):  # noqa: SIM102 - constexpr guard
                    if early:
                        for_each_owned(
                            lambda p: early_write_all(p, settled_bit, kth_bits, local_k)
                        )
                if ~early:
                    local_k, local_len, kth_bits = scan_pass(
                        last_pass,
                        local_k,
                        kth_bits,
                        barrier_token_for(last_pass),
                        local_len,
                    )
                if const_expr(ordered):
                    # Both exits share this emit; the key mask and the barrier
                    # token tell it which pass settled the row.
                    key_mask = early.select(fx.Int32(-(1 << settled_bit)), fx.Int32(-1))
                    emit_token = early.select(
                        fx.Int32(barrier_token_for(last_pass)),
                        fx.Int32(emit_barrier_token),
                    )
                    if const_expr(rt_cert):
                        emit_token = reads_row.select(
                            fx.Int32(read_emit_token), emit_token
                        )
                    ordered_emit(local_k, kth_bits, key_mask, emit_token)
            else:
                for pass_id in range_constexpr(num_passes):
                    local_k, local_len, kth_bits = scan_pass(
                        pass_id,
                        local_k,
                        kth_bits,
                        barrier_token_for(pass_id),
                        local_len,
                        scanned=pass_id == 0,
                    )

        if persistent_active:
            # The claim's result is waited on only by wave 0, while the rest scan.
            if tid == c_zero:
                claim_own_part(s_meta)
            clear_local_histogram(s_hist)
            pass_scan(part, 0, c_zero)
            # Arriving to find its part taken, a workgroup only counts itself out.
            if owned_mask() != c_zero:
                select_row()

            # Leave the row's control slots zero for the next launch. A one-part
            # row touched only the emit's output counters. On a multi-part row the
            # last part out clears the row: each peer's exit add releases its last
            # use of the slots, so nothing lands behind the clear.
            def clear_out_counters(ctrs):
                for counter in (COUNTER_OUT_FRONT, COUNTER_OUT_BACK):
                    ctrs[counter, 0] = c_zero

            def clear_row_control(ctrl):
                for ctrl_idx in range(tid, fx.Int32(CONTROL_ROW_SLOTS), c_block_i32):
                    ctrl[ctrl_idx] = c_zero

            gpu.barrier()
            if single_part_active:
                if tid == c_zero:
                    clear_out_counters(counters_buf)
            else:
                if tid == c_zero:
                    arrived = fx.atomic_add(
                        counter_ptr(COUNTER_EXIT),
                        c_one,
                        syncscope=_AGENT,
                        ordering=fx.AtomicOrdering.AcqRel,
                    )
                    s_meta[SMEM_META_EXIT] = arrived
                gpu.barrier()
                if s_meta[SMEM_META_EXIT] == active_parts - c_one:
                    if tid == c_zero:
                        ws_poll(counter_ptr(COUNTER_EXIT), fx.AtomicOrdering.Acquire)
                    gpu.barrier()
                    clear_row_control(row_control)

    launch_attrs = {"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else None

    @flyc.jit
    def launcher(
        logits: fx.Tensor,
        next_n: fx.Int32,
        seq_lens: fx.Tensor,
        row_starts: fx.Tensor,
        indices: fx.Tensor,
        values: fx.Tensor,
        control: fx.Tensor,
        scratch: fx.Tensor,
        num_rows: fx.Int32,
        width: fx.Int32,
        stride0: fx.Int64,
        stride1: fx.Int32,
        blocks_per_row: fx.Int32,
        long_parts: fx.Int32,
        parts_magic: fx.Int32,
        short_max: fx.Int32,
        compact_min: fx.Int32,
        alone_max: fx.Int32,
        stream: fx.Stream,
    ) -> None:
        grid_y = fx.Index(num_rows)
        topk_per_row_decode_adaptive_kernel(
            logits,
            next_n,
            seq_lens,
            row_starts,
            indices,
            values,
            control,
            scratch,
            stride0,
            width,
            long_parts,
            parts_magic,
            short_max,
            compact_min,
            alone_max,
            value_attrs=launch_attrs,
        ).launch(
            grid=(1 if single_workgroup else fx.Index(blocks_per_row), grid_y, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launcher
