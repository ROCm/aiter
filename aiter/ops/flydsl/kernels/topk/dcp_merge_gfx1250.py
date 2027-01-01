# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: the ids of the 2,048 best candidates of all DCP ranks, for every row.

A row holds 2,048 records of each of 4 or 8 ranks, as topk_prefill_gfx1250 writes them:
the key of the score in the high word, ~id in the low word, INT64_MIN for an empty slot.
The larger record wins, so equal scores go to the lower id. One work-group of 4 waves
takes one row:

1. One wave gets its first 16 loads out before all others: a sample of 1,024 keys over
   all ranks. It gives a window of keys that most likely holds the 2,048th one.
2. All waves split the row: records above the window win, those in it form the band.
3. A histogram of the band gives the bin of the 2,048th key. The band's records above it
   win too, and the at most 32 of the bin are ranked by comparison.

If more than 32 records share the last bin, ``narrow`` takes their keys and then their
ids apart. The counts of step 2 prove that the window was right. If it was not, if the
band is too large or if the row has fewer than 2,048 records, ``_search`` does the same
with the whole row.
"""

from functools import reduce
from operator import add, or_

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..gfx1250_ops import (
    cndmask_b32,
    ds_store_b32_masked,
    ds_store_b64_masked,
    opaque_sgpr_i64,
    prefetch_long_code,
    unlikely,
)
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .dcp_ops_gfx1250 import (
    BEHIND,
    BINS,
    INT_MIN,
    LAST_BIN,
    RANKS,
    TOPK,
    WAVES,
    band_distances,
    find_bin,
    find_window,
    high_half,
    narrow,
    take,
)
from .wave_ops_gfx1250 import (
    WAVE,
    ballot,
    barrier,
    byte_addr,
    end_lanes,
    fence,
    global_ptr,
    global_store,
    hidden,
    lds_add,
    lds_fill4,
    lds_load,
    lds_loads,
    lds_store,
    lds_store2,
    lds_store4,
    no_word,
    popcount,
    rank_in,
    readlane,
    uniform,
)

# A step is 8 loads of 2 records per lane. At most 3 steps are in registers or in flight.
LOADS = 8
HELD = 3
SAMPLE_STEPS = 2  # 1,024 records of a wave
LIST_BYTES = 8 * TOPK  # of one rank
# Of the usual way, and of each of the two others behind it.
CODE_BYTES = {4: 20480, 8: 32768}
RARE_CODE_BYTES = {4: 17408, 8: 28672}
WAVES_PER_EU = {4: 8, 8: 4}
WON = 0  # the word of a record in front of all others, BEHIND: behind them


class _Row:
    """Layout and addresses of a row."""

    def __init__(self, ranks: int):
        self.ranks = ranks
        self.band = 4096 if ranks == 8 else 2048
        # Byte offsets in LDS. Records: the winners, the band, one sink per lane. A lane
        # with nothing to store writes to its sink, so EXEC does not change.
        self.records = 0
        self.hist = 8 * (TOPK + self.band + WAVES * WAVE)
        self.window = self.hist + 4 * BINS
        self.last = self.window + 16 * WAVE
        self.count = self.last + 8 * LAST_BIN  # winners + (records in the band << 16)
        self.last_count = self.count + 4
        self.lds_bytes = self.count + 16


def _load_step(r, step):
    """8 loads of this lane: (low words, high words) of 16 records.

    Each step reads 4 KB per wave. The pattern spreads every step over all ranks and over
    the quarters of their lists, so that two steps of one wave are a fair sample.
    """
    lows, highs = [], []
    for i in range(LOADS):
        pair = 4 * step + (i >> 1)
        quarter = (pair // r.ranks + i) & 3
        at = pair % r.ranks * LIST_BYTES + (i & 1) * 2048 + quarter * 512
        place = r.places[(i * 3 + (i >> 2) + step) & 3]
        ptr = global_ptr(r.row + fx.Int64(fx.Uint32(place)) + fx.Int64(at), T.i32, 16)
        v = fx.generic_load(ptr, dtype=fx.Int32, count=4)
        lows += [v[0], v[2]]
        highs += [v[1], v[3]]
    return lows, highs


def _store_records(r, lows, highs, above, inside, first, first_band):
    """Store the records under *above* and *inside* from these places on."""
    for e in range(0, len(lows), 8):
        addrs = []
        for a, b in zip(above[e : e + 8], inside[e : e + 8]):
            at = cndmask_b32(b, rank_in(b, first_band), r.sink)
            at = cndmask_b32(a, rank_in(a, first), at)
            addrs.append(r.records_addr + at * 8)
            first, first_band = first + popcount(a), first_band + popcount(b)
        rocdl.sched_barrier(0)
        for i, addr in enumerate(addrs):
            lds_store2(addr, lows[e + i], highs[e + i])
        rocdl.sched_barrier(0)


@ASTRewriter.transform
def _split(r, banks, upper, lower):
    """Pack the winners and the band. A row that has too many of them is only counted."""
    for step in range_constexpr(r.ranks):
        lows, highs = banks[step % len(banks)]
        above = [ballot(h > upper) for h in highs]
        inside = [ballot(h >= lower) for h in highs]
        rocdl.sched_barrier(0)
        inside = [b & ~a for a, b in zip(above, inside)]
        winners = reduce(add, [popcount(m) for m in above])
        band = reduce(add, [popcount(m) for m in inside])
        old = take(r.count_addr, winners + (band << 16))
        first, first_band = old & 0xFFFF, high_half(old)
        if (first + winners < TOPK) & (first_band + band <= r.band):
            _store_records(r, lows, highs, above, inside, first, first_band + TOPK)
        if const_expr(step + len(banks) < r.ranks):
            banks[step % len(banks)] = _load_step(r, step + len(banks))


@ASTRewriter.transform
def _rank_band(r, upper, shift, anchor, winners, band):
    """Move the winners of the band behind the *winners* and the last bin to its list.

    Returns (records above the last bin, records in it), both 0 if more than LAST_BIN
    records are the same.
    """
    parts = r.band // WAVE // WAVES
    rows = (band + WAVE - 1) >> 5
    lows, highs = [no_word()] * parts, [no_word()] * parts
    dists = [no_word()] * parts
    for g in range_constexpr(0, parts, 4):
        if g * WAVES < rows:
            for j in range_constexpr(g, g + 4):
                at = (j * WAVES + r.wave) * WAVE + r.lane
                at = fx.min(at, band - 1) + TOPK
                lows[j], highs[j] = lds_loads(r.records_addr + at * 8, 2)
    one = hidden(1)
    for g in range_constexpr(0, parts, 4):
        if g * WAVES < rows:
            valid = [
                r.lane < band - (j * WAVES + r.wave) * WAVE for j in range(g, g + 4)
            ]
            dists[g : g + 4] = band_distances(
                highs[g : g + 4], valid, upper, anchor, shift, r.lane
            )
            for j in range_constexpr(g, g + 4):
                bin = fx.Int32(fx.Uint32(dists[j]) >> fx.Uint32(shift))
                lds_add(r.hist_addr + bin * 4, one)
    barrier()
    # One wave searches, not the one of the sample.
    if r.wave == (r.sampler ^ 2):
        best, before, inside, _ = find_bin(r.hist_addr, TOPK - winners, r.lane)
        lds_store4(r.window_addr + r.lane * 16, [best, before, inside, inside])
    barrier()
    found = lds_loads(r.window_addr + r.lane * 16, 4)
    best, before, inside = uniform(found[0]), uniform(found[1]), uniform(found[2])
    begin = best << shift
    end = begin + ((fx.Int32(1) << shift) - 1)
    if unlikely(inside > LAST_BIN):
        prefetch_long_code(RARE_CODE_BYTES[r.ranks], part=1)
        # Take the keys of the bin apart, then the ids of the records with one key.
        phases = hidden(2, "s")  # one copy of the code for both
        for by_id in range(fx.Int32(0), phases, fx.Int32(1)):
            if inside > LAST_BIN:
                span = fx.Uint32(end - begin)
                for g in range_constexpr(0, parts, 4):
                    if g * WAVES < rows:
                        for j in range_constexpr(g, g + 4):
                            dist = fx.Uint32(dists[j])
                            rest = (dist < fx.Uint32(begin)).select(WON, BEHIND)
                            word = upper - highs[j] + 1
                            word = (by_id != 0).select(-lows[j], word)
                            chosen = dist - fx.Uint32(begin) <= span
                            dists[j] = chosen.select(word, rest)
                need = TOPK - winners - before
                begin, end, front, inside = narrow(r, dists, rows, need, WON + 1)
                before = before + front
    if inside <= LAST_BIN:
        for h in range_constexpr(0, parts, 16):
            if h * WAVES < rows:
                _move_band(r, lows, highs, dists, rows, begin, end, h)
    else:
        before, inside = fx.Int32(0), fx.Int32(0)
    return winners + before, inside


@ASTRewriter.transform
def _move_band(r, lows, highs, dists, rows, begin, end, first_part: int):
    """The part of _rank_band for 16 of the wave's rows of the band."""
    above, last = [fx.Int32(0)] * 16, [fx.Int32(0)] * 16
    for g in range_constexpr(0, 16, 4):
        if (first_part + g) * WAVES < rows:
            for j in range_constexpr(g, g + 4):
                dist = fx.Uint32(dists[first_part + j])
                above[j] = ballot(dist < fx.Uint32(begin))
                last[j] = ballot(dist <= fx.Uint32(end))
    rocdl.sched_barrier(0)
    last = [b & ~a for a, b in zip(above, last)]
    firsts = [fx.Int32(0)]
    for mask in above:
        firsts.append(firsts[-1] + popcount(mask))
    rocdl.sched_barrier(0)
    old = take(r.count_addr, firsts[16]) & 0xFFFF
    for g in range_constexpr(0, 16, 4):
        if (first_part + g) * WAVES < rows:
            addrs = [
                r.records_addr
                + cndmask_b32(above[j], rank_in(above[j], firsts[j] + old), r.sink) * 8
                for j in range(g, g + 4)
            ]
            for j in range_constexpr(g, g + 4):
                lds_store(addrs[j - g], lows[first_part + j])  # the ids are enough
    if reduce(or_, last) != 0:
        for j in range_constexpr(16):
            if last[j] != 0:
                slot = rank_in(last[j], take(r.last_count_addr, popcount(last[j])))
                ds_store_b64_masked(
                    last[j],
                    r.last_addr + (slot & (LAST_BIN - 1)) * 8,
                    lows[first_part + j],
                    0x7FFFFFFF - highs[first_part + j],
                )


@ASTRewriter.transform
def _rank_last(r, won, inside, need):
    """Put the *need* best of the *inside* records of the last bin behind the winners."""
    at = r.last_addr + fx.min(r.lane, inside - 1) * 8
    low, below = lds_loads(at, 2)  # below: how far the key is from the largest one
    low, below = fx.Uint32(low), fx.Uint32(below)
    rank = fx.Int32(0)
    for i in range(fx.Int32(0), inside, fx.Int32(1)):
        other = fx.Uint32(readlane(fx.Int32(low), i))
        other_below = fx.Uint32(readlane(fx.Int32(below), i))
        first = (other > low) | ((other == low) & (i < r.lane))
        first = (other_below < below) | ((other_below == below) & first)
        rank = rank + first.select(fx.Int32(1), fx.Int32(0))
    chosen = ballot((r.lane < inside) & (rank < need))
    at = r.records_addr + ((won + rank) & (TOPK - 1)) * 8
    ds_store_b32_masked(chosen, at, fx.Int32(low))


@ASTRewriter.transform
def _search(r):
    """Find the 2,048th record in the whole row and store the winners. Right for every
    row. First the keys, then the ids of the records with the key found.

    Returns (records above the last ones, last records), as _rank_band does.
    """
    vectors = LOADS * r.ranks
    rows = fx.Int32(r.ranks * TOPK // WAVE)
    part = r.row + fx.Int64(fx.Uint32(r.wave * 512 + r.lane * 16))

    def _loads(first):
        """(low words, high words) of 16 records."""
        ptrs = [
            global_ptr(byte_addr(part, first + i, 2048), T.i32, 16)
            for i in range(LOADS)
        ]
        vecs = [fx.generic_load(p, dtype=fx.Int32, count=4) for p in ptrs]
        rocdl.sched_barrier(0)
        lows, highs = [], []
        for v in vecs:
            lows += [v[0], v[2]]
            highs += [v[1], v[3]]
        return lows, highs

    def _words(lows, highs, by_id, key):
        """The records as words for narrow, the best one is the smallest."""
        words = []
        for i, (low, high) in enumerate(zip(lows, highs)):
            if i % 4 == 0:
                rocdl.sched_barrier(0)  # a few masks at a time
            word = (high == INT_MIN).select(BEHIND, INT_MIN - high)
            rest = (fx.Uint32(word) < fx.Uint32(key)).select(WON, BEHIND)
            ids = (word == key).select(-low, rest)
            words.append((by_id != 0).select(ids, word))
        return words

    by_id, key = fx.Int32(0), fx.Int32(0)
    begin, end = fx.Int32(0), fx.Int32(0)
    before, inside = fx.Int32(0), fx.Int32(0)
    searching = fx.Int32(1)
    while searching != 0:
        words = []
        for g in range_constexpr(0, vectors, LOADS):
            words += _words(*_loads(g), by_id, key)
            rocdl.sched_barrier(0)
        begin, end, front, inside = narrow(r, words, rows, TOPK - before, WON + 1)
        before = before + front
        searching = ((inside > LAST_BIN) & (begin != BEHIND) & (by_id == 0)).select(
            fx.Int32(1), fx.Int32(0)
        )
        if searching != 0:
            by_id, key = fx.Int32(1), begin
    if (r.wave == 0) & (r.lane == 0):
        lds_store(r.count_addr, fx.Int32(0))
        lds_store(r.last_count_addr, fx.Int32(0))
    barrier()
    ahead = _loads(0)
    for g in range(fx.Int32(LOADS), fx.Int32(vectors + LOADS), fx.Int32(LOADS)):
        lows, highs = ahead
        ahead = _loads(g & (vectors - 1))
        words = _words(lows, highs, by_id, key)
        _move_band(r, lows, highs, words, rows, begin, end, 0)
    if inside > LAST_BIN:
        # They are all the same, or empty slots of a row with too few records.
        barrier()
        low = lds_load(r.last_addr)
        at = before + r.wave * WAVE + r.lane
        while ballot(at < TOPK) != 0:
            if at < TOPK:
                lds_store(r.records_addr + at * 8, low)
            end_lanes()
            at = at + WAVES * WAVE
        before, inside = fx.Int32(TOPK), fx.Int32(LAST_BIN)
    return before, inside


def _write_ids(r):
    ids = []
    for part in range(4):
        at = r.records_addr + ((r.wave * 4 + part) * 128 + r.lane * 4) * 8
        a, b = lds_loads(at, 4), lds_loads(at + 16, 4)
        ids.append([~a[0], ~a[2], ~b[0], ~b[2]])
    for part, words in enumerate(ids):
        at = (r.wave * 4 + part) * 512 + r.lane * 16
        global_store(r.out + fx.Int64(fx.Uint32(at)), words)


@ASTRewriter.transform
def _merge_row(r, margin):
    # The loads of the sample go out first: the other waves wait for them.
    if r.wave != r.sampler:
        barrier()
    banks = [_load_step(r, step) for step in range(SAMPLE_STEPS)]
    if r.wave == r.sampler:
        barrier()
    banks += [_load_step(r, step) for step in range(SAMPLE_STEPS, min(r.ranks, HELD))]
    sample = banks[0][1] + banks[1][1]
    if r.wave == r.sampler:
        find_window(r, sample, margin)
    barrier()
    upper, lower, shift, flags = lds_loads(r.window_addr + r.lane * 16, 4)
    lds_fill4(r.hist_addr + r.wave * 512 + r.lane * 16, 0)
    _split(r, banks, upper, lower)
    barrier()
    counts = uniform(lds_load(r.count_addr))
    winners, band = counts & 0xFFFF, high_half(counts)
    shift, flags = uniform(shift), uniform(flags)
    good = (flags & 1) == 0
    good = good & (winners < TOPK) & (band <= r.band) & (winners + band >= TOPK)
    won, inside = fx.Int32(0), fx.Int32(0)
    if good:
        won, inside = _rank_band(r, upper, shift, flags & ~1, winners, band)
    if unlikely(inside == 0):
        prefetch_long_code(RARE_CODE_BYTES[r.ranks], part=2)
        barrier()  # the histogram and the winners are in use until here
        won, inside = _search(r)
    barrier()
    need = TOPK - won
    if (r.wave == WAVES - 1) & (need > 0):
        # These places are in the last wave's part of the result.
        _rank_last(r, won, inside, need)
        fence()
        rocdl.s_wait_dscnt(0)
        fence()
    _write_ids(r)


def make_dcp_merge_kernel(*, ranks: int):
    """Build the launcher for rows of 2,048 records of each of *ranks* ranks."""
    if ranks not in RANKS:
        raise ValueError(f"ranks must be one of {RANKS}, got {ranks}")
    lds_words = _Row(ranks).lds_bytes // 4
    threads = WAVES * WAVE
    name = f"dcp_merge_r{ranks}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def dcp_merge(
        records: fx.Int64,
        out: fx.Int64,
        stride: fx.Int64,
        out_stride: fx.Int64,
        margin: fx.Int32,
    ):
        prefetch_long_code(CODE_BYTES[ranks])
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_words, 256]).peek()
        base = fx.Int32(fx.ptrtoint(lds.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        row = fx.Int32(gpu.block_id("x"))
        r = _Row(ranks)
        r.lane, r.wave = tid & (WAVE - 1), uniform(tid >> 5)
        # Not always the wave on the same SIMD.
        r.sampler = (row ^ (row >> 8)) & (WAVES - 1)
        r.row = opaque_sgpr_i64(records + fx.Int64(row) * stride)
        r.out = opaque_sgpr_i64(out + fx.Int64(row) * out_stride)
        r.records_addr, r.hist_addr = base + r.records, base + r.hist
        r.window_addr, r.last_addr = base + r.window, base + r.last
        r.count_addr, r.last_count_addr = base + r.count, base + r.last_count
        r.sink = TOPK + r.band + r.wave * WAVE + r.lane
        in_wave = (r.lane & 7) * 16 + (r.lane >> 3) * 4096
        r.places = [in_wave + (r.wave ^ q) * 128 for q in range(4)]
        _merge_row(r, margin)

    @flyc.jit
    def launch(
        records: fx.Int64,
        out: fx.Int64,
        stride: fx.Int64,
        out_stride: fx.Int64,
        margin: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        dcp_merge(records, out, stride, out_stride, margin).launch(
            grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream
        )

    launch.func.__name__ = f"launch_{name}"
    launch.compile_hints["waves_per_eu"] = WAVES_PER_EU[ranks]
    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # A uniform branch stays a branch, or the registers of one side would be alive
        # through the other.
        "structurizecfg-skip-uniform-regions": True,
    }
    return launch
