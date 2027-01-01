# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: the exact 2,048 largest scores of every row of the DSA prefill.

One work-group of 4 or 8 waves takes one row:

1. A sample of the row gives a threshold that somewhat more than 2,048 scores pass.
2. ``_stream``: every wave reads its cache lines of the row and appends what passes to
   a list in LDS. A full list ends the round.
3. ``_choose``: histograms of 1,024 bins find the 2,048th key, ``_compact`` drops what
   is below it.
4. After the last round the lists are written. After a round that a full list ended,
   the winners are spread evenly over the waves and the stream goes on, now with the
   2,048th key as the threshold.

A threshold that lets fewer than 2,048 scores pass costs a second try with a lower one,
and a third with -inf. So the threshold only decides the speed, never the result.

Keys are compared as signed integers in the order of the floats, with -0 below +0 only
where no output shows it: scores equal to zero never pass a threshold of +0, and the
rest of a row whose 2,048th score is zero is filled with its first zeros.

``output`` is what a row of the result holds:

* ``indices``: int32 positions, -1 behind a row of fewer than 2,048 scores, then -inf,
  then NaN after the finite scores.
* ``packed``: int64 records for ``dcp_merge``. High word: the key, low word:
  ``~(position * world + rank)``. NaN, infinities and empty slots are INT64_MIN.
* ``planar``: the same records as two int32 planes, all high words, then all low words.
"""

import copy
from functools import reduce
from operator import add, or_

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..gfx1250_ops import (
    cmp4_masks,
    cndmask_b32,
    ds_add_rtn_u32_masked,
    ds_add_u32_masked,
    ds_store_2addr_b32_masked,
    ds_store_2addr_stride64_b32,
    ds_store_2addr_stride64_b32_masked4,
    ds_store_b32_masked,
    hold_sgprs,
    hold_vgprs,
    inverse_ballot_w32,
    load_sgprs,
    prefetch_long_code,
    unlikely,
)
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .wave_ops_gfx1250 import (
    INF_BITS,
    NEG_INF_BITS,
    WAVE,
    ballot,
    barrier,
    barrier_signal,
    barrier_wait,
    buffer_load4,
    byte_addr,
    end_lanes,
    global_ptr,
    global_store,
    hidden,
    lds_add,
    lds_load,
    lds_loads,
    lds_ptr,
    lds_store,
    lowest_bit,
    no_scores,
    no_word,
    popcount,
    rank_in,
    readlane,
    row_buffer,
    signed,
    signed_key,
    uniform,
    wave_reduce,
    wave_scan,
)

TOPK = 2048
OUTPUTS = ("indices", "packed", "planar")
# Histogram
BINS = 1024
BIN_BITS = 10
MAX_PASSES = 8
# A group is 2,048 scores. Four waves share it by cache lines, every lane loads four
# vectors of 4 scores, and a wave has three groups in registers or in flight.
GROUP = 2048
VECS = 4
HELD = 3
# Sample histogram: bins of 2**18 key steps, zero in the middle, from 2**-11 on.
SAMPLE_LOW = 0x3A000000
SAMPLE_SHIFT = 18
# Rows of more scores take a larger sample. The largest one only with 8 waves.
MORE_SAMPLES, MOST_SAMPLES = 20000, 100000
# The first histogram of a row covers the keys up to this fraction of 2,048.
TOP_FRACTION = 0.25
SHIFT_AFTER_CUT = 12
# Entries of the bin that holds the 2,048th key, chosen by one wave at the end.
LAST_BIN = 32
INT_MIN = -(1 << 31)
CODE_BYTES = 28672


class _Row:
    """Layout, addresses and lane numbers that stay the same for a whole row."""

    def __init__(self, waves: int, output: str):
        self.waves, self.output = waves, output
        self.entries = 1024 if waves == 4 else 768  # of a wave's list
        self.share = TOPK // waves
        lists = 4 * waves * self.entries
        sink = 4 * waves * WAVE
        # Byte offsets. Every lane has a sink word behind the keys and one behind the
        # positions: a lane with nothing to store writes there, so EXEC never changes.
        # The positions lie pos_step * 256 B behind the keys, also for the sinks: one
        # ds_store_2addr_stride64 writes both.
        self.key = 0
        self.key_sink = lists
        self.pos = lists + sink
        self.pos_step = self.pos // 256
        self.pos_sink = self.pos + lists
        self.hist = self.pos_sink + sink
        self.hist_sink = self.hist + 4 * BINS
        self.sums = self.hist_sink + 4 * sink
        self.won = self.sums + 4 * waves
        self.last_key = self.won + 4 * waves
        self.last_pos = self.last_key + 4 * LAST_BIN
        self.last_count = self.last_pos + 4 * LAST_BIN
        self.full = self.last_count + 4
        self.lds_bytes = (self.full + 4 + 255) & ~255
        assert self.pos % 256 == 0 and self.pos_step < 256


# Straight-line parts
# ===================


def _per_wave(r, addr):
    """The words that the waves stored at *addr*."""
    words = [w for q in range(r.waves // 4) for w in lds_loads(addr + 16 * q, 4)]
    return [uniform(w) for w in words]


def _sum_below(r, words):
    """Sum of the words of the waves below this one."""
    out = fx.Int32(0)
    for j in range(r.waves - 1):
        out = out + (r.wave > j).select(words[j], fx.Int32(0))
    return out


def _clear_bins(r):
    zero = fx.Vector.filled(4, 0, fx.Int32)
    if r.waves == 8:
        fx.generic_store(lds_ptr(r.hist_addr + r.wave * 512 + r.lane * 16, 16), zero)
        return
    for half in range(2):
        at = r.hist_addr + r.wave * 1024 + r.lane * 16 + 512 * half
        fx.generic_store(lds_ptr(at, 16), zero)


def _group_start(r, group):
    """First score of a group. A partial last group is read from the end of the row."""
    return (group == r.groups - 1).select(r.last_start, group * GROUP)


def _load_group(r, group):
    """This lane's 4 vectors of a group. A group behind the row costs no traffic."""
    at = _group_start(r, group) * 4
    vecs = [buffer_load4(r.buffer, r.lane_byte + 2048 * v, at) for v in range(VECS)]
    rocdl.sched_barrier(0)
    return vecs, at


def _load_held(r, group):
    """The HELD groups from *group* on."""
    held, starts = [], []
    for j in range(HELD):
        vecs, at = _load_group(r, group + j * r.group_step)
        held.append(vecs)
        starts.append(at)
    return held, starts


def _renewed(r):
    """*r* with a lane and a wave number of their own.

    What a loop body derives from them is computed there. The compiler would otherwise
    compute it in front of the loop and hold it in registers for the whole row.
    """
    new = copy.copy(r)
    new.lane, new.wave = hidden(r.lane), hidden(r.wave, "s")
    new.length = hidden(r.length, "s")
    return new


def _record(r, key, pos):
    """(low, high) word of the record of an entry of a list."""
    valid = (key < INF_BITS) & (key > signed(NEG_INF_BITS ^ 0x7FFFFFFF))
    high = (key == -1).select(fx.Int32(0), key)
    low = ~(pos * r.world + r.rank)
    return valid.select(low, fx.Int32(0)), valid.select(high, fx.Int32(INT_MIN))


def _put(r, index, records):
    """Store one or two neighbouring records from *index* of the row's result on."""
    if r.output == "packed":
        global_store(byte_addr(r.out, index, 8), [w for rec in records for w in rec])
        return
    global_store(byte_addr(r.out, index, 4), [high for _, high in records])
    global_store(byte_addr(r.out_low, index, 4), [low for low, _ in records])


def _append(r, masks, ends, vec, first_pos, negative):
    """Store the keys of the scores under *masks* and their positions from *ends* on.

    *negative*: some may be below zero. The key of any other score is its bits.
    """
    keys = [vec[c].bitcast(fx.Int32) for c in range(4)]
    if negative:
        keys = [signed_key(k) for k in keys]
    ds_store_2addr_stride64_b32_masked4(
        masks,
        [r.key_addr + (rank_in(m, end) << 2) for m, end in zip(masks, ends)],
        keys,
        [first_pos + c for c in range(4)],
        offset1=r.pos_step,
    )


def _sample_addrs(r, vec, spare):
    """(addresses to count the sampled scores at, number of zeros among them)."""
    addrs, zeros = [], fx.Int32(0)
    bits4 = vec.bitcast(fx.Int32)
    for c in range(4):
        bits = bits4[c]
        mag = bits & 0x7FFFFFFF
        step = (fx.max(mag, fx.Int32(SAMPLE_LOW)) - SAMPLE_LOW) >> SAMPLE_SHIFT
        step = fx.min(step, fx.Int32(BINS // 2 - 1))
        # Upwards from the middle, and for a negative score downwards from below it.
        at = step ^ (((bits >> 31) & (BINS - 1)) ^ (BINS // 2))
        zero = ballot(mag == 0)
        counted = ballot(mag <= INF_BITS) & ~zero
        zeros = zeros + popcount(zero)
        addrs.append(cndmask_b32(counted, at * 4 + r.hist_addr, spare[c]))
    return addrs, zeros


def _count_samples(r, vecs, spare, one):
    """Add the sampled scores to the histogram and return the number of zeros."""
    parts = [_sample_addrs(r, v, spare) for v in vecs]
    rocdl.sched_barrier(0)
    for addrs, _ in parts:
        for addr in addrs:
            lds_add(addr, one)
    rocdl.sched_barrier(0)
    return reduce(add, [zeros for _, zeros in parts])


def _spare_bins(r):
    """Four words of this lane that take the counts of keys outside the histogram."""
    base = r.hist_sink_addr + r.wave * (4 * 4 * WAVE) + r.lane * 4
    return [base + 4 * WAVE * c for c in range(4)]


def _entry(r, base, index):
    """Address of an entry of this wave's list at *base*."""
    return base + (r.wave * r.entries + index) * 4


# Control flow
# ============


def _store_from_lane0(addr, value):
    ds_store_b32_masked(1, addr, value)


@ASTRewriter.transform
def _quarters(r):
    """Counts in the four quarters of the histogram. Contains a barrier."""
    at = r.hist_addr + (r.wave & 3) * 1024 + r.lane * 16
    total = uniform(
        wave_reduce(reduce(add, lds_loads(at, 4) + lds_loads(at + 512, 4)), add)
    )
    if (r.lane == 0) & (r.wave < 4):
        lds_store(r.sums_addr + r.wave * 4, total)
    barrier()
    return [uniform(w) for w in lds_loads(r.sums_addr, 4)]


@ASTRewriter.transform
def _find(r, quarters, need, total):
    """The bin where the count from the top reaches *need*.

    *total* is the number of keys, or -1 if none lies above the histogram. Returns (bin,
    keys above it, keys in it). The bin is -1 if enough keys lie above the histogram or
    too few in it.
    """
    outside = (total < 0).select(fx.Int32(0), total - reduce(add, quarters))
    up_to = [outside]  # keys above the end of quarter 3, 2, 1, 0
    for count in quarters[::-1]:
        up_to.append(up_to[-1] + count)
    best, above, inside = fx.Int32(-1), outside, fx.Int32(0)
    found = (outside < need).select(up_to[4] - need, fx.Int32(-1))
    if found >= 0:
        quarter, end = fx.Int32(0), up_to[4]
        for i in range_constexpr(3, 0, -1):
            passed = up_to[i] >= need
            quarter = passed.select(fx.Int32(4 - i), quarter)
            end = passed.select(up_to[i], end)
        at = r.hist_addr + quarter * 1024 + r.lane * 32
        counts = lds_loads(at, 4) + lds_loads(at + 16, 4)
        mine = reduce(add, counts)
        before = end - wave_scan(mine, r.lane)
        lane = lowest_bit(
            ballot(before < need) & ballot(before + mine >= need) | INT_MIN
        )
        counts = [readlane(c, lane) for c in counts]
        starts = [readlane(before, lane)]  # keys above bin 7, 6, .. of the lane
        for c in range_constexpr(7, 0, -1):
            starts.append(starts[-1] + counts[c])
        nth, above, inside = fx.Int32(0), starts[7], counts[0]
        for c in range_constexpr(7):
            passed = starts[7 - c] >= need
            nth = passed.select(fx.Int32(c + 1), nth)
            above = passed.select(starts[6 - c], above)
            inside = passed.select(counts[c + 1], inside)
        best = quarter * 256 + lane * 8 + nth
    return best, above, inside


def _log_samples(r):
    """log2 of the number of sampled vectors of 4 scores."""
    log = (r.length > MORE_SAMPLES).select(fx.Int32(9), fx.Int32(8))
    if r.waves == 8:
        log = (r.length > MOST_SAMPLES).select(fx.Int32(11), log)
    return log


@ASTRewriter.transform
def _load_samples(r):
    """Sampled scores, 4 per vector: 2, 4 (4 waves) or 1, 2, 8 (8 waves) per lane. Returns
    (vectors, their addresses)."""
    log_samples = _log_samples(r)
    log_shared = 2 if r.waves == 4 else 1  # lanes that share a sampled cache line
    log_lanes = 7 if r.waves == 4 else 8
    line = (r.wave * WAVE + r.lane) >> log_shared
    first = fx.Uint32((line * 2 + 1) * r.length) >> fx.Uint32(
        log_samples + 1 - log_shared
    )
    step = r.length >> (log_samples - log_lanes)
    last_line = (r.end & -32) - 32

    def _sample(e):
        at = (fx.Int32(first) + step * e + r.skew) & -32
        at = fx.min(at, last_line)
        part = ((line + e) * 5 & ((8 >> log_shared) - 1)) << log_shared
        part = part + (r.lane & ((1 << log_shared) - 1))
        at = hidden((at + part * 4) * 4)
        return buffer_load4(r.buffer, at), at

    vecs = [no_scores() for _ in range(4 if r.waves == 4 else 8)]
    places = [no_word() for _ in vecs]
    vecs[0], places[0] = _sample(0)
    if const_expr(r.waves == 4):
        vecs[1], places[1] = _sample(1)
        if r.length > MORE_SAMPLES:
            for e in range_constexpr(2, 4):
                vecs[e], places[e] = _sample(e)
    else:
        if r.length > MORE_SAMPLES:
            vecs[1], places[1] = _sample(1)
            if r.length > MOST_SAMPLES:
                for e in range_constexpr(2, 8):
                    vecs[e], places[e] = _sample(e)
    return vecs, places


@ASTRewriter.transform
def _first_threshold(r, vecs, places, starts, margin):
    """(threshold, shift of the first histogram, zeros fill the rest).

    *places* and *starts* are the addresses of the loads in flight. Their registers are
    kept until the sample is there: a new value in one of them would have to wait for the
    translation of every address.
    """
    one = hidden(1)
    spare = _spare_bins(r)
    log_samples = _log_samples(r)
    if const_expr(r.waves == 4):
        zeros = _count_samples(r, vecs[:2], spare, one)
        if r.length > MORE_SAMPLES:
            zeros = zeros + _count_samples(r, vecs[2:], spare, one)
    else:
        zeros = _count_samples(r, vecs[:1], spare, one)
        if r.length > MORE_SAMPLES:
            zeros = zeros + _count_samples(r, vecs[1:2], spare, one)
            if r.length > MOST_SAMPLES:
                for e in range_constexpr(2, 8, 2):
                    zeros = zeros + _count_samples(r, vecs[e : e + 2], spare, one)
    hold_vgprs(places)
    hold_sgprs(starts)
    _store_from_lane0(r.won_addr + r.wave * 4, zeros)
    barrier()
    samples = fx.Int32(4) << log_samples
    expected = fx.Float32(float(TOPK)) / r.length.to(fx.Float32)
    expected = expected * samples.to(fx.Float32)
    rank = (expected * margin).to(fx.Int32) + 2
    quarters = _quarters(r)
    all_zeros = reduce(add, _per_wave(r, r.won_addr))
    positive = quarters[2] + quarters[3]
    many_zeros = (all_zeros >= (samples >> 4)).select(fx.Int32(1), fx.Int32(0))

    threshold, shift = fx.Int32(signed(NEG_INF_BITS)), fx.Int32(22)
    fill_zeros = fx.Int32(0)
    enough = (positive + all_zeros >= rank).select(fx.Int32(1), fx.Int32(0))
    if (positive < rank).select(enough, fx.Int32(0)) != 0:
        only = (positive > expected.to(fx.Int32)).select(fx.Int32(1), many_zeros)
        # Just below zero otherwise, so that the few zeros pass.
        threshold = (only != 0).select(fx.Int32(0), fx.Int32(signed(0x80000001)))
        shift, fill_zeros = 22 - only, only
    else:
        # The zeros lie between the bins 511 and 512.
        wanted = (positive >= rank).select(rank, rank - all_zeros)
        best, _, _ = _find(r, quarters, wanted, fx.Int32(-1))
        if best == BINS // 2:
            threshold, shift, fill_zeros = fx.Int32(0), fx.Int32(21), many_zeros
        else:
            if best > 0:
                up = SAMPLE_LOW + ((best - 512) << SAMPLE_SHIFT) - 1
                down = (SAMPLE_LOW + ((512 - best) << SAMPLE_SHIFT)) | INT_MIN
                threshold = (best > BINS // 2).select(up, down)
                few = (expected * fx.Float32(TOP_FRACTION)).to(fx.Int32) + 1
                top, _, _ = _find(r, quarters, few, fx.Int32(-1))
                bins = fx.max(top, best) - best  # above the lowest one
                log_bins = 32 - fx.Int32(fx.math.ctlz(bins))
                shift = (best == BINS // 2 - 1).select(
                    fx.Int32(22), SAMPLE_SHIFT - BIN_BITS + log_bins
                )
    return threshold, shift, fill_zeros


@ASTRewriter.transform
def _stream(r, threshold, group, count, held, negative: bool):
    """Append what is above *threshold* to the wave's list, from *group* on.

    Stops at the end of the row or before a group that the list cannot take. Returns
    (next group, entries in the list, groups in registers). *negative* tells the sign of
    the threshold.
    """
    lane_pos = hidden(r.lane_pos)
    limit = threshold.bitcast(fx.Float32)
    first = r.wave * r.entries
    end = first + count
    stop = r.groups
    more = fx.Int32(1)
    rocdl.s_wait_dscnt(0)
    while more != 0:
        for j in range_constexpr(HELD):
            if group < stop:
                masks = [
                    cmp4_masks("lt_f32", limit, [v[c] for c in range(4)])
                    for v in held[j]
                ]
                some = [reduce(or_, m) for m in masks]
                if reduce(or_, some) != 0:
                    start = _group_start(r, group)
                    at = start - r.skew + lane_pos
                    # 0: the first group begins before the row, the last one repeats
                    # scores of the group before it.
                    edge = fx.min(group, r.groups - 1 - group)
                    begin = (group == 0).select(fx.Int32(0), group * GROUP - r.skew)
                    if edge == 0:
                        for v in range_constexpr(VECS):
                            mine = []
                            for c in range_constexpr(4):
                                here = fx.Uint32(at + (512 * v + c) - begin)
                                inside = ballot(here < fx.Uint32(r.length - begin))
                                mine.append(masks[v][c] & inside)
                            masks[v] = mine
                    ends = [end]
                    for v in range_constexpr(VECS):
                        for m in masks[v]:
                            ends.append(ends[-1] + popcount(m))
                    # All of a group or nothing: one test for its 4 vectors.
                    if unlikely(ends[-1] > first + r.entries):
                        stop = group
                    else:
                        for v in range_constexpr(VECS):
                            if some[v] != 0:
                                _append(
                                    r,
                                    masks[v],
                                    ends[4 * v : 4 * v + 4],
                                    held[j][v],
                                    at + 512 * v,
                                    negative,
                                )
                        end = ends[-1]
            held[j], _ = _load_group(r, group + HELD * r.group_step)
            group = group + r.group_step
        more = (group < stop).select(fx.Int32(1), fx.Int32(0))
    count = end - first
    return fx.min(group, stop), count, held


@ASTRewriter.transform
def _close_lists(r, group, count, negative):
    """End the stream of a round. Returns (whether it was the last, entries in all lists)."""
    if (group < r.groups) & (r.lane == 0):
        lds_store(r.full_addr, fx.Int32(1))
    lane = r.lane
    padded = (count + 127) & -128
    addrs = []
    for c in range_constexpr(4):
        i = count + lane + c * WAVE
        at = _entry(r, r.key_addr, i)
        addrs.append(cndmask_b32(ballot(i < padded), at, r.key_sink_addr))
    barrier_wait()
    _clear_bins(r)
    # Loops over a list take 128 entries at a time: the rest gets a key that never wins.
    # -1 is the key of -0, and the lowest key may fall into a histogram that begins at 0.
    never = negative.select(fx.Int32(INT_MIN), fx.Int32(-1))
    for addr in addrs:
        lds_store(addr, never)
    if r.lane == 0:
        lds_store(r.sums_addr + r.wave * 4, count)
        lds_store(r.won_addr + r.wave * 4, count)
    barrier()
    last = uniform(lds_load(r.full_addr)) == 0
    return last, reduce(add, _per_wave(r, r.sums_addr))


@ASTRewriter.transform
def _count_keys(r, count, lo, shift, limit, grouped):
    """Add the bins (key - lo) >> shift below *limit* of this wave's keys."""
    lane = r.lane
    bins = fx.Uint32(limit)
    down = fx.Uint32(shift)

    def _bins(e):
        keys = lds_loads(_entry(r, r.key_addr, e + lane * 4), 4)
        return [fx.Uint32(k - lo) >> down for k in keys]

    one = hidden(1)
    if grouped:
        # Many keys of a wave in one bin: one lane adds for all lanes with the bin of
        # the first one.
        for e in range(fx.Int32(0), count, fx.Int32(128)):
            for b in _bins(e):
                valid = ballot(b < bins)
                if valid != 0:
                    at = fx.Int32(b) * 4 + r.hist_addr
                    first = readlane(b, fx.Int32(fx.math.cttz(valid)))
                    same = ballot(fx.Int32(b) == first) & valid
                    ds_add_u32_masked(same & -same, at, popcount(same))
                    rest = valid & ~same
                    if rest != 0:
                        ds_add_u32_masked(rest, at, one)
    else:
        spare = _spare_bins(r)

        def _addrs(e):
            return [
                cndmask_b32(ballot(b < bins), fx.Int32(b) * 4 + r.hist_addr, spare[c])
                for c, b in enumerate(_bins(e))
            ]

        def _add(addrs):
            rocdl.sched_barrier(0)
            for addr in addrs:
                lds_add(addr, one)
            rocdl.sched_barrier(0)

        at = fx.Int32(0)
        while at + 128 < count:
            _add(_addrs(at) + _addrs(at + 128))
            at = at + 256
        if at < count:
            _add(_addrs(at))


@ASTRewriter.transform
def _choose(r, count, total, threshold, shift, last):
    """Find the 2,048th key of all lists.

    Returns (lo, shift, need, inside): the *need* largest of the *inside* keys in
    lo .. lo + 2**shift - 1 win, and so does every larger key.
    """
    lo = signed_key(threshold)
    negative = lo < 0
    need, inside, known = fx.Int32(TOPK), total, total
    limit = fx.Int32(BINS)
    turn, searching = fx.Int32(0), fx.Int32(1)
    while (searching != 0) & (turn < MAX_PASSES):
        grouped = (turn > 0) | negative | (shift > 17)
        grouped = grouped & (inside * 8 > total)
        _count_keys(r, count, lo, shift, limit, grouped)
        barrier()
        best, above, in_bin = _find(r, _quarters(r), need, known)
        if best < 0:
            # Enough keys lie above the histogram.
            lo = lo + (fx.Int32(BINS) << shift)
            known, shift, limit = above, fx.Int32(21), fx.Int32(BINS)
        else:
            lo = lo + (best << shift)
            need, inside, known = need - above, in_bin, fx.Int32(-1)
            done = (need == inside) | (shift == 0) | (last & (inside <= LAST_BIN))
            if done:
                searching = fx.Int32(0)
            else:
                high = lo + (fx.Int32(1) << shift) - 1
                if (inside > 64) & (lo <= 0) & (high >= 0) & (shift < 31):
                    # Zero is common: count it and what is above it in this bin.
                    mine = fx.Int32(0)
                    for e in range(fx.Int32(0), count, fx.Int32(128)):
                        for k in lds_loads(_entry(r, r.key_addr, e + r.lane * 4), 4):
                            mine = mine + (popcount(ballot(k == 0)) << 16)
                            mine = mine + popcount(ballot((k > 0) & (k <= high)))
                    barrier()
                    _store_from_lane0(r.sums_addr + r.wave * 4, mine)
                    barrier()
                    both = reduce(add, _per_wave(r, r.sums_addr))
                    zeros, positive = fx.Int32(fx.Uint32(both) >> 16), both & 0xFFFF
                    if (positive < need) & (need <= positive + zeros):
                        lo, shift = fx.Int32(0), fx.Int32(0)
                        need, inside = need - positive, zeros
                        searching = fx.Int32(0)
                if searching != 0:
                    next_shift = fx.max(shift - BIN_BITS, fx.Int32(0))
                    limit = fx.Int32(1) << (shift - next_shift)
                    shift = next_shift
        if searching != 0:
            barrier()
            _clear_bins(r)
            barrier()
        turn = turn + 1
    return lo, shift, need, inside


@ASTRewriter.transform
def _share_ties(r, count, key, need):
    """How many entries equal to *key* this wave keeps."""
    mine = fx.Int32(0)
    for e in range(fx.Int32(0), count, fx.Int32(128)):
        for k in lds_loads(_entry(r, r.key_addr, e + r.lane * 4), 4):
            mine = mine + popcount(ballot(k == key))
    barrier()
    _store_from_lane0(r.sums_addr + r.wave * 4, mine)
    barrier()
    return need - _sum_below(r, _per_wave(r, r.sums_addr))


@ASTRewriter.transform
def _compact(r, count, lo, above, every, tie, quota, final: bool):
    """Move the winners to the front of the wave's list and return their number.

    Winners are the keys larger than *above*. Unless *every* key from *lo* on wins, the
    first *quota* keys equal to lo win too (*tie*), or the keys from lo to above go to
    the last bin. A *final* pass keeps only what the output needs.
    """
    first = r.wave * r.entries
    at, seen = first, fx.Int32(0)
    ids_only = final and r.output == "indices"
    base = r.pos_addr if ids_only else r.key_addr
    sink = r.pos_sink_addr if ids_only else r.key_sink_addr
    for e in range(fx.Int32(0), count, fx.Int32(128)):
        keys = lds_loads(_entry(r, r.key_addr, e + r.lane * 4), 4)
        pos = lds_loads(_entry(r, r.pos_addr, e + r.lane * 4), 4)
        masks = [ballot(k > above) for k in keys]
        if every == 0:
            edge = [ballot(k >= lo) & ~m for k, m in zip(keys, masks)]
            if reduce(or_, edge) != 0:
                for c in range_constexpr(4):
                    if edge[c] != 0:
                        here = edge[c]
                        if tie != 0:
                            mine = ballot(rank_in(here, seen) < quota) & here
                            masks[c] = masks[c] | mine
                            seen = seen + popcount(here)
                        else:
                            old = ds_add_rtn_u32_masked(
                                1, r.last_count_addr, popcount(here)
                            )
                            slot = rank_in(here, uniform(old)) & (LAST_BIN - 1)
                            ds_store_2addr_b32_masked(
                                here,
                                r.last_key_addr + slot * 4,
                                keys[c],
                                pos[c],
                                offset1=LAST_BIN,
                            )
        addrs = []
        for c in range_constexpr(4):
            slot = base + (rank_in(masks[c], at) << 2)
            addrs.append(cndmask_b32(masks[c], slot, sink))
            at = at + popcount(masks[c])
        rocdl.sched_barrier(0)
        for c in range_constexpr(4):
            if ids_only:
                lds_store(addrs[c], pos[c])
            else:
                ds_store_2addr_stride64_b32(
                    addrs[c], keys[c], pos[c], offset1=r.pos_step
                )
        rocdl.sched_barrier(0)
    return at - first


@ASTRewriter.transform
def _write_ids(r, index, count):
    """Copy the first *count* positions of the wave's list to *index* of the result."""
    for e in range(fx.Int32(0), count, fx.Int32(128)):
        pos = lds_loads(_entry(r, r.pos_addr, e + r.lane * 4), 4)
        at = byte_addr(r.out, index + e + r.lane * 4, 4)
        if e + 128 <= count:
            global_store(at, pos)
        else:
            for c in range_constexpr(4):
                if e + r.lane * 4 + c < count:
                    global_store(byte_addr(at, 4 * c), [pos[c]])
            end_lanes()


@ASTRewriter.transform
def _write_records(r, index, count):
    """Write the records of the first *count* entries of the wave's list to *index* on.

    Neighbours in a list have neighbouring positions. The merge of the ranks counts keys
    in LDS, so blocks of 64 leave in another order that spreads equal keys.
    """
    rows = count >> 6
    if rows != 0:
        inverse = fx.Float32(1.0) / rows.to(fx.Float32)
        column = (r.lane * 13) & 31
        at = []
        for c in range_constexpr(2):
            v = r.lane + 3 * c
            turns = ((v.to(fx.Float32) + fx.Float32(0.5)) * inverse).to(fx.Int32)
            at.append(v - rows * turns)
        for e in range(fx.Int32(0), rows, fx.Int32(1)):
            records = []
            for c in range_constexpr(2):
                i = at[c] * 64 + column + ((r.lane + c) & 1) * 32
                key = lds_load(_entry(r, r.key_addr, i))
                pos = lds_load(_entry(r, r.pos_addr, i))
                records.append(_record(r, key, pos))
                at[c] = (at[c] + 1 < rows).select(at[c] + 1, fx.Int32(0))
            _put(r, index + r.lane * 2 + e * 64, records)
    for c in range_constexpr(2):
        i = rows * 64 + r.lane * 2 + c
        if i < count:
            key = lds_load(_entry(r, r.key_addr, i))
            pos = lds_load(_entry(r, r.pos_addr, i))
            _put(r, index + i, [_record(r, key, pos)])
    end_lanes()


@ASTRewriter.transform
def _write_last_bin(r, lo, shift, need, inside):
    """One wave picks the *need* largest of the last bin, ties by the lower position."""
    key = lds_load(r.last_key_addr + r.lane * 4)
    pos = lds_load(r.last_pos_addr + r.lane * 4)
    active = (inside >= 32).select(fx.Int32(-1), (fx.Int32(1) << inside) - 1)
    chosen, left = fx.Int32(0), need
    offset = key - lo
    bit = shift - 1
    while (bit >= 0) & (left < popcount(active)):
        ones = ballot(((offset >> bit) & 1) != 0) & active
        n = popcount(ones)
        enough = left <= n
        chosen = enough.select(chosen, chosen | ones)
        active = enough.select(ones, active & ~ones)
        left = enough.select(left, left - n)
        bit = bit - 1
    bit = fx.Int32(23)
    while (bit >= 0) & (left < popcount(active)):
        ones = ballot(((pos >> bit) & 1) == 0) & active
        n = popcount(ones)
        enough = left <= n
        chosen = enough.select(chosen, chosen | ones)
        active = enough.select(ones, active & ~ones)
        left = enough.select(left, left - n)
        bit = bit - 1
    chosen = chosen | active
    index = rank_in(chosen, TOPK - need)
    if inverse_ballot_w32(chosen):
        if r.output == "indices":
            global_store(byte_addr(r.out, index, 4), [pos])
        else:
            _put(r, index, [_record(r, key, pos)])
    end_lanes()


@ASTRewriter.transform
def _spread(r, winners):
    """Give every wave an equal share of the winners, in LDS. Contains a barrier."""
    ends = _per_wave(r, r.won_addr)
    starts = [fx.Int32(0)]
    for j in range_constexpr(r.waves - 1):
        starts.append(starts[j] + ends[j])
    taken = []
    for e in range_constexpr(r.share // WAVE):
        i = r.wave * r.share + e * WAVE + r.lane
        source = i
        for j in range_constexpr(1, r.waves):
            source = (i >= starts[j]).select(j * r.entries + i - starts[j], source)
        source = fx.min(source, fx.Int32(r.waves * r.entries - 1)) * 4
        taken.append((lds_load(r.key_addr + source), lds_load(r.pos_addr + source)))
    barrier()
    for e in range_constexpr(r.share // WAVE):
        key, pos = taken[e]
        lds_store(_entry(r, r.key_addr, e * WAVE + r.lane), key)
        lds_store(_entry(r, r.pos_addr, e * WAVE + r.lane), pos)
    count = winners - r.wave * r.share
    return fx.min(fx.max(count, fx.Int32(0)), fx.Int32(r.share))


@ASTRewriter.transform
def _fill_zeros(r, count, total):
    """Add the first zeros of the row to the *total* positive scores of all lists.

    Looks at the first scores only. Returns 1 if they held enough zeros and the row is
    written, else 0 and nothing is written.
    """
    parts = 16 // r.waves + 1
    trips = hidden(parts, "s")  # never unrolled: this is rare
    begin = hidden(r.skew, "s") & -4
    wanted = TOPK - total
    mine = fx.Int32(0)
    masks_addr = r.hist_addr + r.wave * (parts * 16)
    for e in range(fx.Int32(0), trips, fx.Int32(1)):
        at = begin + (e * (r.waves * WAVE) + r.wave * WAVE + r.lane) * 4
        bits = fx.Vector.filled(4, 1, fx.Int32)
        if at < r.end:
            bits = buffer_load4(r.buffer, at * 4).bitcast(fx.Int32)
        for c in range_constexpr(4):
            inside = fx.Uint32(at + c - r.skew) < fx.Uint32(r.length)
            mask = ballot(inside & ((bits[c] & 0x7FFFFFFF) == 0))
            _store_from_lane0(masks_addr + e * 16 + c * 4, mask)
            mine = mine + popcount(mask)
    totals_addr = r.hist_addr + 512
    _store_from_lane0(totals_addr + r.wave * 4, mine)
    barrier()
    zeros = _per_wave(r, totals_addr)
    enough = (reduce(add, zeros) >= wanted).select(fx.Int32(1), fx.Int32(0))
    if enough != 0:
        before = _sum_below(r, zeros)
        index, left = total + before, wanted - before
        if (left > 0) & (mine > 0):
            for e in range(fx.Int32(0), trips, fx.Int32(1)):
                at = begin + (e * (r.waves * WAVE) + r.wave * WAVE + r.lane) * 4
                for c in range_constexpr(4):
                    mask = uniform(lds_load(masks_addr + e * 16 + c * 4))
                    if mask != 0:
                        nth = rank_in(mask, 0)
                        if inverse_ballot_w32(mask) & (nth < left):
                            pos = at + c - r.skew
                            if r.output == "indices":
                                global_store(byte_addr(r.out, index + nth, 4), [pos])
                            else:
                                record = _record(r, fx.Int32(0), pos)
                                _put(r, index + nth, [record])
                        end_lanes()
                        index = index + popcount(mask)
                        left = left - popcount(mask)
        first = _sum_below(r, _per_wave(r, r.won_addr))
        if r.output == "indices":
            _write_ids(r, first, count)
        else:
            for e in range(fx.Int32(0), count, fx.Int32(WAVE)):
                i = e + r.lane
                if i < count:
                    key = lds_load(_entry(r, r.key_addr, i))
                    pos = lds_load(_entry(r, r.pos_addr, i))
                    _put(r, first + i, [_record(r, key, pos)])
                end_lanes()
    return enough


@ASTRewriter.transform
def _finish_row(r, count, lo, shift, need, inside):
    """Write the 2,048 winners of all lists."""
    every = (need == inside).select(fx.Int32(1), fx.Int32(0))
    tie = ((need != inside) & (shift == 0)).select(fx.Int32(1), fx.Int32(0))
    above = (every != 0).select(lo - 1, lo + (fx.Int32(1) << shift) - 1)
    quota = fx.Int32(0)
    if tie != 0:
        quota = _share_ties(r, count, lo, need)
    won = _compact(r, count, lo, above, every, tie, quota, True)
    _store_from_lane0(r.won_addr + r.wave * 4, won)
    barrier()
    first = _sum_below(r, _per_wave(r, r.won_addr))
    # Always true. A wrong count could otherwise leave the row.
    won = fx.min(won, fx.max(TOPK - first, fx.Int32(0)))
    if r.output == "indices":
        _write_ids(r, first, won)
    else:
        _write_records(r, first, won)
    if (every == 0) & (tie == 0) & (r.wave == 0):
        _write_last_bin(r, lo, shift, need, inside)


@ASTRewriter.transform
def _cut_lists(r, count, lo, shift, need, inside):
    """Drop all but the 2,048 largest of the lists. Returns the next (threshold, shift)."""
    every = (need == inside).select(fx.Int32(1), fx.Int32(0))
    quota = fx.Int32(0)
    if every == 0:
        quota = _share_ties(r, count, lo, need)
    above = (every != 0).select(lo - 1, lo)
    won = _compact(r, count, lo, above, every, fx.Int32(1), quota, False)
    _store_from_lane0(r.won_addr + r.wave * 4, won)
    barrier()
    flat = (every != 0).select(fx.Int32(22), fx.Int32(21))
    shift = (lo > 0).select(fx.Int32(SHIFT_AFTER_CUT), flat)
    return signed_key(above), shift


@ASTRewriter.transform
def _write_short_row(r):
    """A row of at most 2,048 scores."""
    parts = 16 // r.waves
    if r.output == "indices":
        for e in range_constexpr(parts):
            i = r.wave * r.share + e * 128 + r.lane * 4
            ids = [(i + c < r.length).select(i + c, fx.Int32(-1)) for c in range(4)]
            global_store(byte_addr(r.out, i, 4), ids)
    else:
        # Every slot is written. The order spreads neighbours, as in _write_records.
        found = []
        for e in range_constexpr(parts):
            first = (((r.wave * parts + e) * WAVE + r.lane) * 317 & 511) * 4
            for c in range_constexpr(4):
                bits = fx.Int32(0x7FC00000)
                if first + c < r.length:
                    ptr = global_ptr(byte_addr(r.scores, first + c, 4), T.i32, 4)
                    bits = fx.generic_load(ptr, dtype=fx.Int32)
                found.append((bits, first + c))
        for e in range_constexpr(parts):
            for c in range_constexpr(0, 4, 2):
                records = []
                for bits, pos in found[4 * e + c : 4 * e + c + 2]:
                    finite = (bits & 0x7FFFFFFF) < INF_BITS
                    low, high = _record(r, signed_key(bits), pos)
                    records.append(
                        (
                            finite.select(low, fx.Int32(0)),
                            finite.select(high, fx.Int32(INT_MIN)),
                        )
                    )
                _put(r, r.wave * r.share + e * 128 + r.lane * 4 + c, records)


@ASTRewriter.transform
def _write_few(r):
    """A long row with fewer than 2,048 scores above -inf, which are all in the lists."""
    counts = _per_wave(r, r.won_addr)
    first, total = _sum_below(r, counts), reduce(add, counts)
    won = uniform(lds_load(r.won_addr + r.wave * 4))
    won = fx.min(won, fx.max(TOPK - first, fx.Int32(0)))
    for e in range(fx.Int32(0), won, fx.Int32(WAVE)):
        i = e + r.lane
        if i < won:
            pos = lds_load(_entry(r, r.pos_addr, i))
            if r.output == "indices":
                global_store(byte_addr(r.out, first + i, 4), [pos])
            else:
                key = lds_load(_entry(r, r.key_addr, i))
                _put(r, first + i, [_record(r, key, pos)])
    if r.output == "indices":
        # Then -inf, then NaN.
        barrier()
        if (r.wave == 0) & (r.lane == 0):
            lds_store(r.last_count_addr, total)
        for want_nan in (False, True):
            barrier()
            at = r.wave * WAVE
            while at < r.length:
                i = at + r.lane
                hit = fx.Int32(0)
                if i < r.length:
                    ptr = global_ptr(byte_addr(r.scores, i, 4), T.i32, 4)
                    bits = fx.generic_load(ptr, dtype=fx.Int32)
                    nan = (bits & 0x7FFFFFFF) > INF_BITS
                    found = nan if want_nan else bits == signed(NEG_INF_BITS)
                    hit = found.select(fx.Int32(1), fx.Int32(0))
                mask = ballot(hit != 0)
                at = at + r.waves * WAVE
                if mask != 0:
                    old = ds_add_rtn_u32_masked(1, r.last_count_addr, popcount(mask))
                    old = uniform(old)
                    index = rank_in(mask, old)
                    if (hit != 0) & (index < TOPK):
                        global_store(byte_addr(r.out, index, 4), [i])
                    end_lanes()
                    at = (old >= TOPK).select(r.length, at)
    else:
        for e in range_constexpr(r.share // WAVE):
            i = r.wave * r.share + e * WAVE + r.lane
            if i >= total:
                _put(r, i, [(fx.Int32(0), fx.Int32(INT_MIN))])


@ASTRewriter.transform
def _long_row(r, margin):
    """A row of more than 2,048 scores."""
    group = r.wave >> 2
    vecs, places = _load_samples(r)
    held, starts = _load_held(r, group)
    rocdl.sched_barrier(0)  # first of all these loads
    rounds = 16 + (r.length >> 9)
    # 0, 1: thresholds from the sample, 2: -inf, 3: fewer than 2,048 scores, 4: written.
    state = fx.Int32(0)
    while state < 3:
        q = _renewed(r)
        if unlikely(state != 0):
            group = r.wave >> 2
            vecs, places = _load_samples(q)
            held, starts = _load_held(q, group)
        _clear_bins(q)
        if q.wave == 0:
            lds_store(r.last_key_addr + q.lane * 4, fx.Int32(0))
            lds_store(r.last_pos_addr + q.lane * 4, fx.Int32(0))
            if q.lane == 0:
                lds_store(r.last_count_addr, fx.Int32(0))
                lds_store(r.full_addr, fx.Int32(0))
        barrier()
        threshold, shift = fx.Int32(signed(NEG_INF_BITS)), fx.Int32(22)
        zeros_fill = fx.Int32(0)
        if (state < 2) & (r.length > 2 * TOPK):
            scale = (state == 0).select(margin, fx.Float32(3.0))
            threshold, shift, zeros_fill = _first_threshold(
                q, vecs, places, starts, scale
            )
        barrier_signal()
        count, turn, live = fx.Int32(0), fx.Int32(0), fx.Int32(1)
        next_state = fx.Int32(4)
        while (live != 0) & (turn < rounds):
            negative = threshold < 0
            if negative:
                group, count, held = _stream(r, threshold, group, count, held, True)
            else:
                group, count, held = _stream(r, threshold, group, count, held, False)
            p = _renewed(r)
            last, total = _close_lists(p, group, count, negative)
            if last & (total < TOPK):
                live = fx.Int32(0)
                held = [[no_scores() for _ in v] for v in held]
                next_state = state + 1
                if (turn == 0) & (zeros_fill != 0):
                    written = _fill_zeros(p, count, total)
                    next_state = (written != 0).select(fx.Int32(4), fx.Int32(2))
            else:
                winners = total
                if total >= TOPK:
                    winners = fx.Int32(TOPK)
                    lo, width, need, inside = _choose(
                        p, count, total, threshold, shift, last
                    )
                    if last:
                        _finish_row(p, count, lo, width, need, inside)
                    else:
                        threshold, shift = _cut_lists(p, count, lo, width, need, inside)
                if last:
                    live = fx.Int32(0)
                    held = [[no_scores() for _ in v] for v in held]
                else:
                    count = _spread(p, winners)
                    if (p.wave == 0) & (p.lane == 0):
                        lds_store(r.last_count_addr, fx.Int32(0))
                        lds_store(r.full_addr, fx.Int32(0))
                    barrier()
                    barrier_signal()
                    held, _ = _load_held(r, group)
            turn = turn + 1
        state = next_state
        # Only loads behind the row are left, which are quick.
        rocdl.s_wait_loadcnt(0)
        if state < 4:
            barrier()
    if state == 3:
        _write_few(_renewed(r))


def make_topk_prefill_kernel(*, waves: int, output: str):
    """Build the launcher for rows of *waves* waves and the given *output*."""
    if waves not in (4, 8) or output not in OUTPUTS:
        raise ValueError(f"bad setting: {waves} waves, output {output!r}")
    threads = waves * WAVE
    lds_words = _Row(waves, output).lds_bytes // 4
    name = f"topk_prefill_{output}_w{waves}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def topk_prefill(
        scores: fx.Int64,
        starts: fx.Int64,
        ends: fx.Int64,
        out: fx.Int64,
        stride: fx.Int64,
        out_stride: fx.Int64,
        rows: fx.Int32,
        margin: fx.Float32,
        rank: fx.Int32,
        world: fx.Int32,
    ):
        prefetch_long_code(CODE_BYTES)
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_words, 256]).peek()
        base = fx.Int32(fx.ptrtoint(lds.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        row = rows - 1 - fx.Int32(gpu.block_id("x"))
        r = _Row(waves, output)
        r.lane, r.wave = tid & (WAVE - 1), uniform(tid >> 5)
        r.rank, r.world = rank, world

        start, end = load_sgprs([byte_addr(starts, row, 4), byte_addr(ends, row, 4)])
        r.length = end - start
        r.scores = scores + (fx.Int64(row) * stride + fx.Int64(start)) * fx.Int64(4)
        r.out = out + fx.Int64(row) * out_stride
        r.out_low = r.out + fx.Int64(rows) * fx.Int64(4 * TOPK)

        me = (r.wave * WAVE + r.lane) * 4
        r.key_addr, r.pos_addr = base + r.key, base + r.pos
        r.key_sink_addr, r.pos_sink_addr = (
            base + r.key_sink + me,
            base + r.pos_sink + me,
        )
        r.hist_addr, r.hist_sink_addr = base + r.hist, base + r.hist_sink
        r.sums_addr, r.won_addr = base + r.sums, base + r.won
        r.last_key_addr, r.last_pos_addr = base + r.last_key, base + r.last_pos
        r.last_count_addr, r.full_addr = base + r.last_count, base + r.full

        # The row from the start of its first cache line on.
        r.skew = fx.Int32(r.scores & fx.Int64(127)) >> 2
        r.end = r.skew + r.length
        r.buffer = row_buffer(r.scores & fx.Int64(-128), (r.end * 4 + 15) & -16)
        r.groups = (r.end + GROUP - 1) >> 11
        r.last_start = ((r.end - 1) & -4) - (GROUP - 4)
        r.group_step = waves // 4
        r.lane_pos = (r.lane >> 3) * 128 + (r.wave & 3) * 32 + (r.lane & 7) * 4
        # In one register for all loads of the row: a new address has to wait until the
        # loads that use the old one are translated. The known bits let the number of the
        # vector go into the instruction.
        r.lane_byte = hidden(r.lane_pos * 4) & 0x7F0

        if r.length <= TOPK:
            _write_short_row(r)
        else:
            _long_row(r, margin)

    @flyc.jit
    def launch(
        scores: fx.Int64,
        starts: fx.Int64,
        ends: fx.Int64,
        out: fx.Int64,
        stride: fx.Int64,
        out_stride: fx.Int64,
        rows: fx.Int32,
        margin: fx.Float32,
        rank: fx.Int32,
        world: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        topk_prefill(
            scores, starts, ends, out, stride, out_stride, rows, margin, rank, world
        ).launch(grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.func.__name__ = f"launch_{name}"
    launch.compile_hints["waves_per_eu"] = 8
    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # A uniform branch stays a branch. Both of its sides would otherwise be laid out
        # in a row, with the registers of one alive through the other.
        "structurizecfg-skip-uniform-regions": True,
    }
    return launch
