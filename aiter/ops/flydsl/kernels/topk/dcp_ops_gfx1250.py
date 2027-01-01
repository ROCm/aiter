# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The search for the 2,048th key among the candidates of all DCP ranks, for the gfx1250
kernels that merge them (dcp_merge) or only mark those of one rank (dcp_own_select).

Keys are int32 with the order of the scores, INT32_MIN is an empty slot. A histogram of a
sample gives a *window* of keys that most likely holds the 2,048th one. The keys above it
win, those in it form the *band*. A histogram of the band finds the bin of the 2,048th
key, and the at most LAST_BIN keys of this bin are ranked directly. Distances are counted
from the upper end down, so bin 0 has the largest keys.
"""

from functools import reduce
from operator import add

import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import range_constexpr, rocdl

from ..gfx1250_ops import ds_add_rtn_u32_masked
from .wave_ops_gfx1250 import (
    INF_BITS,
    WAVE,
    ballot,
    barrier,
    end_lanes,
    fence,
    hidden,
    lds_add,
    lds_fill4,
    lds_loads,
    lds_store,
    lds_store4,
    lowest_bit,
    popcount,
    readlane,
    uniform,
    wave_reduce,
    wave_scan,
)

TOPK = 2048
RANKS = (4, 8)
WAVES = 4
INT_MIN = -(1 << 31)
SAMPLE_BINS = 256
BINS = 512  # of the band
USED_BINS = BINS - 64  # at most, the rest is for the lanes without a key
LAST_BIN = 32
SAMPLES = 1024  # of one wave, over all ranks
BEHIND = -1  # the largest word, see narrow


def umin(a, b):
    return fx.Int32(fx.min(fx.Uint32(a), fx.Uint32(b)))


def umax(a, b):
    return fx.Int32(fx.max(fx.Uint32(a), fx.Uint32(b)))


def _shr(a, b):
    return fx.Int32(fx.Uint32(a) >> fx.Uint32(b))


def high_half(value):
    """The upper 16 bits as an unsigned number."""
    return fx.Int32(fx.Uint32(value) >> 16)


def take(addr, count):
    """Reserve *count* places at the LDS counter *addr*. Returns the first one."""
    return uniform(ds_add_rtn_u32_masked(1, addr, count))


def coarse(key, anchor):
    """Move the keys around zero together. Keeps the order, but not every difference.

    Around zero the keys are far apart though the scores are close. Adding the anchor, a
    power of two above all sampled scores, makes the distances those of the scores.
    """
    sign = key >> 31
    mag = umin(key ^ sign, INF_BITS).bitcast(fx.Float32)
    return ((mag + anchor.bitcast(fx.Float32)).bitcast(fx.Int32) - anchor) ^ sign


def _boundary(key, anchor):
    """The key that coarse() moves to *key*, up to rounding."""
    sign = key >> 31
    mag = umin(key ^ sign, INF_BITS - anchor)
    raw = (mag + anchor).bitcast(fx.Float32) - anchor.bitcast(fx.Float32)
    return raw.bitcast(fx.Int32) ^ sign


class Scale:
    """How the sampled keys map to the bins of their histogram."""

    @staticmethod
    def of(largest, smallest):
        """*largest*, *smallest*: of all valid sampled keys, INT32_MIN if there is none."""
        self = Scale()
        self.empty = largest == INT_MIN
        self.fold = (smallest < 0) & ~self.empty
        peak = umin(fx.max(largest, ~smallest), 0x7E000000)
        anchor = (peak & INF_BITS) + 0x00800000
        self.anchor = self.fold.select(anchor, fx.Int32(0))
        self.top = self.fold.select(coarse(largest, self.anchor), largest)
        low = self.fold.select(coarse(smallest, self.anchor), smallest)
        span = 24 - fx.Int32(fx.math.ctlz((self.top - low) | 1))
        span = fx.max(span, fx.Int32(0))
        # A sample that begins at +0 has a gap above it.
        gap = ~self.fold & (self.top > 0) & (low == 0)
        self.shift = gap.select(fx.min(span, fx.Int32(18)), span)
        return self

    def bin(self, key, fold: bool, other):
        """Bin of a key, *other* for an empty slot. *fold*: whether ``self.fold`` holds."""
        key = coarse(key, self.anchor) if fold else key
        return umin(_shr(self.top - key, self.shift), other)


def sample_range(keys):
    """(largest, smallest) of the valid *keys* of a wave, INT32_MIN if there is none."""
    largest, smallest = keys[0], fx.Int32(-1)
    for key in keys:
        largest = fx.max(largest, key)
        # As uint32 an empty slot is above all others.
        smallest = umin(smallest, key + 0x7FFFFFFF)
    smallest = uniform(wave_reduce(smallest, umin)) - 0x7FFFFFFF
    return uniform(wave_reduce(largest, fx.max)), smallest


def window(scale, hist, lane, want, margin):
    """(upper end, lower end, shift of the band's bins, whether it failed) of the window
    around the *want*-th sampled key. *hist*: the sample's histogram in LDS."""
    counts = lds_loads(hist + lane * 32, 4) + lds_loads(hist + lane * 32 + 16, 4)
    for k in range(1, 8):
        counts[k] = counts[k] + counts[k - 1]
    below = wave_scan(counts[7], lane) - counts[7]
    firsts = [ballot(below + c < want - margin) for c in counts]
    lasts = [ballot(below + c < want + margin) for c in counts]
    first, last = fx.Int32(0), fx.Int32(0)
    for a, b in zip(firsts, lasts):
        first, last = first + popcount(a), last + popcount(b)
    last = fx.min(last, fx.Int32(SAMPLE_BINS - 1))
    width = last + 1 - first
    # The finest bins that cover the window.
    finer = fx.Int32(fx.math.ctlz(width | 1)) - 23
    wide = (width << fx.max(finer, fx.Int32(0))) > USED_BINS
    finer = finer - wide.select(fx.Int32(1), fx.Int32(0))
    shift = fx.max(scale.shift - finer, fx.Int32(0))
    near = first << scale.shift
    far = (last << scale.shift) + ((fx.Int32(1) << scale.shift) - 1)
    far = umin(far, scale.top - (INT_MIN + 1))  # the lowest valid key at most
    failed = scale.empty | (first > SAMPLE_BINS - 1) | (shift > 22)
    upper, lower = scale.top - near, scale.top - far
    upper = scale.fold.select(_boundary(upper, scale.anchor), upper)
    lower = scale.fold.select(_boundary(lower, scale.anchor), lower)
    return upper, lower, shift, failed


def find_bin(hist, need, lane):
    """The bin of the *need*-th entry in BINS bins: (bin, entries in front of it, entries
    in it, whether there is one)."""
    ends = [fx.Int32(0)]
    for j in range(4):
        for count in lds_loads(hist + lane * 64 + j * 16, 4):
            ends.append(ends[-1] + count)
    before = wave_scan(ends[16], lane) - ends[16]
    holds = ballot((before < need) & (before + ends[16] >= need))
    step, begin, end = fx.Int32(0), fx.Int32(0), ends[16]
    for k in range(1, 16):
        less = before + ends[k] < need
        step = step + less.select(fx.Int32(1), fx.Int32(0))
        begin = less.select(ends[k], begin)
    for k in range(15, 0, -1):
        end = (before + ends[k] < need).select(end, ends[k])
    here = lowest_bit(holds | INT_MIN)
    return (
        here * 16 + readlane(step, here),
        readlane(before + begin, here),
        readlane(end - begin, here),
        holds != 0,
    )


@ASTRewriter.transform
def band_distances(keys, valid, upper, anchor, shift, lane):
    """Distances of band keys from the upper end. Lanes outside *valid* get one behind
    all bins in use, so that every lane can count its own."""
    unused = (USED_BINS + lane) << shift
    dists = [fx.Int32(0) for _ in keys]
    if anchor != 0:
        top = coarse(upper, anchor)
        most = fx.Int32(USED_BINS - 1) << shift
        dists = [umin(top - coarse(k, anchor), most) for k in keys]
    else:
        dists = [upper - k for k in keys]
    return [v.select(d, unused) for d, v in zip(dists, valid)]


def _count_sample(r, scale, keys, fold: bool):
    one = hidden(1)
    for key in keys:
        # A bin of its own for the empty slots of a lane.
        at = scale.bin(key, fold, r.lane + SAMPLE_BINS)
        lds_add(r.hist_addr + at * 4, one)


@ASTRewriter.transform
def find_window(r, keys, margin):
    """Publish the window of the sampled *keys*: (upper end, lower end, shift of the
    band's bins, anchor + 1 if it failed) for every lane."""
    for part in range_constexpr(BINS // 128):
        lds_fill4(r.hist_addr + part * 512 + r.lane * 16, 0)
    if r.lane == 0:
        lds_store(r.count_addr, fx.Int32(0))
        lds_store(r.last_count_addr, fx.Int32(0))
    end_lanes()
    largest, smallest = sample_range(keys)
    scale = Scale.of(largest, smallest)
    fold = scale.fold
    if fold:
        _count_sample(r, scale, keys, True)
    else:
        _count_sample(r, scale, keys, False)
    fence()
    rocdl.s_wait_dscnt(0)
    fence()
    upper, lower, shift, failed = window(
        scale, r.hist_addr, r.lane, SAMPLES // r.ranks, margin
    )
    flags = scale.anchor | failed.select(fx.Int32(1), fx.Int32(0))
    lds_store4(r.window_addr + r.lane * 16, [upper, lower, shift, flags])


@ASTRewriter.transform
def narrow(r, words, rows, need, first_word: int):
    """Narrow the *words* down to a range that holds the *need*-th smallest one, and at
    most LAST_BIN words or a single value.

    The words are unsigned. BEHIND and those below *first_word* do not count. *rows*: of
    32 words, over all waves. Returns (begin, end, words in front of the range, words in
    it), both ends BEHIND if there are fewer than *need* words. Each turn takes 9 bits.
    """
    one = hidden(1)
    begin, end = fx.Int32(first_word), fx.Int32(-2)
    before, inside = fx.Int32(0), fx.Int32(0)
    turn, going = fx.Int32(0), fx.Int32(1)
    ranges_addr = r.window_addr + 256
    while going != 0:
        lds_fill4(r.hist_addr + r.wave * 512 + r.lane * 16, 0)
        first, span = fx.Uint32(begin), fx.Uint32(end - begin)
        low, high, mine = end, begin, fx.Int32(0)
        for g in range_constexpr(0, len(words), 4):
            if g * WAVES < rows:
                for j in range_constexpr(g, g + 4):
                    here = fx.Uint32(words[j]) - first <= span
                    low = umin(low, here.select(words[j], low))
                    high = umax(high, here.select(words[j], high))
                    mine = mine + popcount(ballot(here))
                # Counted here, or the masks of all words would stay alive.
                mine = hidden(mine, "s")
        low = uniform(wave_reduce(low, umin))
        high = uniform(wave_reduce(high, umax))
        if r.lane == 0:
            lds_store4(ranges_addr + r.wave * 16, [low, high, mine, mine])
        barrier()
        ranges = [lds_loads(ranges_addr + q * 16, 4) for q in range(WAVES)]
        low = uniform(reduce(umin, [q[0] for q in ranges]))
        high = uniform(reduce(umax, [q[1] for q in ranges]))
        shift = fx.max(23 - fx.Int32(fx.math.ctlz((high - low) | 1)), fx.Int32(0))
        need_here = need - before
        best, front = fx.Int32(0), fx.Int32(0)
        inside = uniform(reduce(add, [q[2] for q in ranges]))
        found = (inside >= need_here).select(fx.Int32(1), fx.Int32(0))
        if low != high:
            # Compared again: the masks of all words would not fit into registers.
            first = fx.Uint32(hidden(begin, "s"))
            for g in range_constexpr(0, len(words), 4):
                if g * WAVES < rows:
                    addrs = []
                    for j in range_constexpr(g, g + 4):
                        here = fx.Uint32(words[j]) - first <= span
                        bin = fx.Int32(fx.Uint32(words[j] - low) >> fx.Uint32(shift))
                        # Words beside the range go to a bin of their own for each lane.
                        addrs.append(here.select(bin, BINS + WAVE + r.lane) * 4)
                    rocdl.sched_barrier(0)
                    for at in addrs:
                        lds_add(r.hist_addr + at, one)
            barrier()
            if r.wave == 0:
                best, front, inside, _ = find_bin(r.hist_addr, need_here, r.lane)
                if r.lane == 0:
                    lds_store4(r.window_addr, [best, front, inside, inside])
            barrier()
            result = lds_loads(r.window_addr, 4)
            best, front, inside = [uniform(w) for w in result[:3]]
        else:
            barrier()  # every wave has read the ranges before the next ones are stored
        before = before + front
        begin = low + (best << shift)
        end = begin + umin((fx.Int32(1) << shift) - 1, high - begin)
        turn = turn + 1
        going = ((inside > LAST_BIN) & (begin != end) & (turn < 4)).select(
            fx.Int32(1), fx.Int32(0)
        )
        if found == 0:
            begin, end = fx.Int32(BEHIND), fx.Int32(BEHIND)
            before, inside = before + inside, fx.Int32(LAST_BIN + 1)
            going = fx.Int32(0)
    return begin, end, before, inside
