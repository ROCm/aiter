# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: which candidates of one DCP rank are among the 2,048 best of all ranks.

A row has 2,048 int32 keys of each of 4 or 8 ranks, INT32_MIN for an empty slot. The
candidates of the own rank that are among the 2,048 largest keys get their id at the
same place of the output, the others -1. Equal keys at the end of the 2,048 go to the
lower rank first, then to the lower place. So every rank finds the same ones without the
ids of the others. One work-group of 4 waves takes one row:

1. One wave gets its first 8 loads out before all others: a sample of 1,024 keys over
   all ranks. It gives a window of keys that most likely holds the 2,048th one.
2. All waves split the row: keys above the window are counted, those in it form the band.
3. A histogram of the band gives the bin of the 2,048th key, and the at most 32 keys of
   the bin are compared with each other.
4. The own keys, still in registers, are compared with the key found.

If more than 32 keys share the last bin, ``narrow`` takes them apart. The counts of step
2 prove that the window was right. If it was not, if the band is too large or if the row
has fewer than 2,048 keys, ``_search`` does the same with the whole row.

If only some of the keys that are equal to the 2,048th one win, their number in the lists
of the lower ranks is needed. With 4 ranks these lists are read again. With 8 ranks this
takes too long: there step 2 leaves marks that tell the rank of a key in the band.
"""

from functools import reduce
from operator import add

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..gemm_common_gfx1250 import prefetch_kernel_code
from ..gfx1250_ops import (
    cndmask_b32,
    ds_store_b32_masked,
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
    no_word,
    popcount,
    rank_in,
    readlane,
    uniform,
    wave_scan,
)

INT_MAX = (1 << 31) - 1
# A step is 8 loads of 4 keys per lane. At most 2 steps are in registers or in flight.
LOADS = 8
HELD = 2
OWN_LOADS = TOPK // (4 * WAVE * WAVES)  # of a wave from the list of one rank
LINE_KEYS = 32
WAVES_PER_EU = {4: 8, 8: 6}
SEARCH_BYTES = 32 * 1024  # code of _search with 8 ranks


class _Row:
    """Layout and addresses of a row."""

    def __init__(self, ranks: int):
        self.ranks = ranks
        self.steps = ranks * OWN_LOADS // LOADS
        self.band = 4096 if ranks == 8 else 2048
        # Byte offsets in LDS. Behind the band is a sink for each lane. A lane with
        # nothing to store writes to its sink, so EXEC does not change.
        self.hist = 4 * (self.band + WAVES * WAVE)
        self.window = self.hist + 4 * BINS
        self.last = self.window + 16 * WAVE
        self.count = self.last + 4 * LAST_BIN  # winners + (keys in the band << 16)
        self.last_count = self.count + 4
        # Marks: where the keys of the lower ranks are in the band, first place +
        # (number << 16) for every step of a wave.
        self.marks = self.count + 16
        self.spots = self.marks + 4 * WAVES * self.steps  # of the keys of the last bin
        self.has_marks = ranks == LOADS
        self.lds_bytes = self.spots + 4 * LAST_BIN if self.has_marks else self.marks

    def place(self, load: int):
        """Where load number *load* of a wave reads: (rank, counted from the own one on,
        which of ``places``, constant offset).

        The loads go round the ranks. Each takes 4 cache lines, one in every quarter of
        the list, so that the first step of one wave is a fair sample.
        """
        rank, turn = load % self.ranks, load // self.ranks
        part = (2 * turn + (turn >> 1) + rank) & 3
        return rank, (turn + 3 * rank) & 3, part * 512

    def line(self, load: int):
        """The number of the cache line of this lane in that list."""
        _, q, at = self.place(load)
        return fx.Int32(fx.Uint32(self.places[q]) >> 7) + at // 128


def _load4(base, place, at):
    ptr = global_ptr(base + fx.Int64(fx.Uint32(place)) + fx.Int64(at), T.i32, 16)
    v = fx.generic_load(ptr, dtype=fx.Int32, count=4)
    return [v[c] for c in range(4)]


def _load_step(r, step):
    """8 loads of this lane, 4 keys each. Keeps those of the own rank."""
    # Known to the compiler as 32 bits, so the scalar base stays in the instruction.
    places = [hidden(q) for q in r.places] if step else r.places
    vectors = []
    for load in range(step * LOADS, (step + 1) * LOADS):
        rank, q, at = r.place(load)
        vectors.append(_load4(r.lists[rank], places[q], at))
        if rank == 0:
            r.own += vectors[-1]
    return vectors


@ASTRewriter.transform
def _leave_mark(r, step, first, behind):
    """The keys of lower ranks of this step are in the band from *first* on."""
    if r.lane == 0:
        mark = first + ((behind - first) << 16)
        lds_store(r.marks_addr + (step * WAVES + r.wave) * 4, mark)


@ASTRewriter.transform
def _split(r, banks, upper, lower):
    """Count the keys above the window and pack the band. A row that has too many of
    them is only counted."""
    for step in range_constexpr(r.steps):
        keys = reduce(add, banks[step % len(banks)])
        inside, winners, band = [], fx.Int32(0), fx.Int32(0)
        for e in range_constexpr(0, len(keys), 4):
            above = [ballot(k > upper) for k in keys[e : e + 4]]
            both = [ballot(k >= lower) for k in keys[e : e + 4]]
            rocdl.sched_barrier(0)
            inside += [b & ~a for a, b in zip(above, both)]
            # Counted here, or the masks of all keys would stay alive.
            winners = hidden(winners + reduce(add, [popcount(m) for m in above]), "s")
            band = hidden(band + reduce(add, [popcount(m) for m in inside[e:]]), "s")
        old = take(r.count_addr, winners + (band << 16))
        first = high_half(old)
        if ((old & 0xFFFF) + winners < TOPK) & (first + band <= r.band):
            mark = first + band if const_expr(r.has_marks) else fx.Int32(0)
            for e in range_constexpr(0, len(keys), 8):
                addrs = []
                for i, mask in enumerate(inside[e : e + 8]):
                    if const_expr(r.has_marks and i % 4 == 0):
                        # Load number k of a step is from the rank me + k.
                        mark = (r.me + (e + i) // 4 == r.ranks).select(first, mark)
                    at = cndmask_b32(mask, rank_in(mask, first), r.sink)
                    addrs.append(r.band_addr + at * 4)
                    first = first + popcount(mask)
                rocdl.sched_barrier(0)
                for key, addr in zip(keys[e : e + 8], addrs):
                    lds_store(addr, key)
                rocdl.sched_barrier(0)
            if const_expr(r.has_marks):
                _leave_mark(r, step, mark, first)
        if const_expr(step + len(banks) < r.steps):
            banks[step % len(banks)] = _load_step(r, step + len(banks))


@ASTRewriter.transform
def _count_lower(r, key, found, some_lose):
    """How many *key* of the last bin are equal to *found* and from lower ranks, by the
    marks. 0 without *some_lose*: then nobody asks."""
    lower = fx.Int32(0)
    if some_lose:
        place = lds_load(r.last_addr + r.spots - r.last + r.lane * 4)
        is_low = fx.Boolean(False)
        for i in range_constexpr(r.steps):
            marks = lds_loads(r.last_addr + r.marks - r.last + i * 4 * WAVES, WAVES)
            for mark in marks:
                behind = fx.Uint32(place - (mark & 0xFFFF))
                is_low = is_low | (behind < (fx.Uint32(mark) >> fx.Uint32(16)))
        lower = popcount(ballot((key == found) & is_low))
    return lower


@ASTRewriter.transform
def _pick(r, key_of, words, chunks, begin, end, inside, need, place_of=None):
    """The *need*-th largest of the *inside* keys whose words are in the range, at most
    LAST_BIN: (key, keys above it, keys equal to it, equal ones of lower ranks).

    *key_of*: gives the key of word number j. *chunks*: of 128 words of each wave.
    *place_of*: gives the place of word number j in the band. Without it the last number
    is 0, as it is if all equal keys win.
    """
    span = fx.Uint32(end - begin)
    for g in range_constexpr(0, len(words), 4):
        if g // 4 < chunks:
            for j in range_constexpr(g, g + 4):
                mask = ballot(fx.Uint32(words[j] - begin) <= span)
                if mask != 0:
                    slot = rank_in(mask, take(r.last_count_addr, popcount(mask)))
                    at = r.last_addr + (slot & (LAST_BIN - 1)) * 4
                    ds_store_b32_masked(mask, at, key_of(j))
                    if const_expr(place_of is not None):
                        ds_store_b32_masked(mask, at + r.spots - r.last, place_of(j))
    barrier()
    key = lds_load(r.last_addr + r.lane * 4)
    key = (r.lane < inside).select(key, INT_MIN)
    found, above, equal = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    i = fx.Int32(0)
    while i < inside:
        found = readlane(key, i)
        above = popcount(ballot(key > found))
        equal = popcount(ballot(key == found))
        hit = (above < need).select(above + equal, 0) >= need
        i = hit.select(inside, i + 1)
    lower = fx.Int32(0)
    if const_expr(place_of is not None):
        lower = _count_lower(r, key, found, above + equal > need)
    return found, above, equal, lower


@ASTRewriter.transform
def _rank_band(r, upper, shift, anchor, need, band):
    """Find the *need*-th largest key of the band: (key, keys of the band above it, keys
    equal to it, those of them from lower ranks: only with marks, with at most LAST_BIN
    equal ones, and if not all of these win)."""
    parts = r.band // WAVE // WAVES
    chunks = (band + 4 * WAVE * WAVES - 1) >> 9
    keys, dists = [no_word()] * parts, [no_word()] * parts
    for g in range_constexpr(0, parts, 4):
        if g // 4 < chunks:
            at = (g + r.wave) * 4 * WAVE + r.lane * 4
            keys[g : g + 4] = lds_loads(r.band_addr + at * 4, 4)
    one = hidden(1)
    for g in range_constexpr(0, parts, 4):
        if g // 4 < chunks:
            at = (g + r.wave) * 4 * WAVE + r.lane * 4
            valid = [at + j < band for j in range(4)]
            dists[g : g + 4] = band_distances(
                keys[g : g + 4], valid, upper, anchor, shift, r.lane
            )
            for j in range_constexpr(g, g + 4):
                bin = fx.Int32(fx.Uint32(dists[j]) >> fx.Uint32(shift))
                lds_add(r.hist_addr + bin * 4, one)
    barrier()
    best, before, inside, _ = find_bin(r.hist_addr, need, r.lane)
    begin = best << shift
    end = begin + ((fx.Int32(1) << shift) - 1)
    if unlikely(inside > LAST_BIN):
        span = fx.Uint32(end - begin)
        for g in range_constexpr(0, parts, 4):
            if g // 4 < chunks:
                for j in range_constexpr(g, g + 4):
                    chosen = fx.Uint32(dists[j] - begin) <= span
                    dists[j] = chosen.select(upper - keys[j], BEHIND)
        barrier()  # every wave has read the histogram
        begin, end, front, inside = narrow(r, dists, chunks * 16, need - before, 0)
        before = before + front
    found, above, equal = upper - begin, fx.Int32(0), inside
    lower, place_of = fx.Int32(0), None
    if const_expr(r.has_marks):
        first = r.wave * 4 * WAVE + r.lane * 4
        place_of = lambda j: first + j // 4 * 4 * 4 * WAVE + j % 4
    if inside <= LAST_BIN:
        found, above, equal, lower = _pick(
            r,
            lambda j: keys[j],
            dists,
            chunks,
            begin,
            end,
            inside,
            need - before,
            place_of,
        )
    return found, before + above, equal, lower


def _load_list(r, rank):
    """The keys of a lane in the list *rank* ranks behind the own one, for the rare ways.

    Its addresses are hidden, or those of the first loads would stay in registers."""
    turn = fx.Int64((hidden(r.me, "s") + rank) & (r.ranks - 1))
    place = hidden(r.wave * 512 + r.lane * 16)
    first = r.keys + turn * r.rank_stride
    return reduce(add, [_load4(first, place, i * 2048) for i in range(OWN_LOADS)])


def _load_own(r, addr):
    """The words of a lane at the places of the own list that step 1 gives it."""
    places = [hidden(q) for q in r.places]
    words = []
    for i in range(OWN_LOADS):
        _, q, at = r.place(i * r.ranks)
        words += _load4(addr, places[q], at)
    return words


def _read_lower(r, key):
    """How many keys equal to *key* this wave finds in its part of the lower ranks."""
    lower = fx.Int32(0)
    for rank in range(1, r.ranks):
        equal = [ballot(k == key) for k in _load_list(r, rank)]
        equal = reduce(add, [popcount(m) for m in equal])
        is_lower = hidden(r.me, "s") + rank >= r.ranks
        lower = hidden(lower + is_lower.select(equal, 0), "s")
    return lower


@ASTRewriter.transform
def _search(r):
    """Find the 2,048th largest key of the whole row, right for every row: (key, keys
    above it, keys equal to it). If there are fewer keys, all of them are above it."""
    words = []
    for rank in range_constexpr(r.ranks):
        words += [INT_MAX - key for key in _load_list(r, rank)]
    chunks = fx.Int32(len(words) // 4)
    begin, end, before, inside = narrow(r, words, chunks * 16, TOPK, 0)
    found, above, equal = INT_MAX - begin, fx.Int32(0), inside
    if begin == BEHIND:
        before, equal = fx.Int32(0), fx.Int32(0)
        found = fx.Int32(INT_MIN + 1)
    if inside <= LAST_BIN:
        found, above, equal, _ = _pick(
            r,
            lambda j: INT_MAX - hidden(words[j]),
            words,
            chunks,
            begin,
            end,
            inside,
            TOPK - before,
        )
    return found, before + above, equal


@ASTRewriter.transform
def _drop_ties(r, own, key, places, lower):
    """The *own* keys, with INT32_MIN for those that are equal to *key* and lose.

    Only *places* of these keys win, over all ranks: those of the lower ranks first, then
    those in front of the others. *lower*: how many the band of this wave has of lower
    ranks, if there are marks.
    """
    if const_expr(not r.has_marks):
        lower = _read_lower(r, key)
    # How many own ones every cache line has. All its lanes store the same.
    masks = [ballot(k == key) for k in own]
    group = r.lane & 24
    lines = [r.line(i * r.ranks) for i in range(OWN_LOADS)]
    for i in range_constexpr(OWN_LOADS):
        parts = [fx.Uint32(m) >> fx.Uint32(group) for m in masks[4 * i : 4 * i + 4]]
        count = reduce(add, [popcount(m & 0xFF) for m in parts])
        lds_store(r.hist_addr + lines[i] * 4, count)
    lower_addr = r.hist_addr + 4 * (TOPK // LINE_KEYS)
    if r.lane == 0:
        lds_store(lower_addr + r.wave * 4, lower)
    barrier()
    lower = uniform(reduce(add, lds_loads(lower_addr, 4)))
    a, b = lds_loads(r.hist_addr + r.lane * 8, 2)
    before = wave_scan(a + b, r.lane) - (a + b)
    starts = r.hist_addr + 512 + r.wave * 256
    lds_store2(starts + r.lane * 8, before, before + a)
    fence()
    rocdl.s_wait_dscnt(0)
    fence()
    kept = []
    in_line = fx.Int32(fx.Uint32(0xFF) << fx.Uint32(group))
    for i in range_constexpr(OWN_LOADS):
        rank = lds_load(starts + lines[i] * 4) + lower
        for m in masks[4 * i : 4 * i + 4]:
            rank = rank_in(in_line & m, rank)
        for k in own[4 * i : 4 * i + 4]:
            same = k == key
            kept.append((same & (rank >= places)).select(INT_MIN, k))
            rank = rank + same.select(1, 0)
    return kept


@ASTRewriter.transform
def _select_row(r, margin):
    # The loads of the sample go out first: the other waves wait for them.
    if r.wave != r.sampler:
        barrier()
    banks = [_load_step(r, 0)]
    if r.wave == r.sampler:
        barrier()
    banks += [_load_step(r, step) for step in range(1, min(r.steps, HELD))]
    ids = _load_own(r, r.ids)
    sample = reduce(add, banks[0])
    if r.wave == r.sampler:
        find_window(r, sample, margin)
    barrier()
    upper, lower, shift, flags = lds_loads(r.window_addr + r.lane * 16, 4)
    lds_fill4(r.hist_addr + r.wave * 512 + r.lane * 16, 0)
    _split(r, banks, upper, lower)
    own = r.own[:]
    barrier()
    counts = uniform(lds_load(r.count_addr))
    winners, band = counts & 0xFFFF, high_half(counts)
    shift, flags = uniform(shift), uniform(flags)
    failed = (flags & 1) != 0
    failed = failed | (winners >= TOPK) | (band > r.band) | (winners + band < TOPK)
    key, above, equal = fx.Int32(0), fx.Int32(0), fx.Int32(0)
    lower = fx.Int32(0)
    if const_expr(r.has_marks):
        # The search is a branch of its own, so that its code goes behind the usual way.
        # Else a part of that is outside of the code prefetch.
        if ~failed:
            anchor, need = flags & ~1, TOPK - winners
            key, above, equal, lower = _rank_band(r, upper, shift, anchor, need, band)
            above = above + winners
        if unlikely(failed):
            prefetch_long_code(SEARCH_BYTES, part=1)
            key, above, equal = _search(r)
            again = opaque_sgpr_i64(r.ids)
            own = _load_own(r, r.keys + fx.Int64(r.me) * r.rank_stride)
            ids = _load_own(r, again)
    else:
        if unlikely(failed):
            key, above, equal = _search(r)
            # Not the sums of the first loads: they would stay in registers up to here.
            own, ids = _load_own(r, r.keys + fx.Int64(r.me) * r.rank_stride), _load_own(
                r, r.ids
            )
        else:
            anchor, need = flags & ~1, TOPK - winners
            key, above, equal, lower = _rank_band(r, upper, shift, anchor, need, band)
            above = above + winners
    if unlikely(above + equal > TOPK):
        if const_expr(r.has_marks):
            # Every wave has counted all of them, and their numbers are added.
            lower = (r.wave == 0).select(lower, 0)
            if failed | (equal > LAST_BIN):
                lower = _read_lower(r, key)
        own = _drop_ties(r, own, key, TOPK - above, lower)
    words = [(k >= key).select(~low, -1) for k, low in zip(own, ids)]
    places = [hidden(q) for q in r.places]
    for i in range_constexpr(OWN_LOADS):
        _, q, at = r.place(i * r.ranks)
        out = r.out + fx.Int64(fx.Uint32(places[q])) + fx.Int64(at)
        global_store(out, words[4 * i : 4 * i + 4], 16)


def make_dcp_own_select_kernel(*, ranks: int):
    """Build the launcher for rows of 2,048 keys of each of *ranks* ranks."""
    if ranks not in RANKS:
        raise ValueError(f"ranks must be one of {RANKS}, got {ranks}")
    lds_words = _Row(ranks).lds_bytes // 4
    threads = WAVES * WAVE
    name = f"dcp_own_select_r{ranks}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def dcp_own_select(
        keys: fx.Int64,
        ids: fx.Int64,
        out: fx.Int64,
        rank_stride: fx.Int64,
        row_stride: fx.Int64,
        id_stride: fx.Int64,
        out_stride: fx.Int64,
        me: fx.Int32,
        margin: fx.Int32,
    ):
        prefetch_kernel_code(WAVES)
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_words, 256]).peek()
        base = fx.Int32(fx.ptrtoint(lds.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        row = fx.Int32(gpu.block_id("x"))
        r = _Row(ranks)
        r.me, r.own = me, []
        r.lane, r.wave = tid & (WAVE - 1), uniform(tid >> 5)
        # Not always the wave on the same SIMD.
        r.sampler = (row ^ (row >> 8)) & (WAVES - 1)
        r.keys, r.rank_stride = keys + fx.Int64(row) * row_stride, rank_stride
        r.lists = [
            opaque_sgpr_i64(r.keys + fx.Int64((me + k) & (ranks - 1)) * rank_stride)
            for k in range(ranks)
        ]
        r.ids = opaque_sgpr_i64(ids + fx.Int64(row) * id_stride)
        r.out = opaque_sgpr_i64(out + fx.Int64(row) * out_stride)
        r.band_addr, r.hist_addr = base, base + r.hist
        r.window_addr, r.last_addr = base + r.window, base + r.last
        r.count_addr, r.last_count_addr = base + r.count, base + r.last_count
        r.marks_addr = base + r.marks
        r.sink = r.band + r.wave * WAVE + r.lane
        in_wave = (r.lane & 7) * 16 + (r.lane >> 3) * 2048
        r.places = [in_wave + (r.wave ^ q) * 128 for q in range(4)]
        _select_row(r, margin)

    @flyc.jit
    def launch(
        keys: fx.Int64,
        ids: fx.Int64,
        out: fx.Int64,
        rank_stride: fx.Int64,
        row_stride: fx.Int64,
        id_stride: fx.Int64,
        out_stride: fx.Int64,
        me: fx.Int32,
        margin: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        dcp_own_select(
            keys, ids, out, rank_stride, row_stride, id_stride, out_stride, me, margin
        ).launch(grid=(rows, 1, 1), block=(threads, 1, 1), stream=stream)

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
