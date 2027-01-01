# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: the best 2,048 of the scores of all ranks for one query, exact, in a block of
four waves. Every rank has a list of its own best 2,048 keys. The block keeps the keys of
one rank that win against all lists.

1. Scores become unsigned numbers of the same order. Every list has 2,048 of them, so the
   threshold is not below the largest minimum of a list. This and the maximum are the
   range of the threshold.
2. The bits of the threshold in this range are found from the top, four at a time: bit
   planes of the numbers, 16 counters, the counter with the 2,048th number.
3. It ends when all numbers with these bits win, usually after four or five rounds, or
   after the last bit, when there are equal scores at the threshold. Of these the lists of
   the lower ranks win first, then the order in the list counts.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.typing import T

from ..gfx1250_ops import (
    hold_sgprs,
    hold_vgprs,
    inverse_ballot_w32,
    memory_order,
    opaque_sgpr_i64,
    other_half,
    row_xor,
    unlikely,
)
from .sparse_mla_common import (
    ballot,
    fence,
    lane_of,
    lds_load,
    lds_store,
    pin,
    popcount,
    repeat_while,
    signal,
    uniform,
    wait,
    when,
)
from .sparse_mla_common import global_load as load

BEST = 2048
I32, U32, I64, U64 = fx.Int32, fx.Uint32, fx.Int64, fx.Uint64

# Scratch in shared memory, in words: 4 places a wave, two times 16 counters of 4 waves,
# 4 sums of 4 waves, places for stores that do not count.
_AT_COUNTERS, _AT_SUMS, _AT_UNUSED = 16, 144, 160
SCRATCH_BYTES = 4 * (_AT_UNUSED + 128)


def _u32(value):
    """An unsigned constant of up to 32 bits."""
    return U32(I32(value - (1 << 32) if value >> 31 else value))


def _number(score):
    """The bits of a float as an unsigned number of the same order."""
    return score ^ (U32(I32(score) >> 31) | _u32(0x80000000))


# Numbers of -inf and +inf, those of NaN lie outside.
_LOWEST, _HIGHEST = 0x007FFFFF, 0xFF800000


def _nan_is_least(x):
    """NaN counts as the smallest score. 0 is left for empty places."""
    span = _u32(_HIGHEST - _LOWEST)
    return (x - _u32(_LOWEST) > span).select(U32(1), x)


def _pick(lanes, a, b):
    """*a* on the lanes of the mask, *b* on the others."""
    mask = I32(lanes - (1 << 32) if lanes >> 31 else lanes)
    return inverse_ballot_w32(mask).select(a, b)


def _xor(x, mask):
    return type(x)(row_xor(x, mask))


def _half(x):
    return type(x)(other_half(x))


def _scan(x):
    """Sum over the lanes up to this one."""
    for n in (1, 2, 4, 8):
        src = x.ir_value()
        x = x + I32(rocdl.update_dpp(T.i32, src, src, 0x110 + n, 15, 15, True))
    src, ones = x.ir_value(), I32(-1).ir_value()
    last = I32(rocdl.permlanex16(T.i32, src, src, ones, ones, False, False))
    return x + _pick(0xFFFF0000, last, I32(0))


def _reduce(x, op):
    """*op* over all lanes."""
    x = op(x, _half(x))
    for mask in (8, 4, 2, 1):
        x = op(x, _xor(x, mask))
    return x


def _total(x):
    return _reduce(x, lambda a, b: a + b)


def _greatest(x):
    return _reduce(x, fx.max)


def _least(x):
    return ~_greatest(~x)


def _meet():
    """What this wave wrote to shared memory is there, then all waves meet. Loads from
    global memory stay open."""
    memory_order()
    signal()
    wait()
    memory_order()


def _bit_planes(x, sel):
    """The byte of *sel* of 32 numbers as 8 bit planes, the highest bit first. Number
    4 j + e is in byte 3 - e of a plane, bit 7 - j."""
    planes = []
    for j in range(8):
        a = rocdl.perm_b32(x[4 * j], x[4 * j + 1], sel)
        b = rocdl.perm_b32(x[4 * j + 2], x[4 * j + 3], sel)
        planes.append(U32(rocdl.perm_b32(a, b, I32(0x07060302))))
    for s, mask in ((4, 0xF0F0F0F0), (2, 0xCCCCCCCC), (1, 0xAAAAAAAA)):
        keep, change = _u32(mask), _u32(mask ^ 0xFFFFFFFF)
        for j in range(8):
            if j & s == 0:
                a, b = planes[j], planes[j + s]
                planes[j] = (a & keep) | ((b >> U32(s)) & change)
                planes[j + s] = ((a << U32(s)) & keep) | (b & change)
    return planes


def best_scores(
    frame,
    *,
    ranks,
    rows_first,
    row,
    wave,
    lane,
    scores,
    own_ids,
    requests,
    pages,
    num_rows,
    rank,
    num_requests,
    num_pages,
    page_stride,
    page,
    page_inverse,
    page_pitch,
    num_slots,
    drop,
    scratch,
    out,
    more_loads,
):
    """Write the record numbers of the winners of *rank* to *out* in shared memory, in the
    order of its list, and return how many there are.

    *scores*: fp32 [rows, ranks x 2048] with *rows_first*, else [ranks, rows, 2048].
    *own_ids*: [rows, 2048], token numbers of the list of *rank*, negative: empty.
    *requests*: [rows], the row of *pages* [num_requests, page_stride] that has the pages
    of ``page`` tokens. A page takes ``page_pitch`` records. ``page_inverse``: 2^32 over
    ``page``, rounded up. A key without a page is record 0, or with *drop* no winner.
    *more_loads*: loads that may arrive while the waves are busy here.
    """
    reg, regs = frame.reg, frame.regs
    per_lane = 16 * ranks  # numbers of a lane: the lists are spread over the block
    lists, words = ranks // 4, per_lane // 32  # lists of a wave, masks of a lane
    first_list = wave * lists
    row_bytes = I64(BEST * 4)

    def at(word):
        return scratch + U32(4 * word)

    def scores_of(r):
        return I64(row * ranks + r if rows_first else r * num_rows + row) * row_bytes

    # The first load: the others wait in the queue for a translation, and this one is needed
    # as soon as the token numbers are here.
    request = load(requests, U32(row * 4), I32, space=4)
    fence()
    # A base address per list in registers of its own. The addresses stay in use until all
    # loads are issued: a register that is written again waits for the translation of the
    # loads before.
    quarter = I64(wave) * I64(BEST)
    ids_base = opaque_sgpr_i64(own_ids + I64(row) * row_bytes + quarter)
    own_base = opaque_sgpr_i64(scores + scores_of(rank) + quarter)
    bases = [opaque_sgpr_i64(scores + scores_of(first_list + p)) for p in range(lists)]
    here, spread = U32(lane * 64), U32(lane * 16)
    ids = [load(ids_base, here, I32, 4, 16 * j, align=4) for j in range(4)]
    fence()
    raw = [
        load(bases[j // 16], spread, U32, 4, j % 16 * 512, align=4)
        for j in range(per_lane // 4)
    ]
    own_raw = [load(own_base, here, U32, 4, 16 * j, align=4) for j in range(4)]
    fence()
    more_loads()
    fence()
    hold_sgprs([ids_base, own_base, *bases])
    hold_vgprs([here, spread])

    active = U32(request) < U32(num_requests)
    request = active.select(request, I32(0))
    table = pages + I64(request) * I64(page_stride) * I64(4)
    entries, in_page, mapped = [], [], []
    for i in range(16):
        # Every lane reads an entry of the table, also for an empty or unmapped number.
        number = U32(fx.max(ids[i // 4][i % 4], I32(0)))
        # The quotient, or one more.
        block = U32((U64(number) * U64(U32(page_inverse))) >> U64(32))
        block = block - (block * U32(page) > number).select(U32(1), U32(0))
        mapped.append(block < U32(num_pages))
        in_page.append(pin(number - block * U32(page)))
        entries.append(pin(mapped[i].select(block, U32(0))))
    fence()  # all addresses first: none of their registers is written between the loads
    pages_of = [load(table, e * U32(4), I32) for e in entries]
    fence()

    # ---- the numbers and the range of the threshold ----
    x, mine = regs(per_lane, dtype=U32), regs(16, dtype=U32)
    least, most = regs(lists, dtype=U32), reg(U32)

    def find_range(first):
        low = [[None] * 4 for _ in range(lists)]
        high = [None] * 4
        for j in range(per_lane):
            v = _number(raw[j // 4][j % 4]) if first else _nan_is_least(x[j].v)
            x[j].v = v
            p, c = j // 64, j % 4
            low[p][c] = v if low[p][c] is None else fx.min(low[p][c], v)
            high[c] = v if high[c] is None else fx.max(high[c], v)
        for p, v in enumerate(low):
            least[p].v = fx.min(fx.min(v[0], v[1]), fx.min(v[2], v[3]))
        most.v = fx.max(fx.max(high[0], high[1]), fx.max(high[2], high[3]))

    find_range(True)
    for j in range(16):
        mine[j].v = _number(own_raw[j // 4][j % 4])
    nan = fx.min(least[0].v, least[-1].v) < _u32(_LOWEST)
    nan = ballot(nan | (most.v > _u32(_HIGHEST))) != U32(0)
    nan_here = nan.select(U32(1), U32(0))
    when(unlikely(nan), lambda: find_range(False))
    ends = [
        _least(least[0].v),
        _least(least[-1].v) if lists > 1 else U32(0),
        _greatest(most.v),
        nan_here,
    ]
    ends = fx.Vector.from_elements(ends, U32)
    when(lane == 0, lambda: lds_store(at(wave * 4), ends))
    _meet()
    v = lds_load(at(lane & 15), U32)
    v = fx.max(v, _xor(v, 4))
    v = fx.max(v, _xor(v, 8))
    lowest, highest = lane_of(v, I32(0)), lane_of(v, I32(2))
    if lists > 1:
        lowest = fx.max(lowest, lane_of(v, I32(1)))
    nan = lane_of(v, I32(3)) != U32(0)

    def own_nan():
        for j in range(16):
            mine[j].v = _nan_is_least(mine[j].v)

    when(unlikely(nan), own_nan)
    for j in range(16):  # empty places of the list never win
        mine[j].v = (ids[j // 4][j % 4] < 0).select(U32(0), mine[j].v)
    # x: distance to the base, shifted to the top, 0 only below every possible threshold.
    # Numbers are at least 1, so the range has 1 to 32 bits.
    base = lowest - U32(1)
    if rows_first:
        base = nan.select(U32(0), base)
    shift = U32(fx.ctlz(highest - base))
    bits = I32(32) - I32(shift)
    for j in range(per_lane):
        # A saturated difference.
        x[j].v = (fx.max(x[j].v, base) - base) << shift

    # ---- the first bits of the threshold, and how many equal scores win ----
    masks = regs(words, dtype=U32)  # numbers that begin with the known bits
    top, known, left = reg(U32, init=0), reg(I32, init=0), reg(I32, init=BEST)
    ties, over = reg(I32, init=1), reg(I32, init=0)
    for m in masks:
        m.v = I32(-1)

    def four_bits(planes, h):
        """Every wave runs the same number of rounds. The counters alternate between two
        places, so that they are read before they are written again."""
        count = [I32(0)] * 16  # numbers with the bits 15 - q
        for i in range(words):
            p = planes[i][h : h + 4]
            for n in range(4):
                node = masks[i].v & (p[0] if n & 2 else ~p[0])
                node = node & (p[1] if n & 1 else ~p[1])
                for m in range(4):
                    leaf = node & (p[2] if m & 2 else ~p[2])
                    leaf = popcount(leaf & (p[3] if m & 1 else ~p[3]))
                    count[15 - 4 * n - m] = count[15 - 4 * n - m] + leaf
        # Sums over the lanes: lanes 2 q and 2 q + 1 get counter q.
        s = [count[2 * q] | (count[2 * q + 1] << 16) for q in range(8)]
        for n, lanes, move in (
            (4, 0xFFFF0000, _half),
            (2, 0xFF00FF00, lambda v: _xor(v, 8)),
            (1, 0xF0F0F0F0, lambda v: _xor(v, 4)),
        ):
            for q in range(n):
                a, b = s[q], s[q + n]
                s[q] = _pick(lanes, b, a) + move(_pick(lanes, a, b))
        even, odd = s[0] & 0xFFFF, I32(U32(s[0]) >> U32(16))
        s = _pick(0xCCCCCCCC, odd, even) + _xor(_pick(0xCCCCCCCC, even, odd), 2)
        s = s + _xor(s, 1)
        place = scratch + U32((known.v & 4) * 64 + (lane >> 1) * 16)
        place = place + U32(4 * _AT_COUNTERS)
        when((lane & 1) == 0, lambda: lds_store(place + U32(wave * 4), s))
        _meet()
        g = lds_load(place, I32, 4)
        here = _pick(0x55555555, g[0] + g[1] + g[2] + g[3], I32(0))
        until = _scan(here)
        found = I32(fx.cttz(ballot(until >= left.v) | _u32(1 << 31)))
        inside = lane_of(here, found)
        left.v = left.v - (lane_of(until, found) - inside)
        digit = I32(15) - (found >> 1)
        top.v = (top.v << U32(4)) | U32(digit)
        known.v = known.v + 4

        def all_win():
            ties.v, over.v = 0, 1

        def go_on():
            for b in range(4):
                flip = U32(((digit >> (3 - b)) & 1) - 1)
                for i in range(words):
                    masks[i].v = masks[i].v & (planes[i][h + b] ^ flip)
            over.v = (known.v >= bits).select(I32(1), I32(0))

        when(inside == left.v, all_win, go_on)

    byte = reg(I32, init=3)
    one = U32(1) << shift  # the distance of the lowest possible threshold
    # Every list has empty places, and no number is below theirs.
    places_left = (lowest == _u32(_LOWEST)) & ~nan

    def only_least():
        """The threshold is in the lowest sixteenth of the range. Below 2,048 tokens
        only the -inf of the empty places is there: this is the threshold, without the
        other rounds."""
        above, other = one + U32(1), None
        for v in x:
            v = v.v - above  # wraps for the -inf
            other = v if other is None else fx.min(other, v)
        more = ballot(other < U32(1 << 28) - above) != U32(0)
        more = more.select(I32(1), I32(0))
        when(lane == 0, lambda: lds_store(at(_AT_SUMS) + U32(wave * 4), more))
        _meet()
        s = [uniform(lds_load(at(_AT_SUMS + j), I32)) for j in range(4)]

        def found():
            top.v, known.v, over.v = one, 32, 1

        when((s[0] | s[1] | s[2] | s[3]) == 0, found)

    def eight_bits():
        sel = ((byte.v + 4) << 24) | (byte.v << 16)
        planes = [
            _bit_planes([v.v for v in x[32 * i : 32 * i + 32]], sel)
            for i in range(words)
        ]
        four_bits(planes, 0)
        first = (byte.v == 3) & (over.v == 0)
        when(first & (top.v == U32(0)) & places_left, only_least)
        when(over.v == 0, lambda: four_bits(planes, 4))
        byte.v = byte.v - 1
        return (over.v == 0) & (byte.v >= 0)

    def search():
        repeat_while(eight_bits)

    def nan_wins():
        """With a NaN in packed scores every other score wins, then the first NaN."""
        count = I32(0)
        for i in range(words):
            m = U32(0)
            for j in range(32):
                m = m | (x[32 * i + j].v == one).select(_u32(1 << j), U32(0))
            masks[i].v = m
            count = count + popcount(m)
        count = _total(count)
        when(lane == 0, lambda: lds_store(at(_AT_SUMS) + U32(wave * 4), count))
        _meet()
        s = [uniform(lds_load(at(_AT_SUMS + j), I32)) for j in range(4)]
        left.v = fx.min(s[0] + s[1] + s[2] + s[3], I32(BEST))
        top.v, known.v = one, 32

    if rows_first:
        when(unlikely(nan), nan_wins, search)
    else:
        search()

    threshold = reg(U32)
    threshold.v = base + ((top.v << U32(I32(32) - known.v)) >> shift)

    def share_ties():
        """Usual below 2,048 tokens, where the rest of a list is -inf."""
        before, equal = I32(0), I32(0)
        for i in range(words):
            in_front = (first_list + i // 2 < rank).select(I32(-1), I32(0))
            before = before + popcount(masks[i].v & U32(in_front))
        before = _total(before)
        for i in range(16):
            tie = mine[i].v == threshold.v
            equal = equal + tie.select(I32(1), I32(0))
        until = _scan(equal)

        def share():
            lds_store(at(_AT_SUMS + 4) + U32(wave * 4), before)
            lds_store(at(_AT_SUMS + 8) + U32(wave * 4), until)

        when(lane == 31, share)
        _meet()
        f = lds_load(at(_AT_SUMS + 4), I32, 4)
        g = lds_load(at(_AT_SUMS + 8), I32, 4)
        place = f[0] + f[1] + f[2] + f[3] + until - equal
        for j in range(3):
            place = place + (wave > j).select(g[j], I32(0))
        for i in range(16):
            tie = mine[i].v == threshold.v
            wins = tie & (place < left.v)
            mine[i].v = mine[i].v + wins.select(U32(1), U32(0))
            place = place + tie.select(I32(1), I32(0))
        threshold.v = threshold.v + U32(1)

    when(ties.v != 0, share_ties)

    # ---- the winners, in the order of the list ----
    slot = []
    for i in range(16):
        v = U64(U32(pages_of[i])) * U64(U32(page_pitch)) + U64(in_page[i])
        inside = mapped[i] & (v < U64(U32(num_slots)))
        slot.append(inside.select(I32(U32(v)), (drop != 0).select(I32(-1), I32(0))))

    def none_wins():
        for v in mine:
            v.v = 0

    def without_page():
        for v, s in zip(mine, slot):
            v.v = (s < 0).select(U32(0), v.v)

    when(~active, none_wins)
    when(drop != 0, without_page)
    wins, count = [v.v >= threshold.v for v in mine], I32(0)
    for w in wins:
        count = count + w.select(I32(1), I32(0))
    until = _scan(count)
    when(lane == 31, lambda: lds_store(at(_AT_SUMS + 12) + U32(wave * 4), until))
    _meet()
    s = lds_load(at(_AT_SUMS + 12), I32, 4)
    place = until - count
    for j in range(3):
        place = place + (wave > j).select(s[j], I32(0))
    unused = at(_AT_UNUSED) + U32((wave * 32 + lane) * 4)
    for i in range(16):
        lds_store(wins[i].select(out + U32(place * 4), unused), slot[i])
        place = place + wins[i].select(I32(1), I32(0))
    _meet()
    return uniform(s[0] + s[1] + s[2] + s[3])
