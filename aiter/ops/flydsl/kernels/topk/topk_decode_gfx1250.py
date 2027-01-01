# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250: the exact 2,048 largest scores of every row of the DSA decode, ids ascending.

NaN is largest, -0 < +0, and of equal scores the one with the smaller id wins. One
work-group of 16 waves takes one row and shares nothing with the others:

1. Every lane loads 4 of each block of 2,048 scores. The first 8 blocks are requested
   before the length of the row is known, and LDS is cleared while they are on the way.
   Blocks start at a cache line, so up to 28 scores in front of the row come along.
2. ``_first_threshold``: the histogram of a sample gives a threshold that somewhat more
   than 2,048 scores reach. In short rows every score is a candidate.
3. ``_stream``: every wave appends the candidates to a list of its own.
4. ``_pick``: the histogram of all lists gives the bin of the 2,048th key. The keys above
   it win and the few in it are ranked directly. A crowded bin, which means equal scores,
   is divided by key bits and then by position (``_divide_bin``).
5. ``_place``: the winners set bits in a bitmap over the row. The prefix sums of its
   words give every winner its place in the output.

A full list ends the round: the best 2,048 of the blocks so far stay, the threshold rises
above the last of them and the stream goes on. A threshold that fewer than 2,048 scores
reach costs a second run of the row without one. So the threshold only decides the speed.
"""

import copy
from functools import reduce
from operator import add

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from ..gfx1250_ops import (
    cmp4_masks,
    ds_add_rtn_u32_masked,
    ds_add_u32_masked,
    ds_or_b32_masked,
    ds_store_2addr_b32_masked,
    ds_store_2addr_stride64_b32_masked,
    ds_store_2addr_stride64_b32_masked4,
    ds_store_b32_masked,
    hold_sgprs,
    hold_vgprs,
    opaque_sgpr_i32,
    opaque_sgpr_i64,
    other_half,
    prefetch_long_code,
    row_xor,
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
    byte_addr,
    from_half,
    global_ptr,
    global_store,
    half_reduce,
    half_reduce_float,
    half_scan,
    hidden,
    lds_fill4,
    lds_load,
    lds_loads,
    lds_store,
    lds_store4,
    lowest_bit,
    max_float,
    min_float,
    no_scores,
    popcount,
    rank_in,
    readlane,
    signed,
    uniform,
    wave_reduce,
    wave_reduce_float,
    wave_scan,
)

TOPK = 2048
WAVES = 16
THREADS = WAVES * WAVE
BLOCK = 4 * THREADS  # scores
HELD = 8  # blocks in registers
ENTRIES = 1024  # of a wave's list
BINS = 2048
DIRECT = 128  # entries of a bin that are ranked directly
ALL_CANDIDATES = 6144  # rows up to this length take no sample
SPREAD_FROM = 11  # blocks: shorter rows take their sample from the held blocks only
SAMPLES = 8 * THREADS  # of the longer ones
FEW_PAIRS = 2  # of neighbours in one bin: no bin is crowded then
# Two rounds per 2,048 scores of the longest row at most. Only a broken LDS gets here.
MAX_ROUNDS = 128
CODE_BYTES = 16384  # what most rows run lies in front of this
# The bitmap has a page for every 32,768 scores: 1,024 words of bits, each with its
# prefix sum behind it.
PAGE_BYTES, PAGE_BITS = 8192, 15
MAX_PAGES = 16

# Byte offsets in LDS. Up to EDGE_KEYS every entry is one word (pair) per wave.
RANGE, FINITE_RANGE = 0, 128
SAMPLE_SUMS, LIST_SUMS, DIVIDE_SUMS, PLACE_SUMS = 256, 384, 768, 448
STOPS, LAST_KEYS, SIGNS, KEY_RANGE = 320, 512, 576, 640
EDGE_KEYS = 1024
EDGE_POS = EDGE_KEYS + 4 * DIRECT
SAMPLE_BINS = EDGE_POS + 4 * DIRECT
LIST_BINS = SAMPLE_BINS + 4 * BINS
RESULT = SAMPLE_BINS  # ids, then scores
LISTS = LIST_BINS + 4 * BINS  # per wave: scores, then positions
BITMAP = LISTS + WAVES * 8 * ENTRIES
EDGE_COUNT = BITMAP + 4  # cleared with the bitmap, free until it gets its prefix sums

INT_MIN = -(1 << 31)
NEG_INF, QUIET_NAN = float("-inf"), float("nan")


def lds_bytes(pages: int) -> int:
    return BITMAP + pages * PAGE_BYTES


class _Row:
    """Addresses and lane numbers that stay the same for a whole row.

    ``skew`` is the number of scores between the cache line where the first block starts
    (``base``) and the row. Their positions are negative, as uint32 behind every row.
    """


# Straight-line parts
# ===================


def _renewed(r):
    """*r* with a lane number of its own: what a loop derives from it is computed there,
    not in front of the loop and held in registers for the whole row."""
    new = copy.copy(r)
    new.lane = hidden(r.lane)
    new.thread = r.wave * WAVE + new.lane
    return new


def _per_wave_addr(q, offset, words=1):
    """Lanes 0..15 of each half read what waves 0..15 stored at *offset*."""
    return q.lds + offset + (q.lane & 15) * (4 * words)


def _shared_reduce(q, offset, value, op):
    """*op* over *value* of all waves. Contains a barrier."""
    ds_store_b32_masked(1, q.lds + offset + q.wave * 4, value)
    barrier()
    return uniform(half_reduce(lds_load(_per_wave_addr(q, offset)), op))


def _share_pair(q, offset, low, high):
    """The pairs of waves 0..15 in lanes 0..15 of each half. Contains a barrier."""
    ds_store_2addr_b32_masked(1, q.lds + offset + q.wave * 8, low, high)
    barrier()
    return lds_loads(_per_wave_addr(q, offset, 2), 2)


def _shared_range(q, offset, values):
    """The smallest and the largest number in *values* of all lanes. Contains a barrier."""
    low = wave_reduce_float(reduce(min_float, values), "min")
    high = wave_reduce_float(reduce(max_float, values), "max")
    low, high = _share_pair(q, offset, low, high)
    low = half_reduce_float(low.bitcast(fx.Float32), "min")
    high = half_reduce_float(high.bitcast(fx.Float32), "max")
    return tuple(uniform(v.bitcast(fx.Int32)).bitcast(fx.Float32) for v in (low, high))


def _umin(a, b):
    return fx.Int32(fx.min(fx.Uint32(a), fx.Uint32(b)))


def _umax(a, b):
    return fx.Int32(fx.max(fx.Uint32(a), fx.Uint32(b)))


def _row_buffer(addr, num_bytes):
    """A load behind the end of this buffer returns 0 and costs no traffic."""
    ptr = global_ptr(addr, T.f32, 16)
    return rocdl.get_buffer_rsrc(
        rocdl.make_buffer_ptr(ptr, num_records_bytes=fx.Int64(num_bytes))
    )


def _load4(buffer, offset):
    ty = fx.Vector.make_type(4, fx.Float32)
    # A typed load of a buffer pointer has no bounds of its own for each lane.
    vec = rocdl.raw_ptr_buffer_load(ty, buffer, fx.Int32(offset), fx.Int32(0), aux=0)
    return fx.Vector(vec, (4,), fx.Float32)


def _load_held(buffer, at):
    """This lane's part of HELD blocks. Those behind the row are zeros."""
    held = []
    for b in range(HELD):
        held.append(_load4(buffer, at + b * (4 * BLOCK)))
        rocdl.sched_barrier(0)
    return held


def _bin_scale(low, high):
    """Bins per unit. Never 0 or inf, so the bins keep the order of any scores."""
    # FlyDSL has no typed reciprocal estimate. A few ulp do not matter here.
    per_range = fx.Float32(rocdl.rcp(T.f32, as_ir_value(high - low)))
    scale = min_float(max_float(per_range * float(BINS), 1e-30), 3e38)
    return uniform(scale.bitcast(fx.Int32)).bitcast(fx.Float32)


def _bin(bits, origin, scale):
    """The bin of a score: never falls when the score rises, NaN is in the last one."""
    y = fx.math.fma(bits.bitcast(fx.Float32), scale, origin)
    y = min_float(y, float(BINS - 1))
    # The instruction gives 0 below 0, where a typed conversion is undefined.
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=[as_ir_value(y)],
        asm_string="v_cvt_u32_f32_e32 $0, $1",
        constraints="=v,v",
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def _order_key(bits):
    """uint32 in the order of the scores: -inf .. -0 < +0 .. +inf < NaN, all NaN equal."""
    nan = (bits & 0x7FFFFFFF) > INF_BITS
    return fx.Uint32(nan.select(fx.Int32(-1), bits ^ ((bits >> 31) | INT_MIN)))


def _score_of(key):
    """The float with this order key."""
    k = fx.Int32(key)
    return (k < 0).select(k ^ INT_MIN, ~k).bitcast(fx.Float32)


def _load_entries(q, at):
    """(score bits, positions) of 4 entries of the wave's list, from word *at* on."""
    addr = at * 4 + q.lane * 16
    pos = lds_loads(addr + 4 * ENTRIES, 4)
    return lds_loads(addr, 4), [fx.Uint32(p) for p in pos]


def _bit_addr(q, pos):
    """Address of the word with the bit of *pos*.

    All words of a wave would lie in 4 of the 32 banks of LDS, since a block is a multiple
    of 128 bytes of the bitmap. So the pairs of words are mixed within each 128 bytes.
    """
    word = (pos >> fx.Uint32(2)) & fx.Uint32(0x3FFFFFF8)
    return q.lds + BITMAP + fx.Int32(word ^ ((pos >> fx.Uint32(7)) & fx.Uint32(0x70)))


def _pair_addr(q, pair):
    """Address of the words 2 * *pair* and 2 * *pair* + 1 of the bitmap."""
    return q.lds + BITMAP + ((pair ^ ((pair >> 5) & 7)) << 4)


def _set_bit(q, mask, pos):
    ds_or_b32_masked(mask, _bit_addr(q, pos), fx.Int32(1) << (fx.Int32(pos) & 31))


def _set_bits(q, wins, pos):
    """_set_bit for 4 neighbours in the list a lane, column by column. LDS changes a word
    only once at a time, so a lane joins its bits for the same word."""
    zero, bits = fx.Int32(0), []
    for win, p in zip(wins, pos):
        bits.append(win.select(fx.Int32(1), zero) << (fx.Int32(p) & 31))
    mine = bits[0]
    for c in range(3):
        same = (pos[c] ^ pos[c + 1]) < fx.Uint32(32)
        here = same.select(zero, mine)
        ds_or_b32_masked(ballot(here != 0), _bit_addr(q, pos[c]), here)
        rocdl.sched_barrier(0)
        mine = bits[c + 1] | same.select(mine, zero)
    ds_or_b32_masked(ballot(mine != 0), _bit_addr(q, pos[3]), mine)


@ASTRewriter.transform
def _set_all_bits(q, wins, pos):
    """_set_bits for a list that has every score, see `_append`: the 4 positions of a lane
    are 4 apart, and the lanes 8, 16 and 24 further have the next ones."""
    mine = fx.Int32(0)
    for c, win in enumerate(wins):
        mine = mine | win.select(fx.Int32(1 << (4 * c)), fx.Int32(0))
    both = fx.Uint64(fx.Uint32(mine)) << fx.Uint64(pos[0] & fx.Uint32(31))
    low, high = fx.Int32(both), fx.Int32(both >> fx.Uint64(32))
    low = low | row_xor(low, 8)
    low = low | other_half(low)
    ds_or_b32_masked(ballot(low != 0) & 0xFF, _bit_addr(q, pos[0]), low)
    if (q.skew & 12) != 0:  # else no lane has bits in two words
        high = high | row_xor(high, 8)
        high = high | other_half(high)
        ds_or_b32_masked(ballot(high != 0) & 0xFF, _bit_addr(q, pos[3]), high)


def _append(r, masks, ends, pair, first_pos):
    """Store the scores under *masks* and their positions from *ends* on."""
    first = hidden(r.lane * 4 + hidden(first_pos, "s"))
    second = hidden(first + BLOCK)
    addrs = [rank_in(m, end) << 2 for m, end in zip(masks, ends)]
    for j, start in enumerate((first, second)):
        part = slice(4 * j, 4 * j + 4)
        ds_store_2addr_stride64_b32_masked4(
            masks[part],
            addrs[part],
            [pair[j][c] for c in range(4)],
            [start + c for c in range(4)],
            offset1=4 * ENTRIES // 256,
        )


def _first_bits(x, y, need, lane):
    """The first *need* set bits of the 2,048 in the words *x*, *y* of the lanes, and how
    many are missing."""
    in_x = popcount(x)
    count = in_x + popcount(y)
    end = wave_scan(count, lane)
    begin, middle = end - count, end - count + in_x
    total = readlane(end, 31)
    owner = lowest_bit(ballot((begin < need) & (end >= need)) | INT_MIN)
    cut_x = need <= middle
    word = readlane(cut_x.select(x, y), owner)
    left = need - readlane(cut_x.select(begin, middle), owner)
    keep = word & ballot(rank_in(word, 0) < left)
    zero, everything = fx.Int32(0), need >= total
    some_x = (begin >= need).select(zero, (middle >= need).select(keep, x))
    some_y = (middle >= need).select(zero, (end >= need).select(keep, y))
    missing = everything.select(need - total, zero)
    return everything.select(x, some_x), everything.select(y, some_y), missing


# Control flow
# ============


@ASTRewriter.transform
def _clear_bitmap(q, first):
    for page in range(fx.Int32(first), q.pages, fx.Int32(1)):
        lds_fill4(q.lds + BITMAP + page * PAGE_BYTES + q.thread * 16, 0)


@ASTRewriter.transform
def _write_row(q, quad, ids, scores):
    """Write 4 results from place 4 * *quad* on."""
    global_store(byte_addr(q.out, quad, 16), ids)
    if q.values != 0:
        global_store(byte_addr(q.values_row, quad, 16), scores)


@ASTRewriter.transform
def _pick(q, bins, sums, need):
    """The bin where the count from the top reaches *need*. Contains a barrier.

    Returns (bin, entries above it, entries in it, entries in all bins). The bin is -1 if
    all of them hold fewer than *need*.
    """
    mine = reduce(add, lds_loads(q.lds + bins + q.wave * 512 + q.lane * 16, 4))
    ds_store_b32_masked(1, q.lds + sums + q.wave * 4, wave_reduce(mine, add))
    barrier()
    part = lds_load(_per_wave_addr(q, sums))
    up_to = half_scan(part)
    total = readlane(up_to, 15)
    best, above, inside = fx.Int32(-1), fx.Int32(0), fx.Int32(0)
    if total >= need:
        down = total - up_to + part  # entries of this sixteenth and above
        here = lowest_bit(ballot(down - part < need) & ballot(down >= need))
        counts = lds_loads(q.lds + bins + here * 512 + q.lane * 16, 4)
        mine = reduce(add, counts)
        before = readlane(down, here) - wave_scan(mine, q.lane)
        lane = lowest_bit(ballot(before < need) & ballot(before + mine >= need))
        counts = [readlane(c, lane) for c in counts]
        starts = [readlane(before, lane)]  # entries above bins 3, 2, 1, 0 of the lane
        for c in (3, 2, 1):
            starts.append(starts[-1] + counts[c])
        nth, above, inside = fx.Int32(0), starts[3], counts[0]
        for c in range_constexpr(3):
            passed = starts[3 - c] >= need
            nth = passed.select(fx.Int32(c + 1), nth)
            above = passed.select(starts[2 - c], above)
            inside = passed.select(counts[c + 1], inside)
        best = here * 128 + lane * 4 + nth
    return best, above, inside, total


@ASTRewriter.transform
def _load_sample(r, held, q0, q1):
    """(8 scores of each lane, number of scores, length of the part that they stand for),
    NaN for those behind the row."""
    values = [q0[c] for c in range(4)] + [q1[c] for c in range(4)]
    samples, part = fx.Int32(SAMPLES), r.length
    if r.blocks < SPREAD_FROM:
        first_pos = r.wave * 128 - r.skew
        for b in range_constexpr(HELD):
            pos = fx.Uint32(first_pos + b * BLOCK + (b & 3) + r.lane * 4)
            valid = pos < fx.Uint32(r.length)
            values[b] = valid.select(held[b][b & 3], fx.Float32(QUIET_NAN))
        full = fx.min(r.blocks, fx.Int32(HELD)) - 1
        rest = (r.length + r.skew - full * BLOCK - (full & 3) + 3) >> 2
        samples = full * THREADS + fx.min(rest, fx.Int32(THREADS)) - (r.skew >> 2)
        part = fx.min(r.length, HELD * BLOCK - r.skew)
    return values, samples, part


@ASTRewriter.transform
def _sample_range(r, values):
    """The smallest and the largest finite sampled score."""
    low, high = _shared_range(r, RANGE, values)
    if unlikely(~(high - low < 3e38)):
        finite = []
        for v in values:
            special = (v.bitcast(fx.Int32) & INF_BITS) == INF_BITS
            finite.append(special.select(fx.Float32(QUIET_NAN), v))
        low, high = _shared_range(r, FINITE_RANGE, finite)
        if ~(low <= high):
            low, high = fx.Float32(0.0), fx.Float32(0.0)
    return low, high


@ASTRewriter.transform
def _first_threshold(r, values, samples, part, low, high, margin):
    """(threshold, origin and scale of the bins of the lists). -inf: no threshold.

    About 2,048 of the *part* scores that the sample stands for reach the threshold.
    """
    scale = _bin_scale(low, high)
    origin = -low * scale
    threshold, list_origin, list_scale = fx.Float32(NEG_INF), origin, scale
    length = part.to(fx.Float32)
    # The sample also tells whether a row consists of zeros for the most part. Zeros with
    # a sign do not count: `_first_ties` cannot take them.
    by_sample = (low.bitcast(fx.Int32) == 0).select(fx.Int32(1), fx.Int32(0))
    if (r.length > ALL_CANDIDATES).select(fx.Int32(1), by_sample) != 0:
        # The likely ties, zero or the smallest score, are not counted: many additions
        # to one bin run one after the other.
        ties = ((low < 0.0) & (high > 0.0)).select(fx.Float32(0.0), low)
        one = hidden(1)
        for v in values:
            bits = v.bitcast(fx.Int32)
            counted = ballot((bits & 0x7FFFFFFF) <= INF_BITS) & ballot(v != ties)
            at = r.lds + SAMPLE_BINS + (_bin(bits, origin, scale) << 2)
            ds_add_u32_masked(counted, at, one)
        barrier()
        # Reciprocal and root only set the margin, so estimates do.
        per_score = fx.Float32(rocdl.rcp(T.f32, as_ir_value(length)))
        expected = float(TOPK) * samples.to(fx.Float32) * per_score
        sigma = fx.Float32(rocdl.sqrt(T.f32, as_ir_value(expected)))
        wanted = (expected + margin * sigma).to(fx.Int32) + 2
        wanted = uniform(fx.max(fx.min(wanted, samples - 1), fx.Int32(1)))
        best, _, _, total = _pick(r, SAMPLE_BINS, SAMPLE_SUMS, wanted)
        ties_bin = uniform(_bin(ties.bitcast(fx.Int32), origin, scale))
        at_bin = low + (best.to(fx.Float32) - 0.0625) * ((high - low) * (1.0 / BINS))
        if best > ties_bin:
            threshold = at_bin
        else:
            uncounted = samples - total
            if (ties == low) & ((total > expected.to(fx.Int32)) | (low == 0.0)):
                # Just above the ties.
                key = _order_key(
                    (low == 0.0).select(fx.Float32(0.0), low).bitcast(fx.Int32)
                )
                last = key >= fx.Uint32(NEG_INF_BITS)
                threshold = _score_of(last.select(key, key + fx.Uint32(1)))
            else:
                threshold = (best > 0).select(at_bin, low)
                enough_ties = (uncounted >= wanted) | (best < 0)
                threshold = enough_ties.select(ties, threshold)
        threshold = uniform(threshold.bitcast(fx.Int32)).bitcast(fx.Float32)
        if fx.math.absf(threshold) < 3e38:
            list_scale = _bin_scale(threshold, high)
            list_origin = -threshold * list_scale
        else:
            threshold = fx.Float32(NEG_INF)
    return threshold, list_origin, list_scale


def _request_blocks(r, block):
    """This lane's part of the HELD blocks from *block* on."""
    # The known bits of the address let the block numbers go into the instructions.
    return _load_held(r.buffer, hidden(r.lane_byte + block * (4 * BLOCK)) & 0x3FFFFF)


@ASTRewriter.transform
def _append_held(r, held, threshold, end, block, present, go_on: bool):
    """Append the scores of the first *present* held blocks that are not below
    *threshold* to the wave's list. *block* is the number of the first held block.

    With *go_on* every pair of blocks that is done makes room for the one HELD blocks
    behind it, so the loads never pause. A load behind the row costs no traffic.
    Returns (end of the list, blocks that are in it, held blocks).
    """
    taken = present
    for b in range_constexpr(0, HELD, 2):
        pair = held[b : b + 2]
        if b < taken:
            masks = []
            for v in pair:
                masks += cmp4_masks("ngt_f32", threshold, [v[c] for c in range(4)])
            ends = [end]
            for m in masks:
                ends.append(ends[-1] + popcount(m))
            if unlikely(ends[8] > r.first + ENTRIES):
                taken = fx.Int32(b)
            else:
                # Keeps two branches: one with both conditions needs more instructions.
                rocdl.sched_barrier(0)
                if ends[8] != end:
                    first_pos = (block + b) * BLOCK + r.wave * 128 - r.skew
                    _append(r, masks, ends[:8], pair, first_pos)
                    end = ends[8]
        if const_expr(go_on):
            if const_expr(b % 4 == 0):
                # Two addresses in turns: a new one waits until the loads that use the
                # old one are translated.
                at = r.lane_byte + (block + b + HELD) * (4 * BLOCK)
                at = hidden(at) & 0x3FFFFF
            rocdl.sched_barrier(0)
            held[b] = _load4(r.buffer, at + b % 4 * (4 * BLOCK))
            held[b + 1] = _load4(r.buffer, at + (b % 4 + 1) * (4 * BLOCK))
            rocdl.sched_barrier(0)
    return end, taken, held


@ASTRewriter.transform
def _stream(r, held, threshold, end, block):
    """Append the row from *block* on, whose first HELD blocks are in *held*.

    Stops at the end of the row or in front of two blocks that the list cannot take.
    Returns (end of the list, first block that is not in it).
    """
    rocdl.s_wait_dscnt(0)
    taken, more = fx.Int32(HELD), r.blocks - HELD - block
    while more > 0:
        end, taken, held = _append_held(
            r, held, threshold, end, block, fx.Int32(HELD), True
        )
        block = block + taken
        more = (taken == HELD).select(r.blocks - HELD - block, fx.Int32(0))
    if opaque_sgpr_i32(taken) == HELD:
        end, taken, _ = _append_held(
            r, held, threshold, end, block, r.blocks - block, False
        )
        block = block + taken
    return end, block


@ASTRewriter.transform
def _add_grouped(mask, addr, one):
    """Count the lanes of *mask* at their *addr*. One lane adds for all lanes with the
    address of the first one, twice: additions to one address run one after the other.
    """
    for _ in range_constexpr(2):
        if mask != 0:
            same = ballot(addr == readlane(addr, lowest_bit(mask))) & mask
            ds_add_u32_masked(same & -same, addr, popcount(same))
            mask = mask & ~same
    if mask != 0:
        ds_add_u32_masked(mask, addr, one)


@ASTRewriter.transform
def _count_list(q, end, limit, origin, scale):
    """Add the bins of the wave's entries in front of position *limit*.

    Where many scores are equal, the wave counts those of the crowded bin itself and adds
    them once: additions to one word run one after the other.
    """
    one, hot, many = hidden(1), q.lds + LIST_BINS, fx.Int32(0)
    for at in range(q.first, end, fx.Int32(128)):
        scores, pos = _load_entries(q, at)
        addrs = [q.lds + LIST_BINS + (_bin(s, origin, scale) << 2) for s in scores]
        valid = [ballot(p < limit) for p in pos]
        # Neighbours only share a bin where many scores are equal.
        pairs = ballot(addrs[0] == row_xor(addrs[0], 1)) & valid[0]
        if popcount(pairs) > FEW_PAIRS:
            crowded = readlane(addrs[0], lowest_bit(pairs))
            if crowded != hot:
                ds_add_u32_masked(1, hot, many)
                hot, many = crowded, fx.Int32(0)
            for mask, addr in zip(valid, addrs):
                same = ballot(addr == hot) & mask
                many = many + popcount(same)
                _add_grouped(mask & ~same, addr, one)
        else:
            for mask, addr in zip(valid, addrs):
                ds_add_u32_masked(mask, addr, one)
    if many != 0:
        ds_add_u32_masked(1, hot, many)


@ASTRewriter.transform
def _free_rest(q, end):
    """Positions behind the end of the wave's list lie behind every row."""
    for at in range((end - q.first) & -128, fx.Int32(ENTRIES), fx.Int32(128)):
        for c in range_constexpr(4):
            i = q.first + at + c * WAVE + q.lane
            ds_store_b32_masked(ballot(i >= end), (i + ENTRIES) * 4, fx.Int32(-1))


def _first_scores(r, held):
    """(this lane's first position, bits of 4 of the first 2,048 scores of the row)."""
    pos = r.thread * 4 - r.skew
    # The lanes in front of the row have the last ones, from the second block.
    outside = pos < 0
    first, second = held[0].bitcast(fx.Int32), held[1].bitcast(fx.Int32)
    return pos & (TOPK - 1), [outside.select(second[c], first[c]) for c in range(4)]


def _share_signs(r, held):
    """Tell the other waves whether one of the first 2,048 scores has a sign bit."""
    _, v = _first_scores(r, held)
    negative = ballot((v[0] | v[1] | v[2] | v[3]) < 0)
    seen = (negative != 0).select(fx.Int32(1), fx.Int32(0))
    ds_store_b32_masked(1, r.lds + SIGNS + r.wave * 4, seen)


@ASTRewriter.transform
def _first_ties(q, end, total):
    """All *total* entries win, and the first other scores of the row fill the places.

    That is right if the first 2,048 scores have no sign bit: a row after a ReLU, whose
    2,048th score is +0. Returns (whether it is, whether the bitmap has bits).
    """
    done, dirty = fx.Int32(0), fx.Int32(0)
    if uniform(half_reduce(lds_load(_per_wave_addr(q, SIGNS)), add)) == 0:
        dirty = fx.Int32(1)
        for at in range(q.first, end, fx.Int32(128)):
            _, pos = _load_entries(q, at)
            _set_bits(q, [p < fx.Uint32(q.length) for p in pos], pos)
        barrier()
        if q.wave == 0:
            at = q.lds + BITMAP + q.lane * 16
            x, y = lds_load(at), lds_load(at + 8)
            more_x, more_y, missing = _first_bits(~x, ~y, TOPK - total, q.lane)
            lds_store(at, x | more_x)
            lds_store(at + 8, y | more_y)
            if q.lane == 0:
                lds_store(q.lds + EDGE_COUNT, missing)
        barrier()
        missing = uniform(lds_load(q.lds + EDGE_COUNT))
        done = (missing == 0).select(fx.Int32(1), fx.Int32(0))
    return done, dirty


@ASTRewriter.transform
def _divide_bin(q, end, limit, origin, scale, best, need, inside):
    """Narrow a crowded bin down to an interval of keys and then of positions.

    Returns (need, entries, first key, last key, first position, last position) of an
    interval of which all entries win or which holds at most DIRECT entries.
    """
    low, high = fx.Int32(-1), fx.Int32(0)
    for at in range(q.first, end, fx.Int32(128)):
        scores, pos = _load_entries(q, at)
        for s, p in zip(scores, pos):
            mine = (p < limit) & (_bin(s, origin, scale) == best)
            key = fx.Int32(_order_key(s))
            low = mine.select(_umin(low, key), low)
            high = mine.select(_umax(high, key), high)
    low, high = wave_reduce(low, _umin), wave_reduce(high, _umax)
    low, high = _share_pair(q, KEY_RANGE, low, high)
    low = fx.Uint32(uniform(half_reduce(low, _umin)))
    high = fx.Uint32(uniform(half_reduce(high, _umax)))
    first, last = fx.Uint32(0), limit - fx.Uint32(1)
    turn = fx.Int32(0)
    while (turn < 16) & (need != inside) & (inside > DIRECT):
        by_key = low != high
        span = by_key.select(high - low, last - first)
        shift = 21 - fx.Int32(fx.math.ctlz(span))
        shift = fx.Uint32((span < fx.Uint32(BINS)).select(fx.Int32(0), shift))
        barrier()
        lds_fill4(q.lds + LIST_BINS + q.thread * 16, 0)
        barrier()
        one = hidden(1)
        for at in range(q.first, end, fx.Int32(128)):
            scores, pos = _load_entries(q, at)
            for s, p in zip(scores, pos):
                key = _order_key(s)
                mine = ballot(p < limit) & ballot(key >= low) & ballot(key <= high)
                mine = mine & ballot(p >= first) & ballot(p <= last)
                here = fx.Int32((key - low) >> shift) & (BINS - 1)
                there = BINS - 1 - (fx.Int32((p - first) >> shift) & (BINS - 1))
                here = by_key.select(here, there)
                _add_grouped(mine, q.lds + LIST_BINS + (here << 2), one)
        barrier()
        found, above, inside, _ = _pick(q, LIST_BINS, DIVIDE_SUMS, need)
        need = need - above
        width = (fx.Uint32(1) << shift) - fx.Uint32(1)  # no sum may pass 2**32
        if by_key:
            low = low + (fx.Uint32(found) << shift)
            high = (high - low > width).select(low + width, high)
        else:
            first = first + (fx.Uint32(BINS - 1 - found) << shift)
            last = (last - first > width).select(first + width, last)
        turn = turn + 1
    return need, inside, low, high, first, last


@ASTRewriter.transform
def _gather(q, mask, scores, pos):
    """Append the lanes of *mask* to the few entries that are ranked directly."""
    old = ds_add_rtn_u32_masked(1, q.lds + EDGE_COUNT, popcount(mask))
    slot = (rank_in(mask, uniform(old)) & (DIRECT - 1)) * 4
    ds_store_b32_masked(mask, q.lds + EDGE_KEYS + slot, fx.Int32(_order_key(scores)))
    ds_store_b32_masked(mask, q.lds + EDGE_POS + slot, fx.Int32(pos))


@ASTRewriter.transform
def _rank_edge(q, need, inside):
    """The *need* best of the gathered entries win."""
    count = fx.min(inside, fx.Int32(DIRECT))
    if q.wave * WAVE < count:

        def _entry(i):
            key = lds_load(q.lds + EDGE_KEYS + i * 4)
            return key, ~lds_load(q.lds + EDGE_POS + i * 4)

        def _joined(key, pos):
            return (fx.Uint64(fx.Uint32(key)) << 32) | fx.Uint64(fx.Uint32(pos))

        key, pos = _entry(q.thread)
        mine, rank = _joined(key, pos), fx.Int32(0)
        for first in range(fx.Int32(0), count, fx.Int32(WAVE)):
            keys, places = _entry(first + q.lane)
            for j in range(
                fx.Int32(0), fx.min(count - first, fx.Int32(WAVE)), fx.Int32(1)
            ):
                other = _joined(readlane(keys, j), readlane(places, j))
                rank = rank + (other > mine).select(fx.Int32(1), fx.Int32(0))
        _set_bit(q, ballot((q.thread < count) & (rank < need)), fx.Uint32(~pos))


@ASTRewriter.transform
def _mark(q, wins, pos, dense):
    if dense != 0:
        _set_all_bits(q, wins, pos)
    else:
        _set_bits(q, wins, pos)


@ASTRewriter.transform
def _mark_winners(q, end, limit, origin, scale, best, above, inside, total, dense):
    """Set the bits of the 2,048 best of all entries, or of all if there are fewer.

    *dense*: not 0 if the lists have every score.
    """
    need, sure, edge = fx.Int32(0), fx.Int32(-1), fx.Int32(-2)
    if total >= TOPK:
        need = TOPK - above
        whole = need == inside
        sure = whole.select(best - 1, best)  # bins above this one win
        edge = whole.select(fx.Int32(-2), best)
    else:
        inside = fx.Int32(0)
    if unlikely((need != inside) & (inside > DIRECT)):
        need, inside, low, high, first, last = _divide_bin(
            q, end, limit, origin, scale, best, need, inside
        )
        all_win = (need == inside).select(fx.Int32(1), fx.Int32(0))
        for at in range(q.first, end, fx.Int32(128)):
            scores, pos = _load_entries(q, at)
            wins, parts = [], []
            for s, p in zip(scores, pos):
                key = _order_key(s)
                part = (key >= low) & (key <= high) & (p >= first) & (p <= last)
                better = (key > high) | ((key == high) & (p < first))
                wins.append((better | (part & (all_win != 0))) & (p < limit))
                part = ballot(p < limit) & ballot(key >= low) & ballot(key <= high)
                parts.append(part & ballot(p >= first) & ballot(p <= last))
            _mark(q, wins, pos, dense)
            for s, p, part in zip(scores, pos, parts):
                if (all_win == 0) & (part != 0):
                    _gather(q, part, s, p)
    else:
        for at in range(q.first, end, fx.Int32(128)):
            scores, pos = _load_entries(q, at)
            bins = [_bin(s, origin, scale) for s in scores]
            wins = [(b > sure) & (p < limit) for b, p in zip(bins, pos)]
            _mark(q, wins, pos, dense)
            for s, b, p in zip(scores, bins, pos):
                part = ballot(b == edge) & ballot(p < limit)
                if part != 0:
                    _gather(q, part, s, p)
    barrier()
    if need != inside:
        _rank_edge(q, need, inside)
        barrier()


@ASTRewriter.transform
def _place(q, end, limit, with_ties):
    """Write the winners of the lists to RESULT, ids ascending. Contains barriers."""
    # Each lane has the pairs of words thread * pages .. of the bitmap.
    first = q.thread << q.log_pages
    count = fx.Int32(0)
    for i in range(fx.Int32(0), q.pages, fx.Int32(1)):
        words = lds_loads(_pair_addr(q, first + i), 4)
        count = count + popcount(words[0]) + popcount(words[2])
    up_to = wave_scan(count, q.lane)
    ds_store_b32_masked(1, q.lds + PLACE_SUMS + q.wave * 4, readlane(up_to, 31))
    before = up_to - count
    for i in range(fx.Int32(0), q.pages, fx.Int32(1)):
        at = _pair_addr(q, first + i)
        words = lds_loads(at, 4)
        middle = before + popcount(words[0])
        lds_store(at + 4, before)
        lds_store(at + 12, middle)
        before = middle + popcount(words[2])
    barrier()
    part = lds_load(_per_wave_addr(q, PLACE_SUMS))
    wave_first = half_scan(part) - part  # winners in front of the words of each wave
    if unlikely(with_ties != 0):
        # The winners all lie in the first 2,048 places here, 4 of them per lane.
        bits, rank = lds_loads(q.lds + BITMAP + (q.thread >> 3) * 8, 2)
        shift = (q.thread & 7) * 4
        rank = rank + popcount(bits & ((fx.Int32(1) << shift) - 1))
        for c in range_constexpr(4):
            on = (bits >> (shift + c)) & 1
            ds_store_2addr_stride64_b32_masked(
                ballot((on != 0) & (rank < TOPK)),
                q.lds + RESULT + rank * 4,
                q.thread * 4 + c,
                fx.Int32(0),
                offset1=4 * TOPK // 256,
            )
            rank = rank + on
        barrier()  # the entries of the lists come after them, with their own bits
    for at in range(q.first, end, fx.Int32(128)):
        scores, pos = _load_entries(q, at)
        spots = [(p < limit).select(p, limit) for p in pos]
        words = [lds_loads(_bit_addr(q, p), 2) for p in spots]
        puts = []
        for p, (bits, before) in zip(spots, words):
            bit = fx.Int32(p) & 31
            rank = from_half(wave_first, fx.Int32(p >> fx.Uint32(11)) >> q.log_pages)
            rank = rank + before + popcount(bits & ((fx.Int32(1) << bit) - 1))
            puts.append((ballot(((bits >> bit) & 1) != 0), q.lds + RESULT + rank * 4))
        for (mask, addr), p, s in zip(puts, pos, scores):
            ds_store_2addr_stride64_b32_masked(
                mask, addr, fx.Int32(p), s, offset1=4 * TOPK // 256
            )
    barrier()


@ASTRewriter.transform
def _keep_best(q, ids, scores, winners):
    """After a full list: every wave gets 128 of the winners as its new list. Returns
    (end of the list, order key of the last winner or 0 if every score may still win).
    """
    count = fx.min(fx.max(winners - q.wave * 128, fx.Int32(0)), fx.Int32(128))
    end = q.first + count
    at = q.first * 4 + q.lane * 16
    lds_store4(at, scores)
    kept = [(q.thread * 4 + c < winners).select(ids[c], fx.Int32(-1)) for c in range(4)]
    lds_store4(at + 4 * ENTRIES, kept)
    _free_rest(q, end)
    keys = [fx.Int32(_order_key(s)) for s in scores]
    smallest = wave_reduce(reduce(_umin, keys), _umin)
    smallest = _shared_reduce(q, LAST_KEYS, smallest, _umin)
    key = (winners >= TOPK).select(smallest, fx.Int32(0))
    return end, fx.Uint32(key)


@ASTRewriter.transform
def _long_row(r, held, margin_short, margin_long):
    """A row of more than 2,048 scores."""
    _clear_bitmap(r, 1)
    r.blocks = (r.length + r.skew + BLOCK - 1) >> 11
    num_bytes = ((r.length + r.skew) * 4 + 15) & -16
    r.buffer = _row_buffer(r.base, num_bytes)
    # Short rows have their sample in registers: no traffic for them.
    many = r.blocks >= SPREAD_FROM
    sample = _row_buffer(r.base, many.select(num_bytes, fx.Int32(0)))
    places = []
    for part in range_constexpr(2):
        nth = fx.Uint32(2 * (r.thread + part * THREADS) + 1) * fx.Uint32(r.length)
        places.append(hidden(((fx.Int32(nth >> fx.Uint32(11)) & -4) + r.skew) * 4))
    spread = [_load4(sample, at) for at in places]
    hold_sgprs(r.first_addrs[0])
    hold_vgprs(r.first_addrs[1] + places)
    values, samples, part = _load_sample(r, held, spread[0], spread[1])
    low, high = _sample_range(r, values)
    margin = many.select(margin_long, margin_short)
    first_scale = _bin_scale(low, high)
    first_origin = -low * first_scale
    threshold, origin, scale = _first_threshold(
        r, values, samples, part, low, high, margin
    )

    if unlikely(threshold.bitcast(fx.Int32) == 1):
        _share_signs(r, held)
    end, block = r.first, fx.Int32(0)
    turn, live = fx.Int32(0), fx.Int32(1)
    while (live != 0) & (turn < MAX_ROUNDS):
        end, stop = _stream(r, held, threshold, end, block)
        held = [no_scores()] * HELD
        q = _renewed(r)
        ds_store_b32_masked(1, q.lds + STOPS + q.wave * 4, stop)
        limit = fx.Uint32(q.length)
        _count_list(q, end, limit, origin, scale)
        barrier()
        block = uniform(half_reduce(lds_load(_per_wave_addr(q, STOPS)), fx.min))
        full = block < q.blocks
        if unlikely(full):
            # Again without what lies behind the first block that did not fit.
            limit = fx.Uint32(block * BLOCK - q.skew)
            lds_fill4(q.lds + LIST_BINS + q.thread * 16, 0)
            barrier()
            _count_list(q, end, limit, origin, scale)
            barrier()
        best, above, inside, total = _pick(q, LIST_BINS, LIST_SUMS, fx.Int32(TOPK))
        with_ties, again = fx.Int32(0), fx.Int32(0)
        if unlikely((total < TOPK) & ~full):
            dirty = fx.Int32(0)
            if (turn == 0) & (threshold.bitcast(fx.Int32) == 1):
                with_ties, dirty = _first_ties(q, end, total)
            if with_ties == 0:
                again = fx.Int32(1)
                threshold, origin, scale = (
                    fx.Float32(NEG_INF),
                    first_origin,
                    first_scale,
                )
                end, block = q.first, fx.Int32(0)
                barrier()
                lds_fill4(q.lds + LIST_BINS + q.thread * 16, 0)
                if dirty != 0:
                    _clear_bitmap(q, 0)
                _free_rest(q, end)
                barrier()
        if again == 0:
            if with_ties == 0:
                # The first list has every score if there is no threshold.
                everything = threshold.bitcast(fx.Int32) == signed(NEG_INF_BITS)
                dense = ((turn == 0) & everything).select(fx.Int32(1), fx.Int32(0))
                _mark_winners(
                    q, end, limit, origin, scale, best, above, inside, total, dense
                )
            _place(q, end, limit, with_ties)
            ids = lds_loads(q.lds + RESULT + q.thread * 16, 4)
            scores = lds_loads(q.lds + RESULT + 4 * TOPK + q.thread * 16, 4)
            live = fx.Int32(0)
            if unlikely(full):
                end, key = _keep_best(q, ids, scores, fx.min(total, fx.Int32(TOPK)))
                # 2,048 NaN: nothing behind them can win.
                if key != fx.Uint32(0xFFFFFFFF):
                    live = fx.Int32(1)
                    if total >= TOPK:
                        # A later score loses against an equal one.
                        top = fx.Uint32(NEG_INF_BITS)
                        key = (key < top).select(key + fx.Uint32(1), top)
                        threshold = _score_of(key)
                        scale = _bin_scale(threshold, high)
                        origin = -threshold * scale
                    lds_fill4(q.lds + LIST_BINS + q.thread * 16, 0)
                    _clear_bitmap(q, 0)
                    barrier()
            if live == 0:
                _write_row(q, q.thread, ids, scores)
        if unlikely(live != 0):
            held = _request_blocks(q, block)
        turn = turn + 1
    if unlikely(live != 0):
        ids = [fx.Int32(-1)] * 4
        _write_row(r, r.thread, ids, [fx.Int32(signed(NEG_INF_BITS))] * 4)


@ASTRewriter.transform
def _short_row(r, held):
    """A row of at most 2,048 scores: all of them, then -1 and -inf."""
    pos, bits = _first_scores(r, held)
    ids, scores = [], []
    for c in range_constexpr(4):
        valid = pos + c < r.length
        ids.append(valid.select(pos + c, fx.Int32(-1)))
        scores.append(valid.select(bits[c], fx.Int32(signed(NEG_INF_BITS))))
    _write_row(r, pos >> 2, ids, scores)


def make_topk_decode_kernel(*, pages: int):
    """Build the launcher for rows of up to *pages* * 32,768 - 1 scores."""
    if pages not in (1, 2, 4, 8, MAX_PAGES):
        raise ValueError(f"bad number of bitmap pages: {pages}")
    lds_words = lds_bytes(pages) // 4
    name = f"topk_decode_p{pages}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def topk_decode(
        scores: fx.Int64,
        lengths: fx.Int64,
        out: fx.Int64,
        values: fx.Int64,
        stride: fx.Int32,
        out_stride: fx.Int32,
        values_stride: fx.Int32,
        width: fx.Int32,
        next_n: fx.Int32,
        margin_short: fx.Float32,
        margin_long: fx.Float32,
    ):
        prefetch_long_code(CODE_BYTES)
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_words, 256]).peek()
        tid = fx.Int32(gpu.thread_id("x"))
        row = fx.Int32(gpu.block_id("x"))
        r = _Row()
        r.lds = fx.Int32(fx.ptrtoint(lds.ptr))
        r.lane, r.wave = tid & (WAVE - 1), uniform(tid >> 5)
        r.thread = r.wave * WAVE + r.lane
        r.first = ((r.lds + LISTS) >> 2) + r.wave * (2 * ENTRIES)
        r.lane_byte = r.wave * 512 + r.lane * 16

        request, draft = row, fx.Int32(0)
        if next_n > 1:
            request = fx.Int32(fx.Uint32(row) // fx.Uint32(next_n))
            draft = row - request * next_n
        start = scores + fx.Int64(row) * fx.Int64(stride) * fx.Int64(4)
        r.skew = fx.Int32((start & fx.Int64(127)) >> fx.Int64(2))
        r.base = start & fx.Int64(-128)
        r.out = out + fx.Int64(row) * fx.Int64(out_stride) * fx.Int64(4)
        r.values = values
        r.values_row = values + fx.Int64(row) * fx.Int64(values_stride) * fx.Int64(4)
        # The registers of these addresses are kept until the sample is requested: a new
        # value in one of them would wait for the loads to be translated.
        early = _row_buffer(r.base, ((width + r.skew) * 4 + 15) & -16)
        length_at = opaque_sgpr_i64(byte_addr(lengths, request, 4))
        early_at, zero = r.lane_byte & (4 * BLOCK - 1), hidden(0)
        r.first_addrs = [early, length_at], [early_at, zero]
        rocdl.sched_barrier(0)
        length_ptr = global_ptr(length_at + fx.Int64(zero), T.i32, 4)
        length = fx.generic_load(length_ptr, dtype=fx.Int32)
        rocdl.sched_barrier(0)
        held = _load_held(early, early_at)
        for e in range_constexpr(ENTRIES // 128):
            lds_fill4((r.first + ENTRIES) * 4 + r.lane * 16 + e * 512, -1)
        for offset in (SAMPLE_BINS, LIST_BINS, BITMAP):
            lds_fill4(r.lds + offset + r.thread * 16, 0)
        rocdl.sched_barrier(0)
        # No overflow for any length: a negative one gives 0.
        length = fx.max(uniform(length), fx.Int32(0)) - next_n + draft + 1
        r.length = fx.min(fx.max(length, fx.Int32(0)), width)
        r.log_pages, r.pages = fx.Int32(0), fx.Int32(1)
        if pages > 1:
            r.log_pages = 32 - fx.Int32(fx.math.ctlz(r.length >> PAGE_BITS))
            r.pages = fx.Int32(1) << r.log_pages
        if r.length <= TOPK:
            _short_row(r, held)
        else:
            _long_row(r, held, margin_short, margin_long)

    @flyc.jit
    def launch(
        scores: fx.Int64,
        lengths: fx.Int64,
        out: fx.Int64,
        values: fx.Int64,
        stride: fx.Int32,
        out_stride: fx.Int32,
        values_stride: fx.Int32,
        width: fx.Int32,
        next_n: fx.Int32,
        margin_short: fx.Float32,
        margin_long: fx.Float32,
        rows: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        topk_decode(
            scores,
            lengths,
            out,
            values,
            stride,
            out_stride,
            values_stride,
            width,
            next_n,
            margin_short,
            margin_long,
        ).launch(grid=(rows, 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.func.__name__ = f"launch_{name}"
    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        # A uniform branch stays a branch. Both of its sides would otherwise be laid out
        # in a row, with the registers of one alive through the other.
        "structurizecfg-skip-uniform-regions": True,
    }
    return launch
