# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 MQA logits of a prefill over contiguous MXFP4 keys."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import _rocdl_ops_gen as raw_rocdl
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..comm.transport import _buffer_ptr
from ..gfx1250_ops import (
    hold_sgprs,
    hold_vgprs,
    memory_order,
    opaque_sgpr_i32,
    opaque_sgpr_i64,
    other_half,
    pk_max_u16,
    prefetch_long_code,
    row_xor,
    tensor_load,
    unlikely,
)
from ..tdm_ops_gfx1250 import tensor_wait
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from ..topk.wave_ops_gfx1250 import ballot, popcount, readlane, wave_scan
from .mxfp4_paged_mqa_logits_gfx1250 import (
    _ints,
    _lds_load,
    _load,
    _mul_shift,
    _products,
    _scalar_load,
    _stay,
    _undefined,
)

HEADS = 32
PAGE_KEYS = 64
TILE_KEYS = 4 * PAGE_KEYS
WAVES = 4
BLOCK_ROWS = 2 * WAVES
TABLE_BLOCKS = 512  # `cut` has room for so many
_WAVE = 32
# A page in LDS: 16 rows of 4 keys, behind each its 4 scales, 4 factors and 4 zeros.
_KEYS, _GAP = 256, 48
_ROW = _KEYS + _GAP
_PAGE = 16 * _ROW
_SLOT = 4 * _PAGE
_SCRATCH = 256
_CODE_BYTES = 20 * 1024
_SWAP = 2  # head of the second row in a lane or register: that of the first ^ 2


def _signed(bits):
    return fx.Int32(bits - (1 << 32) if bits >> 31 else bits)


def _pairwise(values, op):
    """*op* over uniform values, as a tree: SALU instructions that do not wait."""
    while len(values) > 1:
        rest = values[len(values) // 2 * 2 :]
        pairs = zip(values[::2], values[1::2])
        values = [opaque_sgpr_i32(op(a, b)) for a, b in pairs] + rest
    return values[0]


def _largest_byte(x):
    a = fx.max(x & fx.Uint32(255), (x >> fx.Uint32(8)) & fx.Uint32(255))
    b = fx.max((x >> fx.Uint32(16)) & fx.Uint32(255), x >> fx.Uint32(24))
    return fx.max(a, b)


def _power(exponent):
    """The float ``2 ** (exponent - 127)``."""
    return fx.Int32(exponent << 23).bitcast(fx.Float32)


def _opaque(vec, count):
    """*vec* in scalar registers, whose values LLVM does not know."""
    # FlyDSL has opaque_sgpr only for numbers.
    op = llvm_dialect.InlineAsmOp(
        res=T.vec(count, T.i32),
        operands_=[vec.ir_value()],
        asm_string="",
        constraints="=s,0",
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Vector(op.res)


def _tdm(at, addr, shape):
    low = fx.Int32(addr)
    high = fx.Int32(addr >> fx.Int64(32)) & fx.Int32(0x01FFFFFF)
    where = _ints([fx.Int32(1), at, low, high | fx.Int32(2 << 30)]).ir_value()
    tensor_load(where, shape.ir_value())


def _relu(a, b):
    """Two scores below 1 in FP16, the first one in the lower half: the conversion clamps
    them to 0..1, which is the relu."""
    pair = [v.to(fx.Float16) for v in (a, b)]
    pair = fx.Vector.from_elements(pair, fx.Float16)
    zero, one = (fx.Vector.filled(2, v, fx.Float16) for v in (0.0, 1.0))
    pair = fx.minnumf(fx.maxnumf(pair, zero, fastmath="nnan"), one, fastmath="nnan")
    return pair.bitcast(fx.Int32)[0]


def _perm(a, b, select):
    """Bytes of *b* (0 to 3), of *a* (4 to 7) or zeros (12), chosen by those of *select*."""
    # FlyDSL has no typed byte permute.
    args = [a.ir_value(), b.ir_value(), fx.Int32(select).ir_value()]
    return fx.Int32(
        llvm_dialect.call_intrinsic(T.i32, "llvm.amdgcn.perm", args, [], [])
    )


def _asm(text, *operands, kinds=None):
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=[v.ir_value() for v in operands],
        asm_string=text,
        constraints=",".join(["=v", *(kinds or "v" * len(operands))]),
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def _pk_max3(a, b, c):
    # LLVM has no pattern for the packed maximum of three.
    return _asm("v_pk_max3_u16 $0, $1, $2, $3", a, b, c)


def _of_partner(a, b, take_b, mask):
    """*b* in the lanes of the mask *take_b*, else *a* of lane ``l ^ mask``."""
    # LLVM takes two instructions, a move with DPP and a select.
    dpp = f"row_xmask:{mask} row_mask:0xf bank_mask:0xf bound_ctrl:1"
    text = f"v_cndmask_b32_e64_dpp $0, $1, $2, $3 {dpp}"
    return _asm(text, a, b, take_b, kinds="vvs")


def _relative_scales(raw, result):
    """The scales of two keys relative to the largest of each, and 2 to its exponent, are
    appended to *result*. Gives what each instruction computes."""
    pairs = []
    for b in range(4):
        pairs.append(_perm(raw[1], raw[0], 0x0C040C00 + 0x00010001 * b))
        yield pairs[-1:]
    most = _pk_max3(*pairs[:3])
    yield [most]
    most = pk_max_u16(most, pairs[3])
    yield [most]
    each = []
    for j in range(2):
        each.append(_perm(most, most, 0x02020202 * j))
        yield each[-1:]
    factors = [most << fx.Int32(23), most << fx.Int32(7)]
    yield factors
    less = [raw[j] - each[j] for j in range(2)]
    yield less
    factors[1] = factors[1] & fx.Int32(0x7F800000)
    yield factors[1:]
    scaled = [v + fx.Int32(0x7F7F7F7F) for v in less]
    result += scaled + factors
    yield scaled


# Two steps of the pipeline, see `_Pipeline.run`: an even one, an odd one, an odd one that
# also computes the scales of the next tile, and the end behind the last tile.
EVEN = "L 2 A 4 M 4 N p 2 q 3 s 1"
ODD = "W p 2 q 3 s 3 h 8"
BUSY = "W p 2 q 2 s x2 h x10"
DRAIN = "s A 5 M 5 N 6 s A M N"


def _four(vec):
    return fx.Vector.from_elements([vec[j] for j in range(4)], fx.Float32)


def _two(a, b):
    return fx.Vector.from_elements([a, b], fx.Float32)


def _head_sum(sums, weights, scores, index):
    # FlyDSL has no typed sparse product.
    return fx.Vector(
        raw_rocdl.swmmac_f32_16x16x64_f16_(
            T.vec(8, T.f32),
            weights.ir_value(),
            scores.ir_value(),
            sums.ir_value(),
            index.ir_value(),
        )
    )


class _Pipeline:
    """The scores of a wave over steps of two rows times 16 keys: two products, 16
    conversions, one sum over the heads. The sums run two steps behind the products."""

    def __init__(self, products, matrices, index, row_factor, before):
        self.multiply, self.matrices, self.index = products, matrices, index
        self.row_factor = row_factor
        a, b, packed, done, factor, zeros = before
        self.products = {-1: (a, b)}
        self.packed = {-2: [packed[j] for j in range(16)]}
        self.pairs, self.factors = {}, {-1: factor}
        self.done = done  # the sum behind which A, M and N come next
        self.scored = -2  # half pages with A, M and N behind them
        self.zeros, self.total = {-2: zeros}, None
        self.multiplied, self.summed, self.converted = 0, -2, -16

    def convert(self, count):
        new = []
        for _ in range(count):
            step, at = self.converted // 16, self.converted % 16
            a, b = self.products[step]
            self.packed.setdefault(step, []).append(_relu(a[at], b[at ^ _SWAP]))
            self.converted += 1
            new.append(self.packed[step][-1])
        hold_vgprs(new)

    def add_heads(self):
        step = self.summed
        if step % 2 == 0:
            rest = _undefined(4).bitcast(fx.Float32)
            total = [v[j] for v in (self.zeros[step], rest) for j in range(4)]
            self.total = fx.Vector.from_elements(total, fx.Float32)
        self.last = _ints(self.packed.pop(step))
        packed = self.last.bitcast(fx.Float16)
        self.total = _head_sum(self.total, self.matrices[step % 2], packed, self.index)
        self.summed += 1
        if step % 2:
            self.done = self.total
        hold_vgprs([self.total])

    def run(self, order, events=None, norm=None, store=None):
        for token in order.split():
            if token == "L":
                events(self.multiplied)
            elif token == "p":
                first = self.multiply(0, self.multiplied)
                hold_vgprs([first])
            elif token == "q":
                second = self.multiply(1, self.multiplied)
                hold_vgprs([second])
                self.products[self.multiplied] = first, second
                self.multiplied += 1
            elif token == "s":
                self.add_heads()
            elif token == "A":
                v = self.done
                self.pair = _two(v[0], v[1]) + _two(v[2], v[3])
                hold_vgprs([self.pair])
            elif token == "M":
                self.pair = self.pair * self.row_factor
                hold_vgprs([self.pair])
            elif token == "N":
                page, half = self.scored // 2, self.scored % 2
                self.scored += 1
                factor = self.factors[page]
                factor = _two(factor[2 * half], factor[2 * half + 1])
                self.pairs[page, half] = self.pair * factor
                hold_vgprs([self.pairs[page, half]])
            elif token == "h":  # else LLVM writes to registers of the sum too early
                hold_vgprs([self.last])
            elif token == "W":
                store(self.multiplied)
            elif token[0] == "x":
                for _ in range(int(token[1:])):
                    hold_vgprs(next(norm))
                    rocdl.sched_barrier(0)
                    self.convert(1)
                    rocdl.sched_barrier(0)
            else:
                self.convert(int(token))
            rocdl.sched_barrier(0)

    def page(self, page):
        low, high = self.pairs[page, 0], self.pairs[page, 1]
        return fx.Vector.from_elements([low[0], low[1], high[0], high[1]], fx.Float32)

    def state(self):
        """What the next tile needs of this one."""
        packed = _ints(self.packed[14])
        return (
            *self.products[15],
            packed,
            _four(self.done),
            self.factors[3],
            self.zeros[14],
        )


def make_mxfp4_mqa_logits_kernel():
    name = "mxfp4_mqa_logits"

    @flyc.kernel(name=name, known_block_size=[_WAVE * WAVES, 1, 1])
    def mqa_logits(
        query: fx.Int64,
        query_scale: fx.Int64,
        keys: fx.Int64,
        key_scale: fx.Int64,
        weights: fx.Int64,
        starts: fx.Int64,
        ends: fx.Int64,
        out: fx.Int64,
        query_stride: fx.Int32,
        weight_stride: fx.Int32,
        out_stride: fx.Int32,
        rows: fx.Int32,
        n_keys: fx.Int32,
        splits: fx.Int32,
        few: fx.Int32,
        more: fx.Int32,
        inverse: fx.Int32,
        size: fx.Int32,
    ):
        memory = fx.SharedAllocator().allocate(2 * _SLOT + WAVES * _SCRATCH).peek()
        lds = fx.Int32(fx.ptrtoint(memory.ptr))
        lane = fx.thread_idx.x & fx.Int32(_WAVE - 1)
        wave = fx.Int32(rocdl.wave_id()) & fx.Int32(WAVES - 1)
        in_half, half = lane & fx.Int32(15), lane >> fx.Int32(4)
        zero, one = fx.Int32(0), fx.Int32(1)
        last_row = rows - one
        blocks = (rows + fx.Int32(BLOCK_ROWS - 1)) >> fx.Int32(3)

        def signal():
            memory_order()
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            memory_order()

        def wait():
            memory_order()
            rocdl.s_barrier_wait(-1)
            memory_order()

        def lds_ptr(addr, align=4, dtype=T.i32):
            return fx.inttoptr(
                fx.PointerType.get(dtype, fx.AddressSpace.Shared, align), addr
            )

        def window_at(first_row):
            """Addresses of the first keys and ends of 8 rows that exist."""
            at = fx.min(first_row, rows - fx.Int32(BLOCK_ROWS))
            offset = fx.Int64(at) * fx.Int64(4)
            return [opaque_sgpr_i64(a + offset) for a in (starts, ends)]

        def ask_window(at):
            loads = [_scalar_load(a, BLOCK_ROWS) for a in at]
            _stay(loads)
            return loads

        def floors_of(first_row):
            """Lower bounds for the first keys: a row in front of the block sees nothing."""
            skip = first_row - fx.min(first_row, rows - fx.Int32(BLOCK_ROWS))
            nothing = fx.Int32(0x7FFFFFFF)
            floors = [
                (skip > fx.Int32(j)).select(nothing, zero)
                for j in range(BLOCK_ROWS - 1)
            ]
            return [*(opaque_sgpr_i32(v) for v in floors), zero]

        def window(loads, floors):
            """First key and end of the keys that a row of the block sees."""
            lows, highs = [], []
            for j in range_constexpr(BLOCK_ROWS):
                begin = fx.max(loads[0][j], floors[j])
                end = fx.min(loads[1][j], n_keys)
                sees = end > begin
                lows.append(opaque_sgpr_i32(sees.select(begin, n_keys)))
                highs.append(opaque_sgpr_i32(sees.select(end, zero)))
            low, high = _pairwise(lows, fx.min), _pairwise(highs, fx.max)
            return fx.min(low, high) & fx.Int32(-PAGE_KEYS), high

        def rate_of(pieces):
            # FlyDSL has no typed reciprocal estimate.
            rate = fx.Float32(rocdl.rcp(T.f32, pieces.to(fx.Float32)))
            rate = rocdl.readfirstlane(T.i32, rate.bitcast(fx.Int32))
            return opaque_sgpr_i32(fx.Int32(rate))

        def tiles_in(low, high):
            return (high - low + fx.Int32(TILE_KEYS - 1)) >> fx.Int32(8)

        def equal_share(tiles, piece, pieces, rate):
            """(first tile, tiles) of a piece, the longer pieces first."""
            # Exact below 2^21, or one less without a rest: the same pieces.
            share = (tiles.to(fx.Float32) * rate.bitcast(fx.Float32)).to(fx.Int32)
            share = fx.Int32(rocdl.readfirstlane(T.i32, share.ir_value()))
            rest = tiles - share * pieces
            count = share + (piece < rest).select(one, zero)
            return piece * share + fx.min(piece, rest), count

        def fixed_share(tiles, piece):
            """The same with pieces of `size` tiles. A block with rows of two prompts can
            have more than `splits` of them: it gets longer pieces."""
            each = size
            if tiles > size * splits:
                mask = fx.Uint32(0x1FFFFF)  # a short division
                each = fx.Uint32(tiles + splits - one) & mask
                each = fx.Int32(each // (fx.Uint32(splits) & mask))
                each = fx.Int32(rocdl.readfirstlane(T.i32, each.ir_value()))
            return piece * each, fx.min(each, tiles - piece * each)

        def query_at(first_row):
            """Addresses of the values, scales and weights of two rows. A row past the last
            one repeats it."""
            bases = []
            for r in range_constexpr(2):
                row = fx.Int64(fx.min(first_row + fx.Int32(r), last_row))
                bases += [
                    query + row * fx.Int64(query_stride),
                    query_scale + row * fx.Int64(HEADS * 4),
                    weights + row * fx.Int64(weight_stride),
                ]
            return [opaque_sgpr_i64(base) for base in bases]

        def read_query(bases):
            """Scales, weights and values of two rows."""
            word_at = lane << fx.Int32(2)
            words_at = [word_at, word_at ^ fx.Int32(4 * _SWAP)]
            # Whole lines of the cache. Lane bit 3 is swapped with the register later.
            value_at = (lane & fx.Int32(7)) << fx.Int32(6)
            value_at = value_at | (lane & fx.Int32(8)) << fx.Int32(2)
            value_at = value_at | half << fx.Int32(4)
            values_at = [value_at, value_at ^ fx.Int32(64 * _SWAP)]
            rocdl.sched_barrier(0)
            loads = [_load(bases[3 * r + 1], words_at[r]) for r in range(2)]
            loads += [
                _load(bases[3 * r + 2], words_at[r], dtype=fx.Float32) for r in range(2)
            ]
            rocdl.sched_barrier(0)
            loads += [
                _load(bases[3 * r], values_at[r], 4, plus=512 * i)
                for r in range(2)
                for i in range(4)
            ]
            rocdl.sched_barrier(0)
            return tuple(loads)

        def arrange(loads):
            """The 16 values of a row as the products take them."""
            pairs = [
                (loads[2 * x][j], loads[2 * x + 1][j])
                for x in range(2)
                for j in range(4)
            ]
            upper = ballot((lane & fx.Int32(8)) != zero)
            pairs = [
                (_of_partner(b, a, ~upper, 8), _of_partner(a, b, upper, 8))
                for a, b in pairs
            ]
            return _ints(
                [
                    pairs[4 * x + j][y]
                    for x in range(2)
                    for y in range(2)
                    for j in range(4)
                ]
            )

        def cut():
            """(1 if there is one, block, number in the block, pieces of the block) for the
            piece of this group if the windows have different lengths. A block with x tiles
            behind its first gets 1 + floor(x r) pieces, r the same for all blocks, so no
            piece is much longer than 1 / r tiles. Four values of r are tried at once and
            the largest is taken whose pieces fit into the groups. The last one always
            fits. Every group makes the same tables, so each piece is taken once."""
            table = lds + fx.Int32(_SLOT)
            sums = table + fx.Int32(16 * TABLE_BLOCKS)
            # A wave does 32 blocks in a turn, and only the turns that have some.
            vectors = (blocks + fx.Int32(_WAVE - 1)) >> fx.Int32(5)
            turns = TABLE_BLOCKS // (WAVES * _WAVE)

            def has(j):
                return wave + fx.Int32(WAVES * j) < vectors

            def number(j):
                return (wave + fx.Int32(WAVES * j)) * fx.Int32(_WAVE) + lane

            def word(addr):
                return fx.Int32(fx.ptr_load(lds_ptr(addr), result_type=fx.Int32))

            def ask(j):
                row = fx.min(number(j), blocks - one) * fx.Int32(BLOCK_ROWS)
                end_row = fx.min(row + fx.Int32(BLOCK_ROWS - 1), last_row)
                begin = _load(starts, row * fx.Int32(4))
                return begin, _load(ends, end_row * fx.Int32(4))

            def ask_from(j):
                """First keys and ends of the blocks of turn *j* and the ones behind it."""
                if const_expr(j == turns):
                    return ()
                nothing = (zero,) * (2 * (turns - j))
                return (*ask(j), *ask_from(j + 1)) if has(j) else nothing

            def beyond(j, begin, end):
                """Tiles of a block behind its first."""
                tiles = tiles_in(begin & fx.Int32(-PAGE_KEYS), end)
                return (number(j) < blocks).select(fx.max(tiles, one) - one, zero)

            edges = ask_from(0)
            tiles = [beyond(j, *edges[2 * j : 2 * j + 2]) for j in range(turns)]
            own = zero
            for x in tiles:
                own = own + x
            fx.ptr_store(own, lds_ptr(sums + number(0) * fx.Int32(4)))
            signal()
            wait()
            total = zero
            for w in range_constexpr(WAVES):
                total = total + word(sums + fx.Int32(128 * w) + lane * fx.Int32(4))
            total = readlane(wave_scan(total, lane), 31)
            # One round of groups, two from 24 tiles per place on. The host only knows an
            # upper bound of the work.
            two = total + blocks >= splits * fx.Int32(24)
            groups = splits * two.select(fx.Int32(2), one)
            groups = fx.min(few * blocks + more, groups)

            def fill_from(j, rates):
                """The pieces of the blocks, summed over 32 of them, for each rate."""
                if const_expr(j < turns):  # noqa: SIM102
                    if has(j):
                        x = tiles[j].to(fx.Float32)
                        for q in range_constexpr(4):
                            count = one + (x * rates[q]).to(fx.Int32)
                            count = (number(j) < blocks).select(count, zero)
                            at = number(j) + fx.Int32(TABLE_BLOCKS * q)
                            at = lds_ptr(table + at * fx.Int32(4))
                            fx.ptr_store(wave_scan(count, lane), at)
                        fill_from(j + 1, rates)

            def fitting(q):
                """The first table with few enough pieces: its address, the pieces of 32
                blocks a lane, their sums up to this lane, all of them."""
                at = table + fx.Int32(4 * TABLE_BLOCKS * q)
                each = word(at + lane * fx.Int32(128) + fx.Int32(124))
                each = (lane < vectors).select(each, zero)
                upto = wave_scan(each, lane)
                every = readlane(upto, 31)
                if const_expr(q == 3):
                    return at, each, upto, every
                return (at, each, upto, every) if every <= groups else fitting(q + 1)

            def own_piece():
                extra = fx.min(groups - blocks, total).to(fx.Float32)
                per_tile = fx.max(total, one).to(fx.Float32)
                per_tile = fx.Float32(rocdl.rcp(T.f32, per_tile))
                rates = []
                for part in (0.6, 0.45, 0.25, 0.0):
                    rate = extra + blocks.to(fx.Float32) * fx.Float32(part)
                    rate = fx.minnumf(rate * per_tile, fx.Float32(1.0))
                    rates.append(rate if part else rate * fx.Float32(0.999999))
                fill_from(0, rates)
                signal()
                wait()
                at, each, upto, every = fitting(0)
                before = upto - each
                vector = popcount(ballot((lane < vectors) & (before <= group))) - one
                base = readlane(before, vector)
                mine = vector * fx.Int32(_WAVE) + lane
                last = word(at + mine * fx.Int32(4))
                first = word(at + fx.max(mine - one, zero) * fx.Int32(4))
                first = (lane > zero).select(first, zero)
                found = popcount(ballot((mine < blocks) & (base + first <= group)))
                begin = readlane(first, found - one)
                return (
                    (group < every).select(one, zero),
                    vector * fx.Int32(_WAVE) + found - one,
                    group - base - begin,
                    readlane(last, found - one) - begin,
                )

            nothing = zero, zero, zero, one
            return own_piece() if group < groups else nothing

        def page_shape(there):
            """The half of a descriptor that says how 16 rows of 4 keys lie, *there* of
            them exist. The others become zeros."""
            shape = [1 << 20 | 5 << 22 | (_GAP // 4 - 1) << 25, _KEYS << 16, None]
            shape += [_KEYS << 16, 16, _KEYS, 1 << 16, 0]
            return _ints([there << 16 if v is None else fx.Int32(v) for v in shape])

        def load_page(slot, first_key):
            """The keys from *first_key* on, a quarter of a tile, and their scales, to this
            wave's place in a slot. Zeros behind the last key."""
            left = n_keys - first_key
            if left > zero:
                page = lds + fx.Int32(slot) + wave * fx.Int32(_PAGE)
                there = fx.min((left + fx.Int32(3)) >> fx.Int32(2), fx.Int32(16))
                source = keys + fx.Int64(first_key) * fx.Int64(64)
                _tdm(page, source, page_shape(there))
                there = fx.min(left << 2, fx.Int32(256))
                shape = [1 << 20 | 1 << 22 | ((_ROW - 16) // 4 - 1) << 25, None]
                shape += [1 << 16, 256 << 16, 1, 256, 1 << 16, 0]
                shape = [there << 16 if v is None else fx.Int32(v) for v in shape]
                source = key_scale + fx.Int64(first_key) * fx.Int64(4)
                _tdm(page + fx.Int32(_KEYS), source, _ints(shape))

        def score(first_row, first_key, tiles, loads):
            # The first tile. Everything waits for it, so its scales do not go through LDS
            # and nothing else is computed before its loads.
            page = fx.min(first_key + wave * fx.Int32(PAGE_KEYS), last_page)
            left = n_keys - page
            source = opaque_sgpr_i64(key_scale + fx.Int64(page) * fx.Int64(4))
            limit = (left - one) << fx.Int32(2)
            pair_offsets = [fx.min(v, limit) for v in pair_offset]
            there = fx.min((left + fx.Int32(3)) >> fx.Int32(2), fx.Int32(16))
            key_scales = [_load(source, v) for v in pair_offsets]
            shape = fx.Vector.from_elements(
                [there << 16 if j == 2 else first_shape[j] for j in range(8)],
                fx.Int32,
            )
            _tdm(own_page, keys + fx.Int64(page) * fx.Int64(64), shape)
            rocdl.sched_barrier(0)

            target = fx.Int64(fx.min(first_row, last_row)) * fx.Int64(out_stride)
            target = target + fx.Int64(first_key)
            target = _buffer_ptr(out + target * fx.Int64(4), T.f32, 16)
            scales, factors = loads[:2], loads[2:4]
            values = [loads[4:8], loads[8:12]]
            scratch = lds + fx.Int32(2 * _SLOT) + wave * fx.Int32(_SCRATCH)

            # Scales relative to the largest of a head, so every score is below 1.
            # Weights relative to the largest of a row, in two FP16 parts.
            query_scales, row_factors = [], []
            for r in range_constexpr(2):
                s = fx.Uint32(scales[r])
                most = fx.Int32(_largest_byte(s))
                scaled = zero
                for j in range_constexpr(4):
                    byte = fx.Int32((s >> fx.Uint32(8 * j)) & fx.Uint32(255))
                    byte = fx.max(byte - most + fx.Int32(114), zero)
                    scaled = scaled | byte << fx.Int32(8 * j)
                query_scales.append(scaled)
                weight = factors[r] * _power(fx.min(most + fx.Int32(13), fx.Int32(254)))
                bits = weight.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)
                for bit in (1, 2, 4, 8):
                    bits = fx.max(bits, row_xor(bits, bit))
                bits = fx.max(bits, other_half(bits))
                exponent = fx.max(bits >> fx.Int32(23), one)
                row_factors.append(_power(exponent))
                weight = weight * _power(fx.Int32(254) - exponent)
                high = weight.to(fx.Float16)
                low = (weight - high.to(fx.Float32)).to(fx.Float16)
                for part, value in enumerate((high, low)):
                    head = lane ^ fx.Int32(_SWAP * r)
                    at = scratch + fx.Int32(128 * r + 64 * part) + head * fx.Int32(2)
                    fx.ptr_store(value, lds_ptr(at, 2, T.f16))
            memory_order()
            rocdl.s_wait_dscnt(0)
            memory_order()
            # Rows of the sparse matrix: 0 and 2 (in the other one 1 and 3) have the two
            # parts of the weights of the first row, 8 more those of the second.
            place = in_half & fx.Int32(7)
            at = (in_half >> fx.Int32(3)) * fx.Int32(128)
            at = at + ((place >> one) & one) * fx.Int32(64)
            at = scratch + at + half * fx.Int32(16)
            parts = [_lds_load(at + fx.Int32(32 * i), 4) for i in range(2)]
            matrices = []
            for odd in range_constexpr(2):
                mine = (place & fx.Int32(5)) == fx.Int32(odd)
                words = [mine.select(p[j], zero) for p in parts for j in range(4)]
                matrices.append(_ints(words).bitcast(fx.Float16))
            index = (in_half < fx.Int32(8)).select(
                _signed(0x88888888), _signed(0xDDDDDDDD)
            )
            row_factor = (half == zero).select(row_factors[0], row_factors[1])
            row_factor = _two(row_factor, row_factor)
            queries = [arrange(v) for v in values]
            hold_vgprs(queries)
            hold_vgprs(matrices)
            hold_vgprs(query_scales)
            hold_sgprs([source])  # else the next address waits for the load

            row_at = lds + in_half * fx.Int32(_ROW)  # of the page's scales, factors
            keys_at = row_at + half * fx.Int32(16)
            pair_at = (lane >> one) * fx.Int32(_ROW) + (lane & one) * fx.Int32(8)
            pair_at = lds + pair_at + wave * fx.Int32(_PAGE)
            second = first_row + one < rows
            out_at = half * second.select(out_stride, zero) + in_half * fx.Int32(4)

            def read_scales(slot):
                raw = _lds_load(pair_at + fx.Int32(slot + _KEYS), 2)
                return [raw[0], raw[1]]

            def write_scales(slot, scaled):
                """The relative scales of the two keys of this lane, their factors."""
                for j in range_constexpr(2):
                    memory_order()  # two stores: their addresses are constants
                    at = pair_at + fx.Int32(slot + _KEYS + 16 * j)
                    fx.ptr_store(_ints(scaled[2 * j : 2 * j + 2]), lds_ptr(at, 8))

            def store(key, logits):
                """*key*: the first one of the page, from the first one of the block."""
                left = n_keys - first_key - key

                def store_keys(values, i=0):
                    count = len(values)
                    atom = fx.make_copy_atom(rocdl.BufferCopy(32 * count), fx.Float32)
                    reg = fx.make_rmem_tensor(count, fx.Float32)
                    values = fx.Vector.from_elements(values, fx.Float32)
                    fx.memref_store_vec(values, reg)
                    view = fx.make_view(target + out_at, fx.make_layout(count, 1))
                    fx.copy(atom, reg, view, soffset=key + fx.Int32(i))

                def has(i):
                    """Key *i* of this lane exists. The sum is scalar: in a vector register
                    it would live through the whole loop."""
                    rows_of_page = (left - fx.Int32(i)) * fx.Int32(_ROW // 4)
                    return opaque_sgpr_i32(lds + rows_of_page) > row_at

                values = [logits[i] for i in range(4)]
                part = unlikely(left < fx.Int32(PAGE_KEYS))
                if part:
                    if has(3):
                        store_keys(values)
                    elif has(0):  # the lane with the last key
                        for i in range_constexpr(3):
                            if has(i):
                                store_keys([values[i]], i)
                else:
                    store_keys(values)

            def chunk(slot, i):
                """The keys of step *i*."""
                at = slot + (i >> 2) * _PAGE + (i & 3) * 64
                a, b = (_lds_load(keys_at + fx.Int32(at + 32 * j), 4) for j in range(2))
                return _ints([v[j] for v in (a, b) for j in range(4)])

            def page_scales(slot, page):
                return _lds_load(row_at + fx.Int32(slot + page * _PAGE + _KEYS), 4)

            def lower_priority(behind, change_at):
                """The hardware prefers the oldest wave, so the waves of a SIMD would end
                one after the other. The priority falls when a half, a quarter and an
                eighth of the tiles are left. Gives the next time."""
                if unlikely(behind == change_at):
                    if behind == (tiles >> one) - one:
                        rocdl.s_setprio(2)
                        change_at = (tiles >> fx.Int32(2)) - one
                    elif behind == (tiles >> fx.Int32(2)) - one:
                        rocdl.s_setprio(1)
                        change_at = (tiles >> fx.Int32(3)) - one
                    else:
                        rocdl.s_setprio(0)
                return change_at

            def score_tile(tile, slot, keys_0, keys_1, key_scales, *before):
                behind = tiles - one - tile
                other = _SLOT - slot
                chunks, scale_of = {0: keys_0, 1: keys_1}, {0: key_scales}
                raw, scaled, written = [], [], []

                def multiply(r, i):
                    return _products(
                        queries[r].ir_value(),
                        chunks[i].ir_value(),
                        query_scales[r].ir_value(),
                        scale_of[i >> 2][i & 3].ir_value(),
                        0,
                    )

                line = _Pipeline(multiply, matrices, index, row_factor, before)

                def events(i):
                    """Everything between LDS, memory and registers in front of the even
                    step *i*. Loads are for the steps i + 2 and i + 3."""
                    memory_order()
                    rocdl.s_wait_dscnt(0)  # else LLVM waits in front of each product
                    memory_order()
                    if const_expr(i == 0):
                        wait()  # nobody reads the other slot any more
                        if behind > zero:
                            next_tile = first_key + (tile + one) * fx.Int32(TILE_KEYS)
                            load_page(other, next_tile + wave * fx.Int32(PAGE_KEYS))
                    if const_expr(i == 10):
                        memory_order()
                        tensor_wait(0)
                        memory_order()
                        raw.append(read_scales(other))
                    if const_expr(i == 12):
                        write_scales(other, scaled)
                    if const_expr(i == 14):
                        rocdl.s_barrier_signal(-1)
                        wait()  # the next tile is there
                        rocdl.s_barrier_signal(-1)  # this wave has read all of its tile
                        memory_order()
                    page = i >> 2
                    if const_expr(i % 4 == 2 and page < 3 or i == 12):
                        at = row_at + fx.Int32(slot + page * _PAGE + _KEYS + 16)
                        line.factors[page] = _lds_load(at, 4).bitcast(fx.Float32)
                    if const_expr(i % 4 == 2):
                        there, g = (slot, page + 1) if i < 14 else (other, 0)
                        scale_of[page + 1] = page_scales(there, g)
                    line.zeros[i] = _lds_load(zeros_at, 4).bitcast(fx.Float32)
                    for j in range_constexpr(i + 2, i + 4):
                        chunks[j] = chunk(slot if j < 16 else other, j & 15)

                def write(i):
                    """The scores of the page before, in step 3 of a page."""
                    if const_expr(i % 4 == 3):
                        page = (i >> 2) - 1
                        key = tile * fx.Int32(TILE_KEYS) + fx.Int32(page * PAGE_KEYS)
                        logits = line.page(page)
                        if const_expr(page >= 0):
                            store(key, logits)
                        else:
                            if tile > zero:
                                store(key, logits)
                        written.append(logits)
                    if const_expr(i % 4 == 1 and len(written) > 0):
                        hold_vgprs(written[-1:])

                def norms():
                    yield from _relative_scales(raw[0], scaled)

                norm = norms()
                for pair in range_constexpr(8):
                    line.run(EVEN, events)
                    line.run(BUSY if pair == 5 else ODD, None, norm, write)
                after = line.state()
                if unlikely(behind == zero):
                    finish(tile, after)
                return (chunks[16], chunks[17], scale_of[4], *after)

            def finish(tile, state):
                """The scores of the last page."""
                line = _Pipeline(None, matrices, index, row_factor, state)
                line.run(DRAIN)
                key = tile * fx.Int32(TILE_KEYS) + fx.Int32(3 * PAGE_KEYS)
                store(key, line.page(-1))

            # One register for these addresses and those of the scales and factors.
            zeros_at = row_at + fx.Int32(_KEYS + 32)
            hold_vgprs([keys_at, row_at, pair_at, out_at, row_factor, index])
            fx.ptr_store(_ints([zero] * 4), lds_ptr(zeros_at, 16))
            scaled = []
            list(_relative_scales(key_scales, scaled))
            write_scales(0, scaled)
            memory_order()
            tensor_wait(0)
            memory_order()
            signal()
            wait()
            keys_0, keys_1, key_scales = chunk(0, 0), chunk(0, 1), page_scales(0, 0)
            a, b = (_undefined(16).bitcast(fx.Float32) for _ in range(2))
            packed = _undefined(16)
            done, factor = (_undefined(4).bitcast(fx.Float32) for _ in range(2))
            rocdl.s_barrier_signal(-1)  # for the wait in step 0
            memory_order()
            zeros = _lds_load(zeros_at, 4).bitcast(fx.Float32)
            change_at = (tiles >> one) - one

            def turn(i, change_at, *state):
                """Two tiles, so every address in LDS is a constant."""
                change_at = lower_priority(tiles - one - i, change_at)
                state = score_tile(i, 0, *state)
                if i + one < tiles:
                    change_at = lower_priority(tiles - fx.Int32(2) - i, change_at)
                    state = score_tile(i + one, _SLOT, *state)
                return change_at, *state

            state = (
                change_at,
                keys_0,
                keys_1,
                key_scales,
                a,
                b,
                packed,
                done,
                factor,
                zeros,
            )
            for i in range(0, tiles, 2, unroll=1):
                state = turn(fx.Int32(i), *state)

        rocdl.s_setprio(3)
        group = fx.block_idx.x
        piece = _mul_shift(group, fx.Uint32(inverse))
        block = group - piece * blocks
        pieces = few + (block < more).select(one, zero)
        first_row = (blocks - one - block) * fx.Int32(BLOCK_ROWS)
        edge = opaque_sgpr_i64(starts + fx.Int64(last_row) * fx.Int64(4))
        at = window_at(first_row)
        rocdl.sched_barrier(0)
        edges = [_scalar_load(starts), _scalar_load(edge)]
        _stay(edges)
        asked = ask_window(at)
        rocdl.sched_barrier(0)
        prefetch_long_code(_CODE_BYTES)
        rocdl.sched_barrier(0)
        # The rows of the query are the same for every window, so their loads go out now.
        # With pieces of a fixed size a later piece may have no work, and a group that ends
        # makes room only when its loads are there.
        bases = query_at(first_row + wave * fx.Int32(2))
        late = (size > zero) & (piece > zero)
        s0, s1, f0, f1 = zero, zero, fx.Float32(0.0), fx.Float32(0.0)
        a0, a1, a2, a3, b0, b1, b2, b3 = (_undefined(4) for _ in range(8))
        if ~late:
            s0, s1, f0, f1, a0, a1, a2, a3, b0, b1, b2, b3 = read_query(bases)
        floors = floors_of(first_row)
        rate = rate_of(pieces)
        last_page = opaque_sgpr_i32((n_keys - one) & fx.Int32(-PAGE_KEYS))
        own_page = opaque_sgpr_i32(lds + wave * fx.Int32(_PAGE))
        first_shape = _opaque(page_shape(fx.Int32(16)), 8)
        # -1 or 0: `late`, and that the shares depend on whether there are several prompts.
        always = opaque_sgpr_i32(late.select(fx.Int32(-1), zero))
        by_prompts = opaque_sgpr_i32((size != zero).select(fx.Int32(-1), zero))
        pair_offset = [lane * fx.Int32(8) + fx.Int32(4 * j) for j in range(2)]
        hold_vgprs(pair_offset)
        rocdl.sched_barrier(0)
        # Rows of one prompt: equal shares are best, also while the window grows.
        apart = edges[0] ^ edges[1]  # 0: all rows belong to one prompt
        hold_sgprs([edge, *at, *bases])  # else the loads above wait for each other
        low, high = window(asked, floors)
        first, count = equal_share(tiles_in(low, high), piece, pieces, rate)
        count = (piece < pieces).select(count, zero)
        if unlikely((apart & by_prompts | always) != zero):
            uneven = apart != zero
            if uneven & (size < zero):
                live, block, piece, pieces = cut()
                count = zero
                if live != zero:
                    first_row = block * fx.Int32(BLOCK_ROWS)
                    at = window_at(first_row)
                    bases = query_at(first_row + wave * fx.Int32(2))
                    rocdl.sched_barrier(0)
                    asked = ask_window(at)
                    s0, s1, f0, f1, a0, a1, a2, a3, b0, b1, b2, b3 = read_query(bases)
                    floors, rate = floors_of(first_row), rate_of(pieces)
                    rocdl.sched_barrier(0)
                    low, high = window(asked, floors)
                    tiles = tiles_in(low, high)
                    first, count = equal_share(tiles, piece, pieces, rate)
            else:
                if uneven:
                    first, count = fixed_share(tiles_in(low, high), piece)
                if late & (count > zero):
                    s0, s1, f0, f1, a0, a1, a2, a3, b0, b1, b2, b3 = read_query(bases)
        if count > zero:
            score(
                first_row + wave * fx.Int32(2),
                low + first * fx.Int32(TILE_KEYS),
                count,
                (s0, s1, f0, f1, a0, a1, a2, a3, b0, b1, b2, b3),
            )

    @flyc.jit
    def launch(
        query: fx.Int64,
        query_scale: fx.Int64,
        keys: fx.Int64,
        key_scale: fx.Int64,
        weights: fx.Int64,
        starts: fx.Int64,
        ends: fx.Int64,
        out: fx.Int64,
        query_stride: fx.Int32,
        weight_stride: fx.Int32,
        out_stride: fx.Int32,
        rows: fx.Int32,
        n_keys: fx.Int32,
        splits: fx.Int32,
        few: fx.Int32,
        more: fx.Int32,
        inverse: fx.Int32,
        size: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mqa_logits(
            query,
            query_scale,
            keys,
            key_scale,
            weights,
            starts,
            ends,
            out,
            query_stride,
            weight_stride,
            out_stride,
            rows,
            n_keys,
            splits,
            few,
            more,
            inverse,
            size,
            value_attrs={"llvm.passthrough": attributes},
        ).launch(grid=(groups, 1, 1), block=(_WAVE * WAVES, 1, 1), stream=stream)

    # LLVM takes the sparse product for a call that may read the implicit arguments, and
    # gives them the registers of ours.
    unused = ("dispatch-ptr", "queue-ptr", "dispatch-id", "implicitarg-ptr")
    attributes = [f"amdgpu-no-{name}" for name in unused]
    # The launch has no clusters. LLVM reads the group from a register if it knows that.
    attributes.append(["amdgpu-cluster-dims", "0,0,0"])
    launch.func.__name__ = f"launch_{name}"
    launch.compile_hints["waves_per_eu"] = "4,4"
    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        "vectorize-slp": False,
        "structurizecfg-skip-uniform-regions": True,  # plain branches
    }
    return launch
