# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 MQA logits over paged MXFP4 keys, for 1 to 8 query rows per request.

``out[row, key] = sum(relu(q[row, head] . keys[key]) * weights[row, head])`` over 32
heads, in fp32 and in the order of the Triton kernel, so the bits are the same.

A block is a wave per two rows, and all its rows are of one request: they share the
loads of the keys. How the pages of 64 keys are cut into blocks:

* ``BY_REQUEST``: every request into the same number of pieces. For equal lengths.
* ``BY_PAGES``: all pieces have the same size. A block looks at the lengths of all
  requests, a request a lane, and finds its piece with a prefix sum. The grid depends
  on the number of requests and on the longest length allowed, so a captured graph
  serves all lengths.
* ``UNEVEN``: as ``BY_PAGES``, for requests with different numbers of rows.

A piece is worked off in chunks of a page a wave. LDS is a ring of four chunks: a slot
is free again when all waves have read it. A piece of one chunk only, as nearly all are
with short contexts, has shorter code of its own. All waves of a block pass the same
number of barriers, and no block waits for another one.
"""

from functools import reduce

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..comm.transport import _buffer_ptr, _global_ptr
from ..gfx1250_ops import (
    hold_sgprs,
    hold_vgprs,
    memory_order,
    opaque_sgpr_i32,
    opaque_sgpr_i64,
    other_half,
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

BY_REQUEST, BY_PAGES, UNEVEN = range(3)
MAX_ROWS = 8
PASS_REQUESTS = 32  # requests that a block looks at in one pass, one a lane
PASSES = (1, 2, 4)

HEADS = 32
PAGE_KEYS = 64
PAGE_BYTES = PAGE_KEYS * 68  # 128 FP4 values and 4 scales a key, all scales at the end
QUERY_BYTES = HEADS * 64  # a row: 128 FP4 values a head
_WAVE = 32
# In LDS a page has 16 rows of 4 keys, then a row with the 64 scales. The gap behind
# every row keeps the lanes on different banks.
_ROW, _GAP = 256, 16
_SLOT = 17 * (_ROW + _GAP)
_CHUNKS = 4
_LINE = 32  # i32 in a line of the cache
# Upper bound of the code that is worth a prefetch: up to the end of the main loop.
_CODE_BYTES = {BY_REQUEST: 12 * 1024, BY_PAGES: 12 * 1024, UNEVEN: 20 * 1024}


def _ints(values):
    return fx.Vector.from_elements(values, fx.Int32)


def _clamp(value, low, high):
    return fx.max(fx.min(value, high), low)


def _scalar_load(addr, count=1):
    """*count* i32 from a uniform address, which no kernel writes, in scalar registers."""
    # FlyDSL has no constant address space.
    ptr = llvm_dialect.PointerType.get(address_space=4)
    ptr = llvm_dialect.inttoptr(ptr, addr.ir_value())
    kind = T.i32 if count == 1 else T.vec(count, T.i32)
    value = llvm_dialect.load(kind, ptr, alignment=4, invariant=True)
    return fx.Int32(value) if count == 1 else fx.Vector(value)


def _load(base, offset, count=None, dtype=fx.Int32, plus=0):
    """*count* values at *base* plus *offset* bytes of this lane plus *plus* bytes."""
    addr = base + fx.Int64(fx.Uint32(offset)) + fx.Int64(plus)
    align = 16 if count == 4 else 4
    ptr = _global_ptr(addr, dtype.ir_type, align)
    if count is None:
        return fx.generic_load(ptr, dtype=dtype)
    return fx.generic_load(ptr, dtype=dtype, count=count)


def _stay(values):
    """Keep the loads of uniform *values* in this block, without a wait for them. LLVM moves
    a load into the branch that uses it, which is later."""
    # FlyDSL has no typed fake use.
    for value in values:
        llvm_dialect.call_intrinsic(None, "llvm.fake.use", [value.ir_value()], [], [])


def _prefetch(addr):
    """Ask for what is at the uniform *addr* without waiting for it."""
    # FlyDSL has no typed data prefetch.
    ptr = llvm_dialect.PointerType.get(address_space=1)
    ptr = llvm_dialect.inttoptr(ptr, addr.ir_value())
    more_lines = fx.Int32(0).ir_value()
    llvm_dialect.call_intrinsic(
        None, "llvm.amdgcn.s.prefetch.data.p1", [ptr, more_lines], [], []
    )


def _asm(lines):
    """Assembler text: FlyDSL has neither labels nor a prefetch of code by its address."""
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="\n".join(lines),
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


def _code_of(name):
    """The code of *name* begins here. LLVM can copy a block: the first one counts."""
    _asm([f".ifndef .L{name}", f".L{name}:", ".endif"])


def _prefetch_code_of(name, lines):
    """Ask for *lines* lines of 128 bytes from the code of *name* on, or up to the end of
    the kernel. As in ``prefetch_long_code`` the assembler computes the two words."""
    here, most = f".Lask_{name}", lines - 1
    there = f"(max(0,.Lfunc_end0-.L{name}-1)>>7)"
    count = f"({most}-max(0,{most}-{there}))"
    words = f"0xF404A000|({count}<<6), 0xF8000000|(.L{name}-{here}-8)"
    _asm([f"{here}:", f".long {words}"])


def _mul_shift(a, inverse):
    """``a / d`` for an unsigned *inverse* of ``2**32 / d``, rounded up."""
    product = fx.Uint64(fx.Uint32(a)) * fx.Uint64(inverse)
    return fx.Int32(product >> fx.Uint64(32))


def _prefix_sum(lane, value):
    """(sum over the lanes in front of this one, sum over all lanes)."""
    before, total = fx.Int32(0), value
    for bit in (1, 2, 4, 8, 16):
        partner = other_half(total) if bit == 16 else row_xor(total, bit)
        both = total + fx.Int32(partner)
        behind = (lane & fx.Int32(bit)) != fx.Int32(0)
        before = before + behind.select(both - total, fx.Int32(0))
        total = both
    return before, total


def _head_of(i):
    """The head in row *i* of the query matrix: its bits in another order. It puts the
    heads ``h`` and ``h + 16``, one of each chain of the sum, into two registers that
    follow each other, so relu and sum work on pairs as they come."""
    parts = (
        (i & fx.Int32(1)) << fx.Int32(4),
        i & fx.Int32(8),
        (i & fx.Int32(2)) << fx.Int32(1),
        (i & fx.Int32(4)) >> fx.Int32(1),
        i >> fx.Int32(4),
    )
    return reduce(lambda a, b: a | b, parts)


def _swap_bit(pairs, lane, bit):
    """Swap bit *bit* of the lane, one of the lower four, with the place in each pair of
    registers in *pairs*: lane ``l`` gets the register ``l >> bit & 1`` of the lanes with
    this bit clear and set."""
    clear = (lane & fx.Int32(1 << bit)) == fx.Int32(0)
    is_set = (lane & fx.Int32(1 << bit)) != fx.Int32(0)
    swapped = []
    for a, b in pairs:
        first = clear.select(a, row_xor(b, 1 << bit))
        second = is_set.select(b, row_xor(a, 1 << bit))
        swapped.append((first, second))
    return swapped


def _page_shape():
    """The half of a descriptor that is the same for all pages, in scalar registers. Else
    every load writes its eight words again, on the longest path of the launch."""
    rows = _SLOT // (_ROW + _GAP)
    # Bytes; a gap of 4 (3 + 1) i32 behind every 2 ** (3 + 5) bytes.
    shape = [1 << 20 | 5 << 22 | 3 << 25]
    shape += [_ROW << 16, rows << 16, _ROW << 16, rows, _ROW, 1 << 16, 0]
    op = llvm_dialect.InlineAsmOp(
        res=T.vec(8, T.i32),
        operands_=[_ints([fx.Int32(v) for v in shape]).ir_value()],
        asm_string="",
        constraints="=s,0",  # tied: an empty asm does not copy
        has_side_effects=False,
        is_align_stack=False,
    )
    return op.res


def _page_to_lds(at, addr, shape):
    """Load the page at *addr* to the LDS address *at*, a gap behind every row."""
    low = fx.Int32(addr)
    high = fx.Int32(addr >> fx.Int64(32)) & fx.Int32(0x01FFFFFF)
    high = high | fx.Int32(2 << 30)
    where = _ints([fx.Int32(1), at, low, high]).ir_value()
    tensor_load(where, shape)


def _largest(values):
    """The largest of uniform *values*. LLVM would take three at a time in vector registers,
    which takes longer than one after the other in scalar ones."""
    while len(values) > 1:
        rest = values[len(values) // 2 * 2 :]
        pairs = zip(values[::2], values[1::2])
        values = [opaque_sgpr_i32(fx.max(a, b)) for a, b in pairs] + rest
    return values[0]


def _lds_load(addr, count):
    ptr = fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4 * count)
    vec = fx.Vector.make_type(count, fx.Int32)
    return fx.ptr_load(fx.inttoptr(ptr, addr), result_type=vec)


def _products(query, keys, query_scale, key_scale, scale_row):
    """32 heads times the 16 keys of a wave: a key a lane of a half, heads 0 to 15 of
    the matrix in the lower lanes."""
    out = T.vec(16, T.f32)
    zero = fx.Vector.filled(16, 0.0, fx.Float32)
    return fx.Vector(
        rocdl.wmma_scale_f32_32x16x128_f4(
            out, query, keys, zero, query_scale, key_scale, scaleBType=scale_row
        )
    )


def _half_sums(products, links):
    """For each product the sum over the 16 heads of this half of the wave: two chains of
    eight *links*, with one rounding a link. The order in a chain fixes the bits. The
    chains of all products run side by side, so no link waits for the one before."""
    zero = fx.Vector.filled(2, 0.0, fx.Float32)
    totals = [None] * len(products)
    for i in range(8):
        for j, (product, weights) in enumerate(zip(products, links, strict=True)):
            pair = [product[2 * i], product[2 * i + 1]]
            pair = fx.Vector.from_elements(pair, fx.Float32)
            pair = fx.maxnumf(
                pair, zero, fastmath="nnan"
            )  # else a second max per value
            if i == 0:
                totals[j] = pair * weights[i]
            else:
                totals[j] = fmath.fma(pair, weights[i], totals[j])
    return totals


def _from_other_half(value):
    return other_half(value.bitcast(fx.Uint32)).bitcast(fx.Float32)


def _undefined(count):
    """A vector for a path on which nobody reads it: no code to fill it."""
    # FlyDSL has no typed undefined value.
    return fx.Vector(llvm_dialect.mlir_poison(T.vec(count, T.i32)))


def _per_wave(count, waves):
    """``ceil(count / waves)`` for a *count* that is not negative."""
    return fx.Int32(fx.Uint32(count + fx.Int32(waves - 1)) // fx.Uint32(waves))


def make_mxfp4_paged_mqa_logits_kernel(rows: int, split: int, passes: int = 1):
    """Launcher for requests of *rows* query rows, at most *rows* if *split* is
    ``UNEVEN``. ``BY_PAGES`` and ``UNEVEN``: up to ``passes * PASS_REQUESTS`` requests.

    Arguments: addresses of the keys, page tables, context lengths and first rows of the
    requests; ``2**32`` over the number of pieces of a request (``BY_REQUEST``) or of the
    launch, rounded up; the stride of the tables (i32), pages a table, blocks of the cache,
    logits a row, ``requests << 1 | every row has a length``; addresses of the queries,
    their scales, the weights and the logits; strides of the queries and pages (bytes) and
    of the logits (fp32); the grid.
    """
    if not 1 <= rows <= MAX_ROWS or passes not in PASSES:
        raise ValueError(f"no kernel for {rows} rows a request, {passes} passes")
    if (split == BY_REQUEST and passes > 1) or (split == UNEVEN and rows % 2):
        raise ValueError(f"no kernel for {split=}, {rows=}, {passes=}")
    waves = (rows + 1) // 2
    # Rows that a wave can have. Each number has its own copy of the code.
    row_counts = {0, 1, 2} if split == UNEVEN else {2 - rows % 2, min(rows, 2)}
    # A wave has `early` pages under way before its first chunk, the ones after the first
    # `at_once` when the first is there, and is `ahead` pages ahead later. More at once
    # would fill the memory with pages that nobody waits for.
    ahead, early, at_once = (3, 4, 2) if waves == 1 else (2, 2, 1)
    name = f"mxfp4_paged_mqa_logits_n{rows}_s{split}_p{passes}"

    @flyc.kernel(name=name, known_block_size=[_WAVE * waves, 1, 1])
    def paged_mqa_logits(
        keys: fx.Int64,
        tables: fx.Int64,
        lengths: fx.Int64,
        starts: fx.Int64,
        inverse: fx.Int64,
        table_stride: fx.Int32,
        pages: fx.Int32,
        blocks: fx.Int32,
        max_length: fx.Int32,
        meta: fx.Int32,
        query: fx.Int64,
        query_scale: fx.Int64,
        weights: fx.Int64,
        out: fx.Int64,
        query_stride: fx.Int64,
        page_stride: fx.Int32,
        out_stride: fx.Int32,
    ):
        memory = fx.SharedAllocator().allocate(_CHUNKS * waves * _SLOT).peek()
        lds = fx.Int32(fx.ptrtoint(memory.ptr))
        lane = fx.thread_idx.x & fx.Int32(_WAVE - 1)
        # The mask tells the compiler the range.
        wave = fx.Int32(0) if waves == 1 else fx.Int32(rocdl.wave_id()) & fx.Int32(3)
        in_half, half = lane & fx.Int32(15), lane >> fx.Int32(4)
        zero, one = fx.Int32(0), fx.Int32(1)
        # Else a request has one length, that of its last row.
        row_lengths = False if rows == 1 else (meta & one) != zero

        def read_query(request, first_row, count):
            """((FP4 values, scales, weights), the registers with their addresses) of the
            two rows of this wave, as they are in memory. Rows past the last one repeat
            it."""
            row_bytes = fx.Int64(HEADS * 4)
            bases = []
            for r in range_constexpr(2):
                at = wave * fx.Int32(2) + fx.Int32(r)
                if const_expr(split == UNEVEN or rows % 2 == 1):
                    at = _clamp(at, zero, count - one)
                row = first_row + fx.Int64(at)
                if const_expr(split == UNEVEN):
                    base = query + row * query_stride
                else:
                    base = query + fx.Int64(request) * query_stride
                    base = base + fx.Int64(at * fx.Int32(QUERY_BYTES))
                bases += [
                    base,
                    query_scale + row * row_bytes,
                    weights + row * row_bytes,
                ]
            # All addresses first. Else the compiler mixes their sums with the loads, and
            # a load waits until the one before does not need its registers any more.
            bases = [opaque_sgpr_i64(base) for base in bases]
            head = _head_of(lane)
            # A load covers 4 whole lines of the cache. With the values as the products take
            # them it would be a quarter of 16 lines, and the loads of all waves of a unit
            # would hold up those of the pages. Lane bits 0 and 1 are swapped with the
            # registers later, in `arrange`.
            value_at = (
                (lane & fx.Int32(1)) << fx.Int32(6)
                | (lane & fx.Int32(2)) << fx.Int32(4)
                | (lane & fx.Int32(4)) << fx.Int32(5)
                | (lane & fx.Int32(8)) << fx.Int32(6)
                | half << fx.Int32(4)
            )
            weight_at = half * fx.Int32(32)
            rocdl.sched_barrier(0)
            values, scales, factors = [], [], []
            for r in range_constexpr(2):
                scales.append(_load(bases[3 * r + 1], head * fx.Int32(4)))
            rocdl.sched_barrier(0)
            for r in range_constexpr(2):
                base = bases[3 * r + 2]
                factors.append(
                    [
                        _load(
                            base,
                            weight_at,
                            4,
                            fx.Float32,
                            plus=i // 2 * 64 + i % 2 * 16,
                        )
                        for i in range(4)
                    ]
                )
            rocdl.sched_barrier(0)
            for r in range_constexpr(2):
                base = bases[3 * r]
                values.append(
                    [
                        _load(base, value_at, 4, plus=1024 * i + 256 * j)
                        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
                    ]
                )
            rocdl.sched_barrier(0)
            return (values, scales, factors), (bases, [head, value_at, weight_at])

        def arrange(loaded):
            """The 16 values of a row as the products take them, from the four loads."""
            words = [[load[j] for j in range(4)] for load in loaded]
            pairs = [(words[i][j], words[2 + i][j]) for i in range(2) for j in range(4)]
            pairs = _swap_bit(pairs, lane, 0)  # a head 16 further <-> the next head
            words = [
                [pairs[4 * i + j][k] for j in range(4)]
                for k in range(2)
                for i in range(2)
            ]
            pairs = [
                (words[2 * k][j], words[2 * k + 1][j])
                for k in range(2)
                for j in range(4)
            ]
            pairs = _swap_bit(pairs, lane, 1)  # a head 4 further <-> the next 32 bytes
            return [
                pairs[4 * k + j][i]
                for k in range(2)
                for i in range(2)
                for j in range(4)
            ]

        def of_wave(values):
            """The entries of the two rows of this wave in *values*, one per row."""
            picked = []
            for r in range_constexpr(2):
                value = values[r] if r < rows else zero
                for w in range_constexpr(1, waves):
                    if const_expr(2 * w + r < rows):
                        here = wave == fx.Int32(w)
                        value = here.select(values[2 * w + r], value)
                picked.append(value)
            return picked

        def last_rows(end):
            """Keys that the rows of this wave see if the last row of the request sees
            *end* and every row one more than the row before."""
            seen = end - fx.Int32(rows - 1) + wave * fx.Int32(2)
            return [seen, seen + one]

        def entry_at(table, page):
            """Address of the entry of *page* in the page table at *table*."""
            return table + fx.Int64(fx.min(page, pages - one)) * fx.Int64(4)

        def read_entries(table, first, chunks):
            """(entries of the page table at *table* for the pages of this wave in *chunks*
            of a piece from page *first* on, the registers with their addresses). They
            exist, also if the piece has fewer pages."""
            at = [first + wave + fx.Int32(c * waves) for c in chunks]
            # All addresses first: a register that a load still uses cannot be written.
            at = [opaque_sgpr_i64(entry_at(table, page)) for page in at]
            entries = [_scalar_load(a) for a in at]
            _stay(entries)
            rocdl.sched_barrier(0)
            return entries, at

        def first_entries(row, first):
            """(address of the page table at *row*, entries of the pages to load at once,
            their addresses). The first page waits for this, so it comes before all that
            can wait."""
            table = tables + row * fx.Int64(table_stride) * fx.Int64(4)
            return table, *read_entries(table, first, range(at_once))

        def equal_piece():
            """The piece of this block with BY_REQUEST."""
            part, request = fx.block_idx.x, fx.block_idx.y
            first_row = fx.Int64(request) * fx.Int64(rows)

            at = fx.Int64(request) * fx.Int64(4)
            if const_expr(rows > 1):
                at = row_lengths.select(first_row * fx.Int64(4), at)
            at = opaque_sgpr_i64(lengths + at)

            def one_length():
                rest = _undefined(rows)
                return _ints([_scalar_load(at), *[rest[j] for j in range(1, rows)]])

            if const_expr(rows == 1):
                given = [_scalar_load(at)]
            else:
                # One load: with a load a row, each one waits for the one before.
                given = _scalar_load(at, rows) if row_lengths else one_length()
                given = [given[j] for j in range(rows)]
            rocdl.sched_barrier(0)
            prefetch_long_code(_CODE_BYTES[split])
            # The page table is needed next. With equal lengths this is the entry.
            in_table = (max_length + fx.Int32(PAGE_KEYS - 1)) >> fx.Int32(6)
            guess = fx.min(_mul_shift(part * in_table, inverse), pages - one)
            guess = fx.Int64(request) * fx.Int64(table_stride) + fx.Int64(guess)
            _prefetch(tables + guess * fx.Int64(4))
            rocdl.sched_barrier(0)
            read = read_query(request, first_row, fx.Int32(rows))
            hold_sgprs([at])  # else the queries wait until this register is free
            end = _largest(given)
            if const_expr(rows > 1):
                end = row_lengths.select(end, given[0])
            end = _clamp(end, zero, max_length)
            in_request = (end + fx.Int32(PAGE_KEYS - 1)) >> fx.Int32(6)
            first = _mul_shift(part * in_request, inverse)
            table = first_entries(fx.Int64(request), first)
            count = _mul_shift((part + one) * in_request, inverse) - first
            seen = last_rows(end)
            if const_expr(rows > 1):
                given = [fx.min(v, end) for v in of_wave(given)]
                seen = [row_lengths.select(a, b) for a, b in zip(given, seen)]
            if count > zero:
                score(
                    request,
                    first_row,
                    fx.Int32(rows),
                    first,
                    count,
                    count,
                    seen,
                    table,
                    read,
                )

        def found_piece():
            """The piece of this block with BY_PAGES and UNEVEN."""
            prefetch_long_code(_CODE_BYTES[split])
            index, requests = fx.block_idx.x, meta >> one
            by_row = row_lengths

            def ask_for_table(row):
                """The page tables are needed as soon as the lengths are here. Every block
                asks for a line of the one at *row*: together for the start of all."""
                at = (index >> fx.Int32(5)) * fx.Int32(_LINE)
                row = fx.Int64(row) * fx.Int64(table_stride)
                _prefetch(entry_at(tables + row * fx.Int64(4), at))
                rocdl.sched_barrier(0)

            def look_at(turn):
                """Request ``lane + PASS_REQUESTS * turn``: lengths of its rows, pages,
                keys that its longest row sees, first row and number of rows."""
                number = lane + fx.Int32(PASS_REQUESTS * turn)
                at = fx.min(number, requests - one)
                about_rows = []
                if const_expr(split == UNEVEN):
                    pair = _load(starts, at * fx.Int32(4), 2)
                    count = _clamp(pair[1] - pair[0], zero, fx.Int32(rows))
                    about_rows = [pair[0], count]
                    # No branches: with one a row, every load waits for the one before.
                    # Rows past the last one repeat it.
                    at = [fx.min(fx.Int32(j), count - one) for j in range(rows)]
                    at = [fx.max(pair[0] + j, zero) * fx.Int32(4) for j in at]
                    given = [_load(lengths, j) for j in at]
                    has_rows = count > zero
                else:

                    def many():
                        offset = at * fx.Int32(4 * rows)
                        return [_load(lengths, offset, plus=4 * j) for j in range(rows)]

                    def single():
                        return [_load(lengths, at * fx.Int32(4))] * rows

                    given = many() if row_lengths else single()
                    has_rows = True
                if const_expr(passes == 1):  # more passes were slower with it
                    rocdl.sched_barrier(0)
                    asks = index & fx.Int32(PASS_REQUESTS - 1)
                    if const_expr(split == UNEVEN):
                        ask_for_table(rocdl.readlane(T.i32, pair[0], asks))
                    else:
                        ask_for_table(fx.min(asks, requests - one))
                end = _clamp(reduce(fx.max, given), zero, max_length)
                in_request = (end + fx.Int32(PAGE_KEYS - 1)) >> fx.Int32(6)
                there = (number < requests) & has_rows
                in_request = there.select(in_request, zero)
                return given, in_request, end, about_rows

            def nobody():
                about_rows = [zero, zero] if split == UNEVEN else []
                return [zero] * rows, zero, zero, about_rows

            turns = (requests + fx.Int32(PASS_REQUESTS - 1)) >> fx.Int32(5)
            looks = [look_at(0)]
            for turn in range_constexpr(1, passes):
                looks.append(look_at(turn) if fx.Int32(turn) < turns else nobody())
            total = reduce(lambda a, b: a + b, [look[1] for look in looks])
            total = _prefix_sum(lane, total)[1]
            total = fx.Int32(rocdl.readfirstlane(T.i32, total))

            # Pages of a piece.
            size = one + _mul_shift(fx.max(total - one, zero), inverse)
            # FlyDSL has no typed reciprocal estimate.
            step = fx.Float32(rocdl.rcp(T.f32, size.to(fx.Float32)))

            def pieces(in_request):
                """``ceil(in_request / size)``: the estimate is off by one at most."""
                above = in_request + size - one
                estimate = (above.to(fx.Float32) * step).to(fx.Int32)
                rest = above - estimate * size
                estimate = estimate + (rest >= size).select(one, zero)
                return estimate - (rest < zero).select(one, zero)

            # The lane whose request holds the piece, in one of the turns at most.
            source, found = zero, fx.Int32(-1)
            before, firsts = zero, []
            for turn in range_constexpr(passes):
                here = pieces(looks[turn][1])
                first, every = _prefix_sum(lane, here)
                firsts.append(first + before)
                before = before + every
                holds = fx.Uint32(index - firsts[turn]) < fx.Uint32(here)
                # FlyDSL has no typed ballot.
                holds = fx.Int32(rocdl.ballot(T.i32, holds))
                source = (holds != zero).select(fmath.cttz(holds), source)
                found = (holds != zero).select(fx.Int32(turn), found)

            def of_source(value):
                return fx.Int32(rocdl.readlane(T.i32, value, source))

            def start_of(turn):
                """What the loads need: (first page, page table, first row, rows)."""
                first = (index - of_source(firsts[turn])) * size
                row, about_rows = source + fx.Int32(PASS_REQUESTS * turn), []
                if const_expr(split == UNEVEN):
                    about_rows = [of_source(v) for v in looks[turn][3]]
                    row = about_rows[0]
                return first, first_entries(fx.Int64(row), first), about_rows

            def rest_of(turn, first):
                """(pages, keys that the request sees, keys that the rows see)."""
                given, in_request, end, _ = looks[turn]
                count = fx.min(size, of_source(in_request) - first)
                seen = of_wave([of_source(v) for v in given])
                return count, of_source(end), seen

            def from_found(part, turn=0):
                if const_expr(turn == passes - 1):
                    return part(turn)
                here = found == fx.Int32(turn)
                return part(turn) if here else from_found(part, turn + 1)

            if found >= zero:
                request = source + found * fx.Int32(PASS_REQUESTS)
                first, table, about_rows = from_found(start_of)
                first_row, in_block = fx.Int64(request) * fx.Int64(rows), fx.Int32(rows)
                if const_expr(split == UNEVEN):
                    first_row, in_block = fx.Int64(about_rows[0]), about_rows[1]
                read = read_query(request, first_row, in_block)
                count, end, seen = from_found(lambda turn: rest_of(turn, first))
                seen = [fx.min(v, end) for v in seen]
                if const_expr(split == BY_PAGES):
                    same = last_rows(end)
                    if const_expr(rows > 1):
                        same = [by_row.select(a, b) for a, b in zip(seen, same)]
                    seen = same
                score(
                    request,
                    first_row,
                    in_block,
                    first,
                    count,
                    size,
                    seen,
                    table,
                    read,
                )

        def score(
            request,
            first_row,
            in_block,
            first,
            count,
            size,
            seen,
            table_and_entries,
            query_rows,
        ):
            """The logits of *count* pages from page *first* of a request on."""
            own = (wave < count).select(_per_wave(count - wave, waves), zero)
            own = opaque_sgpr_i32(own)  # before the first wait
            last_block, shape = opaque_sgpr_i32(blocks - one), _page_shape()
            table, entries, entries_at = table_and_entries

            def entry(chunk):
                """The table entry of this wave's page of *chunk*."""
                page = first + wave + chunk * fx.Int32(waves)
                return _scalar_load(entry_at(table, page))

            def load_page(chunk, block):
                """This wave's page of *chunk*, *block* of the cache, into its slot."""
                slot = wave + (chunk & fx.Int32(_CHUNKS - 1)) * fx.Int32(waves)
                block = fx.Int64(_clamp(block, zero, last_block))
                source = keys + block * fx.Int64(page_stride)
                _page_to_lds(lds + slot * fx.Int32(_SLOT), source, shape)

            def wait_pages(left, most):
                """Until *left* page loads are open. There are never more than *most*."""
                # The instruction takes a constant.
                if const_expr(most == 0):
                    tensor_wait(0)
                elif left >= fx.Int32(most):
                    tensor_wait(most)
                else:
                    wait_pages(left, most - 1)

            (values, scales, factors), (bases, offsets) = query_rows
            if own > zero:
                for c in range_constexpr(at_once):
                    if own > fx.Int32(c):
                        load_page(fx.Int32(c), entries[c])
            rocdl.sched_barrier(0)
            more, more_at = read_entries(table, first, range(at_once, ahead + 2))
            entries = entries + more
            if own > fx.Int32(at_once):
                for c in range_constexpr(at_once, early):
                    if own > fx.Int32(c):
                        if const_expr(c == at_once):
                            memory_order()
                            tensor_wait(at_once - 1)
                            memory_order()
                        load_page(fx.Int32(c), entries[c])
            if count <= fx.Int32(waves):  # its code is behind all other code
                for n in range_constexpr(3):
                    if const_expr(n in row_counts):
                        _prefetch_code_of(f"one_chunk{n}", 16)
            # The first use of a register of an address waits until its load is on the
            # way, which takes long. By now they are. Those of the page table came first,
            # with BY_REQUEST it was slower to keep them too.
            hold_sgprs(bases + (entries_at + more_at) * (split != BY_REQUEST))
            hold_vgprs(offsets)

            row_bytes = _ROW + _GAP
            keys_at = lds + in_half * fx.Int32(row_bytes) + half * fx.Int32(16)
            scales_at = lds + in_half * fx.Int32(16) + half * fx.Int32(8)
            out_at = half * out_stride + in_half * fx.Int32(4)
            target = first_row + fx.Int64(wave * fx.Int32(2))
            target = out + target * fx.Int64(out_stride) * fx.Int64(4)
            target = _buffer_ptr(target, T.f32, 16)
            queries = [_ints(arrange(v)) for v in values]
            # Link i of a chain has the heads whose three bits are those of i in reverse.
            order = [0, 4, 2, 6, 1, 5, 3, 7]
            links = [
                [
                    fx.Vector.from_elements(
                        [f[h // 4][h % 4], f[2 + h // 4][h % 4]], fx.Float32
                    )
                    for h in order
                ]
                for f in factors
            ]

            def read_page(slot, before):
                """(4 x 16 keys, 2 scales) for the lanes of this wave. *before*: those of
                the page before."""
                slot = slot * fx.Int32(_SLOT)
                at, scale_at = keys_at + slot, scales_at + slot
                # Else an address takes a register that a product still reads, and LLVM
                # puts three empty instructions in front of it.
                hold_vgprs([at, scale_at, *before[0], before[1]])
                parts = [_lds_load(at + fx.Int32(32 * i), 4) for i in range(8)]
                parts = [
                    _ints([a[j] for j in range(4)] + [b[j] for j in range(4)])
                    for a, b in zip(parts[::2], parts[1::2])
                ]
                return parts, _lds_load(scale_at + fx.Int32(16 * row_bytes), 2)

            def store(page, whole, logits, limits):
                """Four logits a lane: the first row in the lower half of the wave, the
                second in the upper one."""
                key = (first + page) * fx.Int32(PAGE_KEYS)
                has_row = True if len(limits) == 2 else half == zero

                def store_keys(vec, at):
                    count = vec.numel
                    atom = rocdl.BufferCopy(32 * count)
                    atom = fx.make_copy_atom(atom, fx.Float32)
                    reg = fx.make_rmem_tensor(count, fx.Float32)
                    fx.memref_store_vec(vec, reg)
                    view = fx.make_view(target + at, fx.make_layout(count, 1))
                    fx.copy(atom, reg, view, soffset=key)

                limit = reduce(fx.min, limits)
                full = True if whole else key + fx.Int32(PAGE_KEYS) <= limit
                if full:
                    if has_row:
                        store_keys(logits, out_at)
                else:
                    if has_row:
                        mine = limits[0]
                        if const_expr(len(limits) == 2):
                            mine = (half == zero).select(limits[0], limits[1])
                        # One store for nearly all lanes: every store under a mask of its
                        # own waits for the one before.
                        left = mine - key - in_half * fx.Int32(4)
                        if left >= fx.Int32(4):
                            store_keys(logits, out_at)
                        elif left > zero:  # the lane with the last key of its row
                            for i in range_constexpr(3):
                                if left > fx.Int32(i):
                                    one_key = fx.Vector.from_elements(
                                        [logits[i]], fx.Float32
                                    )
                                    store_keys(one_key, out_at + fx.Int32(i))

            def score_page(n_rows, page, whole, state, behind):
                """*state* starts with the keys and scales of the page. *behind* gives the
                next one: it runs when the last product has read the keys, so the next
                page arrives in their registers while the sums run. *whole*: all rows of
                this wave see all keys of the page."""
                parts, key_scales, coming, stored = state
                sums = []
                rocdl.sched_barrier(0)
                products = [
                    _products(
                        queries[r].ir_value(),
                        parts[j].ir_value(),
                        scales[r].ir_value(),
                        key_scales[j % 2].ir_value(),
                        j // 2,
                    )
                    for j in range(4)
                    for r in range(n_rows)
                ]
                # Else a product takes the registers of the last store and waits for it.
                # This has to be behind all products.
                hold_vgprs([stored, *[product[0] for product in products]])
                rocdl.sched_barrier(0)
                parts, key_scales, coming = behind((parts, key_scales, coming))
                rocdl.sched_barrier(0)
                for i in range_constexpr(0, 2 * n_rows * 2, 2 * n_rows):
                    sums += _half_sums(products[i : i + 2 * n_rows], links[:n_rows] * 2)
                    rocdl.sched_barrier(0)
                sums = [total[0] + total[1] for total in sums]
                lower = half == zero
                logits = []
                for i in range_constexpr(4):
                    near = far = sums[n_rows * i]
                    if const_expr(n_rows == 2):
                        near = lower.select(sums[2 * i], sums[2 * i + 1])
                        far = lower.select(sums[2 * i + 1], sums[2 * i])
                    logits.append(near + _from_other_half(far))
                logits = fx.Vector.from_elements(logits, fx.Float32)
                store(page, whole, logits, seen[:n_rows])
                return parts, key_scales, coming, logits

            chunks = _per_wave(count, waves)

            def turn_page(i):
                """The page of a chunk that this wave takes in its turn *i*, its own one
                first."""
                page = wave + fx.Int32(i)
                around = page >= fx.Int32(waves)
                return page if waves == 1 else around.select(page - waves, page)

            def slot_of(chunk, page):
                return (chunk & fx.Int32(_CHUNKS - 1)) * fx.Int32(waves) + page

            def ready(n_rows, chunk, state, opened, most):
                """This wave's page of *chunk* is in LDS, and it has read all pages of the
                chunk before: tell the others, and read the page. *opened*: loads asked
                for so far."""
                parts, key_scales, coming = state
                memory_order()
                if chunk < own:
                    wait_pages(fx.min(own, opened) - one - chunk, most)
                memory_order()
                if const_expr(waves > 1):
                    rocdl.s_wait_dscnt(0)
                    rocdl.s_barrier_signal(-1)
                    memory_order()
                if const_expr(n_rows > 0):  # noqa: SIM102
                    if chunk < own:
                        parts, key_scales = read_page(
                            slot_of(chunk, wave), (parts, key_scales)
                        )
                return parts, key_scales, coming

            def go_ahead(chunk, coming):
                """All pages of *chunk* are in LDS, the slots of the chunk before are
                free: load the next page. Returns the table entry of the one behind."""
                if const_expr(waves > 1):
                    memory_order()
                    rocdl.s_barrier_wait(-1)
                    memory_order()
                if const_expr(early <= ahead):  # noqa: SIM102
                    if chunk == zero:
                        for c in range_constexpr(early, ahead + 1):
                            if own > fx.Int32(c):
                                load_page(fx.Int32(c), entries[c])
                later = chunk + fx.Int32(ahead)
                if (chunk > zero) & (later < own):
                    load_page(later, coming)
                    memory_order()
                    coming = entry(later + one)
                return coming

            def after(n_rows, chunk, i, whole, state):
                """Behind the last products of turn *i* of a chunk."""
                parts, key_scales, coming = state
                if i == 0:
                    coming = go_ahead(chunk, coming)
                if i + 1 < waves:
                    page = turn_page(i + 1)
                    there = True if whole else chunk * waves + page < count
                    if const_expr(n_rows > 0):  # noqa: SIM102
                        if there:
                            parts, key_scales = read_page(
                                slot_of(chunk, page), (parts, key_scales)
                            )
                elif chunk + one < chunks:
                    parts, key_scales, coming = ready(
                        n_rows,
                        chunk + one,
                        (parts, key_scales, coming),
                        chunk + fx.Int32(ahead + 1),
                        ahead - 1,
                    )
                return parts, key_scales, coming

            def whole_chunk(n_rows, chunk, state):
                for i in range_constexpr(waves):
                    page = chunk * fx.Int32(waves) + turn_page(i)
                    state = score_page(
                        n_rows,
                        page,
                        True,
                        state,
                        lambda s, i=i: after(n_rows, chunk, i, True, s),
                    )
                return state

            def part_turn(n_rows, chunk, i, state):
                parts, key_scales, coming, stored = state
                page = chunk * fx.Int32(waves) + turn_page(i)
                there = False
                if const_expr(
                    n_rows > 0
                ):  # and a row of this wave sees some of its keys
                    keys_start = (first + page) * fx.Int32(PAGE_KEYS)
                    there = page < count
                    there = there & (keys_start < reduce(fx.max, seen[:n_rows]))
                if there:
                    parts, key_scales, coming, stored = score_page(
                        n_rows,
                        page,
                        False,
                        (parts, key_scales, coming, stored),
                        lambda s: after(n_rows, chunk, i, False, s),
                    )
                else:
                    parts, key_scales, coming = after(
                        n_rows, chunk, i, False, (parts, key_scales, coming)
                    )
                return parts, key_scales, coming, stored

            def part_chunk(n_rows, chunk, state):
                """Pages are missing, or keys that a row does not see. One copy of the
                code for all turns: few pages come here."""
                if const_expr(waves == 1):
                    return part_turn(n_rows, chunk, 0, state)
                for i in range(waves, unroll=1):
                    state = part_turn(n_rows, chunk, fx.Int32(i), state)
                return state

            def give_way(left, level, limit, full):
                """The hardware prefers the oldest wave, which would end long before the
                others and leave its unit half empty: the less chunks are left, the lower
                the priority, 2 from half of a full piece on, then 1 and 0."""
                while left <= limit:
                    level = level - one
                    if level == fx.Int32(2):
                        rocdl.s_setprio(2)
                    elif level == one:
                        rocdl.s_setprio(1)
                    else:
                        rocdl.s_setprio(0)
                    limit = fx.max(full >> (fx.Int32(4) - level), level - one)
                    limit = (level > zero).select(limit, zero)
                return level, limit

            def one_chunk(n_rows):
                """A piece of at most a page a wave. With short contexts all pieces are so
                short, and the launch takes as long as the way through one block: this has
                nothing in it that only longer pieces need."""
                _code_of(f"one_chunk{n_rows}")
                has_page = wave < count
                memory_order()
                if has_page:
                    tensor_wait(0)
                memory_order()
                parts, key_scales = [_undefined(8) for _ in range(4)], _undefined(2)
                if const_expr(waves == 1):
                    parts, key_scales = read_page(zero, (parts, key_scales))
                else:
                    rocdl.s_barrier_signal(-1)
                    memory_order()
                    # A wave without a page starts with the first one.
                    if has_page:
                        if const_expr(n_rows > 0):
                            parts, key_scales = read_page(wave, (parts, key_scales))
                    else:
                        rocdl.s_barrier_wait(-1)
                        memory_order()
                        if const_expr(n_rows > 0):
                            parts, key_scales = read_page(zero, (parts, key_scales))
                shift = has_page.select(wave, zero)

                def page_of(i):
                    page = shift + i
                    return (page >= count).select(page - count, page)

                def next_page(i, state):
                    """Behind the last products of turn *i*."""
                    parts, key_scales, coming = state
                    if const_expr(waves > 1):
                        if has_page & (i == zero):
                            memory_order()
                            rocdl.s_barrier_wait(-1)
                            memory_order()
                        if i + one < count:  # noqa: SIM102
                            if const_expr(n_rows > 0):
                                parts, key_scales = read_page(
                                    page_of(i + one), (parts, key_scales)
                                )
                    return parts, key_scales, coming

                def turn(i, state):
                    parts, key_scales, coming, stored = state
                    there = False
                    if const_expr(n_rows > 0):
                        keys_start = (first + page_of(i)) * fx.Int32(PAGE_KEYS)
                        there = keys_start < reduce(fx.max, seen[:n_rows])
                    if there:
                        parts, key_scales, coming, stored = score_page(
                            n_rows, page_of(i), False, state, lambda s: next_page(i, s)
                        )
                    else:
                        parts, key_scales, coming = next_page(
                            i, (parts, key_scales, coming)
                        )
                    return parts, key_scales, coming, stored

                state = parts, key_scales, zero, _undefined(4).bitcast(fx.Float32)
                if const_expr(waves == 1):
                    turn(zero, state)
                else:
                    for i in range(count, unroll=1):
                        state = turn(fx.Int32(i), state)

            def work(n_rows):
                if unlikely(chunks == one):
                    one_chunk(n_rows)
                else:
                    many_chunks(n_rows)

            def many_chunks(n_rows):
                full = _per_wave(size, waves)
                level, limit = fx.Int32(3), fx.max(full >> one, fx.Int32(2))
                rocdl.s_setprio(3)
                state = [_undefined(8) for _ in range(4)], _undefined(2), entries[-1]
                state = ready(n_rows, zero, state, fx.Int32(early), early - 1)
                state = *state, _undefined(4).bitcast(fx.Float32)
                for c in range(chunks, unroll=1):
                    chunk = fx.Int32(c)
                    level, limit = give_way(chunks - chunk, level, limit, full)
                    behind = (chunk + one) * fx.Int32(waves)
                    part = True
                    if const_expr(n_rows > 0):
                        keys_end = (first + behind) * fx.Int32(PAGE_KEYS)
                        part = (behind > count) | (
                            keys_end > reduce(fx.min, seen[:n_rows])
                        )
                        part = unlikely(part)
                    if part:
                        state = part_chunk(n_rows, chunk, state)
                    else:
                        state = whole_chunk(n_rows, chunk, state)

            if const_expr(split == UNEVEN):
                mine = in_block - wave * fx.Int32(2)
                if mine >= fx.Int32(2):
                    work(2)
                elif mine == one:
                    work(1)
                else:  # its pages are still needed
                    work(0)
            elif const_expr(rows == 1):
                work(1)
            elif const_expr(rows % 2 == 1):
                if wave == fx.Int32(waves - 1):
                    work(1)
                else:
                    work(2)
            else:
                work(2)

        if const_expr(split == BY_REQUEST):
            equal_piece()
        else:
            found_piece()

    @flyc.jit
    def launch(
        keys: fx.Int64,
        tables: fx.Int64,
        lengths: fx.Int64,
        starts: fx.Int64,
        inverse: fx.Int64,
        table_stride: fx.Int32,
        pages: fx.Int32,
        blocks: fx.Int32,
        max_length: fx.Int32,
        meta: fx.Int32,
        query: fx.Int64,
        query_scale: fx.Int64,
        weights: fx.Int64,
        out: fx.Int64,
        query_stride: fx.Int64,
        page_stride: fx.Int32,
        out_stride: fx.Int32,
        grid_x: fx.Int32,
        grid_y: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        paged_mqa_logits(
            keys,
            tables,
            lengths,
            starts,
            inverse,
            table_stride,
            pages,
            blocks,
            max_length,
            meta,
            query,
            query_scale,
            weights,
            out,
            query_stride,
            page_stride,
            out_stride,
        ).launch(grid=(grid_x, grid_y, 1), block=(_WAVE * waves, 1, 1), stream=stream)

    launch.func.__name__ = f"launch_{name}"
    launch.compile_hints["waves_per_eu"] = "4,4"
    launch.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        "vectorize-slp": False,
        "structurizecfg-skip-uniform-regions": True,  # plain branches
    }
    return launch
