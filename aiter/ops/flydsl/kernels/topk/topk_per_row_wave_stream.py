# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Stable per-row top-k of many fp32 rows, one wave32 per row and one read of the row (FlyDSL, gfx1250).

Contract and order of ``radix_topk_one_block`` (stable, decode, without values): the k largest keys of a row as
column ids in ascending order, among keys tied at the k-th the smallest columns; NaN above everything, -0 below +0;
a row of at most k live columns gives 0..n-1, then -1.

A wave walks its row and appends every key above a bound, with its column, to a candidate list in LDS. The first
bound comes from a strided sample of the row and is low enough that about two or three times k keys pass. When a
step does not fit, the list is cut back to its k best, in place and in order, and the k-th of them is the new
bound: a later key has a larger column, so it must exceed the bound to enter. At the end the list is cut once more.
With at least k candidates that is the exact top k, for any distribution; with fewer the sample misled, and the row
is walked again without its bound. A cut finds its k-th key by counting the keys at or above a pivot, which each
count moves by interpolation or bisection.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.topk.topk_common import _f32_to_ord

WAVE = 32
_VEC = 4  # columns a lane loads at once
_COLS = WAVE * _VEC  # columns of one load of the wave: whole cache lines
_LOADS = 4  # loads of one step
_STEP = _COLS * _LOADS
_SAMPLE_LOADS = 8  # loads of the sample, strided through the row
_ROW_SHR = 0x110  # DPP row_shr:n is _ROW_SHR | n
_INT_MIN = -(1 << 31)
_CHUNK = (
    16  # registers of a lane that are skipped together where the list ends before them
)

# Rows from which one wave a row fills the GPU, in rows a compute unit.
_MIN_ROWS_PER_CU = 9
_MIN_WIDTH, _MAX_WIDTH = 4096, 1 << 20


def candidate_capacity(k):
    """Candidates the list holds. The sampled bound passes two to three times k; after a cut a whole step must fit."""
    return 4 * k


def serves(rows: int, width: int, k: int, cu_count: int) -> bool:
    """Whether this kernel takes the shape: the k it was tuned for, and enough rows that are not short. With fewer
    rows the block-wide radix kernel finishes each of them earlier."""
    return (
        k == 512
        and rows >= _MIN_ROWS_PER_CU * cu_count
        and _MIN_WIDTH <= width <= _MAX_WIDTH
    )


def _ballot(cond):
    return fx.Int32(fx.rocdl.ballot(T.i32, cond))


def _count(mask):
    return fx.Int32(fx.math.ctpop(mask))


def _below(mask, base):
    """``base`` plus the set bits of ``mask`` below this lane."""
    return fx.Int32(
        _rocdl_ops.mbcnt_lo(T.i32, mask.ir_value(), fx.Int32(base).ir_value())
    )


def _one(cond):
    return cond.select(fx.Int32(1), fx.Int32(0))


def _wave_max(value, lane):
    """The wave's largest i32, in every lane."""
    for shift in (1, 2, 4, 8):
        moved = fx.Int32(update_dpp_i32(value, value, _ROW_SHR | shift))
        value = (moved > value).select(moved, value)
    low = fx.Int32(fx.rocdl.readlane(T.i32, value, fx.Int32(15)))
    high = fx.Int32(fx.rocdl.readlane(T.i32, value, fx.Int32(31)))
    return (low > high).select(low, high)


def _ord_to_f32_bound(key):
    """The float x for which ``not (y <= x)`` holds for every y whose key is above ``key`` (and few others)."""
    bits = (key < fx.Int32(0)).select(key ^ fx.Int32(0x7FFFFFFF), key)
    # -0 compares equal to +0, whose key is above it: bound by the next lower float. NaN: only NaNs pass +inf.
    bits = (key == fx.Int32(-1)).select(fx.Int32(_INT_MIN + 1), bits)
    bits = (key > fx.Int32(0x7F800000)).select(fx.Int32(0x7F800000), bits)
    return bits.bitcast(fx.Float32)


@flyc.jit
def _wave_topk(row_addr, out_addr, row_len, lane, pairs, k, capacity):
    """One row: ``pairs`` is the LDS list as two (key bits, column) pairs a vector."""
    # Two pairs a vector; a dropped key goes to a slot of its lane's own.
    trash = capacity
    groups = capacity // (2 * WAVE)
    pair_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
    quad_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    one_pair, two_pairs = pairs

    def put(pos, bits, col):
        reg = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        reg.store(Vec.from_elements([bits, col], fx.Int32))
        fx.copy(pair_atom, reg, fx.slice(one_pair, (None, pos)))

    def get(pos):
        reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        fx.copy(quad_atom, fx.slice(two_pairs, (None, pos)), reg)
        quad = Vec(reg.load())
        return [fx.Int32(quad[i]) for i in range_constexpr(4)]

    row = buffer_ops.create_buffer_resource_from_addr(
        row_addr, num_records_bytes=row_len.to(fx.Int64) * 4
    )
    out = buffer_ops.create_buffer_resource_from_addr(
        out_addr, num_records_bytes=fx.Int64(k * 4)
    )

    def at_least(keys, total, pivot):
        """Keys at or above pivot, of a list that holds ``total`` keys and dead slots."""
        count = fx.Int32(0)
        for c in range_constexpr(len(keys) // _CHUNK):
            # A chunk's registers hold _CHUNK x WAVE slots.
            if total > fx.Int32(c * _CHUNK * WAVE):
                for i in range_constexpr(_CHUNK):
                    count = count + _count(_ballot(keys[c * _CHUNK + i] >= pivot))
        return count

    def search(keys, live, total, least, most):
        """(lo, n(>= lo), n(>= hi)) with least <= n(>= lo) and hi above lo: n(>= lo) <= most, or hi is lo + 1."""
        top, low = fx.Int32(_INT_MIN), fx.Int32(_INT_MIN)
        for i in range_constexpr(len(keys)):
            # The minimum of the live keys is the largest of them flipped.
            flipped = live(i).select(~keys[i], fx.Int32(_INT_MIN))
            top = (keys[i] > top).select(keys[i], top)
            low = (flipped > low).select(flipped, low)
        hi = _wave_max(top, lane)
        lo = ~_wave_max(low, lane)
        n_lo = fx.Int32(total)
        n_hi = at_least(keys, total, hi)
        if n_hi >= least:
            lo = hi
            n_lo = n_hi
            n_hi = fx.Int32(0)
        turn = fx.Int32(0)
        while (n_lo > most) & ((hi - lo).to(fx.Uint32) > fx.Uint32(1)):
            width = (hi - lo).to(fx.Uint32)
            half = width >> fx.Uint32(1)
            share = (n_lo - least).to(fx.Float32) / (n_lo - n_hi).to(fx.Float32)
            guess = (width.to(fx.Float32) * share).to(fx.Uint32)
            guess = (guess < fx.Uint32(1)).select(fx.Uint32(1), guess)
            guess = (guess >= width).select(width - fx.Uint32(1), guess)
            step = ((turn & fx.Int32(3)) == fx.Int32(3)).select(half, guess)
            pivot = lo + step.to(fx.Int32)
            count = at_least(keys, total, pivot)
            if count >= least:
                lo = pivot
                n_lo = count
            else:
                hi = pivot
                n_hi = count
            turn = turn + fx.Int32(1)
        return lo, n_lo, n_hi

    def cut(total, emit):
        """The list cut to its k best; returns their bound. ``emit`` writes the columns out instead."""
        keys = []
        for c in range_constexpr(2 * groups // _CHUNK):
            chunk = [fx.Int32(_INT_MIN) for _ in range_constexpr(_CHUNK)]
            if total > fx.Int32(c * _CHUNK * WAVE):
                for g in range_constexpr(_CHUNK // 2):
                    group = c * _CHUNK // 2 + g
                    quad = get(group * WAVE + lane)
                    for e in range_constexpr(2):
                        pos = group * (2 * WAVE) + lane * 2 + e
                        key = fx.Int32(_f32_to_ord(quad[2 * e].bitcast(fx.Float32)))
                        chunk[2 * g + e] = (pos < total).select(key, fx.Int32(_INT_MIN))
            keys = keys + chunk

        lo, n_lo, n_hi = search(
            keys,
            lambda i: (i // 2) * (2 * WAVE) + lane * 2 + (i % 2) < total,
            total,
            fx.Int32(k),
            fx.Int32(k),
        )
        # Exactly k keys at or above lo: all of them. Otherwise lo is the k-th key, and the first of its ties fill up.
        exact = n_lo == fx.Int32(k)
        bound = exact.select(lo - fx.Int32(1), lo)
        quota = exact.select(fx.Int32(0), fx.Int32(k) - n_hi)
        kept = fx.Int32(0)
        ties = fx.Int32(0)
        for g in range_constexpr(groups):
            if total > fx.Int32(g * (2 * WAVE)):
                # Read before any slot of this group is written: at most as many keys are kept as were visited.
                quad = get(g * WAVE + lane)
                first, second = keys[2 * g], keys[2 * g + 1]
                take = [first > bound, second > bound]
                take_first, take_second = _one(take[0]), _one(take[1])
                if quota > fx.Int32(0):
                    tie = [first == bound, second == bound]
                    masks = [_ballot(tie[0]), _ballot(tie[1])]
                    rank = _below(masks[1], _below(masks[0], ties))
                    take0 = take[0] | (tie[0] & (rank < quota))
                    take1 = take[1] | (tie[1] & ((rank + _one(tie[0])) < quota))
                    ties = ties + _count(masks[0]) + _count(masks[1])
                    take_first, take_second = _one(take0), _one(take1)
                m0, m1 = _ballot(take_first != 0), _ballot(take_second != 0)
                pos = _below(m1, _below(m0, kept))
                kept = kept + _count(m0) + _count(m1)
                for e, taken in ((0, take_first), (1, take_second)):
                    if const_expr(emit):
                        buffer_ops.buffer_store(
                            quad[2 * e + 1], out, pos, mask=taken != 0
                        )
                    else:
                        put(
                            (taken != 0).select(pos, trash + lane),
                            quad[2 * e],
                            quad[2 * e + 1],
                        )
                    pos = pos + taken
        fx.gpu.barrier()
        return bound

    def load(base, j):
        return fx.Vector(
            buffer_ops.buffer_load(
                row,
                base + j * _COLS + lane * _VEC,
                vec_width=_VEC,
                dtype=fx.Int32,
            )
        )

    def passing(vectors, base, bound, tail):
        """Per column of the step a flag whether its key is above ``bound``, and their number."""
        flags, count = [], fx.Int32(0)
        for j in range_constexpr(_LOADS):
            for e in range_constexpr(_VEC):
                value = fx.Int32(vectors[j][e]).bitcast(fx.Float32)
                above = fx.Boolean(
                    fx.arith.cmpf(fx.arith.CmpFPredicate.UGT, value, bound)
                )
                if const_expr(tail):
                    above = above & (base + (j * _COLS + lane * _VEC + e) < row_len)
                flags.append(above)
                count = count + _count(_ballot(above))
        return flags, count

    def append(vectors, base, total, bound, tail):
        """The step's passing keys behind the list, which is cut first where they do not fit."""
        flags, count = passing(vectors, base, bound, tail)
        if total + count > fx.Int32(capacity):
            fx.gpu.barrier()
            bound = _ord_to_f32_bound(cut(total, False))
            total = fx.Int32(k)
            flags, _ = passing(vectors, base, bound, tail)
        for j in range_constexpr(_LOADS):
            taken = flags[_VEC * j : _VEC * (j + 1)]
            pos = fx.Int32(total)
            for e in range_constexpr(_VEC):
                mask = _ballot(taken[e])
                pos = _below(mask, pos)
                total = total + _count(mask)
            for e in range_constexpr(_VEC):
                put(
                    taken[e].select(pos, trash + lane),
                    fx.Int32(vectors[j][e]),
                    base + (j * _COLS + lane * _VEC + e),
                )
                pos = pos + _one(taken[e])
        return total, bound

    if row_len <= fx.Int32(k):
        # Every live column, then -1.
        for i in range_constexpr(k // (WAVE * _VEC)):
            col = i * (WAVE * _VEC) + lane * _VEC
            ids = [
                ((col + e) < row_len).select(col + e, fx.Int32(-1))
                for e in range_constexpr(_VEC)
            ]
            buffer_ops.buffer_store(Vec.from_elements(ids, fx.Int32), out, col)
    else:
        total = fx.Int32(0)
        # Unordered compares: every key passes a NaN bound.
        bound = fx.Int32(0x7FC00000).bitcast(fx.Float32)
        base = fx.Int32(0)
        if row_len > fx.Int32(4 * k):
            stride = (row_len // (_SAMPLE_LOADS * WAVE)) & ~(_VEC - 1)
            sample = []
            for j in range_constexpr(_SAMPLE_LOADS):
                vector = fx.Vector(
                    buffer_ops.buffer_load(
                        row,
                        (j * WAVE + lane) * stride,
                        vec_width=_VEC,
                        dtype=fx.Int32,
                    )
                )
                for e in range_constexpr(_VEC):
                    value = fx.Int32(vector[e]).bitcast(fx.Float32)
                    sample.append(fx.Int32(_f32_to_ord(value)))
            size = fx.Int32(_SAMPLE_LOADS * _COLS)
            # The rank of the k-th key in the sample, and five standard deviations.
            mean = fx.Float32(float(_SAMPLE_LOADS * _COLS * k)) / row_len.to(fx.Float32)
            rank = (mean + 5.0 * fx.math.sqrt(mean) + 1.0).to(fx.Int32)
            lo, _, _ = search(
                sample, lambda i: lane >= 0, size, rank, rank + (rank >> 2)
            )
            bound = _ord_to_f32_bound(lo - fx.Int32(1))
        step = [load(base, j) for j in range_constexpr(_LOADS)]
        while base < row_len:
            # Past the row's end these read nothing.
            ahead = [load(base + _STEP, j) for j in range_constexpr(_LOADS)]
            if base + _STEP <= row_len:
                total, bound = append(step, base, total, bound, False)
            else:
                for j in range_constexpr(_LOADS):
                    col = base + j * _COLS + lane * _VEC
                    if (col < row_len) & (col + _VEC > row_len):
                        # A load that ends past the row returns zeros for all of its columns.
                        step[j] = fx.Vector(
                            Vec.from_elements(
                                [
                                    fx.Int32(
                                        buffer_ops.buffer_load(
                                            row, col + e, vec_width=1, dtype=fx.Int32
                                        )
                                    )
                                    for e in range_constexpr(_VEC)
                                ],
                                fx.Int32,
                            )
                        )
                total, bound = append(step, base, total, bound, True)
            step = ahead
            base = base + _STEP
            if (base >= row_len) & (total < fx.Int32(k)):
                # Too few keys passed the sampled bound: once more without it.
                bound = fx.Int32(0x7FC00000).bitcast(fx.Float32)
                total = fx.Int32(0)
                base = fx.Int32(0)
                step = [load(base, j) for j in range_constexpr(_LOADS)]
        fx.gpu.barrier()
        cut(total, True)


@functools.cache
def build_topk_per_row_wave_stream_module(k: int, packed_rows: bool):
    """Launcher for ``k`` (a multiple of 128). ``packed_rows``: row r starts ``row_starts[r]`` elements into the
    first row, else ``r * stride``."""
    if k % _COLS:
        raise ValueError(f"k must be a multiple of {_COLS}")
    capacity = candidate_capacity(k)
    assert k + _STEP <= capacity and capacity % (_CHUNK * WAVE) == 0
    slots = capacity + WAVE  # and one a lane for dropped keys
    name = f"topk_per_row_wave_stream_k{k}{'_packed' if packed_rows else ''}"

    @fx.struct
    class Shared:
        pairs: fx.Array[fx.Int32, 2 * slots, 16]

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def kernel(
        arg_in: fx.Int64,
        i64_stride: fx.Int64,
        arg_starts: fx.Int64,
        arg_ends: fx.Int64,
        i32_width: fx.Int32,
        i32_next_n: fx.Int32,
        arg_out: fx.Int64,
        i64_out_stride: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        row = fx.Int32(fx.block_idx.x)
        lane = fx.Int32(fx.thread_idx.x)
        row64 = row.to(fx.Int64)

        def scalar(addr, index):
            return fx.Int32(
                buffer_ops.buffer_load(
                    buffer_ops.create_buffer_resource_from_addr(
                        addr + index.to(fx.Int64) * 4, num_records_bytes=fx.Int64(4)
                    ),
                    fx.Int32(0),
                    vec_width=1,
                    is_scalar=True,
                )
            )

        request = row // i32_next_n
        length = scalar(arg_ends, request) - i32_next_n + (row % i32_next_n) + 1
        length = (length > i32_width).select(i32_width, length)
        length = (length < fx.Int32(0)).select(fx.Int32(0), length)
        if const_expr(packed_rows):
            first = scalar(arg_starts, row).to(fx.Int64)
        else:
            first = row64 * i64_stride
        base = fx.recast_iter(fx.Int32, smem.pairs.ptr)

        def view(width):
            return fx.logical_divide(
                fx.make_view(base, fx.make_layout(2 * slots, 1)),
                fx.make_layout(width, 1),
            )

        _wave_topk(
            arg_in + first * 4,
            arg_out + row64 * i64_out_stride * 4,
            length,
            lane,
            (view(2), view(4)),
            k,
            capacity,
        )

    @flyc.jit
    def launch(
        arg_in: fx.Int64,
        i64_stride: fx.Int64,
        arg_starts: fx.Int64,
        arg_ends: fx.Int64,
        i32_width: fx.Int32,
        i32_next_n: fx.Int32,
        arg_out: fx.Int64,
        i64_out_stride: fx.Int64,
        i32_rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_in,
            i64_stride,
            arg_starts,
            arg_ends,
            i32_width,
            i32_next_n,
            arg_out,
            i64_out_stride,
        ).launch(grid=(fx.Int64(i32_rows), 1, 1), block=(WAVE, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
