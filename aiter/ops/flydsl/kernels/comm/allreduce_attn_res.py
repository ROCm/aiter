# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 all-reduce of a few bf16 rows with the attention residual in the same kernel.
The exchange, exact and in one hop or two, is ``RowExchange``."""

import math
from functools import reduce

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from ..communication_ops_utils import (
    load_i32_lds,
    store_i32_lds,
    wave_uniform_i32,
)
from ..kernels_common import pin_i32
from ..tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)
from .row_exchange import PACK_ROW, RowExchange, RowLayout, lds_barrier
from .transport import (
    _buffer_ptr,
    _buffer_store,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from .two_shot_allreduce import WAVE

MAX_BLOCK_ROWS = 8
_LOG2E = math.log2(math.e)


def _maxnum(a, b):
    """fmaxf: drops a NaN."""
    from flydsl._mlir.dialects import arith

    return fx.Float32(arith.maxnumf(a.ir_value(), b.ir_value()))


def _minnum(a, b):
    from flydsl._mlir.dialects import arith

    return fx.Float32(arith.minnumf(a.ir_value(), b.ir_value()))


def _add(a, b):
    return a + b


def _f32(vecs):
    return [atom_bf16_to_f32(v) for v in vecs]


def _anew(vecs):
    """*vecs* as new values: converted again instead of kept in fp32."""
    return [
        fx.Vector.from_elements([pin_i32(v[e]) for e in range(4)], fx.Int32)
        for v in vecs
    ]


def _dot(a, b):
    """Sum of the products of this lane's values."""
    parts = []
    for x, y in zip(a, b):
        acc = x[0] * y[0]
        for j in range(1, 8):
            acc = fmath.fma(x[j], y[j], acc)
        parts.append(acc)
    return reduce(_add, parts)


def _fill(value):
    return fx.Vector.filled((8,), value, fx.Float32)


def _over_block(op, addr, waves, wave, lane, values):
    """*values*, up to a value per lane, reduced over the lanes of the block, the same
    scalars in every wave. *addr*: a word of LDS per lane, not those of the reduction
    before, which a slow wave may still read. 0 must be neutral for *op*."""
    count = len(values)
    values = values + [fx.Float32(0.0)] * ((1 << (count - 1).bit_length()) - count)
    shift = WAVE // 2
    # Halve the values: a lane keeps one half and hands over the other.
    while len(values) > 1:
        half = len(values) // 2
        upper = (lane & fx.Int32(shift)) != fx.Int32(0)
        pairs = list(zip(values[:half], values[half:]))
        keep = [upper.select(high, low) for low, high in pairs]
        give = [upper.select(low, high) for low, high in pairs]
        values = [op(k, g.shuffle_xor(shift, WAVE)) for k, g in zip(keep, give)]
        shift //= 2
    # Lanes that hold the same value.
    copies = 2 * shift
    shifts = [copies >> n for n in range(1, copies.bit_length())]

    def _over_copies(value):
        for n in shifts:
            value = op(value, value.shuffle_xor(n, WAVE))
        return value

    def _word(w):
        return addr + fx.Int64((w * fx.Int32(WAVE) + lane) * fx.Int32(4))

    store_i32_lds(_word(wave), _over_copies(values[0]).bitcast(fx.Int32))
    lds_barrier()
    # They share the waves.
    step = -(-waves // copies)
    first = (lane & fx.Int32(copies - 1)) * fx.Int32(step)
    got = []
    for n in range(step):
        w = first + fx.Int32(n)
        there = w < fx.Int32(waves)
        v = load_i32_lds(_word(there.select(w, fx.Int32(0)))).bitcast(fx.Float32)
        got.append(there.select(v, fx.Float32(0.0)))
    value = _over_copies(reduce(op, got)).ir_value()
    return [
        fx.Float32(rocdl.readlane(T.f32, value, fx.Int32(n * copies).ir_value()))
        for n in range(count)
    ]


def make_allreduce_attn_res_kernel(layout: RowLayout, *, quant_fp8: bool):
    """The all-reduce and what ``attn_res_gluon.attn_res`` makes of it as its delta:
    the prefix plus the delta, its score and those of the block rows (dot product with
    ``norm_weight * qk_weight`` over the RMS), the mix of the rows by the softmax of
    the scores, its RMSNorm, and the bf16 output or its per-token FP8 quant.

    A block loads, scores and mixes the block rows while its row is under way.
    """
    hidden, row_bytes = layout.hidden, layout.row_bytes
    packs, waves, threads = layout.packs, layout.waves, layout.threads
    inv_h = 1.0 / hidden
    each_row = range(layout.rows_per_block)
    # Areas in LDS for the reductions, consecutive ones never share one: the scores of
    # a row and its square, the sums of the own rows, the largest value of the output.
    sums_area, tops_area = 2, 3
    if layout.rows_per_block > 2:
        raise ValueError(f"{layout.rows_per_block} rows a block, 2 at most")

    @fx.struct
    class Shared:
        sums: fx.Array[fx.Float32, 4 * threads]

    name = f"allreduce_attn_res_{layout.tag}_{'fp8' if quant_fp8 else 'bf16'}"

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def allreduce_attn_res(
        inp_ptr: fx.Int64,
        state_ptr: fx.Int64,
        blocks_ptr: fx.Int64,
        prefix_ptr: fx.Int64,
        norm_ptr: fx.Int64,
        qk_ptr: fx.Int64,
        out_norm_ptr: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        block_stride: fx.Int32,
        meta: fx.Int32,
        limit: fx.Int32,
        eps: fx.Float32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        ar_ptr: fx.Int64,
        out_ptr: fx.Int64,
        scale_ptr: fx.Int64,
        out_eps: fx.Float32,
        quant_max: fx.Float32,
    ):
        n_blocks = meta & fx.Int32(0xFF)
        write_at = ((meta >> fx.Int32(8)) & fx.Int32(0xFF)) - fx.Int32(1)
        ex = RowExchange(
            layout,
            inp_ptr=inp_ptr,
            state_ptr=state_ptr,
            inboxes=[inbox0, inbox1, inbox2, inbox3, inbox4, inbox5, inbox6, inbox7],
            n_rows=(meta >> fx.Int32(16)) & fx.Int32(0xFFFF),
            limit=limit,
        )
        lds = fx.SharedAllocator().allocate(Shared).peek()
        sums_addr = fx.Int64(fx.ptrtoint(lds.sums.ptr))

        def _over_row(op, area, values):
            addr = sums_addr + fx.Int64(area * threads * 4)
            return _over_block(op, addr, waves, ex.wave, ex.lane, values)

        def _block_rows_at(row):
            return blocks_ptr + fx.Int64(row) * fx.Int64(block_stride) + ex.piece

        def _load_blocks(row, here):
            """The block rows of *row*; 0 past n_blocks, and for a row past the last."""
            size = n_blocks * fx.Int32(row_bytes)
            size = fx.max(size - fx.Int32(row_bytes - packs * PACK_ROW), fx.Int32(0))
            if const_expr(here is not True):
                size = here.select(size, fx.Int32(0))
            buf = _buffer_ptr(_block_rows_at(row), T.i32, 16, size)
            return [ex.load(buf, r * row_bytes // 4) for r in range(MAX_BLOCK_ROWS)]

        def _score_rows(weight, blocks, area):
            """(mix of the block rows, this lane's part of its square, the sum of its
            weights, largest score), with the softmax over the block rows only."""
            values = []
            for vecs in blocks:
                b = _f32(vecs)
                values += [_dot(b, weight), _dot(b, b)]
                rocdl.sched_barrier(0)  # one row at a time in fp32
            values = _over_row(_add, area, values)
            scores = [
                (n_blocks > fx.Int32(r)).select(
                    values[2 * r]
                    * fmath.rsqrt(values[2 * r + 1] * fx.Float32(inv_h) + eps),
                    fx.Float32(-math.inf),
                )
                for r in range(MAX_BLOCK_ROWS)
            ]
            top = reduce(_maxnum, scores)
            total = fx.Float32(0.0)
            mixed = [_fill(0.0)] * packs
            for r in range_constexpr(MAX_BLOCK_ROWS):
                share = (n_blocks > fx.Int32(r)).select(
                    fmath.exp2((scores[r] - top) * fx.Float32(_LOG2E)), fx.Float32(0.0)
                )
                total = total + share
                b, by = _f32(_anew(blocks[r])), _fill(share)
                mixed = [fmath.fma(v, by, acc) for v, acc in zip(b, mixed)]
            return mixed, _dot(mixed, mixed), total, top

        def _store_rows(row, here, pre, delta):
            """The delta, and the prefix with the delta in place and as a block row."""
            writes = write_at >= fx.Int32(0)
            if const_expr(here is not True):
                writes = writes & here
            written = _buffer_ptr(
                _block_rows_at(row) + fx.Int64(write_at) * fx.Int64(row_bytes),
                T.i32,
                16,
                writes.select(fx.Int32(row_bytes), fx.Int32(0)),
            )
            ex.store(ex.row_buf(prefix_ptr, row, here), pre)
            ex.store(ex.row_buf(ar_ptr, row, here), delta)
            ex.store(written, pre)

        def _square(own_share, row_share, sq, both, mixed_sq, x, area):
            """Sum of the squares of ``own_share * row + row_share * mix`` over the
            row, out of sums that are there: the row's own, the mix's and that of
            their products. Of *x* itself where the two cancel each other, or for
            what is not finite."""
            apart = own_share * own_share * sq + row_share * row_share * mixed_sq
            total = fx.Float32(2.0) * own_share * row_share * both + apart
            safe = (total > apart * fx.Float32(1.0 / 64)) & (
                apart < fx.Float32(math.inf)
            )
            if wave_uniform_i32(safe.select(fx.Int32(1), fx.Int32(0))) == fx.Int32(0):
                (total,) = _over_row(_add, area, [_dot(x, x)])
            return total

        def _finish(rows, here, deltas, prefixes, weight, scored, out_norm):
            """The rest, once the *deltas* of the *rows* are there."""
            has_out_norm = out_norm_ptr != fx.Int64(0)
            has_prefix = prefix_ptr != fx.Int64(0)
            sums, pres = [], []
            for delta, prefix, (mixed, mixed_sq, _, _) in zip(deltas, prefixes, scored):
                # The own row: prefix + delta.
                pre = [
                    has_prefix.select(atom_f32_to_bf16(a + b), d)
                    for a, b, d in zip(_f32(prefix), _f32(delta), delta)
                ]
                x = _f32(pre)
                sums += [_dot(x, weight), _dot(x, x), _dot(x, mixed), mixed_sq]
                pres.append(pre)
            rocdl.sched_barrier(0)
            for i in each_row:
                _store_rows(rows[i], here[i], pres[i], deltas[i])
            sums = _over_row(_add, sums_area, sums)
            one = fx.Vector.filled((4,), 0x3F803F80, fx.Int32)
            norms = [atom_bf16_to_f32(has_out_norm.select(v, one)) for v in out_norm]
            outs = []
            for i in range_constexpr(layout.rows_per_block):
                dot, sq, both, mixed_sq = sums[4 * i : 4 * i + 4]
                mixed, _, total, top = scored[i]
                x = _f32(_anew(pres[i]))
                score = dot * fmath.rsqrt(sq * fx.Float32(inv_h) + eps)
                best = _maxnum(score, top)
                own_share = fmath.exp2((score - best) * fx.Float32(_LOG2E))
                row_share = fmath.exp2((top - best) * fx.Float32(_LOG2E))
                norm_1 = fx.Float32(1.0) / (total * row_share + own_share)
                own_share, row_share = own_share * norm_1, row_share * norm_1
                if n_blocks > fx.Int32(0):
                    own_by, row_by = _fill(own_share), _fill(row_share)
                    x = [fmath.fma(m, row_by, v * own_by) for m, v in zip(mixed, x)]
                    sq = _square(own_share, row_share, sq, both, mixed_sq, x, i)
                rstd = has_out_norm.select(
                    fmath.rsqrt(sq * fx.Float32(inv_h) + out_eps), fx.Float32(1.0)
                )
                rstd = _fill(rstd)
                out = [atom_f32_to_bf16(v * rstd * norm) for v, norm in zip(x, norms)]
                outs.append(out)
                if const_expr(not quant_fp8):
                    ex.store(ex.row_buf(out_ptr, rows[i], here[i]), out)
            if const_expr(quant_fp8):
                _quant_fp8(outs, rows, here)

        def _quant_fp8(outs, rows, here):
            """Every row over its largest value, and that scale."""
            outs = [_f32(out) for out in outs]
            tops = [
                reduce(_maxnum, [fmath.absf(v[j]) for v in out for j in range(8)])
                for out in outs
            ]
            tops = _over_row(_maxnum, tops_area, tops)
            for i in range_constexpr(layout.rows_per_block):
                size, word = fx.Int32(hidden), fx.Int32(4)
                if const_expr(here[i] is not True):
                    size, word = [here[i].select(v, fx.Int32(0)) for v in (size, word)]
                row_at = out_ptr + fx.Int64(rows[i]) * fx.Int64(hidden)
                piece = fx.Int64(ex.wave) * fx.Int64(packs * PACK_ROW // 2)
                buf = _buffer_ptr(row_at + piece, T.i32, 8, size)
                scale = _maxnum(tops[i], fx.Float32(1e-10)) * (
                    fx.Float32(1.0) / quant_max
                )
                inv = fx.Float32(1.0) / scale
                low = fx.Float32(0.0) - quant_max
                for k in range_constexpr(packs):
                    q = [
                        _minnum(_maxnum(outs[i][k][j] * inv, low), quant_max)
                        for j in range(8)
                    ]
                    words = []
                    for h in (0, 4):
                        w = rocdl.cvt_pk_fp8_f32(T.i32, q[h], q[h + 1], fx.Int32(0), 0)
                        w = rocdl.cvt_pk_fp8_f32(T.i32, q[h + 2], q[h + 3], w, 1)
                        words.append(fx.Int32(w))
                    at = ex.lane * fx.Int32(2) + fx.Int32(k * WAVE * 2)
                    _buffer_store(buf, at, fx.Vector.from_elements(words, fx.Int32))
                at = scale_ptr + fx.Int64(rows[i]) * fx.Int64(4)
                _buffer_store(
                    _buffer_ptr(at, T.i32, 4, word),
                    ex.tid,
                    fx.Vector.from_elements([scale.bitcast(fx.Int32)], fx.Int32),
                )

        def _read():
            rows, here = ex.rows()
            rocdl.sched_barrier(0)
            begun = ex.begin(rows)
            norm, qk = ex.load(ex.row_buf(norm_ptr)), ex.load(ex.row_buf(qk_ptr))
            blocks = _load_blocks(rows[0], True)
            rocdl.sched_barrier(0)
            armed = ex.arm(begun, rows, here)
            weight = [a * b for a, b in zip(_f32(norm), _f32(qk))]
            scored = []
            for i in each_row:
                if const_expr(i > 0):
                    blocks = _load_blocks(rows[i], here[i])
                scored.append(_score_rows(weight, blocks, i))
            # Only now, when the registers of the block rows are free. The rows are
            # still under way.
            rocdl.sched_barrier(0)
            out_norm = ex.load(ex.row_buf(out_norm_ptr))
            prefixes, owns = [], []
            for row, there in zip(rows, here):
                prefixes.append(ex.load(ex.row_buf(prefix_ptr, row, there)))
                owns.append(ex.load_own(row, there))
            rocdl.sched_barrier(0)
            deltas, received = ex.receive(armed, owns)
            _finish(rows, here, deltas, prefixes, weight, scored, out_norm)
            ex.end(received, rows, here)

        ex.send_and_sum()
        if ex.reader >= fx.Int32(0):
            _read()

    @flyc.jit
    def launch_allreduce_attn_res(
        inp_ptr: fx.Int64,
        state_ptr: fx.Int64,
        blocks_ptr: fx.Int64,
        prefix_ptr: fx.Int64,
        norm_ptr: fx.Int64,
        qk_ptr: fx.Int64,
        out_norm_ptr: fx.Int64,
        inbox0: fx.Int64,
        inbox1: fx.Int64,
        inbox2: fx.Int64,
        inbox3: fx.Int64,
        block_stride: fx.Int32,
        meta: fx.Int32,
        limit: fx.Int32,
        eps: fx.Float32,
        inbox4: fx.Int64,
        inbox5: fx.Int64,
        inbox6: fx.Int64,
        inbox7: fx.Int64,
        ar_ptr: fx.Int64,
        out_ptr: fx.Int64,
        scale_ptr: fx.Int64,
        out_eps: fx.Float32,
        quant_max: fx.Float32,
        blocks: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        allreduce_attn_res(
            inp_ptr,
            state_ptr,
            blocks_ptr,
            prefix_ptr,
            norm_ptr,
            qk_ptr,
            out_norm_ptr,
            inbox0,
            inbox1,
            inbox2,
            inbox3,
            block_stride,
            meta,
            limit,
            eps,
            inbox4,
            inbox5,
            inbox6,
            inbox7,
            ar_ptr,
            out_ptr,
            scale_ptr,
            out_eps,
            quant_max,
        ).launch(grid=(blocks, 1, 1), block=(threads, 1, 1), stream=stream)

    launch_allreduce_attn_res.func.__name__ = f"launch_{name}"
    launch_allreduce_attn_res.compile_hints["llvm_options"] = {
        "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
        "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    }
    return launch_allreduce_attn_res
