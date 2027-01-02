# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Varlen helper kernels of the KDA chunk backward (``aiter.ops.flydsl.kda_chunk_bwd``).

* ``compile_varlen_tables``: the bounded chunk tables a captured (CUDA / HIP
  graph) varlen call needs, built on the device from ``cu_seqlens`` in one
  launch, without a host round trip. Integer-only, so they equal the
  host-built tables.
* ``compile_varlen_gate_sums``: ``dA_log`` / ``dt_bias`` gradients summed over
  the real chunks' per-chunk partials, in a fixed order that does not depend on
  the padded row count (a captured call matches the eager one bit for bit).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from .kda_chunk_bwd import (
    BT,
    K,
    _flat,
    _lds,
    _min,
    _results,
    _sel,
    _zero,
    ldg,
    ldi,
    lds_ld,
    lds_st,
    stg,
)

# Partial rows each gate-sum step loads before adding them in order (kernel
# trace, MI355X, H12, ~510 rows: 16 -> 21.5 us, 32 -> 18.5 us, 64 the same).
SUM_ROWS = 32


def sti(view, i, val):
    frag = fx.make_rmem_tensor(1, fx.Int32)
    frag.store(fx.Vector.from_elements([fx.Int32(val)], dtype=fx.Int32))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    fx.copy(atom, frag, fx.slice(view, (i, None)))


@functools.cache
def compile_varlen_tables(NP: int, CU_STRIDE: int = 1):
    """Bounded varlen tables of ``N <= NP`` sequences (``NP`` a power of two,
    64 .. 1024), one workgroup of ``NP`` threads (``CU_STRIDE`` 2: ``cu`` is
    the int32 view of an int64 ``cu_seqlens``, read at its low words):

    * ``co`` ``[N + 1]``: chunk offsets (exclusive cumsum of the per-sequence
      chunk counts, an LDS scan with thread ``n`` owning sequence ``n``);
    * ``cu_ext`` ``[N + 3]``: ``cu_seqlens`` followed by two ``pad`` entries;
    * ``ci`` ``[nt_bound + 1, 2]``: ``(sequence, chunk)`` of every real chunk in
      order, ``(N + 1, 0)`` padding, then ``(real chunk count, 0)``. Chunk ``i``
      belongs to the last sequence whose chunks start at or before it (a binary
      search on ``co``; empty sequences own none).
    """
    assert NP & (NP - 1) == 0 and 64 <= NP <= 1024
    assert CU_STRIDE in (1, 2)
    LOG = NP.bit_length() - 1

    @fx.struct
    class Smem:
        incl: fx.Array[fx.Int32, NP, 16]

    @flyc.kernel(name="kda_bwd_varlen_tables_flydsl")
    def kernel(
        cu: fx.Tensor,
        co: fx.Tensor,
        cu_ext: fx.Tensor,
        ci: fx.Tensor,
        N: fx.Int32,
        nt_bound: fx.Int32,
        pad: fx.Int32,
    ):
        t = fx.thread_idx.x
        zero = fx.Int32(0)
        cu_v = _flat(cu, None)
        co_v = _flat(co, None)
        ce_v = _flat(cu_ext, None)
        ci_v = _flat(ci, None)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_incl = lds.incl.view(fx.make_layout(NP, 1))

        def cu_at(n):
            return ldi(cu_v, n * CU_STRIDE)

        own = t < N
        tc = _sel(own, t, zero)
        lo = cu_at(tc)
        incl = _sel(own, (cu_at(tc + 1) - lo + (BT - 1)) // BT, zero)
        s_incl[t] = incl
        gpu.barrier()
        for k in range_constexpr(LOG):
            d = 1 << k
            far = t >= d
            prev = s_incl[_sel(far, t - d, zero)]
            incl = incl + _sel(far, prev, zero)
            gpu.barrier()
            s_incl[t] = incl
            gpu.barrier()
        total = s_incl[N - 1]

        if own:
            sti(co_v, t + 1, incl)
            sti(ce_v, t, lo)
        if t == 0:
            sti(co_v, zero, zero)
            sti(ce_v, N, cu_at(N))
            sti(ce_v, N + 1, pad)
            sti(ce_v, N + 2, pad)
            sti(ci_v, nt_bound * 2, total)
            sti(ci_v, nt_bound * 2 + 1, zero)

        def co_at(n):
            return _sel(n > zero, s_incl[_sel(n > zero, n - 1, zero)], zero)

        for it in range(t, nt_bound, fx.Int32(NP)):
            i = fx.Int32(it)
            seq = zero
            for s in range_constexpr(LOG + 1):
                cand = _min(seq + fx.Int32(1 << (LOG - s)), N)
                seq = _sel(co_at(cand) <= i, cand, seq)
            live = i < total
            sti(ci_v, i * 2, _sel(live, seq, N + 1))
            sti(ci_v, i * 2 + 1, _sel(live, i - co_at(seq), zero))

    @flyc.jit
    def launch(
        cu: fx.Tensor,
        co: fx.Tensor,
        cu_ext: fx.Tensor,
        ci: fx.Tensor,
        N: fx.Int32,
        nt_bound: fx.Int32,
        pad: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(cu, co, cu_ext, ci, N, nt_bound, pad).launch(
            grid=(1, 1, 1), block=(NP, 1, 1), stream=stream
        )

    return launch


@functools.cache
def compile_varlen_gate_sums(H: int, has_db: bool):
    """``dA[h]`` and (``has_db``) ``db[h * K + c]`` from the ``[rows, 1, H, K]``
    fp32 partials, over the first ``co[N]`` rows only. Thread ``c`` adds the
    rows in order, ``SUM_ROWS`` loads at a time; ``dA`` then adds the ``K``
    column sums in order."""

    @fx.struct
    class Smem:
        acc: fx.Array[fx.Float32, K, 16]

    @flyc.kernel(name="kda_bwd_varlen_gate_sum_flydsl")
    def kernel(
        dA_part: fx.Tensor,
        db_part: fx.Tensor,
        dA: fx.Tensor,
        db: fx.Tensor,
        co: fx.Tensor,
        N: fx.Int32,
    ):
        h = fx.block_idx.x
        c = fx.thread_idx.x
        nt = ldi(_flat(co, None), N)
        a_v = _flat(dA_part, None)
        b_v = _flat(db_part, None)
        steps = (nt + (SUM_ROWS - 1)) // SUM_ROWS
        for blk, st in range(0, steps, 1, init=[_zero(), _zero()]):
            r0 = fx.Int32(blk) * SUM_ROWS
            va, vb = [], []
            for e in range_constexpr(SUM_ROWS):
                ok = r0 + e < nt
                off = (_sel(ok, r0 + e, 0) * H + h) * K + c
                va.append(_sel(ok, ldg(a_v, off, fx.Float32), _zero()))
                if const_expr(has_db):
                    vb.append(_sel(ok, ldg(b_v, off, fx.Float32), _zero()))
            acc_a, acc_b = st[0], st[1]
            for e in range_constexpr(SUM_ROWS):
                acc_a = acc_a + va[e]
                if const_expr(has_db):
                    acc_b = acc_b + vb[e]
            res = yield [acc_a, acc_b]
        acc = _results(res, 2)
        if const_expr(has_db):
            stg(_flat(db, None), h * K + c, acc[1], fx.Float32)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_acc = _lds(lds.acc, K)
        lds_st(s_acc, c, acc[0])
        gpu.barrier()
        if c == 0:
            tot = _zero()
            for j in range_constexpr(K):
                tot = tot + lds_ld(s_acc, fx.Int32(j))
            stg(_flat(dA, None), h, tot, fx.Float32)

    @flyc.jit
    def launch(
        dA_part: fx.Tensor,
        db_part: fx.Tensor,
        dA: fx.Tensor,
        db: fx.Tensor,
        co: fx.Tensor,
        N: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(dA_part, db_part, dA, db, co, N).launch(
            grid=(H, 1, 1), block=(K, 1, 1), stream=stream
        )

    return launch
