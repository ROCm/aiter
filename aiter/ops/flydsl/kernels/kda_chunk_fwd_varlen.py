# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Varlen chunk tables of the KDA chunk forward (``aiter.ops.flydsl.kda_chunk_fwd``),
built on the device from ``cu_seqlens`` in one launch, without a host round
trip, for a captured (CUDA / HIP graph) call. Integer-only, so they equal the
host-built tables.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr

from .kda_chunk_fwd import BT, _flat, _min, _sel, ldg_i32


def sti(view, i, val):
    frag = fx.make_rmem_tensor(1, fx.Int32)
    frag.store(fx.Vector.from_elements([fx.Int32(val)], dtype=fx.Int32))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    fx.copy(atom, frag, fx.slice(view, (i, None)))


@functools.cache
def compile_varlen_chunk_tables(NP: int):
    """Chunk tables of ``N <= NP`` sequences (``NP`` a power of two, 64 ..
    1024), one workgroup of ``NP`` threads:

    * ``offsets`` ``[N + 1]``: K5's ``chunk_offsets`` (exclusive cumsum of the
      per-sequence chunk counts, an LDS scan with thread ``n`` owning
      sequence ``n``);
    * ``cbos`` / ``clen`` ``[nt_bound]``: first packed token and length of
      chunk ``i``, which belongs to the last sequence whose chunks start at or
      before it (a binary search on ``offsets``; empty sequences own none);
      ``0`` / ``0`` past the real chunk count.
    """
    assert NP & (NP - 1) == 0 and 64 <= NP <= 1024
    LOG = NP.bit_length() - 1

    @fx.struct
    class Smem:
        incl: fx.Array[fx.Int32, NP, 16]

    @flyc.kernel(name="kda_fwd_varlen_tables_flydsl")
    def kernel(
        cu: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        offsets: fx.Tensor,
        N: fx.Int32,
        nt_bound: fx.Int32,
    ):
        t = fx.thread_idx.x
        zero = fx.Int32(0)
        cu_v = _flat(cu, None)
        cb_v = _flat(cbos, None)
        cl_v = _flat(clen, None)
        off_v = _flat(offsets, None)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        s_incl = lds.incl.view(fx.make_layout(NP, 1))

        own = t < N
        tc = _sel(own, t, zero)
        lo = ldg_i32(cu_v, tc)
        incl = _sel(own, (ldg_i32(cu_v, tc + 1) - lo + (BT - 1)) // BT, zero)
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
            sti(off_v, t + 1, incl)
        if t == 0:
            sti(off_v, zero, zero)

        def off_at(n):
            return _sel(n > zero, s_incl[_sel(n > zero, n - 1, zero)], zero)

        for it in range(t, nt_bound, fx.Int32(NP)):
            i = fx.Int32(it)
            seq = zero
            for s in range_constexpr(LOG + 1):
                cand = _min(seq + fx.Int32(1 << (LOG - s)), N)
                seq = _sel(off_at(cand) <= i, cand, seq)
            seq = _min(seq, N - 1)
            b0 = ldg_i32(cu_v, seq) + (i - off_at(seq)) * BT
            ln = ldg_i32(cu_v, seq + 1) - b0
            ln = _sel(i < total, _min(_sel(ln > zero, ln, zero), fx.Int32(BT)), zero)
            live = ln > zero
            sti(cb_v, i, _sel(live, b0, zero))
            sti(cl_v, i, ln)

    @flyc.jit
    def launch(
        cu: fx.Tensor,
        cbos: fx.Tensor,
        clen: fx.Tensor,
        offsets: fx.Tensor,
        N: fx.Int32,
        nt_bound: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(cu, cbos, clen, offsets, N, nt_bound).launch(
            grid=(1, 1, 1), block=(NP, 1, 1), stream=stream
        )

    return launch
