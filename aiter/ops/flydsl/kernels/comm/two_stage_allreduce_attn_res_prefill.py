# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""AttnRes read as the row epilogue of the exact two-stage all-reduce (two_stage_allreduce.py), for prefill.

Per row: S comes straight from the tmp buffer of the rank that owns the row, ps = prefix + S, online softmax over
the nvb bank rows with a bank prefetch, output RMSNorm; S is never written to HBM. The prefix is bit-exact with
aiter's two-stage all-reduce.

Operands (in the transport's slots): op0 prefix, op1 bank, op2 cw, op3 ow, op4 out, op5 pout;
iarg0 bank stride per token, iarg1 bank stride per bank row (elements).

Knob (besides the transport's):
  ps_round  round ps to bf16 before scoring and mixing, as the reference and SGLang's attn_res_hip do (changes out,
            closer to the reference); FlyQuickAllReduceAttnResPrefill.fused() turns it on unless knobs sets ps_round=0
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T

from aiter.ops.flydsl.kernels.comm.transport import (
    WORLD,
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    _to_sgpr_i64,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from aiter.ops.flydsl.kernels.comm.two_stage_allreduce import (
    _dpp_sum,
    _ld16,
    _lds_barrier,
    compile_hints,
    make_two_stage_allreduce_kernel,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64

__all__ = ["AttnResRowEpilogue", "build", "compile_hints"]

NSLOT = 2
NVAL = 2  # block-sum values per call


class AttnResRowEpilogue:
    KNOBS = ("ps_round",)

    def __init__(self, H, nvb, eps, out_eps, knobs=None):
        self.H = int(H)
        self.nvb = int(nvb)
        self.eps = float(eps)
        self.out_eps = float(out_eps)
        self.ps_round = bool(int((knobs or {}).get("ps_round", 0)))
        self.name = f"fused_ar_attnres_v{self.nvb}"
        # block sums per row; an odd count would hand the next row the slot the last one is still being read from
        self.odd = (self.nvb + 2) % 2 == 1

    def lds(self, nwaves):
        return {"part": fx.Array[fx.Float32, NVAL * NSLOT * int(nwaves), 16]}

    def bind(self, ctx):
        return _BoundAttnResRow(self, ctx)


class _BoundAttnResRow:
    def __init__(self, epi, ctx):
        self.e = epi
        self.c = ctx
        self.PF = 2 if ctx.APT <= 4 else 1
        self.INV_H = 1.0 / epi.H
        self.zero8 = fx.Vector.from_elements([fx.Float32(0.0)] * ctx.ATOM, fx.Float32)

    def f32x8(self, buf, col_f32):
        lo = _buffer_load(buf, col_f32, 4, fx.Float32)
        hi = _buffer_load(buf, col_f32 + fx.Int32(4), 4, fx.Float32)
        return fx.Vector.from_elements(
            [lo[e] for e in range_constexpr(4)] + [hi[e] for e in range_constexpr(4)],
            fx.Float32,
        )

    def block_sum(self, vals, slot, par=None):
        """par (odd block-sum count per row only): the turn's parity, flips the slot every turn."""
        NW = self.c.NWAVES
        wave = self.c.wave
        part = self.part
        if const_expr(par is None):
            base = fx.Int32(slot * NVAL * NW)
        else:
            base = ((fx.Int32(slot) + par) % fx.Int32(2)) * fx.Int32(NVAL * NW)
        for i in range_constexpr(len(vals)):
            if const_expr(par is None):
                off = fx.Int32(slot * NVAL * NW + i * NW) + wave
            else:
                off = base + fx.Int32(i * NW) + wave
            fx.ptr_store(_dpp_sum(vals[i]), part + fx.Int64(off))
        _lds_barrier()
        res = []
        for i in range_constexpr(len(vals)):
            t = fx.Float32(0.0)
            for w in range_constexpr(NW):
                if const_expr(par is None):
                    off = fx.Int32(slot * NVAL * NW + i * NW + w)
                else:
                    off = base + fx.Int32(i * NW + w)
                t = t + fx.Float32(part[off])
            res.append(t)
        return res

    def dot_sq(self, vs):
        d = fx.Float32(0.0)
        q = fx.Float32(0.0)
        for k in range_constexpr(self.c.APT):
            d = d + fx.Float32(
                (vs[k] * self.cws[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
            )
            q = q + fx.Float32(
                (vs[k] * vs[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
            )
        return [d, q]

    def masked(self, k, v):
        return self.valids[k].select(v, self.zero8) if self.c.TAIL else v

    def setup(self):
        c = self.c

        def buf(p, t):
            return _buffer_ptr(_to_sgpr_i64(buf_base_i64(p)), t, 16)

        o0, o1, o2, o3, o4, o5 = c.ops
        self.part = c.lds.part.ptr
        self.pre_buf = buf(o0, T.i32)
        self.bank_buf = buf(o1, T.i32)
        self.cw_buf = buf(o2, T.f32)
        self.ow_buf = buf(o3, T.f32)
        self.out_buf = buf(o4, T.i32)
        self.pout_buf = buf(o5, T.i32)
        self.atoms, self.cols, self.valids, self.cws = [], [], [], []
        for k in range_constexpr(c.APT):
            a_ = c.tid + fx.Int32(k * c.THREADS)
            valid = a_ < fx.Int32(c.A_TOTAL)
            sa = valid.select(a_, fx.Int32(0)) if c.TAIL else a_
            self.atoms.append(sa)
            self.cols.append(sa * fx.Int32(c.ATOM_I32))
            self.valids.append(valid)
            self.cws.append(self.f32x8(self.cw_buf, sa * fx.Int32(c.ATOM)))

    def row(self, row, turn):
        _attn_res_row(self, row, turn)


@flyc.jit
def _attn_res_row(r, row, turn):
    e = r.e
    c = r.c
    APT = c.APT
    ATOM_I32 = c.ATOM_I32
    nvb = e.nvb
    PF = r.PF
    INV_H = r.INV_H
    EPS = e.eps
    cols = r.cols
    valids = r.valids
    rbase = row * fx.Int32(c.ROW_I32)
    bbase = row * fx.Int32(c.iargs[0])
    s_base, s_row = c.row_src(row)
    # odd block-sum count per row: alternate the slot parity per turn (else the next row's first write
    # lands in the slot the last sum of this row is still being read from)
    sb = (turn % fx.Int32(2)) if e.odd else None

    def slot(i):
        return i % 2

    def load_row(b):
        brow = (bbase + fx.Int32(b) * fx.Int32(c.iargs[1])) // fx.Int32(2)
        return [
            _buffer_load(r.bank_buf, brow + cols[k], ATOM_I32, fx.Int32)
            for k in range_constexpr(APT)
        ]

    o = []
    for k in range_constexpr(APT):
        praw = _buffer_load(r.pre_buf, rbase + cols[k], ATOM_I32, fx.Int32)
        p = atom_bf16_to_f32(praw)
        sv = atom_bf16_to_f32(_ld16(s_base, s_row + r.atoms[k]))
        if const_expr(e.ps_round):
            pb = atom_f32_to_bf16(p + sv)
            ps = r.masked(k, atom_bf16_to_f32(pb))
            if valids[k]:
                _buffer_store(r.pout_buf, rbase + cols[k], pb)
        else:
            ps = r.masked(k, p + sv)
            if valids[k]:
                _buffer_store(r.pout_buf, rbase + cols[k], atom_f32_to_bf16(ps))
        o.append(ps)
    queue = [load_row(b) for b in range_constexpr(min(PF, nvb))]
    d, q = r.block_sum(r.dot_sq(o), slot(0), sb)
    with fx.fastmath("afn"):
        m = d * fmath.rsqrt(q * INV_H + EPS)
    acc = fx.Float32(1.0)
    for b in range_constexpr(nvb):
        cur = queue.pop(0)
        if const_expr(b + PF < nvb):
            queue.append(load_row(b + PF))
        v = [r.masked(k, atom_bf16_to_f32(cur[k])) for k in range_constexpr(APT)]
        d, q = r.block_sum(r.dot_sq(v), slot(b + 1), sb)
        with fx.fastmath("afn"):
            s = d * fmath.rsqrt(q * INV_H + EPS)
        mn = (s > m).select(s, m)
        rr = fmath.exp(m - mn)
        p = fmath.exp(s - mn)
        acc = acc * rr + p
        o = [o[k] * rr + v[k] * p for k in range_constexpr(APT)]
        m = mn
    inv = fx.Float32(1.0) / acc
    o = [o[k] * inv for k in range_constexpr(APT)]
    fin_slot = (nvb + 1) % 2
    sq = fx.Float32(0.0)
    for k in range_constexpr(APT):
        sq = sq + fx.Float32((o[k] * o[k]).reduce(ReductionOp.ADD, fastmath="reassoc"))
    (tot,) = r.block_sum([sq], fin_slot, sb)
    with fx.fastmath("afn"):
        rs = fmath.rsqrt(tot * INV_H + e.out_eps)
    for k in range_constexpr(APT):
        ow = r.f32x8(r.ow_buf, cols[k] * fx.Int32(2))
        if valids[k]:
            _buffer_store(r.out_buf, rbase + cols[k], atom_f32_to_bf16(o[k] * rs * ow))


def build(H, nvb, nwg, nwaves, rank, eps, out_eps, world=WORLD, knobs=None, gbar=0):
    """The fused prefill all-reduce + AttnRes read launch. Arguments: in_tab, tmp_tab, flag_tab, prefix, bank, cw,
    ow, out, pout, bank stride per token, bank stride per bank row, M, x, ws, stream."""
    epi = AttnResRowEpilogue(H, nvb, eps, out_eps, knobs)
    return make_two_stage_allreduce_kernel(
        H, nwg, nwaves, rank, epi, world=world, knobs=knobs, gbar=gbar
    )
