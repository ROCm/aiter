# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""RESEARCH PROTOTYPE (PR #7157 review item 3, not for merge): the Kimi-K3 AttnRes read as an epilogue of the
FlyDSL mesh all-reduce, to measure against the prefill port (fused_ar_attn_res_prefill.py).

The mesh hands its epilogue a whole gathered tile: ``rows_per_tile`` token rows, reduced on the wire codec (fp16 here,
the exact-lap codec), dequantized to packed fp16. At hidden 7168 the fused geometry is block 896 (14 waves), one 16 B
atom per thread per row, eight rows per tile, so a token row lives in one workgroup and needs no exchange between
workgroups. Per row:

    prefix  = bf16(residual + bf16(S))                     -> res_out (the new residual)
    B_k     = bank[t, k] (k < nvb), B_nvb = prefix         (the candidates)
    partials: dot_k = sum B_k * cw, G_ij = sum B_i * B_j   (N + N(N//2+1) values, N = nvb + 1, G in circulant order)
    score_k = dot_k * rsqrt(G_kk / H + eps), w = softmax(score), mix = sum_k w_k B_k,
    out     = bf16(mix * rsqrt(w^T G w / H + eps) * ow)

The partials are summed over a wave by a butterfly that also scatters them (after it lane l holds the wave's sum of
value l, 63 shuffles for up to 64 values instead of 6 per value), then over the 14 waves through LDS, one barrier per
row (two LDS slots by row parity). Every wave then runs the decode kernel's lane-parallel finish (_finish of
fused_ar_attn_res.py) on the same totals into its own weight slots, so no second barrier.

Operands (the mesh's fused signature): res_in_ptr = residual, res_out_ptr = prefix out, w_ptr = cw (fp32, hidden),
q_scale_ptr = ow (fp32, hidden), q_ptr = bank ([M, nb, hidden] bf16, contiguous), eps = score and output eps.
"""

import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from .fused_ar_attn_res import _finish, _finish_idx
from .quick_allreduce_codec import _atom_bf16_to_f16
from .quick_allreduce_fusions import (
    make_row_io,
    make_wave_partials,
    quick_reduce_row_block_at,
)
from .transport import (
    ATOMS,
    WAVE,
    _buffer_load,
    _buffer_ptr,
    _to_sgpr_i64,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)

ATOM_ELEMS = 8
ATOM_I32 = 4
WSLOT = 16  # weight slots per wave (N <= 15)


def _atom_f16_to_f32(atom):
    return fx.Vector(atom).bitcast(fx.Float16).to(fx.Float32)


def _lane_bit(lane, o):
    return ((lane // fx.Int32(o)) % fx.Int32(2)) == fx.Int32(1)


def _reduce_scatter_wave(get, lane):
    """*get(i)* (i < 64) builds this lane's value i, or returns None for 0 -> lane l holds the sum over the wave of
    value l. The first butterfly step builds values i and i + 32 just before it combines them, so at most about 32
    values are live at once (the 896-thread block has 128 VGPRs per lane)."""
    o = WAVE // 2
    bit = _lane_bit(lane, o)
    vals = []
    for i in range(o):
        lo, hi = get(i), get(i + o)
        if lo is None and hi is None:
            vals.append(None)
            continue
        lo_ = fx.Float32(0.0) if lo is None else lo
        hi_ = fx.Float32(0.0) if hi is None else hi
        vals.append(bit.select(hi_, lo_) + bit.select(lo_, hi_).shuffle_xor(o, WAVE))
    o //= 2
    while o >= 1:
        half = len(vals) // 2
        bit = _lane_bit(lane, o)
        nxt = []
        for i in range(half):
            lo, hi = vals[i], vals[i + half]
            if lo is None and hi is None:
                nxt.append(None)
                continue
            lo_ = fx.Float32(0.0) if lo is None else lo
            hi_ = fx.Float32(0.0) if hi is None else hi
            keep = bit.select(hi_, lo_)
            send = bit.select(lo_, hi_)
            nxt.append(keep + send.shuffle_xor(o, WAVE))
        vals = nxt
        o //= 2
    return fx.Float32(0.0) if vals[0] is None else vals[0]


def _fdot2(a2, b2, c):
    # raw v_dot2_f32_bf16: FlyDSL 0.6.0 has no packed bf16 dot op (as gdn_fused_prefill._fdot2)
    return fx.Float32(
        rocdl.fdot2_f32_bf16(T.f32, a2.ir_value(), b2.ir_value(), c.ir_value()).result
    )


def _dot8(a, b):
    """sum(a * b) of two bf16x8 vectors in f32: four v_dot2_f32_bf16 (products exact, f32 accumulate)."""
    acc = fx.Float32(0.0)
    for p in range(4):
        acc = _fdot2(
            a.shuffle(a, [2 * p, 2 * p + 1]), b.shuffle(b, [2 * p, 2 * p + 1]), acc
        )
    return acc


class MeshAttnResEpilogue:
    fusion = "attn_res"
    takes_operands = True
    padded = False
    wide_rows = True
    low_latency = False

    def __init__(self, *, hidden, block, world_size, nvb, nb):
        self.hidden = int(hidden)
        self.h_pad = self.hidden
        self.block, self.atoms_per_row = quick_reduce_row_block_at(
            self.hidden, world_size, block, wide_rows=True
        )
        if self.atoms_per_row != 1:
            raise ValueError(
                f"prototype: one atom per row (hidden {hidden} gives {self.atoms_per_row})"
            )
        self.nvb = int(nvb)
        self.nb = int(nb)
        if not 1 <= self.nvb <= min(self.nb, 14):
            raise ValueError(f"nvb {nvb} out of range (nb {nb})")
        self.n_cand = self.nvb + 1
        n = self.n_cand
        self.ng = n * (n // 2 + 1)
        self.halfd = n // 2 if n % 2 == 0 else -1
        self.nv = n + self.ng
        assert self.nv <= WAVE, self.nv
        self.rows_per_tile = ATOMS
        self.n_waves = self.block // WAVE
        self.row_stride_i32 = self.hidden // 2
        self.hbm_tile_bytes = self.rows_per_tile * self.row_stride_i32 * 4
        # two parity slots of n_waves x 64 partials, then WSLOT weights per wave
        self.part_floats = 2 * self.n_waves * WAVE
        self.partial_floats = self.part_floats + self.n_waves * WSLOT
        self._partials = make_wave_partials(self.partial_floats)

    @property
    def tag(self):
        return f"_attnres_h{self.hidden}_v{self.nvb}_nb{self.nb}"

    def spec(self):
        return {
            "fusion": self.fusion,
            "hidden": self.hidden,
            "h_pad": self.h_pad,
            "padded": False,
            "atoms_per_row": self.atoms_per_row,
            "rows_per_tile": self.rows_per_tile,
            "nvb": self.nvb,
            "nb": self.nb,
            "low_latency": False,
        }

    def bind(self, **kwargs):
        return _BoundMeshAttnRes(self, **kwargs)


class _BoundMeshAttnRes:
    def __init__(
        self,
        epi,
        *,
        tid,
        nbytes,
        num_tiles,
        inp_ptr,
        out_ptr,
        res_in_ptr,
        res_out_ptr,
        w_ptr,
        eps,
        w_bias,
        q_ptr,
        q_scale_ptr,
        allocator,
    ):
        self.epi = epi
        self.tid = tid
        self.eps = eps
        io = make_row_io(
            tid=tid,
            nbytes=nbytes,
            num_tiles=num_tiles,
            block=epi.block,
            atoms_per_row=1,
            rows_per_tile=epi.rows_per_tile,
            row_stride_i32=epi.row_stride_i32,
            padded=False,
            hidden=epi.hidden,
            bound_rows=True,
        )
        self.io = io
        self.out_buf = io.operand(out_ptr)
        self.res_in_buf = io.operand(res_in_ptr)
        self.pre_buf = io.operand(res_out_ptr)
        self.in_buf = io.operand(inp_ptr)
        self.lds = allocator.allocate(epi._partials).peek().wave.ptr
        self.wave = tid // fx.Int32(WAVE)
        self.lane = tid % fx.Int32(WAVE)
        # the last live row: a partial last tile's dead rows read row m_last of the bank (their stores are dropped)
        self.m_last = fx.Int32(nbytes // fx.Int64(epi.hidden * 2)) - fx.Int32(1)
        self.bank = _buffer_ptr(_to_sgpr_i64(fx.Int64(q_ptr)), T.i32, 16)
        col_f32 = tid * fx.Int32(ATOM_ELEMS)
        cw = self._f32x8(fx.Int64(w_ptr), col_f32)
        # cw as two bf16 vectors (hi + lo, 16 mantissa bits) so the dots run on v_dot2_f32_bf16 too
        self.cw_hi = cw.to(fx.BFloat16)
        self.cw_lo = (cw - self.cw_hi.to(fx.Float32)).to(fx.BFloat16)
        self.ow_base = fx.Int64(q_scale_ptr)
        self.col_f32 = col_f32
        self.fin_idx = _finish_idx(self.lane, epi.n_cand, epi.ng, epi.halfd, False)

    @staticmethod
    def _f32x8(base, col):
        buf = _buffer_ptr(_to_sgpr_i64(base), T.f32, 16)
        lo = _buffer_load(buf, col, 4, fx.Float32)
        hi = _buffer_load(buf, col + fx.Int32(4), 4, fx.Float32)
        return fx.Vector.from_elements(
            [lo[e] for e in range(4)] + [hi[e] for e in range(4)], fx.Float32
        )

    def load_atom(self, tile, atom):
        return _atom_bf16_to_f16(self.io.load(self.in_buf, tile, atom))

    def stash_own(self, tile, atom, value):
        """Raw fp16 bits of our reduced chunk, parked in ``out`` (as the RMSNorm epilogue)."""
        self.io.store(self.out_buf, tile, atom, value)

    def unstash_own(self, tile, atom):
        return self.io.load(self.out_buf, tile, atom)

    def prefetch(self, tile):
        return None

    def _bank_row(self, row):
        epi = self.epi
        rowc = (row > self.m_last).select(self.m_last, row)
        base = rowc * fx.Int32(epi.nb * epi.row_stride_i32) + self.tid * fx.Int32(
            ATOM_I32
        )
        return [
            _buffer_load(
                self.bank, base + fx.Int32(k * epi.row_stride_i32), ATOM_I32, fx.Int32
            )
            for k in range(epi.nvb)
        ]

    def finish_tile(self, tile, gathered, pre=None):
        epi = self.epi
        n = epi.n_cand
        lane = self.lane
        isdot = lane < fx.Int32(n)
        dsrc = isdot.select(lane + fx.Int32(n), fx.Int32(0))
        wbuf = self.lds + fx.Int64(
            fx.Int32(epi.part_floats) + self.wave * fx.Int32(WSLOT)
        )
        for r in range_constexpr(epi.rows_per_tile):
            row = tile * fx.Int32(epi.rows_per_tile) + fx.Int32(r)
            bank_raw = self._bank_row(row)
            res = self.io.load(self.res_in_buf, tile, r)
            s_bf = _atom_f16_to_f32(gathered[r]).to(fx.BFloat16).to(fx.Float32)
            pre_i32 = atom_f32_to_bf16(s_bf + atom_bf16_to_f32(res))
            self.io.store(self.pre_buf, tile, r, pre_i32)
            cand = [fx.Vector(b).bitcast(fx.BFloat16) for b in bank_raw] + [
                fx.Vector(pre_i32).bitcast(fx.BFloat16)
            ]

            def get(v, cand=cand):
                if v < n:
                    return _dot8(cand[v], self.cw_hi) + _dot8(cand[v], self.cw_lo)
                kk = v - n
                if kk >= epi.ng:
                    return None
                i, d = kk % n, kk // n
                return _dot8(cand[i], cand[(i + d) % n])

            mine = _reduce_scatter_wave(get, lane)
            slot = (r % 2) * epi.n_waves * WAVE
            self.lds[fx.Int32(slot) + self.wave * fx.Int32(WAVE) + lane] = mine
            gpu.barrier()
            tot = None
            for w in range_constexpr(epi.n_waves):
                v = fx.Float32(self.lds[fx.Int32(slot + w * WAVE) + lane])
                tot = v if tot is None else tot + v
            fd = fx.Float32(gpu.shuffle_idx(tot, dsrc, WAVE))
            _finish(
                tot,
                fd,
                lane,
                wbuf,
                n,
                epi.ng,
                epi.halfd,
                1.0 / epi.hidden,
                False,
                self.fin_idx,
                self.eps,
                self.eps,
            )
            mix = None
            for k in range(n):
                wk = fx.Vector.filled(
                    (ATOM_ELEMS,), fx.Float32(wbuf[fx.Int32(k)]), fx.Float32
                )
                ck = cand[k].to(fx.Float32)
                mix = ck * wk if mix is None else mix + ck * wk
            ow = self._f32x8(self.ow_base, self.col_f32)
            self.io.store(self.out_buf, tile, r, atom_f32_to_bf16(mix * ow))
