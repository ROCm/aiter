# SPDX-License-Identifier: MIT
"""RESEARCH PROTOTYPE (branch attn_res_oneshot_epilogue_SILOTIGER-1277, not for merge): the Kimi-K3 decode
AttnRes read as an epilogue of the one-shot all-reduce schedule (Ville's review of #7157, item 2).

The schedule hands each workgroup the fp32 sum S of its tile -- a 1/split slice of one token row (split build) --
and this epilogue does, per slice:

    prefix  = bf16(residual + bf16(S))                     -> residual_out
    B_k     = bank[t, k] (k < nvb), B_nvb = prefix          (the candidates, one 8-element atom per thread)
    partials: dot_k = sum B_k * cw, G_ij = sum B_i * B_j    (NV = N + N(N+1)/2 values, N = nvb + 1)

then sums the partials over the workgroup (wave DPP sums + LDS), exchanges them with the row's other split - 1
workgroups as epoch-tagged fp32 words (the decode kernel's exchange; the one-shot's _xchg_join carries one
non-negative fixed-point value, these are 54 signed values at nvb 8), and finishes the read:

    score_k = dot_k * rsqrt(G_kk / H + eps), w = softmax(score), mix = sum_k w_k B_k,
    out     = bf16(mix * rsqrt(w^T G w / H + eps) * ow)

Extra operands ride a parameter block at ``w_ptr`` (the schedule has one kernel signature for every build):
[cw_ptr, ow_ptr, bank_ptr, bank_stride_t, bank_stride_b] as i64 words. One tile per workgroup and launch (the host
launches grid = tokens * split); geometry split 7, block 128, 1 atom per thread at H 7168.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import gpu as fgpu
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as C
from aiter.ops.flydsl.kernels.comm.fused_ar_attn_res import (
    _any_missing,
    _load_tagged,
    _store_tagged,
    _tag,
)
from aiter.ops.flydsl.kernels.comm.transport import (
    _buffer_load,
    _buffer_ptr,
    _global_ptr,
    _to_sgpr_i64,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)

WAVE = 64
ATOM_ELEMS = 8
ATOM_I32 = 4


def pairs(n_cand):
    return [(i, j) for i in range(n_cand) for j in range(i, n_cand)]


@flyc.jit
def _publish(ptr, value, epoch, live):
    if live:
        _store_tagged(ptr, _tag(value, epoch))


class OneShotAttnResEpilogue:
    fusion = "attn_res"
    padded = False
    tag = ""

    def __init__(self, *, hidden, nvb, split, atoms, block, grid, n_colors):
        if atoms != 1:
            raise ValueError("prototype: one atom per thread")
        if hidden % (split * block * ATOM_ELEMS):
            raise ValueError(f"hidden {hidden} is not split {split} x block {block} x 8")
        self.hidden = int(hidden)
        self.nvb = int(nvb)
        self.split = int(split)
        self.block = int(block)
        self.grid = int(grid)
        self.n_cand = self.nvb + 1
        self.pairs = pairs(self.n_cand)
        self.nv = self.n_cand + len(self.pairs)
        assert self.nv <= WAVE, self.nv
        self.n_waves = self.block // WAVE
        self.slice = self.hidden // self.split
        # the schedule views (M, hidden) as (M*split, hidden/split)
        self.row_stride_i32 = self.slice // 2
        # one epoch-tagged NV-word slot per (row, part); rows up to the grid's token count
        self.max_rows = self.grid // self.split
        self.xchg_bytes = self.max_rows * self.split * self.nv * 8
        self.ncol = self.n_cand + 2  # the candidates, then cw as two bf16 columns (hi, lo)
        assert self.ncol <= 16
        self.lds_bytes = (self.n_waves * 256 + WAVE) * 4 + self.n_waves * WAVE * self.ncol * 16
        self.tag = f"_ar{self.nvb}"

        @fx.struct
        class _Shared:
            part: fx.Array[fx.Float32, self.n_waves * 256, 16]
            tot: fx.Array[fx.Float32, WAVE, 16]
            xpose: fx.Array[fx.Int32, self.n_waves * WAVE * self.ncol * ATOM_I32, 16]

        self._shared = _Shared

    def spec(self) -> dict:
        return {
            "fusion": self.fusion,
            "hidden": self.hidden,
            "h_pad": None,
            "padded": False,
            "split": self.split,
            "xchg_bytes": self.xchg_bytes,
        }

    def bind(self, *, tid, bid, io, out_buf, res_in_ptr, res_out_ptr, w_ptr, eps, xchg_ptr, wrap):
        return _BoundAttnRes(self, tid=tid, io=io, out_buf=out_buf, res_in_ptr=res_in_ptr,
                             res_out_ptr=res_out_ptr, w_ptr=w_ptr, eps=eps, xchg_ptr=xchg_ptr)


class _BoundAttnRes:
    def __init__(self, epi, *, tid, io, out_buf, res_in_ptr, res_out_ptr, w_ptr, eps, xchg_ptr):
        self.epi = epi
        self.tid = tid
        self.io = io
        self.out_buf = out_buf
        self.eps = eps
        self.xchg_ptr = xchg_ptr
        self.res_in_buf = io.operand(res_in_ptr)
        self.res_out_buf = io.operand(res_out_ptr)
        prm = _global_ptr(fx.Int64(w_ptr), T.i64, 8)
        self.cw_ptr = fx.Int64(fx.generic_load(prm, dtype=fx.Int64))
        self.ow_ptr = fx.Int64(fx.generic_load(prm + fx.Int64(1), dtype=fx.Int64))
        self.bank_ptr = fx.Int64(fx.generic_load(prm + fx.Int64(2), dtype=fx.Int64))
        self.stride_t = fx.Int64(fx.generic_load(prm + fx.Int64(3), dtype=fx.Int64))
        self.stride_b = fx.Int64(fx.generic_load(prm + fx.Int64(4), dtype=fx.Int64))
        sh = fx.SharedAllocator().allocate(epi._shared).peek()
        self.part = sh.part.ptr
        self.tot = sh.tot.ptr
        self.xp = sh.xpose.ptr
        self.g_mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
        self.g_ab = fx.make_rmem_tensor(8, fx.BFloat16)
        self.g_c = fx.make_rmem_tensor(4, fx.Float32)
        self.wave = tid // fx.Int32(WAVE)
        self.lane = tid % fx.Int32(WAVE)

    def _row_part(self, tile):
        row = tile // fx.Int32(self.epi.split)
        return row, tile - row * fx.Int32(self.epi.split)

    def _elem0(self, part):
        """element index of this thread's atom within the row"""
        return part * fx.Int32(self.epi.slice) + self.tid * fx.Int32(ATOM_ELEMS)

    def _load_atom_bf16(self, base_i64, elem_off_i64):
        buf = _buffer_ptr(_to_sgpr_i64(base_i64), T.i32, 16)
        return atom_bf16_to_f32(_buffer_load(buf, fx.Int32(elem_off_i64 // fx.Int64(2)), ATOM_I32, fx.Int32))

    def _load_f32x8(self, base_i64, elem_off):
        buf = _buffer_ptr(_to_sgpr_i64(base_i64), T.i32, 16)
        lo = _buffer_load(buf, elem_off, ATOM_I32, fx.Int32)
        hi = _buffer_load(buf, elem_off + fx.Int32(4), ATOM_I32, fx.Int32)
        vals = [fx.Vector(lo).bitcast(fx.Float32)[e] for e in range(4)] + [
            fx.Vector(hi).bitcast(fx.Float32)[e] for e in range(4)
        ]
        return fx.Vector.from_elements(vals, fx.Float32)

    def prefetch(self, tile):
        epi = self.epi
        row, part = self._row_part(tile)
        e0 = fx.Int64(self._elem0(part))
        bank = [
            self._load_atom_bf16(
                self.bank_ptr,
                fx.Int64(row) * self.stride_t + fx.Int64(k) * self.stride_b + e0,
            )
            for k in range(epi.nvb)
        ]
        res = self.io.load_tile(self.res_in_buf, tile)
        return (res, bank)

    def init_state(self, color):
        return ()

    def finish(self, tile, color, accs, prefetched, state):
        epi = self.epi
        res_atoms, bank = prefetched
        row, part = self._row_part(tile)
        # prefix = bf16(residual + bf16(S)), the all-reduce's bits first
        s_bf = atom_bf16_to_f32(atom_f32_to_bf16(accs[0]))
        pre_i32 = atom_f32_to_bf16(atom_bf16_to_f32(res_atoms[0]) + s_bf)
        self.io.store_tile(self.res_out_buf, tile, [pre_i32])
        cand = bank + [atom_bf16_to_f32(pre_i32)]
        e0 = self._elem0(part)
        cw = self._load_f32x8(self.cw_ptr, e0)
        ow = self._load_f32x8(self.ow_ptr, e0)

        # Gram and dots on the matrix core, as the decode kernel builds them: X = [B_0 .. B_{N-1}, cw_hi, cw_lo] as
        # bf16 columns staged through this wave's LDS so lane l feeds column l % 16 of 4 atoms; C += X^T X over the
        # wave's 64 x 8 elements, 16 steps of a 16x16x32 bf16 MFMA
        ncol = epi.ncol
        xrow = ncol * ATOM_I32
        xbase = (self.wave * fx.Int32(WAVE * ncol) + self.lane * fx.Int32(ncol)) * fx.Int32(ATOM_I32)
        mcol = (self.lane % fx.Int32(16)) % fx.Int32(ncol)
        rbase = (
            self.wave * fx.Int32(WAVE * ncol) + (self.lane // fx.Int32(16)) * fx.Int32(ncol) + mcol
        ) * fx.Int32(ATOM_I32)
        raws = [fx.Vector(atom_f32_to_bf16(c)) for c in bank] + [fx.Vector(pre_i32)]
        cwh = fx.Vector(atom_f32_to_bf16(cw))
        cwl = fx.Vector(atom_f32_to_bf16(cw - atom_bf16_to_f32(cwh)))
        for c_, r_ in enumerate(raws + [cwh, cwl]):
            fx.ptr_store(r_, self.xp + fx.Int64(xbase + fx.Int32(c_ * ATOM_I32)))
        gacc = fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)
        for t_ in range_constexpr(WAVE // 4):
            xa = fx.Vector(
                fx.ptr_load(self.xp + fx.Int64(rbase + fx.Int32(t_ * 4 * xrow)), T.vec(4, T.i32))
            ).bitcast(fx.BFloat16)
            self.g_ab.store(xa)
            self.g_c.store(fx.Vector(gacc))
            fx.mma_atom_call(self.g_mma, self.g_c, self.g_ab, self.g_ab, self.g_c)
            gacc = self.g_c.load()
        gvec = fx.Vector(gacc)
        for r_ in range_constexpr(4):
            gi = (fx.Int32(4) * (self.lane // fx.Int32(16)) + fx.Int32(r_)) * fx.Int32(16) + self.lane % fx.Int32(16)
            fx.ptr_store(fx.Float32(gvec[r_]), self.part + fx.Int64(self.wave * fx.Int32(256) + gi))
        fgpu.barrier()
        # lane v takes value v: a dot (C[v][N] + C[v][N + 1]) or a Gram entry C[i][j]
        n = epi.n_cand
        i1 = fx.Int32(0)
        i2 = fx.Int32(0)
        for v in range_constexpr(epi.nv):
            if v < n:
                a1, a2 = v * 16 + n, v * 16 + n + 1
            else:
                i, j = epi.pairs[v - n]
                a1, a2 = i * 16 + j, -1
            hit = self.lane == fx.Int32(v)
            i1 = hit.select(fx.Int32(a1), i1)
            i2 = hit.select(fx.Int32(a2), i2)
        has2 = i2 >= fx.Int32(0)
        i2c = has2.select(i2, fx.Int32(0))
        wg = fx.Float32(0.0)
        for w in range_constexpr(epi.n_waves):
            wg = wg + fx.Float32(self.part[fx.Int32(w * 256) + i1]) + has2.select(
                fx.Float32(self.part[fx.Int32(w * 256) + i2c]), fx.Float32(0.0)
            )
        # exchange with the row's other workgroups: slot (row, part) holds NV tagged words
        lane_c = (self.lane < fx.Int32(epi.nv)).select(self.lane, fx.Int32(0))
        row_base = self.xchg_ptr + fx.Int64(row) * fx.Int64(epi.split * epi.nv * 8)
        own = C._to_ptr_global(row_base + fx.Int64(part) * fx.Int64(epi.nv * 8), fx.Int64, 8) + fx.Int64(lane_c)
        epoch = fx.Int32(
            fx.Vector.from_elements([_load_tagged(own - fx.Int64(lane_c))], fx.Int64).bitcast(fx.Int32)[1]
        ) + fx.Int32(1)
        live = (self.wave == fx.Int32(0)) & (self.lane < fx.Int32(epi.nv))
        fgpu.barrier()  # every wave read the old epoch before wave 0 overwrites the slot
        _publish(own, wg, epoch, live)
        others = [
            C._to_ptr_global(row_base, fx.Int64, 8) + fx.Int64(lane_c) + fx.Int64(p) * fx.Int64(epi.nv)
            for p in range(epi.split)
        ]
        got = C.spin_mailbox(
            lambda: fx.Vector.from_elements([_load_tagged(p) for p in others], fx.Int64),
            lambda v: _any_missing(v, epi.split, epoch),
            False,
            None,
            None,
            None,
        )
        gf = got.bitcast(fx.Float32)
        tot = gf[0]
        for p in range_constexpr(1, epi.split):
            tot = tot + gf[2 * p]
        self.tot[self.lane] = tot
        fgpu.barrier()
        t = [fx.Float32(self.tot[fx.Int32(v)]) for v in range(epi.nv)]
        n = epi.n_cand
        inv_h = fx.Float32(1.0 / epi.hidden)
        gram = {}
        for idx, (i, j) in enumerate(epi.pairs):
            gram[(i, j)] = gram[(j, i)] = t[n + idx]
        score = [t[k] * fmath.rsqrt(gram[(k, k)] * inv_h + self.eps) for k in range(n)]
        mx = score[0]
        for k in range(1, n):
            mx = (score[k] > mx).select(score[k], mx)
        ex = [fmath.exp(score[k] - mx) for k in range(n)]
        den = ex[0]
        for k in range(1, n):
            den = den + ex[k]
        w = [ex[k] / den for k in range(n)]
        # w^T G w with G symmetric: the diagonal once, each pair twice (45 terms at nvb 8, not 81)
        msq = fx.Float32(0.0)
        for i in range(n):
            wi = w[i]
            acc = wi * gram[(i, i)]
            for j in range(i + 1, n):
                acc = acc + fx.Float32(2.0) * w[j] * gram[(i, j)]
            msq = msq + wi * acc
        scale = fmath.rsqrt(msq * inv_h + self.eps)
        mix = cand[0] * fx.Vector.filled((ATOM_ELEMS,), w[0], fx.Float32)
        for k in range_constexpr(1, n):
            mix = mix + cand[k] * fx.Vector.filled((ATOM_ELEMS,), w[k], fx.Float32)
        out = mix * fx.Vector.filled((ATOM_ELEMS,), scale, fx.Float32) * ow
        self.io.store_tile(self.out_buf, tile, [atom_f32_to_bf16(out)])
        fgpu.barrier()  # LDS reused by the next tile
        return state

    def persist(self, color, state):
        pass
