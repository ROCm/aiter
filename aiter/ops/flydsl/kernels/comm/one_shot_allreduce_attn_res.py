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

Operands (the schedule has one kernel signature for every build): ``res_out_ptr`` carries the bank pointer (it changes
per call, also inside a graph capture), the prefix goes to ``out_ptr + nbytes`` (out is [2, M, H]: out, prefix), and
a parameter block at ``w_ptr`` holds [cw_ptr, ow_ptr, unused, bank_stride_t, bank_stride_b] as i64 words (stable per
layer, written once outside capture). One tile per workgroup and launch (the host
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
    _finish,
    _finish_idx,
    _from_row_above,
    _load_all,
    _pub_idx,
    _store_tagged,
    _tag,
    _tree_sum,
    _values,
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
MAX_ROWS = 64  # prototype token cap of the exchange slots
ATOM_ELEMS = 8
ATOM_I32 = 4


def pairs(n_cand):
    return [(i, j) for i in range(n_cand) for j in range(i, n_cand)]


@flyc.jit
def _publish2(ptr, mirror, value, epoch, live):
    if live:
        tv = _tag(value, epoch)
        _store_tagged(ptr, tv)
        _store_tagged(mirror, tv)


class OneShotAttnResEpilogue:
    fusion = "attn_res"
    padded = False
    tag = ""

    def __init__(self, *, hidden, nvb, split, atoms, block, grid, n_colors):
        if atoms != 1:
            raise ValueError("prototype: one atom per thread")
        if hidden % (split * block * ATOM_ELEMS):
            raise ValueError(
                f"hidden {hidden} is not split {split} x block {block} x 8"
            )
        self.hidden = int(hidden)
        self.nvb = int(nvb)
        self.split = int(split)
        self.block = int(block)
        self.grid = int(grid)
        self.n_cand = self.nvb + 1
        n = self.n_cand
        # Gram entries in circulant order, as the decode kernel: G[i, (i + d) % N] for d = 0 .. N // 2
        self.ng = n * (n // 2 + 1)
        self.halfd = n // 2 if n % 2 == 0 else -1
        self.nv = n + self.ng
        self.perm = self.nv >= 16 + n
        assert self.nv <= WAVE, self.nv
        self.n_waves = self.block // WAVE
        self.slice = self.hidden // self.split
        # the schedule views (M, hidden) as (M*split, hidden/split)
        self.row_stride_i32 = self.slice // 2
        # one epoch-tagged NV-word slot per (row, part) and its mirror; rows up to the grid's token count
        # a workgroup may take several tiles (grid below tokens * split), so size the slots by the token cap
        self.max_rows = max(self.grid // self.split, MAX_ROWS)
        self.xchg_bytes = self.max_rows * 2 * self.split * self.nv * 8
        self.ncol = (
            self.n_cand + 2
        )  # the candidates, then cw as two bf16 columns (hi, lo)
        assert self.ncol <= 16
        self.lds_bytes = (
            self.n_waves * 256 + WAVE
        ) * 4 + self.n_waves * WAVE * self.ncol * 16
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

    def bind(
        self,
        *,
        tid,
        bid,
        io,
        out_buf,
        res_in_ptr,
        res_out_ptr,
        w_ptr,
        eps,
        xchg_ptr,
        wrap,
        out_ptr,
        nbytes,
        **_unused,
    ):
        return _BoundAttnRes(
            self,
            tid=tid,
            io=io,
            out_buf=out_buf,
            res_in_ptr=res_in_ptr,
            pre_ptr=fx.Int64(out_ptr) + fx.Int64(nbytes),
            bank_ptr=res_out_ptr,
            w_ptr=w_ptr,
            eps=eps,
            xchg_ptr=xchg_ptr,
        )


class _BoundAttnRes:
    def __init__(
        self,
        epi,
        *,
        tid,
        io,
        out_buf,
        res_in_ptr,
        pre_ptr,
        bank_ptr,
        w_ptr,
        eps,
        xchg_ptr,
    ):
        self.epi = epi
        self.tid = tid
        self.io = io
        self.out_buf = out_buf
        self.eps = eps
        self.xchg_ptr = xchg_ptr
        self.res_in_buf = io.operand(res_in_ptr)
        self.res_out_buf = io.operand(pre_ptr)
        prm = _global_ptr(fx.Int64(w_ptr), T.i64, 8)
        self.cw_ptr = fx.Int64(fx.generic_load(prm, dtype=fx.Int64))
        self.ow_ptr = fx.Int64(fx.generic_load(prm + fx.Int64(1), dtype=fx.Int64))
        self.bank_ptr = fx.Int64(bank_ptr)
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
        n = epi.n_cand
        self.pub_idx = _pub_idx(self.lane, n, epi.nv, epi.perm)
        self.fin_idx = _finish_idx(self.lane, n, epi.ng, epi.halfd, epi.perm)

    def _slot(self, row, part):
        """i64 pointer to word 0 of slot (row, part)"""
        epi = self.epi
        base = self.xchg_ptr + (
            fx.Int64(row) * fx.Int64(2 * epi.split) + fx.Int64(part)
        ) * fx.Int64(epi.nv * 8)
        return C._to_ptr_global(base, fx.Int64, 8)

    def _row_part(self, tile):
        row = tile // fx.Int32(self.epi.split)
        return row, tile - row * fx.Int32(self.epi.split)

    def _elem0(self, part):
        """element index of this thread's atom within the row"""
        return part * fx.Int32(self.epi.slice) + self.tid * fx.Int32(ATOM_ELEMS)

    def _load_atom_raw(self, base_i64, elem_off_i64):
        """one atom of 8 bf16 as 4 packed i32 (staged to LDS as is; unpacked only for the mix)"""
        buf = _buffer_ptr(_to_sgpr_i64(base_i64), T.i32, 16)
        return fx.Vector(
            _buffer_load(buf, fx.Int32(elem_off_i64 // fx.Int64(2)), ATOM_I32, fx.Int32)
        )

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
            self._load_atom_raw(
                self.bank_ptr,
                fx.Int64(row) * self.stride_t + fx.Int64(k) * self.stride_b + e0,
            )
            for k in range(epi.nvb)
        ]
        res = self.io.load_tile(self.res_in_buf, tile)
        # cw and ow do not depend on the sum either: load them before the push too
        e0i = self._elem0(part)
        cw = self._load_f32x8(self.cw_ptr, e0i)
        ow = self._load_f32x8(self.ow_ptr, e0i)
        # the epoch: the tag (hi dword) of this slot's word 0, read before the all-reduce instead of after it
        slot = self.xchg_ptr + (
            fx.Int64(row) * fx.Int64(2 * epi.split) + fx.Int64(part)
        ) * fx.Int64(epi.nv * 8)
        self.epoch_raw = fx.Int32(C.load_i32_global_agent(slot + fx.Int64(4)))
        return (res, bank, cw, ow)

    def init_state(self, color):
        return ()

    def finish(self, tile, color, accs, prefetched, state):
        epi = self.epi
        res_atoms, bank, cw, ow = prefetched
        row, part = self._row_part(tile)
        # prefix = bf16(residual + bf16(S)), the all-reduce's bits first
        s_bf = atom_bf16_to_f32(atom_f32_to_bf16(accs[0]))
        pre_i32 = atom_f32_to_bf16(atom_bf16_to_f32(res_atoms[0]) + s_bf)
        self.io.store_tile(self.res_out_buf, tile, [pre_i32])

        # Gram and dots on the matrix core, as the decode kernel builds them: X = [B_0 .. B_{N-1}, cw_hi, cw_lo] as
        # bf16 columns staged through this wave's LDS so lane l feeds column l % 16 of 4 atoms; C += X^T X over the
        # wave's 64 x 8 elements, 16 steps of a 16x16x32 bf16 MFMA
        ncol = epi.ncol
        xrow = ncol * ATOM_I32
        xbase = (
            self.wave * fx.Int32(WAVE * ncol) + self.lane * fx.Int32(ncol)
        ) * fx.Int32(ATOM_I32)
        mcol = (self.lane % fx.Int32(16)) % fx.Int32(ncol)
        rbase = (
            self.wave * fx.Int32(WAVE * ncol)
            + (self.lane // fx.Int32(16)) * fx.Int32(ncol)
            + mcol
        ) * fx.Int32(ATOM_I32)
        raws = list(bank) + [fx.Vector(pre_i32)]
        cwh = fx.Vector(atom_f32_to_bf16(cw))
        cwl = fx.Vector(atom_f32_to_bf16(cw - atom_bf16_to_f32(cwh)))
        for c_, r_ in enumerate(raws + [cwh, cwl]):
            fx.ptr_store(r_, self.xp + fx.Int64(xbase + fx.Int32(c_ * ATOM_I32)))
        gacc = fx.Vector.from_elements([fx.Float32(0.0)] * 4, fx.Float32)
        # LDS reads issued 4 steps ahead of their MFMA (as the decode kernel), the bank unpacking in the MFMA gaps
        nt, la = WAVE // 4, 4
        xld = lambda t_: fx.ptr_load(
            self.xp + fx.Int64(rbase + fx.Int32(t_ * 4 * xrow)), T.vec(4, T.i32)
        )
        xq = [xld(t_) for t_ in range(la)]
        cand = []
        for t_ in range_constexpr(nt):
            xa = fx.Vector(xq[t_]).bitcast(fx.BFloat16)
            if const_expr(t_ + la < nt):
                xq.append(xld(t_ + la))
            self.g_ab.store(xa)
            self.g_c.store(fx.Vector(gacc))
            fx.mma_atom_call(self.g_mma, self.g_c, self.g_ab, self.g_ab, self.g_c)
            gacc = self.g_c.load()
            if const_expr(t_ < len(raws)):
                cand.append(atom_bf16_to_f32(raws[t_]))
        gvec = fx.Vector(gacc)
        for r_ in range_constexpr(4):
            gi = (fx.Int32(4) * (self.lane // fx.Int32(16)) + fx.Int32(r_)) * fx.Int32(
                16
            ) + self.lane % fx.Int32(16)
            fx.ptr_store(
                fx.Float32(gvec[r_]),
                self.part + fx.Int64(self.wave * fx.Int32(256) + gi),
            )
        fgpu.barrier()
        # the decode kernel's lane-parallel read: lane l holds value l of [dots, G in circulant order]; every wave
        # computes it (same values), only wave 0 publishes
        n = epi.n_cand
        i1, i2 = self.pub_idx
        isdot = self.lane < fx.Int32(n)
        tot_c = _tree_sum(
            [
                fx.Float32(self.part[i1 + fx.Int32(w * 256)])
                + isdot.select(
                    fx.Float32(self.part[i2 + fx.Int32(w * 256)]), fx.Float32(0.0)
                )
                for w in range_constexpr(epi.n_waves)
            ]
        )
        # exchange: slots (row, part) and their mirrors (row, part + split), so the other split - 1 are contiguous
        lane_c = (self.lane < fx.Int32(epi.nv)).select(self.lane, fx.Int32(0))
        own = self._slot(row, part) + fx.Int64(lane_c)
        epoch = self.epoch_raw + fx.Int32(1)
        live = (self.wave == fx.Int32(0)) & (self.lane < fx.Int32(epi.nv))
        _publish2(own, own + fx.Int64(epi.split * epi.nv), tot_c, epoch, live)
        ptrs = [own + fx.Int64((k + 1) * epi.nv) for k in range(epi.split - 1)]
        got = C.spin_mailbox(
            lambda: _load_all(ptrs),
            lambda v: _any_missing(v, epi.split - 1, epoch),
            False,
            None,
            None,
            None,
        )
        fsum = _tree_sum([tot_c] + _values(got, epi.split - 1))
        if const_expr(epi.perm):
            dsum = _from_row_above(fsum)
        else:
            dsrc = isdot.select(self.lane + fx.Int32(n), fx.Int32(0))
            dsum = fx.Float32(fgpu.shuffle_idx(fsum, dsrc, WAVE))
        _finish(
            fsum,
            dsum,
            self.lane,
            self.tot,
            n,
            epi.ng,
            epi.halfd,
            1.0 / epi.hidden,
            epi.perm,
            self.fin_idx,
            self.eps,
            self.eps,
        )
        fgpu.barrier()
        # w_k already carries the output scale
        mix = cand[0] * fx.Vector.filled(
            (ATOM_ELEMS,), fx.Float32(self.tot[fx.Int32(0)]), fx.Float32
        )
        for k in range_constexpr(1, n):
            mix = fmath.fma(
                cand[k],
                fx.Vector.filled(
                    (ATOM_ELEMS,), fx.Float32(self.tot[fx.Int32(k)]), fx.Float32
                ),
                mix,
            )
        self.io.store_tile(self.out_buf, tile, [atom_f32_to_bf16(mix * ow)])
        fgpu.barrier()  # LDS reused by the next tile
        return state

    def persist(self, color, state):
        pass
