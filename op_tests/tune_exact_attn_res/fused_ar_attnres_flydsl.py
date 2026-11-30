# SPDX-License-Identifier: MIT
"""Fused TP8 prefill all-reduce + AttnRes, built from the two FlyDSL ports (ar_2stage_flydsl.py,
../flydsl_attnres/attn_res_flydsl.py), one launch geometry NWG workgroups x NWAVES waves for both phases.

  phase 1   main's 2-stage reduce-scatter: this rank's 1/8 of the rows, summed in rank order, bf16, into its tmp
  sync      start/end per-workgroup flags as in main, then a grid barrier on this rank (every block of every rank
            has finished phase 1)
  phase 2   AttnRes per row, grid-stride: S of the row comes straight from the tmp of the rank that owns it
            (M % 8 == 0, so a row is whole on one rank); ps = prefix + S, online softmax over the nvb blocks with a
            two-row bank prefetch, output RMSNorm. S is never written to HBM.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, ReductionOp, T
from flydsl.extension.coop.warp.rocdl import warp_reduce

from aiter.ops.flydsl.kernels import communication_ops_utils as C
from aiter.ops.flydsl.kernels.comm.transport import (
    _buffer_load, _buffer_ptr, _buffer_store, _to_sgpr_i64, atom_bf16_to_f32, atom_f32_to_bf16,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64, current_stream_arg
from ar_2stage_flydsl import CNT_OFF, END_OFF, GBAR_OFF, START_OFF, WAVE, WORLD, FlyAR2Stage, _ld16, _st16

ATOM, ATOM_I32 = 8, 4


def _dpp_sum(v):
    return warp_reduce(v, ReductionOp.ADD, width=WAVE)


def build(M, H, nvb, nwg, nwaves, rank, eps, out_eps):
    M = int(M); H = int(H); nvb = int(nvb); NWG = int(nwg); NWAVES = int(nwaves); RANK = int(rank)
    THREADS = NWAVES * WAVE
    TNUM = THREADS // WORLD
    A_TOTAL = H // ATOM
    NPACKS = M * A_TOTAL
    assert M % WORLD == 0
    PART = NPACKS // WORLD
    MR = M // WORLD                       # rows owned per rank
    START = RANK * PART
    STRIDE = NWG * TNUM
    ITER = (PART + STRIDE - 1) // STRIDE
    APT = (A_TOTAL + THREADS - 1) // THREADS
    TAIL = A_TOTAL % THREADS != 0
    ROW_I32 = H // 2
    TURNS = (M + NWG - 1) // NWG
    INV_H = 1.0 / H
    PF = 2 if APT <= 4 else 1
    NSLOT = 2
    EPS = float(eps); OUT_EPS = float(out_eps)

    @fx.struct
    class Shared:
        stage: fx.Array[fx.Int32, THREADS * 4, 16]
        part: fx.Array[fx.Float32, 2 * NSLOT * NWAVES, 16]

    @flyc.kernel(name=f"fused_ar_attnres_m{M}_v{nvb}_g{NWG}_w{NWAVES}_r{RANK}", known_block_size=[THREADS, 1, 1])
    def fused_kernel(in_tab: fx.Tensor, tmp_tab: fx.Tensor, flag_tab: fx.Tensor,
                     prefix_ptr: fx.Tensor, bank_ptr: fx.Tensor, cw_ptr: fx.Tensor, ow_ptr: fx.Tensor,
                     out_ptr: fx.Tensor, pout_ptr: fx.Tensor, bank_stride_t: Int32, bank_stride_b: Int32):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        warp_id = tid // fx.Int32(TNUM)
        lane = tid % fx.Int32(TNUM)
        wave = tid // fx.Int32(WAVE)
        shs = fx.SharedAllocator().allocate(Shared).peek()
        sh = shs.stage.ptr
        part = shs.part.ptr

        it_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(in_tab)), T.i64, 8)
        tt_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(tmp_tab)), T.i64, 8)
        ft_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(flag_tab)), T.i64, 8)
        my_flags = _buffer_load(ft_tab, fx.Int32(RANK), 1, fx.Int64)[0]
        my_tmp = _buffer_load(tt_tab, fx.Int32(RANK), 1, fx.Int64)[0]
        peer_sel = (tid < fx.Int32(WORLD)).select(tid, fx.Int32(0))
        peer_flags = _buffer_load(ft_tab, peer_sel, 1, fx.Int64)[0]
        src_in = _buffer_load(it_tab, warp_id, 1, fx.Int64)[0]

        def faddr(word):
            return my_flags + (word * fx.Int32(4)).to(fx.Int64)

        cnt_addr = faddr(fx.Int32(CNT_OFF) + bid)
        flag = C.load_i32_global_system(cnt_addr) + fx.Int32(1)
        if tid < fx.Int32(WORLD):
            C.store_i32_global_system_monotonic(
                peer_flags + ((fx.Int32(START_OFF) + bid * fx.Int32(WORLD) + fx.Int32(RANK)) * fx.Int32(4)).to(fx.Int64),
                flag)
            C.spin_until_ge_i32_system(faddr(fx.Int32(START_OFF) + bid * fx.Int32(WORLD) + tid), flag)
        rocdl.s_barrier()

        # ---- phase 1: reduce-scatter (main's stage 1) ----
        it = fx.Int32(0)
        while it < fx.Int32(ITER):
            idx = fx.Int32(START) + bid * fx.Int32(TNUM) + lane + it * fx.Int32(STRIDE)
            live = idx < fx.Int32(START + PART)
            v = _ld16(src_in, live.select(idx, fx.Int32(START)))
            for e in range_constexpr(4):
                fx.ptr_store(v[e], sh + fx.Int64(tid * fx.Int32(4) + fx.Int32(e)))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            if warp_id == fx.Int32(0):
                acc = atom_bf16_to_f32(fx.Vector.from_elements(
                    [fx.Int32(sh[lane * fx.Int32(4) + fx.Int32(e)]) for e in range_constexpr(4)], fx.Int32))
                for r in range_constexpr(1, WORLD):
                    base = (fx.Int32(r * TNUM) + lane) * fx.Int32(4)
                    acc = acc + atom_bf16_to_f32(fx.Vector.from_elements(
                        [fx.Int32(sh[base + fx.Int32(e)]) for e in range_constexpr(4)], fx.Int32))
                if live:
                    _st16(my_tmp, idx - fx.Int32(START), atom_f32_to_bf16(acc))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            it = it + fx.Int32(1)

        # ---- end_sync, then a grid barrier on this rank ----
        rocdl.s_waitcnt(vmcnt=0)
        rocdl.s_barrier()
        flag2 = flag + fx.Int32(1)
        if tid < fx.Int32(WORLD):
            C.store_i32_global_system_release(
                peer_flags + ((fx.Int32(END_OFF) + bid * fx.Int32(WORLD) + fx.Int32(RANK)) * fx.Int32(4)).to(fx.Int64),
                flag2)
            C.spin_until_ge_i32_system(faddr(fx.Int32(END_OFF) + bid * fx.Int32(WORLD) + tid), flag2, acquire=True)
        rocdl.s_barrier()
        if tid == fx.Int32(0):
            C.store_i32_global_system_monotonic(cnt_addr, flag2)
            gaddr = faddr(fx.Int32(GBAR_OFF))
            C.fence_system_release()
            a = fx.Int32(C.atomic_add_agent_one_as(gaddr, 1))
            target = ((a // fx.Int32(NWG)) + fx.Int32(1)) * fx.Int32(NWG)
            C.spin_until_ge_i32_agent(gaddr, target)
            C.fence_system_acquire()
        rocdl.s_barrier()

        # ---- phase 2: AttnRes per row, S from the owner rank's tmp ----
        pre_buf = _buffer_ptr(_to_sgpr_i64(buf_base_i64(prefix_ptr)), T.i32, 16)
        bank_buf = _buffer_ptr(_to_sgpr_i64(buf_base_i64(bank_ptr)), T.i32, 16)
        cw_buf = _buffer_ptr(_to_sgpr_i64(buf_base_i64(cw_ptr)), T.f32, 16)
        ow_buf = _buffer_ptr(_to_sgpr_i64(buf_base_i64(ow_ptr)), T.f32, 16)
        out_buf = _buffer_ptr(_to_sgpr_i64(buf_base_i64(out_ptr)), T.i32, 16)
        pout_buf = _buffer_ptr(_to_sgpr_i64(buf_base_i64(pout_ptr)), T.i32, 16)
        zero8 = fx.Vector.from_elements([fx.Float32(0.0)] * ATOM, fx.Float32)

        def f32x8(buf, col_f32):
            lo = _buffer_load(buf, col_f32, 4, fx.Float32)
            hi = _buffer_load(buf, col_f32 + fx.Int32(4), 4, fx.Float32)
            return fx.Vector.from_elements([lo[e] for e in range_constexpr(4)] + [hi[e] for e in range_constexpr(4)],
                                           fx.Float32)

        atoms = []; cols = []; valids = []; cws = []
        for k in range_constexpr(APT):
            a_ = tid + fx.Int32(k * THREADS)
            valid = a_ < fx.Int32(A_TOTAL)
            sa = valid.select(a_, fx.Int32(0)) if TAIL else a_
            atoms.append(sa); cols.append(sa * fx.Int32(ATOM_I32)); valids.append(valid)
            cws.append(f32x8(cw_buf, sa * fx.Int32(ATOM)))

        def masked(k, v):
            return valids[k].select(v, zero8) if TAIL else v

        def block_sum(vals, slot):
            base = slot * NSLOT * NWAVES
            for i in range_constexpr(len(vals)):
                fx.ptr_store(_dpp_sum(vals[i]), part + fx.Int64(fx.Int32(base + i * NWAVES) + wave))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            res = []
            for i in range_constexpr(len(vals)):
                t = fx.Float32(0.0)
                for w in range_constexpr(NWAVES):
                    t = t + fx.Float32(part[fx.Int32(base + i * NWAVES + w)])
                res.append(t)
            return res

        def dot_sq(vs):
            d = fx.Float32(0.0); q = fx.Float32(0.0)
            for k in range_constexpr(APT):
                d = d + fx.Float32((vs[k] * cws[k]).reduce(ReductionOp.ADD, fastmath="reassoc"))
                q = q + fx.Float32((vs[k] * vs[k]).reduce(ReductionOp.ADD, fastmath="reassoc"))
            return [d, q]

        turn = fx.Int32(0)
        while turn < fx.Int32(TURNS):
            row = bid + turn * fx.Int32(NWG)
            if row < fx.Int32(M):
                rbase = row * fx.Int32(ROW_I32)
                bbase = row * fx.Int32(bank_stride_t)
                owner = row // fx.Int32(MR)
                s_base = _buffer_load(tt_tab, owner, 1, fx.Int64)[0]
                s_row = (row - owner * fx.Int32(MR)) * fx.Int32(A_TOTAL)

                def load_row(b):
                    brow = (bbase + fx.Int32(b) * fx.Int32(bank_stride_b)) // fx.Int32(2)
                    return [_buffer_load(bank_buf, brow + cols[k], ATOM_I32, fx.Int32) for k in range_constexpr(APT)]

                o = []
                for k in range_constexpr(APT):
                    p = atom_bf16_to_f32(_buffer_load(pre_buf, rbase + cols[k], ATOM_I32, fx.Int32))
                    sv = atom_bf16_to_f32(_ld16(s_base, s_row + atoms[k]))
                    ps = masked(k, p + sv)
                    if valids[k]:
                        _buffer_store(pout_buf, rbase + cols[k], atom_f32_to_bf16(ps))
                    o.append(ps)
                queue = [load_row(b) for b in range_constexpr(min(PF, nvb))]
                d, q = block_sum(dot_sq(o), 0)
                with fx.fastmath("afn"):
                    m = d * fmath.rsqrt(q * INV_H + EPS)
                acc = fx.Float32(1.0)
                for b in range_constexpr(nvb):
                    cur = queue.pop(0)
                    if const_expr(b + PF < nvb):
                        queue.append(load_row(b + PF))
                    v = [masked(k, atom_bf16_to_f32(cur[k])) for k in range_constexpr(APT)]
                    d, q = block_sum(dot_sq(v), (b + 1) % 2)
                    with fx.fastmath("afn"):
                        s = d * fmath.rsqrt(q * INV_H + EPS)
                    mn = (s > m).select(s, m)
                    r = fmath.exp(m - mn)
                    p = fmath.exp(s - mn)
                    acc = acc * r + p
                    o = [o[k] * r + v[k] * p for k in range_constexpr(APT)]
                    m = mn
                inv = fx.Float32(1.0) / acc
                o = [o[k] * inv for k in range_constexpr(APT)]
                sq = fx.Float32(0.0)
                for k in range_constexpr(APT):
                    sq = sq + fx.Float32((o[k] * o[k]).reduce(ReductionOp.ADD, fastmath="reassoc"))
                (tot,) = block_sum([sq], (nvb + 1) % 2)
                with fx.fastmath("afn"):
                    rs = fmath.rsqrt(tot * INV_H + OUT_EPS)
                for k in range_constexpr(APT):
                    ow = f32x8(ow_buf, cols[k] * fx.Int32(2))
                    if valids[k]:
                        _buffer_store(out_buf, rbase + cols[k], atom_f32_to_bf16(o[k] * rs * ow))
            turn = turn + fx.Int32(1)

    @flyc.jit
    def launch(in_tab, tmp_tab, flag_tab, prefix_ptr, bank_ptr, cw_ptr, ow_ptr, out_ptr, pout_ptr,
               bank_stride_t: Int32, bank_stride_b: Int32, stream: fx.Stream = fx.Stream(None)):
        fused_kernel(in_tab, tmp_tab, flag_tab, prefix_ptr, bank_ptr, cw_ptr, ow_ptr, out_ptr, pout_ptr,
                     bank_stride_t, bank_stride_b).launch(grid=(fx.Int64(NWG), 1, 1), block=(THREADS, 1, 1),
                                                          stream=stream)

    return launch


class FusedARAttnRes(FlyAR2Stage):
    def fused(self, inp, prefix, bank, cw, ow, out, pout, nwg, nwaves, eps=1e-6, out_eps=1e-6):
        M, H = inp.shape
        n = inp.numel()
        assert n <= self.max_numel and M % WORLD == 0
        self.inbuf[:n].copy_(inp.view(-1))
        key = ("fused", M, H, bank.shape[1], int(nwg), int(nwaves))
        if getattr(self, "_last_fused", None) != (int(nwg),):
            # the grid-barrier target is a multiple of NWG: restart the counter when the geometry changes
            torch.cuda.synchronize(inp.device); self.flags[GBAR_OFF].zero_(); torch.cuda.synchronize(inp.device)
            self._last_fused = (int(nwg),)
        args = (self.in_tab, self.tmp_tab, self.flag_tab, prefix, bank, cw, ow, out, pout,
                bank.stride(0), bank.stride(1), current_stream_arg(inp.device))
        if (cf := self._launch.get(key)) is None:
            self._launch[key] = flyc.compile(build(M, H, bank.shape[1], nwg, nwaves, self.rank, eps, out_eps), *args)
        else:
            cf(*args)
        return out, pout
