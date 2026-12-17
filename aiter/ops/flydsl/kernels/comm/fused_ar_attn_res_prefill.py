# SPDX-License-Identifier: MIT
"""Fused prefill all-reduce + AttnRes read in one launch of NWG workgroups x NWAVES waves. The all-reduce follows
aiter's exact two-stage custom all-reduce (cross_device_reduce_2stage): bf16 on the wire, fp32 accumulation in rank
order, so the prefix is bit-exact with it; the AttnRes read takes the place of its second (all-gather) stage. The flag
layout is in fused_attn_res_layout.py.

  phase 1   reduce-scatter: this rank's 1/WORLD of the rows (M % WORLD == 0, a row is whole on one rank), summed in
            rank order, rounded to bf16, into its tmp buffer
  sync      per-workgroup end flags with every peer, then a grid barrier on this rank
  phase 2   AttnRes read per row: S comes straight from the tmp of the rank that owns the row, ps = prefix + S,
            online softmax over the nvb bank rows with a bank prefetch, output RMSNorm; S is never written to HBM

Knobs (off = the build above; the shipped launch is in the policy file):
  ps_round  round ps to bf16 before scoring and mixing, as the reference and SGLang's attn_res_hip do (changes out,
            closer to the reference); FlyQuickAllReduceAttnResPrefill.fused() turns it on unless knobs sets ps_round=0
  row_map   order of the rows a rank walks in phase 2: 0 row = bid + turn * NWG; 1 rotate by this rank's rows;
            2 interleave the owners (logical row l -> owner (l + rank) % WORLD), so the rows in flight read S from
            every peer at once; 3 as 2, the owner also rotated per turn (needs NWG % WORLD == 0)
  rs_wgs    only the first rs_wgs workgroups run the reduce-scatter; the phase-2 grid can be wider
  stag      phase-2 start stagger: workgroup bid waits ((bid // WORLD) % 4) * stag us after the grid barrier, so the
            remote S loads of the four groups of an owner do not start at once
  cpq       in-kernel copy-in in cpq chunks (needs rs_wgs < nwg): the workgroups outside the reduce-scatter copy the
            other owners' rows of the input into the registered buffer and flag each chunk to the peers; the
            reduce-scatter waits for a chunk's flags and reads this rank's own rows from the input
  cpq_l     cpq with light sync (uncached data heap): no system release / acquire around the chunk flags
  lsync     light end sync and grid barrier on the uncached heaps: no system release before the flags, no acquire
            after the spins; lsync=2 also lets the workgroups outside the reduce-scatter skip the end sync
  p2d       phase-2 rows handed out dynamically: the first row is bid, later ones come from a local counter
  gbar      grid-barrier slot (one per NWG, so interleaved geometries never share a barrier)
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, ReductionOp, T
from flydsl.extension.coop.warp.rocdl import warp_reduce

from aiter.ops.flydsl.kernels import communication_ops_utils as C
from aiter.ops.flydsl.kernels.comm.fused_attn_res_layout import (
    CHC_OFF,
    CHE_OFF,
    CHF_OFF,
    CHQ_MAX,
    CNT_OFF,
    END_OFF,
    GBAR_OFF,
    P2D_OFF,
    START_OFF,
)
from aiter.ops.flydsl.kernels.comm.transport import (
    WAVE,
    WORLD,
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    _to_sgpr_i64,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64

ATOM, ATOM_I32 = 8, 4


def _ld16(base_i64, pack):
    """16-byte global load of pack index *pack* (i32) from base."""
    return fx.generic_load(C._ptr_plus(base_i64, pack * fx.Int32(4), 4), count=4)


def _st16(base_i64, pack, vec):
    """16-byte global store of *vec* to pack index *pack* (i32) of base."""
    fx.generic_store(C._ptr_plus(base_i64, pack * fx.Int32(4), 4), vec)


KNOBS = ("ps_round", "row_map", "rs_wgs", "stag", "cpq", "cpq_l", "lsync", "p2d")


# The workgroup barriers stay raw s_waitcnt + s_barrier: with all 14 as fgpu.barrier() the compiler moved vmcnt waits and
# loads across them, and the kernel took 1.3-2.6 % longer per call at 1024-2048 tokens (TP8, CUDA graph, ABBA, two runs
# each, 2026-12-17; 2048 tokens nvb 8: 177.0 against 173.6 us).


def _lds_barrier():
    """LDS writes visible to the workgroup; global loads keep flying."""
    rocdl.s_waitcnt(lgkmcnt=0)
    rocdl.s_barrier()


def _mem_barrier():
    """Every wave's global stores done, then the barrier."""
    rocdl.s_waitcnt(vmcnt=0)
    rocdl.s_barrier()


def _barrier():
    """The barrier alone: the waits it needs were issued before it."""
    rocdl.s_barrier()


def _dpp_sum(v):
    return warp_reduce(v, ReductionOp.ADD, width=WAVE)


def knob_tag(kn):
    return "".join(f"_{k}{int(kn[k])}" for k in KNOBS if int(kn.get(k, 0)))


def build(H, nvb, nwg, nwaves, rank, eps, out_eps, world=WORLD, knobs=None, gbar=0):
    H = int(H)
    nvb = int(nvb)
    NWG = int(nwg)
    NWAVES = int(nwaves)
    RANK = int(rank)
    WORLD_ = int(world)
    kn = {k: int(v) for k, v in (knobs or {}).items() if int(v)}
    unknown = set(kn) - set(KNOBS)
    assert not unknown, f"unknown knobs {unknown}"
    PS_ROUND = bool(kn.get("ps_round", 0))
    ROW_MAP = int(kn.get("row_map", 0))
    assert ROW_MAP in (0, 1, 2, 3)
    assert ROW_MAP != 3 or NWG % int(world) == 0, "row_map=3 needs NWG % WORLD == 0"
    RSW = int(kn.get("rs_wgs", 0)) or NWG
    assert 1 <= RSW <= NWG
    STAG = int(kn.get("stag", 0))
    CPQ = int(kn.get("cpq", 0))
    assert CPQ in (0, 1, 2, 4, 8, 16) and CPQ <= CHQ_MAX
    CPQ_L = bool(kn.get("cpq_l", 0))
    assert not CPQ_L or CPQ, "cpq_l needs cpq"
    assert not CPQ or RSW < NWG, "cpq needs rs_wgs < nwg"
    LSYNC = int(kn.get("lsync", 0))
    assert LSYNC in (0, 1, 2)
    P2D = bool(kn.get("p2d", 0))
    assert int(gbar) < 64, "slot"
    GB = int(gbar)
    THREADS = NWAVES * WAVE
    TNUM = THREADS // WORLD_
    A_TOTAL = H // ATOM
    assert THREADS % WORLD_ == 0
    assert NWG <= 1024, "per-block flag slots"
    STRIDE = NWG * TNUM
    APT = (A_TOTAL + THREADS - 1) // THREADS
    TAIL = A_TOTAL % THREADS != 0
    ROW_I32 = H // 2
    INV_H = 1.0 / H
    PF = 2 if APT <= 4 else 1
    NSLOT = 2
    NVAL = 2  # block-sum values per call
    # block sums per row; an odd count would hand the next row the slot the last one is still being read from
    NSUM = nvb + 2
    ODD = NSUM % 2 == 1
    EPS = float(eps)
    OUT_EPS = float(out_eps)
    # the token count is a launch argument, so one build serves every M (M % WORLD == 0, checked by the host)
    name = f"fused_ar_attnres_v{nvb}_g{NWG}_w{NWAVES}_r{RANK}"
    if WORLD_ != 8:
        name += f"_W{WORLD_}"
    name += knob_tag(kn)
    if GB:
        name += f"_gb{GB}"

    @fx.struct
    class Shared:
        stage: fx.Array[fx.Int32, THREADS * 4, 16]
        part: fx.Array[fx.Float32, NVAL * NSLOT * NWAVES, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def fused_kernel(
        in_tab: fx.Tensor,
        tmp_tab: fx.Tensor,
        flag_tab: fx.Tensor,
        prefix_ptr: fx.Tensor,
        bank_ptr: fx.Tensor,
        cw_ptr: fx.Tensor,
        ow_ptr: fx.Tensor,
        out_ptr: fx.Tensor,
        pout_ptr: fx.Tensor,
        bank_stride_t: Int32,
        bank_stride_b: Int32,
        m_rows: Int32,
        x_ptr: fx.Tensor,
        ws_ptr: fx.Tensor,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        # sizes from the token count M (a launch argument): rows owned per rank, packs per rank's part, its first
        # pack, reduce-scatter iterations, phase-2 turns
        M_ = fx.Int32(m_rows)
        MR_ = M_ // fx.Int32(WORLD_)
        PART_ = MR_ * fx.Int32(A_TOTAL)
        START_ = fx.Int32(RANK) * PART_
        ITER_ = (PART_ + fx.Int32(STRIDE - 1)) // fx.Int32(STRIDE)
        TURNS_ = (M_ + fx.Int32(NWG - 1)) // fx.Int32(NWG)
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
        peer_sel = (tid < fx.Int32(WORLD_)).select(tid, fx.Int32(0))
        peer_flags = _buffer_load(ft_tab, peer_sel, 1, fx.Int64)[0]
        src_in = _buffer_load(it_tab, warp_id, 1, fx.Int64)[0]
        if const_expr(CPQ):
            # this rank's own rows come straight from the input (the host copied only the other owners' rows)
            src_in = (warp_id == fx.Int32(RANK)).select(buf_base_i64(x_ptr), src_in)

        def faddr(word):
            return my_flags + (word * fx.Int32(4)).to(fx.Int64)

        # the call counters (start / end flags, cpq epoch) grow without reset and wrap at 2**31 after about a
        # billion calls: every wait on them compares the wrapping difference (spin_until_reached_i32_system)
        cnt_addr = faddr(fx.Int32(CNT_OFF) + bid)
        flag = C.load_i32_global_system(cnt_addr) + fx.Int32(1)
        # grid barrier of this slot: an arrival counter and a generation word. The generation is read here, before
        # this workgroup arrives; only the last arrival of the call bumps it, so the others wait for a change
        # (no order, no wrap) and the counter is back at 0 for the next call.
        gb_cnt = faddr(fx.Int32(GBAR_OFF + GB * 2))
        gb_gen = faddr(fx.Int32(GBAR_OFF + GB * 2 + 1))
        gen0 = C.load_i32_global_system(gb_gen)
        if const_expr(CPQ):
            cq_ep = C.load_i32_global_system(faddr(fx.Int32(CHE_OFF + GB))) + fx.Int32(
                1
            )
            CQ_STRIDE = RSW * TNUM
            CQ_ITER = (PART_ + fx.Int32(CQ_STRIDE - 1)) // fx.Int32(CQ_STRIDE)
            CQ_IPQ = (CQ_ITER + fx.Int32(CPQ - 1)) // fx.Int32(CPQ)
            CQ_CHL = CQ_IPQ * fx.Int32(CQ_STRIDE)  # packs per chunk per owner
            CQ_NH = NWG - RSW
            CQ_U = 4
            CQ_TRIPS = (
                fx.Int32(WORLD_ - 1) * CQ_CHL + fx.Int32(CQ_NH * THREADS * CQ_U - 1)
            ) // fx.Int32(CQ_NH * THREADS * CQ_U)
            cq_x = buf_base_i64(x_ptr)
            cq_in = _buffer_load(it_tab, fx.Int32(RANK), 1, fx.Int64)[0]
            # the bid >= 0 / bid < 0 terms tell LLVM bid is non-negative: unsigned compares, no sign extension
            # of the addresses (dropping them changes the ISA)
            cq_iscp = (bid < fx.Int32(0)) | (bid >= fx.Int32(RSW))
            cq_h = (bid < fx.Int32(0)).select(bid, bid - fx.Int32(RSW))  # copier index
            if cq_iscp:
                cq = fx.Int32(0)
                while cq < fx.Int32(CPQ):
                    ctr = fx.Int32(0)
                    while ctr < CQ_TRIPS:
                        cgi = []
                        cvv = []
                        for u in range_constexpr(CQ_U):
                            item = (
                                (ctr * fx.Int32(CQ_U) + fx.Int32(u)) * fx.Int32(CQ_NH)
                                + cq_h
                            ) * fx.Int32(THREADS) + tid
                            # item // CQ_CHL by compares: a vector division by a runtime value is long, and
                            # jo >= WORLD - 1 only has to mean "past the last owner"
                            jo = fx.Int32(0)
                            for k in range_constexpr(1, WORLD_):
                                jo = jo + (item >= CQ_CHL * fx.Int32(k)).select(
                                    fx.Int32(1), fx.Int32(0)
                                )
                            po = cq * CQ_CHL + (item - jo * CQ_CHL)
                            okc = (jo < fx.Int32(WORLD_ - 1)) & (po < PART_)
                            owc = (fx.Int32(RANK + 1) + jo) % fx.Int32(WORLD_)
                            gpc = okc.select(owc * PART_ + po, fx.Int32(0))
                            cgi.append((gpc, okc))
                            cvv.append(_ld16(cq_x, gpc))
                        for u in range_constexpr(CQ_U):
                            gpc, okc = cgi[u]
                            if okc:
                                _st16(cq_in, gpc, cvv[u])
                        ctr = ctr + fx.Int32(1)
                    _mem_barrier()
                    if tid == fx.Int32(0):
                        if const_expr(not CPQ_L):
                            C.fence_system_release()
                        old = fx.Int32(
                            C.atomic_add_agent_one_as(
                                faddr(fx.Int32(CHC_OFF + GB * CHQ_MAX) + cq), 1
                            )
                        )
                        last = old == fx.Int32(CQ_NH - 1)
                        if last:
                            # the last copier of this chunk: reset the counter for the next call, publish the chunk
                            C.store_i32_global_system_monotonic(
                                faddr(fx.Int32(CHC_OFF + GB * CHQ_MAX) + cq),
                                fx.Int32(0),
                            )
                            if const_expr(not CPQ_L):
                                C.fence_system_acquire()
                        fx.ptr_store(
                            last.select(fx.Int32(1), fx.Int32(0)), sh + fx.Int64(0)
                        )
                    _lds_barrier()
                    cq_last = fx.Int32(sh[fx.Int32(0)])
                    _barrier()
                    if (
                        (cq_last == fx.Int32(1))
                        & (tid < fx.Int32(WORLD_))
                        & (tid != fx.Int32(RANK))
                    ):
                        cq_fa = peer_flags + (
                            (
                                fx.Int32(CHF_OFF + GB * CHQ_MAX * WORLD)
                                + cq * fx.Int32(WORLD)
                                + fx.Int32(RANK)
                            )
                            * fx.Int32(4)
                        ).to(fx.Int64)
                        if const_expr(CPQ_L):
                            C.store_i32_global_system_monotonic(cq_fa, cq_ep)
                        else:
                            C.store_i32_global_system_release(cq_fa, cq_ep)
                    cq = cq + fx.Int32(1)
        if tid < fx.Int32(WORLD_):
            C.store_i32_global_system_monotonic(
                peer_flags
                + (
                    (fx.Int32(START_OFF) + bid * fx.Int32(WORLD_) + fx.Int32(RANK))
                    * fx.Int32(4)
                ).to(fx.Int64),
                flag,
            )
            C.spin_until_reached_i32_system(
                faddr(fx.Int32(START_OFF) + bid * fx.Int32(WORLD_) + tid), flag
            )
        _barrier()

        # ---- phase 1: reduce-scatter (main's stage 1) ----
        if const_expr(RSW != NWG):
            STRIDE_R = RSW * TNUM
            ITER_R = (PART_ + fx.Int32(STRIDE_R - 1)) // fx.Int32(STRIDE_R)
            if (bid >= fx.Int32(0)) & (bid < fx.Int32(RSW)):  # bid >= 0: see cq_iscp
                itw = fx.Int32(0)
                while itw < ITER_R:
                    if const_expr(CPQ):  # noqa: SIM102
                        if itw % CQ_IPQ == fx.Int32(0):
                            # the peers' chunk itw // CQ_IPQ of this rank's part is in their registered buffers
                            if tid < fx.Int32(WORLD_) and tid != fx.Int32(RANK):
                                C.spin_until_reached_i32_system(
                                    faddr(
                                        fx.Int32(CHF_OFF + GB * CHQ_MAX * WORLD)
                                        + (itw // CQ_IPQ) * fx.Int32(WORLD)
                                        + tid
                                    ),
                                    cq_ep,
                                    acquire=not CPQ_L,
                                )
                            _barrier()
                    idxw = (
                        START_ + bid * fx.Int32(TNUM) + lane + itw * fx.Int32(STRIDE_R)
                    )
                    livew = idxw < (START_ + PART_)
                    vw = _ld16(src_in, livew.select(idxw, START_))
                    for e in range_constexpr(4):
                        fx.ptr_store(
                            vw[e], sh + fx.Int64(tid * fx.Int32(4) + fx.Int32(e))
                        )
                    _lds_barrier()
                    if warp_id == fx.Int32(0):
                        accw = atom_bf16_to_f32(
                            fx.Vector.from_elements(
                                [
                                    fx.Int32(sh[lane * fx.Int32(4) + fx.Int32(e)])
                                    for e in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                        )
                        for r in range_constexpr(1, WORLD_):
                            basew = (fx.Int32(r * TNUM) + lane) * fx.Int32(4)
                            accw = accw + atom_bf16_to_f32(
                                fx.Vector.from_elements(
                                    [
                                        fx.Int32(sh[basew + fx.Int32(e)])
                                        for e in range_constexpr(4)
                                    ],
                                    fx.Int32,
                                )
                            )
                        if livew:
                            _st16(my_tmp, idxw - START_, atom_f32_to_bf16(accw))
                    _lds_barrier()
                    itw = itw + fx.Int32(1)
        else:
            it = fx.Int32(0)
            while it < ITER_:
                idx = START_ + bid * fx.Int32(TNUM) + lane + it * fx.Int32(STRIDE)
                live = idx < (START_ + PART_)
                v = _ld16(src_in, live.select(idx, START_))
                for e in range_constexpr(4):
                    fx.ptr_store(v[e], sh + fx.Int64(tid * fx.Int32(4) + fx.Int32(e)))
                _lds_barrier()
                if warp_id == fx.Int32(0):
                    acc = atom_bf16_to_f32(
                        fx.Vector.from_elements(
                            [
                                fx.Int32(sh[lane * fx.Int32(4) + fx.Int32(e)])
                                for e in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                    )
                    for r in range_constexpr(1, WORLD_):
                        base = (fx.Int32(r * TNUM) + lane) * fx.Int32(4)
                        acc = acc + atom_bf16_to_f32(
                            fx.Vector.from_elements(
                                [
                                    fx.Int32(sh[base + fx.Int32(e)])
                                    for e in range_constexpr(4)
                                ],
                                fx.Int32,
                            )
                        )
                    if live:
                        _st16(my_tmp, idx - START_, atom_f32_to_bf16(acc))
                _lds_barrier()
                it = it + fx.Int32(1)

        # ---- phase-2 buffers and per-thread columns ----
        def bufs():
            return (
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(prefix_ptr)), T.i32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(bank_ptr)), T.i32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(cw_ptr)), T.f32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(ow_ptr)), T.f32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(out_ptr)), T.i32, 16),
                _buffer_ptr(_to_sgpr_i64(buf_base_i64(pout_ptr)), T.i32, 16),
            )

        def phys(l):
            """logical row (the walk order) -> physical row; identity when row_map is off"""
            if const_expr(ROW_MAP == 1):
                return (l + fx.Int32(RANK) * MR_) % M_
            if const_expr(ROW_MAP == 2):
                return ((l + fx.Int32(RANK)) % fx.Int32(WORLD_)) * MR_ + l // fx.Int32(
                    WORLD_
                )
            if const_expr(ROW_MAP == 3):
                # as 2, plus the turn l // NWG in the owner: with NWG % WORLD == 0 row_map=2 pins every workgroup to
                # one owner (a quarter of them read only local S and idle at the end); this rotates it per turn
                return (
                    (l + l // fx.Int32(NWG) + fx.Int32(RANK)) % fx.Int32(WORLD_)
                ) * MR_ + l // fx.Int32(WORLD_)
            return l

        zero8 = fx.Vector.from_elements([fx.Float32(0.0)] * ATOM, fx.Float32)

        def f32x8(buf, col_f32):
            lo = _buffer_load(buf, col_f32, 4, fx.Float32)
            hi = _buffer_load(buf, col_f32 + fx.Int32(4), 4, fx.Float32)
            return fx.Vector.from_elements(
                [lo[e] for e in range_constexpr(4)]
                + [hi[e] for e in range_constexpr(4)],
                fx.Float32,
            )

        def block_sum(vals, slot, par=None):
            """par (odd block-sum count per row only): the turn's parity, flips the slot every turn."""
            if const_expr(par is None):
                base = fx.Int32(slot * NVAL * NWAVES)
            else:
                base = ((fx.Int32(slot) + par) % fx.Int32(2)) * fx.Int32(NVAL * NWAVES)
            for i in range_constexpr(len(vals)):
                if const_expr(par is None):
                    off = fx.Int32(slot * NVAL * NWAVES + i * NWAVES) + wave
                else:
                    off = base + fx.Int32(i * NWAVES) + wave
                fx.ptr_store(_dpp_sum(vals[i]), part + fx.Int64(off))
            _lds_barrier()
            res = []
            for i in range_constexpr(len(vals)):
                t = fx.Float32(0.0)
                for w in range_constexpr(NWAVES):
                    if const_expr(par is None):
                        off = fx.Int32(slot * NVAL * NWAVES + i * NWAVES + w)
                    else:
                        off = base + fx.Int32(i * NWAVES + w)
                    t = t + fx.Float32(part[off])
                res.append(t)
            return res

        def dot_sq_w(vs, cw_):
            d = fx.Float32(0.0)
            q = fx.Float32(0.0)
            for k in range_constexpr(APT):
                d = d + fx.Float32(
                    (vs[k] * cw_[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
                )
                q = q + fx.Float32(
                    (vs[k] * vs[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
                )
            return [d, q]

        # ---- end_sync, then a grid barrier on this rank ----
        _mem_barrier()
        flag2 = flag + fx.Int32(1)
        if const_expr(LSYNC):
            # every wave passed s_waitcnt vmcnt(0) above: its uncached tmp stores are in memory
            # lsync=2: only the reduce-scatter workgroups exchange end flags (the grid barrier orders the rest)
            if (tid < fx.Int32(WORLD_)) & (
                fx.Int32(1 if LSYNC == 1 else 0)
                + (bid >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                * (bid < fx.Int32(RSW)).select(fx.Int32(1), fx.Int32(0))
                > fx.Int32(0)
            ):
                C.store_i32_global_system_monotonic(
                    peer_flags
                    + (
                        (fx.Int32(END_OFF) + bid * fx.Int32(WORLD_) + fx.Int32(RANK))
                        * fx.Int32(4)
                    ).to(fx.Int64),
                    flag2,
                )
                C.spin_until_reached_i32_system(
                    faddr(fx.Int32(END_OFF) + bid * fx.Int32(WORLD_) + tid), flag2
                )
        else:
            if tid < fx.Int32(WORLD_):
                C.store_i32_global_system_release(
                    peer_flags
                    + (
                        (fx.Int32(END_OFF) + bid * fx.Int32(WORLD_) + fx.Int32(RANK))
                        * fx.Int32(4)
                    ).to(fx.Int64),
                    flag2,
                )
                C.spin_until_reached_i32_system(
                    faddr(fx.Int32(END_OFF) + bid * fx.Int32(WORLD_) + tid),
                    flag2,
                    acquire=True,
                )
        _barrier()
        if tid == fx.Int32(0):
            C.store_i32_global_system_monotonic(cnt_addr, flag2)
            if const_expr(not LSYNC):
                C.fence_system_release()
            a = fx.Int32(C.atomic_add_agent_one_as(gb_cnt, 1))
            if a == fx.Int32(NWG - 1):
                # the last arrival: zero the counter for the next call (stream order), then release the others
                C.store_i32_global_system_monotonic(gb_cnt, fx.Int32(0))
                C.store_i32_global_system_monotonic(gb_gen, gen0 + fx.Int32(1))
            if a != fx.Int32(NWG - 1):
                C.spin_until_ne_i32_agent(gb_gen, gen0)
            if const_expr(not LSYNC):
                C.fence_system_acquire()
            if const_expr(CPQ):  # noqa: SIM102
                if bid == fx.Int32(0):
                    # every workgroup of this rank read the epoch at its start, before the grid barrier
                    C.store_i32_global_system_monotonic(
                        faddr(fx.Int32(CHE_OFF + GB)), cq_ep
                    )
        _barrier()

        pre_buf, bank_buf, cw_buf, ow_buf, out_buf, pout_buf = bufs()

        atoms = []
        cols = []
        valids = []
        cws = []
        for k in range_constexpr(APT):
            a_ = tid + fx.Int32(k * THREADS)
            valid = a_ < fx.Int32(A_TOTAL)
            sa = valid.select(a_, fx.Int32(0)) if TAIL else a_
            atoms.append(sa)
            cols.append(sa * fx.Int32(ATOM_I32))
            valids.append(valid)
            cws.append(f32x8(cw_buf, sa * fx.Int32(ATOM)))

        def masked(k, v):
            return valids[k].select(v, zero8) if TAIL else v

        def dot_sq(vs):
            return dot_sq_w(vs, cws)

        def row_body(lrow, turn):
            row = phys(lrow)
            rbase = row * fx.Int32(ROW_I32)
            bbase = row * fx.Int32(bank_stride_t)
            owner = row // MR_
            s_base = _buffer_load(tt_tab, owner, 1, fx.Int64)[0]
            s_row = (row - owner * MR_) * fx.Int32(A_TOTAL)
            # odd block-sum count per row: alternate the slot parity per turn (else the next row's first write
            # lands in the slot the last sum of this row is still being read from)
            sb = (turn % fx.Int32(2)) if ODD else None

            def slot(i):
                return i % 2

            def load_row(b):
                brow = (bbase + fx.Int32(b) * fx.Int32(bank_stride_b)) // fx.Int32(2)
                return [
                    _buffer_load(bank_buf, brow + cols[k], ATOM_I32, fx.Int32)
                    for k in range_constexpr(APT)
                ]

            o = []
            for k in range_constexpr(APT):
                praw = _buffer_load(pre_buf, rbase + cols[k], ATOM_I32, fx.Int32)
                p = atom_bf16_to_f32(praw)
                sv = atom_bf16_to_f32(_ld16(s_base, s_row + atoms[k]))
                if const_expr(PS_ROUND):
                    pb = atom_f32_to_bf16(p + sv)
                    ps = masked(k, atom_bf16_to_f32(pb))
                    if valids[k]:
                        _buffer_store(pout_buf, rbase + cols[k], pb)
                else:
                    ps = masked(k, p + sv)
                    if valids[k]:
                        _buffer_store(pout_buf, rbase + cols[k], atom_f32_to_bf16(ps))
                o.append(ps)
            queue = [load_row(b) for b in range_constexpr(min(PF, nvb))]
            d, q = block_sum(dot_sq(o), slot(0), sb)
            with fx.fastmath("afn"):
                m = d * fmath.rsqrt(q * INV_H + EPS)
            acc = fx.Float32(1.0)
            for b in range_constexpr(nvb):
                cur = queue.pop(0)
                if const_expr(b + PF < nvb):
                    queue.append(load_row(b + PF))
                v = [masked(k, atom_bf16_to_f32(cur[k])) for k in range_constexpr(APT)]
                d, q = block_sum(dot_sq(v), slot(b + 1), sb)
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
            fin_slot = (nvb + 1) % 2
            sq = fx.Float32(0.0)
            for k in range_constexpr(APT):
                sq = sq + fx.Float32(
                    (o[k] * o[k]).reduce(ReductionOp.ADD, fastmath="reassoc")
                )
            (tot,) = block_sum([sq], fin_slot, sb)
            with fx.fastmath("afn"):
                rs = fmath.rsqrt(tot * INV_H + OUT_EPS)
            for k in range_constexpr(APT):
                ow = f32x8(ow_buf, cols[k] * fx.Int32(2))
                if valids[k]:
                    _buffer_store(
                        out_buf, rbase + cols[k], atom_f32_to_bf16(o[k] * rs * ow)
                    )

        if const_expr(STAG):
            t_go = C.memrealtime() + (
                (bid // fx.Int32(WORLD_)) % fx.Int32(4) * fx.Int32(100 * STAG)
            ).to(fx.Int64)
            while C.memrealtime() < t_go:
                rocdl.s_sleep(2)  # raw: FlyDSL 0.5.5 has no sleep op
        if const_expr(P2D):
            # dynamic rows: the first row is bid, every later one is grabbed from a local counter (the grab
            # is issued before the row's loads and read after them, so its latency hides behind the row);
            # the last workgroup to finish zeroes the counters for the next call on this rank (stream order)
            p2_cnt = faddr(fx.Int32(P2D_OFF + GB * 2))
            p2_done = faddr(fx.Int32(P2D_OFF + GB * 2 + 1))
            turn = fx.Int32(0)
            row = bid
            while row < M_:
                p2_nx = fx.Int32(0)
                if tid == fx.Int32(0):
                    p2_nx = fx.Int32(C.atomic_add_agent_one_as(p2_cnt, 1))
                row_body(row, turn)
                if tid == fx.Int32(0):
                    fx.ptr_store(p2_nx, sh + (turn % fx.Int32(2)).to(fx.Int64))
                _lds_barrier()
                row = fx.Int32(sh[turn % fx.Int32(2)]) + fx.Int32(NWG)
                turn = turn + fx.Int32(1)
            if tid == fx.Int32(0):
                p2_d = fx.Int32(C.atomic_add_agent_one_as(p2_done, 1))
                if p2_d == fx.Int32(NWG - 1):
                    C.store_i32_global_system_monotonic(p2_cnt, fx.Int32(0))
                    C.store_i32_global_system_monotonic(p2_done, fx.Int32(0))
        else:
            turn = fx.Int32(0)
            while turn < TURNS_:
                row = bid + turn * fx.Int32(NWG)
                if row < M_:
                    row_body(row, turn)
                turn = turn + fx.Int32(1)

    @flyc.jit
    def launch(
        in_tab,
        tmp_tab,
        flag_tab,
        prefix_ptr,
        bank_ptr,
        cw_ptr,
        ow_ptr,
        out_ptr,
        pout_ptr,
        bank_stride_t: Int32,
        bank_stride_b: Int32,
        m_rows: Int32,
        x_ptr,
        ws_ptr,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        fused_kernel(
            in_tab,
            tmp_tab,
            flag_tab,
            prefix_ptr,
            bank_ptr,
            cw_ptr,
            ow_ptr,
            out_ptr,
            pout_ptr,
            bank_stride_t,
            bank_stride_b,
            m_rows,
            x_ptr,
            ws_ptr,
        ).launch(grid=(fx.Int64(NWG), 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def compile_hints(wpe=0):
    """Scoped compile hint: the waves_per_eu floor; none = no context."""
    import contextlib

    from flydsl.compiler.kernel_function import CompilationContext

    hints = {}
    if int(wpe):
        hints["waves_per_eu"] = int(wpe)
    return (
        CompilationContext.compile_hints(hints) if hints else contextlib.nullcontext()
    )
