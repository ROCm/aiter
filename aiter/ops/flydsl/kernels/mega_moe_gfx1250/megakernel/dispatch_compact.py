# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""compact's dispatch (phases 1a. to 1c. of the package docstring):
tally, X1 count exchange, layout and send."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import ballot, ds_bpermute, readlane
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.moe_fused_route_quant_scatter import (
    _cvt_scalef32_pk8_fp4_bf16 as emit_cvt_scalef32_pk8_fp4_bf16,
)
from aiter.ops.flydsl.kernels.quant_utils import emit_mx_e8m0_scale
from aiter.utility.mx_types import MX_DEFAULT_ROUND_MODE as _MX_ROUND_UP
from aiter.utility.mx_types import MxDtypeInt as _MxDtype

from .. import tdm_prims as TDM
from ..compact_plan import _wave32_inclusive_scan_i32
from ..config import _WAVE_SIZE as WAVE
from ..config import route_weight_bits
from ..s1f_stage1 import (
    _OOB,
    S1F_SLOTS,
    SCOPE_DEV,
    SCOPE_SYS,
    _buffer_atomic_add_ret,
    _PCtx,
    _rawbar,
    _uniform,
    _vld,
    _vst4,
    s1f_produce,
)
from .protocol import (
    AMAX_FLOOR,
    CTL_PHEAD,
    CTL_PROD,
    CTL_QDONE,
    CTL_SENT,
    CTL_TALLY,
    GATE_STRIDE,
    LEAD_SLEEP,
    N_SREP,
    SEG_BITS,
    SEG_STRIDE,
    SENT_OFFSET,
    TR_PROD0,
    TR_PROD1,
    _load_i32_dev,
    _vote_word,
    device_fn,
    vdst_fence,
)


@device_fn
def _wait_writer_stripes(kc, tallies, quantizers):
    """CTA 0, wave 0: one QDONE stripe per lane, one ballot per poll."""
    rsrc_ctl, lane = kc.rsrc_ctl, kc.lane
    spin_end, alive, spin_fail = kc.spin_end, kc.alive, kc.spin_fail
    word = _vote_word(kc.VOTE_W, lane)
    # Count (bid - 1) % 32 in [1, tallies] and [129, 128 + quantizers].
    # Even a two-pass quantizer votes just once, after both passes.
    pad = fx.Int32(WAVE - 1) - lane
    need = ((tallies + pad) >> fx.Int32(5)) + ((quantizers + pad) >> fx.Int32(5))

    def pending():
        seen = _load_i32_dev(rsrc_ctl, word)
        return fx.Int32(ballot(T.i32, seen != need))

    bad = pending()
    t_end = spin_end()
    live = fx.Int32(1)
    while (bad != fx.Int32(0)) & (live != fx.Int32(0)):
        # No timed backoff in fx's barriers; use the single-poller cadence.
        fx.rocdl.s_sleep(LEAD_SLEEP)
        bad = pending()
        live = alive(t_end)
    if bad != fx.Int32(0):
        spin_fail(1)
    # Clear QDONE for the next local launch and CLOSE for this one. The
    # plan's store drain and barrier precede GATE_S and CTA 0's own GEMMs.
    buffer_store(
        fx.Vector.from_elements([fx.Int32(0)] * 2, dtype=fx.Int32),
        rsrc_ctl,
        word,
        cache_modifier=SCOPE_DEV,
    )


@device_fn
def plan_split(kc):
    """Pick the same hot expert and helper on every rank from X1 alone.

    Move only a suffix of whole source segments. The route list, weights
    and return slots stay in their original order. A rank declining IOD
    placement vetoes the move on all ranks for this launch.
    EP8 and EP16 prefer a helper in the owner's four-rank node to avoid
    cross-node weight copies whenever the local cut saves enough tiles.
    """
    lane, wave, tid, rank = kc.lane, kc.wave, kc.tid, kc.rank
    npes, EPR, EPR_CH, SEGS_PAD = kc.npes, kc.EPR, kc.EPR_CH, kc.SEGS_PAD
    m, tmp, start, counts = kc.l_m, kc.l_scan, kc.l_st, kc.l_rc
    cap = kc.i32_rows

    def ld(addr):
        return fx.Int32(comm_ops.load_i32_lds(fx.Int64(addr)))

    def maximum(x, y):
        return fx.Int32((x > y).select(x, y))

    def tiles(x):
        return (x + fx.Int32(127)) >> fx.Int32(7)

    # Each wave owns npes // 4 destinations. Tie-break on lowest local id.
    for dj in range_constexpr((npes + 3) // 4):
        d_ = wave + fx.Int32(4 * dj)
        load = fx.Int32(0)
        key = fx.Int32(0)
        for j in range_constexpr(EPR_CH):
            expert = lane + fx.Int32(j * WAVE)
            live = expert < fx.Int32(EPR)
            seg = d_ * fx.Int32(EPR) + fx.Int32(live.select(expert, fx.Int32(0)))
            total = fx.Int32(0)
            for s in range_constexpr(npes):
                total = total + ld(m + (seg + fx.Int32(SEGS_PAD * s)) * fx.Int32(4))
            total = fx.Int32(live.select(total, fx.Int32(0)))
            load = load + tiles(total)
            ekey = fx.Int32(
                live.select(
                    (total << fx.Int32(8)) + fx.Int32(EPR - 1) - expert, fx.Int32(0)
                )
            )
            key = maximum(key, ekey)
        for j in range_constexpr(5):
            src = (lane ^ fx.Int32(1 << j)) * fx.Int32(4)
            load = load + fx.Int32(ds_bpermute(T.i32, src, load))
            key = maximum(key, fx.Int32(ds_bpermute(T.i32, src, key)))
        if lane == fx.Int32(0):
            comm_ops.store_i32_lds(fx.Int64(tmp + d_ * fx.Int32(4)), load)
            comm_ops.store_i32_lds(
                fx.Int64(tmp + fx.Int32(npes * 4) + d_ * fx.Int32(4)), key
            )
    _rawbar()
    # Every wave reads exactly the same npes load/key pairs.
    hi = _uniform(ld(tmp))
    lo_all = hi
    owner = fx.Int32(0)
    helper_all = fx.Int32(0)
    for d in range_constexpr(1, npes):
        v = _uniform(ld(tmp + fx.Int32(4 * d)))
        owner = fx.Int32((v > hi).select(fx.Int32(d), owner))
        helper_all = fx.Int32((v < lo_all).select(fx.Int32(d), helper_all))
        hi = maximum(hi, v)
        lo_all = fx.Int32((v < lo_all).select(v, lo_all))
    hkey = _uniform(ld(tmp + fx.Int32(npes * 4) + owner * fx.Int32(4)))
    hot = owner * fx.Int32(EPR) + fx.Int32(EPR - 1) - (hkey & fx.Int32(255))
    rows = hkey >> fx.Int32(8)
    parts = []
    for s in range_constexpr(npes):
        parts.append(_uniform(ld(m + (hot + fx.Int32(SEGS_PAD * s)) * fx.Int32(4))))

    def best_cut(lo_val):
        pk, ct = hi, fx.Int32(npes)
        mv = fx.Int32(0)
        for q in range_constexpr(npes):
            mv = mv + parts[npes - 1 - q]
            wk = maximum(hi - tiles(rows) + tiles(rows - mv), lo_val + tiles(mv))
            ct = fx.Int32((wk < pk).select(fx.Int32(npes - 1 - q), ct))
            pk = fx.Int32((wk < pk).select(wk, pk))
        return pk, ct

    if const_expr(npes == 8 or npes == 16):
        # Prefer a helper in the same 4-GPU node (XGMI copy) over cross-node.
        node_base = owner & fx.Int32(-4)
        lo_loc = _uniform(ld(tmp + node_base * fx.Int32(4)))
        helper_loc = node_base
        for k_ in range_constexpr(1, 4):
            d_loc = node_base + fx.Int32(k_)
            v = _uniform(ld(tmp + d_loc * fx.Int32(4)))
            helper_loc = fx.Int32((v < lo_loc).select(d_loc, helper_loc))
            lo_loc = fx.Int32((v < lo_loc).select(v, lo_loc))
        peak_loc, cut_loc = best_cut(lo_loc)
        peak_all, cut_all = best_cut(lo_all)
        use_loc = peak_loc + fx.Int32(16) <= hi
        helper = fx.Int32(use_loc.select(helper_loc, helper_all))
        lo = fx.Int32(use_loc.select(lo_loc, lo_all))
        peak = fx.Int32(use_loc.select(peak_loc, peak_all))
        cut = fx.Int32(use_loc.select(cut_loc, cut_all))
        margin = fx.Int32(use_loc.select(fx.Int32(16), fx.Int32(28)))
    else:
        helper, lo = helper_all, lo_all
        peak, cut = best_cut(lo)
        margin = fx.Int32(16)

    veto = fx.Int32(0)
    for s in range_constexpr(npes):
        veto = veto | _uniform(ld(counts + fx.Int32((EPR + 1 + s) * 4)))
    if const_expr(kc.SPLIT_EPLB):
        active = (
            (veto == fx.Int32(0)) & (peak + margin <= hi) & (hi * fx.Int32(128) <= cap)
        )
    else:
        active = fx.Int32(0) != fx.Int32(0)
    cut = fx.Int32(active.select(cut, fx.Int32(npes)))
    full_mask = (1 << npes) - 1
    move_mask = (fx.Int32(full_mask) << cut) & fx.Int32(full_mask)
    base = lo * fx.Int32(128)
    prefix, extra = fx.Int32(0), fx.Int32(0)
    for s in range_constexpr(npes):
        n = fx.Int32(
            ((move_mask & fx.Int32(1 << s)) != fx.Int32(0)).select(
                parts[s], fx.Int32(0)
            )
        )
        extra = extra + n
        if const_expr(s < rank):
            prefix = prefix + n
        if tid == fx.Int32(s):
            comm_ops.store_i32_lds(fx.Int64(start + fx.Int32((EPR + 1 + s) * 4)), n)
    helper_rows = fx.Int32((helper == fx.Int32(rank)).select(extra, fx.Int32(0)))
    if tid == fx.Int32(0):
        comm_ops.store_i32_lds(fx.Int64(start + fx.Int32(EPR * 4)), base)
        comm_ops.store_i32_lds(fx.Int64(counts + fx.Int32(EPR * 4)), helper_rows)
    primary = (hot - owner * fx.Int32(EPR)) * fx.Int32(npes) + helper + fx.Int32(1)
    cmd = fx.Int32((active & (owner == fx.Int32(rank))).select(primary, fx.Int32(0)))
    # Slots 14/17 are unused on compact STREAM. Save the decision in trace
    # builds only; no input arrays or precomputed schedule live across calls.
    stamp = kc.stamp
    stamp(14, fx.Int64(cmd))
    stamp(17, fx.Int64(helper_rows))
    return hot, helper, move_mask, base + prefix, cmd


@device_fn
def produce(kc, n_mine, n_routes):
    """1a.-1c.; returns the routes this wave sent."""
    DEST_STRIDE, E, EPR, EPR_CH, G = kc.DEST_STRIDE, kc.E, kc.EPR, kc.EPR_CH, kc.G
    GATE_S, H, K, MAXR, NG, PAYLOAD = kc.GATE_S, kc.H, kc.K, kc.MAXR, kc.NG, kc.PAYLOAD
    NGL = kc.NGL
    ROW, SEGS_PAD, SEG_CNT_W, SREP_W = kc.ROW, kc.SEGS_PAD, kc.SEG_CNT_W, kc.SREP_W
    TM, T_CHUNK, T_MAX, addr_ctl = kc.TM, kc.T_CHUNK, kc.T_MAX, kc.addr_ctl
    addr_route, alive, ar, bc, bid = kc.addr_route, kc.alive, kc.ar, kc.bc, kc.bid
    i32_rows, is_t0, l_m, l_rc, l_sb = kc.i32_rows, kc.is_t0, kc.l_m, kc.l_rc, kc.l_sb
    lane, lead_plan_lds = kc.lane, kc.lead_plan_lds

    # A lane quantizes NG 32-column groups; with hidden % 1024 the last slab
    # holds NGL < WAVE groups. Its idle lanes reread a group of the previous
    # slab (in the row, never past it) and store nothing.
    PART = NGL < WAVE

    def _grp(jj):
        g = lane + fx.Int32(jj * WAVE)
        if const_expr(PART and jj == NG - 1):
            g = fx.Int32((lane < fx.Int32(NGL)).select(g, g - fx.Int32(WAVE)))
        return g

    def _pmask(jj):
        if const_expr(PART and jj == NG - 1):
            return {"mask": lane < fx.Int32(NGL)}
        return {}

    def _slanes(jj):
        return NGL // 4 if (PART and jj == NG - 1) else 8

    lead_plan_replicas, npes, off_ctl = kc.lead_plan_replicas, kc.npes, kc.off_ctl
    off_disp, off_rowmap, open_gates = kc.off_disp, kc.off_rowmap, kc.open_gates
    par, peer_va, rank, rsrc_actl = kc.par, kc.peer_va, kc.rank, kc.rsrc_actl
    rsrc_ctl, rsrc_ids, rsrc_wts = kc.rsrc_ctl, kc.rsrc_ids, kc.rsrc_wts
    rsrc_x, spin_end, spin_fail, stamp = kc.rsrc_x, kc.spin_end, kc.spin_fail, kc.stamp
    tag16, tid, tok, wait_gate, wave = kc.tag16, kc.tid, kc.tok, kc.wait_gate, kc.wave
    STREAM = kc.STREAM
    SEND_PREFIX, SPLIT, PLAN_EPR = kc.SEND_PREFIX, kc.SPLIT, kc.PLAN_EPR
    VOTE_W = kc.VOTE_W
    # Large EP4 STREAM uses 15 tag bits (protocol.start). The last bit
    # carries a placement veto; each source still has all 16 count bits.
    tag_mask = 0x7FFF0000 if SPLIT else -65536
    veto = -(1 << 31) if SPLIT and not kc.COPY_OK else 0
    if const_expr(STREAM):
        GATE_R, P, SEGCAP, gen = kc.GATE_R, kc.P, kc.SEGCAP, kc.gen
        is_prod, l_st = kc.is_prod, kc.l_st
        rsrc_send = create_buffer_resource_from_addr(
            kc.addr_send, num_records_bytes=4 * kc.SEND_N
        )
        rsrc_wire = create_buffer_resource_from_addr(
            kc.addr_wire, num_records_bytes=kc.WIRE_B
        )
    # ======== 1. DISPATCH (compact layout) ========
    # LDS scratch in the GEMM arena (no GEMM item runs before the
    # plan gate): a tally CTA's histogram, bases and route table;
    # CTA 0's X1 matrix, send table and receive counts.
    rsrc_route = create_buffer_resource_from_addr(
        addr_route, num_records_bytes=4 * MAXR
    )
    T_ = (n_routes + fx.Int32(T_CHUNK - 1)) // fx.Int32(T_CHUNK)
    T_ = fx.Int32((T_ < fx.Int32(1)).select(fx.Int32(1), T_))
    T_ = fx.Int32((T_ > fx.Int32(T_MAX)).select(fx.Int32(T_MAX), T_))
    if const_expr(STREAM):
        qd_need = fx.Int32(G - 1)
        qd_vote = bid > fx.Int32(0)
        if const_expr(SEND_PREFIX):
            # CTAs 1..T_ write the send list. Quantizers start past all
            # producers, so even the X1 completer has no wire job left.
            # A second pass uses the same CTA and needs no second vote.
            room_q = fx.Int32(G - 1 - SEND_PREFIX)
            nq = (tok + fx.Int32(3)) >> fx.Int32(2)
            nq = fx.Int32((nq < room_q).select(nq, room_q))
            wire_cta = (bid > fx.Int32(SEND_PREFIX)) & (
                bid <= fx.Int32(SEND_PREFIX) + nq
            )
            qd_need = T_ + nq
            qd_vote = qd_vote & ((bid <= T_) | wire_cta)
    # ---- tally: CTAs 1..T_ count a chunk of routes each. LDS
    # first, then one device atomic per (CTA, segment): the
    # segment's global base for this chunk, so a hot segment (the
    # shared expert) takes T_ atomics, not one per route.
    if (bid >= fx.Int32(1)) & (bid <= T_):
        l_hist = ar
        l_hb = ar + fx.Int32(SEGS_PAD * 4)
        l_rt = ar + fx.Int32(2 * SEGS_PAD * 4)
        C_ = (n_routes + T_ - fx.Int32(1)) // T_
        r0 = (bid - fx.Int32(1)) * C_
        nloc = n_routes - r0
        nloc = fx.Int32((nloc > C_).select(C_, nloc))
        nloc = fx.Int32((nloc < fx.Int32(0)).select(fx.Int32(0), nloc))
        for i in range(tid, SEGS_PAD, 4 * WAVE):
            comm_ops.store_i32_lds(fx.Int64(l_hist + i * fx.Int32(4)), 0)
        _rawbar()
        for i in range(tid, nloc, 4 * WAVE):
            gid = fx.Int32(buffer_load(rsrc_ids, r0 + i, vec_width=1, dtype=T.i32))
            ok = (gid >= fx.Int32(0)) & (gid < fx.Int32(E))
            g_s = fx.Int32(ok.select(gid, fx.Int32(0)))
            loc = fx.Int32(
                comm_ops.atomic_add_lds(
                    fx.Int64(l_hist + g_s * fx.Int32(4)),
                    fx.Int32(ok.select(fx.Int32(1), fx.Int32(0))),
                )
            )
            comm_ops.store_i32_lds(
                fx.Int64(l_rt + i * fx.Int32(4)),
                fx.Int32(ok.select(g_s | (loc << fx.Int32(SEG_BITS)), fx.Int32(-1))),
            )
        _rawbar()
        # Every segment's atomic in flight before any return is
        # used, so the round trips overlap.
        bases = []
        for c in range_constexpr(SEGS_PAD // (4 * WAVE)):
            i = tid + fx.Int32(c * 4 * WAVE)
            n_ = fx.Int32(comm_ops.load_i32_lds(fx.Int64(l_hist + i * fx.Int32(4))))
            bases.append(
                _buffer_atomic_add_ret(
                    rsrc_ctl,
                    fx.Int32(
                        (n_ > fx.Int32(0)).select(
                            (fx.Int32(SEG_CNT_W) + i * fx.Int32(SEG_STRIDE))
                            * fx.Int32(4),
                            fx.Int32(_OOB),
                        )
                    ),
                    n_,
                    SCOPE_DEV,
                )
            )
        for c in range_constexpr(SEGS_PAD // (4 * WAVE)):
            i = tid + fx.Int32(c * 4 * WAVE)
            comm_ops.store_i32_lds(fx.Int64(l_hb + i * fx.Int32(4)), bases[c])
        _rawbar()
        for i in range(tid, nloc, 4 * WAVE):
            v = fx.Int32(comm_ops.load_i32_lds(fx.Int64(l_rt + i * fx.Int32(4))))
            sg = v & fx.Int32((1 << SEG_BITS) - 1)
            hb = fx.Int32(comm_ops.load_i32_lds(fx.Int64(l_hb + sg * fx.Int32(4))))
            if const_expr(STREAM):
                # The send list: segment sg's routes at sg * SEGCAP + index.
                ok_v = v >= fx.Int32(0)
                buffer_store(
                    r0 + i,
                    rsrc_send,
                    fx.Int32(
                        ok_v.select(
                            sg * fx.Int32(SEGCAP) + hb + (v >> fx.Int32(SEG_BITS)),
                            fx.Int32(0),
                        )
                    ),
                    mask=ok_v,
                    cache_modifier=SCOPE_DEV,
                )
            else:
                slot = fx.Int32(
                    (v >= fx.Int32(0)).select(
                        sg | ((hb + (v >> fx.Int32(SEG_BITS))) << fx.Int32(SEG_BITS)),
                        fx.Int32(-1),
                    )
                )
                buffer_store(slot, rsrc_route, r0 + i, cache_modifier=SCOPE_DEV)
        if const_expr(not STREAM):
            # STREAM: the send list is read past GATE_R only, which opens once
            # every writer voted after its own store wait.
            rocdl.s_wait_storecnt(0)
        _rawbar()
        if is_t0:
            old_t = fx.Int32(
                comm_ops.atomic_add_agent(
                    addr_ctl + fx.Int64(CTL_TALLY * 4) + fx.Int64(par) * 128,
                    fx.Int32(1),
                )
            )
            comm_ops.store_i32_lds(fx.Int64(bc + fx.Int32(20)), old_t)
        _rawbar()
        old_t = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(20))))
        # The last tally CTA reads (and clears) the segment totals and
        # sends them, tagged per dword, to every peer: X1. Its wave 0 stages
        # the tagged row in LDS (the histogram is spent by now); then each
        # wave TDM-stores it to every 4th peer. One bulk transfer per peer
        # instead of SEGS_PAD / 4 scattered 16 B system stores, which queue
        # on the fabric (2-node EP8: X1 sent in 8-13 us vs 1-5 on one node;
        # S1F's plan TDM-stores its row and pays ~2 us across nodes).
        if old_t == T_ - fx.Int32(1):
            if wave == fx.Int32(0):
                # Every count load in flight at once (SCOPE_SYS, not
                # volatile: a volatile load waits before the next).
                # They sit in this branch, after the tally atomic that
                # chose the completer, so none can move above it.
                cws = []
                cvs = []
                for j in range_constexpr(SEGS_PAD // 128):
                    for q in range_constexpr(4):
                        w_ = fx.Int32(SEG_CNT_W) + (
                            fx.Int32(128 * j + q) + lane * fx.Int32(4)
                        ) * fx.Int32(SEG_STRIDE)
                        cws.append(w_)
                        cvs.append(
                            fx.Int32(
                                buffer_load(
                                    rsrc_ctl,
                                    w_,
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=SCOPE_SYS,
                                )
                            )
                        )
                for j in range_constexpr(SEGS_PAD // 128):
                    for q in range_constexpr(4):
                        c_ = cvs[4 * j + q]
                        c_ = fx.Int32(
                            (c_ > fx.Int32(0xFFFF)).select(fx.Int32(0xFFFF), c_)
                        )
                        comm_ops.store_i32_lds(
                            fx.Int64(
                                l_hist
                                + (fx.Int32(128 * j + q) + lane * fx.Int32(4))
                                * fx.Int32(4)
                            ),
                            (tag16 << fx.Int32(16)) | c_ | fx.Int32(veto),
                        )
                for q in range_constexpr(len(cws)):
                    buffer_store(
                        fx.Int32(0),
                        rsrc_ctl,
                        cws[q],
                        cache_modifier=SCOPE_DEV,
                    )
            _rawbar()
            for pe in range_constexpr(npes):
                if wave == fx.Int32(pe % 4):
                    TDM.tdm_store(
                        TDM.tdm_group0(
                            l_hist,
                            peer_va(pe, off_ctl) + fx.Int64(rank * SEGS_PAD * 4),
                        ),
                        TDM.tdm_group1(32, SEGS_PAD // 32, 4),
                    )
                    rocdl.s_nop(0)
            # The row leaves LDS before the CTA reuses it.
            TDM.tdm_wait(0)
            _rawbar()
            stamp(23)
    # ---- CTA 0: X1 from every source -> every destination's
    # layout (the staged compact one: expert-major, each expert
    # padded to tile_m, sources in rank order inside it) -> the
    # send table (replicated) -> send gates. Every rank lays out
    # from the same matrix, so senders and receivers agree.
    if bid == fx.Int32(0):
        tag_hi = tag16 << fx.Int32(16)

        def x1_load(w0):
            return fx.Vector(
                buffer_load(
                    rsrc_actl,
                    w0,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=SCOPE_SYS | (1 << 31),
                )
            )

        def x1_bad(v4):
            """Ballot of the lanes holding another launch's tag."""
            badl = fx.Int32(0)
            for q in range_constexpr(4):
                badl = badl | fx.Int32(
                    ((fx.Int32(v4[q]) & fx.Int32(tag_mask)) != tag_hi).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                )
            return fx.Int32(ballot(T.i32, badl != fx.Int32(0)))

        # Every thread polls its share of the whole matrix, 16 B at a time,
        # so the sources' rows are waited on together, not a wave's
        # sources one after another.
        for qq in range(tid, npes * SEGS_PAD // 4, 4 * WAVE):
            w0 = qq * fx.Int32(4)
            v4 = x1_load(w0)
            bad = x1_bad(v4)
            t_end = spin_end()
            live = fx.Int32(1)
            while (bad != fx.Int32(0)) & (live != fx.Int32(0)):
                fx.rocdl.s_sleep(LEAD_SLEEP)
                v4 = x1_load(w0)
                bad = x1_bad(v4)
                live = alive(t_end)
            if bad != fx.Int32(0):
                spin_fail(0)
            if const_expr(SPLIT):  # noqa: SIM102 - preserve DSL staging
                if w0 % fx.Int32(SEGS_PAD) == fx.Int32(0):
                    src = w0 // fx.Int32(SEGS_PAD)
                    comm_ops.store_i32_lds(
                        fx.Int64(l_rc + (fx.Int32(EPR + 1) + src) * 4),
                        fx.Int32(v4[0]) >> fx.Int32(31),
                    )
            for q in range_constexpr(4):
                comm_ops.store_i32_lds(
                    fx.Int64(l_m + (w0 + fx.Int32(q)) * fx.Int32(4)),
                    fx.Int32(v4[q]) & fx.Int32(0xFFFF),
                )
        _rawbar()
        stamp(20)
        if const_expr(SPLIT):
            hot, helper, move_mask, remote_base, copy_cmd = plan_split(kc)
        for dj in range_constexpr((npes + 3) // 4):
            d_ = wave + fx.Int32(4 * dj)
            if d_ < fx.Int32(npes):
                carry = fx.Int32(0)
                for ch in range_constexpr(EPR_CH):
                    le = lane + fx.Int32(ch * WAVE)
                    live = le < fx.Int32(EPR)
                    sg = fx.Int32(live.select(d_ * fx.Int32(EPR) + le, fx.Int32(0)))
                    tot = fx.Int32(0)
                    pre = fx.Int32(0)
                    for s2 in range_constexpr(npes):
                        m_ = fx.Int32(
                            comm_ops.load_i32_lds(
                                fx.Int64(
                                    l_m + (fx.Int32(s2 * SEGS_PAD) + sg) * fx.Int32(4)
                                )
                            )
                        )
                        if const_expr(SPLIT):
                            skip = (sg == hot) & (
                                (move_mask & fx.Int32(1 << s2)) != fx.Int32(0)
                            )
                            m_ = fx.Int32(skip.select(fx.Int32(0), m_))
                        tot = tot + m_
                        if const_expr(s2 < rank):
                            pre = pre + m_
                    tot = fx.Int32(live.select(tot, fx.Int32(0)))
                    al = (tot + fx.Int32(TM - 1)) // fx.Int32(TM) * fx.Int32(TM)
                    incl = _wave32_inclusive_scan_i32(al, lane) + carry
                    start = incl - al
                    carry = _uniform(readlane(T.i32, arith.unwrap(incl), WAVE - 1))
                    offset = start + pre
                    if const_expr(SPLIT):
                        # Upper byte is the physical destination. The segment
                        # number still references the original logical routes.
                        redirect = (sg == hot) & (
                            (move_mask & fx.Int32(1 << rank)) != fx.Int32(0)
                        )
                        dst = fx.Int32(redirect.select(helper, d_))
                        offset = fx.Int32(redirect.select(remote_base, offset)) | (
                            dst << fx.Int32(24)
                        )
                    if live:
                        comm_ops.store_i32_lds(
                            fx.Int64(l_sb + sg * fx.Int32(4)), offset
                        )
                    # This rank's own receive side: rows at or past
                    # i32_rows are dropped by senders and receiver
                    # alike (an expert starts on a tile, so whole
                    # tiles go).
                    if (d_ == fx.Int32(rank)) & live:
                        if const_expr(STREAM):
                            comm_ops.store_i32_lds(
                                fx.Int64(l_st + le * fx.Int32(4)), start
                            )
                        room = i32_rows - start
                        room = fx.Int32((room < fx.Int32(0)).select(fx.Int32(0), room))
                        comm_ops.store_i32_lds(
                            fx.Int64(l_rc + le * fx.Int32(4)),
                            fx.Int32((tot > room).select(room, tot)),
                        )
        _rawbar()
        if const_expr(STREAM):
            # The producers need only the segment table and the wire rows:
            # their gate (GATE_R) opens before the plan and the masks.
            stream_segtable(kc)
            rocdl.s_wait_storecnt(0)
            _rawbar()
            if const_expr(SPLIT):
                # The send table has consumed the original X1 counts. The
                # owner's flag masks now cover only its retained sources.
                bit = fx.Int32(1) << (tid & fx.Int32(npes - 1))
                if (tid < fx.Int32(npes)) & ((move_mask & bit) != fx.Int32(0)):
                    comm_ops.store_i32_lds(
                        fx.Int64(l_m + (hot + tid * fx.Int32(SEGS_PAD)) * fx.Int32(4)),
                        0,
                    )
            if wave == fx.Int32(0):
                # Both send-list and wire stores must have retired.
                if const_expr(VOTE_W):
                    if const_expr(SEND_PREFIX):
                        _wait_writer_stripes(kc, T_, nq)
                    else:
                        _wait_writer_stripes(kc, fx.Int32(G - 1), fx.Int32(0))
                else:
                    qd_w = fx.Int32(CTL_QDONE) + par * fx.Int32(32)
                    qd = _uniform(_load_i32_dev(rsrc_ctl, qd_w))
                    t_end = spin_end()
                    live = fx.Int32(1)
                    while (qd < qd_need) & (live != fx.Int32(0)):
                        fx.rocdl.s_sleep(LEAD_SLEEP)
                        qd = _uniform(_load_i32_dev(rsrc_ctl, qd_w))
                        live = alive(t_end)
                    if qd < qd_need:
                        spin_fail(1)
                for c in range_constexpr((P + WAVE - 1) // WAVE):
                    b_ = lane + fx.Int32(c * WAVE + 1)
                    buffer_store(
                        gen,
                        rsrc_ctl,
                        fx.Int32(GATE_R) + b_ * fx.Int32(GATE_STRIDE),
                        mask=b_ <= fx.Int32(P),
                        cache_modifier=SCOPE_DEV,
                    )
            stamp(15)
        # The counts need only X1. On the striped path wave 1 builds
        # the LDS plan while wave 0 waits for writers and opens GATE_R.
        # Both join before the replicas and source masks are published.
        if wave == fx.Int32(1 if VOTE_W else 0):
            cnts = []
            for j in range_constexpr(EPR_CH):
                e_ = lane + fx.Int32(j * WAVE)
                c_ = fx.Int32(comm_ops.load_i32_lds(fx.Int64(l_rc + e_ * fx.Int32(4))))
                cnts.append(fx.Int32((e_ < fx.Int32(PLAN_EPR)).select(c_, fx.Int32(0))))
            lead_plan_lds(cnts)
            if const_expr(SPLIT):
                # Replica word EPR+1 is padding and excluded from the scan.
                cmd_e = EPR + 1
                if lane == fx.Int32(cmd_e % WAVE):
                    comm_ops.store_i32_lds(
                        fx.Int64(kc.lds_cnt + fx.Int32(cmd_e * 4)), copy_cmd
                    )
        _rawbar()
        lead_plan_replicas()
        if const_expr(STREAM):
            stream_masks(kc)
            stamp(16)
        else:
            sbv = []
            for j in range_constexpr(SEGS_PAD // 128):
                for q in range_constexpr(4):
                    sbv.append(
                        fx.Int32(
                            comm_ops.load_i32_lds(
                                fx.Int64(
                                    l_sb
                                    + (fx.Int32(128 * j + q) + lane * fx.Int32(4))
                                    * fx.Int32(4)
                                )
                            )
                        )
                    )
            for c in range_constexpr(N_SREP // 4):
                rep = wave * fx.Int32(N_SREP // 4) + fx.Int32(c)
                for j in range_constexpr(SEGS_PAD // 128):
                    buffer_store(
                        fx.Vector.from_elements(sbv[4 * j : 4 * j + 4], dtype=fx.Int32),
                        rsrc_ctl,
                        fx.Int32(SREP_W + 128 * j)
                        + rep * fx.Int32(SEGS_PAD)
                        + lane * fx.Int32(4),
                        cache_modifier=SCOPE_DEV,
                    )
        rocdl.s_wait_storecnt(0)
        _rawbar()
        stamp(21)
        if wave == fx.Int32(0):
            open_gates(GATE_S, GATE_STRIDE)
        stamp(22)
    # ---- one wave per token after the producer prefix. The row is
    # quantized into registers once, then sent to each of its
    # routes' rows once the send gate is open.
    if bid > fx.Int32(SEND_PREFIX):
        rep_w = fx.Int32(SREP_W) + (bid & fx.Int32(N_SREP - 1)) * fx.Int32(SEGS_PAD)
        for t in range(
            (bid - fx.Int32(1 + SEND_PREFIX)) * fx.Int32(4) + wave,
            tok,
            (G - 1 - SEND_PREFIX) * 4,
        ):
            n_mine = n_mine + fx.Int32(K)
            raws = []
            for jj in range_constexpr(NG):
                in_dw = t * fx.Int32(H // 2) + _grp(jj) * fx.Int32(16)
                for c in range_constexpr(4):
                    raws.append(
                        buffer_load(
                            rsrc_x,
                            in_dw + fx.Int32(4 * c),
                            vec_width=4,
                            dtype=T.i32,
                        )
                    )
            packed = []
            scales = []
            for jj in range_constexpr(NG):
                amax = fx.Float32(AMAX_FLOOR)
                chunks = []
                for c in range_constexpr(4):
                    bf = fx.Vector(raws[4 * jj + c]).bitcast(fx.BFloat16)
                    chunks.append(bf)
                    f32x8 = bf.to(fx.Float32)
                    for e_ in range_constexpr(8):
                        amax = fx.max(amax, abs(f32x8[e_]))
                e8m0 = emit_mx_e8m0_scale(
                    amax, mode=_MX_ROUND_UP, dtype=_MxDtype.FP4_E2M1
                )
                scale_f32 = (fx.Int32(e8m0) << fx.Int32(23)).bitcast(fx.Float32)
                for c in range_constexpr(4):
                    packed.append(
                        fx.Int32(
                            emit_cvt_scalef32_pk8_fp4_bf16(
                                chunks[c], scale_f32, i32_ty=T.i32
                            )
                        )
                    )
                scales.append(fx.Int32(e8m0) & fx.Int32(0xFF))
            packed_v = []
            for jj in range_constexpr(NG):
                packed_v.append(
                    vdst_fence(
                        fx.Vector.from_elements(
                            packed[4 * jj : 4 * jj + 4], dtype=fx.Int32
                        )
                    )
                )
            sc_dw = []
            for jj in range_constexpr(NG):
                w_ = fx.Int32(0)
                for b in range_constexpr(4):
                    src = ((lane & fx.Int32(7)) * fx.Int32(4) + fx.Int32(b)) * fx.Int32(
                        4
                    )
                    w_ = w_ | (
                        fx.Int32(ds_bpermute(T.i32, src, scales[jj])) << fx.Int32(8 * b)
                    )
                sc_dw.append(w_)
            if const_expr(STREAM):
                for jj in range_constexpr(NG):
                    buffer_store(
                        packed_v[jj],
                        rsrc_wire,
                        t * fx.Int32(ROW // 4)
                        + (lane + fx.Int32(jj * WAVE)) * fx.Int32(4),
                        **_pmask(jj),
                        cache_modifier=SCOPE_DEV,
                    )
                for jj in range_constexpr(NG):
                    buffer_store(
                        sc_dw[jj],
                        rsrc_wire,
                        t * fx.Int32(ROW // 4) + fx.Int32(PAYLOAD // 4 + jj * 8) + lane,
                        mask=lane < fx.Int32(_slanes(jj)),
                        cache_modifier=SCOPE_DEV,
                    )
            else:
                wait_gate(GATE_S, GATE_STRIDE, 1)
                rk = fx.Int32((lane < fx.Int32(K)).select(lane, fx.Int32(0)))
                rs = _load_i32_dev(rsrc_route, t * fx.Int32(K) + rk)
                w_l = route_weight_bits(
                    buffer_load(
                        rsrc_wts, t * fx.Int32(K) + rk, vec_width=1, dtype=T.i32
                    )
                )
                okr = (lane < fx.Int32(K)) & (rs >= fx.Int32(0))
                sg = fx.Int32(
                    okr.select(rs & fx.Int32((1 << SEG_BITS) - 1), fx.Int32(0))
                )
                sb = _load_i32_dev(rsrc_ctl, rep_w + sg)
                row_l = sb + (rs >> fx.Int32(SEG_BITS))
                okr = okr & (row_l < i32_rows)
                d_l = sg // fx.Int32(EPR)
                okv = fx.Int32(okr.select(fx.Int32(1), fx.Int32(0)))
                for k in range_constexpr(K):
                    okk = _uniform(readlane(T.i32, arith.unwrap(okv), k)) != fx.Int32(0)
                    row = _uniform(readlane(T.i32, arith.unwrap(row_l), k))
                    dst = _uniform(readlane(T.i32, arith.unwrap(d_l), k))
                    w_bits = _uniform(readlane(T.i32, arith.unwrap(w_l), k))
                    if okk:
                        rsrc_row = create_buffer_resource_from_addr(
                            peer_va(dst, off_disp) + fx.Int64(row) * fx.Int64(ROW),
                            num_records_bytes=ROW,
                        )
                        for jj in range_constexpr(NG):
                            buffer_store(
                                packed_v[jj],
                                rsrc_row,
                                (lane + fx.Int32(jj * WAVE)) * fx.Int32(4),
                                **_pmask(jj),
                                cache_modifier=SCOPE_SYS,
                            )
                        for jj in range_constexpr(NG):
                            buffer_store(
                                sc_dw[jj],
                                rsrc_row,
                                fx.Int32(PAYLOAD // 4 + jj * 8) + lane,
                                mask=lane < fx.Int32(_slanes(jj)),
                                cache_modifier=SCOPE_SYS,
                            )
                        rsrc_rm = create_buffer_resource_from_addr(
                            peer_va(dst, off_rowmap) + fx.Int64(row) * fx.Int64(8),
                            num_records_bytes=8,
                        )
                        meta = (
                            fx.Int32(rank * DEST_STRIDE) + t * fx.Int32(K) + fx.Int32(k)
                        )
                        buffer_store(
                            fx.Vector.from_elements([meta, w_bits], dtype=fx.Int32),
                            rsrc_rm,
                            fx.Int32(0),
                            mask=lane == fx.Int32(0),
                            cache_modifier=SCOPE_SYS,
                        )
    if const_expr(STREAM):
        if qd_vote:
            # CTA-uniform; this covers even a tally with no valid routes.
            rocdl.s_wait_storecnt(0)
            _rawbar()
            if is_t0:
                if const_expr(VOTE_W):
                    vote = _vote_word(VOTE_W, bid - fx.Int32(1))
                    qd_addr = addr_ctl + fx.Int64(vote) * fx.Int64(4)
                else:
                    qd_addr = addr_ctl + fx.Int64(CTL_QDONE * 4) + fx.Int64(par) * 128
                comm_ops.atomic_add_agent(qd_addr, fx.Int32(1))
        if is_prod:
            stream_produce(kc)
            if const_expr(kc.HALF):
                # Every producer (even one with no runs) drains its TDM
                # stores in stream_produce. Retire rowmap and flag stores
                # too before announcing this CTA to the local counter.
                rocdl.s_wait_storecnt(0)
                _rawbar()
                if is_t0:
                    previous = fx.Int32(
                        comm_ops.atomic_add_agent(
                            addr_ctl
                            + fx.Int64(CTL_SENT * 4)
                            + fx.Int64(par) * fx.Int64(128),
                            fx.Int32(1),
                        )
                    )
                    comm_ops.store_i32_lds(fx.Int64(bc + fx.Int32(28)), previous)
                _rawbar()
                sent = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(28))))
                if sent == fx.Int32(P - 1):
                    for pe in range_constexpr(npes):
                        comm_ops.store_i32_global_system_monotonic(
                            peer_va(pe, off_ctl + SENT_OFFSET + rank * 4)
                            + fx.Int64(tid) * fx.Int64(128),
                            gen,
                        )
                    rocdl.s_wait_storecnt(0)
    return n_mine


@device_fn
def stream_segtable(kc):
    """STREAM, CTA 0 (every wave), after the layout: the segment table the
    producers decode their runs from.

    Run order (S1F's): local expert outer, the last SF first; destination
    rotated by rank inside; then the segment's rows, cut at flag tiles into
    runs of at most R_RUN rows."""
    EPR, FM, FSH, NPOS, NPOS2 = kc.EPR, kc.FM, kc.FSH, kc.NPOS, kc.NPOS2
    R, SEGS_PAD, SEG_COLS, SF = kc.R_RUN, kc.SEGS_PAD, kc.SEG_COLS, kc.SF
    i32_rows, l_m = kc.i32_rows, kc.l_m
    l_scan, l_sb, lane = kc.l_scan, kc.l_sb, kc.lane
    npes, rank, tid, wave = kc.npes, kc.rank, kc.tid, kc.wave
    rsrc_segt = create_buffer_resource_from_addr(
        kc.addr_segt, num_records_bytes=(4 * NPOS2 + 32) * 4
    )

    def lds(a):
        return fx.Int32(comm_ops.load_i32_lds(fx.Int64(a)))

    def imin(a, b):
        return fx.Int32((a < b).select(a, b))

    # ---- segment table: thread t owns positions [Q t, Q t + Q) ----
    Q = NPOS2 // (4 * WAVE)
    ents = []
    tot = fx.Int32(0)
    for q in range_constexpr(Q):
        p = tid * fx.Int32(Q) + fx.Int32(q)
        valid = p < fx.Int32(NPOS)
        lo = p // fx.Int32(npes)
        j = p - lo * fx.Int32(npes)
        le = lo
        if const_expr(SF):
            le = lo + fx.Int32(EPR - SF)
            le = fx.Int32((le >= fx.Int32(EPR)).select(le - fx.Int32(EPR), le))
        d = j + fx.Int32(rank)
        d = fx.Int32((d >= fx.Int32(npes)).select(d - fx.Int32(npes), d))
        seg = fx.Int32(valid.select(d * fx.Int32(EPR) + le, fx.Int32(0)))
        c_raw = lds(l_m + (fx.Int32(rank * SEGS_PAD) + seg) * fx.Int32(4))
        sb = lds(l_sb + seg * fx.Int32(4))
        if const_expr(kc.SPLIT):
            seg = seg | ((sb >> fx.Int32(24)) << fx.Int32(SEG_BITS))
            sb = sb & fx.Int32(0xFFFFFF)
        end = imin(sb + c_raw, i32_rows)
        c = end - sb
        c = fx.Int32(((c > fx.Int32(0)) & valid).select(c, fx.Int32(0)))
        fl = imin(c, fx.Int32(FM) - (sb & fx.Int32(FM - 1)))
        rest = c - fl
        nr = (
            (fl + fx.Int32(R - 1)) // fx.Int32(R)
            + (rest >> fx.Int32(FSH)) * fx.Int32(FM // R)
            + ((rest & fx.Int32(FM - 1)) + fx.Int32(R - 1)) // fx.Int32(R)
        )
        ents.append((p, valid, seg, sb, c, nr))
        tot = tot + nr
    incl = _wave32_inclusive_scan_i32(tot, lane)
    if lane == fx.Int32(WAVE - 1):
        comm_ops.store_i32_lds(fx.Int64(l_scan + wave * fx.Int32(4)), incl)
    _rawbar()
    pre = fx.Int32(0)
    all_runs = fx.Int32(0)
    for w in range_constexpr(4):
        wt = lds(l_scan + fx.Int32(4 * w))
        pre = pre + fx.Int32((wave > fx.Int32(w)).select(wt, fx.Int32(0)))
        all_runs = all_runs + wt
    run0 = pre + incl - tot
    if const_expr(kc.SEND_PREFIX):
        # Two 4 KiB copies in the original 8 KiB. Each thread writes four
        # consecutive positions per vector. Padded coordinates carry the
        # total so all producers need not poll one extra global word.
        heads, coords = [], []
        for q in range_constexpr(Q):
            p, valid, seg, sb, c, nr = ents[q]
            head = (run0 << fx.Int32(16)) | c
            heads.append(fx.Int32(valid.select(head, fx.Int32(0x7FFFFFFF))))
            coords.append(fx.Int32(valid.select((seg << fx.Int32(16)) | sb, all_runs)))
            run0 = run0 + nr
        hv = fx.Vector.from_elements(heads, dtype=fx.Int32)
        cv = fx.Vector.from_elements(coords, dtype=fx.Int32)
        for rep in range_constexpr(2):
            base = fx.Int32(rep * 2 * NPOS2) + tid * fx.Int32(Q)
            buffer_store(hv, rsrc_segt, base, cache_modifier=SCOPE_DEV)
            buffer_store(
                cv, rsrc_segt, base + fx.Int32(NPOS2), cache_modifier=SCOPE_DEV
            )
        return
    for q in range_constexpr(Q):
        p, valid, seg, sb, c, nr = ents[q]
        vals = (fx.Int32(valid.select(run0, fx.Int32(0x7FFFFFFF))), sb, c, seg)
        if const_expr(SEG_COLS == 3):
            vals = (vals[0], sb, c | (seg << fx.Int32(16)))
        for k_ in range_constexpr(SEG_COLS):
            buffer_store(
                vals[k_],
                rsrc_segt,
                fx.Int32(k_ * NPOS2) + p,
                cache_modifier=SCOPE_DEV,
            )
        run0 = run0 + nr
    if tid == fx.Int32(0):
        buffer_store(
            all_runs, rsrc_segt, fx.Int32(SEG_COLS * NPOS2), cache_modifier=SCOPE_DEV
        )


@device_fn
def stream_masks(kc):
    """STREAM, CTA 0 (every wave): each of this rank's flag tiles' source
    mask. Split long expert runs into disjoint stripes before opening GATE_S."""
    EPR, FM, FSH, SEGS_PAD, SUB = kc.EPR, kc.FM, kc.FSH, kc.SEGS_PAD, kc.SUB
    TILE_CAP, TM, i32_rows, l_m = kc.TILE_CAP, kc.TM, kc.i32_rows, kc.l_m
    l_rc, l_st, npes, rank, tid = kc.l_rc, kc.l_st, kc.npes, kc.rank, kc.tid
    rsrc_tsrc = create_buffer_resource_from_addr(
        kc.addr_tsrc, num_records_bytes=TILE_CAP * 4
    )

    def lds(a):
        return fx.Int32(comm_ops.load_i32_lds(fx.Int64(a)))

    stripes = 8 if kc.HALF else 1
    PLAN_EPR, SPLIT = kc.PLAN_EPR, kc.SPLIT
    first = tid if stripes == 1 else tid >> fx.Int32(stripes.bit_length() - 1)
    for le in range(first, PLAN_EPR, 4 * WAVE // stripes):
        base = lds(l_st + le * fx.Int32(4))
        rows = lds(l_rc + le * fx.Int32(4))
        starts = []
        ms = []
        acc = base
        for s_ in range_constexpr(npes):
            pos = l_m + (fx.Int32(s_ * SEGS_PAD + rank * EPR) + le) * fx.Int32(4)
            if const_expr(SPLIT):
                pos = fx.Int32(
                    (le == fx.Int32(EPR)).select(
                        l_st + fx.Int32((EPR + 1 + s_) * 4), pos
                    )
                )
            m_s = lds(pos)
            starts.append(acc)
            ms.append(m_s)
            acc = acc + m_s
        t0 = base >> fx.Int32(FSH)
        t1 = t0 + (rows + fx.Int32(TM - 1)) // fx.Int32(TM) * fx.Int32(SUB)
        t1 = fx.Int32((t1 < fx.Int32(TILE_CAP)).select(t1, fx.Int32(TILE_CAP)))
        if const_expr(stripes > 1):
            t0 = t0 + (tid & fx.Int32(stripes - 1))
        for tau in range(t0, t1, stripes):
            lo_r = tau << fx.Int32(FSH)
            hi_r = lo_r + fx.Int32(FM)
            msk = fx.Int32(0)
            for s_ in range_constexpr(npes):
                hit = (
                    (ms[s_] > fx.Int32(0))
                    & (starts[s_] < hi_r)
                    & (starts[s_] + ms[s_] > lo_r)
                    & (starts[s_] < i32_rows)
                )
                msk = msk | fx.Int32(hit.select(fx.Int32(1 << s_), fx.Int32(0)))
            buffer_store(msk, rsrc_tsrc, tau, cache_modifier=SCOPE_DEV)


@device_fn
def stream_produce(kc):
    """STREAM, producer CTAs (1..P), every wave: once the send gate is open,
    S1F's producer pipeline over this rank's runs, decoded from the segment
    table (copied into LDS past the producer's ring)."""
    EPR, FM, FSH, GATE_R, NPOS2 = kc.EPR, kc.FM, kc.FSH, kc.GATE_R, kc.NPOS2
    SEG_COLS = kc.SEG_COLS
    R, RBK, ROW, SEGCAP, TBL_OFF = kc.R_RUN, kc.RBK, kc.ROW, kc.SEGCAP, kc.TBL_OFF
    CAP, H, K, MAXR, npes, rank = kc.CAP, kc.H, kc.K, kc.MAXR, kc.npes, kc.rank
    ar, gen, lane, par, tid, wave = kc.ar, kc.gen, kc.lane, kc.par, kc.tid, kc.wave
    stamp, tok, wait_gate = kc.stamp, kc.tok, kc.wait_gate
    wait_gate(GATE_R, GATE_STRIDE, 1)
    rsrc_segt = create_buffer_resource_from_addr(
        kc.addr_segt, num_records_bytes=(4 * NPOS2 + 32) * 4
    )
    tb = ar + fx.Int32(TBL_OFF)
    # Every load in flight before the first LDS store.
    PAIRED = bool(kc.SEND_PREFIX)
    NV = (2 if PAIRED else SEG_COLS) * NPOS2 // (4 * 4 * WAVE)
    vs = []
    for c in range_constexpr(NV):
        word = (tid + fx.Int32(c * 4 * WAVE)) * fx.Int32(4)
        if const_expr(PAIRED):
            word = word + (kc.bid & fx.Int32(1)) * fx.Int32(2 * NPOS2)
        vs.append(
            fx.Vector(
                buffer_load(
                    rsrc_segt,
                    word,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=SCOPE_DEV,
                )
            )
        )
    if const_expr(not PAIRED):
        n_runs = _uniform(_load_i32_dev(rsrc_segt, fx.Int32(SEG_COLS * NPOS2)))
    for c in range_constexpr(NV):
        _vst4(
            tb + (tid + fx.Int32(c * 4 * WAVE)) * fx.Int32(16),
            [fx.Int32(vs[c][q]) for q in range_constexpr(4)],
        )
    _rawbar()
    if const_expr(PAIRED):
        n_runs = _uniform(_vld(tb + fx.Int32((2 * NPOS2 - 1) * 4)))
    stamp(TR_PROD0)
    peer_bits = max(1, (int(npes) - 1).bit_length())

    def run_entry(q):
        """Lane's run q: the last position whose first run is <= q, then
        the run's rows inside that segment."""
        qq = fx.Int32((q > n_runs - fx.Int32(1)).select(n_runs - fx.Int32(1), q))
        qq = fx.Int32((qq < fx.Int32(0)).select(fx.Int32(0), qq))
        target = qq
        if const_expr(PAIRED):
            # Include every count at this start, including runs preceded
            # by empty segments. The padded INT_MAX entries never qualify.
            target = (qq << fx.Int32(16)) | fx.Int32(65535)
        pos = fx.Int32(0)
        for b_ in range_constexpr(NPOS2.bit_length() - 1):
            st = NPOS2 >> (b_ + 1)
            v = _vld(tb + (pos + fx.Int32(st)) * fx.Int32(4))
            pos = fx.Int32((v <= target).select(pos + fx.Int32(st), pos))
        head = _vld(tb + pos * fx.Int32(4))
        sb = _vld(tb + (pos + fx.Int32(NPOS2)) * fx.Int32(4))
        if const_expr(PAIRED):
            k = qq - (head >> fx.Int32(16))
            c = head & fx.Int32(65535)
            seg = sb >> fx.Int32(16)
            sb = sb & fx.Int32(65535)
        else:
            k = qq - head
            c = _vld(tb + (pos + fx.Int32(2 * NPOS2)) * fx.Int32(4))
            if const_expr(SEG_COLS == 3):
                seg = c >> fx.Int32(16)
                c = c & fx.Int32(0xFFFF)
            else:
                seg = _vld(tb + (pos + fx.Int32(3 * NPOS2)) * fx.Int32(4))
        if const_expr(kc.SPLIT):
            dest = seg >> fx.Int32(SEG_BITS)
            seg = seg & fx.Int32((1 << SEG_BITS) - 1)
        else:
            dest = seg // fx.Int32(EPR)
        fl = fx.Int32(FM) - (sb & fx.Int32(FM - 1))
        fl = fx.Int32((c < fl).select(c, fl))
        f = (fl + fx.Int32(R - 1)) // fx.Int32(R)
        row0 = fx.Int32(
            (k < f).select(sb + k * fx.Int32(R), sb + fl + (k - f) * fx.Int32(R))
        )
        lim = ((row0 >> fx.Int32(FSH)) + fx.Int32(1)) << fx.Int32(FSH)
        end = sb + c
        lim = fx.Int32((end < lim).select(end, lim))
        n = lim - row0
        n = fx.Int32((n > fx.Int32(R)).select(fx.Int32(R), n))
        w0 = (row0 << fx.Int32(peer_bits)) | dest
        w1 = ((seg * fx.Int32(SEGCAP) + row0 - sb) << fx.Int32(4)) | n
        return w0, w1

    PAYLOAD_B = H // 2
    SCALE_B = H // 32
    s1f_produce(
        _PCtx(
            APRE=False,
            ROUND_WEIGHTS=True,
            APRE_SCALE_OFF=0,
            FSH=FSH,
            OP_STORES=1,
            PAY_ITERS=0,
            R=R,
            RBK=RBK,
            S=S1F_SLOTS,
            SC_CHUNKS=0,
            SC_ITERS=0,
            ST_CAP=(min(3, (S1F_SLOTS + 1) // 2), min(3, S1F_SLOTS // 2)),
            WAIT_STEPS=[0, 1, 2, 3],
            addr_ph=kc.addr_ctl
            + fx.Int64(CTL_PHEAD * 4)
            + fx.Int64(par) * fx.Int64(128),
            addr_runs=kc.addr_segt,
            addr_send=kc.addr_send,
            block=4 * WAVE,
            compact_cap=CAP,
            gather_policy=SCOPE_DEV,
            gen=gen,
            inp_cur_tok=tok,
            inp_tok=kc.addr_wire,
            inp_wts=kc.addr_wts,
            lane=lane,
            meta_stride=kc.DEST_STRIDE,
            n_runs_in=n_runs,
            npes=npes,
            off_ep_rowmap=kc.off_rowmap,
            off_out_tok=kc.off_disp,
            off_tile_flag=kc.FLAG_OFF,
            payload_bytes=PAYLOAD_B,
            peer_bits=peer_bits,
            peer_mask=(1 << peer_bits) - 1,
            rank=rank,
            ring=ar,
            row_stride=ROW,
            run_cap=MAXR,
            run_entry=run_entry,
            run_hdr=0,
            scale_bytes=SCALE_B,
            send_cache=SCOPE_DEV,
            send_cap=kc.SEND_N,
            tid=tid,
            topk=K,
            wave=wave,
            win_base=kc.win_base,
            win_stride=kc.win_stride,
            wts_cap=MAXR,
        )
    )
    stamp(TR_PROD1)


@device_fn
def copy_shard(kc):
    """After draining their rings, 30 producers copy the selected expert.

    CTL_PROD is unused in STREAM and reset on the alternate parity. The
    generation is published only after every wave's data and phase tables
    have retired. No producer holds a static GEMM item.
    """
    # Hoist every kc / spec read out of the dynamic ifs: the AST rewriter
    # carries names read inside an scf.if as region state, and a KCtx cannot
    # be lowered as an IR value. Only the device helpers receive kc.
    wave, bid, bc = kc.wave, kc.bid, kc.bc
    par, gen, peer_va = kc.par, kc.gen, kc.peer_va
    addr_ctl, is_t0 = kc.addr_ctl, kc.is_t0
    spec_base = kc.SPLIT_SPEC["base"]
    E_CNT = kc.E
    NPES_MASK = kc.npes - 1
    NPES_SHIFT = kc.npes.bit_length() - 1
    PHASE = kc.PHASE
    ncta = 30
    if (bid > fx.Int32(0)) & (bid <= fx.Int32(ncta)):
        cmd = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(24))))
        if (cmd > fx.Int32(0)) & (cmd <= fx.Int32(E_CNT)):
            helper = (cmd - fx.Int32(1)) & fx.Int32(NPES_MASK)
            expert = (cmd - fx.Int32(1)) >> fx.Int32(NPES_SHIFT)
            target = peer_va(helper, spec_base)
            part = (bid - fx.Int32(1)) * fx.Int32(4) + wave
            if const_expr(PHASE):
                _copy_iod(kc, target, expert, part, ncta)
            else:
                _copy_plain(kc, target, expert, part, ncta)
            _rawbar()
            if is_t0:
                counter = (
                    addr_ctl + fx.Int64(CTL_PROD * 4) + fx.Int64(par) * fx.Int64(128)
                )
                old = fx.Int32(comm_ops.atomic_add_agent(counter, fx.Int32(1)))
                if old == fx.Int32(ncta - 1):
                    comm_ops.store_i32_global_system_monotonic(target, gen)
                    rocdl.s_wait_storecnt(0)
            _rawbar()


@device_fn
def _copy_plain(kc, target, expert, part, ncta):
    """Contiguous per-expert W1, S1, W2 and S2. Three descriptors in flight."""
    spec = kc.SPLIT_SPEC
    planes = (kc.arg_w1, kc.arg_w1_scale, kc.arg_w2, kc.arg_w2_scale)
    widths = (3072, 768, 3072, 384)
    ring = kc.ar + kc.wave * fx.Int32(spec["lds"] // 4)
    for iteration in range(4):
        idx = part + iteration * fx.Int32(ncta * 4)
        # Issue the two large planes first. Four issues separate each
        # load from its store; drain all stores before reusing the ring.
        for step in range_constexpr(8):
            j = (0, 2, 1, 3)[step % 4]
            chunk = spec["chunks"][j]
            desc = TDM.tdm_group1(widths[j], chunk // widths[j], 1)
            pos = ring + fx.Int32(spec["positions"][j])
            delta = fx.Int64(idx) * fx.Int64(chunk)
            if const_expr(step >= 3):
                TDM.tdm_wait(2)
            if const_expr(step < 4):
                src = fx.Int64(fx.ptrtoint(planes[j])) + fx.Int64(expert) * fx.Int64(
                    spec["sizes"][j]
                )
                TDM.tdm_load(TDM.tdm_group0(pos, src + delta), desc)
            else:
                dst = target + fx.Int64(spec["offsets"][j]) + delta
                TDM.tdm_store(TDM.tdm_group0(pos, dst), desc, cache_policy=SCOPE_SYS)
            rocdl.s_nop(0)
        TDM.tdm_wait(0)


@device_fn
def _copy_iod(kc, target, expert, part, ncta):
    """Gather the covering pairs, skipping the sibling's regular columns.

    Adjacent experts share W13's ninth column pair. W2 scales can
    start inside a pair. Copy both *rebased* phase tables with them.
    """
    lane, wave, ar = kc.lane, kc.wave, kc.ar
    length = kc.SPLIT_SPEC["granules"]
    # Read kc only outside the dynamic ifs (see copy_shard).
    phase1, phase2, EPR_N = kc.phase1, kc.phase2, kc.EPR
    if part < fx.Int32(2):
        # The helper rows follow the local rows. They carry the
        # sender's phases with the granule and scale origins rebased.
        table = fx.Int64((part == fx.Int32(0)).select(phase1, phase2))
        columns = fx.Int32(9) + part
        row = table + fx.Int64((fx.Int32(EPR_N) + expert) * columns) * fx.Int64(16)
        src = create_buffer_resource_from_addr(row, num_records_bytes=160)
        dst = create_buffer_resource_from_addr(
            target + fx.Int64(64) + fx.Int64(part) * fx.Int64(160),
            num_records_bytes=160,
        )
        off = lane * fx.Int32(4)
        raw = buffer_load(src, off, vec_width=4, dtype=T.i32, mask=lane < columns)
        buffer_store(raw, dst, off, mask=lane < columns, cache_modifier=SCOPE_SYS)
        rocdl.s_wait_storecnt(0)

    pair = expert >> fx.Int32(1)
    odd = expert & fx.Int32(1)
    # Physical origins in 16 KiB granules. The second span is
    # the last pair: skip the sibling expert's regular columns.
    w1 = fx.Int64(fx.ptrtoint(kc.arg_w1))
    s1 = fx.Int64(fx.ptrtoint(kc.arg_w1_scale))
    w2 = fx.Int64(fx.ptrtoint(kc.arg_w2))
    s2 = fx.Int64(fx.ptrtoint(kc.arg_w2_scale))
    a0 = w1 + fx.Int64(pair * fx.Int32(1440) + odd * fx.Int32(640)) * fx.Int64(16384)
    a1 = w1 + fx.Int64(pair * fx.Int32(1440) + fx.Int32(640)) * fx.Int64(16384)
    a2 = s1 + fx.Int64(pair * fx.Int32(90) + odd * fx.Int32(40)) * fx.Int64(16384)
    a3 = s1 + fx.Int64(pair * fx.Int32(90) + fx.Int32(40)) * fx.Int64(16384)
    a4 = w2 + fx.Int64(expert * fx.Int32(360)) * fx.Int64(16384)
    a5 = s2 + fx.Int64((expert * fx.Int32(90)) >> fx.Int32(3)) * fx.Int64(32768)

    def origin(i):
        w = fx.Int64((i < fx.Int32(640)).select(a0, a1))
        s = fx.Int64((i < fx.Int32(840)).select(a2, a3))
        b = fx.Int64((i < fx.Int32(800)).select(w, s - fx.Int64(800 * 16384)))
        c = fx.Int64(
            (i < fx.Int32(1210)).select(
                a4 - fx.Int64(850 * 16384), a5 - fx.Int64(1210 * 16384)
            )
        )
        return fx.Int64((i < fx.Int32(850)).select(b, c)) + fx.Int64(i) * fx.Int64(
            16384
        )

    desc = TDM.tdm_group1(2048, 8, 1)
    ring = ar + wave * fx.Int32(32768)
    for i in range(part, length, ncta * 8):
        # Two independent contiguous granules per wave. Each load
        # has its own slot and both have retired before the stores.
        other = i + fx.Int32(ncta * 4)
        TDM.tdm_load(TDM.tdm_group0(ring, origin(i)), desc)
        rocdl.s_nop(0)
        if other < fx.Int32(length):
            TDM.tdm_load(TDM.tdm_group0(ring + fx.Int32(16384), origin(other)), desc)
            rocdl.s_nop(0)
        TDM.tdm_wait(0)
        dst0 = target + fx.Int64(1024) + fx.Int64(i) * fx.Int64(16384)
        TDM.tdm_store(TDM.tdm_group0(ring, dst0), desc, cache_policy=SCOPE_SYS)
        rocdl.s_nop(0)
        if other < fx.Int32(length):
            dst1 = dst0 + fx.Int64(ncta * 4 * 16384)
            TDM.tdm_store(
                TDM.tdm_group0(ring + fx.Int32(16384), dst1),
                desc,
                cache_policy=SCOPE_SYS,
            )
            rocdl.s_nop(0)
        TDM.tdm_wait(0)
