# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""EP4 route histogram, expert redistribution and pipelined token dispatch.

CTA 0 computes the same deterministic decision on every peer from a single
exchange of tagged counts. The rank receiving a suffix appends one physical
expert, without changing any token's logical ids, weights or combine slots.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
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
from ..s1f_stage1 import (
    _OOB,
    S1F_SLOTS,
    SCOPE_DEV,
    SCOPE_SYS,
    _buffer_atomic_add_ret,
    _PCtx,
    _rawbar,
    _trap,
    _uniform,
    _vld,
    _vst4,
    s1f_produce,
)
from . import EXPERTS as E
from . import FLAG_ROWS as FM
from . import HIDDEN as H
from . import LOCAL as EPR
from . import PRODUCERS as P
from . import SENT_OFFSET
from . import TILE_M as TM
from . import TOPK as K
from . import WIRE as ROW
from . import WORKERS as G
from . import WORLD as npes
from .protocol import (
    CTL_COPY,
    CTL_PHEAD,
    CTL_QDONE,
    CTL_SENT,
    CTL_TALLY,
    EPR_CH,
    GATE_STRIDE,
    LEAD_SLEEP,
    PLAN_EPR,
    SEG_STRIDE,
    SUB,
    _load_i32_dev,
)

AMAX_FLOOR = 1e-10  # match kAmaxFloor in the standalone MX quantizer
T_CHUNK, T_MAX = 128, 256
SEGS_PAD, SEG_BITS = E, 10
NPOS2 = 512  # pad the 384 segments for the binary search in run_entry
R, RBK, FSH = 8, 4, FM.bit_length() - 1
NG, PAYLOAD = H // (32 * WAVE), H // 2
COUNT_BITS = 18  # even six copies of one id in all 32768 rows fit
COUNT_MASK = (1 << COUNT_BITS) - 1


def vdst_fence(v):
    """``v`` once every VALU write has landed. The fp4 converts are inline
    asm, so no VALU -> VMEM wait guards a store that reads their results;
    without one the store can send a stale dword."""
    return fx.Vector(
        _llvm.inline_asm(
            v.type,
            [v.ir_value()],
            "s_wait_alu depctr_va_vdst(0)",
            "=v,0",
            has_side_effects=True,
        )
    )


@ASTRewriter.transform
def plan_split(kc):
    """Use a suffix of complete source segments only if moving it reduces
    the larger of the donor/helper padded loads by at least 16 tiles.
    Strict comparisons break ties by rank, expert, then least data moved.
    """
    lane, wave, tid, rank = kc.lane, kc.wave, kc.tid, kc.rank
    m, tmp, start, counts = kc.l_m, kc.l_scan, kc.l_st, kc.l_rc
    cap = kc.i32_rows

    def ld(addr):
        return fx.Int32(comm_ops.load_i32_lds(fx.Int64(addr)))

    def maximum(x, y):
        return fx.Int32((x > y).select(x, y))

    def tiles(x):
        return (x + fx.Int32(127)) >> fx.Int32(7)

    # A wave owns one destination. Tie-break on lowest local id.
    load = fx.Int32(0)
    key = fx.Int32(0)
    for j in range_constexpr(3):
        expert = lane + fx.Int32(j * WAVE)
        seg = wave * fx.Int32(96) + expert
        total = fx.Int32(0)
        for s in range_constexpr(4):
            total = total + ld(m + (seg + fx.Int32(384 * s)) * fx.Int32(4))
        load = load + tiles(total)
        key = maximum(key, (total << fx.Int32(8)) + fx.Int32(95) - expert)
    for j in range_constexpr(5):
        src = (lane ^ fx.Int32(1 << j)) * fx.Int32(4)
        load = load + fx.Int32(ds_bpermute(T.i32, src, load))
        key = maximum(key, fx.Int32(ds_bpermute(T.i32, src, key)))
    if lane == fx.Int32(0):
        comm_ops.store_i32_lds(fx.Int64(tmp + wave * fx.Int32(4)), load)
        comm_ops.store_i32_lds(fx.Int64(tmp + fx.Int32(16) + wave * fx.Int32(4)), key)
    _rawbar()
    # Every wave reads exactly the same four load/key pairs.
    hi = _uniform(ld(tmp))
    lo = hi
    owner = fx.Int32(0)
    helper = fx.Int32(0)
    for d in range_constexpr(1, 4):
        v = _uniform(ld(tmp + fx.Int32(4 * d)))
        owner = fx.Int32((v > hi).select(fx.Int32(d), owner))
        helper = fx.Int32((v < lo).select(fx.Int32(d), helper))
        hi = maximum(hi, v)
        lo = fx.Int32((v < lo).select(v, lo))
    hkey = _uniform(ld(tmp + fx.Int32(16) + owner * fx.Int32(4)))
    hot = owner * fx.Int32(96) + fx.Int32(95) - (hkey & fx.Int32(255))
    rows = hkey >> fx.Int32(8)
    parts = []
    for s in range_constexpr(4):
        parts.append(_uniform(ld(m + (hot + fx.Int32(384 * s)) * fx.Int32(4))))
    # Minimize the larger padded tile count. Keep the smaller transfer on
    # ties. Require a 16-tile margin and a full, unclipped receive plan.
    peak, cut = hi, fx.Int32(4)
    moved = fx.Int32(0)
    for q in range_constexpr(4):
        moved = moved + parts[3 - q]
        work = maximum(hi - tiles(rows) + tiles(rows - moved), lo + tiles(moved))
        cut = fx.Int32((work < peak).select(fx.Int32(3 - q), cut))
        peak = fx.Int32((work < peak).select(work, peak))
    active = (peak + fx.Int32(16) <= hi) & (hi * fx.Int32(128) <= cap)
    cut = fx.Int32(active.select(cut, fx.Int32(4)))
    move_mask = (fx.Int32(15) << cut) & fx.Int32(15)
    base = lo * fx.Int32(128)
    prefix, extra = fx.Int32(0), fx.Int32(0)
    for s in range_constexpr(4):
        n = fx.Int32(
            ((move_mask & fx.Int32(1 << s)) != fx.Int32(0)).select(
                parts[s], fx.Int32(0)
            )
        )
        extra = extra + n
        if const_expr(s < rank):
            prefix = prefix + n
        if tid == fx.Int32(s):
            comm_ops.store_i32_lds(fx.Int64(start + fx.Int32((97 + s) * 4)), n)
    helper_rows = fx.Int32((helper == fx.Int32(rank)).select(extra, fx.Int32(0)))
    if tid == fx.Int32(0):
        comm_ops.store_i32_lds(fx.Int64(start + fx.Int32(96 * 4)), base)
        comm_ops.store_i32_lds(fx.Int64(counts + fx.Int32(96 * 4)), helper_rows)
    primary = (hot - owner * fx.Int32(96)) * fx.Int32(4) + helper + fx.Int32(1)
    cmd = fx.Int32((active & (owner == fx.Int32(rank))).select(primary, fx.Int32(0)))
    return hot, helper, move_mask, base + prefix, cmd


@ASTRewriter.transform
def produce(kc, n_routes):
    """Overlap the count exchange and quantization; open the producer gate
    once the send list and all input wire rows are visible."""
    GATE_S, GATE_R, SEG_CNT_W = kc.plan_gate, kc.producer_gate, kc.hist_offset
    addr_ctl, alive, ar, bc, bid = kc.addr_ctl, kc.alive, kc.ar, kc.bc, kc.bid
    i32_rows, is_t0, l_m, l_rc, l_sb = kc.i32_rows, kc.is_t0, kc.l_m, kc.l_rc, kc.l_sb
    lane, lead_plan_lds = kc.lane, kc.lead_plan_lds
    lead_plan_replicas, off_ctl = kc.lead_plan_replicas, kc.off_ctl

    open_gates = kc.open_gates
    par, peer_va, rank, rsrc_actl = kc.par, kc.peer_va, kc.rank, kc.rsrc_actl
    rsrc_ctl, rsrc_ids, rsrc_x = kc.rsrc_ctl, kc.rsrc_ids, kc.rsrc_x
    spin_end, tag, tid, tok, wave = kc.spin_end, kc.tag, kc.tid, kc.tok, kc.wave
    lds_cnt, SEGCAP, gen = kc.lds_cnt, kc.max_routes, kc.gen
    PB = 1
    is_prod, l_st = kc.is_prod, kc.l_st
    rsrc_send = create_buffer_resource_from_addr(
        kc.addr_send, num_records_bytes=4 * kc.send_capacity
    )
    rsrc_wire = create_buffer_resource_from_addr(
        kc.addr_wire, num_records_bytes=kc.wire_bytes
    )
    T_ = (n_routes + fx.Int32(T_CHUNK - 1)) // fx.Int32(T_CHUNK)
    T_ = fx.Int32((T_ < fx.Int32(1)).select(fx.Int32(1), T_))
    T_ = fx.Int32((T_ > fx.Int32(T_MAX)).select(fx.Int32(T_MAX), T_))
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

            # Invalid ids have no histogram entry. Select a safe LDS
            # index even though the corresponding VMEM store is masked.
            sg = fx.Int32(
                (v >= fx.Int32(0)).select(
                    v & fx.Int32((1 << SEG_BITS) - 1), fx.Int32(0)
                )
            )
            hb = fx.Int32(comm_ops.load_i32_lds(fx.Int64(l_hb + sg * fx.Int32(4))))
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

        # One wave per peer sends a complete histogram row over TDM.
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
                        comm_ops.store_i32_lds(
                            fx.Int64(
                                l_hist
                                + (fx.Int32(128 * j + q) + lane * fx.Int32(4))
                                * fx.Int32(4)
                            ),
                            (tag << fx.Int32(COUNT_BITS)) | c_,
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
                        cache_policy=SCOPE_SYS,
                    )
                    rocdl.s_nop(0)
            # The row leaves LDS before the CTA reuses it.
            TDM.tdm_wait(0)
            _rawbar()
    # ---- CTA 0: X1 from every source -> every destination's
    # layout (the staged compact one: expert-major, each expert
    # padded to tile_m, sources in rank order inside it) -> the
    # send table (replicated) -> send gates. Every rank lays out
    # from the same matrix, so senders and receivers agree.
    if bid == fx.Int32(0):
        tag_hi = tag << fx.Int32(COUNT_BITS)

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
                    ((fx.Int32(v4[q]) & fx.Int32(~COUNT_MASK)) != tag_hi).select(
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
                _trap()
            for q in range_constexpr(4):
                comm_ops.store_i32_lds(
                    fx.Int64(l_m + (w0 + fx.Int32(q)) * fx.Int32(4)),
                    fx.Int32(v4[q]) & fx.Int32(COUNT_MASK),
                )
        _rawbar()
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

                    # The rank's own receive plan is the same padded scan
                    # used to compute every sender's physical row offset.
                    if (d_ == fx.Int32(rank)) & live:
                        comm_ops.store_i32_lds(fx.Int64(l_st + le * fx.Int32(4)), start)
                        room = i32_rows - start
                        room = fx.Int32((room < fx.Int32(0)).select(fx.Int32(0), room))
                        comm_ops.store_i32_lds(
                            fx.Int64(l_rc + le * fx.Int32(4)),
                            fx.Int32((tot > room).select(room, tot)),
                        )
        _rawbar()
        # The producers need only the segment table and the wire rows:
        # their gate (GATE_R) opens before the plan and the masks.
        stream_segtable(kc)
        rocdl.s_wait_storecnt(0)
        _rawbar()
        # The send table has consumed the original X1 counts. The
        # owner's flag masks now cover only its retained sources.
        bit = fx.Int32(1) << (tid & fx.Int32(3))
        if (tid < fx.Int32(4)) & ((move_mask & bit) != fx.Int32(0)):
            comm_ops.store_i32_lds(
                fx.Int64(l_m + (hot + tid * fx.Int32(SEGS_PAD)) * fx.Int32(4)), 0
            )
        if wave == fx.Int32(0):
            # The producers gather the wire rows every other CTA quantized.
            qd_w = fx.Int32(CTL_QDONE) + par * fx.Int32(32)
            qd = _uniform(_load_i32_dev(rsrc_ctl, qd_w))
            t_end = spin_end()
            live = fx.Int32(1)
            while (qd < fx.Int32(G - 1)) & (live != fx.Int32(0)):
                fx.rocdl.s_sleep(LEAD_SLEEP)
                qd = _uniform(_load_i32_dev(rsrc_ctl, qd_w))
                live = alive(t_end)
            if qd < fx.Int32(G - 1):
                _trap()
            for c in range_constexpr((P + WAVE - 1) // WAVE):
                b_ = lane + fx.Int32(c * WAVE + PB)
                buffer_store(
                    gen,
                    rsrc_ctl,
                    fx.Int32(GATE_R) + b_ * fx.Int32(GATE_STRIDE),
                    mask=b_ < fx.Int32(PB + P),
                    cache_modifier=SCOPE_DEV,
                )
        # The plan is known now (this rank's receive counts, which
        # the wave laying out this rank wrote): wave 0 lays it
        # out, every wave publishes it with the send table below.
        if wave == fx.Int32(0):
            cnts = []
            for j in range_constexpr(EPR_CH):
                e_ = lane + fx.Int32(j * WAVE)
                c_ = fx.Int32(comm_ops.load_i32_lds(fx.Int64(l_rc + e_ * fx.Int32(4))))
                cnts.append(fx.Int32((e_ < fx.Int32(PLAN_EPR)).select(c_, fx.Int32(0))))
            lead_plan_lds(cnts)
            # Replica word 97 is padding and excluded from the scan.
            if lane == fx.Int32(1):
                comm_ops.store_i32_lds(fx.Int64(lds_cnt + fx.Int32(97 * 4)), copy_cmd)
        _rawbar()
        lead_plan_replicas()
        stream_masks(kc)
        rocdl.s_wait_storecnt(0)
        _rawbar()
        if wave == fx.Int32(0):
            open_gates(GATE_S)

    # Each non-lead wave quantizes a token once, independently of top-k.
    if bid > fx.Int32(0):
        for t in range((bid - fx.Int32(1)) * fx.Int32(4) + wave, tok, (G - 1) * 4):
            raws = []
            for jj in range_constexpr(NG):
                in_dw = t * fx.Int32(H // 2) + (lane + fx.Int32(jj * WAVE)) * fx.Int32(
                    16
                )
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
            bfs = [fx.Vector(raw).bitcast(fx.BFloat16) for raw in raws]
            for jj in range_constexpr(NG):
                amax = fx.Float32(AMAX_FLOOR)
                chunks = []
                for c in range_constexpr(4):
                    bf = bfs[4 * jj + c]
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
            for jj in range_constexpr(NG):
                buffer_store(
                    packed_v[jj],
                    rsrc_wire,
                    t * fx.Int32(ROW // 4) + (lane + fx.Int32(jj * WAVE)) * fx.Int32(4),
                    cache_modifier=SCOPE_DEV,
                )
            for jj in range_constexpr(NG):
                buffer_store(
                    sc_dw[jj],
                    rsrc_wire,
                    t * fx.Int32(ROW // 4) + fx.Int32(PAYLOAD // 4 + jj * 8) + lane,
                    mask=lane < fx.Int32(8),
                    cache_modifier=SCOPE_DEV,
                )
    if bid > fx.Int32(0):
        # Every wave's wire rows retired (SCOPE_DEV) before the count.
        rocdl.s_wait_storecnt(0)
        _rawbar()
        if is_t0:
            comm_ops.atomic_add_agent(
                addr_ctl + fx.Int64(CTL_QDONE * 4) + fx.Int64(par) * 128,
                fx.Int32(1),
            )
    if is_prod:
        stream_produce(kc)
        # Every producer (even one with no runs) drains its TDM
        # stores in stream_produce. Retire rowmap and flag stores
        # too before announcing this CTA to the local counter.
        rocdl.s_wait_storecnt(0)
        _rawbar()
        if is_t0:
            previous = fx.Int32(
                comm_ops.atomic_add_agent(
                    addr_ctl + fx.Int64(CTL_SENT * 4) + fx.Int64(par) * fx.Int64(128),
                    fx.Int32(1),
                )
            )
            comm_ops.store_i32_lds(fx.Int64(bc + fx.Int32(28)), previous)
        _rawbar()
        sent = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(28))))
        if sent == fx.Int32(P - 1):
            for pe in range_constexpr(4):
                comm_ops.store_i32_global_system_monotonic(
                    peer_va(pe, off_ctl + SENT_OFFSET + rank * 4)
                    + fx.Int64(tid) * fx.Int64(128),
                    gen,
                )
            rocdl.s_wait_storecnt(0)


@ASTRewriter.transform
def stream_segtable(kc):
    """STREAM, CTA 0 (every wave), after the layout: the segment table the
    producers decode their runs from.


    Run order: local expert outer, peers rotated by rank, then the
    segment's rows. Cut at flag tiles into runs of at most eight rows.
    """
    i32_rows, l_m = kc.i32_rows, kc.l_m
    l_scan, l_sb, lane = kc.l_scan, kc.l_sb, kc.lane
    rank, tid, wave = kc.rank, kc.tid, kc.wave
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
        valid = p < fx.Int32(E)
        lo = p // fx.Int32(npes)
        j = p - lo * fx.Int32(npes)
        le = lo
        d = j + fx.Int32(rank)
        d = fx.Int32((d >= fx.Int32(npes)).select(d - fx.Int32(npes), d))
        seg = fx.Int32(valid.select(d * fx.Int32(EPR) + le, fx.Int32(0)))
        c_raw = lds(l_m + (fx.Int32(rank * SEGS_PAD) + seg) * fx.Int32(4))
        sb = lds(l_sb + seg * fx.Int32(4))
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
    for q in range_constexpr(Q):
        p, valid, seg, sb, c, nr = ents[q]
        vals = (fx.Int32(valid.select(run0, fx.Int32(0x7FFFFFFF))), sb, c, seg)
        for k_ in range_constexpr(4):
            buffer_store(
                vals[k_],
                rsrc_segt,
                fx.Int32(k_ * NPOS2) + p,
                cache_modifier=SCOPE_DEV,
            )
        run0 = run0 + nr
    if tid == fx.Int32(0):
        buffer_store(all_runs, rsrc_segt, fx.Int32(4 * NPOS2), cache_modifier=SCOPE_DEV)


@ASTRewriter.transform
def stream_masks(kc):
    """STREAM, CTA 0 (every wave): each of this rank's flag tiles' source
    mask. Split long expert runs into disjoint stripes before opening GATE_S."""

    TILE_CAP, i32_rows, l_m = kc.flag_count, kc.i32_rows, kc.l_m
    l_rc, l_st, rank, tid = kc.l_rc, kc.l_st, kc.rank, kc.tid
    rsrc_tsrc = create_buffer_resource_from_addr(
        kc.addr_tsrc, num_records_bytes=TILE_CAP * 4
    )

    def lds(a):
        return fx.Int32(comm_ops.load_i32_lds(fx.Int64(a)))

    stripes = 8

    first = tid >> fx.Int32(3)
    for le in range(first, PLAN_EPR, 4 * WAVE // stripes):
        base = lds(l_st + le * fx.Int32(4))
        rows = lds(l_rc + le * fx.Int32(4))
        starts = []
        ms = []
        acc = base
        for s_ in range_constexpr(npes):
            pos = l_m + (fx.Int32(s_ * SEGS_PAD + rank * EPR) + le) * fx.Int32(4)
            pos = fx.Int32(
                (le == fx.Int32(EPR)).select(l_st + fx.Int32((97 + s_) * 4), pos)
            )
            m_s = lds(pos)
            starts.append(acc)
            ms.append(m_s)
            acc = acc + m_s
        t0 = base >> fx.Int32(FSH)
        t1 = t0 + (rows + fx.Int32(TM - 1)) // fx.Int32(TM) * fx.Int32(SUB)
        t1 = fx.Int32((t1 < fx.Int32(TILE_CAP)).select(t1, fx.Int32(TILE_CAP)))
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


@ASTRewriter.transform
def stream_produce(kc):
    """STREAM, producer CTAs (1..P), every wave: once the send gate is open,
    S1F's producer pipeline over this rank's runs, decoded from the segment
    table (copied into LDS past the producer's ring)."""

    GATE_R, SEGCAP, TBL_OFF = kc.producer_gate, kc.max_routes, kc.table_lds
    CAP, MAXR, rank = kc.rows, kc.max_routes, kc.rank
    ar, gen, lane, par, tid, wave = kc.ar, kc.gen, kc.lane, kc.par, kc.tid, kc.wave
    tok, wait_gate = kc.tok, kc.wait_gate
    wait_gate(GATE_R)
    rsrc_segt = create_buffer_resource_from_addr(
        kc.addr_segt, num_records_bytes=(4 * NPOS2 + 32) * 4
    )
    tb = ar + fx.Int32(TBL_OFF)
    # Every load in flight before the first LDS store.
    NV = 4 * NPOS2 // (4 * 4 * WAVE)
    vs = []
    for c in range_constexpr(NV):
        vs.append(
            fx.Vector(
                buffer_load(
                    rsrc_segt,
                    (tid + fx.Int32(c * 4 * WAVE)) * fx.Int32(4),
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=SCOPE_DEV,
                )
            )
        )
    n_runs = _uniform(_load_i32_dev(rsrc_segt, fx.Int32(4 * NPOS2)))
    for c in range_constexpr(NV):
        _vst4(
            tb + (tid + fx.Int32(c * 4 * WAVE)) * fx.Int32(16),
            [fx.Int32(vs[c][q]) for q in range_constexpr(4)],
        )
    _rawbar()
    peer_bits = max(1, (int(npes) - 1).bit_length())

    def run_entry(q):
        """Lane's run q: the last position whose first run is <= q, then
        the run's rows inside that segment."""
        qq = fx.Int32((q > n_runs - fx.Int32(1)).select(n_runs - fx.Int32(1), q))
        qq = fx.Int32((qq < fx.Int32(0)).select(fx.Int32(0), qq))
        pos = fx.Int32(0)
        for b_ in range_constexpr(NPOS2.bit_length() - 1):
            st = NPOS2 >> (b_ + 1)
            v = _vld(tb + (pos + fx.Int32(st)) * fx.Int32(4))
            pos = fx.Int32((v <= qq).select(pos + fx.Int32(st), pos))
        k = qq - _vld(tb + pos * fx.Int32(4))
        sb = _vld(tb + (pos + fx.Int32(NPOS2)) * fx.Int32(4))
        c = _vld(tb + (pos + fx.Int32(2 * NPOS2)) * fx.Int32(4))
        seg = _vld(tb + (pos + fx.Int32(3 * NPOS2)) * fx.Int32(4))
        dest = seg >> fx.Int32(SEG_BITS)
        seg = seg & fx.Int32((1 << SEG_BITS) - 1)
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

    # The producer reads the just-published local list and wire at
    # device scope. Its peer stores keep the shared S1F system scope.
    s1f_produce(
        _PCtx(
            APRE=False,
            APRE_SCALE_OFF=0,
            FSH=FSH,
            OP_STORES=1,
            PAY_ITERS=0,
            R=R,
            RBK=RBK,
            S=S1F_SLOTS,
            SC_CHUNKS=0,
            SC_ITERS=0,
            ST_CAP=(2, 2),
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
            meta_stride=kc.max_routes,
            n_runs_in=n_runs,
            npes=npes,
            off_ep_rowmap=kc.off_rowmap,
            off_out_tok=kc.off_disp,
            off_tile_flag=kc.flag_offset,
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
            send_cap=kc.send_capacity,
            tid=tid,
            topk=K,
            wave=wave,
            win_base=kc.win_base,
            win_stride=kc.win_stride,
            wts_cap=MAXR,
        )
    )


@ASTRewriter.transform
def copy_shard(kc):
    """Copy one complete expert *within the launch*. Producers have drained
    the ring and hold no static GEMM ticket. Own storage: this CTA's ordinary
    GEMM arena and the helper's checked, disjoint compact scratch extension.
    """
    spec = kc.shard

    passes, ncta = 4, 30
    bid, wave, bc, ar, is_t0 = kc.bid, kc.wave, kc.bc, kc.ar, kc.is_t0
    par, gen, addr_ctl, peer_va = kc.par, kc.gen, kc.addr_ctl, kc.peer_va
    planes = (kc.arg_w1, kc.arg_w1_scale, kc.arg_w2, kc.arg_w2_scale)
    chunks, sizes, offsets = spec["chunks"], spec["sizes"], spec["offsets"]
    start = spec["base"]
    if (bid > fx.Int32(0)) & (bid <= fx.Int32(ncta)):
        cmd = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(24))))
        if (cmd > fx.Int32(0)) & (cmd <= fx.Int32(384)):
            helper = (cmd - fx.Int32(1)) & fx.Int32(3)
            local = (cmd - fx.Int32(1)) >> fx.Int32(2)
            target = peer_va(helper, start)
            part = (bid - fx.Int32(1)) * fx.Int32(4) + wave

            def post(j, pos, width, send, idx):
                desc = TDM.tdm_group1(width, chunks[j] // width, 1)
                if const_expr(send):
                    dst = (
                        target
                        + fx.Int64(offsets[j])
                        + fx.Int64(idx) * fx.Int64(chunks[j])
                    )
                    TDM.tdm_store(
                        TDM.tdm_group0(pos, dst), desc, cache_policy=SCOPE_SYS
                    )
                else:
                    src = fx.Int64(fx.ptrtoint(planes[j])) + fx.Int64(local) * fx.Int64(
                        sizes[j]
                    )
                    src = src + fx.Int64(idx) * fx.Int64(chunks[j])
                    TDM.tdm_load(TDM.tdm_group0(pos, src), desc)
                rocdl.s_nop(0)

            # All four planes fit simultaneously. Keep three descriptors
            # in flight, loading the two large tensors first. Each store
            # follows its own load by four positions in the in-order FIFO.
            pos = ar + wave * fx.Int32(spec["lds"] // 4)
            # A smaller set of producers can cover the same 480 chunks
            # while the others return to the GEMM queues. Only reuse a
            # wave's own slice, after its previous stores have drained.
            for iteration in range(passes):
                idx = part + iteration * fx.Int32(ncta * 4)
                for step in range_constexpr(8):
                    j = (0, 2, 1, 3)[step % 4]
                    if const_expr(step >= 3):
                        TDM.tdm_wait(2)
                    post(
                        j,
                        pos + fx.Int32(spec["positions"][j]),
                        spec["widths"][j],
                        step >= 4,
                        idx,
                    )
                TDM.tdm_wait(0)
            _rawbar()

            # Only the last of the 30 copy workers can publish the tag.
            # All four waves have drained all their peer stores first.
            if is_t0:
                counter = (
                    addr_ctl + fx.Int64(CTL_COPY * 4) + fx.Int64(par) * fx.Int64(128)
                )
                old = fx.Int32(comm_ops.atomic_add_agent(counter, fx.Int32(1)))
                if old == fx.Int32(ncta - 1):
                    comm_ops.store_i32_global_system_monotonic(target, gen)
                    rocdl.s_wait_storecnt(0)
            _rawbar()
