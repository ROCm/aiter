# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device protocol for the EP4 persistent queue.

Each generation exchanges the per-source counts before a rank reuses a
peer's rows. Only the current expert tile's flags gate its A loads. The
last GEMM1 column signals the intermediate, and the last retired scatter
signals the peer reduces. A generation is visible in every flag word;
an uninitialized flag cannot satisfy a wait.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.rocdl import ballot, readlane
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)

from ..compact_plan import _wave32_inclusive_scan_i32
from ..config import _WAVE_SIZE as WAVE
from ..s1f_stage1 import (
    _OOB,
    FLAG_STRIDE,
    GEN_MOD,
    SCOPE_DEV,
    SCOPE_SYS,
    _buffer_atomic_add_ret,
    _i32_lo,
    _now,
    _popc,
    _rawbar,
    _trap,
    _uniform,
)
from . import CLOSE_OFFSET, FLAG_ROWS, INTER, SENT_OFFSET
from . import EXPERTS as E
from . import HIDDEN as H
from . import LOCAL as EPR
from . import PRODUCERS as P
from . import TILE_M as TM
from . import TOPK as K
from . import WORKERS as G
from . import WORLD as npes

# Local control (dwords). Separate the high-traffic counters. Parity
# double-buffers the resettable heads. The entry counters never reset.
CTL_ENTRY, N_TICKET, TICKET_STRIDE = 0, 64, 16
CTL_COPY, CTL_CLOSE, CTL_SENT = 2048, 3072, 4736
CTL_TALLY, CTL_PHEAD, CTL_QDONE = 5248, 5376, 5504
CTL_XQ, XQ_PAR = 5632, 256
CTL_G1, G1_STRIDE, G1_READY = 6144, 64, 32
GATE_STRIDE = SEG_STRIDE = 32
PLAN_REPS, PLAN_SLOT = 128, 128
PLAN_EPR, EPR_CH = EPR + 1, 4
LEAD_SLEEP, POLL_SL = 1, 32
RED_ELEMS = 512
N1, NT1, NT2 = 2 * INTER, 2 * INTER // 256, H // 256
GROUP_M, LEAD = 16, 3
SUB = TM // FLAG_ROWS


def _load_i32_sys(rsrc, word, *, volatile=True):
    return fx.Int32(
        buffer_load(
            rsrc,
            word,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=SCOPE_SYS | ((1 << 31) if volatile else 0),
        )
    )


def _load_i32_dev(rsrc, word):
    """Volatile SCOPE_DEV i32 load (a device-local word another CTA stores)."""
    return fx.Int32(
        buffer_load(
            rsrc,
            word,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=SCOPE_DEV | (1 << 31),
        )
    )


class KCtx:
    """The megakernel's build constants and, while its body is traced, the
    per-thread values and protocol helpers that the protocol and the dispatch
    phases share. They read its fields into locals first: a method of it called
    inside a traced ``if`` or loop would have the DSL carry the whole object
    through that region."""

    def __init__(self, base=None, **fields):
        if base is not None:
            self.__dict__.update(base.__dict__)
        self.__dict__.update(fields)


@ASTRewriter.transform
def bind_base(kc):
    win_base, win_stride = kc.win_base, kc.win_stride

    def peer_va(pe, off):
        return win_base + fx.Int64(pe) * win_stride + fx.Int64(off)

    def spin_end():
        return _now() + fx.Int64(120 * 100_000_000)  # 100 MHz device clock

    def alive(t_end):
        return fx.Int32((_now() < t_end).select(fx.Int32(1), fx.Int32(0)))

    kc.peer_va, kc.spin_end, kc.alive = peer_va, spin_end, alive


@ASTRewriter.transform
def start(kc):
    """Entry ticket -> (generation, parity, X1 tag); CTA 0 resets the next
    launch's counters."""

    addr_ctl, bc, bid = kc.addr_ctl, kc.bc, kc.bid
    is_t0, lane, rsrc_ctl, wave = kc.is_t0, kc.lane, kc.rsrc_ctl, kc.wave
    # ---- entry ticket (u64) -> generation, parity ----
    # CTA b takes its ticket on counter b % N_TICKET, which G / N_TICKET
    # CTAs share and every launch advances by exactly that much: one
    # counter for all G CTAs queued the last ones ~15 us.
    if is_t0:
        t64 = fx.Int64(
            comm_ops.atomic_add_agent(
                addr_ctl
                + fx.Int64(CTL_ENTRY * 4)
                + fx.Int64(
                    (bid & fx.Int32(N_TICKET - 1)) * fx.Int32(TICKET_STRIDE * 4)
                ),
                fx.Int64(1),
            )
        )
        l64 = t64 // fx.Int64(G // N_TICKET)
        comm_ops.store_i32_lds(
            fx.Int64(bc), _i32_lo(l64 % fx.Int64(GEN_MOD)) + fx.Int32(1)
        )
        comm_ops.store_i32_lds(fx.Int64(bc + fx.Int32(4)), _i32_lo(l64) & fx.Int32(1))
        # X1 tag: 14 bits, never 0, differs from the previous launch's.
        comm_ops.store_i32_lds(
            fx.Int64(bc + fx.Int32(16)),
            _i32_lo(l64 % fx.Int64(16383)) + fx.Int32(1),
        )
    _rawbar()
    gen = _uniform(comm_ops.load_i32_lds(fx.Int64(bc)))
    par = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(4))))
    tag = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(16))))
    other = fx.Int32(1) - par
    # ---- CTA 0: reset the next launch's counters ----

    # The peer close includes the stores that zero the opposite parity.
    if (bid == fx.Int32(0)) & (wave == fx.Int32(0)):
        for j in range_constexpr(2):
            head = (CTL_COPY, CTL_CLOSE)[j]
            if lane == fx.Int32(j):
                buffer_store(
                    fx.Int32(0),
                    rsrc_ctl,
                    fx.Int32(head) + other * fx.Int32(32),
                    cache_modifier=SCOPE_DEV,
                )
        if lane == fx.Int32(3):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                fx.Int32(CTL_TALLY) + other * fx.Int32(32),
                cache_modifier=SCOPE_DEV,
            )
        if lane < fx.Int32(8):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                fx.Int32(CTL_XQ) + other * fx.Int32(XQ_PAR) + lane * fx.Int32(32),
                cache_modifier=SCOPE_DEV,
            )
        if lane == fx.Int32(0):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                fx.Int32(CTL_SENT) + other * fx.Int32(32),
                cache_modifier=SCOPE_DEV,
            )
        if lane < fx.Int32(2):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                fx.Int32(CTL_PHEAD)
                + lane * fx.Int32(CTL_QDONE - CTL_PHEAD)
                + other * fx.Int32(32),
                cache_modifier=SCOPE_DEV,
            )
        rocdl.s_wait_storecnt(0)
    return gen, par, tag


@ASTRewriter.transform
def bind_protocol(kc):
    """Define the lead/follower plan exchange and the per-CTA gate operations."""
    SHORT = kc.packed_reps
    N_REPS = SHORT or PLAN_REPS
    PLAN_W = kc.plan_offset
    alive, bc, bid, gen, lane = kc.alive, kc.bc, kc.bid, kc.gen, kc.lane
    lds_cnt, lds_end = kc.lds_cnt, kc.lds_end
    rsrc_actl, rsrc_ctl, spin_end, wave = (
        kc.rsrc_actl,
        kc.rsrc_ctl,
        kc.spin_end,
        kc.wave,
    )

    def poll_peer_flags():
        src = fx.Int32((lane < fx.Int32(npes)).select(lane, fx.Int32(0)))
        flag_w = fx.Int32(CLOSE_OFFSET // 4) + src * fx.Int32(FLAG_STRIDE // 4)
        cur = _load_i32_sys(rsrc_actl, flag_w)
        bad = fx.Int32(ballot(T.i32, (lane < fx.Int32(npes)) & (cur != gen)))
        t_end = spin_end()
        live = fx.Int32(1)
        while (bad != fx.Int32(0)) & (live != fx.Int32(0)):
            fx.rocdl.s_sleep(LEAD_SLEEP)
            cur = _load_i32_sys(rsrc_actl, flag_w)
            bad = fx.Int32(ballot(T.i32, (lane < fx.Int32(npes)) & (cur != gen)))
            live = alive(t_end)
        if bad != fx.Int32(0):
            _trap()

    def open_gates(gate_w):
        """Wave 0 of CTA 0: once its earlier stores retired, open
        every CTA's gate."""
        rocdl.s_wait_storecnt(0)
        for c in range_constexpr(G // WAVE):
            buffer_store(
                gen,
                rsrc_ctl,
                fx.Int32(gate_w) + (lane + fx.Int32(c * WAVE)) * fx.Int32(GATE_STRIDE),
                cache_modifier=SCOPE_DEV,
            )

    def wait_gate(gate_w):
        rdy_w = fx.Int32(gate_w) + bid * fx.Int32(GATE_STRIDE)
        cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
        t_end = spin_end()
        live = fx.Int32(1)
        while (cur != gen) & (live != fx.Int32(0)):
            fx.rocdl.s_sleep(POLL_SL)
            cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
            live = alive(t_end)
        if cur != gen:
            _trap()

    def lead_plan_lds(cnts):
        """CTA 0 lays out a local plan and stages counts for its replicas."""
        plan_from_counts(cnts)
        for j in range_constexpr(EPR_CH):
            comm_ops.store_i32_lds(
                fx.Int64(lds_cnt + (lane + fx.Int32(j * WAVE)) * fx.Int32(4)),
                cnts[j],
            )

    def lead_plan_replicas():
        """CTA 0, every wave: a quarter of the plan replicas from the
        replica counts in LDS (after a barrier past lead_plan_lds)."""
        pk = []
        for j2 in range_constexpr(EPR_CH):
            pk.append(
                fx.Int32(
                    comm_ops.load_i32_lds(
                        fx.Int64(lds_cnt + (lane + fx.Int32(j2 * WAVE)) * fx.Int32(4))
                    )
                )
            )
        if const_expr(SHORT):
            # Each lane already owns the two counts it packs. Keep the
            # original replica stride and release gate; only halve the data.
            pk = [pk[0] | (pk[1] << fx.Int32(16)), pk[2] | (pk[3] << fx.Int32(16))]
        for c in range_constexpr(N_REPS // 4):
            slot_w = fx.Int32(PLAN_W) + (
                wave * fx.Int32(N_REPS // 4) + fx.Int32(c)
            ) * fx.Int32(PLAN_SLOT)
            for j2 in range_constexpr(len(pk)):
                buffer_store(
                    pk[j2],
                    rsrc_ctl,
                    slot_w + fx.Int32(j2 * WAVE) + lane,
                    cache_modifier=SCOPE_DEV,
                )

    def follower_plan(gate_w):
        """Wave 0 of every other CTA: once its gate opens, its LDS plan
        from its replica."""
        slot_w = fx.Int32(PLAN_W) + (bid & fx.Int32(N_REPS - 1)) * fx.Int32(PLAN_SLOT)

        wait_gate(gate_w)
        pkw = []
        for j2 in range_constexpr(2 if SHORT else EPR_CH):
            raw = _load_i32_dev(rsrc_ctl, slot_w + fx.Int32(j2 * WAVE) + lane)
            if const_expr(SHORT):
                pkw.append(raw & fx.Int32(65535))
                pkw.append((raw >> fx.Int32(16)) & fx.Int32(65535))
            else:
                pkw.append(raw)
        if lane == fx.Int32(1):
            # Word 97 follows the 96 native counts and the shard.
            comm_ops.store_i32_lds(fx.Int64(bc + fx.Int32(24)), pkw[3])
        cnts = [
            fx.Int32(
                (lane + fx.Int32(j * WAVE) < fx.Int32(PLAN_EPR)).select(
                    pkw[j], fx.Int32(0)
                )
            )
            for j in range_constexpr(EPR_CH)
        ]
        plan_from_counts(cnts)

    def plan_from_counts(cnts):
        """Wave 0: lay the m-tiles out from the per-expert row counts
        (lane l, chunk j: expert l + 32 j) into the LDS plan."""
        carry = fx.Int32(0)
        for j in range_constexpr(EPR_CH):
            e_ = lane + fx.Int32(j * WAVE)
            c_ = cnts[j]
            mt = (c_ + fx.Int32(TM - 1)) // fx.Int32(TM)
            incl = _wave32_inclusive_scan_i32(mt, lane) + carry
            # end << 8 | (rows of the last m-tile - 1).
            comm_ops.store_i32_lds(
                fx.Int64(lds_end + e_ * fx.Int32(4)),
                (incl << fx.Int32(8)) | ((c_ - fx.Int32(1)) & fx.Int32(TM - 1)),
            )
            carry = _uniform(readlane(T.i32, arith.unwrap(incl), WAVE - 1))
        if lane == fx.Int32(0):
            comm_ops.store_i32_lds(fx.Int64(bc + fx.Int32(8)), carry)

    kc.poll_peer_flags, kc.open_gates = poll_peer_flags, open_gates
    kc.wait_gate, kc.follower_plan = wait_gate, follower_plan
    kc.lead_plan_lds, kc.lead_plan_replicas = lead_plan_lds, lead_plan_replicas


@ASTRewriter.transform
def plan(kc):
    """The lead CTA has a plan already. Everyone else reads a replica."""
    bc, bid, wave, follower = kc.bc, kc.bid, kc.wave, kc.follower_plan
    if (bid != fx.Int32(0)) & (wave == fx.Int32(0)):
        follower(kc.plan_gate)
    _rawbar()
    n_mt = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(8))))
    return n_mt


@ASTRewriter.transform
def gemm_queue(kc, n_mt):
    """Run the 18:20 GEMM1/GEMM2 mix and count locally retired items."""
    addr_ctl = kc.addr_ctl
    alive, arg_a2, arg_a2_scale = kc.alive, kc.arg_a2, kc.arg_a2_scale
    arg_disp, arg_disp_scale, arg_rowmap = kc.arg_disp, kc.arg_disp_scale, kc.arg_rowmap
    w1_base, s1_base, w2_base = kc.arg_w1, kc.arg_w1_scale, kc.arg_w2
    s2_base, bc, bid = kc.arg_w2_scale, kc.bc, kc.bid
    f32_swiglu_limit, g1_task, g2_task = kc.f32_swiglu_limit, kc.g1_task, kc.g2_task
    g1h_task, g2h_task = kc.g1h_task, kc.g2h_task
    gen, i32_rows, is_t0, lane = kc.gen, kc.i32_rows, kc.is_t0, kc.lane
    lds_end, meta1_holder = kc.lds_end, kc.meta1_holder
    meta2_holder, par, ready1_holder = kc.meta2_holder, kc.par, kc.ready1_holder
    ready2_holder, rsrc_ctl, spin_end = kc.ready2_holder, kc.rsrc_ctl, kc.spin_end
    # Four invariant packed endpoints per lane, including the helper
    # at 96. No plan location changes while a CTA executes the queue.
    ends = []
    for j in range_constexpr(4):
        p = lds_end + (lane + fx.Int32(j * WAVE)) * fx.Int32(4)
        ends.append(fx.Int32(comm_ops.load_i32_lds(fx.Int64(p))))

    rsrc_actl, TILE_CAP = kc.rsrc_actl, kc.flag_count
    is_prod, peer_va, rank = kc.is_prod, kc.peer_va, kc.rank
    rsrc_flag = create_buffer_resource_from_addr(
        peer_va(rank, kc.flag_offset), num_records_bytes=TILE_CAP * FLAG_STRIDE
    )
    rsrc_tsrc = create_buffer_resource_from_addr(
        kc.addr_tsrc, num_records_bytes=TILE_CAP * 4
    )
    # Lane (flag tile j of the m-tile, source s): j * npes + s.
    f_sub = lane // fx.Int32(npes)
    f_src = lane - f_sub * fx.Int32(npes)
    f_on = lane < fx.Int32(SUB * npes)
    split_va = peer_va(rank, kc.shard["base"])
    split_rsrc = create_buffer_resource_from_addr(split_va, num_records_bytes=256)
    split_offsets = kc.shard["offsets"]

    def wait_tiles(i):
        """STREAM: every source with rows in plan m-tile i's flag tiles has
        published this launch's flag (its rows and rowmap pairs landed)."""
        tau = i * fx.Int32(SUB) + f_sub
        tau = fx.Int32((f_on & (tau < fx.Int32(TILE_CAP))).select(tau, fx.Int32(0)))
        msk = fx.Int32(
            buffer_load(
                rsrc_tsrc,
                tau,
                vec_width=1,
                dtype=T.i32,
                mask=f_on,
                cache_modifier=SCOPE_DEV,
            )
        )
        need = f_on & (((msk >> f_src) & fx.Int32(1)) != fx.Int32(0))
        fw = tau * fx.Int32(FLAG_STRIDE // 4) + f_src
        cur = fx.Int32(
            buffer_load(
                rsrc_flag,
                fw,
                vec_width=1,
                dtype=T.i32,
                mask=f_on,
                cache_modifier=SCOPE_SYS | (1 << 31),
            )
        )
        bad = fx.Int32(ballot(T.i32, need & (cur != gen)))
        t_end = spin_end()
        live = fx.Int32(1)
        while (bad != fx.Int32(0)) & (live != fx.Int32(0)):
            fx.rocdl.s_sleep(POLL_SL)
            cur = fx.Int32(
                buffer_load(
                    rsrc_flag,
                    fw,
                    vec_width=1,
                    dtype=T.i32,
                    mask=f_on,
                    cache_modifier=SCOPE_SYS | (1 << 31),
                )
            )
            bad = fx.Int32(ballot(T.i32, need & (cur != gen)))
            live = alive(t_end)
        if bad != fx.Int32(0):
            _trap()

    def decode_mtile(i):
        """(expert, GEMM m-tile index, valid rows) of plan m-tile i: the
        expert is the number of inclusive m-tile ends <= i."""
        e_ = fx.Int32(0)
        # Count only the 96 native ends. If all are <= i, the helper
        # owns i. Read its last-row count from the fourth chunk.
        for j in range_constexpr(3):
            passed = (ends[j] >> fx.Int32(8)) <= i
            e_ = e_ + _popc(fx.Int32(ballot(T.i32, passed)))
        e_ = _uniform(e_)
        low = fx.Int32((e_ < fx.Int32(32)).select(ends[0], ends[1]))
        high = fx.Int32((e_ < fx.Int32(96)).select(ends[2], ends[3]))
        packed = fx.Int32((e_ < fx.Int32(64)).select(low, high))
        pk = fx.Int32(
            readlane(T.i32, arith.unwrap(packed), arith.unwrap(e_ & fx.Int32(31)))
        )
        last = i == ((pk >> fx.Int32(8)) - fx.Int32(1))
        return (
            e_,
            i,
            fx.Int32(last.select((pk & fx.Int32(TM - 1)) + fx.Int32(1), fx.Int32(TM))),
        )

    def item_weights(expert, weights, scales, index):
        # For a plan tile past the 96 native experts, decode_mtile
        # returns 96. Resolve that physical slot before either GEMM
        # builder computes an offset: the scratch holds one expert at 0.
        shard = expert == fx.Int32(EPR)
        if shard:
            flag = _uniform(_load_i32_sys(split_rsrc, fx.Int32(0)))
            deadline = spin_end()
            live = fx.Int32(1)
            while (flag != gen) & (live != fx.Int32(0)):
                fx.rocdl.s_sleep(POLL_SL)
                flag = _uniform(_load_i32_sys(split_rsrc, fx.Int32(0)))
                live = alive(deadline)
            if flag != gen:
                _trap()
        pt = fx.PointerType.get(fx.Uint8.ir_type, fx.AddressSpace.Global, 16)
        w = fx.Int64(
            shard.select(
                split_va + fx.Int64(split_offsets[index]),
                fx.Int64(fx.ptrtoint(weights)),
            )
        )
        s = fx.Int64(
            shard.select(
                split_va + fx.Int64(split_offsets[index + 1]),
                fx.Int64(fx.ptrtoint(scales)),
            )
        )
        return (
            fx.Int32(shard.select(fx.Int32(0), expert)),
            fx.inttoptr(pt, w),
            fx.inttoptr(pt, s),
        )

    def set_meta1(meta, ready_fn=None):
        meta1_holder[0] = meta
        ready1_holder[0] = ready_fn

    def set_meta2(meta, ready_fn):
        meta2_holder[0] = meta
        ready2_holder[0] = ready_fn

    n1 = fx.Int32(N1)
    n2 = fx.Int32(H)
    rows_cap = i32_rows

    total_units = n_mt * fx.Int32(NT2) + fx.Int32(1)

    U1 = n_mt * fx.Int32(NT1)
    U = U1 + n_mt * fx.Int32(NT2)
    bc_next = fx.Int64(bc + fx.Int32(12))
    # STREAM: the producers (CTAs 1..P) are still shipping rows when the
    # queue starts, so the other CTAs take the static items and a producer
    # joins with a claim.
    SQ = G - P

    # A strip has GROUP_M rows of M tiles. Interleave whole eight-claim
    # groups across the eight XCCs, transposing only complete strips.
    def order(w, NT):
        GM = GROUP_M
        k = w // fx.Int32(GM * NT)
        base = k * fx.Int32(GM)
        gsz = n_mt - base
        gsz = fx.Int32((gsz > fx.Int32(GM)).select(fx.Int32(GM), gsz))
        r = w - k * fx.Int32(GM * NT)
        x = r & fx.Int32(7)
        local = x * fx.Int32(GM * NT // 8) + (r >> fx.Int32(3))
        r = fx.Int32((gsz == fx.Int32(GM)).select(local, r))
        # Only the final, incomplete strip needs a variable divide.
        n = r >> fx.Int32(GM.bit_length() - 1)
        m = base + (r & fx.Int32(GM - 1))
        if gsz < fx.Int32(GM):
            n = r // gsz
            m = base + r - n * gsz
        return m, n

    # XCC x starts at x, x + 8, ... below SQ. Producers join via the
    # head for their own XCC after draining their last send and weight copy.
    band_x = bid & fx.Int32(7)
    q_head = fx.Int32(CTL_XQ * 4) + par * fx.Int32(XQ_PAR * 4) + band_x * fx.Int32(128)
    whole_m = n_mt & fx.Int32(-GROUP_M)
    mix_m = whole_m - fx.Int32(GROUP_M * LEAD)
    mix_m = fx.Int32((mix_m > fx.Int32(0)).select(mix_m, fx.Int32(0)))
    band_p = (whole_m - mix_m) * fx.Int32(NT1)
    band_e = band_p + mix_m * fx.Int32(NT1 + NT2)
    band_skip = mix_m * fx.Int32(NT2)
    u = fx.Int32((bid == fx.Int32(0)).select(fx.Int32(0), bid - fx.Int32(P)))
    if is_prod:
        if is_t0:
            old_q = _buffer_atomic_add_ret(rsrc_ctl, q_head, 1, SCOPE_DEV)
            old_q = old_q * fx.Int32(8) + band_x
            comm_ops.store_i32_lds(bc_next, fx.Int32(SQ) + old_q)
        _rawbar()
        u = _uniform(comm_ops.load_i32_lds(bc_next))
    n2_done = fx.Int32(0)
    n_items = fx.Int32(0)
    landed = fx.Int32(0)
    while u < U:

        ue = u
        # Three FC1 strips ahead of the mixed region; issue 9 groups
        # of FC1 for 10 of FC2. Finish a short FC1 strip before the FC2
        # drain. Every FC2 dependency has a smaller raw ticket, including
        # across queues. A CTA never waits on a later claim it holds.
        delta = ue - band_p
        s8 = fx.Int32((ue >= band_p).select(delta, fx.Int32(0))) >> fx.Int32(3)
        b8 = (s8 * fx.Int32(10)) // fx.Int32(19)
        take2 = s8 * fx.Int32(10) - b8 * fx.Int32(19) >= fx.Int32(9)
        mixed = fx.Int32(
            take2.select(U1 + b8 * fx.Int32(8) + band_x, ue - b8 * fx.Int32(8))
        )
        tail = fx.Int32(
            ((ue >= band_e) & (ue < U1 + band_skip)).select(ue - band_skip, ue)
        )
        ue = fx.Int32(((ue >= band_p) & (ue < band_e)).select(mixed, tail))
        n_items = n_items + fx.Int32(1)
        # One opportunistic read, never a global spin. A wave can drop
        # the per-item dispatch polls only if ALL four source ranks have
        # retired this generation's wire and rowmap stores. Otherwise
        # it keeps the original per-tile protocol. G1_READY and the
        # independent in-flight expert copy remain mandatory.
        if (n_items >= fx.Int32(4)) & (landed == fx.Int32(0)):
            sent_word = fx.Int32(SENT_OFFSET // 4) + (bid & fx.Int32(127)) * fx.Int32(
                32
            )
            sent = fx.Vector(
                buffer_load(
                    rsrc_actl,
                    sent_word,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=SCOPE_SYS | (1 << 31),
                )
            )
            ok = fx.Int32(1)
            for s in range_constexpr(4):
                ok = ok & fx.Int32(
                    (fx.Int32(sent[s]) == gen).select(fx.Int32(1), fx.Int32(0))
                )
            landed = _uniform(ok)

        # Issue the next claim before this item's GEMM. Only lane zero
        # needs a return value; all other lanes address out of bounds.
        claim = _buffer_atomic_add_ret(
            rsrc_ctl, fx.Int32(is_t0.select(q_head, fx.Int32(_OOB))), 1, SCOPE_DEV
        )
        if ue < U1:
            i, n = order(ue, NT1)
            e_, mt_idx, rows = decode_mtile(i)
            e_, arg_w1, arg_w1_scale = item_weights(e_, w1_base, s1_base, 0)

            def a_ready1(i=i, done=landed):
                # B loads can run before the producer has published A.
                if done == fx.Int32(0):
                    wait_tiles(i)

            set_meta1((e_, rows), a_ready1)
            # The m-tile's rows fit the half-height body (every item of
            # the m-tile takes the same branch: rows is the plan's).
            if rows <= fx.Int32(TM // 2):
                g1h_task(
                    arg_a2,
                    arg_disp,
                    arg_w1,
                    arg_disp_scale,
                    arg_w1_scale,
                    arg_disp,
                    arg_disp,
                    arg_a2_scale,
                    arg_disp,
                    rows_cap,
                    n1,
                    f32_swiglu_limit,
                    fx.Float32(1.0),
                    fx.Float32(1.0),
                    mt_idx * fx.Int32(2),
                    n,
                )
            else:
                g1_task(
                    arg_a2,
                    arg_disp,
                    arg_w1,
                    arg_disp_scale,
                    arg_w1_scale,
                    arg_disp,
                    arg_disp,
                    arg_a2_scale,
                    arg_disp,
                    rows_cap,
                    n1,
                    f32_swiglu_limit,
                    fx.Float32(1.0),
                    fx.Float32(1.0),
                    mt_idx,
                    n,
                )
            # Every wave waited its C / e8m0 stores (SCOPE_DEV) before
            # the body's closing barrier: count the item.
            if is_t0:
                cnt_va = (
                    addr_ctl
                    + fx.Int64(CTL_G1 * 4)
                    + fx.Int64(i) * fx.Int64(G1_STRIDE * 4)
                )
                old = fx.Int32(comm_ops.atomic_add_agent(cnt_va, fx.Int32(1)))
                if old == fx.Int32(NT1 - 1):
                    buffer_store(
                        gen,
                        rsrc_ctl,
                        fx.Int32(CTL_G1 + G1_READY) + i * fx.Int32(G1_STRIDE),
                        cache_modifier=SCOPE_DEV,
                    )
                    comm_ops.atomic_add_agent(cnt_va, fx.Int32(-NT1))
        else:
            n2_done = n2_done + fx.Int32(1)
            v = ue - U1

            i, n = order(v, NT2)
            e_, mt_idx, rows = decode_mtile(i)
            e_, arg_w2, arg_w2_scale = item_weights(e_, w2_base, s2_base, 2)
            # GEMM2's epilogue loads its rows' rowmap pairs before
            # a_ready: every wave waits for the m-tile's flags first
            # (set long since, but by another CTA's GEMM1 item).
            if landed == fx.Int32(0):
                wait_tiles(i)

            def a_ready(i=i):
                rdy_w = fx.Int32(CTL_G1 + G1_READY) + i * fx.Int32(G1_STRIDE)
                cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
                t_end = spin_end()
                live = fx.Int32(1)
                while (cur != gen) & (live != fx.Int32(0)):
                    fx.rocdl.s_sleep(POLL_SL)
                    cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
                    live = alive(t_end)
                if cur != gen:
                    _trap()

            set_meta2((e_, rows), a_ready)
            if rows <= fx.Int32(TM // 2):
                g2h_task(
                    arg_disp,
                    arg_a2,
                    arg_w2,
                    arg_a2_scale,
                    arg_w2_scale,
                    arg_disp,
                    arg_disp,
                    arg_disp,
                    arg_rowmap,
                    rows_cap,
                    n2,
                    f32_swiglu_limit,
                    fx.Float32(1.0),
                    fx.Float32(1.0),
                    mt_idx * fx.Int32(2),
                    n,
                )
            else:
                g2_task(
                    arg_disp,
                    arg_a2,
                    arg_w2,
                    arg_a2_scale,
                    arg_w2_scale,
                    arg_disp,
                    arg_disp,
                    arg_disp,
                    arg_rowmap,
                    rows_cap,
                    n2,
                    f32_swiglu_limit,
                    fx.Float32(1.0),
                    fx.Float32(1.0),
                    mt_idx,
                    n,
                )

        if is_t0:
            comm_ops.store_i32_lds(bc_next, fx.Int32(SQ) + claim * fx.Int32(8) + band_x)
        _rawbar()
        u = _uniform(comm_ops.load_i32_lds(bc_next))
    # The last GEMM2 item's scatter: every wave retires its own
    # before the barrier that precedes the close.
    tdm_ops.tensor_wait(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    return n2_done, total_units


@ASTRewriter.transform
def close(kc, n2_done, total_units):
    """4. CLOSE: count this CTA's units; the last tells every peer."""

    addr_ctl, bid, gen, lane = kc.addr_ctl, kc.bid, kc.gen, kc.lane
    off_ctl, par, peer_va, rank = kc.off_ctl, kc.par, kc.peer_va, kc.rank
    wave = kc.wave

    def close_units(n_units):
        """Wave 0: count this CTA's closed units. The count completing
        ``total_units`` (every unit's scatter retired, SCOPE_SYS, before
        it was counted) tells every peer this rank's rows are in its
        comb_inp."""
        old = fx.Int32(0)
        if lane == fx.Int32(0):
            old = fx.Int32(
                comm_ops.atomic_add_agent(
                    addr_ctl + fx.Int64(CTL_CLOSE * 4) + fx.Int64(par) * 128,
                    n_units,
                )
            )
        old = _uniform(readlane(T.i32, arith.unwrap(old), 0))
        if (old + n_units == total_units) & (lane < fx.Int32(npes)):
            comm_ops.store_i32_global_system_monotonic(
                peer_va(lane, off_ctl) + fx.Int64(CLOSE_OFFSET + rank * FLAG_STRIDE),
                gen,
            )

    # CTA 0's counter reset (its stores retired above) is one unit.
    n2_done = n2_done + fx.Int32((bid == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)))
    if (wave == fx.Int32(0)) & (n2_done > fx.Int32(0)):
        close_units(n2_done)


@ASTRewriter.transform
def reduce_rows(kc, comb_base):
    """EP4: share one six-lane validity check over the chunks of a token.

    A work item is one of R waves on that token. R divides its ten 512-wide
    chunks. All K slots keep the original FP32 addition order and one final
    bf16 conversion. Invalid IDs use hardware zero-fill on a bounded resource.
    """

    R = 2
    lane, wave_gid, tok, ids = kc.lane, kc.wave_gid, kc.tok, kc.rsrc_ids
    stride = int(kc.comb_slot_stride)
    wide = kc.wide_combine
    if const_expr(not wide):
        comb_all = create_buffer_resource_from_addr(
            comb_base, num_records_bytes=kc.max_routes * stride
        )
    out = create_buffer_resource_from_addr(kc.addr_out)
    block = G * 4
    chunks = (H // RED_ELEMS) // R

    def one(t, ch, mask, comb, token_base):
        col = ch * fx.Int32(RED_ELEMS // 2) + lane * fx.Int32(4)
        base = token_base + col
        loads = []
        for k in range_constexpr(K):
            keep = (mask & fx.Int32(1 << k)) != fx.Int32(0)
            for j in range_constexpr(2):
                loads.append(
                    buffer_load(
                        comb,
                        base + fx.Int32(k * (stride // 4) + j * WAVE * 4),
                        vec_width=4,
                        dtype=T.i32,
                        mask=keep,
                        cache_modifier=SCOPE_SYS,
                    )
                )
        accum = [fx.full(8, 0.0, fx.Float32) for _ in range_constexpr(2)]
        for k in range_constexpr(K):
            for j in range_constexpr(2):
                v = fx.Vector(loads[k * 2 + j]).bitcast(fx.BFloat16).to(fx.Float32)
                accum[j] = accum[j] + v
        for j in range_constexpr(2):
            buffer_store(
                accum[j].to(fx.BFloat16).bitcast(fx.Int32),
                out,
                t * fx.Int32(H // 2) + col + fx.Int32(j * WAVE * 4),
            )

    for job in range(wave_gid, tok * fx.Int32(R), block):
        t = job // fx.Int32(R)
        first = job - t * fx.Int32(R)
        if const_expr(wide):
            # A masked lane addresses 0x7fffffff. For a combine allocation
            # >= 2 GiB use a bounded per-token resource on a 64-bit base.
            comb = create_buffer_resource_from_addr(
                comb_base + fx.Int64(t) * fx.Int64(K * stride),
                num_records_bytes=K * stride,
            )
            token_base = fx.Int32(0)
        else:
            comb = comb_all
            token_base = t * fx.Int32(K * stride // 4)
        use = lane < fx.Int32(K)
        idx = t * fx.Int32(K) + fx.Int32(use.select(lane, fx.Int32(0)))
        expert = fx.Int32(buffer_load(ids, idx, vec_width=1, dtype=T.i32))
        valid = fx.Int32(
            ballot(T.i32, use & (expert >= fx.Int32(0)) & (expert < fx.Int32(E)))
        )
        for chunk in range(chunks):
            one(t, first + chunk * fx.Int32(R), valid, comb, token_base)


@ASTRewriter.transform
def reduce(kc):
    """5. REDUCE: once every peer closed, sum each token's top-k slots."""

    bid, GATE_C = kc.bid, kc.combine_gate
    open_gates, poll_peer_flags = kc.open_gates, kc.poll_peer_flags
    wait_gate, wave = kc.wait_gate, kc.wave
    # CTA 0 alone polls the peers' comb_flag, then opens the gates.
    if (bid == fx.Int32(0)) & (wave == fx.Int32(0)):
        poll_peer_flags()
        open_gates(GATE_C)
    if wave == fx.Int32(0):
        wait_gate(GATE_C)
    _rawbar()

    reduce_rows(kc, kc.peer_va(kc.rank, kc.off_comb_inp))
