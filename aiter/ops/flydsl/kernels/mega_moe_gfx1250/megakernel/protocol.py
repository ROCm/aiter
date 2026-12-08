# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native STREAM control state, tile-ready waits, GEMM queues and final reduce."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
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
    GEN_MOD,
    SCOPE_DEV,
    SCOPE_SYS,
    _buffer_atomic_add_ret,
    _i32_lo,
    _now,
    _trap,
    _uniform,
)

#: HIP ``kAmaxFloor`` (csrc/include/quant_amax_floor.h): the staged wire quant
#: seeds every group's amax with it, so an all-zero group gets the same e8m0.
AMAX_FLOOR = 1e-10

#: Local control block (int32 words, zeroed once by the host). Each counter on
#: its own 4 KB page: every CTA hits the entry ticket at launch, and an atomic
#: queued behind those waits tens of us (S1F's CTL_PHEAD note).
CTL_ENTRY = 0  # u64 entry tickets: N_TICKET of them, TICKET_STRIDE words apart
N_TICKET = 64
TICKET_STRIDE = 16
CTL_PROD = 2048  # + 32 * parity: routes produced
CTL_CLOSE = 3072  # + 32 * parity: GEMM2 units closed (+1 for the counter reset)
CTL_QHEAD = 4096  # + 32 * parity: the GEMM work queue head
# Four N queues fit the unused QHEAD page, without more allocation.
CTL_G2Q = CTL_QHEAD + 64  # + 128 * parity + 32 * queue (dwords)
CTL_TALLY = 5248  # + 32 * parity: compact layout, tally CTAs done
#: compact STREAM: the producers' run-block claim head and the CTAs that
#: quantized their tokens into the local wire rows (+ 32 * parity each).
CTL_PHEAD = 5376
CTL_QDONE = 5504
#: compact STREAM, GEMM1 by XCC: a claim head per XCC (128 B apart), a
#: block of them per parity.
CTL_XQ = 5632
XQ_PAR = 256
#: Per m-tile: g1_cnt at word 0 and g1_ready at word 32, each on its own
#: 128 B line, so the ready polls do not queue the completion atomics.
CTL_G1 = 6144
G1_STRIDE = 64
G1_READY = 32
#: Words between two CTAs' gate words (one 128 B line each).
GATE_STRIDE = 32
#: Plan replicas: CTA c reads replica c % PLAN_REPS, so a line is read by
#: G / PLAN_REPS CTAs, not by all of them (32 readers on a line cost ~10 us).
#: A replica holds one 32-bit row count per expert.
PLAN_REPS = 128

#: Words between two experts' slot counters: each on its own 128 B line, so
#: the peers' atomics on different experts do not serialize on one line.
RUN_STRIDE = 32

#: Arena flags have one 256 B line per source, with room for one wave of ranks.
FLAG_STRIDE = 256
FLAG_SPAN = WAVE * FLAG_STRIDE

#: Compact layout: routes one tally CTA counts at most (its LDS route
#: table), the most tally CTAs, the words between two segments' global
#: counters, the send-table replicas, and the bits of a route slot's segment
#: field.
TALLY_MAXR = 2048
TALLY_MAX = 256
#: Routes a tally CTA aims to count: its loops wait out a global load per pass, so fewer routes per CTA end the tally
#: sooner; more CTAs put more base atomics on a hot segment's line.
TALLY_CHUNK = 128
SEG_STRIDE = 32
N_SREP = 16
SEG_BITS = 10


def compact_scratch_bytes(*, npes: int, experts_per_rank: int) -> int:
    """LDS compact's dispatch uses in the GEMM arena: CTA 0's X1 matrix,
    send table and receive counts, or a tally CTA's histogram, bases and
    route table, whichever is larger."""
    segs = segs_pad(npes=npes, experts_per_rank=experts_per_rank)
    # + STREAM's per-expert starts and its scan words.
    lead = (int(npes) + 1) * segs * 4 + 3 * epr_pad(experts_per_rank) * 4 + 64
    tally = 2 * segs * 4 + TALLY_MAXR * 4
    return max(lead, tally)


#: Seconds a wait on another CTA or rank spins before it traps. The ranks'
#: launches can be seconds apart (each rank JIT-compiles its own kernel before
#: its first one), so a peer's late arrival must not look like a hang.
TIMEOUT_S = 120.0
NOW_HZ = 100_000_000  # _now() ticks per second
#: s_sleep units between a GEMM2 item's g1_ready polls.
POLL_SLEEP = 32
#: CTA 0 is the only poller of the peers' flags; it can poll tightly.
LEAD_SLEEP = 1
#: A CTA polls only its own gate line, so a short sleep costs no one.
GATE_SLEEP = 32

#: Elements a reduce wave owns per item: 32 lanes x 16.
RED_ELEMS = WAVE * 16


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


def ctl_arena_bytes(*, npes: int, experts_per_rank: int) -> int:
    """Reserved control prefix, src_done, comb_flag and a line per source."""
    return src_off(experts_per_rank) + 2 * FLAG_SPAN + npes * FLAG_STRIDE


def epr_pad(experts_per_rank: int) -> int:
    """Experts rounded up to whole wave chunks, an even number of them past
    one (the plan packs two 16-bit counts per dword across chunk pairs)."""
    ch = (int(experts_per_rank) + WAVE - 1) // WAVE
    if ch > 1 and ch % 2:
        ch += 1
    return ch * WAVE


def src_off(experts_per_rank: int) -> int:
    """The peer flags start 64 KB past the slot counters: CTA 0 polls them
    while the peers' slot atomics land on the counters."""
    run_bytes = 2 * epr_pad(experts_per_rank) * RUN_STRIDE * 4
    return (run_bytes + (64 << 10) - 1) // (64 << 10) * (64 << 10)


def segs_pad(*, npes: int, experts_per_rank: int) -> int:
    """Compact layout: (destination, local expert) segments, padded to 128 so
    one wave covers a row of them with a b128 per lane."""
    return (int(npes) * int(experts_per_rank) + 127) // 128 * 128


def ctl_layout(
    *, experts_per_rank: int, mt_cap: int, workers: int, npes: int = 0, compact=False
):
    """Word offsets of the local control block: the per-m-tile GEMM1 lines,
    the plan replicas (per expert ``rows``, 16 or 32 bits each), one plan, one
    combine and one send gate line per CTA, and on the compact layout the
    segment counters and the send-table replicas. No line is read or
    polled by more than a few CTAs: hundreds of CTAs on one uncached line
    serialize at its DRAM bank."""
    pad = epr_pad(experts_per_rank)
    plan = CTL_G1 + int(mt_cap) * G1_STRIDE
    # A replica holds WAVE packed-count dwords per chunk pair (one pair at
    # least); the tagged replicas store each as a (counts, generation) i64.
    plan_slot = 2 * WAVE * max(1, pad // WAVE // 2)
    gate_p = plan + PLAN_REPS * plan_slot
    gate_c = gate_p + int(workers) * GATE_STRIDE
    gate_s = gate_c + int(workers) * GATE_STRIDE
    gate_r = gate_s + int(workers) * GATE_STRIDE
    end = gate_r + int(workers) * GATE_STRIDE
    lay = {
        "plan": plan,
        "plan_slot": plan_slot,
        "gate_p": gate_p,
        "gate_c": gate_c,
        "gate_s": gate_s,
        "gate_r": gate_r,
    }
    if compact:
        segs = segs_pad(npes=npes, experts_per_rank=experts_per_rank)
        lay["seg_cnt"] = end
        lay["srep"] = end + segs * SEG_STRIDE
        end = lay["srep"] + N_SREP * segs
    lay["words"] = end
    return lay


def ctl_words(**kw) -> int:
    """i32 words of the local control block."""
    return ctl_layout(**kw)["words"]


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


def _popc_i32(x):
    return fx.Int32(
        _llvm.call_intrinsic(
            T.i32, "llvm.ctpop.i32", [arith.unwrap(fx.Int32(x))], [], []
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


def device_fn(f):
    """Trace ``f`` the way @flyc.kernel traces the kernel body and the
    functions nested in it: its Python ``if`` / ``for`` / ``while`` on traced
    values become scf regions (const_expr ones stay Python)."""
    return ASTRewriter.transform(f)


@device_fn
def bind_base(kc):
    """kc.peer_va / spin_end / alive / spin_fail."""
    TIMEOUT_TICKS = kc.TIMEOUT_TICKS
    win_base, win_stride = kc.win_base, kc.win_stride

    def peer_va(pe, off):
        return win_base + fx.Int64(pe) * win_stride + fx.Int64(off)

    def spin_end():
        return _now() + fx.Int64(TIMEOUT_TICKS)

    def alive(t_end):
        return fx.Int32((_now() < t_end).select(fx.Int32(1), fx.Int32(0)))

    def spin_fail(site):
        _trap()

    kc.peer_va, kc.spin_end = peer_va, spin_end
    kc.alive, kc.spin_fail = alive, spin_fail


@device_fn
def start(kc):
    """Entry ticket -> (generation, parity, X1 tag); CTA 0 resets the next
    launch's counters."""
    COMPACT, EARLY = kc.COMPACT, kc.EARLY
    G, addr_ctl = kc.G, kc.addr_ctl
    bc, bid, is_t0, lane = kc.bc, kc.bid, kc.is_t0, kc.lane
    rsrc_ctl, wave = kc.rsrc_ctl, kc.wave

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
        # X1 tag: 16 bits, never 0, differs from the previous launch's.
        comm_ops.store_i32_lds(
            fx.Int64(bc + fx.Int32(16)),
            _i32_lo(l64 % fx.Int64(65535)) + fx.Int32(1),
        )
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    gen = _uniform(comm_ops.load_i32_lds(fx.Int64(bc)))
    par = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(4))))
    tag16 = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(16))))
    other = fx.Int32(1) - par
    # ---- CTA 0: reset the next launch's counters ----
    # The peers' slot atomics of the next launch land in
    # running[other] only after this rank's close, which counts this
    # reset as one unit once its stores have retired.
    if (bid == fx.Int32(0)) & (wave == fx.Int32(0)):
        # Lane 3 resets the tally (compact) or reserved (EARLY) count.
        if lane < fx.Int32(4 if (COMPACT or EARLY) else 3):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                fx.Int32(
                    (lane == fx.Int32(3)).select(
                        fx.Int32(CTL_TALLY),
                        fx.Int32(CTL_PROD) + lane * fx.Int32(CTL_CLOSE - CTL_PROD),
                    )
                )
                + other * fx.Int32(32),
                cache_modifier=SCOPE_DEV,
            )
        if lane < fx.Int32(kc.NXCC):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                fx.Int32(CTL_XQ) + other * fx.Int32(XQ_PAR) + lane * fx.Int32(32),
                cache_modifier=SCOPE_DEV,
            )
        if lane < fx.Int32(4):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                fx.Int32(CTL_G2Q) + other * fx.Int32(128) + lane * fx.Int32(32),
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
    return gen, par, tag16


@device_fn
def bind_protocol(kc):
    """kc.poll_peer_flags / open_gates / wait_gate and the plan's
    lead_plan_lds / lead_plan_replicas / follower_plan (after start)."""
    EPR, EPR_CH, G = kc.EPR, kc.EPR_CH, kc.G
    PLAN_SLOT, PLAN_W, REP_W = kc.PLAN_SLOT, kc.PLAN_W, kc.REP_W
    TM, alive, bc, bid, gen, lane = kc.TM, kc.alive, kc.bc, kc.bid, kc.gen, kc.lane
    lds_cnt, lds_end, npes = kc.lds_cnt, kc.lds_end, kc.npes
    rsrc_actl, rsrc_ctl, spin_end = kc.rsrc_actl, kc.rsrc_ctl, kc.spin_end
    spin_fail, wave = kc.spin_fail, kc.wave

    def poll_peer_flags(flag_off, site):
        src = fx.Int32((lane < fx.Int32(npes)).select(lane, fx.Int32(0)))
        flag_w = fx.Int32(flag_off // 4) + src * fx.Int32(FLAG_STRIDE // 4)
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
            spin_fail(site)

    def open_gates(gate_w, stride):
        """Wave 0 of CTA 0: once its earlier stores retired, open
        every CTA's gate."""
        rocdl.s_wait_storecnt(0)
        for c in range_constexpr(G // WAVE):
            buffer_store(
                gen,
                rsrc_ctl,
                fx.Int32(gate_w) + (lane + fx.Int32(c * WAVE)) * fx.Int32(stride),
                cache_modifier=SCOPE_DEV,
            )

    def wait_gate(gate_w, stride, site):
        rdy_w = fx.Int32(gate_w) + bid * fx.Int32(stride)
        cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
        t_end = spin_end()
        live = fx.Int32(1)
        while (cur != gen) & (live != fx.Int32(0)):
            fx.rocdl.s_sleep(GATE_SLEEP)
            cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
            live = alive(t_end)
        if cur != gen:
            spin_fail(site)

    def lead_plan_lds(cnts):
        """CTA 0, wave 0: its own LDS plan from the per-expert counts,
        and the counts for the replicas: compact's one per dword
        (dword e = cnt(e)), slots' packed two per dword (dword w =
        cnt(2w) | cnt(2w + 1) << 16, built by bpermute)."""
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
        for j2 in range_constexpr(REP_W):
            pk.append(
                fx.Int32(
                    comm_ops.load_i32_lds(
                        fx.Int64(lds_cnt + (lane + fx.Int32(j2 * WAVE)) * fx.Int32(4))
                    )
                )
            )
        for c in range_constexpr(PLAN_REPS // 4):
            slot_w = fx.Int32(PLAN_W) + (
                wave * fx.Int32(PLAN_REPS // 4) + fx.Int32(c)
            ) * fx.Int32(PLAN_SLOT)
            for j2 in range_constexpr(len(pk)):
                buffer_store(
                    pk[j2],
                    rsrc_ctl,
                    slot_w + fx.Int32(j2 * WAVE) + lane,
                    cache_modifier=SCOPE_DEV,
                )

    def follower_plan(gate_w, site):
        """Wave 0 of every other CTA: once its gate opens, its LDS plan
        from its replica."""
        slot_w = fx.Int32(PLAN_W) + (bid & fx.Int32(PLAN_REPS - 1)) * fx.Int32(
            PLAN_SLOT
        )
        wait_gate(gate_w, GATE_STRIDE, site)
        pkw = []
        for j2 in range_constexpr(REP_W):
            pkw.append(_load_i32_dev(rsrc_ctl, slot_w + fx.Int32(j2 * WAVE) + lane))
        # One count per dword: expert e = lane + 32 j is dword e.
        cnts = [
            fx.Int32(
                (lane + fx.Int32(j * WAVE) < fx.Int32(EPR)).select(pkw[j], fx.Int32(0))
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


@device_fn
def plan(kc):
    """2. PLAN: every CTA's LDS plan; returns the m-tile count."""
    COMPACT = kc.COMPACT
    GATE_P, GATE_S = kc.GATE_P, kc.GATE_S
    bc = kc.bc
    bid, follower_plan, wave = kc.bid, kc.follower_plan, kc.wave
    # ======================== 2. PLAN ========================
    # CTA 0 alone polls the peers' src_done (hundreds of CTAs polling
    # the same uncached lines starve every access queued behind them).
    # slots: it then lays out the plan, publishes it to the local
    # control block and opens each CTA's own gate line. compact laid
    # the plan out from X1 and published it with the send gates: the
    # gate opened here only tells GEMM1's A owners the rows landed.
    # STREAM has no rows-landed gate: GEMM items wait on their tiles' flags.
    if bid == fx.Int32(0):
        pass
    else:
        if wave == fx.Int32(0):
            follower_plan(GATE_S if COMPACT else GATE_P, 3)
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    n_mt = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(8))))
    return n_mt


@device_fn
def gemm_queue(kc, n_mt):
    """3./4. the GEMM1 then GEMM2 items; returns (this CTA's GEMM2 units,
    the rank's total units)."""
    COMPACT, DEFER_SC, EPR = kc.COMPACT, kc.DEFER_SC, kc.EPR
    SCATTER_ASYNC = kc.SCATTER_ASYNC
    EPR_CH, G, GATE_P, GATE_R, H = kc.EPR_CH, kc.G, kc.GATE_P, kc.GATE_R, kc.H
    MT_PER_E, N1, NT1, NT2 = kc.MT_PER_E, kc.N1, kc.NT1, kc.NT2
    POLL_SL, TM, addr_ctl = kc.POLL_SL, kc.TM, kc.addr_ctl
    alive, arg_a2, arg_a2_scale = kc.alive, kc.arg_a2, kc.arg_a2_scale
    arg_disp, arg_disp_scale, arg_rowmap = kc.arg_disp, kc.arg_disp_scale, kc.arg_rowmap
    arg_w1, arg_w1_scale, arg_w2 = kc.arg_w1, kc.arg_w1_scale, kc.arg_w2
    arg_w2_scale, bc, bid = kc.arg_w2_scale, kc.bc, kc.bid
    f32_swiglu_limit, g1_task, g2_task = kc.f32_swiglu_limit, kc.g1_task, kc.g2_task
    gen, i32_rows, is_t0, lane = kc.gen, kc.i32_rows, kc.is_t0, kc.lane
    lds_end, meta1_holder = kc.lds_end, kc.meta1_holder
    # STREAM packs each expert's last m-tile rows into its plan end.
    PSH = 8 if kc.STREAM else 0
    meta2_holder, par, ready1_holder = kc.meta2_holder, kc.par, kc.ready1_holder
    ready2_holder, rsrc_ctl, spin_end = kc.ready2_holder, kc.rsrc_ctl, kc.spin_end
    spin_fail, wait_gate = kc.spin_fail, kc.wait_gate
    STREAM, npes = kc.STREAM, kc.npes
    SUB, TILE_CAP = kc.SUB, kc.TILE_CAP
    peer_va, rank = kc.peer_va, kc.rank
    rsrc_flag = create_buffer_resource_from_addr(
        peer_va(rank, kc.FLAG_OFF), num_records_bytes=TILE_CAP * FLAG_STRIDE
    )
    rsrc_tsrc = create_buffer_resource_from_addr(
        kc.addr_tsrc, num_records_bytes=TILE_CAP * 4
    )
    # Lane (flag tile j of the m-tile, source s): j * npes + s.
    f_sub = lane // fx.Int32(npes)
    f_src = lane - f_sub * fx.Int32(npes)
    f_on = lane < fx.Int32(SUB * npes)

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
            spin_fail(7)

    def decode_mtile(i, queue_item=None, item_nt=1, item_group=1):
        """(expert, GEMM m-tile index, valid rows) of plan m-tile i: the
        expert is the number of inclusive m-tile ends <= i."""
        e_ = fx.Int32(0)
        for j in range_constexpr(EPR_CH):
            e_j = lane + fx.Int32(j * WAVE)
            end_j = fx.Int32(
                comm_ops.load_i32_lds(fx.Int64(lds_end + e_j * fx.Int32(4)))
            ) >> fx.Int32(PSH)
            e_ = e_ + _popc_i32(
                fx.Int32(ballot(T.i32, (e_j < fx.Int32(EPR)) & (end_j <= i)))
            )
        e_ = _uniform(e_)
        e_prev = fx.Int32((e_ > fx.Int32(0)).select(e_ - fx.Int32(1), e_))
        prev = fx.Int32(
            comm_ops.load_i32_lds(fx.Int64(lds_end + e_prev * fx.Int32(4)))
        ) >> fx.Int32(PSH)
        prev = _uniform(fx.Int32((e_ > fx.Int32(0)).select(prev, fx.Int32(0))))
        jt = i - prev
        pk = _uniform(
            fx.Int32(comm_ops.load_i32_lds(fx.Int64(lds_end + e_ * fx.Int32(4))))
        )
        if const_expr(queue_item is not None):
            # One existing inclusive-end scan selects the expert. The
            # linear queue interval of that expert has item_nt entries
            # per M tile; no empty expert can contain a legal item.
            assert STREAM and COMPACT and item_nt in (2, 7) and item_group == 32
            relative = queue_item - prev * fx.Int32(item_nt)
            block = relative // fx.Int32(item_group * item_nt)
            base = prev + block * fx.Int32(item_group)
            size = (pk >> fx.Int32(PSH)) - base
            size = fx.Int32(
                (size > fx.Int32(item_group)).select(fx.Int32(item_group), size)
            )
            remainder = relative - block * fx.Int32(item_group * item_nt)
            item_n = remainder // size
            i = base + remainder - item_n * size
        rows = fx.Int32(
            (i == (pk >> fx.Int32(PSH)) - fx.Int32(1)).select(
                (pk & fx.Int32(TM - 1)) + fx.Int32(1), fx.Int32(TM)
            )
        )
        # Compact: experts start on a tile, so plan m-tile i is GEMM
        # m-tile i; slots: expert e's tiles start at e * MT_PER_E.
        gidx = i if COMPACT else e_ * fx.Int32(MT_PER_E) + jt
        if const_expr(queue_item is not None):
            return e_, gidx, rows, item_n
        return e_, gidx, rows

    def set_meta1(meta, ready_fn=None):
        meta1_holder[0] = meta
        ready1_holder[0] = ready_fn

    def set_meta2(meta, ready_fn):
        meta2_holder[0] = meta
        ready2_holder[0] = ready_fn

    def set_queue2_tail(ready_fn):
        # Match the compile-time holder setters above. Do not carry
        # the host KCtx through the dynamic task branch.
        kc.g2_queue_tail_holder[0] = ready_fn

    n1 = fx.Int32(N1)
    n2 = fx.Int32(H)
    rows_cap = i32_rows

    total_units = n_mt * fx.Int32(NT2) + fx.Int32(1)

    # XCC-local GEMM1 queues feed four GEMM2 N queues over ready M tiles.
    bc_next = fx.Int64(bc + fx.Int32(12))
    # STREAM: both queues start at the shared-first experts' m-tiles, whose
    # rows the producers ship first (and never leave the rank).
    m_sh = _uniform(
        fx.Int32(
            comm_ops.load_i32_lds(fx.Int64(lds_end + fx.Int32((EPR - 1 - kc.SF) * 4)))
        )
        >> fx.Int32(PSH)
    )
    m_sh = fx.Int32((m_sh >= n_mt).select(fx.Int32(0), m_sh))

    def order_expert(w, NT, GM):
        # Rotate queue coordinates at the same shared-expert boundary as
        # rot(). Reorder only inside each nonempty expert's own interval.
        assert NT in (2, 7) and GM == 32
        physical = w + m_sh * fx.Int32(NT)
        bound = n_mt * fx.Int32(NT)
        physical = fx.Int32((physical >= bound).select(physical - bound, physical))
        seed_m = physical // fx.Int32(NT)
        return decode_mtile(seed_m, queue_item=physical, item_nt=NT, item_group=GM)

    XQ = bool(STREAM and kc.XQ)
    assert XQ and STREAM and COMPACT and TM == 128 and EPR == 65
    assert G == 512 and NT1 == 16 and NT2 == 28 and kc.GMX == kc.GM2 == 32
    assert kc.READY_MIX == 0 and DEFER_SC and not SCATTER_ASYNC
    ROLE_G2_PER_XCC = kc.ROLE_G2_PER_XCC
    ROLE_G1_HELP_G2 = kc.ROLE_G1_HELP_G2
    G2_BOOTSTRAP_G1 = kc.G2_BOOTSTRAP_G1
    assert XQ and ROLE_G2_PER_XCC == 32 and ROLE_G1_HELP_G2 == 1
    role_g2 = (
        (bid >> fx.Int32(3)) < fx.Int32(ROLE_G2_PER_XCC)
        if ROLE_G2_PER_XCC
        else fx.Boolean(False)
    )
    G2_NQUEUES = kc.G2_NQUEUES
    assert G2_NQUEUES == 4 and XQ and NT2 == 28 and G2_BOOTSTRAP_G1
    G2_QUEUE_JOIN_FUSED = kc.G2_QUEUE_JOIN_FUSED
    G2_ITEMS_PER_M = NT2 // G2_NQUEUES
    g2_queue = (bid & fx.Int32(7)) >> fx.Int32(1) if G2_NQUEUES == 4 else fx.Int32(0)
    q_head = fx.Int32(CTL_G2Q * 4) + par * fx.Int32(512) + g2_queue * fx.Int32(128)
    # GEMM1 by XCC: XCC x runs n-tiles x, x + NXCC, ... of every m-tile,
    # so the m-tiles of one expert read each W1 slice through one L2.
    # Workgroups go to the XCCs round-robin (workgroup b runs on XCC
    # (b + c) % 8, c fixed per launch), so b % 8 names a CTA's XCC
    # group. Each group claims its GEMM1 items from its own head, GMX
    # m-tiles a group, m fastest; past them, GEMM2 from the shared head.
    # A GEMM2 item may then wait on another group's unclaimed GEMM1
    # items, which that group's CTAs (resident, G % 64 == 0) claim
    # before any GEMM2 item of theirs.
    NXCC, GMX = kc.NXCC, kc.GMX
    NTX = NT1 // NXCC
    xcc = bid & fx.Int32(NXCC - 1)
    U1 = n_mt * fx.Int32(NTX)
    # Queue-local exit bound; close still counts all NT2 N slices.
    U = U1 + n_mt * fx.Int32(G2_ITEMS_PER_M)
    x_head = fx.Int32(CTL_XQ * 4) + par * fx.Int32(XQ_PAR * 4) + xcc * fx.Int32(128)

    def xq_next(c):
        """t0: a GEMM1 claim past the group's items takes a GEMM2 one."""
        nq = c
        if c >= U1:
            nq = U
            if role_g2 | fx.Boolean(bool(ROLE_G1_HELP_G2)):
                nq = U1 + _buffer_atomic_add_ret(rsrc_ctl, q_head, 1, SCOPE_DEV)
        return nq

    # Bootstrap roles claim at most one G1, then permanently G2.
    claim_g1 = (
        is_t0 if G2_BOOTSTRAP_G1 else (is_t0 & ~role_g2 if ROLE_G2_PER_XCC else is_t0)
    )
    c0 = _buffer_atomic_add_ret(
        rsrc_ctl, fx.Int32(claim_g1.select(x_head, fx.Int32(_OOB))), 1, SCOPE_DEV
    )
    if is_t0:
        comm_ops.store_i32_lds(bc_next, xq_next(c0))
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    u = _uniform(comm_ops.load_i32_lds(bc_next))
    n2_done = fx.Int32(0)
    while u < U:
        claim = _buffer_atomic_add_ret(
            rsrc_ctl,
            fx.Int32(
                is_t0.select(
                    (
                        fx.Int32(((u < U1) & ~role_g2).select(x_head, q_head))
                        if G2_BOOTSTRAP_G1
                        else (
                            fx.Int32((u < U1).select(x_head, q_head)) if XQ else q_head
                        )
                    ),
                    fx.Int32(_OOB),
                )
            ),
            1,
            SCOPE_DEV,
        )
        if u < U1:
            e_, mt_idx, rows, local_n = order_expert(u, NTX, GMX)
            i = mt_idx
            n = xcc + local_n * fx.Int32(NXCC)

            def a_ready1(i=i):
                # The m-tile's rows have landed: only A owners wait,
                # the W1 prologue streams meanwhile.
                wait_tiles(i)

            set_meta1((e_, rows), a_ready1)

            def a_ready1():
                # The rows of every rank have landed (CTA 0 saw
                # every src_done): only A owners wait, the W1
                # prologue streams meanwhile.
                wait_gate(GATE_P if COMPACT else GATE_R, GATE_STRIDE, 7)

            set_meta1((e_, rows), a_ready1)
            # G2 C lies outside its input arena but aliases G1 input.
            # Every wave retires its previous scatter before G1 writes
            # any LDS; G2-to-G2 keeps the existing deferred restage.
            tdm_ops.tensor_wait(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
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
            v = u - U1
            e_, mt_idx, rows, n = order_expert(v, G2_ITEMS_PER_M, kc.GM2)
            i = mt_idx
            n = g2_queue + n * fx.Int32(4)
            # GEMM2's epilogue loads its rows' rowmap pairs before
            # a_ready: every wave waits for the m-tile's flags first
            # (set long since, but by another CTA's GEMM1 item).
            # The narrow delayed-rowmap task instead acquires G1
            # ready and crosses its original input join first. G1
            # publication already includes dispatch rowmap readiness.
            # GEMM2's epilogue loads its rows' rowmap pairs before
            # a_ready, and compact / EARLY start the queue before
            # the peers' rows land: every wave waits for them
            # first. Once open, the gate costs one load per item.
            wait_gate(GATE_P if COMPACT else GATE_R, GATE_STRIDE, 7)

            def a_ready(i=i):
                rdy_w = fx.Int32(CTL_G1 + G1_READY) + i * fx.Int32(G1_STRIDE)
                cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
                t_end = spin_end()
                live = fx.Int32(1)
                # Stable s_sleep wrapper: shorten just the first failed G2
                # generation poll. Later polls retain the original backoff.
                first_poll = fx.Int32(1)
                while (cur != gen) & (live != fx.Int32(0)):
                    if first_poll != fx.Int32(0):
                        fx.rocdl.s_sleep(8)
                    else:
                        fx.rocdl.s_sleep(POLL_SL)
                    first_poll = fx.Int32(0)
                    cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
                    live = alive(t_end)
                if cur != gen:
                    spin_fail(4)

            def queue2_tail_ready(claim=claim):
                # G2 claims stay in the same queue forever. Publish its
                # existing successor before the body's closing WG join.
                if is_t0:
                    comm_ops.store_i32_lds(bc_next, U1 + claim)

            set_queue2_tail(queue2_tail_ready)
            set_meta2((e_, rows), a_ready)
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
        if (u < U1) | fx.Boolean(not G2_QUEUE_JOIN_FUSED):
            if is_t0:
                nxq = U1 + claim
                if u < U1:  # noqa: SIM102 - preserve DSL staging
                    if not role_g2:
                        nxq = xq_next(claim)
                comm_ops.store_i32_lds(bc_next, nxq)
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
        u = _uniform(comm_ops.load_i32_lds(bc_next))
    # The last GEMM2 item's scatter: every wave retires its own
    # before the barrier that precedes the close.
    tdm_ops.tensor_wait(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    return n2_done, total_units


@device_fn
def close(kc, n2_done, total_units):
    """4. CLOSE: count this CTA's units; the last tells every peer."""
    CF_OFF, addr_ctl, bid, gen, lane = kc.CF_OFF, kc.addr_ctl, kc.bid, kc.gen, kc.lane
    npes, off_ctl, par, peer_va, rank = kc.npes, kc.off_ctl, kc.par, kc.peer_va, kc.rank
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
                peer_va(lane, off_ctl) + fx.Int64(CF_OFF + rank * FLAG_STRIDE),
                gen,
            )

    # CTA 0's counter reset (its stores retired above) is one unit.
    n2_done = n2_done + fx.Int32((bid == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)))
    if (wave == fx.Int32(0)) & (n2_done > fx.Int32(0)):
        close_units(n2_done)


@device_fn
def reduce(kc):
    """5. REDUCE: once every peer closed, sum each token's top-k slots."""
    CF_OFF, G, GATE_C, H, K = kc.CF_OFF, kc.G, kc.GATE_C, kc.H, kc.K
    RED_CH, RED_UN, addr_out, bid = kc.RED_CH, kc.RED_UN, kc.addr_out, kc.bid
    RED_B64 = kc.RED_B64
    comb_slot_stride, lane, off_comb_inp = kc.comb_slot_stride, kc.lane, kc.off_comb_inp
    open_gates, peer_va, poll_peer_flags = kc.open_gates, kc.peer_va, kc.poll_peer_flags
    rank, rsrc_ids, tok = kc.rank, kc.rsrc_ids, kc.tok
    wait_gate, wave, wave_gid = kc.wait_gate, kc.wave, kc.wave_gid
    rsrc_index = rsrc_ids
    assert not RED_B64 and kc.STREAM and H == 7168 and K == 9
    # Reuse the reducer's existing scalar buffer-load contract for
    # inv. Typed generic copies need not preserve scalar dispatch.
    rsrc_index = create_buffer_resource_from_addr(
        kc.addr_route + fx.Int64(kc.ST_LAY["inv"]),
        num_records_bytes=kc.ST_LAY["inverse_rows"] * 4,
    )
    # ======================== 5. REDUCE ========================
    # CTA 0 alone polls the peers' comb_flag, then opens the gates.
    if (bid == fx.Int32(0)) & (wave == fx.Int32(0)):
        poll_peer_flags(CF_OFF, 5)
        open_gates(GATE_C, GATE_STRIDE)
    if wave == fx.Int32(0):
        wait_gate(GATE_C, GATE_STRIDE, 6)
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    # RED_B64: each token's top-k slots get their own resource from its 64-bit
    # base (past ~14.6 k tokens x top-9 the region outgrows i32 offsets);
    # otherwise one resource and i32 offsets.
    comb_base = peer_va(rank, off_comb_inp)
    rsrc_comb_all = create_buffer_resource_from_addr(comb_base)
    rsrc_out = create_buffer_resource_from_addr(addr_out)
    if RED_CH % RED_UN or RED_UN != 2:
        raise ValueError("row-paired reduce requires two complete chunks")
    n_work = tok * fx.Int32(RED_CH // RED_UN)
    work_stride = G * 4
    for w in range(wave_gid, n_work, work_stride):
        # Pair adjacent chunks to reuse one token's IDs, without a tail load.
        row_t = w // fx.Int32(RED_CH // RED_UN)
        row_ch = (w - row_t * fx.Int32(RED_CH // RED_UN)) * fx.Int32(RED_UN)
        row_gids = []
        for rk in range_constexpr(K):
            row_gids.append(
                fx.Int32(
                    buffer_load(
                        rsrc_index,
                        row_t * fx.Int32(K) + fx.Int32(rk),
                        vec_width=1,
                        dtype=T.i32,
                        is_scalar=True,
                    )
                )
            )
        # Every item's loads first, then each item's sum in k order (the
        # staged reduce's arithmetic). An item past the end reloads the
        # first one and skips its store.
        items = []
        for u in range_constexpr(RED_UN):
            t = row_t
            ch = row_ch + fx.Int32(u)
            in_u = fx.Boolean(True)
            rsrc_comb = rsrc_comb_all
            vals = []
            for k in range_constexpr(K):
                gid = row_gids[k]
                valid = (gid >= fx.Int32(0)) & (gid < tok * fx.Int32(K))
                # Invalid inv=-1 still reads an allocated row before
                # the unchanged numeric mask zeros its contribution.
                slot_b = fx.Int32(valid.select(gid, fx.Int32(0))) * fx.Int32(
                    comb_slot_stride
                )
                for j in range_constexpr(2):
                    raw = buffer_load(
                        rsrc_comb,
                        (slot_b + ch * fx.Int32(RED_ELEMS * 2) + lane * fx.Int32(16))
                        // fx.Int32(4)
                        + fx.Int32(WAVE * 4 * j),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=SCOPE_SYS,
                    )
                    vals.append((valid, raw))
            items.append((t, ch, in_u, vals))
        for u in range_constexpr(RED_UN):
            t, ch, in_u, vals = items[u]
            accs = [fx.full(8, 0.0, fx.Float32) for _ in range_constexpr(2)]
            for k in range_constexpr(K):
                for j in range_constexpr(2):
                    valid, raw = vals[2 * k + j]
                    v = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
                    v = valid.select(v, fx.full(8, 0.0, fx.Float32))
                    accs[j] = accs[j] + v
            o_dw = (
                t * fx.Int32(H) + ch * fx.Int32(RED_ELEMS) + lane * fx.Int32(8)
            ) // fx.Int32(2)
            if in_u:
                for j in range_constexpr(2):
                    buffer_store(
                        accs[j].to(fx.BFloat16).bitcast(fx.Int32),
                        rsrc_out,
                        o_dw + fx.Int32(WAVE * 4 * j),
                    )
