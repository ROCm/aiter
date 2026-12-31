# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The protocol both layouts share: the control block, the entry ticket, the
waits and gates, the plan, the GEMM queue, the close and the reduce (phases
2. to 5. of the package docstring)."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr, range_constexpr, rocdl, tdm_ops
from flydsl.expr.rocdl import ballot, ds_bpermute, readlane
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.iod.device import launch_rotation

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
    _rawbar,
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
# Shared task claim heads belong to the common launch protocol. A routed-only
# launch also advances parity, so it must reset the next launch's heads.
CTL_SH_HEAD = CTL_ENTRY + N_TICKET * TICKET_STRIDE
SH_NXCC = 8
SH_HEAD_STRIDE = 32  # one 128-byte line per (XCC, parity)
CTL_PROD = 2048  # + 32 * parity: routes produced
assert CTL_SH_HEAD + SH_NXCC * 2 * SH_HEAD_STRIDE <= CTL_PROD
CTL_CLOSE = 3072  # + 32 * parity: GEMM2 units closed (+1 for the counter reset)
CTL_QHEAD = 4096  # + 32 * parity: the GEMM work queue head
CTL_ERR = 5120  # routes dropped for a full expert slot (never expected)
CTL_FAIL = 5121  # + wait site: AITER_DMK_NOTRAP's timed-out waits (debug)
CTL_TALLY = 5248  # + 32 * parity: compact layout, tally CTAs done
#: compact STREAM: the producers' run-block claim head and the CTAs that
#: quantized their tokens into the local wire rows (+ 32 * parity each).
CTL_PHEAD = 5376
CTL_QDONE = 5504
#: compact STREAM, GEMM1 by XCC: a claim head per XCC (128 B apart), a
#: block of them per parity.
CTL_XQ = 5632
XQ_PAR = 256
#: IOD-placed weights (LOC): domain 1's GEMM2 head, past domain 0's
#: (CTL_QHEAD), + 32 * parity.
CTL_QHEAD1 = CTL_QHEAD + 512
# EP4: parity-separated producer votes in the gap before CTL_ERR.
CTL_SENT = 4736
# Replicated system-scope tags in the 64 KiB gap before src_off(96):
# [0,32768) holds the two slots counter planes, or compact's X1.
SENT_OFFSET = 32768
PEER_OFFSET = 49152
PEER_LINES = 64
#: Per m-tile: g1_cnt at word 0 and g1_ready at word 32, each on its own
#: 128 B line, so the ready polls do not queue the completion atomics.
CTL_G1 = 6144
G1_STRIDE = 64
G1_READY = 32
#: Words between two CTAs' gate words (one 128 B line each).
GATE_STRIDE = 32
#: Plan replicas: CTA c reads replica c % PLAN_REPS, so a line is read by
#: G / PLAN_REPS CTAs, not by all of them (32 readers on a line cost ~10 us).
#: A replica is the experts' row counts: 16 bits each for slots, whose slots
#: cap an expert at 65535 rows; 32 for compact, whose experts may receive more.
PLAN_REPS = 128

#: Words between two experts' slot counters: each on its own 128 B line, so
#: the peers' atomics on different experts do not serialize on one line.
RUN_STRIDE = 32

#: Arena control region (``slots_ctl``), bytes. ``running[2][EPR_PAD]`` takes the
#: peers' slot atomics; ``src_done`` / ``comb_flag`` one 256 B line per source,
#: each array room for the most ranks the kernels admit (one wave of them).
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
#: LDS compact's dispatch may take out of the GEMM arena on the host's
#: admission check (the kernel checks against the arena it actually builds;
#: compact's default GEMM arena is ~70 KB).
COMPACT_SCRATCH_MAX = 48 << 10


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
#: The same under AITER_DMK_NOTRAP, which counts a timed-out wait and goes on:
#: a hung protocol then shows up within seconds.
NOTRAP_TIMEOUT_S = 10.0
NOW_HZ = 100_000_000  # _now() ticks per second
CYCLES_PER_TICK = 24  # of the shader clock, near its top speed
#: s_sleep units between a GEMM2 item's g1_ready polls.
POLL_SLEEP = 32
#: CTA 0 is the only poller of the peers' flags; it can poll tightly.
LEAD_SLEEP = 1
#: A CTA polls only its own gate line, so a short sleep costs no one.
GATE_SLEEP = 32

#: slots' W1 prefetch: the fewest tokens of a step that runs it, and the 16 B
#: loads each lane keeps in flight.
PREF_MIN_TOK = 32
PREF_DEPTH = 8

#: Elements a reduce wave owns per item: 32 lanes x 16.
RED_ELEMS = WAVE * 16


def ctl_arena_bytes(*, npes: int, experts_per_rank: int) -> int:
    """Bytes of the arena's ``slots_ctl`` region: slot counters, then src_done
    and comb_flag (``FLAG_SPAN`` apart), then reserved (one line per source)."""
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


def shared_head_word(xcc, parity):
    return fx.Int32(CTL_SH_HEAD) + (xcc * fx.Int32(2) + parity) * fx.Int32(
        SH_HEAD_STRIDE
    )


def _vote_word(base, index):
    """One local line per wave lane; word 0 is QDONE, word 1 is CLOSE."""
    return fx.Int32(base) + (index & fx.Int32(WAVE - 1)) * fx.Int32(GATE_STRIDE)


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


def _route_id(kc, r):
    """The expert of this rank's route ``r``, for the reduce."""
    if kc.ROUTER:
        # Another CTA stored it in this launch (router.select).
        return _uniform(
            fx.Int32(
                buffer_load(
                    kc.rsrc_ids,
                    r,
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=SCOPE_DEV,
                )
            )
        )
    return fx.Int32(
        buffer_load(kc.rsrc_ids, r, vec_width=1, dtype=T.i32, is_scalar=True)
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
    NOTRAP, TIMEOUT_TICKS, addr_ctl = kc.NOTRAP, kc.TIMEOUT_TICKS, kc.addr_ctl
    lane, win_base, win_stride = kc.lane, kc.win_base, kc.win_stride

    def peer_va(pe, off):
        return win_base + fx.Int64(pe) * win_stride + fx.Int64(off)

    # _now() is a message to a unit the whole device shares. With hundreds of
    # CTAs polling at once those messages queue up and hold back other CTAs.
    # With M3.1 decode's short sleeps CTA 0 could wait for its own reading, just
    # before it opens the rows gate, until every wave polling that gate timed
    # out. Time these kernels' waits by the wave's own cycles.
    own_clock = kc.PARITY_ROWS or kc.M31_DECODE

    def clock():
        if const_expr(own_clock):
            return fx.Int64(
                _llvm.call_intrinsic(T.i64, "llvm.readcyclecounter", [], [], [])
            )
        return _now()

    def spin_end():
        return clock() + fx.Int64(TIMEOUT_TICKS * (CYCLES_PER_TICK if own_clock else 1))

    def alive(t_end):
        return fx.Int32((clock() < t_end).select(fx.Int32(1), fx.Int32(0)))

    def spin_fail(site):
        if const_expr(NOTRAP):
            if lane == fx.Int32(0):
                comm_ops.atomic_add_agent(
                    addr_ctl + fx.Int64((CTL_FAIL + site) * 4), fx.Int32(1)
                )
        else:
            _trap()

    kc.peer_va, kc.spin_end = peer_va, spin_end
    kc.alive, kc.spin_fail = alive, spin_fail


@device_fn
def start(kc):
    """Entry ticket -> (generation, parity, X1 tag); CTA 0 resets the next
    launch's counters."""
    COMPACT, EARLY, EPR_CH, EPR_PAD = kc.COMPACT, kc.EARLY, kc.EPR_CH, kc.EPR_PAD
    G, STREAM, addr_ctl = kc.G, kc.STREAM, kc.addr_ctl
    bc, bid, is_t0, lane, rsrc_actl = kc.bc, kc.bid, kc.is_t0, kc.lane, kc.rsrc_actl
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
        # EP4 uses the top bit for a placement veto. Keep the same tag
        # modulus even across layers with different placements/shared FFNs.
        # The nonzero tag always differs from the previous launch's.
        comm_ops.store_i32_lds(
            fx.Int64(bc + fx.Int32(16)),
            _i32_lo(l64 % fx.Int64(32767 if kc.EP4_RING else 65535)) + fx.Int32(1),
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
        if const_expr(not COMPACT):
            for j in range_constexpr(EPR_CH):
                buffer_store(
                    fx.Int32(0),
                    rsrc_actl,
                    (other * fx.Int32(EPR_PAD) + lane + fx.Int32(j * WAVE))
                    * fx.Int32(RUN_STRIDE),
                    cache_modifier=SCOPE_SYS,
                )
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
        if lane < fx.Int32(SH_NXCC):
            buffer_store(
                fx.Int32(0),
                rsrc_ctl,
                shared_head_word(lane, other),
                cache_modifier=SCOPE_DEV,
            )
        # A placed M3.1 STREAM layer may use the plain queue just before
        # an unplaced layer uses XCC queues on this control block.
        reset_xq = STREAM and (kc.XQ or kc.EP4_RING or kc.M31_PREFILL)
        if const_expr(reset_xq):  # noqa: SIM102 - preserve DSL staging
            if lane < fx.Int32(kc.NXCC):
                buffer_store(
                    fx.Int32(0),
                    rsrc_ctl,
                    fx.Int32(CTL_XQ) + other * fx.Int32(XQ_PAR) + lane * fx.Int32(32),
                    cache_modifier=SCOPE_DEV,
                )
        # Slots and STREAM share a control block across placed and plain
        # layers of one variant. Even a plain layer must clear the next
        # parity's second head, including the slots tail above decode.
        if const_expr(STREAM or not COMPACT):  # noqa: SIM102 - preserve DSL staging
            if lane == fx.Int32(0):
                buffer_store(
                    fx.Int32(0),
                    rsrc_ctl,
                    fx.Int32(CTL_QHEAD1) + other * fx.Int32(32),
                    cache_modifier=SCOPE_DEV,
                )
        if const_expr(STREAM):
            if const_expr(kc.EP4_RING):  # noqa: SIM102 - preserve DSL staging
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
    return gen, par, tag16


@device_fn
def bind_protocol(kc):
    """kc.poll_peer_flags / open_gates / wait_gate and the plan's
    lead_plan_lds / lead_plan_replicas / follower_plan (after start)."""
    COMPACT, EPR, EPR_CH, G = kc.COMPACT, kc.EPR, kc.EPR_CH, kc.G
    PLAN_SLOT, PLAN_TAG, PLAN_W, REP_W = kc.PLAN_SLOT, kc.PLAN_TAG, kc.PLAN_W, kc.REP_W
    GATE_SL = kc.GATE_SL
    TM, alive, bc, bid, gen, lane = kc.TM, kc.alive, kc.bc, kc.bid, kc.gen, kc.lane
    lds_cnt, lds_end, lds_rows, npes = kc.lds_cnt, kc.lds_end, kc.lds_rows, kc.npes
    PACK = kc.STREAM
    PLAN_EPR, SPLIT, SHORT = kc.PLAN_EPR, kc.SPLIT, kc.SHORT
    # Above 65535 possible rows per expert retain full 32-bit counts.
    N_REPS = 64 if SHORT else PLAN_REPS
    rsrc_actl, rsrc_ctl, spin_end = kc.rsrc_actl, kc.rsrc_ctl, kc.spin_end
    spin_fail, wave = kc.spin_fail, kc.wave

    def poll_peer_flags(flag_off, site):
        src = fx.Int32((lane < fx.Int32(npes)).select(lane, fx.Int32(0)))
        flag_w = fx.Int32(flag_off // 4) + src * fx.Int32(FLAG_STRIDE // 4)
        ahead = gen
        if const_expr(kc.PARITY_ROWS):
            # A peer that needs nothing more of this rank's launch may
            # already be in the next one.
            ahead = gen % fx.Int32(GEN_MOD) + fx.Int32(1)

        def pending():
            cur = _load_i32_sys(rsrc_actl, flag_w)
            late = (lane < fx.Int32(npes)) & (cur != gen) & (cur != ahead)
            return fx.Int32(ballot(T.i32, late))

        bad = pending()
        t_end = spin_end()
        live = fx.Int32(1)
        while (bad != fx.Int32(0)) & (live != fx.Int32(0)):
            fx.rocdl.s_sleep(LEAD_SLEEP)
            bad = pending()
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
            fx.rocdl.s_sleep(GATE_SL)
            cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
            live = alive(t_end)
        if cur != gen:
            spin_fail(site)

    def lead_plan_lds(cnts):
        """CTA 0's planning wave: its own LDS plan from the per-expert counts,
        and the counts for the replicas: compact's one per dword
        (dword e = cnt(e)), slots' packed two per dword (dword w =
        cnt(2w) | cnt(2w + 1) << 16, built by bpermute)."""
        plan_from_counts(cnts)
        if const_expr(COMPACT):
            for j in range_constexpr(EPR_CH):
                comm_ops.store_i32_lds(
                    fx.Int64(lds_cnt + (lane + fx.Int32(j * WAVE)) * fx.Int32(4)),
                    cnts[j],
                )
            return
        for j2 in range_constexpr(EPR_CH // 2 if EPR_CH > 1 else 1):
            w_ = lane + fx.Int32(j2 * WAVE)
            lo_e = w_ * fx.Int32(2)
            hi_e = lo_e + fx.Int32(1)
            lo = fx.Int32(0)
            hi = fx.Int32(0)
            for j in range_constexpr(EPR_CH):
                src_lo = (lo_e - fx.Int32(j * WAVE)) & fx.Int32(WAVE - 1)
                src_hi = (hi_e - fx.Int32(j * WAVE)) & fx.Int32(WAVE - 1)
                v_lo = fx.Int32(ds_bpermute(T.i32, src_lo * fx.Int32(4), cnts[j]))
                v_hi = fx.Int32(ds_bpermute(T.i32, src_hi * fx.Int32(4), cnts[j]))
                in_lo = (lo_e >= fx.Int32(j * WAVE)) & (lo_e < fx.Int32((j + 1) * WAVE))
                in_hi = (hi_e >= fx.Int32(j * WAVE)) & (hi_e < fx.Int32((j + 1) * WAVE))
                lo = fx.Int32(in_lo.select(v_lo, lo))
                hi = fx.Int32(in_hi.select(v_hi, hi))
            comm_ops.store_i32_lds(
                fx.Int64(lds_cnt + w_ * fx.Int32(4)),
                lo | (hi << fx.Int32(16)),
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
        if const_expr(SHORT):
            # Each lane already owns the two counts it packs. Keep the
            # original replica stride and release gate; only halve the data.
            pk = [pk[0] | (pk[1] << fx.Int32(16)), pk[2] | (pk[3] << fx.Int32(16))]
        for c in range_constexpr(N_REPS // 4):
            slot_w = fx.Int32(PLAN_W) + (
                wave * fx.Int32(N_REPS // 4) + fx.Int32(c)
            ) * fx.Int32(PLAN_SLOT)
            for j2 in range_constexpr(len(pk)):
                if const_expr(PLAN_TAG):
                    buffer_store(
                        fx.Vector.from_elements([pk[j2], gen], dtype=fx.Int32),
                        rsrc_ctl,
                        slot_w + (fx.Int32(j2 * WAVE) + lane) * fx.Int32(2),
                        cache_modifier=SCOPE_DEV,
                    )
                else:
                    buffer_store(
                        pk[j2],
                        rsrc_ctl,
                        slot_w + fx.Int32(j2 * WAVE) + lane,
                        cache_modifier=SCOPE_DEV,
                    )

    def load_tagged_replica(slot_w):
        """PLAN_TAG: (packed counts, all tags == gen) of one replica."""
        pkw, ok = [], fx.Int32(1)
        for j2 in range_constexpr(EPR_CH // 2 if EPR_CH > 1 else 1):
            vv = fx.Vector(
                buffer_load(
                    rsrc_ctl,
                    slot_w + (fx.Int32(j2 * WAVE) + lane) * fx.Int32(2),
                    vec_width=2,
                    dtype=T.i32,
                    cache_modifier=SCOPE_DEV | (1 << 31),
                )
            )
            pkw.append(fx.Int32(vv[0]))
            ok = ok & fx.Int32(
                (fx.Int32(vv[1]) == gen).select(fx.Int32(1), fx.Int32(0))
            )
        return pkw, ok

    def follower_plan(gate_w, site):
        """Wave 0 of every other CTA: once its gate opens, its LDS plan
        from its replica."""
        slot_w = fx.Int32(PLAN_W) + (bid & fx.Int32(N_REPS - 1)) * fx.Int32(PLAN_SLOT)
        if const_expr(PLAN_TAG):
            _, ok = load_tagged_replica(slot_w)
            bad = fx.Int32(ballot(T.i32, ok == fx.Int32(0)))
            t_end = spin_end()
            live = fx.Int32(1)
            while (bad != fx.Int32(0)) & (live != fx.Int32(0)):
                fx.rocdl.s_sleep(GATE_SL)
                _, ok = load_tagged_replica(slot_w)
                bad = fx.Int32(ballot(T.i32, ok == fx.Int32(0)))
                live = alive(t_end)
            if bad != fx.Int32(0):
                spin_fail(site)
            pkw, _ = load_tagged_replica(slot_w)
        else:
            wait_gate(gate_w, GATE_STRIDE, site)
            pkw = []
            for j2 in range_constexpr(2 if SHORT else REP_W):
                raw = _load_i32_dev(rsrc_ctl, slot_w + fx.Int32(j2 * WAVE) + lane)
                if const_expr(SHORT):
                    pkw.append(raw & fx.Int32(65535))
                    pkw.append((raw >> fx.Int32(16)) & fx.Int32(65535))
                else:
                    pkw.append(raw)
        if const_expr(COMPACT):
            # After unpacking, expert e = lane + 32 j is entry e.
            if const_expr(SPLIT):
                cmd_e = EPR + 1
                if lane == fx.Int32(cmd_e % WAVE):
                    # Word EPR+1 follows the native counts and the shard.
                    comm_ops.store_i32_lds(
                        fx.Int64(bc + fx.Int32(24)), pkw[cmd_e // WAVE]
                    )
            cnts = [
                fx.Int32(
                    (lane + fx.Int32(j * WAVE) < fx.Int32(PLAN_EPR)).select(
                        pkw[j], fx.Int32(0)
                    )
                )
                for j in range_constexpr(EPR_CH)
            ]
            plan_from_counts(cnts)
            return
        # Unpack: expert e = lane + 32 j sits in dword e / 2.
        cnts = []
        for j in range_constexpr(EPR_CH):
            e_ = lane + fx.Int32(j * WAVE)
            w_ = e_ >> fx.Int32(1)
            j2 = j // 2
            src = (w_ - fx.Int32(j2 * WAVE)) & fx.Int32(WAVE - 1)
            d_ = fx.Int32(ds_bpermute(T.i32, src * fx.Int32(4), pkw[j2]))
            c_ = fx.Int32(
                ((e_ & fx.Int32(1)) == fx.Int32(0)).select(
                    d_ & fx.Int32(0xFFFF),
                    (d_ >> fx.Int32(16)) & fx.Int32(0xFFFF),
                )
            )
            cnts.append(fx.Int32((e_ < fx.Int32(EPR)).select(c_, fx.Int32(0))))
        plan_from_counts(cnts)

    def plan_from_counts(cnts):
        """One wave: lay the m-tiles out from the per-expert row counts
        (lane l, chunk j: expert l + 32 j) into the LDS plan."""
        carry = fx.Int32(0)
        for j in range_constexpr(EPR_CH):
            e_ = lane + fx.Int32(j * WAVE)
            c_ = cnts[j]
            mt = (c_ + fx.Int32(TM - 1)) // fx.Int32(TM)
            incl = _wave32_inclusive_scan_i32(mt, lane) + carry
            if const_expr(PACK):
                # end << 8 | (rows of the last m-tile - 1).
                comm_ops.store_i32_lds(
                    fx.Int64(lds_end + e_ * fx.Int32(4)),
                    (incl << fx.Int32(8)) | ((c_ - fx.Int32(1)) & fx.Int32(TM - 1)),
                )
            else:
                comm_ops.store_i32_lds(fx.Int64(lds_end + e_ * fx.Int32(4)), incl)
                comm_ops.store_i32_lds(fx.Int64(lds_rows + e_ * fx.Int32(4)), c_)
            carry = _uniform(readlane(T.i32, arith.unwrap(incl), WAVE - 1))
        if lane == fx.Int32(0):
            comm_ops.store_i32_lds(fx.Int64(bc + fx.Int32(8)), carry)

    kc.poll_peer_flags, kc.open_gates = poll_peer_flags, open_gates
    kc.wait_gate, kc.follower_plan = wait_gate, follower_plan
    kc.lead_plan_lds, kc.lead_plan_replicas = lead_plan_lds, lead_plan_replicas


@device_fn
def publish_produced(kc, n_mine, n_routes):
    """Once every route of this rank is in place, tell every destination
    (``src_done``)."""
    SRC_OFF, addr_ctl, bid, gen, lane = kc.SRC_OFF, kc.addr_ctl, kc.bid, kc.gen, kc.lane
    npes, off_ctl, par, peer_va, rank = kc.npes, kc.off_ctl, kc.par, kc.peer_va, kc.rank
    wave = kc.wave
    # Publish once this rank's last token has every route in place:
    # the stores above retire (SCOPE_SYS) before the count, and the
    # wave completing the count stores gen into every destination.
    rocdl.s_wait_storecnt(0)
    done_before = fx.Int32(0)
    if (n_mine > fx.Int32(0)) & (lane == fx.Int32(0)):
        done_before = fx.Int32(
            comm_ops.atomic_add_agent(
                addr_ctl + fx.Int64(CTL_PROD * 4) + fx.Int64(par) * 128, n_mine
            )
        )
    done_before = _uniform(readlane(T.i32, arith.unwrap(done_before), 0))
    last = (n_mine > fx.Int32(0)) & (done_before + n_mine == n_routes)
    last = last | (
        (n_routes == fx.Int32(0)) & (bid == fx.Int32(0)) & (wave == fx.Int32(0))
    )
    if last & (lane < fx.Int32(npes)):
        comm_ops.store_i32_global_system_monotonic(
            peer_va(lane, off_ctl) + fx.Int64(SRC_OFF + rank * FLAG_STRIDE),
            gen,
        )


@device_fn
def plan(kc):
    """2. PLAN: every CTA's LDS plan; returns the m-tile count."""
    CAP, COMPACT, EARLY, EPR, EPR_CH = kc.CAP, kc.COMPACT, kc.EARLY, kc.EPR, kc.EPR_CH
    EPR_PAD, GATE_P, GATE_R, GATE_S = kc.EPR_PAD, kc.GATE_P, kc.GATE_R, kc.GATE_S
    PLAN_TAG, RS_OFF, SRC_OFF, STREAM = kc.PLAN_TAG, kc.RS_OFF, kc.SRC_OFF, kc.STREAM
    bc = kc.bc
    bid, follower_plan, lane = kc.bid, kc.follower_plan, kc.lane
    lead_plan_lds, lead_plan_replicas = kc.lead_plan_lds, kc.lead_plan_replicas
    open_gates, par, poll_peer_flags = kc.open_gates, kc.par, kc.poll_peer_flags
    rsrc_actl, wave = kc.rsrc_actl, kc.wave
    # ======================== 2. PLAN ========================
    # CTA 0 alone polls the peers' src_done (hundreds of CTAs polling
    # the same uncached lines starve every access queued behind them).
    # slots: it then lays out the plan, publishes it to the local
    # control block and opens each CTA's own gate line. compact laid
    # the plan out from X1 and published it with the send gates: the
    # gate opened here only tells GEMM1's A owners the rows landed.
    # STREAM has no rows-landed gate: GEMM items wait on their tiles' flags.
    if bid == fx.Int32(0):
        if const_expr(COMPACT):
            if const_expr(not STREAM):  # noqa: SIM102 - preserve DSL staging
                if wave == fx.Int32(0):
                    poll_peer_flags(SRC_OFF, 2)
                    open_gates(GATE_P, GATE_STRIDE)
        else:
            if wave == fx.Int32(0):
                # EARLY: the counters are final once every source
                # reserved; the rows-landed gate opens further down.
                poll_peer_flags(RS_OFF if EARLY else SRC_OFF, 2)
                cnts = []
                for j in range_constexpr(EPR_CH):
                    e_ = lane + fx.Int32(j * WAVE)
                    c_ = _load_i32_sys(
                        rsrc_actl,
                        (par * fx.Int32(EPR_PAD) + e_) * fx.Int32(RUN_STRIDE),
                        volatile=False,
                    )
                    c_ = fx.Int32((c_ > fx.Int32(CAP)).select(fx.Int32(CAP), c_))
                    c_ = fx.Int32((e_ < fx.Int32(EPR)).select(c_, fx.Int32(0)))
                    cnts.append(c_)
                lead_plan_lds(cnts)
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            # Every wave of CTA 0 writes a quarter of the replicas; wave
            # 0 then opens the gates (tagged replicas need none).
            lead_plan_replicas()
            if const_expr(not PLAN_TAG):
                rocdl.s_wait_storecnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            if const_expr(not PLAN_TAG):  # noqa: SIM102 - preserve DSL staging
                if wave == fx.Int32(0):
                    open_gates(GATE_P, GATE_STRIDE)
            if const_expr(EARLY):  # noqa: SIM102 - preserve DSL staging
                if wave == fx.Int32(0):
                    poll_peer_flags(SRC_OFF, 2)
                    open_gates(GATE_R, GATE_STRIDE)
    else:
        if wave == fx.Int32(0):
            follower_plan(GATE_S if COMPACT else GATE_P, 3)
    rocdl.s_wait_dscnt(0)
    rocdl.s_barrier_signal(-1)
    rocdl.s_barrier_wait(-1)
    n_mt = _uniform(comm_ops.load_i32_lds(fx.Int64(bc + fx.Int32(8))))
    return n_mt


def _xcc_lane(bid, rotation):
    """Number the eight queues in (XCC within IOD, IOD) order."""
    physical = (bid + rotation) & fx.Int32(7)
    return ((physical & fx.Int32(3)) << fx.Int32(1)) | (physical >> fx.Int32(2))


def _xcc_mixed(step, queue, prologue, u1):
    """Large Zipf: pair FC2 strip j with FC1 strip j+3, 76 claims/XCC.

    Each IOD has 9 FC1 columns, 10 FC2. Give every XCC two whole
    16-M FC1 columns and rotate the ninth. The owner takes 48:28 items,
    the others 32:44; each XCC gets 144:160 over four pairs. This moves
    splits from the 20-step W1 slices to the cheaper 9-step W2 slices.
    """
    j = step // fx.Int32(76)
    t = step - j * fx.Int32(76)
    x = queue >> fx.Int32(1)
    owner = j & fx.Int32(3)
    role = x ^ owner
    # Four periods of 19; phase offsets 0,6,12,18 keep both phases
    # represented at every step. The offset never consumes a claim.
    rate = fx.Int32((role == fx.Int32(0)).select(fx.Int32(7), fx.Int32(11)))
    acc = t * rate + role * fx.Int32(6)
    b = acc // fx.Int32(19)
    take2 = acc - b * fx.Int32(19) >= fx.Int32(19) - rate
    a = t - b
    # In-domain, M-fast positions. Only the owner can reach a >= 32.
    col1 = fx.Int32((a < fx.Int32(32)).select(x * fx.Int32(32), fx.Int32(128)))
    idx1 = col1 + (a & fx.Int32(31))
    shorter = fx.Int32((x > owner).select(fx.Int32(16), fx.Int32(0)))
    idx2 = x * fx.Int32(44) - shorter + b
    p1 = prologue + j * fx.Int32(288) + idx1 * fx.Int32(2)
    p2 = u1 + j * fx.Int32(320) + idx2 * fx.Int32(2)
    return fx.Int32(take2.select(p2, p1)) + (queue & fx.Int32(1))


@device_fn
def _xcc_order(w, n_mt, nt, queue, paired):
    """Decode a phase position without deriving the physical XCC from it."""
    base = (w // fx.Int32(16 * nt)) * fx.Int32(16)
    r = w - base * fx.Int32(nt)
    # Mixed positions already encode the in-domain ordinal. Full prologue
    # and drain strips give the four physical XCCs equal contiguous runs,
    # even when subtracting U1 shifted r's low three bits in the drain.
    cyclic = (queue >> fx.Int32(1)) * fx.Int32(2 * nt) + (r >> fx.Int32(3))
    local = fx.Int32(paired.select(r >> fx.Int32(1), cyclic))
    col = local >> fx.Int32(4)
    m = base + (local & fx.Int32(15))
    size = n_mt - base
    if size < fx.Int32(16):
        # Partial strips are never mixed. All boundaries are even, so
        # r&1 is still the IOD. Rank the four queues by *arrival in this
        # strip* to give the remainder to exactly those with an extra item.
        count = size * fx.Int32(nt // 2)
        rank = (r >> fx.Int32(1)) & fx.Int32(3)
        rem = count & fx.Int32(3)
        start = rank * (count >> fx.Int32(2)) + fx.Int32((rank < rem).select(rank, rem))
        pos = start + (r >> fx.Int32(3))
        col = pos // size
        m = base + pos - col * size
    # The native layout groups four N256s per IOD. W13's last two
    # subcolumns form one odd N512 (the home alternates by expert); W2's
    # last four split two per IOD. Keep each row's columns bijective.
    domain = queue & fx.Int32(1)
    regular = (col >> 2) * 8 + domain * 4 + (col & 3)
    if const_expr(nt == 18):
        tail = fx.Int32(16) + domain
    else:
        tail = fx.Int32(16) + domain * 2 + (col & 1)
    return m, fx.Int32((col < fx.Int32(8)).select(regular, tail))


@device_fn
def gemm_queue(kc, n_mt):
    """3./4. the GEMM1 then GEMM2 items; returns (this CTA's GEMM2 units,
    the rank's total units)."""
    COMPACT, DEFER_SC, EARLY, EPR = kc.COMPACT, kc.DEFER_SC, kc.EARLY, kc.EPR
    EPR_CH, G, GATE_P, GATE_R, H = kc.EPR_CH, kc.G, kc.GATE_P, kc.GATE_R, kc.H
    MT_PER_E, N1, NT1, NT2 = kc.MT_PER_E, kc.N1, kc.NT1, kc.NT2
    POLL_SL, TM, addr_ctl = kc.POLL_SL, kc.TM, kc.addr_ctl
    alive, arg_a2, arg_a2_scale = kc.alive, kc.arg_a2, kc.arg_a2_scale
    arg_disp, arg_disp_scale, arg_rowmap = kc.arg_disp, kc.arg_disp_scale, kc.arg_rowmap
    if const_expr(kc.PARITY_ROWS):
        ptr_t = fx.PointerType.get(fx.Uint8.ir_type, fx.AddressSpace.Global, 16)
        first = fx.Int64(kc.par * fx.Int32(EPR * kc.CAP))

        def from_row(arg, stride):
            va = fx.Int64(fx.ptrtoint(arg)) + first * fx.Int64(stride)
            return fx.inttoptr(ptr_t, va)

        arg_disp, arg_disp_scale = (
            from_row(arg_disp, kc.ROW),
            from_row(arg_disp_scale, kc.ROW),
        )
        arg_rowmap = from_row(arg_rowmap, 8)
    arg_w1, arg_w1_scale, arg_w2 = kc.arg_w1, kc.arg_w1_scale, kc.arg_w2
    arg_w2_scale, bc, bid = kc.arg_w2_scale, kc.bc, kc.bid
    loc1, loc2 = kc.loc1, kc.loc2
    f32_swiglu_limit, g1_task, g2_task = kc.f32_swiglu_limit, kc.g1_task, kc.g2_task
    g1h_task, g2h_task = kc.g1h_task, kc.g2h_task
    f32_situ_beta, f32_situ_linear_beta = kc.f32_situ_beta, kc.f32_situ_linear_beta
    gen, i32_rows, is_t0, lane = kc.gen, kc.i32_rows, kc.is_t0, kc.lane
    lds_end, lds_rows, meta1_holder = kc.lds_end, kc.lds_rows, kc.meta1_holder
    # STREAM packs each expert's last m-tile rows into its plan end.
    PSH = 8 if kc.STREAM else 0
    meta2_holder, par, ready1_holder = kc.meta2_holder, kc.par, kc.ready1_holder
    ready2_holder, rsrc_ctl, spin_end = kc.ready2_holder, kc.rsrc_ctl, kc.spin_end
    spin_fail, wait_gate = kc.spin_fail, kc.wait_gate
    STREAM, npes = kc.STREAM, kc.npes
    SPLIT, HALF = kc.SPLIT, kc.HALF
    CERTIFY = 4 if HALF else 0
    rsrc_actl = kc.rsrc_actl
    SLOT_DECODE = kc.SLOT_DECODE
    if const_expr(SLOT_DECODE):
        # Register lookups cover all local experts (1/2/3 chunks for
        # EPR=24/48/96). Keep the plan's full 16-bit row count:
        # at EP8 x 512 a single expert can receive all 4096 rows.
        # The upper half holds a nonnegative signed m-tile endpoint.
        slot_ch = (EPR + WAVE - 1) // WAVE
        slot_ends = []
        for j in range_constexpr(slot_ch):
            p = (lane + fx.Int32(j * WAVE)) * fx.Int32(4)
            end = fx.Int32(comm_ops.load_i32_lds(fx.Int64(lds_end + p)))
            count = fx.Int32(comm_ops.load_i32_lds(fx.Int64(lds_rows + p)))
            slot_ends.append((end << fx.Int32(16)) | count)
    if const_expr(HALF):
        # Invariant packed endpoints per lane (4 chunks for EP4 including the
        # helper at 96; 2 chunks for EP8 EPR=48). No plan location changes
        # while a CTA executes the queue.
        half_ch = max(EPR_CH, (EPR + int(SPLIT) + WAVE - 1) // WAVE)
        ends = []
        for j in range_constexpr(half_ch):
            p = lds_end + (lane + fx.Int32(j * WAVE)) * fx.Int32(4)
            ends.append(fx.Int32(comm_ops.load_i32_lds(fx.Int64(p))))
    if const_expr(STREAM):
        P, SUB, TILE_CAP = kc.P, kc.SUB, kc.TILE_CAP
        is_prod, peer_va, rank = kc.is_prod, kc.peer_va, kc.rank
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
        if const_expr(SPLIT):
            split_va = peer_va(rank, kc.SPLIT_SPEC["base"])
            split_rsrc = create_buffer_resource_from_addr(
                split_va, num_records_bytes=256
            )
            split_offsets = kc.SPLIT_SPEC["offsets"]
    else:
        P = 0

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

    def decode_mtile(i):
        """(expert, GEMM m-tile index, valid rows) of plan m-tile i: the
        expert is the number of inclusive m-tile ends <= i."""
        e_ = fx.Int32(0)
        if const_expr(SLOT_DECODE):
            for j in range_constexpr(slot_ch):
                e_j = lane + fx.Int32(j * WAVE)
                passed = (e_j < fx.Int32(EPR)) & ((slot_ends[j] >> fx.Int32(16)) <= i)
                e_ = e_ + _popc_i32(fx.Int32(ballot(T.i32, passed)))
            e_ = _uniform(e_)
            if const_expr(slot_ch == 1):
                word = slot_ends[0]
            elif const_expr(slot_ch == 2):
                word = fx.Int32((e_ < fx.Int32(32)).select(slot_ends[0], slot_ends[1]))
            else:
                low = fx.Int32((e_ < fx.Int32(32)).select(slot_ends[0], slot_ends[1]))
                word = fx.Int32((e_ < fx.Int32(64)).select(low, slot_ends[2]))
            pk = fx.Int32(
                readlane(T.i32, arith.unwrap(word), arith.unwrap(e_ & fx.Int32(31)))
            )
            count = pk & fx.Int32(0xFFFF)
            end = pk >> fx.Int32(16)
            num = (count + fx.Int32(TM - 1)) // fx.Int32(TM)
            tile = e_ * fx.Int32(MT_PER_E) + i + num - end
            last = i + fx.Int32(1) == end
            rows = fx.Int32(
                last.select(
                    ((count - fx.Int32(1)) & fx.Int32(TM - 1)) + fx.Int32(1),
                    fx.Int32(TM),
                )
            )
            return e_, tile, rows
        if const_expr(HALF):
            if const_expr(SPLIT):
                # Count only the EPR native ends. If all are <= i, the helper
                # owns i (at index EPR).
                for j in range_constexpr(EPR_CH):
                    e_j = lane + fx.Int32(j * WAVE)
                    passed = (e_j < fx.Int32(EPR)) & ((ends[j] >> fx.Int32(8)) <= i)
                    e_ = e_ + _popc_i32(fx.Int32(ballot(T.i32, passed)))
                e_ = _uniform(e_)
                if const_expr(half_ch == 2):
                    packed = fx.Int32((e_ < fx.Int32(32)).select(ends[0], ends[1]))
                else:
                    low = fx.Int32((e_ < fx.Int32(32)).select(ends[0], ends[1]))
                    high = fx.Int32((e_ < fx.Int32(96)).select(ends[2], ends[3]))
                    packed = fx.Int32((e_ < fx.Int32(64)).select(low, high))
            else:
                for j in range_constexpr(half_ch):
                    e_j = lane + fx.Int32(j * WAVE)
                    passed = (e_j < fx.Int32(EPR)) & ((ends[j] >> fx.Int32(8)) <= i)
                    e_ = e_ + _popc_i32(fx.Int32(ballot(T.i32, passed)))
                e_ = _uniform(e_)
                if const_expr(half_ch == 2):
                    packed = fx.Int32((e_ < fx.Int32(32)).select(ends[0], ends[1]))
                else:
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
                fx.Int32(
                    last.select((pk & fx.Int32(TM - 1)) + fx.Int32(1), fx.Int32(TM))
                ),
            )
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
        if const_expr(PSH):
            pk = _uniform(
                fx.Int32(comm_ops.load_i32_lds(fx.Int64(lds_end + e_ * fx.Int32(4))))
            )
            rows = fx.Int32(
                (i == (pk >> fx.Int32(PSH)) - fx.Int32(1)).select(
                    (pk & fx.Int32(TM - 1)) + fx.Int32(1), fx.Int32(TM)
                )
            )
        else:
            cnt = _uniform(
                fx.Int32(comm_ops.load_i32_lds(fx.Int64(lds_rows + e_ * fx.Int32(4))))
            )
            rows = cnt - jt * fx.Int32(TM)
            rows = fx.Int32((rows > fx.Int32(TM)).select(fx.Int32(TM), rows))
        # Compact: experts start on a tile, so plan m-tile i is GEMM
        # m-tile i; slots: expert e's tiles start at e * MT_PER_E.
        gidx = i if COMPACT else e_ * fx.Int32(MT_PER_E) + jt
        return e_, gidx, rows

    def item_weights(expert, weights, scales, index):
        phase = fx.Int64(0)
        if const_expr(kc.PHASE):
            table, width = (kc.phase1, 9) if index == 0 else (kc.phase2, 10)
            phase = table + fx.Int64(expert) * fx.Int64(width * 16)
        if const_expr(SPLIT and kc.COPY_OK):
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
                    spin_fail(2)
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
            if const_expr(kc.PHASE):
                phase = fx.Int64(
                    shard.select(split_va + fx.Int64(64 if index == 0 else 224), phase)
                )
            return (
                fx.Int32(shard.select(fx.Int32(0), expert)),
                fx.inttoptr(pt, w),
                fx.inttoptr(pt, s),
                phase,
            )
        return expert, weights, scales, phase

    def set_meta1(meta, ready_fn=None):
        meta1_holder[0] = meta
        ready1_holder[0] = ready_fn

    def set_meta2(meta, ready_fn):
        meta2_holder[0] = meta
        ready2_holder[0] = ready_fn

    n1 = fx.Int32(N1)
    n2 = fx.Int32(H)
    # For M3.1 STREAM the A2 scale resource spans the variant's entire
    # allocation. Keep the dynamic receive bound in dispatch and the
    # per-tile valid rows in the plan. A runtime-sized scale descriptor
    # can discard valid GEMM1 byte stores on gfx1250 at 16K tokens.
    rows_cap = fx.Int32(kc.CAP) if kc.M31_PREFILL else i32_rows

    total_units = n_mt * fx.Int32(NT2) + fx.Int32(1)

    # ================== 3./4. GEMM1 then GEMM2 items ==================
    # One queue: every GEMM1 item (m-major), then every GEMM2 item. A
    # CTA's first item is static (its block id); each later one comes
    # from one agent claim, normally issued before the current item's
    # body and resolved after it. All GEMM1 items are claimed before any GEMM2
    # (g2_early relaxes this for its early CTAs only; progress then rests on
    # the other CTAs of each XCC group, see G2E below)
    # item, so a GEMM2 item waits only on GEMM1 items already running.
    U1 = n_mt * fx.Int32(NT1)
    U = U1 + n_mt * fx.Int32(NT2)
    bc_next = fx.Int64(bc + fx.Int32(12))
    # STREAM: the producers (CTAs 1..P) are still shipping rows when the
    # queue starts, so the other CTAs take the static items and a producer
    # joins with a claim.
    SQ = G - P
    u = bid
    # STREAM: both queues start at the shared-first experts' m-tiles, whose
    # rows the producers ship first (and never leave the rank).
    if const_expr(STREAM and kc.SF):
        m_sh = _uniform(
            fx.Int32(
                comm_ops.load_i32_lds(
                    fx.Int64(lds_end + fx.Int32((EPR - 1 - kc.SF) * 4))
                )
            )
            >> fx.Int32(PSH)
        )
        m_sh = fx.Int32((m_sh >= n_mt).select(fx.Int32(0), m_sh))

    def order(w, NT, GM):
        # S1F's order: GM m-tiles a group, m fastest inside, so the items
        # running at once share a weight slice.
        if const_expr(GM <= 1):
            m = w // fx.Int32(NT)
            n = w - m * fx.Int32(NT)
        else:
            k = w // fx.Int32(GM * NT)
            base = k * fx.Int32(GM)
            gsz = n_mt - base
            gsz = fx.Int32((gsz > fx.Int32(GM)).select(fx.Int32(GM), gsz))
            r = w - k * fx.Int32(GM * NT)
            n = r // gsz
            m = base + r - n * gsz
        return m, n

    def rot(i):
        if const_expr(STREAM and kc.SF):
            j = i + m_sh
            return fx.Int32((j >= n_mt).select(j - n_mt, j))
        return i

    XQ = bool(STREAM and kc.XQ)
    q_head = fx.Int32(CTL_QHEAD * 4) + par * fx.Int32(128)
    # Shared experts on a CTA set (megakernel.shared, SH_CTAS): the top
    # SH_CTAS CTAs run them first and take no static item -- the claims
    # start past the other CTAs' and a shared CTA joins with one. The XCC
    # queues have no static items. SLOC uses a separate static prefix
    # per domain and handles its own shared CTAs below.
    NSH = int(kc.SH_CTAS) if kc.SE else 0
    SHQ = bool(NSH) and not XQ and not (kc.SLOC and not STREAM)
    if const_expr(SHQ):
        SQ = SQ - NSH
    if const_expr(SPLIT):
        # XCC x owns tickets x, x+8, ... . Static items and later claims
        # use exactly the same permutation. Each pair of 16-m-tile strips
        # has 288 GEMM1 and 320 GEMM2 tickets. Issue GEMM1 three strips
        # ahead and never mix the partial tail into the steady state.
        if const_expr(kc.PHASE):
            band_x = _xcc_lane(bid, _uniform(launch_rotation()))
        else:
            band_x = bid & fx.Int32(7)
        q_head = (
            fx.Int32(CTL_XQ * 4) + par * fx.Int32(XQ_PAR * 4) + band_x * fx.Int32(128)
        )
        whole_m = n_mt & fx.Int32(-16)
        mix_m = whole_m - fx.Int32(48)
        mix_m = fx.Int32((mix_m > fx.Int32(0)).select(mix_m, fx.Int32(0)))
        band_p = (whole_m - mix_m) * fx.Int32(NT1)
        band_e = band_p + mix_m * fx.Int32(NT1 + NT2)
        band_skip = mix_m * fx.Int32(NT2)
    if const_expr(XQ):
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
        U = U1 + n_mt * fx.Int32(NT2)
        x_head = fx.Int32(CTL_XQ * 4) + par * fx.Int32(XQ_PAR * 4) + xcc * fx.Int32(128)
        if const_expr(kc.LOC):
            # IOD-placed W1 / W2: workgroup b runs on IOD domain
            # ((b + c) & 7) >> 2, c the launch's rotation, and each GEMM's
            # n-tiles come in runs of R alternating domains (an odd last run
            # split in halves, mega_iod_locality). XCC x of domain d takes run
            # 2 (x & 3) + d of W1; GEMM2 has a head per domain over its own
            # n-tiles, NT2 / 2 of them.
            x_real = (xcc + _uniform(launch_rotation())) & fx.Int32(NXCC - 1)
            dom = x_real >> fx.Int32(2)
            NT2D = NT2 // 2
            U = U1 + n_mt * fx.Int32(NT2D)
            q_head = q_head + dom * fx.Int32((CTL_QHEAD1 - CTL_QHEAD) * 4)

        # XM (config.GEMM1_XCC_BY_MTILE): the group's GEMM1 items are whole
        # m-tiles instead -- XCC x runs every n-tile of the m-tiles x,
        # x + NXCC, ..., n fastest, so an m-tile's A is read through one L2.
        XM = bool(kc.XM)
        if const_expr(XM):
            assert not kc.LOC, "GEMM1 by m-tile per XCC is for unplaced weights"
            U1 = ((n_mt + fx.Int32(NXCC - 1) - xcc) // fx.Int32(NXCC)) * fx.Int32(NT1)
            U = U1 + n_mt * fx.Int32(NT2)

        def loc_n(d, k, R, NRUN):
            """The k-th n-tile of domain d."""
            run = d + fx.Int32(2) * (k // fx.Int32(R))
            n = run * fx.Int32(R) + k % fx.Int32(R)
            if const_expr(NRUN % 2):
                full = (NRUN // 2) * R
                n = fx.Int32(
                    (k < fx.Int32(full)).select(
                        n,
                        fx.Int32((NRUN - 1) * R)
                        + d * fx.Int32(R // 2)
                        + k
                        - fx.Int32(full),
                    )
                )
            return n

        def order_x(w):
            if const_expr(XM):
                km = w // fx.Int32(NT1)
                return xcc + km * fx.Int32(NXCC), w - km * fx.Int32(NT1)
            g = w // fx.Int32(GMX * NTX)
            base = g * fx.Int32(GMX)
            gsz = n_mt - base
            gsz = fx.Int32((gsz > fx.Int32(GMX)).select(fx.Int32(GMX), gsz))
            r = w - g * fx.Int32(GMX * NTX)
            kx = r // gsz
            if const_expr(kc.LOC):
                nx_ = loc_n(
                    dom,
                    (x_real & fx.Int32(3)) * fx.Int32(NTX) + kx,
                    kc.R1,
                    NT1 // kc.R1,
                )
                return base + r - kx * gsz, nx_
            return base + r - kx * gsz, xcc + kx * fx.Int32(NXCC)

        def xq_next(c):
            """t0: a GEMM1 claim past the group's items takes a GEMM2 one."""
            nq = c
            if c >= U1:
                nq = U1 + _buffer_atomic_add_ret(rsrc_ctl, q_head, 1, SCOPE_DEV)
            return nq

    if const_expr(XQ):
        c0 = _buffer_atomic_add_ret(
            rsrc_ctl, fx.Int32(is_t0.select(x_head, fx.Int32(_OOB))), 1, SCOPE_DEV
        )
        if is_t0:
            comm_ops.store_i32_lds(bc_next, xq_next(c0))
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        u = _uniform(comm_ops.load_i32_lds(bc_next))
    CLOC = bool(getattr(kc, "CLOC", 0)) and STREAM and not XQ
    if const_expr(STREAM and not XQ and not CLOC):
        u = fx.Int32((bid == fx.Int32(0)).select(fx.Int32(0), bid - fx.Int32(P)))
        if const_expr(SPLIT):
            # Permute the static prefix exactly like the later SQ+8*c+x
            # claims. Every adjacent ticket pair has one item per IOD.
            u = (u & fx.Int32(-8)) + band_x
        if is_prod:
            if is_t0:
                old_q = _buffer_atomic_add_ret(rsrc_ctl, q_head, 1, SCOPE_DEV)
                if const_expr(SPLIT):
                    old_q = old_q * fx.Int32(8) + band_x
                comm_ops.store_i32_lds(bc_next, fx.Int32(SQ) + old_q)
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            u = _uniform(comm_ops.load_i32_lds(bc_next))
    if const_expr(SHQ):  # noqa: SIM102 - preserve DSL staging
        if bid >= fx.Int32(G - NSH):
            if is_t0:
                old_q = _buffer_atomic_add_ret(rsrc_ctl, q_head, 1, SCOPE_DEV)
                comm_ops.store_i32_lds(bc_next, fx.Int32(SQ) + old_q)
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
            u = _uniform(comm_ops.load_i32_lds(bc_next))
    # G2E (g2_early=KE, XQ only): one CTA in KE of every XCC group leaves
    # GEMM1 after G2E_AFTER items of it and claims GEMM2 from the shared head,
    # so GEMM2's scatter uses the XGMI while the rest of GEMM1 still reads
    # HBM (after ROCm/aiter#7788's early_k). Picked by the index INSIDE the
    # group (bid >> log2 NXCC), never by bid % KE: KE | NXCC would make whole
    # groups early and leave their GEMM1 items to nobody. Progress holds: the
    # other CTAs of each group claim its GEMM1 items and never wait on GEMM2.
    G2E = int(kc.G2E) if XQ else 0
    if const_expr(G2E):
        assert G2E >= 2, "g2_early needs >= 2 (a group must keep GEMM1 CTAs)"
        early_cta = ((bid >> fx.Int32(kc.NXCC.bit_length() - 1)) % fx.Int32(G2E)) == (
            fx.Int32(G2E - 1)
        )
    # This CTA's GEMM1 items so far (early CTAs; counted only with G2E, but a
    # loop-carried value must exist either way).
    n1_mine = fx.Int32(0)
    # SLOC (slots on IOD-placed weights): one queue per IOD domain, each its
    # domain's items in the unified order -- every GEMM1 item (m-major) of the
    # n-tiles in its runs of R1S, then every GEMM2 item of those in its runs of
    # R2S. A CTA's domain is ((bid + c) & 7) >> 2, c the launch's rotation; its
    # first item is normally static (its rank in the domain), later ones come from its
    # domain's head and, once that is spent, from the other's. Progress holds
    # as before: a domain's CTAs claim every GEMM1 item of their queue before
    # any GEMM2 one, so a GEMM2 item waits only on GEMM1 items already running
    # or still ahead in the other domain's queue, whose CTAs never wait on
    # GEMM2 before claiming them.
    # X1S (an odd count of W1 layout n-tiles): each m-tile's last X1S n-tiles
    # go to domain m % 2, so the domains' GEMM1 runs differ; GEMM1 items then
    # come in m-tile pairs, both m-tiles' H1 n-tiles of the domain and then
    # its m-tile's last ones. Domain 1's codes start past domain 0's.
    # CLOC (compact STREAM on IOD-placed weights): the same queues, GEMM1 in
    # STREAM's groups of GM1 m-tiles (n fastest outside, m inside), a
    # group's domain n-tiles first, then the last X1S of its m-tiles of
    # parity d. GM1 is even, so a full group has GM1 NT1 / 2 items on either
    # domain. Static items go to the CTAs past the 8-CTA blocks that hold
    # CTA 0 or a producer; those claim their first.
    SLOC = bool(kc.SLOC) and not STREAM and not XQ
    # M3.1 reserves the last NSH CTAs for the shared FFN. Keeping a
    # static routed tile there would delay that tile until both shared
    # projections finish. Each group of eight contains four CTAs per
    # domain under every launch rotation. Let these CTAs join by claim.
    shared_claim = bool(SLOC and kc.M31_DECODE and NSH)
    # The M3.1 EP8 decode queue is only a few items deep per CTA.
    # Preclaiming can pin a ready tile behind a slow item or a G1_READY
    # wait. Leave the next tile to the first CTA that finishes its work.
    claim_after = kc.M31_DECODE
    DQ = SLOC or CLOC
    X1S = int(getattr(kc, "X1S", 0)) if DQ else 0
    if const_expr(DQ):
        R1S, R2S = kc.R1S, kc.R2S
        s_xr = (bid + _uniform(launch_rotation())) & fx.Int32(7)
        s_dom = s_xr >> fx.Int32(2)
        s_rank = (bid >> fx.Int32(3)) * fx.Int32(4) + (s_xr & fx.Int32(3))
        GD = G // 2
        if const_expr(shared_claim):
            GD = (G - NSH) // 2
        H1 = (NT1 - X1S) // 2
        C1 = 2 * H1 + X1S
        s_np = n_mt >> fx.Int32(1)
        s_odd = n_mt & fx.Int32(1)
        if const_expr(CLOC):
            KB = (P + 8) // 8
            GD = 4 * (G // 8 - KB)
            s_rank = s_rank - fx.Int32(4 * KB)
            GMC = int(kc.GM1)
            HG = GMC * NT1 // 2
            s_F = n_mt // fx.Int32(GMC)
            s_g = n_mt - s_F * fx.Int32(GMC)

        def s_l1(d):
            """Domain d's GEMM1 items."""
            if const_expr(CLOC):
                v = s_F * fx.Int32(HG) + s_g * fx.Int32(H1)
                if const_expr(X1S):
                    v = v + fx.Int32(X1S) * ((s_g + fx.Int32(1) - d) >> fx.Int32(1))
                return v
            if const_expr(not X1S):
                return n_mt * fx.Int32(NT1 // 2)
            return (
                s_np * fx.Int32(C1)
                + s_odd * fx.Int32(H1)
                + fx.Int32(
                    (d == fx.Int32(0)).select(s_odd * fx.Int32(X1S), fx.Int32(0))
                )
            )

        s_L2 = n_mt * fx.Int32(NT2 // 2)
        s_LL0 = s_l1(fx.Int32(0)) + s_L2
        s_LL1 = s_l1(fx.Int32(1)) + s_L2

        def s_ll(d):
            return fx.Int32((d == fx.Int32(0)).select(s_LL0, s_LL1))

        def s_off(d):
            return d * s_LL0

        s_head0 = fx.Int32(CTL_QHEAD * 4) + par * fx.Int32(128)
        s_dh = fx.Int32((CTL_QHEAD1 - CTL_QHEAD) * 4)
        s_own = s_head0 + s_dom * s_dh
        s_oth = s_head0 + (fx.Int32(1) - s_dom) * s_dh
        U = s_LL0 + s_LL1
        u = fx.Int32((s_rank < s_ll(s_dom)).select(s_off(s_dom) + s_rank, U))
        if const_expr(CLOC or shared_claim):
            if const_expr(CLOC):
                by_claim = bid < fx.Int32(8 * KB)
            else:
                by_claim = bid >= fx.Int32(G - NSH)
            u = fx.Int32(by_claim.select(U, u))
            if by_claim:
                if is_t0:
                    c_w = fx.Int32(GD) + _buffer_atomic_add_ret(
                        rsrc_ctl, s_own, 1, SCOPE_DEV
                    )
                    c_nx = fx.Int32((c_w < s_ll(s_dom)).select(s_off(s_dom) + c_w, U))
                    if c_w >= s_ll(s_dom):
                        c_w2 = fx.Int32(GD) + _buffer_atomic_add_ret(
                            rsrc_ctl, s_oth, 1, SCOPE_DEV
                        )
                        c_od = fx.Int32(1) - s_dom
                        c_nx = fx.Int32(
                            (c_w2 < s_ll(c_od)).select(s_off(c_od) + c_w2, U)
                        )
                    comm_ops.store_i32_lds(bc_next, c_nx)
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
                u = _uniform(comm_ops.load_i32_lds(bc_next))

    def s_loc_n(d, k, R, NRUN):
        # The k-th n-tile of domain d: runs of R alternating domains, an odd
        # last run split in halves (mega_iod_locality's domain groups).
        run = d + fx.Int32(2) * (k // fx.Int32(R))
        n = run * fx.Int32(R) + k % fx.Int32(R)
        if const_expr(NRUN % 2):
            full = (NRUN // 2) * R
            n = fx.Int32(
                (k < fx.Int32(full)).select(
                    n,
                    fx.Int32((NRUN - 1) * R)
                    + d * fx.Int32(R // 2)
                    + k
                    - fx.Int32(full),
                )
            )
        return n

    n2_done = fx.Int32(0)
    n_items = fx.Int32(0)
    landed = fx.Int32(0)
    while u < U:
        # SLOC: the item's unified index ue (GEMM1 m * NT1 + n, GEMM2
        # U1 + m * NT2 + n) from its domain code u; else ue = u.
        ue = u
        s_steal = fx.Int32(0)
        if const_expr(DQ):
            s_d = fx.Int32((u >= s_LL0).select(fx.Int32(1), fx.Int32(0)))
            s_w = u - s_off(s_d)
            s_L1 = s_l1(s_d)
            s_g1 = s_w < s_L1
            if const_expr(CLOC):
                # GEMM1: group k's code r -- its gsz m-tiles' domain n-tiles
                # (m fastest), then the last X1S of its m-tiles of parity d.
                c_k = s_w // fx.Int32(HG)
                c_base = c_k * fx.Int32(GMC)
                c_gsz = n_mt - c_base
                c_gsz = fx.Int32((c_gsz > fx.Int32(GMC)).select(fx.Int32(GMC), c_gsz))
                c_gsz = fx.Int32((c_gsz < fx.Int32(1)).select(fx.Int32(1), c_gsz))
                c_r = s_w - c_k * fx.Int32(HG)
                c_hs = c_gsz * fx.Int32(H1)
                c_sure = c_r < c_hs
                c_nk = c_r // c_gsz
                c_x = c_r - c_hs
                c_j = c_x // fx.Int32(max(X1S, 1))
                c_i1 = c_base + fx.Int32(
                    c_sure.select(c_r - c_nk * c_gsz, fx.Int32(2) * c_j + s_d)
                )
                c_n1 = fx.Int32(
                    c_sure.select(
                        s_loc_n(s_d, c_nk, R1S, (NT1 - X1S) // R1S),
                        fx.Int32(NT1 - X1S) + c_x - c_j * fx.Int32(max(X1S, 1)),
                    )
                )
                c_i2, c_k2 = order(
                    fx.Int32(s_g1.select(fx.Int32(0), s_w - s_L1)), NT2 // 2, kc.GM2
                )
                c_n2 = s_loc_n(s_d, c_k2, R2S, NT2 // R2S)
                ue = fx.Int32(s_g1.select(fx.Int32(0), U1))
            elif const_expr(not X1S):
                s_v = fx.Int32(s_g1.select(s_w, s_w - s_L1))
                s_nt = fx.Int32(s_g1.select(fx.Int32(NT1 // 2), fx.Int32(NT2 // 2)))
                s_m = s_v // s_nt
                s_k = s_v - s_m * s_nt
                ue = fx.Int32(
                    s_g1.select(
                        s_m * fx.Int32(NT1) + s_loc_n(s_d, s_k, R1S, NT1 // R1S),
                        U1 + s_m * fx.Int32(NT2) + s_loc_n(s_d, s_k, R2S, NT2 // R2S),
                    )
                )
            else:
                # GEMM1: pair p's code r -- m-tile 2p's H1 n-tiles, 2p + 1's,
                # then 2p + d's last X1S; an odd last m-tile's H1, then on
                # domain 0 its last X1S.
                s_p = s_w // fx.Int32(C1)
                s_r = s_w - s_p * fx.Int32(C1)
                s_tail = s_p >= s_np
                s_r = fx.Int32(s_tail.select(s_w - s_np * fx.Int32(C1), s_r))
                s_hn = fx.Int32(s_tail.select(fx.Int32(H1), fx.Int32(2 * H1)))
                s_sure = s_r < s_hn
                s_mq = s_r // fx.Int32(H1)
                s_m1 = s_p * fx.Int32(2) + fx.Int32(
                    s_sure.select(s_mq, fx.Int32(s_tail.select(fx.Int32(0), s_d)))
                )
                s_n1 = fx.Int32(
                    s_sure.select(
                        s_loc_n(
                            s_d,
                            s_r - s_mq * fx.Int32(H1),
                            R1S,
                            (NT1 - X1S) // R1S,
                        ),
                        fx.Int32(NT1 - X1S) + s_r - s_hn,
                    )
                )
                s_v2 = s_w - s_L1
                s_m2 = s_v2 // fx.Int32(NT2 // 2)
                s_k2 = s_v2 - s_m2 * fx.Int32(NT2 // 2)
                ue = fx.Int32(
                    s_g1.select(
                        s_m1 * fx.Int32(NT1) + s_n1,
                        U1 + s_m2 * fx.Int32(NT2) + s_loc_n(s_d, s_k2, R2S, NT2 // R2S),
                    )
                )
            s_steal = fx.Int32((s_d != s_dom).select(fx.Int32(1), fx.Int32(0)))
        if const_expr(SPLIT):
            # Every dependency of GEMM2 ticket j has a smaller ticket on
            # its own monotone queue. A wait cannot form a cycle, even
            # if another XCC is lagging behind or still moving a shard.
            delta = ue - band_p
            s8 = fx.Int32((ue >= band_p).select(delta, fx.Int32(0))) >> fx.Int32(3)
            mixed = _xcc_mixed(s8, band_x, band_p, U1)
            tail = fx.Int32(
                ((ue >= band_e) & (ue < U1 + band_skip)).select(ue - band_skip, ue)
            )
            paired = (ue >= band_p) & (ue < band_e)
            ue = fx.Int32(paired.select(mixed, tail))
        n_items = n_items + fx.Int32(1)
        if const_expr(CERTIFY):  # noqa: SIM102 - preserve DSL staging
            # One opportunistic read, never a global spin. A wave can drop
            # the per-item dispatch polls only if ALL four source ranks have
            # retired this generation's wire and rowmap stores. Otherwise
            # it keeps the original per-tile protocol. G1_READY and the
            # independent in-flight expert copy remain mandatory.
            if (n_items >= fx.Int32(CERTIFY)) & (landed == fx.Int32(0)):
                sent_word = fx.Int32(SENT_OFFSET // 4) + (
                    bid & fx.Int32(127)
                ) * fx.Int32(32)
                ok = fx.Int32(1)
                for chunk in range_constexpr(npes // 4):
                    sent = fx.Vector(
                        buffer_load(
                            rsrc_actl,
                            sent_word + fx.Int32(chunk * 4),
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=SCOPE_SYS | (1 << 31),
                        )
                    )
                    for s in range_constexpr(4):
                        ok = ok & fx.Int32(
                            (fx.Int32(sent[s]) == gen).select(fx.Int32(1), fx.Int32(0))
                        )
                landed = _uniform(ok)
        # go2 = 1: this GEMM1 item is the early CTA's last; its claim takes
        # the next item from the GEMM2 head instead of the group's GEMM1 one.
        go2 = fx.Int32(0)
        if const_expr(G2E):
            go2 = fx.Int32(
                (
                    (u < U1)
                    & early_cta
                    & (n1_mine + fx.Int32(1) >= fx.Int32(kc.G2E_AFTER))
                ).select(fx.Int32(1), fx.Int32(0))
            )
        g1_next = (u < U1) & (go2 == fx.Int32(0))
        head = (
            fx.Int32(g1_next.select(x_head, q_head))
            if XQ
            else (
                fx.Int32((s_steal != fx.Int32(0)).select(s_oth, s_own))
                if DQ
                else q_head
            )
        )
        if const_expr(not claim_after):
            claim = _buffer_atomic_add_ret(
                rsrc_ctl, fx.Int32(is_t0.select(head, fx.Int32(_OOB))), 1, SCOPE_DEV
            )
        if ue < U1:
            if const_expr(SLOT_DECODE and SLOC):  # noqa: SIM102 - preserve DSL staging
                # A cross-domain steal can return to W1 after W2. The
                # four-stage W1 prologue can reach the live C tile.
                if n2_done != fx.Int32(0):
                    tdm_ops.tensor_wait(0)
                    _rawbar()
            if const_expr(G2E):
                n1_mine = n1_mine + fx.Int32(1)
            if const_expr(SPLIT):
                i, n = _xcc_order(ue, n_mt, NT1, band_x, paired)
            elif const_expr(CLOC):
                i, n = c_i1, c_n1
            else:
                i, n = order_x(u) if XQ else order(ue, NT1, kc.GM1 if STREAM else 1)
            i = rot(i)
            e_, mt_idx, rows = decode_mtile(i)
            e_, w1, sc1, phase1 = item_weights(e_, arg_w1, arg_w1_scale, 0)
            if const_expr(STREAM):

                def a_ready1(i=i, done=landed):
                    # The m-tile's rows have landed: only A owners wait,
                    # the W1 prologue streams meanwhile.
                    if const_expr(CERTIFY):
                        if done == fx.Int32(0):
                            wait_tiles(i)
                    else:
                        wait_tiles(i)

                set_meta1((e_, rows, phase1), a_ready1)
            elif const_expr(COMPACT or EARLY):

                def a_ready1(item=n_items):
                    # The rows of every rank have landed (CTA 0 saw
                    # every src_done): only A owners wait, the W1
                    # prologue streams meanwhile.
                    if const_expr(SLOT_DECODE):
                        # Each item has the same A owners. A first
                        # item of W2 waits on this gate on every wave.
                        if item == fx.Int32(1):
                            wait_gate(GATE_R, GATE_STRIDE, 7)
                    else:
                        wait_gate(GATE_P if COMPACT else GATE_R, GATE_STRIDE, 7)

                set_meta1((e_, rows, phase1), a_ready1)
            else:
                set_meta1((e_, rows, phase1))
            args1 = (
                arg_a2,
                arg_disp,
                w1,
                arg_disp_scale,
                sc1,
                arg_disp,
                arg_disp,
                arg_a2_scale,
                arg_disp,
                *loc1,
                rows_cap,
                n1,
                f32_swiglu_limit,
                f32_situ_beta,
                f32_situ_linear_beta,
            )
            if const_expr(HALF):
                if rows <= fx.Int32(TM // 2):
                    g1h_task(*args1, mt_idx * fx.Int32(2), n)
                else:
                    g1_task(*args1, mt_idx, n)
            else:
                g1_task(*args1, mt_idx, n)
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
            if const_expr(SPLIT):
                i, n = _xcc_order(v, n_mt, NT2, band_x, paired)
            elif const_expr(XQ and kc.LOC):
                i, kk = order(v, NT2D, kc.GM2)
                n = loc_n(dom, kk, kc.R2, NT2 // kc.R2)
            elif const_expr(CLOC):
                i, n = c_i2, c_n2
            else:
                i, n = order(v, NT2, kc.GM2 if STREAM else 1)
            i = rot(i)
            e_, mt_idx, rows = decode_mtile(i)
            e_, w2, sc2, phase2 = item_weights(e_, arg_w2, arg_w2_scale, 2)
            if const_expr(STREAM):
                # GEMM2's epilogue loads its rows' rowmap pairs before
                # a_ready: every wave waits for the m-tile's flags first
                # (set long since, but by another CTA's GEMM1 item).
                if const_expr(CERTIFY):
                    if landed == fx.Int32(0):
                        wait_tiles(i)
                else:
                    wait_tiles(i)
            elif const_expr(SLOT_DECODE):
                # Every wave observes the rows-landed generation before
                # its first rowmap load. G1_READY is still per logical tile.
                if n2_done == fx.Int32(1):
                    wait_gate(GATE_R, GATE_STRIDE, 7)
            elif const_expr(COMPACT or EARLY):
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
                while (cur != gen) & (live != fx.Int32(0)):
                    fx.rocdl.s_sleep(POLL_SL)
                    cur = _uniform(_load_i32_dev(rsrc_ctl, rdy_w))
                    live = alive(t_end)
                if cur != gen:
                    spin_fail(4)

            set_meta2((e_, rows, phase2), a_ready)
            args2 = (
                arg_disp,
                arg_a2,
                w2,
                arg_a2_scale,
                sc2,
                arg_disp,
                arg_disp,
                arg_disp,
                arg_rowmap,
                *loc2,
                rows_cap,
                n2,
                f32_swiglu_limit,
                fx.Float32(1.0),
                fx.Float32(1.0),
            )
            if const_expr(HALF):
                if rows <= fx.Int32(TM // 2):
                    g2h_task(*args2, mt_idx * fx.Int32(2), n)
                else:
                    g2_task(*args2, mt_idx, n)
            else:
                g2_task(*args2, mt_idx, n)
        if const_expr(claim_after):
            claim = _buffer_atomic_add_ret(
                rsrc_ctl, fx.Int32(is_t0.select(head, fx.Int32(_OOB))), 1, SCOPE_DEV
            )
        if is_t0:
            if const_expr(XQ):
                nxq = U1 + claim
                # go2: the claim was on the GEMM2 head already.
                if g1_next:
                    nxq = xq_next(claim)
                comm_ops.store_i32_lds(bc_next, nxq)
            elif const_expr(DQ):
                # The claim's slot past the domain's static items; past its
                # end, one claim on the other domain's head (once).
                s_cd = fx.Int32(
                    (s_steal != fx.Int32(0)).select(fx.Int32(1) - s_dom, s_dom)
                )
                s_wn = fx.Int32(GD) + claim
                s_nx = fx.Int32((s_wn < s_ll(s_cd)).select(s_off(s_cd) + s_wn, U))
                if (s_wn >= s_ll(s_cd)) & (s_steal == fx.Int32(0)):
                    s_c2 = _buffer_atomic_add_ret(rsrc_ctl, s_oth, 1, SCOPE_DEV)
                    s_w2 = fx.Int32(GD) + s_c2
                    s_od = fx.Int32(1) - s_dom
                    s_nx = fx.Int32((s_w2 < s_ll(s_od)).select(s_off(s_od) + s_w2, U))
                comm_ops.store_i32_lds(bc_next, s_nx)
            elif const_expr(SPLIT):
                comm_ops.store_i32_lds(
                    bc_next, fx.Int32(SQ) + claim * fx.Int32(8) + band_x
                )
            else:
                comm_ops.store_i32_lds(bc_next, fx.Int32(SQ) + claim)
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        u = _uniform(comm_ops.load_i32_lds(bc_next))
    if const_expr(DEFER_SC):
        # The last GEMM2 item's scatter: every wave retires its own
        # before the barrier that precedes the close.
        tdm_ops.tensor_wait(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
    return n2_done, total_units


def _close_stripe(addr_ctl, base, bid, units):
    """Return the stripe's exact unit sum to its last CTA, zero to the rest.

    Every CTA votes once after its drain, including CTAs with zero units.
    In a 512-CTA grid each stripe has 16 voters. The returned *old* low
    nibble never wrapped, so the 16th voter adds its units to the old high
    bits, ignoring the carry in the now spent word. Even all 6240 * 20 + 1
    units in one stripe fit. CTA 0 clears this word before opening GATE_S.
    """
    word = _vote_word(base + 1, bid)
    old = fx.Int32(
        comm_ops.atomic_add_agent(
            addr_ctl + fx.Int64(word) * fx.Int64(4),
            (units << fx.Int32(4)) + fx.Int32(1),
        )
    )
    last = (old & fx.Int32(15)) == fx.Int32(15)
    return fx.Int32(last.select((old >> fx.Int32(4)) + units, fx.Int32(0)))


@device_fn
def close(kc, n2_done, total_units):
    """4. CLOSE: count this CTA's units; the last tells every peer."""
    CF_OFF, addr_ctl, bid, gen, lane = kc.CF_OFF, kc.addr_ctl, kc.bid, kc.gen, kc.lane
    npes, off_ctl, par, peer_va, rank = kc.npes, kc.off_ctl, kc.par, kc.peer_va, kc.rank
    wave = kc.wave
    VOTE_W, is_t0 = kc.VOTE_W, kc.is_t0

    def close_units(n_units):
        """Wave 0: count this CTA's or stripe's closed units. The count completing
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
        if const_expr(kc.PEER_CLOSE):
            # Only after every local scatter retired. Every reader has a
            # separate line per small group of CTAs, not a single hot word.
            if old + n_units == total_units:
                for pe in range_constexpr(npes):
                    dst = peer_va(pe, off_ctl + PEER_OFFSET + rank * 4)
                    for j in range_constexpr(PEER_LINES // WAVE):
                        line = lane + fx.Int32(j * WAVE)
                        comm_ops.store_i32_global_system_monotonic(
                            dst + fx.Int64(line) * fx.Int64(128), gen
                        )
        elif (old + n_units == total_units) & (lane < fx.Int32(npes)):
            comm_ops.store_i32_global_system_monotonic(
                peer_va(lane, off_ctl) + fx.Int64(CF_OFF + rank * FLAG_STRIDE),
                gen,
            )

    # CTA 0's counter reset (its stores retired above) is one unit.
    n2_done = n2_done + fx.Int32((bid == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)))
    if const_expr(VOTE_W):
        subtotal = fx.Int32(0)
        if is_t0:
            subtotal = _close_stripe(addr_ctl, VOTE_W, bid, n2_done)
        n2_done = _uniform(subtotal)
    if (wave == fx.Int32(0)) & (n2_done > fx.Int32(0)):
        close_units(n2_done)


@device_fn
def wait_close(kc, peer, need):
    """One lane per live slot (or per rank for a remapped expert)."""
    alive, spin_end, spin_fail = kc.alive, kc.spin_end, kc.spin_fail
    gen, src = kc.gen, kc.rsrc_actl
    rep = kc.bid & fx.Int32(PEER_LINES - 1)
    word = fx.Int32(PEER_OFFSET // 4) + rep * fx.Int32(32) + peer
    cur = _load_i32_sys(src, word)
    pending = fx.Int32(ballot(T.i32, need & (cur != gen)))
    deadline = spin_end()
    live = fx.Int32(1)
    while (pending != fx.Int32(0)) & (live != fx.Int32(0)):
        fx.rocdl.s_sleep(16)
        cur = _load_i32_sys(src, word)
        pending = fx.Int32(ballot(T.i32, need & (cur != gen)))
        live = alive(deadline)
    if pending != fx.Int32(0):
        spin_fail(5)


@device_fn
def reduce_rows(kc, comb_base):
    """EP4: share one six-lane validity check over the chunks of a token.

    A work item is one of R waves on that token. R divides its ten 512-wide
    chunks. All K slots keep the original FP32 addition order and one final
    bf16 conversion. Invalid IDs use hardware zero-fill on a bounded resource.
    """
    R, H, K, E = kc.RED_GROUP, kc.H, kc.K, kc.E
    lane, wave_gid, tok, ids = kc.lane, kc.wave_gid, kc.tok, kc.rsrc_ids
    stride = int(kc.comb_slot_stride)
    wide = kc.RED_B64
    if const_expr(not wide):
        comb_all = create_buffer_resource_from_addr(
            comb_base, num_records_bytes=kc.DEST_STRIDE * stride
        )
    out = create_buffer_resource_from_addr(kc.addr_out)
    if const_expr(kc.RED_SHARED):
        # Peer-close has no in-kernel shared tasks, only the external plane.
        shared = create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, kc.sh_args[8])))
        )
    block = kc.G * 4
    chunks = kc.RED_CH // R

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
            if const_expr(kc.RED_SCALE != 1.0):
                accum[j] = accum[j] * fx.Float32(kc.RED_SCALE)
            offset = t * fx.Int32(H // 2) + col + fx.Int32(j * WAVE * 4)
            res = accum[j].to(fx.BFloat16)
            if const_expr(kc.RED_SHARED):
                raw = buffer_load(
                    shared, offset, vec_width=4, dtype=T.i32, cache_modifier=SCOPE_DEV
                )
                res = (
                    res.to(fx.Float32)
                    + fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
                ).to(fx.BFloat16)
            buffer_store(res.bitcast(fx.Int32), out, offset)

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
        routed = use & (expert >= fx.Int32(0)) & (expert < fx.Int32(E))
        valid = fx.Int32(ballot(T.i32, routed))
        if const_expr(kc.PEER_CLOSE == 1):
            pe = fx.Int32(routed.select(expert, fx.Int32(0))) // fx.Int32(kc.EPR)
            wait_close(kc, pe, routed)
        if const_expr(chunks == 1):
            one(t, first, valid, comb, token_base)
        else:
            for chunk in range(chunks):
                one(t, first + chunk * fx.Int32(R), valid, comb, token_base)


@device_fn
def reduce_arrival(kc):
    """Sum a token chunk as soon as its top-k slots are there.

    Idle slots hold 0xFFFFFFFF dwords, two bf16 NaNs. A slice is complete once
    none is left, and is idle again before the launch ends: the peers write the
    next launch's only after this rank's next rows. The peers' closes stay the
    fallback, for a slot that does hold such NaNs or was never sent.
    """
    H, K, E, G, RED_CH = kc.H, kc.K, kc.E, kc.G, kc.RED_CH
    lane, tok, gen, npes = kc.lane, kc.tok, kc.gen, kc.npes
    spin_end, alive, spin_fail = kc.spin_end, kc.alive, kc.spin_fail
    actl = kc.rsrc_actl
    stride = int(kc.comb_slot_stride)
    comb = create_buffer_resource_from_addr(
        kc.peer_va(kc.rank, kc.off_comb_inp), num_records_bytes=kc.DEST_STRIDE * stride
    )
    out = create_buffer_resource_from_addr(kc.addr_out)
    cf_w = fx.Int32(kc.CF_OFF // 4) + fx.Int32(
        (lane < fx.Int32(npes)).select(lane, fx.Int32(0))
    ) * fx.Int32(FLAG_STRIDE // 4)
    if const_expr(kc.RED_SHARED):
        shared = create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, kc.sh_args[8])))
        )
    if const_expr(kc.SE):
        # The in-kernel shared experts' rows are this rank's own: one flag.
        sh_wait_done = kc.sh_wait_done
        if kc.wave_gid < tok * fx.Int32(RED_CH):
            sh_wait_done()
    for w in range(kc.wave_gid, tok * fx.Int32(RED_CH), G * 4):
        t = w // fx.Int32(RED_CH)
        ch = w - t * fx.Int32(RED_CH)
        col = ch * fx.Int32(RED_ELEMS // 2) + lane * fx.Int32(4)
        base = t * fx.Int32(K * stride // 4) + col
        use = []
        for k in range_constexpr(K):
            gid = _route_id(kc, t * fx.Int32(K) + fx.Int32(k))
            use.append((gid >= fx.Int32(0)) & (gid < fx.Int32(E)))

        def at(q, base=base):
            return base + fx.Int32((q // 2) * (stride // 4) + (q % 2) * WAVE * 4)

        def read(use=use, at=at):
            # Plain loads, all in flight at once: a volatile one waits for its
            # own data, eight round trips a poll. The fence emits nothing and
            # keeps them in the loop.
            fx.memory_fence(syncscope="singlethread", ordering=fx.AtomicOrdering.AcqRel)
            vs, miss = [], fx.Int32(0)
            for q in range_constexpr(2 * K):
                v = fx.Vector(
                    buffer_load(
                        comb,
                        at(q),
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=SCOPE_SYS,
                    )
                )
                vs.append(v)
            for q in range_constexpr(2 * K):
                for i in range_constexpr(4):
                    hit = use[q // 2] & (fx.Int32(vs[q][i]) == fx.Int32(-1))
                    miss = miss | fx.Int32(hit.select(fx.Int32(1), fx.Int32(0)))
            return (*vs, fx.Int32(ballot(T.i32, miss != fx.Int32(0))))

        # The shared rows are there already: read them during the wait.
        out_w = t * fx.Int32(H // 2) + col
        raws = [
            [
                buffer_load(
                    shared,
                    out_w + fx.Int32(j * WAVE * 4) + fx.Int32(e * H // 2) * tok,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=SCOPE_DEV,
                )
                for e in range_constexpr(kc.RED_SHARED)
            ]
            for j in range_constexpr(2)
        ]
        a0, a1, a2, a3, a4, a5, a6, a7, bad = read()
        end = spin_end()
        live, n, shut = fx.Int32(1), fx.Int32(0), fx.Int32(0)
        while (bad != fx.Int32(0)) & (live != fx.Int32(0)) & (shut == fx.Int32(0)):
            fx.rocdl.s_sleep(4)
            n = n + fx.Int32(1)
            if (n & fx.Int32(255)) == fx.Int32(0):
                cur = _load_i32_sys(actl, cf_w)
                late = fx.Int32(ballot(T.i32, (lane < fx.Int32(npes)) & (cur != gen)))
                shut = fx.Int32((late == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0)))
            a0, a1, a2, a3, a4, a5, a6, a7, bad = read()
            live = alive(end)
        if (bad != fx.Int32(0)) & (shut == fx.Int32(0)):
            spin_fail(5)
        got = [a0, a1, a2, a3, a4, a5, a6, a7]
        idle = fx.Vector.from_elements([fx.Int32(-1)] * 4, dtype=fx.Int32)
        accs = [fx.full(8, 0.0, fx.Float32) for _ in range_constexpr(2)]
        for q in range_constexpr(2 * K):
            buffer_store(idle, comb, at(q), mask=use[q // 2], cache_modifier=SCOPE_SYS)
            v = fx.Vector(got[q]).bitcast(fx.BFloat16).to(fx.Float32)
            v = use[q // 2].select(v, fx.full(8, 0.0, fx.Float32))
            accs[q % 2] = accs[q % 2] + v
        for j in range_constexpr(2):
            if const_expr(kc.RED_SCALE != 1.0):
                accs[j] = accs[j] * fx.Float32(kc.RED_SCALE)
            res = accs[j].to(fx.BFloat16)
            for e in range_constexpr(kc.RED_SHARED):
                res = (
                    res.to(fx.Float32)
                    + fx.Vector(raws[j][e]).bitcast(fx.BFloat16).to(fx.Float32)
                ).to(fx.BFloat16)
            buffer_store(res.bitcast(fx.Int32), out, out_w + fx.Int32(j * WAVE * 4))


@device_fn
def reduce(kc):
    """5. REDUCE: once every peer closed, sum each token's top-k slots."""
    CF_OFF, E, G, GATE_C, H, K = kc.CF_OFF, kc.E, kc.G, kc.GATE_C, kc.H, kc.K
    RED_CH, RED_UN, addr_out, bid = kc.RED_CH, kc.RED_UN, kc.addr_out, kc.bid
    RED_B64 = kc.RED_B64
    comb_slot_stride, lane, off_comb_inp = kc.comb_slot_stride, kc.lane, kc.off_comb_inp
    open_gates, peer_va, poll_peer_flags = kc.open_gates, kc.peer_va, kc.poll_peer_flags
    rank, tok = kc.rank, kc.tok
    wait_gate, wave, wave_gid = kc.wait_gate, kc.wave, kc.wave_gid
    SE, run_shared = kc.RED_SHARED, kc.SE
    if const_expr(run_shared):
        sh_wait_done = kc.sh_wait_done
    if const_expr(SE):
        rsrc_sho = create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, kc.sh_args[8])))
        )
    # ======================== 5. REDUCE ========================
    if const_expr(kc.ARRIVAL):
        reduce_arrival(kc)
        return
    if const_expr(kc.PEER_CLOSE):
        # A shard can execute on a helper. All four tags are then required,
        # but a CTA can consume them without a lead CTA and a second gate.
        if const_expr(kc.PEER_CLOSE == 2):
            if wave == fx.Int32(0):
                wait_close(kc, lane & fx.Int32(kc.npes - 1), lane < fx.Int32(kc.npes))
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)
        reduce_rows(kc, peer_va(rank, off_comb_inp))
        if const_expr(kc.PEER_CLOSE == 1):  # noqa: SIM102 - preserve DSL staging
            # A rank with zero output, or no token addressed to a slow
            # peer, still joins the reuse fence. Other waves have already
            # started their reductions. This wait cannot block a claim:
            # each CTA called close() before entering reduce().
            if (bid == fx.Int32(0)) & (wave == fx.Int32(0)):
                wait_close(kc, lane & fx.Int32(kc.npes - 1), lane < fx.Int32(kc.npes))
        return
    # CTA 0 alone polls the peers' comb_flag (and the shared experts' last
    # down tile), then opens the gates.
    if (bid == fx.Int32(0)) & (wave == fx.Int32(0)):
        poll_peer_flags(CF_OFF, 5)
        if const_expr(run_shared):
            sh_wait_done()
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
    if const_expr(not RED_B64):
        rsrc_comb_all = create_buffer_resource_from_addr(comb_base)
    rsrc_out = create_buffer_resource_from_addr(addr_out)
    n_red = tok * fx.Int32(RED_CH)
    for w in range(wave_gid, n_red, G * 4 * RED_UN):
        # Every item's loads first, then each item's sum in k order (the
        # staged reduce's arithmetic). An item past the end reloads the
        # first one and skips its store.
        items = []
        for u in range_constexpr(RED_UN):
            w_u = w + fx.Int32(u * G * 4)
            in_u = w_u < n_red
            w_u = fx.Int32(in_u.select(w_u, w))
            t = w_u // fx.Int32(RED_CH)
            ch = w_u - t * fx.Int32(RED_CH)
            if const_expr(RED_B64):
                rsrc_comb = create_buffer_resource_from_addr(
                    comb_base + fx.Int64(t * fx.Int32(K)) * fx.Int64(comb_slot_stride)
                )
                tok_b = fx.Int32(0)
            else:
                rsrc_comb = rsrc_comb_all
                tok_b = t * fx.Int32(K * int(comb_slot_stride))
            vals = []
            for k in range_constexpr(K):
                gid = _route_id(kc, t * fx.Int32(K) + fx.Int32(k))
                valid = (gid >= fx.Int32(0)) & (gid < fx.Int32(E))
                slot_b = tok_b + fx.Int32(k * int(comb_slot_stride))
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
            # Shared expert e's bf16 [tok, H] rows (the down tiles stored
            # them SCOPE_DEV, possibly from another XCC).
            shs = []
            if const_expr(SE):
                o_dw = (
                    t * fx.Int32(H) + ch * fx.Int32(RED_ELEMS) + lane * fx.Int32(8)
                ) // fx.Int32(2)
                for e in range_constexpr(SE):
                    for j in range_constexpr(2):
                        shs.append(
                            buffer_load(
                                rsrc_sho,
                                o_dw
                                + fx.Int32(e * H // 2) * tok
                                + fx.Int32(WAVE * 4 * j),
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=SCOPE_DEV,
                            )
                        )
            items.append((t, ch, in_u, vals, shs))
        for u in range_constexpr(RED_UN):
            t, ch, in_u, vals, shs = items[u]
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
                    # The staged combine's rounding: bf16(sum), then
                    # bf16(f32(that) + f32(shared[e])) per shared expert.
                    # The routed scale goes on the fp32 sum.
                    if const_expr(kc.RED_SCALE != 1.0):
                        accs[j] = accs[j] * fx.Float32(kc.RED_SCALE)
                    res = accs[j].to(fx.BFloat16)
                    for e in range_constexpr(SE):
                        res = (
                            res.to(fx.Float32)
                            + fx.Vector(shs[2 * e + j])
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        ).to(fx.BFloat16)
                    buffer_store(
                        res.bitcast(fx.Int32),
                        rsrc_out,
                        o_dw + fx.Int32(WAVE * 4 * j),
                    )
