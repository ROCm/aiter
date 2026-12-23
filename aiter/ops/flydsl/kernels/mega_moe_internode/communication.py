# SPDX-License-Identifier: MIT
"""Device-side communication of MegaMoEInternode.

Primitives: the generic helpers are imported from AITER's shared communication
module; the acquire polling and last-arriver operations this operator's
protocol needs live here so it does not alter shared kernels.

Rail GDA (``rail``): MORI's public FlyDSL binding (``mori.cco.device.flydsl``,
ROCm/mori PR 895 and later) with the rail team (``Team.GDA``: ``peer`` is a node
index) and deferred doorbells (post WQEs without ringing; the next flush rings
once per QP).  Every rail post here is caller-ordered: the flusher knows all
posts on its QP have returned before it flushes, so posts skip the per-post
ready mark and its system fence.  MORI with ``GdaDoorbell`` (PR 895 final)
takes that as the handle mode ``CALLER_ORDERED``; older PR 895 builds take the
per-call ``defer_doorbell`` (+ ``posted_before_flush`` when present).  See
``_gda``.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import mori.cco.device.flydsl as cco
from flydsl import expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl._mlir.dialects import rocdl as _mlir_rocdl
from flydsl.expr import gpu
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    atomic_add_agent,
    atomic_add_global_at,
    atomic_add_system,
    fence_system_acquire,
    fence_system_release,
    hw_xcc_id,
    invalidate_l1,
    load_i64_global,
    store_i32_system,
    store_i64_global_system,
)

__all__ = [
    "atomic_add_agent",
    "atomic_add_agent_acq_rel",
    "atomic_add_system",
    "atomic_add_system_acq_rel",
    "atomic_umax_agent",
    "fence_system_acquire",
    "fence_system_release",
    "load_i32_global_system",
    "load_i32_global_system_relaxed",
    "load_i32_published",
    "load_i64_global",
    "load_i64_global_agent_relaxed",
    "load_i64_global_system",
    "load_i64_global_system_relaxed",
    "spin_until_ge_i64_sleep_relaxed",
    "spin_until_ge_i64_sleep_rx",
    "spin_until_ge_i64_system_relaxed",
    "spin_until_ge_i64_system_rx",
    "store_i32_global_system_relaxed",
    "store_i32_system",
    "store_i64_global_relaxed",
    "store_i64_global_system",
    "store_i64_global_system_relaxed",
]


def _to_ptr_global(value):
    ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(value)))


def load_i32_global_system(addr_i64):
    """System-scope acquire i32 load for NIC/peer-written readiness words."""
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(32),
        _to_ptr_global(addr_i64),
        alignment=4,
        ordering=_llvm_d.AtomicOrdering.acquire,
        syncscope="one-as",
    ).result


def load_i64_global_system(addr_i64):
    """System-scope acquire i64 load for NIC/peer-written generation words.

    The rail credit/ready words are written by a remote node's RDMA, so the
    load must be system-scoped AND acquire: observing the generation has to
    publish the payload the peer wrote before it. ``one-as`` is system scope
    restricted to one address space, which is what every other system load in
    this module uses. Note that the shared
    ``communication_ops_utils.load_i64_acquire`` is, despite its name, only
    *monotonic* -- swapping it in here would silently weaken the ordering, and
    that shows up as slowly-wrong numbers rather than a crash.
    """
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(64),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.acquire,
        syncscope="one-as",
    ).result


def uncached_window_requested() -> bool:
    """Whether MORI allocates CCO windows as hipMemAllocationTypeUncached (its default;
    CCO_UNCACHED_WINDOW=0 asks for coarse-grained Pinned memory)."""
    import os

    return os.environ.get("CCO_UNCACHED_WINDOW", "1") != "0"


# In an uncached window stores bypass L2, so in-kernel handoffs of window data need only a
# store drain on the writer (the L1S protocol; MORI PR 996 relies on the same in
# EpInterNodePublishStaging). On the reader, invalidate_l1 suffices only for data it first
# reads after the wait; words this CU may already hold in L1 are read with
# load_i32_published (sc0 | sc1). A runtime can map the requested type cached
# instead (ROCm before 7.14 does, see MORI known issues 3 and 6:
# https://github.com/ROCm/mori/blob/main/.claude/skills/known-issues/SKILL.md):
# drained stores then stay in the writer XCD's L2,
# readers on other XCDs never see them, and the first forward hangs. window_bypasses_l2
# runs the L1S handoff on the window itself.
_PROBE_PAIRS = 8
# 64 KiB per writer: far below one XCD's L2, so cached stores stay there.
_PROBE_DWORDS = 16384
_PROBE_THREADS = 256
_PROBE_SPINS = 1 << 24
_PROBE_META = _PROBE_PAIRS * _PROBE_DWORDS * 4
PROBE_BYTES = _PROBE_META + _PROBE_PAIRS * 64


@flyc.kernel(
    name="megamoe_internode_l1s_probe", known_block_size=[_PROBE_THREADS, 1, 1]
)
def _l1s_probe(base: fx.Int64, result: fx.Int64):
    """CTA p < 8 writes 1 to its 64 KiB with plain stores, drains, then sets its flag;
    CTA 8 + c reads writer (c + 1) % 8 (another XCD) after the flag and an L1 drop.
    result: [stale reads, flag timeouts, same-XCD pairs]."""
    bx = fx.Int32(gpu.block_id("x"))
    tx = fx.Int32(gpu.thread_id("x"))
    writer = bx < fx.Int32(_PROBE_PAIRS)
    # Writer bx owns pair bx; reader 8 + c reads pair (c + 1) % 8.
    pair = (bx + bx // fx.Int32(_PROBE_PAIRS)) % fx.Int32(_PROBE_PAIRS)
    data = buffer_ops.create_buffer_resource_from_addr(
        base + fx.Int64(pair * fx.Int32(_PROBE_DWORDS * 4))
    )
    flag = base + fx.Int64(_PROBE_META) + fx.Int64(pair * fx.Int32(64))
    if writer:
        for i in range(tx, fx.Int32(_PROBE_DWORDS), fx.Int32(_PROBE_THREADS)):
            buffer_ops.buffer_store(fx.Int32(1), data, i)
        publish_uncached()
        gpu.barrier()
        if tx == fx.Int32(0):
            store_i32_global_system_relaxed(flag + fx.Int64(8), hw_xcc_id())
            publish_uncached()
            store_i64_global_system_relaxed(flag, fx.Int64(1))
    else:
        if tx == fx.Int32(0):
            seen = fx.Int64(load_i64_global_system_relaxed(flag))
            spins = fx.Int32(0)
            while (seen == fx.Int64(0)) & (spins < fx.Int32(_PROBE_SPINS)):
                seen = fx.Int64(load_i64_global_system_relaxed(flag))
                spins = spins + fx.Int32(1)
            if seen == fx.Int64(0):
                atomic_add_system(result + fx.Int64(4), fx.Int32(1))
            else:
                writer_xcc = fx.Int32(load_i32_global_system(flag + fx.Int64(8)))
                if writer_xcc == hw_xcc_id():
                    atomic_add_system(result + fx.Int64(8), fx.Int32(1))
        gpu.barrier()
        invalidate_l1()
        landed = fx.Int64(load_i64_global_system_relaxed(flag)) != fx.Int64(0)
        if landed:
            for i in range(tx, fx.Int32(_PROBE_DWORDS), fx.Int32(_PROBE_THREADS)):
                value = buffer_ops.buffer_load(data, i, vec_width=1, dtype=T.i32)
                if fx.Int32(value) != fx.Int32(1):
                    store_i32_global_system_relaxed(result, fx.Int32(1))


@flyc.jit
def _l1s_probe_launch(base: fx.Int64, result: fx.Int64, stream: fx.Stream):
    _l1s_probe(base, result).launch(
        grid=(2 * _PROBE_PAIRS, 1, 1), block=(_PROBE_THREADS, 1, 1), stream=stream
    )


def window_bypasses_l2(window_ptr: int, device) -> bool:
    """True when L1S handoffs complete on this CCO window (its stores bypass L2).

    Runs on the first PROBE_BYTES of a zeroed window and leaves them nonzero: the
    caller clears them. Same-XCD pairs prove nothing and only fail a probe that
    has no cross-XCD pair at all.
    """
    import torch

    result = torch.zeros(3, dtype=torch.int32, device=device)
    _l1s_probe_launch(
        window_ptr, result.data_ptr(), fx.Stream(torch.cuda.current_stream(device))
    )
    stale, timeouts, same_xcd = result.tolist()
    return stale == 0 and timeouts == 0 and same_xcd < _PROBE_PAIRS


def publish_uncached():
    """Publish this wave's earlier stores to the uncached window: wait for their completion.
    The memory clobber keeps the compiler from moving memory ops across it."""
    _llvm_d.InlineAsmOp(
        None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True
    )


# buffer_load cache_modifier, pre-gfx12 encoding: 1=sc0, 16=sc1 (the bits of
# Stage1's _WT_META stores).
RD_SYS = 17


def load_i32_published(addr_i64, index):
    """Read i32 element ``index`` of an array other GPUs publish, with sc0 | sc1.

    For words a peer writes that this CU may have loaded into L1 earlier in the
    forward (expert_tile_map, tile_expert, tile_row_*): the L1S acquire,
    invalidate_l1, does not drop such a line on gfx950, so a plain load can
    return its old value. A load with sc0 | sc1 does not use that line.
    """
    return fx.Int32(
        buffer_ops.buffer_load(
            buffer_ops.create_buffer_resource_from_addr(addr_i64),
            index,
            vec_width=1,
            dtype=T.i32,
            cache_modifier=RD_SYS,
        )
    )


def load_i32_global_system_relaxed(addr_i64):
    """Poll a peer-written atomic counter, acquiring its payload only once.

    The system scope is necessary even when the counter resides on this GPU:
    its producers are peer GPUs. A monotonic atomic load still observes their
    RMW updates. After the expected count is observed, the consuming wave must
    issue a system acquire fence before reading inbox payloads. This pairs with
    each producer's release fence and following relaxed RMW, while avoiding an
    L2 invalidation on every unsuccessful poll. Never use a plain cached load
    or an agent-scoped load for this inter-GPU handoff.
    """
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(32),
        _to_ptr_global(addr_i64),
        alignment=4,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope="one-as",
    ).result


def load_i32_global_agent_relaxed(addr_i64):
    """Read another column's GEMM2 ticket (gemm2_steal) without an RMW.

    Only a hint: the claim that follows is the RMW, so a stale value costs at
    most a ticket past the end.
    """
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(32),
        _to_ptr_global(addr_i64),
        alignment=4,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    ).result


def load_i64_global_agent_relaxed(addr_i64):
    """Read a local grid ticket without adding another contending RMW.

    Each CTA releases once through the ticket increment. After observing the
    full grid count, the caller acquires those releases before continuing.
    """
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(64),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    ).result


def load_i64_global_system_relaxed(addr_i64):
    """Poll a peer-written u64 ready word without invalidating L2 each time.

    cco's wait_ready polls with system-*acquire* semantics, and every acquire
    load carries a buffer_inv.  That is right for a single handoff and ruinous
    for a bulk wait: kernel2 checks many arrival flags per chunk from several
    CTAs, so the acquire form spends one L2 invalidation per poll to observe
    words that are almost always already set.  This is the mirror image of the
    release-store writeback below.

    Monotonic keeps the one-as scope, so a peer's write is still observed on
    every iteration; only the invalidation goes away.  The caller owns the
    ordering and MUST issue one fence_system_acquire() after the wait completes
    and before reading any payload the flag guards.
    """
    return _llvm_d.LoadOp(
        ir.IntegerType.get_signless(64),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope="one-as",
    ).result


def store_i64_global_relaxed(addr_i64, value):
    """Plain (non-atomic) i64 global store, no fence and no ordering.

    For words whose visibility is published by a later release in the same
    thread: stage1's ``expert_tile_map_ready`` generations and the stage2
    peer-address table filled before launch.
    """

    _llvm_d.StoreOp(
        value.ir_value(),
        _to_ptr_global(addr_i64),
        alignment=8,
    )


def store_i64_global_system_relaxed(addr_i64, value):
    """System-scope store with no release ordering.

    store_i64_global_system is a *release* store, and LLVM gives every one of
    those a buffer_wbl2 -- a full L2 writeback.  That is right when the store
    is what publishes the payload, and ruinous when the payload was already
    flushed by a fence the caller issued once for a whole batch.  Monotonic keeps the
    one-as scope, so the store still lands where a peer can see it, and drops
    the writeback.  The caller owns the ordering.
    """
    _llvm_d.StoreOp(
        value.ir_value(),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope="one-as",
    )


def store_i32_global_system_relaxed(addr_i64, value):
    """i32 form of :func:`store_i64_global_system_relaxed` (no writeback)."""
    _llvm_d.StoreOp(
        fx.Int32(value).ir_value(),
        _to_ptr_global(addr_i64),
        alignment=4,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope="one-as",
    )


def atomic_add_agent_deferred(addr, val):
    """Agent-scope relaxed fetch-add that LLVM waits for at its first use only.

    comm.atomic_add_agent at a uniform address is rewritten by LLVM's
    AMDGPUAtomicOptimizer into a wave scan whose result readfirstlane follows
    the atomic at once, so a claim-ahead ticket was waited on where it was
    issued (seen in the t1024 ISA) and two atomics in a row cost two round
    trips. The optimizer only handles uniform pointers: adding an opaque VGPR
    zero (asm results are divergent) keeps it off, and the atomicrmw stays a
    normal tracked VMEM op (SIInsertWaitcnts waits at the first use; spills
    of the result are inserted after that wait). An inline-asm atomic was
    tried first and is unsafe: LLVM read its result before the caller's
    explicit s_waitcnt (seen in the t128 ISA)."""
    vzero = fx.Int64(
        fx.Int32(
            _llvm_d.InlineAsmOp(
                ir.IntegerType.get_signless(32),
                [],
                "v_mov_b32 $0, 0",
                "=v",
                has_side_effects=False,
            ).result
        )
    )
    return fx.Int32(
        atomic_add_global_at(
            fx.Int64(addr) + vzero, fx.Int32(val), syncscope=fx.rocdl.SyncScope.Agent
        )
    )


def atomic_add_system_acq_rel(addr_i64, value):
    """System-scope acquire-release fetch-add used by last-arriver logic."""
    return _llvm_d.AtomicRMWOp(
        _llvm_d.AtomicBinOp.add,
        _to_ptr_global(addr_i64),
        value.ir_value(),
        _llvm_d.AtomicOrdering.acq_rel,
        syncscope="one-as",
    ).res


def atomic_umax_agent(addr_i64, value):
    """Agent-scope monotonic i32 fetch-unsigned-max (returns the old value)."""
    return _llvm_d.AtomicRMWOp(
        _llvm_d.AtomicBinOp.umax,
        _to_ptr_global(addr_i64),
        fx.Int32(value).ir_value(),
        _llvm_d.AtomicOrdering.monotonic,
        syncscope=fx.rocdl.SyncScope.Agent,
    ).res


def atomic_add_agent_acq_rel(addr_i64, value):
    """Agent-scope acquire-release fetch-add for local CTA handoff."""

    return _llvm_d.AtomicRMWOp(
        _llvm_d.AtomicBinOp.add,
        _to_ptr_global(addr_i64),
        value.ir_value(),
        _llvm_d.AtomicOrdering.acq_rel,
        syncscope=fx.rocdl.SyncScope.Agent,
    ).res


@flyc.jit
def spin_until_ge_i64_system_rx(addr_i64, expected):
    """Poll as in spin_until_ge_i64_system, using relaxed system loads without buffer_inv.
    Perform one acquire after observing the target value, before reading
    any protected data. This preserves ordering and invalidates L2 once per wait
    instead of once per polling iteration. The acquire is a system fence after
    the relaxed poll that saw the target, not a reload of the word with an
    acquire load (one dependent system-scope round trip less per wait; the
    fence emits the same s_waitcnt + buffer_inv sc0 sc1).
    """
    cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    while cur < fx.Int64(expected):
        cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    # The relaxed load that observed the release + this fence = the acquire.
    fence_system_acquire()
    return cur


@flyc.jit
def spin_until_ge_i64_system_relaxed(addr_i64, expected):
    """spin_until_ge_i64_system_rx without any acquire: for a spinning thread that
    itself issues the acquire fence next (comm.fence_system_acquire, or the wave-0
    fence of stage1's _cta_acquire when the spinner is thread 0)."""
    cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    while cur < fx.Int64(expected):
        cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    return cur


@flyc.jit
def spin_until_ge_i64_system_l1(addr_i64, expected):
    """spin_until_ge_i64_system_rx for uncached-window data: relaxed polls, then invalidate_l1
    (the guarded data never sits in L2). invalidate_l1 does not drop lines this CU already
    holds, so data the CTA may have read before the wait is loaded with load_i32_published.
    """
    cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    while cur < fx.Int64(expected):
        cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    invalidate_l1()
    return cur


@flyc.jit
def spin_until_ge_i64_sleep_rx(addr_i64, expected, sleep):
    """Poll as in spin_until_ge_i64_sleep, with one acquire fence on exit (see _system_rx)."""
    cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    while cur < fx.Int64(expected):
        _mlir_rocdl.s_sleep(sleep)
        cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    fence_system_acquire()
    return cur


@flyc.jit
def spin_until_ge_i64_sleep_relaxed(addr_i64, expected, sleep):
    """spin_until_ge_i64_sleep_rx without the acquire load on exit: for callers
    whose acquire happens elsewhere (single kernel: the per-XCD hand-off invalidate)."""
    cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    while cur < fx.Int64(expected):
        _mlir_rocdl.s_sleep(sleep)
        cur = fx.Int64(load_i64_global_system_relaxed(addr_i64))
    return cur


def ccqe_enabled() -> bool:
    """Whether MORI creates this host's ionic CQs in CCQE (collapsed) mode.

    MORI keys its own GDA bitcode on the CQ mode, but a FlyDSL kernel that
    inlined the CQ poll is cached by its name and closure, not by MORI's mode.
    A kernel compiled under the other mode polls the wrong CQ layout: it keeps
    working for a while and then hangs on a completion it misreads. So kernels
    that flush the rail carry the mode in their name.
    """
    try:
        from mori.jit.core import is_ccqe_enabled
    except ImportError:
        return False
    return bool(is_ccqe_enabled())


_WARP = cco.CoopScope.WARP
_GDA = cco.Team.GDA


def _posted_before_flush_supported() -> bool:
    try:
        from mori.cco.device.ops import GdaFlags
    except ImportError:
        return False
    return hasattr(GdaFlags, "POSTED_BEFORE_FLUSH")


# Caller-ordered posting.  Every rail QP here meets its contract (all posts on
# the QP have returned when a flush starts; only these handles touch the rail
# contexts; fewer WQEs than the SQ between flushes): stage2 k2's flushing wave
# waits for the WQE_POSTED count before it flushes, and stage1 posts a credit on
# a QP only after that QP's dispatch request has completed.  Without it a
# deferred post publishes a ready mark behind a system fence and the flush
# sweeps the marks.
_PBF = {"posted_before_flush": True} if _posted_before_flush_supported() else {}


def _doorbell_modes():
    try:
        from mori.cco.device.ops import GdaDoorbell
    except ImportError:
        return None
    return GdaDoorbell


_DOORBELL = _doorbell_modes()


def _gda(dev_comm, *, deferred=True):
    """(handle, extra per-call kwargs) for a rail post or flush.

    New MORI: the doorbell mode is the handle's (CALLER_ORDERED for the
    deferred posts and their flushes).  Older PR 895: one default handle and the
    mode as per-call flags."""
    if _DOORBELL is not None:
        mode = _DOORBELL.CALLER_ORDERED if deferred else _DOORBELL.IMMEDIATE
        return cco.DevComm(dev_comm).gda(0, doorbell=mode), {}
    if not deferred:
        return cco.DevComm(dev_comm).gda(0), {}
    return cco.DevComm(dev_comm).gda(0), {"defer_doorbell": True, **_PBF}


def _gda_flush(dev_comm):
    """Handle + kwargs for a flush that releases the caller-ordered posts."""
    if _DOORBELL is not None:
        return cco.DevComm(dev_comm).gda(0, doorbell=_DOORBELL.CALLER_ORDERED), {}
    return cco.DevComm(dev_comm).gda(0), dict(_PBF)


def _window_add_op():
    try:
        from mori.cco.device.ops import SignalOp
    except ImportError:
        return None
    return getattr(SignalOp, "WINDOW_ADD", None)


# Atomic rail flags (MORI PR 1199, ``SignalOp.WINDOW_ADD``): a ready / credit
# word on a physical rail peer is raised by an RDMA fetch-add riding the same
# QP right behind the data it publishes (or alone, on a zero-byte put, when it
# guards no data) instead of an inline RDMA WRITE of the absolute value.  RC
# executes a QP's requests in order and the responder's atomic is a PCIe
# read-modify-write of GPU memory, which cannot pass the posted data writes
# before it even with relaxed ordering on the window MRs; a flag WRITE can (see
# MORI-CCO-GUIDE "WindowSignalSet ... don't use relaxed ordering").  Every flag
# word keeps one writer, which adds (new absolute value - previous absolute
# value), so the word holds exactly the value the WRITE stored and the
# receivers' ``>=`` polls are unchanged.  The fetch-add is a non-posted
# round trip at the responder, so the atomic flags cost 4-10 us per call at
# small TPR (EP16, ROCm 7.14) and are used only where the WRITE flags are
# unsafe: with ``MORI_IB_ENABLE_RELAXED_ORDERING=1`` (relaxed-ordering window
# MRs).  Chosen once per process, on the host at import; every rank must agree.
# The WRITE flags need in-order NIC writes, so relaxed ordering without atomic
# flags (older MORI without WINDOW_ADD, or ``MORI_EP_DISABLE_RDMA_ATOMICS``,
# read as MORI reads it) is refused (check_flag_ordering).
# Virtual (same-host LSA) peers always keep the WRITE path.
def _rdma_atomics_disabled():
    """MORI_EP_DISABLE_RDMA_ATOMICS as MORI reads it (dispatch_combine_v2
    hip_backend): set, and not 0/false/off/no."""
    import os

    value = os.environ.get("MORI_EP_DISABLE_RDMA_ATOMICS", "")
    return value.lower() not in ("", "0", "false", "off", "no")


def _relaxed_ordering_enabled():
    """MORI_IB_ENABLE_RELAXED_ORDERING as MORI's rdma.cpp reads it: exactly 1."""
    import os

    try:
        return int(os.environ.get("MORI_IB_ENABLE_RELAXED_ORDERING", "")) == 1
    except ValueError:
        return False


_WINDOW_ADD = _window_add_op()
ATOMIC_FLAGS = (
    _WINDOW_ADD is not None
    and _DOORBELL is not None
    and _relaxed_ordering_enabled()
    and not _rdma_atomics_disabled()
)


def check_flag_ordering():
    """Mirror of MORI-EP's check: WRITE flags with relaxed-ordering window MRs
    are refused."""
    if _relaxed_ordering_enabled() and not ATOMIC_FLAGS:
        raise ValueError(
            "MegaMoEInternode: MORI_IB_ENABLE_RELAXED_ORDERING=1 needs the atomic rail "
            "flags (MORI WINDOW_ADD, MORI_EP_DISABLE_RDMA_ATOMICS unset): with WRITE "
            "flags and relaxed ordering a flag may become visible before its data"
        )


def plane_flag_delta(value):
    """Increment of a parity-plane flag word whose single writer stores the
    absolute ``value`` (= generation - lag, >= 0) every generation: the word
    of plane ``value & 1`` held ``value - 2`` (or its initial 0)."""
    v = fx.Int64(value)
    return (v < fx.Int64(2)).select(v, fx.Int64(2))


def store_i64_global_agent_relaxed(addr_i64, value):
    """Agent-scope monotonic i64 store (bookkeeping a later launch reloads with
    :func:`load_i64_global_agent_relaxed`, possibly on another XCD). Raw
    llvm.store as that load: FlyDSL has no atomic store with an explicit
    ordering and sync scope."""
    _llvm_d.StoreOp(
        fx.Int64(value).ir_value(),
        _to_ptr_global(addr_i64),
        alignment=8,
        ordering=_llvm_d.AtomicOrdering.monotonic,
        syncscope=fx.rocdl.SyncScope.AgentOneAs,
    )


@flyc.jit
def shadow_flag_delta(shadow_addr, value, lane):
    """Increment for a flag word whose single writer may skip generations (its
    index depends on the launch's token count): ``shadow_addr`` holds the
    absolute value last added into the word (zero with the word).  Returns
    ``value - shadow`` and records ``value``."""
    old = fx.Int64(load_i64_global_agent_relaxed(shadow_addr))
    if lane == fx.Int32(0):
        store_i64_global_agent_relaxed(shadow_addr, value)
    return fx.Int64(value) - old


@flyc.jit
def _virtual_put(
    dev_comm: fx.Int64,
    ctx: fx.Int32,
    peer: fx.Int32,
    dst_win: fx.Int64,
    dst_off: fx.Int64,
    src_win: fx.Int64,
    src_off: fx.Int64,
    nbytes: fx.Int64,
    rank: fx.Constexpr[int],
    physical_width: fx.Constexpr[int],
    aggregate: fx.Constexpr[bool],
):
    if peer // fx.Int32(physical_width) == fx.Int32(rank // physical_width):
        dst = fx.Int64(
            cco.Window(dst_win).lsa_ptr(peer % fx.Int32(physical_width), dst_off)
        )
        src = fx.Int64(
            cco.Window(src_win).lsa_ptr(fx.Int32(rank % physical_width), src_off)
        )
        lane = fx.Int32(fx.thread_idx.x) % fx.Int32(64)
        # Protocol payloads are multiples of eight bytes. Only the posting
        # wave enters; a workgroup barrier here would strand the other waves.
        # C1 bounds each registered rail window to 1 GiB. FlyDSL range uses
        # i32 counters; widen its byte offset before doing address arithmetic.
        for offset in range(lane * fx.Int32(8), fx.Int32(nbytes), fx.Int32(64 * 8)):
            value = fx.Int64(load_i64_global_agent_relaxed(src + fx.Int64(offset)))
            store_i64_global_system_relaxed(dst + fx.Int64(offset), value)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fence_system_release()
    else:
        gda, kw = _gda(dev_comm, deferred=aggregate)
        gda.put(
            peer,
            dst_win,
            dst_off,
            src_win,
            src_off,
            nbytes,
            coop=_WARP,
            team=cco.Team.WORLD,
            ctx=ctx,
            **kw,
        )


@flyc.jit
def _virtual_put_value(
    dev_comm: fx.Int64,
    ctx: fx.Int32,
    peer: fx.Int32,
    dst_win: fx.Int64,
    dst_off: fx.Int64,
    value: fx.Int64,
    rank: fx.Constexpr[int],
    physical_width: fx.Constexpr[int],
    aggregate: fx.Constexpr[bool],
):
    if peer // fx.Int32(physical_width) == fx.Int32(rank // physical_width):
        if fx.Int32(fx.thread_idx.x) % fx.Int32(64) == fx.Int32(0):
            dst = fx.Int64(
                cco.Window(dst_win).lsa_ptr(peer % fx.Int32(physical_width), dst_off)
            )
            store_i64_global_system(dst, value)
    else:
        gda, kw = _gda(dev_comm, deferred=aggregate)
        gda.put_value(
            peer,
            dst_win,
            dst_off,
            value,
            coop=_WARP,
            team=cco.Team.WORLD,
            ctx=ctx,
            **kw,
        )


@flyc.jit
def _virtual_flush_async(
    dev_comm: fx.Int64,
    ctx: fx.Int32,
    peer: fx.Int32,
    rank: fx.Constexpr[int],
    physical_width: fx.Constexpr[int],
):
    request = fx.Int64(-1)
    if peer // fx.Int32(physical_width) == fx.Int32(rank // physical_width):
        fx.rocdl.s_waitcnt(vmcnt=0)
        fence_system_release()
    else:
        gda, kw = _gda_flush(dev_comm)
        request = gda.flush_async(peer, coop=_WARP, team=cco.Team.WORLD, ctx=ctx, **kw)
    return request


@flyc.jit
def _virtual_wait(dev_comm: fx.Int64, request: fx.Int64):
    # LSA completion is ordered before its local request sentinel is returned.
    if request != fx.Int64(-1):
        gda, _ = _gda_flush(dev_comm)
        gda.wait(request, coop=_WARP)


class RailGda:
    """The (rail team, warp coop) GDA ops the kernels use.

    ``peer`` is a logical node index and ``ctx`` the QP context of this call.
    Physical nodes use ``Team.GDA`` on a ``GDA_CONNECTION_RAIL`` DevComm.
    Virtual nodes use CROSSNODE connectivity with WORLD peers; same-host
    virtual peers use LSA copies. Each logical peer maps to its aligned global
    rank with ``peer * peer_stride + peer_lane``.
    ``context_base`` reserves a distinct context range for concurrently
    executing stages; logical QP indices and scratch counters stay unchanged.
    """

    def __init__(
        self, context_base=0, *, peer_stride=1, peer_lane=0, rank=None, physical_width=0
    ):
        self.context_base = int(context_base)
        self.peer_stride = int(peer_stride)
        self.peer_lane = int(peer_lane)
        self.rank = None if rank is None else int(rank)
        self.physical_width = int(physical_width)
        if self.context_base < 0:
            raise ValueError("context_base must be non-negative")
        if self.peer_stride < 1 or not 0 <= self.peer_lane < self.peer_stride:
            raise ValueError("peer_lane must belong to the positive peer stride")
        if self.peer_stride != 1 and (
            self.rank is None
            or self.rank < 0
            or self.physical_width < self.peer_stride
            or self.physical_width % self.peer_stride
        ):
            raise ValueError("virtual GDA needs a rank and matching physical LSA width")

    @property
    def atomic(self):
        """Flags ride WINDOW_ADD (see ATOMIC_FLAGS): physical rail peers only."""
        return ATOMIC_FLAGS and self.peer_stride == 1

    def _context(self, ctx):
        return ctx if self.context_base == 0 else ctx + fx.Int32(self.context_base)

    def _peer(self, peer):
        # Keep the physical rail expression unchanged.
        return (
            peer
            if self.peer_stride == 1
            else peer * fx.Int32(self.peer_stride) + fx.Int32(self.peer_lane)
        )

    def put(
        self,
        dev_comm,
        ctx,
        peer,
        dst_win,
        dst_off,
        src_win,
        src_off,
        nbytes,
        *,
        aggregate=True,
        signal=None,
    ):
        """Post a window-to-window RDMA write to ``peer``.

        ``aggregate=True`` leaves the doorbell unrung: the transfer is only
        released by a later flush on the same ctx.  ``signal=(win, off,
        delta)`` (atomic flags only) adds ``delta`` to the peer's 8-byte word
        at ``off`` in ``win`` after the data, on the same QP.
        """
        sig = {}
        if signal is not None:
            if not self.atomic:
                raise ValueError(
                    "signal needs atomic rail flags (MORI WINDOW_ADD, physical rail)"
                )
            sig_win, sig_off, sig_val = signal
            sig = {
                "signal_op": _WINDOW_ADD,
                "signal_win": sig_win,
                "signal_off": fx.Int64(sig_off),
                "signal_val": fx.Int64(sig_val),
            }
        if self.peer_stride != 1:
            _virtual_put(
                dev_comm,
                self._context(ctx),
                self._peer(peer),
                dst_win,
                dst_off,
                src_win,
                src_off,
                nbytes,
                self.rank,
                self.physical_width,
                bool(aggregate),
            )
            return
        gda, kw = _gda(dev_comm, deferred=bool(aggregate))
        gda.put(
            self._peer(peer),
            dst_win,
            dst_off,
            src_win,
            src_off,
            nbytes,
            coop=_WARP,
            team=_GDA,
            ctx=self._context(ctx),
            **kw,
            **sig,
        )

    def add_flag(self, dev_comm, ctx, peer, win, off, delta, *, aggregate=True):
        """Atomic flag with no data to follow: a zero-byte put carrying the
        WINDOW_ADD (a CALLER_ORDERED handle has no signal())."""
        self.put(
            dev_comm,
            ctx,
            peer,
            win,
            off,
            win,
            off,
            fx.Int64(0),
            aggregate=aggregate,
            signal=(win, off, delta),
        )

    def put_value(
        self, dev_comm, ctx, peer, dst_win, dst_off, value, *, aggregate=True
    ):
        """Post an inline 8-byte write; same doorbell rule as :meth:`put`."""
        if self.peer_stride != 1:
            _virtual_put_value(
                dev_comm,
                self._context(ctx),
                self._peer(peer),
                dst_win,
                dst_off,
                value,
                self.rank,
                self.physical_width,
                bool(aggregate),
            )
            return
        gda, kw = _gda(dev_comm, deferred=bool(aggregate))
        gda.put_value(
            self._peer(peer),
            dst_win,
            dst_off,
            value,
            coop=_WARP,
            team=_GDA,
            ctx=self._context(ctx),
            **kw,
        )

    def flush_peer(self, dev_comm, ctx, peer):
        """Ring the doorbell for ctx/peer and poll its CQ to completion."""
        if self.peer_stride != 1:
            _virtual_wait(dev_comm, self.flush_async(dev_comm, ctx, peer))
            return
        gda, kw = _gda_flush(dev_comm)
        gda.flush_peer(
            self._peer(peer), coop=_WARP, team=_GDA, ctx=self._context(ctx), **kw
        )

    def flush_async(self, dev_comm, ctx, peer):
        """Ring the doorbell and return a request handle for :meth:`wait`.

        Only worth the split when real work sits between the two; stage1 does
        interleave a credit request with the original one.
        """
        if self.peer_stride != 1:
            return _virtual_flush_async(
                dev_comm,
                self._context(ctx),
                self._peer(peer),
                self.rank,
                self.physical_width,
            )
        gda, kw = _gda_flush(dev_comm)
        return gda.flush_async(
            self._peer(peer), coop=_WARP, team=_GDA, ctx=self._context(ctx), **kw
        )

    def wait(self, dev_comm, ctx, request):
        """Block until the batch named by a :meth:`flush_async` handle lands.

        The request names its own QP; ``ctx`` is accepted for symmetry.
        """
        if self.peer_stride != 1:
            _virtual_wait(dev_comm, request)
            return
        gda, _ = _gda_flush(dev_comm)
        gda.wait(request, coop=_WARP)


rail = RailGda()


@flyc.kernel(known_block_size=[64, 1, 1])
def _offer_dispatch_rows(
    dev_comm: fx.Int64, window: fx.Int64, peer: fx.Int32, offset: fx.Int64
):
    rail.put_value(dev_comm, fx.Int32(0), peer, window, offset, fx.Int64(1))
    rail.flush_peer(dev_comm, fx.Int32(0), peer)


@flyc.jit
def offer_dispatch_rows(
    dev_comm: fx.Int64,
    window: fx.Int64,
    peer: fx.Int32,
    offset: fx.Int64,
    stream: fx.Stream,
):
    _offer_dispatch_rows(dev_comm, window, peer, offset).launch(
        grid=(1, 1, 1), block=(64, 1, 1), stream=stream
    )
