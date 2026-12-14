# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Helpers shared by the two gfx1250 m32x8 FMHA prefill kernels.

``fmha_fwd_prefill_a16w16_m32x8`` (16-bit) and ``fmha_fwd_prefill_a8w8_m32x8``
(8-bit) are deliberate siblings rather than one dtype-parameterized kernel, so
most of each file is dtype-specific. What lives here is what was common to both:
lane/wave indexing and tile ordering, LDS allocation and barriers, fragment
packing, the LDS->VGPR ring, the reduction tree, the O staging manager and the
Q-tile fit search, plus the geometry and LDS constants they read.

Everything here was byte-identical in both siblings, or differed only in
spelling of the same value -- ``_o_fits`` probed the O manager as
``_DTYPE_MAP[DEFAULT_DTYPE]`` on one side and ``O_DTYPE`` on the other, both
``fx.BFloat16``; ``_m_tile_idx`` wrote ``- 1`` against ``- fx.Int32(1)``.
Generated code is byte-identical before and after the move.

Constants live here rather than in each sibling so a helper cannot drift from
the kernel that calls it -- ``_block_m`` reading a stale ``NUM_WAVES`` would be
the same class of bug as a rescale threshold that no longer matches its dtype.

``DTYPE_MAP`` names EVERY dtype either sibling can express, 8-bit and 16-bit.
It is a lookup table, not a permission list: each kernel validates against its
own ``SUPPORTED_DTYPES``, because gating on ``in DTYPE_MAP`` would let the
16-bit kernel accept ``"fp8"`` and build a kernel that reads its inputs at the
wrong width.

What is NOT here is the attention machinery itself -- the PV+QK gemm, softmax, the
prologue, both compute cores and the gemm's free-WMMA-slot scheduler -- which both
siblings share from ``fmha_fwd_prefill_m32x8_core``, nor the dtype-specific remainder
of each kernel. The buffer managers are shared separately, from
``fmha_buffer_managers``.
"""

import functools

import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import gpu as gpu_dialect
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import arith, gpu, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from aiter.jit.utils.chip_info import get_cu_num, get_lds_capacity_bytes
from aiter.ops.flydsl.kernels import buffer_ops

from .fmha_buffer_managers import (
    OManagerV1,
    OManagerV2,
    OManagerV3,
    _ir,
    _lds_ptr_b128,
)

# m32x8 geometry. Defined here rather than in each sibling so ``_block_m`` cannot
# drift from the kernel that calls it.
WAVE_SIZE = 32  # gfx1250 kernels run wave32
NUM_WAVES = 8  # "m32x8" -- 8 waves per threadgroup
BLOCK_SIZE = WAVE_SIZE * NUM_WAVES  # 256 threads
WMMA_M = 16  # query rows per WMMA tile (the "m16" in m32x8)
WMMA_N = 16  # kv rows per WMMA tile (the S^T=K@Q^T output's n_block-direction axis)
# What one WMMA occupies the SIMD for. It issues in 1 cycle and holds the pipe for the
# rest, which is the shadow anything placed in the gap after it runs under.
WMMA_ISSUE_CYCLES = 8

# IGroupLP SchedGroupMask bits (AMDGPUIGroupLP.cpp). ``v_wmma`` is matched by MFMA
# (isMFMAorWMMA) and TDM by LDSDMA. NOTE that s_wait_* is SOPP, which sets SALU=1, so a
# SALU group can swallow a wait -- that is why the ring's waits keep a hard sched_barrier
# around them and only the space BETWEEN them is described with groups.
_SG_VALU = 0x002
_SG_SALU = 0x004
_SG_MFMA = 0x008
_SG_DS_READ = 0x100
_SG_LDSDMA = 0x800
# sched_group_barrier SyncID for ring stretches. 0 belongs to _hi_tdm_pipeline's softmax
# groups; ordering is only enforced between groups sharing an id, so each stretch takes
# its own and nothing couples them.
_SG_SYNC_BASE = 1


def _lane_id():
    """Lane index within the wave (wave32), matching opus ``lane_id()``."""
    return fx.Int32(
        rocdl.mbcnt_lo(T.i32, fx.Int32(-1).ir_value(), fx.Int32(0).ir_value())
    )


def _warp_id():
    """Wave (warp) index within the workgroup, matching opus ``waveid_in_workgroup()``."""
    return fx.Int32(rocdl.wave_id())


def _block_m(num_q_tiles_per_wave):
    return WMMA_M * num_q_tiles_per_wave * NUM_WAVES


def _alloc_lds():
    """Allocate the full per-CU LDS and return its base. Called once per kernel body,
    before the warp-type dispatch, so both ``_core_attention`` traces share the single
    SharedAllocator flydsl permits; K/V, Q and the O epilogue all carve this base."""
    smem = fx.SharedAllocator().allocate(get_lds_capacity_bytes("gfx1250"))
    return fx.Int32(fx.ptrtoint(smem.peek().ptr))


def _zero_slot(base, size, num_splits, split_stride, tid):
    """Zero one K|V LDS slot: all ``num_splits`` halves, ``split_stride`` bytes apart.

    ``size`` is the whole slot in bytes. Whole rounds share one address and ride
    ds_store's immediate offset. The partial round wraps surplus lanes with ``tid % rem``
    rather than branching -- callers are module-level, where a runtime if would need its
    own ``@flyc.jit`` -- which is safe because re-zeroing is idempotent and keeps the LDS
    conflict 2-way instead of one address per wave. ``tid`` is the caller's
    workgroup-wide thread index.
    """
    half = size // num_splits
    assert half % 16 == 0, f"slot half {half}B is not a b128 multiple"
    full, rem = divmod(half // 16, BLOCK_SIZE)
    zero = fx.Vector.filled(4, 0, fx.Int32)
    for seg in range(0, num_splits * split_stride, split_stride):
        seg_base = base + fx.Int32(seg)
        ptr = _lds_ptr_b128(seg_base + tid * fx.Int32(16))
        for i in range(full):
            fx.ptr_store(_ir(zero), fx.add_offset(ptr, i * BLOCK_SIZE * 16))
        if rem:
            tail = (
                seg_base
                + fx.Int32(full * BLOCK_SIZE * 16)
                + (tid % fx.Int32(rem)) * fx.Int32(16)
            )
            fx.ptr_store(_ir(zero), _lds_ptr_b128(tail))


_S_BUFFER_WIDTHS = (16, 8, 4, 1)  # words one is_scalar buffer_load can take


def s_buffer_load(ptr, offset, size, dtype=fx.Int32, *, num_records_bytes=None):
    """``size`` ``dtype`` elements from ``ptr[offset]``, landing in SGPRs.

    Mind the units: ``offset`` (runtime) and ``size`` (compile-time) count ELEMENTS,
    ``num_records_bytes`` counts BYTES, so an N-entry ``Int32`` table bounds at ``N * 4``.
    That bound is the descriptor's: an access at or past it reads 0 instead of faulting.
    Pass it when ``offset`` can run off the table; ``None`` leaves it unbounded.

    One issue carries 1/4/8/16 words, so ``size`` is cut greedily into pieces that FIT --
    nothing past it is read. LLVM spends one ``s_add_co_i32`` per extra piece rather than
    using the SMEM immediate field (``soffset_bytes`` would ask for it, but ``is_scalar``
    rejects it). Returns a python list, indexable at trace time.
    """
    assert size >= 1, f"size must be positive, got {size}"
    assert (
        dtype.width == 32
    ), f"s_buffer_load handles 4-byte elements, got {dtype.width}"
    # kernel tensor args arrive as memrefs; get_iter is the pointer behind one.
    base = ptr if isinstance(ptr, fx.Pointer) else fx.get_iter(ptr)
    rsrc = buffer_ops.create_buffer_resource_from_addr(
        fx.Int64(fx.ptrtoint(base)), num_records_bytes=num_records_bytes
    )
    base = fx.Int32(offset)
    out, taken = [], 0
    while taken < size:
        width = next(w for w in _S_BUFFER_WIDTHS if w <= size - taken)
        word = buffer_ops.buffer_load(
            rsrc, base + taken, vec_width=width, is_scalar=True
        )
        raw = [word] if width == 1 else [Vec(word)[i] for i in range(width)]
        out += raw if dtype is fx.Int32 else [v.bitcast(dtype) for v in raw]
        taken += width
    return out


# ============================================================================
# Float helpers for the softmax hot path. Shared by the a16w16 and a8w8 cores,
# which ran identical private copies.
# ============================================================================

_FASTMATH = arith.FastMathFlags.fast
# fast-math WITHOUT reassoc: LLVM's Reassociate pass otherwise re-linearizes the sum
# tree back into a serial chain (max survives -- Reassociate ignores maxnum).
_NO_REASSOC = (
    arith.FastMathFlags.nnan
    | arith.FastMathFlags.ninf
    | arith.FastMathFlags.nsz
    | arith.FastMathFlags.arcp
    | arith.FastMathFlags.contract
    | arith.FastMathFlags.afn
)


def fmax_fastmath(a, b):
    return fx.maxnumf(a, b, fastmath=_FASTMATH)


def fadd_fastmath(a, b):
    return a.addf(b, fastmath=_FASTMATH)


def fadd_no_reassoc(a, b):
    return a.addf(b, fastmath=_NO_REASSOC)


def fsub_fastmath(a, b):
    with arith.fastmath(_FASTMATH):
        return a - b


def fmul_fastmath(a, b):
    with arith.fastmath(_FASTMATH):
        return a * b


def exp2_fastmath(x):
    return fx.exp2(x, fastmath="afn")


def _nbar_declare(count, member_cnt):
    """Declare ``count`` named barriers, ONCE per kernel at kernel-body level -- a second
    declaration renumbers the ids and silently desyncs init/join against signal/wait.
    Ids come out in declaration order starting at 1; returns them.

    Must be the dialect op, not hand-written asm: only this sets
    ``.amdhsa_named_barrier_count``, without which the barrier is never reserved out of
    the WGP's pool and may alias a co-resident workgroup's."""
    for _ in range(count):
        gpu_dialect.initialize_named_barrier(_raw(fx.Int32(member_cnt)))
    return list(range(1, count + 1))


def _nbar_join(bar):
    """Associate this wave with named barrier ``bar`` (once, after the declaring
    workgroup barrier). Inline asm because rocdl only binds the pointer form."""
    llvm_dialect.inline_asm(
        None, [], f"s_barrier_join {bar}", "", has_side_effects=True
    )


def _bare_barrier(bar=-1):
    """Rendezvous with NO memory fence, for where the barrier is only a scheduling or
    counting rendezvous. ``gpu.barrier()`` prepends ``s_wait_storecnt_dscnt 0x0``, which
    would retire a ring head issued just above it.

    ``bar`` is the barrier id as a LITERAL: -1 is the whole workgroup, >=1 selects a
    named barrier. Named ids need the barrier declared and its member count set, which
    does not compile on this FlyDSL build -- see ``_bar_arrive``.
    """
    rocdl.s_barrier_signal(bar)
    rocdl.s_barrier_wait(bar)


def _bar_arrive(bar=-1):
    """Arrive WITHOUT blocking -- the signal half of the gfx12 split barrier. The release
    still needs every member's arrival, so the matching waiter does ``_bare_barrier(bar)``
    and the counts stay balanced."""
    rocdl.s_barrier_signal(bar)


def _copy_fence(num_tensorcnt=-1, num_asynccnt=-1, num_dscnt=None):
    """``_copy_wait``, then a barrier to publish them; ``num_dscnt`` bounds in-flight LDS
    reads across it (None = gpu.barrier()'s full drain)."""
    _copy_wait(num_tensorcnt, num_asynccnt)
    # rocdl.sched_barrier(0)
    if num_dscnt is None:
        gpu.barrier()
    else:
        rocdl.s_wait_dscnt(num_dscnt)
        _bare_barrier()
    # rocdl.sched_barrier(0)


def _copy_wait(num_tensorcnt=-1, num_asynccnt=-1):
    """Retire this wave's copies to the given per-counter depths; -1 skips a counter."""
    if num_tensorcnt >= 0:
        tdm_ops.tensor_wait(num_tensorcnt)
    if num_asynccnt >= 0:
        rocdl.s_wait_asynccnt(num_asynccnt)


def _concat(parts):
    """Join a fragment's ds_load results into one WMMA operand. A pure shufflevector --
    the register allocator coalesces it into adjacent registers, so it costs no VALU."""
    cur = list(parts)
    while len(cur) > 1:
        cur = [
            cur[i].shuffle(cur[i + 1], list(range(2 * cur[i].numel)))
            for i in range(0, len(cur), 2)
        ]
    return cur[0]


def _keepalive(vals):
    """Empty side-effecting inline asm: emits no instruction but counts as a USE, so the
    operands stay live (VGPRs reserved) until this point. Load-bearing for the ring — a
    slot holding no in-flight value looks dead to regalloc, which then reclaims the pair
    the wmma just read, collapsing the WAR distance to 0 (LLVM falls back to
    ``s_wait_alu depctr_va_vdst(0)`` and the VGPR saving evaporates).

    An LDS pointer goes through ``ptrtoint`` first: inline asm takes only LLVM-compatible
    types and a ``!fly.ptr`` is not one. The cast emits no instruction -- the USE is the
    whole point."""
    ops = [_ir(fx.ptrtoint(v) if hasattr(v, "address_space") else v) for v in vals]
    llvm_dialect.inline_asm(
        None, ops, "", ",".join("v" for _ in ops), has_side_effects=True
    )


def _setprio_inc_wg(amount):
    """``s_setprio_inc_wg N`` -- adds N (2-bit, wrapping) to USER_PRIORITY of every wave
    of this WG on this SIMD, itself included. Seeded at distinct priorities, the LO/HI
    pair therefore ROTATES which half is high. Static S_SETPRIO cannot express that: it
    sets an ordering, not an alternation, and the older wave wins on the age tiebreak.
    No rocdl binding; immediate-only, so the inline-asm Lo256 cage does not apply."""
    llvm_dialect.inline_asm(
        None, [], f"s_setprio_inc_wg {amount}", "", has_side_effects=True
    )


def _fake_use(vals):
    """Keep ``vals`` live to this point via ``llvm.fake.use``, not empty inline asm."""
    for v in vals:
        op = _ir(fx.ptrtoint(v) if hasattr(v, "address_space") else v)
        llvm_dialect.call_intrinsic(None, "llvm.fake.use", [op], [], [])


def _to_vgpr(v):
    """Copy a wave-uniform i32 into a VGPR. Inline asm: rocdl exposes only the opposite
    direction (readfirstlane), and the result is caged to v0-v255."""
    return fx.Int32(
        llvm_dialect.inline_asm(
            T.i32, [_raw(v)], "v_mov_b32 $0, $1", "=v,s", has_side_effects=True
        )
    )


def _keepalive_sgpr(vals):
    """``_keepalive`` for uniform values. The wait the SMEM result needs lands HERE, not
    at the load, so placing this late is what buys the issue-to-wait distance."""
    ops = [_ir(v) for v in vals]
    llvm_dialect.inline_asm(
        None, ops, "", ",".join("s" for _ in ops), has_side_effects=True
    )


def _epi_state(*, m_list, d_list, o_list, o_lds_warp):
    """Flatten a core's finished softmax/O state into scf.if-yieldable raw values."""
    out = []
    for q_tile_idx in range(len(m_list)):
        out += [_raw(m_list[q_tile_idx]), _raw(d_list[q_tile_idx])] + [
            _raw(v) for v in o_list[q_tile_idx]
        ]
    return out + [_raw(o_lds_warp)]


def _o_pack(o_list):
    """Fold the per-d-tile O accumulators into ONE vector value."""
    cur = list(o_list)
    while len(cur) > 1:
        width = cur[0].numel
        cur = [
            cur[i].shuffle(cur[i + 1], list(range(2 * width)))
            for i in range(0, len(cur), 2)
        ]
    return cur[0]


def _o_unpack(wide, num_tiles):
    width = wide.numel // num_tiles
    return [
        schedule_bank(
            wide.shuffle(wide, list(range(i * width, (i + 1) * width))),
            bank=1,
            reason="oaccu",
        )
        for i in range(num_tiles)
    ]


def _load_seqlen_pair(ptr_tensor, idx):
    """Load the adjacent i32s ``ptr_tensor[idx:idx + 2]`` as ``(start, end)``. The
    address is uniform, so the 64-bit load should lower to one ``s_load_b64``."""
    p = fx.get_iter(ptr_tensor)
    pair = fx.ptr_load(p + fx.Int64(idx), result_type=fx.Vector.make_type(2, fx.Int32))
    return fx.Int32(pair[0]), fx.Int32(pair[1])


def _load_sink_logit(ptr_sink, q_head_idx, num_heads_q):
    """Load this lane's per-head sink logit from the 1-D fp32 ``sink[num_heads_q]`` — one
    extra ``exp(sink)`` term in the softmax denominator, in the scaled-score domain."""
    del num_heads_q  # in-bounds by construction; no buffer bounds check needed
    return fx.Float32(fx.ptr_load(fx.get_iter(ptr_sink) + fx.Int64(q_head_idx)))


def _kv_drain_depths(num_tensorcnt, num_asynccnt):
    """The same counters a steady-state fence names, but fully drained."""
    return (0 if num_tensorcnt >= 0 else -1, 0 if num_asynccnt >= 0 else -1)


def _ring_num_prefetch(num_ld, ring, ring_lag):
    """In-flight ds_load depth (NP) of a ``_ring_drive`` with this geometry. A tile that
    fits in the ring never wraps, so nothing is refilled and the WAR lag buys nothing --
    prefetch it whole. Only a wrapping ring pays for lag."""
    if num_ld <= ring:
        return num_ld
    return ring - 2 * ring_lag


def _ring_drive(
    *,
    widths,
    emit,
    consume,
    ring,
    ring_lag,
    head=None,
    dies=None,
    tap=None,
    user_data=None,
    refill_burst=0,
    wmma_cycles=WMMA_ISSUE_CYCLES,
    unfence=False,
    describe=False,
):
    """Drive a fully-unrolled LDS->VGPR ring feeding a WMMA stream.

    ``widths[i]`` is how many ds_loads fragment ``i`` is built from -- 2 where one load
    covers half a 32-byte operand (b128), 4 where it covers a quarter (8-bit V, whose
    transpose load is the half-width ``tr8_b64``). ``emit(j)`` emits ds_load ``j`` of the
    flat stream; ``consume(i, *parts)`` emits fragment ``i``'s WMMA chain. Only ``ring`` loads are live at once and
    ``NP = ring - 2*lag`` are in flight, so a refill targets slots last read ``lag``
    fragments ago -- trading pipeline depth for WAR distance at fixed VGPR cost. Refills
    are hoisted ABOVE the wmma, which is what keeps the ring from reintroducing the
    wmma->ds_load issue bubble a burst-everything prefetch avoids.

    ``tap(w, prev_cycles, next_cycles, user_data)`` is called in EVERY inter-WMMA gap,
    ``w`` counting the gaps from 0 across the whole stream. The ring decides when it is
    OWED a refill but not where it goes: it offers the burst to the tap as
    ``user_data["ring_due"]`` (None in a gap it owes nothing), and the tap chooses -- issue
    the ring's loads, issue work of its own, or leave the gap empty. With no tap the ring
    simply does its own work, which is the placement every measurement here was made
    against. Placement is by source order, so a tap costs the ring no fence or wait depth.

    ``wmma_cycles`` is what one WMMA occupies the SIMD for; the tap gets it for the WMMA
    on each side of the gap, so it can size the work it hides there.

    ``unfence`` drops the per-WMMA ``sched_barrier`` inside a stretch and lets the
    scheduler place the stream. The fences at the stretch's ends stay, so the waits keep
    their meaning. Measured a WIN on its own: -0.60% on case 51, 184 fewer instructions
    and 10 fewer VGPR, with VOPD packing INTACT.

    ``describe`` additionally emits a ``sched_group_barrier`` description of the stretch.
    It requires ``unfence`` (a fence would block the reordering it asks for) and is the
    only way to hoist a tap's SALU across the WMMA ahead of it, since every one of those
    SALU feeds the issue that reads them and so cannot move the other way. Measured a LOSS
    (+0.7%): handing the region to IGroupLP breaks VOPD pairing in softmax and inflates
    waitcnt, for more than the bubble it removes.

    Under ``refill_burst`` the ring hands ``consume`` an ``after_first`` callback and
    expects it to be invoked once its FIRST wmma has been emitted; that is where the
    burst is issued.

    ``head`` optionally adopts an already-issued NP-deep prefetch (the PV case hoists it
    above softmax so the LDS latency hides under the softmax VALU). A tile of at most
    ``ring`` loads degenerates to that burst form (see ``_ring_num_prefetch``), as does
    ``lag=0`` with ``ring >= 2*num_frag``.

    ``refill_burst`` batches refills: instead of topping the ring up every fragment (2
    loads, which costs one s_set_vgpr_msb toggle OUT to the load bank and back IN for the
    wmma), defer until at least this many loads are owed and issue them in one run, so one
    toggle pair covers the whole burst. 0 keeps the per-fragment cadence. Must be <= NP or
    a fragment could reach its wait before its own loads are issued. Measured on case 51:
    4 is an interior optimum (1 and 2 are +1.5%, 6 and 10 worse).

    The per-fragment ``s_wait_dscnt`` STAYS, even though bursting leaves it in gaps that
    issue nothing: collapsing it to one stricter wait per run was measured 0.6% SLOWER on
    case 51. It is already satisfied where it sits, so it costs an issue slot; the coarse
    form costs a real stall.

    ``dies(i)`` optionally names values *other* than the ring pair whose last read is
    fragment ``i`` -- the B operands, which the ring does not own. Without it those
    registers fall free the instant their last wmma issues and the next refill grabs them
    at a WAR distance of one VALU, instead of the ``2*rel`` the ring pairs enjoy.
    """
    num_frag = len(widths)
    starts = [0]
    for w in widths:
        starts.append(starts[-1] + w)
    num_ld = starts[-1]
    num_prefetch = _ring_num_prefetch(num_ld, ring, ring_lag)
    ring = min(ring, num_ld)
    assert (
        num_prefetch > 0
    ), f"ring={ring} too small for lag={ring_lag} (NP={num_prefetch})"
    assert refill_burst <= num_prefetch, (
        f"refill_burst={refill_burst} over NP={num_prefetch}: a fragment could reach its "
        f"s_wait_dscnt before its own loads are issued"
    )

    def _waitn(n):
        # Unconditional: this is the stretch boundary, and the wait's depth is only
        # meaningful where it stands.
        rocdl.sched_barrier(0)
        rocdl.s_wait_dscnt(max(n, 0))
        rocdl.sched_barrier(0)

    def _fence():
        """Pin by source order. Suppressed under ``unfence``, which hands placement inside
        the stretch to the scheduler."""
        if not unfence:
            rocdl.sched_barrier(0)

    a = [None] * ring
    if head is not None:
        assert (
            len(head) == num_prefetch
        ), f"head has {len(head)} loads, expected NP={num_prefetch}"
        for i, v in enumerate(head):
            a[i] = schedule_bank(v, bank=1, soft=True, reason="ring_frag")
    else:
        for i in range(num_prefetch):
            a[i] = schedule_bank(emit(i), bank=1, soft=True, reason="ring_frag")
            rocdl.sched_barrier(0)
        rocdl.sched_barrier(0)  # pin the num_prefetch-deep burst above the stream

    issued = num_prefetch
    held = []  # held[i] = the loads fragment i read; released rel fragments later
    rel = (
        ring_lag + 1
    )  # refill is hoisted, so hold one fragment PAST the refill of that slot

    def _refill(upto):
        nonlocal issued
        while issued < min(upto, num_ld):
            a[issued % ring] = schedule_bank(
                emit(issued), bank=1, soft=True, reason="ring_frag"
            )
            _fence()
            issued += 1
            _group(_SG_DS_READ, 1)

    def _release(i):
        j = i - rel
        if j >= 0 and held[j] is not None:
            # Fenced: the release point IS the WAR distance the refill below gets
            # measured against, so the scheduler must not slide a ds_load above it
            # or the keepalive below one.
            _fence()
            _keepalive(held[j])  # regs read by fragment j die HERE, not at the wmma
            _fence()
            held[j] = None
            _group(_SG_VALU, 1)

    wmma_index = 0
    groups = []  # (mask, count) describing the stretch being emitted

    def _group(mask, count):
        """Append to the stretch's description. Consecutive same-class groups merge, which
        is what IGroupLP expects -- a run of four SALU is one [SALU x4], not four [SALU x1]."""
        if not describe or not count:
            return
        if groups and groups[-1][0] == mask:
            groups[-1][1] += count
        else:
            groups.append([mask, count])

    def _boundary(due, refilling=True):
        """One inter-WMMA gap. Returns True if anything was emitted into it, which is what
        tells the caller whether the gap needs a ``sched_barrier`` to pin it.

        ``refilling`` is False once the ring has issued its last load; a tap uses it to
        find the first gap past which no more ds_loads enter the wmma stream."""
        nonlocal wmma_index
        w = wmma_index
        wmma_index += 1
        _group(_SG_MFMA, 1)
        if tap is None:
            if due is None:
                return False
            due()
            return True
        user_data["ring_due"] = due
        # LIVE, not the fragment's entry value. The burst for this fragment is placed by
        # the tap in gap 0, so ``issued`` is already final by gap 1; re-reading it lets a
        # duty gated on "the ring is done refilling" land ONE wmma after the last ds_load
        # instead of waiting for the next fragment's first gap.
        user_data["ring_refilling"] = issued < num_ld
        user_data["emitted"] = False
        user_data["groups"] = []
        tap(w, wmma_cycles, wmma_cycles, user_data)
        for _mask, _count in user_data["groups"]:
            _group(_mask, _count)
        return bool(user_data["emitted"])

    def _record(i, parts):
        vals = list(parts) if parts is not None else []
        if dies is not None:
            vals.extend(dies(i))
        held.append(tuple(vals) if vals else None)

    # Fragment runs between refills -- one STRETCH per burst. The ring takes a single
    # s_wait_dscnt at the head of each instead of one per fragment: a fence at every
    # fragment head leaves the schedule only ``wmma_per_frag`` wmma to work in, which is
    # not enough span to hide a descriptor chain. The ring's refill cadence is a pure
    # function of the counters, so the stretch boundaries are known here by replaying it.
    stretches = []
    _sim, _first = num_prefetch, 0
    for i in range(num_frag):
        _t = starts[i + 1] + num_prefetch
        if not refill_burst or _t - _sim >= refill_burst or _t >= num_ld:
            if i > _first:
                stretches.append((_first, i - 1))
                _first = i
            _sim = min(_t, num_ld)
    stretches.append((_first, num_frag - 1))

    def _ring_fragment(i):
        nonlocal issued
        _release(i)
        refilling = issued < num_ld
        _target = starts[i + 1] + num_prefetch
        _do_refill = issued < num_ld and (
            not refill_burst
            or _target - issued >= refill_burst
            or _target >= num_ld
        )
        parts = tuple(a[(starts[i] + k) % ring] for k in range(widths[i]))
        _fence()
        if _do_refill and refill_burst:
            # The burst belongs INSIDE the wmma stream rather than ahead of it: a wmma owns
            # the SIMD for 8 cycles but issues in 1, so the loads ride its shadow and the
            # fragments after it stay clean. ``parts`` is already captured, so the refill
            # cannot alias what this fragment reads, and the WAR distance only grows. The
            # ring owes it from this fragment's FIRST gap; the tap places it.
            _due = lambda: _refill(_target)  # noqa: E731
            consume(
                i,
                *parts,
                boundary=lambda q: _boundary(_due if q == 0 else None, refilling),
            )
        else:
            if _do_refill:
                _refill(_target)
            consume(i, *parts, boundary=lambda q: _boundary(None, refilling))
        _fence()
        # Past the last refill nothing can clobber the slots, so holding them buys nothing.
        _record(i, parts if (ring_lag and refilling) else None)

    for _stretch, (_first, _last) in enumerate(stretches):
        # ONE wait for the whole stretch, at the depth its LAST fragment needs, so every
        # fragment in it is covered where it stands. Measured against what is already
        # outstanding: everything issued past the end of the stretch may still be in
        # flight, and the refills inside it only add younger loads.
        _waitn(issued - starts[_last + 1])
        del groups[:]
        for i in range(_first, _last + 1):
            _ring_fragment(i)
        # The description goes AFTER the instructions it describes, per the intrinsic's
        # "applies to the code that precedes it".
        #
        # ITS OWN SyncID. Order is enforced between groups with MATCHING SyncID, and the
        # scheduling region is the whole basic block (sched_barrier adds DAG edges, it
        # does not split the region -- isSchedulingBoundary only breaks at terminators and
        # labels). So a shared id does not give one constraint per stretch, it gives ONE
        # ordering spanning the entire unrolled body -- softmax included, and colliding
        # with _hi_tdm_pipeline, which uses id 0. Numbering from 1 keeps each stretch
        # independent and leaves 0 to softmax.
        _sync = _SG_SYNC_BASE + _stretch
        for _mask, _count in groups:
            rocdl.sched_group_barrier(_mask, _count, _sync)

    for p in held:
        if p is not None:
            _keepalive(p)


def permute_xor(v, mask, width):
    """``v`` from lane ``l ^ mask`` within each ``width``-lane group; both are inline
    constants, so ``v_permlane_xor_b32`` reads no SGPR.

    Not ``fx.shuffle_xor``, which lowers to a ``ds_bpermute_b32`` chain."""
    return fx.Float32(
        llvm_dialect.call_intrinsic(
            T.f32,
            "llvm.amdgcn.permlane.xor",
            [_raw(v), _raw(fx.Int32(mask)), _raw(fx.Int32(width))],
            [],
            [],
        )
    )


def _tree_reduce_multi(lists, combine3, combine2):
    """Balanced 3-way tree reduction of num_q_tiles independent lists in lockstep, one result each.
    Critical path ~ceil(log3(N)) vs N-1 for a left-fold, and op3 = nested op2 so the
    backend fuses it (v_max3_f32 for max). Layers are emitted POSITION-MAJOR across the
    lists, putting the num_q_tiles independent ops adjacent in the IR so the backend can dual-issue
    them and hide one row's cross-lane latency behind the other's work."""
    curs = [list(v) for v in lists]
    while max(len(c) for c in curs) > 1:
        nxts = [[] for _ in curs]
        idxs = [0] * len(curs)
        while any(idxs[k] < len(curs[k]) for k in range(len(curs))):
            for k in range(len(curs)):
                cur, i, n = curs[k], idxs[k], len(curs[k])
                if i >= n:
                    continue
                if n - i >= 3:
                    nxts[k].append(combine3(cur[i], cur[i + 1], cur[i + 2]))
                    idxs[k] += 3
                elif n - i == 2:
                    nxts[k].append(combine2(cur[i], cur[i + 1]))
                    idxs[k] += 2
                else:
                    nxts[k].append(cur[i])
                    idxs[k] += 1
        curs = nxts
    return [c[0] for c in curs]


def schedule_bank(value, bank=0, soft=False, reason=None):
    """gfx1250 VGPR bank hint: ask the allocator to place ``value`` in ``bank``."""
    if schedule_bank.initialized is False:
        try:  # gfx1250 VGPR bank hint; absent on older FlyDSL
            from flydsl.expr.rocdl import schedule_bank as func
        except ImportError:  # pragma: no cover
            func = None
        schedule_bank.func = func
        schedule_bank.initialized = True

    reasons = {
        "oaccu": True,
        "ring_frag": True,
        "ring_lds_addr": False,
    }
    func = schedule_bank.func
    if func and (reason not in reasons or reasons[reason]):
        try:
            return func(value, bank, soft)
        except Exception:  # noqa: BLE001 - any binding failure degrades to identity
            schedule_bank.func = None
    return value


# Q/K/V element types across both siblings. The map is shared so a dtype name means the
# same thing in each; what a given kernel actually SERVES is its own SUPPORTED_DTYPES,
# never this map's keys -- gating on `in DTYPE_MAP` would let the 16-bit kernel accept
# "fp8" and build a kernel that reads its inputs at the wrong width.
DTYPE_MAP = {
    "bf16": fx.BFloat16,
    "fp16": fx.Float16,
    "fp8": fx.Float8E4M3FN,
    "bf8": fx.Float8E5M2,
}
TORCH_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp8": torch.float8_e4m3fn,
    "bf8": torch.float8_e5m2,
}

# LDS budget for the 16-chunk map both siblings share: 16 x 20 KB = the whole 320 KB
# budget, 4 K|V slots x 2 split halves x (K,V). Q and O each stage ONE whole chunk per
# wave. 20 KB rather than the 18 KB the widest tile needs: it is what keeps every tile's
# two n_block halves in different 64 KB LDS segments once the chunks straddle those
# boundaries. The per-kernel maps are in each sibling's header comment.
LDS_CHUNK_BYTES = 20 * 1024
LDS_QO_BYTES = LDS_CHUNK_BYTES
# O per-wave ceiling. Capacity alone is now LDS_QO_BYTES, which would newly admit
# v_hdim 256 at BLOCK_M 256 (16896 B/wave) -- the 12-chunk map rejected that only because
# two waves shared one 26 KB chunk. Doubling BLOCK_M for v_hdim 256 is a DISPATCH change
# that has never been measured, so keep the old effective bound here; raise it to
# LDS_QO_BYTES to unlock it deliberately.
_O_MAX_WARP_BYTES = 9 * 1024
O_VARIANT = "v2"
NUM_Q_TILES_CHOICES = (1, 2)

# O stages through LDS as a 2-byte element in both siblings -- a16w16's O follows its
# bf16/fp16 input, a8w8 always writes bf16 -- and the staging size depends only on the
# element width, so one probe type answers the fit question for both.
_O_PROBE_DTYPE = fx.BFloat16


def _o_manager(*, v_hdim, gqa_ratio, num_q_tiles_per_wave, elem_dtype):
    """The O epilogue's LDS staging manager, plus the clearance check both cores need.

    Each wave owns a whole LDS_CHUNK_BYTES chunk, so the fit is a plain per-wave bound;
    ``_O_MAX_WARP_BYTES`` holds it below raw capacity on purpose."""
    _o_manager_cls = {"v1": OManagerV1, "v2": OManagerV2, "v3": OManagerV3}[O_VARIANT]
    o_mgr = _o_manager_cls(
        v_hdim=v_hdim,
        gqa_ratio=gqa_ratio,
        num_waves=NUM_WAVES,
        q_tiles_per_wave=num_q_tiles_per_wave,
        elem_dtype=elem_dtype,
    )
    assert o_mgr.warp_lds_size_in_byte() <= _O_MAX_WARP_BYTES, (
        f"O per-wave {o_mgr.warp_lds_size_in_byte()}B over the "
        f"{_O_MAX_WARP_BYTES}B per-wave bound"
    )
    return o_mgr


@functools.cache
def _o_fits(v_hdim, gqa_ratio, num_q_tiles_per_wave):
    try:
        _o_manager(
            v_hdim=v_hdim,
            gqa_ratio=gqa_ratio,
            num_q_tiles_per_wave=num_q_tiles_per_wave,
            elem_dtype=_O_PROBE_DTYPE,
        )
    except AssertionError:
        return False
    return True


def supported_num_q_tiles(gqa_ratio, v_hdim=None):
    """The num_q_tiles choices whose packed-row tile never splits a head group and
    whose O epilogue staging fits its LDS chunk at ``v_hdim`` (256 fits one tile
    only). ``v_hdim=None`` skips the LDS check.

    ``_pick_num_q_tiles`` picks only from these, so a ratio is servable as long as ONE
    choice packs it -- gqa 48 straddles at rows_per_warp 32 but fits inside a group at 16.
    """
    return tuple(
        n
        for n in sorted(NUM_Q_TILES_CHOICES)
        if (gqa_ratio % (WMMA_M * n) == 0 or (WMMA_M * n) % gqa_ratio == 0)
        and (v_hdim is None or _o_fits(v_hdim, gqa_ratio, n))
    )


def supports_gqa_ratio(gqa_ratio, v_hdim=None):
    """True when some BLOCK_M can tile this ratio; the routers gate on it."""
    return bool(supported_num_q_tiles(gqa_ratio, v_hdim))


def _pick_num_q_tiles(num_kv_heads, batch, max_seqlen_q, gqa_ratio, v_hdim):
    """Smallest Q tile whose grid still fits one workgroup wave; the largest otherwise."""
    rows = int(max_seqlen_q) * int(gqa_ratio)
    per_tile = int(num_kv_heads) * int(batch)
    NUM_WGS_PER_CU = 1  # the >256 KB LDS footprint pins occupancy at one WG per CU
    resident = get_cu_num() * NUM_WGS_PER_CU
    ok = supported_num_q_tiles(gqa_ratio, v_hdim)
    for num_tiles in ok:
        block_m = _block_m(num_tiles)
        if ((rows + block_m - 1) // block_m) * per_tile <= resident:
            return num_tiles
    return max(ok)


# Causal work grows with the M index, so dispatch the heavy tiles first.
REVERSE_M_ORDER = True


def _m_tile_idx():
    x = fx.Int32(gpu.block_id("x"))
    if REVERSE_M_ORDER:
        x = fx.Int32(gpu.grid_dim.x) - 1 - x
    return x


def _packed_tile_indices(gqa_ratio, warp_idx, lane_idx, num_q_tiles_per_wave):
    """Map this lane's rows in the packed ``(seq, q_head_in_group)`` tile to global
    indices: ``(kv_head, q_head_idx, seq_idx)``, the latter two length-num_q_tiles lists (one per
    q-WMMA-tile this wave owns, num_q_tiles = num_q_tiles_per_wave).

    block_id y is the kv_head; block_id x tiles that head's ``(seq, q_head_in_group)``
    plane, with ``q_head_in_group`` the fast axis so the ``% / //`` use the small (often
    power-of-two) ``gqa_ratio``. The num_q_tiles tiles a wave owns are contiguous.
    """
    kv_head = fx.Int32(gpu.block_id("y"))
    warp_row0 = _m_tile_idx() * _block_m(num_q_tiles_per_wave) + warp_idx * (
        num_q_tiles_per_wave * WMMA_M
    )
    q_head_idx = []
    seq_idx = []
    for q_tile_idx in range(num_q_tiles_per_wave):
        row_idx = warp_row0 + q_tile_idx * WMMA_M + lane_idx % WMMA_M
        q_head_idx.append(kv_head * gqa_ratio + row_idx % gqa_ratio)
        seq_idx.append(row_idx // gqa_ratio)
    return kv_head, q_head_idx, seq_idx


def _wg_kv_span(
    *, n_block, mask_right, gqa_ratio, num_q_tiles_per_wave, q_len, kv_len, window_right
):
    """This WG's KV band: (m_tile_idx, causal_off, kv_len_wg, num_tiles).

    A query at seq s attends [s+causal_off-window_left, s+causal_off+window_right] with
    causal_off = kv_len-q_len; mask_right clips kv_len_wg to the WG's max query's
    attend-limit so no tile runs fully past the band. num_tiles is also the one-KV-tile
    dispatch predicate, so it is computed here once and shared with the kernel entry."""
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    m_tile_idx = _m_tile_idx()
    causal_off = kv_len - q_len
    if mask_right:
        wg_max_seq = (
            m_tile_idx * fx.Int32(BLOCK_M) + fx.Int32(BLOCK_M - 1)
        ) // fx.Int32(gqa_ratio)
        wg_max_seq = fx.min(wg_max_seq, q_len - fx.Int32(1))
        kv_len_wg = wg_max_seq + causal_off + window_right + fx.Int32(1)
        kv_len_wg = fx.min(kv_len_wg, kv_len)
        kv_len_wg = fx.max(kv_len_wg, fx.Int32(1))
    else:
        kv_len_wg = kv_len
    return m_tile_idx, causal_off, kv_len_wg, fx.ceildiv(kv_len_wg, fx.Int32(n_block))


# ============================================================================
# KV addressing policies -- where a tile's rows come from. Dtype-agnostic, so the
# a16w16 and a8w8 cores share them.
# ============================================================================


class PagedSpec:
    """The paged KV pool as the entry sees it; ``page_size`` compile-time, rest runtime."""

    __slots__ = (
        "num_page_entries",
        "num_pool_rows",
        "page_base",
        "page_size",
        "ptr_page_indices",
    )

    def __init__(
        self, *, ptr_page_indices, num_page_entries, page_base, page_size, num_pool_rows
    ):
        self.ptr_page_indices = ptr_page_indices
        self.num_page_entries = num_page_entries
        self.page_base = page_base
        self.page_size = page_size
        self.num_pool_rows = num_pool_rows


class _ContiguousKVPolicy:
    """Tile index -> K/V descriptor for a dense band. The core reads tile positions
    through this so paging can swap it out; softmax positions, masking and the slot
    rotation stay addressing-agnostic."""

    def __init__(self, *, tile_row0, kv_valid, row_base):
        self.tile_row0 = tile_row0
        self.kv_valid = kv_valid
        self.row_base = row_base

    num_state_slots = 0
    _index_lead = 1  # no state; present so the seed arithmetic is policy-agnostic

    def indices(self, carried):
        return None

    def advance(self, tile_idx):
        return []

    def indices_for(self, tile_idx):
        return None

    def init_state(self, first_tile_idx):
        return []

    def desc_kwargs(self, page_indices):
        return {}


class _PagedKVPolicy:
    """Tile index -> K/V descriptor for a PAGED pool. ``row_base`` is 0: positions stay
    sequence-relative and the page table supplies the pool row. ``prepare`` is the one
    memory op (the SGPR load of this band's pages); the descriptor build stays pure."""

    def __init__(
        self,
        *,
        tile_row0,
        kv_valid,
        ptr_page_indices,
        num_page_entries,
        page_base,
        page_size,
        num_pool_rows,
        producer_warp,
        num_producer_warps,
        n_block,
        index_lead=1,
    ):
        self.tile_row0 = tile_row0
        self.kv_valid = kv_valid
        # How many tiles past ``prefetch_tile_idx`` a body loads indices for. 1 when the
        # descriptor is built in the body that issues it; 2 when the build runs a body
        # early (PVQK_TDM_CARRY), because then the build consumes indices one tile further
        # ahead. The DEPTH changes, not the slot count -- still one generation carried, so
        # the carry costs no extra SGPR even at page_size 1.
        self._index_lead = index_lead
        # sequence-relative: the page table supplies the pool row
        self.row_base = fx.Int32(0)
        self._ptr_page_indices = ptr_page_indices
        self._num_page_entries = num_page_entries
        self._page_base = page_base
        self._page_size = page_size
        self._num_pool_rows = num_pool_rows
        self._producer_warp = producer_warp
        num_rows = n_block // num_producer_warps
        assert page_size & (page_size - 1) == 0, "page_size must be a power of two"
        self._num_rows = num_rows
        self._log2_page = page_size.bit_length() - 1
        # bands start at a multiple of num_rows, so this keeps them from straddling
        assert (
            num_rows % page_size == 0 or page_size % num_rows == 0
        ), f"band of {num_rows} rows and page_size {page_size}: one must divide the other"
        self._num_pages = max(1, num_rows // page_size)
        # Distance-2 index prefetch. The descriptor BUILD consumes these and is hoisted
        # above the drain, so loading them in the same body would put s_wait_kmcnt right
        # on the dependency. Carrying widens a live range instead of adding one -- a
        # band's indices die at its build -- so it stays affordable at the widest case,
        # num_rows of them at page_size 1.
        self.num_state_slots = self._num_pages
        # Sentinel for dead rows: the sequence's first token, whose page is referenced
        # by construction (pool row 0's may not be, and NaN there reaches O).
        self._sentinel_row = s_buffer_load(
            ptr_page_indices, page_base, 1, num_records_bytes=num_page_entries * 4
        )[0] * fx.Int32(page_size)

    def _load(self, tile_idx):
        band_tok0 = self.tile_row0(tile_idx) + self._producer_warp * fx.Int32(
            self._num_rows
        )
        slot0 = self._page_base + (band_tok0 >> fx.Int32(self._log2_page))
        return s_buffer_load(
            self._ptr_page_indices,
            slot0,
            self._num_pages,
            num_records_bytes=self._num_page_entries * 4,
        )

    def indices(self, carried):
        """This tile's page indices, loaded a body ago."""
        return [fx.Int32(c) for c in carried]

    def advance(self, tile_idx):
        """Start the next body's load. Nothing in THIS body consumes it, so the caller
        places it wherever the kmcnt wait is cheapest."""
        return self._load(tile_idx + fx.Int32(self._index_lead))

    def indices_for(self, tile_idx):
        """Direct load, for the prologue's own start descriptor -- there is no earlier
        body to have carried it."""
        return self._load(tile_idx)

    def init_state(self, first_tile_idx):
        return self._load(first_tile_idx)

    def desc_kwargs(self, page_indices):
        return {
            "page_indices": page_indices,
            "page_size": self._page_size,
            "num_pool_rows": self._num_pool_rows,
            "sentinel_row": self._sentinel_row,
        }


def _is_paged_layout_supported(k, v, kv_indptr, kv_page_indices, kv_last_page_lens):
    """The page pool and its metadata, as the gather loader needs them."""
    if k.dim() != v.dim() or k.dim() not in (3, 4):
        return False
    # Launch geometry and the pool row count come from K alone, and the V view is built
    # with K's row count, so a V pool with fewer blocks, a smaller page or fewer heads
    # reads the wrong rows and runs off the end. hdim may still differ between them.
    if k.shape[:-1] != v.shape[:-1]:
        return False
    meta = (kv_indptr, kv_page_indices, kv_last_page_lens)
    if any(t is None for t in meta) or any(t.dtype != torch.int32 for t in meta):
        return False
    if kv_page_indices.stride(-1) != 1:
        return False
    page_size = 1 if k.dim() == 3 else k.shape[1]
    if page_size & (page_size - 1):
        return False
    # the token-row view the gather addresses only exists when pages are contiguous
    if k.stride(0) != page_size * k.stride(-3) or v.stride(0) != page_size * v.stride(
        -3
    ):
        return False
    if k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    return k.shape[0] * page_size < 2**31
