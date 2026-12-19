# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Protocol adapted from AITER ``mega_moe_small_m.py`` (ROCm/aiter#7788).
"""Fused expert-parallel MoE layer of a gate-only ReLU² MoE with a per-expert output RMSNorm: dispatch, GEMM1 (+ ReLU²
+ MXFP8 quant), GEMM2 and a normalizing combine in one persistent launch per rank (MXFP8 x MXFP4 on the gfx950 scaled
MFMA, H 8192, I 4096, ``epr`` local experts, top 8).

The tile bodies, quantization and counter handshakes are those of amd-kernels'
``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``; the symmetric-heap protocol (expert-owner row push, source arrival
flags, combine by peer writes) is that of its ``moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8``, after ROCm/aiter#7788
(``mega_moe_small_m.py``), here with per-source record segments, pushed record counts and dispatch-group counters. Host side:
``aiter.ops.flydsl.fused_ep_moe_relu2_norm``.

Memory (per rank: a hipMalloc pool mapped on every peer by IPC, ``pool_layout``, and uncached control words): a receive
arena with one fp8 row (+ e8m0 scales) per (source rank, token), written once per destination rank that owns an expert
of the token; per (local expert, source rank) a segment of ``TM`` 8-byte route records ``(row | slot << 24, weight)``
that the source fills from a local slot counter, and every source's record count per expert (``cnts``); the combine
inbox ``[token, slot, 8192]`` bf16 that the peers' GEMM2 tiles write, and beside it one FP32 square sum per (token, slot,
``PW`` columns); per-source arrival flags and finish counters.

One call, per rank: workgroup ``nd`` counts the rank's routes per global expert, writes the counts into every owner's
``cnts`` and stores the rank's arrival flag into every rank's control words; workgroups ``[0, nd)`` dispatch their
tokens (the last wave writes the records while the other waves quantize the tokens and push the rows) in dispatch
groups: a (token, rank) row in the group of the lowest local expert it serves there, so an owner's experts of group g
have all their rows once every rank's workgroups passed g (a monotonic per-group counter on every rank). All ``nw``
workgroups wait for the count flags of all ranks (early: no row needed), scan the counts into a block table in LDS and
pop work items, each from the queue of its workgroup's XCD (a die keeps the same weight slices in its L2): GEMM1 tiles
of the first blocks, then each block's GEMM1 tiles interleaved with the GEMM2 tiles of a block ``LAG_WAVES`` waves
earlier (a GEMM2 tile waits for its block's GEMM1 tiles), so the returns spread over the whole GEMM phase; an item
first waits for its expert's dispatch group, so GEMM1 runs under the dispatch. A GEMM2 tile stages its unweighted bf16
rows in LDS and stores them in 16-byte write-through stores into the token owner's inbox, with each row's square sum
per ``PW`` columns; the last block adds 1 to this rank's finish counter on every rank. Each workgroup then reduces its
tokens once every rank's finish counter arrived: a slot's row partials summed in column order give its rstd, the slot
is normalized with its expert's scale (a table of every global expert's scales on every rank, as the token owner reads
it), weighted with the token's route weight and summed in slot order, one bf16 rounding, no atomics into outputs. The
last workgroup to retire resets the counters. A call ends only after every rank's GEMM2 finished; every cross-rank
store is a system-scope write-through store whose completion is waited for before its flag.

Forward progress: no wait depends on a workgroup of the launch being resident, since the grid need not be (the
512-workgroup tiers never are; another kernel may hold CUs or whole XCDs). The count tables alternate by call parity,
so a workgroup that starts after its rank's items reads its own call's counts while a faster peer pushes the next
call's. Every local role (dispatch, count, and the finish post of a rank with no blocks) is taken by an epoch-tagged
exchange, by its own workgroup at entry or, after ``help_polls`` polls of the arrival wait, by the waiter, which runs
it; no workgroup starts an item before every local role is taken, and a taken role runs to its end without waiting. A
GEMM2 tile whose READY wait lasts ``help_polls`` polls loads nothing of its block's activations, stores nothing and is
held back; its workgroup, and one whose finish wait lasts as long, then pops the lowest unpopped item of any XCD's
queue (a queue of an XCD without a resident workgroup) and retries held-back items once the queues are drained. Waits
on another rank stay waits: that rank's own resident workgroups do its work the same way, so every launch completes
while any one workgroup per rank runs. Uncontended nothing changes but the polls' counters: no role changes hands and
no item leaves its XCD's queue.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops, communication_ops_utils

H, I, E, TOPK = (
    8192,
    4096,
    32,
    8,
)  # E: the default local expert count (EPLB: any count up to NE_MAX per rank)
NE_MAX = 63  # the plan's wave scan and the counters hold up to 63 experts
KT1, KT2 = H // 128, I // 128  # 128-K MFMA steps of GEMM1 / GEMM2
SC1 = 16  # cache policy bit: device-scope (write-through) stores
SYS = 0x11  # sc0 | sc1: system-coherent loads / write-through stores
READY_STRIDE = (
    256  # bytes between two blocks' counters (ready count, then consumer count)
)
TM = 1024  # tokens per rank the arenas hold
CNT_STRIDE = 256  # bytes between two dispatch-group counters (one memory channel each); also places CTL_ARRIVE
# control words (uncached memory the peers write): every source rank's count flag (64 B apart; from byte 32768, the
# first 32 KiB unused), its finish counter, and per dispatch group a counter
CTL_ARRIVE = 2 * 64 * CNT_STRIDE
CTL_FIN = CTL_ARRIVE + 16 * 64
CTL_PH = (
    CTL_FIN + 16 * 64
)  # per dispatch group a monotonic counter: +1 per source rank per call
CTL_BYTES = 65536
LOC_PHC = 3072  # word index of the local state: per dispatch group a monotonic count of this rank's workgroups past it
LOC_POS = 24576  # word index of the local state: per global expert the next record slot of this source rank
LOC_WORDS = 32768  # i32 words of the local state
LOC_EP, LOC_RETIRE, LOC_DONE = 0, 32, 48  # word indices of the local state
LOC_QH = 2560  # the work-queue heads of the 8 XCDs, 16 words apart
XCDS = 8
LOC_RETIRE_G = (
    1024  # the retire counters of RETIRE_GROUPS workgroup groups, 16 words apart
)
RETIRE_GROUPS = 16
LAG_WAVES = 2  # GEMM1 items ahead of the interleaved GEMM1/GEMM2 stream, in persistent-workgroup waves
# Forward progress: per role (dispatch workgroup b < nd, the count workgroup nd) a claim word that holds the epoch + 1
# of the call that took the role (an exchange: the first taker wins, no reset); its own workgroup takes it at entry, a
# waiter that polled ``help_polls`` times without progress takes and runs a role nobody took. Word nd + 1: the finish
# post of a rank that received no block, taken by whichever workgroup gets there first. A waiter on another rank only
# ever waits for that rank's roles and items, which its own resident workgroups take the same way.
LOC_CLAIM = 20480
HELP_POLLS = 2048  # polls (~1 us each) a wait lasts before its waiter helps (uncontended waits end far sooner)
HELP_POLLS_MAX = 1 << 20  # compile_fused / the op's help_polls: 1 .. HELP_POLLS_MAX
DEFER_CAP = 32  # GEMM2 items a workgroup holds back (its READY wait gave up) and retries once the queues are drained


NPART = H // 128  # square-sum partials per inbox row (stride)
PW = 256  # columns per square-sum partial: the wire format, the same for every GEMM2 tile width (tn2 % PW == 0)


def _cdiv(a: int, b: int) -> int:
    """Ceiling division of positive ints (host-side sizes)."""
    return (a + b - 1) // b


def pool_layout(world: int, epr: int = E) -> dict:
    """Byte offsets of a rank's pool: receive rows, their scales, route records, combine inbox and its rows'
    square-sum partials. The inbox holds bf16 rows, or MXFP8 rows (``fp8_ret``: e4m3 codes, then from
    ``slots + TM * TOPK * H`` their e8m0 scales per 32 columns)."""
    rx = 0
    rxs = rx + world * TM * H
    meta = rxs + (world * TM * (H // 32) + 4095) // 4096 * 4096
    slots = meta + (epr * world * TM * 8 + 4095) // 4096 * 4096
    ssq = slots + TM * TOPK * H * 2
    cnts = ssq + TM * TOPK * NPART * 4
    # two count tables, by the parity of the call: a late workgroup of call N (dispatched after the call's items, e.g.
    # beside another kernel) still reads N's counts while a faster peer already pushes N + 1's
    total = cnts + 2 * cnts_half(world, epr)
    return {
        "rx": rx,
        "rxs": rxs,
        "meta": meta,
        "slots": slots,
        "ssq": ssq,
        "cnts": cnts,
        "total": total,
    }


def cnts_half(world: int, epr: int = E) -> int:
    """Bytes of one count table (``cnts``: one per call parity)."""
    return (world * epr * 4 + 4095) // 4096 * 4096


def max_blocks(world: int, block_m: int, epr: int = E) -> int:
    """Bound on the row blocks one rank can receive: every one of its experts pads by < ``block_m`` rows."""
    return world * TM * TOPK // block_m + epr


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


KPB = 4  # most K steps per LDS-ring barrier in the pipelined tiles


def kpb_for(nbuf, ksteps):
    """K steps per workgroup barrier of a pipelined tile's LDS ring: its ``nbuf`` one-step stages are DMA'd and
    waited for in groups of ``kb`` steps (one asyncmark and one barrier per group), at least two groups deep.
    """
    for kb in (4, 2):
        if kb <= KPB and nbuf % kb == 0 and nbuf // kb >= 2 and ksteps % kb == 0:
            return kb
    return 1


_ALU_CROSSES = 0x406  # sched_barrier mask: VALU, SALU, transcendental may cross (VMEM, LDS, MFMA keep source order)


def _mfma(a, b, acc, sa, sb, byte, *, w_first):
    """Scaled 16x16x128 MFMA, FP4 weights x FP8 activations. ``w_first``: the weights are operand A
    (output ``[weight column, row]``); ``byte`` picks the weight scale's byte (op_sel).
    """
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    cbsz, blgp = (4, 0) if w_first else (0, 4)
    op_a, op_b = (byte, 0) if w_first else (0, byte)
    fx.rocdl.sched_barrier(_ALU_CROSSES)
    r = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
        T.vec(4, T.f32),
        [_raw(a), _raw(b), _raw(c), cbsz, blgp, op_a, _raw(sa), op_b, _raw(sb)],
    )
    fx.rocdl.sched_barrier(_ALU_CROSSES)
    return r


def _hold(xs):
    """Scheduling fence between the last MFMA and the epilogue that reads the accumulators."""
    fx.rocdl.sched_barrier(0)
    return list(xs)


def _lds_ptr(base, off):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(base + off)))


def _load8(rsrc, off, soff, plane=64):
    """K [16 q, 16 q + 16) and [64 + 16 q, 80 + 16 q) of a 128-K step (lane group q) as one 8-dword MFMA operand: the
    FP8 operand layout of the scaled MFMA, which pairs with the FP4 operand's K [32 q, 32 q + 32). ``plane``: bytes
    between the two 16-byte halves."""
    lo = Vec(
        buffer_ops.buffer_load(
            rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff
        )
    )
    hi = Vec(
        buffer_ops.buffer_load(
            rsrc, off + plane // 4, vec_width=4, dtype=fx.Int32, soffset_bytes=soff
        )
    )
    return Vec.from_elements(
        [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
    )


def _dma(rsrc, lds_addr, voff, soff):
    """Async ``buffer_load ... lds``: 16 bytes per lane into LDS at the wave-uniform ``lds_addr`` + 16 * lane; the
    caller closes the stage with ``asyncmark`` and waits with ``wait_asyncmark``."""
    lds = llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<3>"),
        _raw(fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_addr))),
    )
    fx.rocdl.raw_ptr_buffer_load_async_lds(
        rsrc,
        lds.result,
        fx.Int32(16).ir_value(),
        fx.Int32(voff).ir_value(),
        fx.Int32(soff).ir_value(),
        fx.Int32(0).ir_value(),
        aux=convert_to_mlir_attr(0),
    )


def _lds_load8(base, lo_off, hi_off):
    """Two 16-byte LDS reads as one 8-dword MFMA operand."""
    lo = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, lo_off), alignment=16))
    hi = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, hi_off), alignment=16))
    return Vec.from_elements(
        [lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32
    )


def _relu2(g):
    r = (g > fx.Float32(0)).select(g, fx.Float32(0))
    return r * r


def _e8m0(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    """v_cvt_scalef32_pk_fp8_f32: (a, b) / scale -> 2 e4m3 into the low (``hi`` False) or high half of ``old``."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = llvm.call_intrinsic(
        ty,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            old_v,
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(scale),
            fx.Boolean(hi).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(llvm.bitcast(T.i32, res))


_SCAN_DPP = (
    (0x111, 0xF, True),
    (0x112, 0xF, True),
    (0x114, 0xF, True),
    (0x118, 0xF, True),
    (0x142, 0xA, False),
    (0x143, 0xC, False),
)


def _wave_incl_scan(x):
    """Inclusive prefix sum of an i32 over the 64 lanes of a wave (DPP, no LDS)."""
    from flydsl._mlir.dialects import rocdl

    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(
            rocdl.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound)
        )
    return x


def _tensor_addr(t):
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _atomic_agent(op, addr, value):
    ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=4
    )
    ptr = fx.inttoptr(ptr_ty, fx.Int64(addr))
    return fx.Int32(
        llvm.AtomicRMWOp(
            op,
            ptr.llvm_ptr,
            fx.Int32(value).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _poll(addr):
    """Thread 0's first read of the counter at ``addr`` (device scope; the other lanes' out-of-range offset drops
    theirs), issued before the tile's loads so its latency overlaps them: ``_await_or_defer`` consumes it.
    """
    rsrc = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
            [
                _raw(fx.Int32(0)),
                _raw(rsrc),
                _raw(off),
                _raw(fx.Int32(0)),
                _raw(fx.Int32(SC1)),
            ],
            [],
            [],
        )
    )


@flyc.jit
def _await_or_defer(addr, need, got, plan, polls, nap=2):
    """Thread 0 spins from the first read ``got`` until the counter reaches ``need`` (every producer stored its rows
    write-through, then counted); the workgroup waits at a barrier. No acquire fence: no load of this launch touches
    the producers' lines before their wait succeeded (a tile that gave up loads none of them, see below).

    Forward progress: after ``polls`` polls, while the workgroup still has room to hold the item back (plan word
    PW_NDEF < DEFER_CAP), thread 0 sets plan word PW_ABORT and the tile gives up: it runs its K loop on an empty
    activation buffer (every load out of range, no memory access), stores nothing and does not count itself, and the
    loop holds the item back. The counted GEMM1 tiles may sit in a queue no resident workgroup pops: the workgroup then
    pops the lowest unpopped items itself and retries this one once every queue is drained (by then its GEMM1 tiles
    are all popped, i.e. running or done).
    """
    if fx.thread_idx.x == 0:
        n = fx.Int32(0)
        while (got < need) & (n < polls):
            fx.rocdl.s_sleep(nap)
            got = _atomic_agent(llvm.AtomicBinOp.add, addr, 0)
            n = n + 1
        if got < need:
            room = fx.Int32(llvm.load(T.i32, _lds_ptr(plan, PW_NDEF * 4), alignment=4))
            if room < DEFER_CAP:
                llvm.StoreOp(
                    _raw(fx.Int32(1)), _lds_ptr(plan, PW_ABORT * 4), alignment=4
                )
            else:  # DEFER_CAP items held back already: wait unbounded
                while got < need:
                    fx.rocdl.s_sleep(nap)
                    got = _atomic_agent(llvm.AtomicBinOp.add, addr, 0)
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.gpu.barrier()


@flyc.jit
def _signal(addr):
    """Count this workgroup at the counter ``addr``: its stores retire first."""
    fx.rocdl.s_waitcnt(vmcnt=0)
    fx.gpu.barrier()
    if fx.thread_idx.x == 0:
        _atomic_agent(llvm.AtomicBinOp.add, addr, 1)


def _sel(vals, idx):
    """``vals[idx]`` of a list of i64 values (the ranks' addresses) by a select chain."""
    r = vals[0]
    for i in range_constexpr(1, len(vals)):
        r = (idx == i).select(vals[i], r)
    return r


def _gptr(addr, dtype=fx.Int32, alignment=4):
    ptr_ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(addr))


def _atomic_sys_add(addr, value):
    """System-scope fetch-and-add on an i32 word (a peer's control word); returns the old value."""
    return fx.Int32(
        fx.atomic_add(_gptr(addr), fx.Int32(value), syncscope=fx.rocdl.SyncScope.OneAs)
    )


def _load_sys(addr):
    """Volatile system-visible i32 load (a counter another rank or workgroup updates)."""
    return fx.Int32(
        fx.generic_load(
            _gptr(addr),
            volatile=True,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope=fx.rocdl.SyncScope.OneAs,
        )
    )


def _store128_sys(addr, data):
    """System-scope write-through store of 16 bytes (the caller waits for it with ``s_waitcnt vmcnt(0)``)."""
    llvm.InlineAsmOp(
        None,
        [_raw(fx.Int64(addr)), _raw(data)],
        "global_store_dwordx4 $0, $1, off sc0 sc1",
        "v,v",
        has_side_effects=True,
    )


def _store64_sys(addr, value):
    """System-scope write-through store of 8 bytes (a peer's inbox or route record)."""
    fx.generic_store(
        _gptr(addr, fx.Int64, 8),
        fx.Int64(value),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


def _row_rec(r, bm):
    """The block record a tile row holds: row ``8 a + b`` <-> record ``b * bm / 8 + a``, so the 8 rows of a GEMM2
    store pass hold records spread over the expert's whole (source-major) list and leave over different links.
    """
    return (r % 8) * (bm // 8) + r // 8


def _rec_slot(pi, expert, j, world):
    """Pool slot of record ``j`` of local ``expert``: ``pi`` (LDS) holds the expert's inclusive record prefix over
    the source ranks; source ``q``'s records fill the segment ``(expert, q)`` of ``TM`` slots from its start.
    """
    q = fx.Int32(0)
    for sh in range_constexpr(world.bit_length() - 2, -1, -1):
        cq = q + (1 << sh)
        pv = fx.Int32(llvm.load(T.i32, _lds_ptr(pi, (cq - 1) * 4), alignment=4))
        q = (pv <= j).select(cq, q)
    qm = (q > 0).select(q - 1, fx.Int32(0))
    ex = fx.Int32(llvm.load(T.i32, _lds_ptr(pi, qm * 4), alignment=4))
    ex = (q > 0).select(ex, fx.Int32(0))
    return (expert * world + q) * TM + (j - ex)


@functools.cache
def _retire_fin_for(world):
    @flyc.jit
    def retire(addr, consumers, done, nblk, ctls, me):
        """A GEMM2 tile's last act (its stores retired): counts itself at ``addr + 4``; the last of the block's
        ``consumers`` resets the block's counters and counts the block at ``done``; the last block adds 1 to the
        finish word of this rank on every rank."""
        if fx.thread_idx.x == 0:
            old = _atomic_agent(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
            if old == consumers - 1:
                _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
                blocks = _atomic_agent(llvm.AtomicBinOp.add, done, 1)
                if blocks == nblk - 1:
                    for r in range_constexpr(world):
                        _atomic_sys_add(ctls[r] + (CTL_FIN + 64 * me), 1)

    return retire


@functools.cache
def _gemm1_tile(*, world, epr, kw, pf, bm, ni, nbuf, nwv, hot=False):
    """The GEMM1 tile body ``tile(base, mb, nb, expert, j0, cnt, multi, rx, rxs, meta, W, WS, Q, S, rows, ready)`` of
    block ``mb`` (rows ``j0`` .. ``j0 + bm`` of ``expert``'s route records, ``cnt`` of them valid), column tile
    ``nb`` (``base`` its LDS), and its columns per tile and LDS bytes. ``rx`` / ``rxs`` / ``meta``: addresses of
    the receive rows, scales and route records. ``nbuf`` > 0: the activation rows of the block stream through an
    ``nbuf``-stage LDS ring by async DMA (gathered by arena row, written in MFMA fragment order) and every wave
    reads them from there (``kw`` 1). ``nwv`` waves per workgroup (8: two waves per SIMD, ``bm`` >= 64). The stores
    are write-through and counted at ``ready``."""
    assert (
        kw in (1, 2, 4)
        and bm in (16, 32, 64, 128)
        and ni in (2, 4)
        and (nbuf == 0 or kw == 1 and bm >= 32)
    )
    assert nwv == 4 or bm >= 64 and nbuf > 0 and kw == 1
    nw = nwv // kw
    tn, kt, mr = nw * 16 * ni, KT1 // kw, bm // 16
    assert kt % 2 == 0 and I % tn == 0  # one weight-scale word covers two K steps
    sag = 4 if kt % 4 == 0 else 2  # K steps per activation-scale load
    nacc = mr * ni
    apipe = (
        nbuf > 0 and bm >= 32
    )  # the MFMAs of one row tile run under the LDS read of the next
    kb = kpb_for(nbuf, kt) if apipe else 1
    ng, nkg = nbuf // max(kb, 1), kt // kb  # ring groups, K-step groups
    pitch = bm * 128  # one ring stage: bm rows x one 128-K step
    # DMA rounds of the block's scale tile (bm rows x 256 B)
    sc_rounds = _cdiv(_cdiv(bm * (H // 32), 1024), nwv)
    lds = max(
        4 * nacc * 64 * 16 if kw > 1 else 0,
        nbuf * pitch + (sc_rounds * nwv * 1024 if nbuf else 0),
        16,
    )
    arena = world * TM
    st_kw = {"cache_modifier": SC1}

    @flyc.jit
    def tile(
        base,
        mb,
        nb,
        expert,
        j0,
        js,
        cnt,
        multi,
        rx,
        rxs,
        meta,
        pi,
        W,
        WS,
        Q,
        S,
        rows,
        ready,
    ):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw

        def run(wcm):
            col = nb * tn + nk * 16 * ni
            ar = buffer_ops.create_buffer_resource_from_addr(
                rx, num_records_bytes=arena * H
            )
            sr = buffer_ops.create_buffer_resource_from_addr(
                rxs, num_records_bytes=arena * (H // 32)
            )
            mr_ = buffer_ops.create_buffer_resource_from_addr(
                meta, num_records_bytes=epr * arena * 8
            )
            wr = buffer_ops.create_buffer_resource(
                W,
                max_size=False,
                num_records_bytes=I * H // 2,
                base_byte_offset=fx.Int64(expert) * (I * H // 2),
            )
            ws = buffer_ops.create_buffer_resource(
                WS, max_size=False, num_records_bytes=epr * I * (H // 32)
            )
            qr = buffer_ops.create_buffer_resource(
                Q, max_size=False, num_records_bytes=rows * I
            )
            ss = buffer_ops.create_buffer_resource(
                S, max_size=False, num_records_bytes=rows * (I // 32)
            )

            def row_arena(r):
                j = j0 + _row_rec(r, bm) * js
                ok = j < cnt
                w0 = fx.Int32(
                    buffer_ops.buffer_load(
                        mr_,
                        _rec_slot(pi, expert, j, world) * 2,
                        vec_width=1,
                        dtype=fx.Int32,
                        mask=ok,
                        cache_modifier=SYS,
                    )
                )
                return ok.select(w0 & 0xFFFFFF, fx.Int32(arena))

            tok = [row_arena(mi * 16 + l16) for mi in range_constexpr(mr)]
            ad = [
                (tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [
                ((col // 16 + j) * KT1 * 1024 + q16 * 256 + l16 * 16) // 4
                + kk * kt * 256
                for j in range_constexpr(ni)
            ]
            swd = [
                ((expert * (I // 32) + (col // 16 + j) // 2) * (KT1 // 2)) * 64
                + q16 * 16
                + l16
                + kk * (kt // 2) * 64
                for j in range_constexpr(ni)
            ]
            if const_expr(nbuf):
                # DMA slot d of a stage: row tile d // 2, K half d % 2; this wave issues d = wave + nwv j
                dma_src = []
                for j in range_constexpr(2 * mr // nwv):
                    d = wave + nwv * j
                    t_d = row_arena((d // 2) * 16 + l16)
                    dma_src.append(t_d * H + (d % 2) * 64 + q16 * 16)

                # scale tile DMA: lane chunk n = (nwv q + wave) * 64 + lane of 16 B, row n // 16 (rows past the tile
                # read a valid row and land in the padding)
                sc_src = []
                for q in range_constexpr(sc_rounds):
                    n = (wave + nwv * q) * 64 + lane
                    r = n // (H // 32 // 16)
                    r = (r < bm).select(r, fx.Int32(bm - 1))
                    t_r = row_arena(r)
                    sc_src.append(t_r * (H // 32) + (n % (H // 32 // 16)) * 16)

                def issue(t, mark=True):
                    for j in range_constexpr(2 * mr // nwv):
                        _dma(
                            ar,
                            base + (t % nbuf) * pitch + (wave + nwv * j) * 1024,
                            dma_src[j],
                            t * 128,
                        )
                    if const_expr(t == 0):
                        for q in range_constexpr(sc_rounds):
                            _dma(
                                sr,
                                base + nbuf * pitch + (q * nwv + wave) * 1024,
                                sc_src[q],
                                0,
                            )
                    if const_expr(mark):
                        fx.rocdl.asyncmark()

                def issue_g(g):
                    """Ring group ``g``: K steps ``g kb`` .. ``g kb + kb - 1``, one asyncmark."""
                    for u in range_constexpr(kb):
                        issue(g * kb + u, mark=False)
                    fx.rocdl.asyncmark()

            sav = [
                None
            ] * mr  # the activation scales of `sag` K steps: one load per row tile
            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_vec(k):
                if const_expr(nbuf):
                    aa = None
                else:
                    aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = None
                if const_expr(not nbuf):
                    if const_expr(k % sag == 0):
                        for mi in range_constexpr(mr):
                            sav[mi] = Vec(
                                buffer_ops.buffer_load(
                                    sr,
                                    sd[mi],
                                    vec_width=sag,
                                    dtype=fx.Int32,
                                    soffset_bytes=k * 4,
                                )
                            )
                    sa = [
                        (fx.Int32(sav[mi][k % sag]) >> (q16 * 8)) & 255
                        for mi in range_constexpr(mr)
                    ]
                bb = [
                    buffer_ops.buffer_load(
                        wr,
                        wd[j],
                        vec_width=4,
                        dtype=fx.Int32,
                        soffset_bytes=k * 1024,
                        cache_modifier=wcm,
                    )
                    for j in range_constexpr(ni)
                ]
                if const_expr(k % 2 == 0):
                    sbv[0] = [
                        buffer_ops.buffer_load(
                            ws,
                            swd[j],
                            vec_width=1,
                            dtype=fx.Int32,
                            soffset_bytes=(k // 2) * 256,
                        )
                        for j in range_constexpr(ni)
                    ]
                return aa, sa, bb, sbv[0]

            def lds_sa(k):
                return [
                    (
                        fx.Int32(
                            llvm.load(
                                T.i32,
                                _lds_ptr(
                                    base,
                                    nbuf * pitch + (mi * 16 + l16) * (H // 32) + k * 4,
                                ),
                                alignment=4,
                            )
                        )
                        >> (q16 * 8)
                    )
                    & 255
                    for mi in range_constexpr(mr)
                ]

            def load_pieces(k):
                """The loads of ``load_vec(k)`` as callables, issued one by one between the MFMAs of a step."""
                bb = [None] * ni
                pcs = []
                for j in range_constexpr(ni):

                    def load_b(j=j):
                        bb[j] = buffer_ops.buffer_load(
                            wr,
                            wd[j],
                            vec_width=4,
                            dtype=fx.Int32,
                            soffset_bytes=k * 1024,
                            cache_modifier=wcm,
                        )

                    pcs.append(load_b)
                if const_expr(k % 2 == 0):

                    def load_sb():
                        sbv[0] = [
                            buffer_ops.buffer_load(
                                ws,
                                swd[j],
                                vec_width=1,
                                dtype=fx.Int32,
                                soffset_bytes=(k // 2) * 256,
                            )
                            for j in range_constexpr(ni)
                        ]

                    pcs.append(load_sb)

                def finish():
                    return None, None, bb, sbv[0]

                return pcs, finish

            acc = [[None] * ni for _ in range(mr)]
            if const_expr(apipe):

                def lds_frag(k, mi):
                    st = base + (k % nbuf) * pitch
                    return _lds_load8(
                        st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16
                    )

                for g in range_constexpr(ng - 1):
                    issue_g(g)
                ring = [load_vec(k) for k in range_constexpr(pf)]
                fx.rocdl.wait_asyncmark(min(ng - 2, nkg - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                if const_expr(ng - 1 < nkg):
                    issue_g(ng - 1)
                for k in range_constexpr(kt):
                    _, _, bb, sb = ring.pop(0)
                    sa = lds_sa(k)
                    pcs, finish = load_pieces(k + pf) if k + pf < kt else ([], None)
                    gap = max(
                        1, (mr * ni) // max(len(pcs), 1)
                    )  # MFMAs between two of the next step's loads
                    n_mfma = 0
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS (every wave is done reading step k - 1's)
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < kt and (k + 1) % kb == 0):
                            # group g starts: every wave is done reading group g - 1, whose slots group g + ng - 1
                            # takes; one barrier per kb K steps
                            g = (k + 1) // kb
                            fx.rocdl.wait_asyncmark(min(ng - 2, nkg - 1 - g))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(g + ng - 1 < nkg):
                                issue_g(g + ng - 1)
                        elif const_expr(k + 1 < kt):
                            nxt = lds_frag(k + 1, 0)  # in LDS since its group's barrier
                        for j in range_constexpr(ni):
                            if (
                                len(pcs) > 0 and n_mfma % gap == 0
                            ):  # the next step's loads, spread over the MFMAs
                                pcs.pop(0)()
                            n_mfma += 1
                            acc[mi][j] = _mfma(
                                bb[j],
                                cur,
                                acc[mi][j],
                                sb[j],
                                sa[mi],
                                (k % 2) * 2 + j % 2,
                                w_first=True,
                            )
                    for _ in range_constexpr(len(pcs)):
                        pcs.pop(0)()
                    if finish is not None:
                        ring.append(finish())
            else:
                if const_expr(nbuf):
                    for t in range_constexpr(nbuf - 1):
                        issue(t)
                ring = [load_vec(k) for k in range_constexpr(pf)]
                for k in range_constexpr(kt):
                    if const_expr(nbuf):
                        fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 1 - k))
                        fx.gpu.barrier()
                    if const_expr(k + pf < kt):
                        ring.append(load_vec(k + pf))
                    aa, sa, bb, sb = ring.pop(0)
                    if const_expr(nbuf):
                        sa = lds_sa(k)
                        st = base + (k % nbuf) * pitch
                        aa = [
                            _lds_load8(
                                st,
                                (mi * 2) * 1024 + lane * 16,
                                (mi * 2 + 1) * 1024 + lane * 16,
                            )
                            for mi in range_constexpr(mr)
                        ]
                        if const_expr(k + nbuf - 1 < kt):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(
                                bb[j],
                                aa[mi],
                                acc[mi][j],
                                sb[j],
                                sa[mi],
                                (k % 2) * 2 + j % 2,
                                w_first=True,
                            )
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            if const_expr(kw > 1):
                for j in range_constexpr(nacc):
                    llvm.StoreOp(
                        _raw(flat[j]),
                        _lds_ptr(base, ((wave * nacc + j) * 64 + lane) * 16),
                        alignment=16,
                    )
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k in range_constexpr(1, kw):
                    for j in range_constexpr(nacc):
                        other = Vec(
                            llvm.load(
                                T.vec(4, T.f32),
                                _lds_ptr(
                                    base, (((nk + k * nw) * nacc + j) * 64 + lane) * 16
                                ),
                                alignment=16,
                            )
                        )
                        vals[j] = vals[j] + other
                for mi in range_constexpr(mr):
                    rblk = mb * mr + mi
                    for g in range_constexpr(ni // 2):
                        y = [
                            [
                                _relu2(fx.Float32(vals[mi * ni + 2 * g + t][v]))
                                for v in range_constexpr(4)
                            ]
                            for t in range_constexpr(2)
                        ]
                        amax = fx.math.absf(y[0][0])
                        for t in range_constexpr(2):
                            for v in range_constexpr(4):
                                z = fx.math.absf(y[t][v])
                                amax = (amax > z).select(amax, z)
                        for sh in range_constexpr(2):
                            z = amax.shuffle_xor(16 << sh, 64)
                            amax = (amax > z).select(amax, z)
                        e = _e8m0(amax)
                        scale = (e << 23).bitcast(fx.Float32)
                        for t in range_constexpr(2):
                            pk = _fp8(fx.Int32(0), y[t][0], y[t][1], scale, False)
                            pk = _fp8(pk, y[t][2], y[t][3], scale, True)
                            c16 = col // 16 + 2 * g + t  # 16-column tile
                            off = (
                                rblk * (KT2 * 2048)
                                + (c16 // 8) * 2048
                                + ((c16 % 8) // 4) * 1024
                                + ((c16 % 4) * 16 + l16) * 16
                                + q16 * 4
                            )
                            buffer_ops.buffer_store(
                                pk, qr, off // 4, mask=tok[mi] < arena, **st_kw
                            )
                        sg = col // 32 + g
                        s_off = rblk * (KT2 * 64) + (sg // 4) * 64 + l16 * 4 + sg % 4
                        buffer_ops.buffer_store(
                            e.to(fx.Int8),
                            ss,
                            s_off,
                            offset_is_bytes=True,
                            mask=(tok[mi] < arena) & (q16 == 0),
                            **st_kw,
                        )

        if const_expr(hot):
            if multi:
                run(0)
            else:
                run(2)
        else:
            run(2)
        _signal(ready + fx.Int64(mb) * READY_STRIDE)

    return tile, tn, lds


@functools.cache
def _gemm2_tile(
    *,
    world,
    epr,
    tn,
    bm,
    pf,
    nbuf,
    signal,
    hot,
    nwv,
    fp8_ret=False,
    help_polls=HELP_POLLS,
):
    """The GEMM2 tile body ``tile(base, mb, nb, expert, j0, cnt, multi, meta, Q, QS, W, WS, pools, rows, ready, done,
    nblk, ctls, me, plan)`` of block ``mb`` (rows ``j0`` .. of ``expert``'s route records, ``cnt`` valid) and column tile
    ``nb``, and its LDS bytes. ``signal`` = GEMM1's tiles per block: the tile waits for them at ``ready`` after its
    weight loads are in flight. The bf16 rows go through an LDS tile to 16-byte write-through stores
    of whole rows into row ``slot`` of token ``token`` in the combine inbox of the row's source rank (``pools`` the
    ranks' pool addresses), and each row's square sum per ``PW`` columns into its partials beside it. ``multi``:
    the expert has several blocks (``hot``: its weights are read from the cache).
    ``nwv`` waves per workgroup (8: two waves per SIMD, ``bm`` >= 64, ``tn`` >= 256). ``fp8_ret``: the rows go out as
    MXFP8 (8 e4m3 codes and, per 32 columns, one e8m0 scale) and the square sums are of the dequantized values.
    ``help_polls`` (forward progress): the READY wait gives up after that many polls (``_await_or_defer``): the tile
    then loads none of the block's activations, stores nothing and the loop retries the item later (``plan``: the LDS
    plan).
    """
    assert 1 <= help_polls <= HELP_POLLS_MAX
    assert (
        tn in (128, 256, 512)
        and bm in (16, 32, 64, 128)
        and H % tn == 0
        and (nbuf == 0 or bm >= 32)
    )
    assert nwv == 4 and tn <= 256 or bm >= 64 and nbuf > 0 and tn >= 256
    ni, mr = tn // (16 * nwv), bm // 16
    tpr = tn // 8  # threads of an output row, 16 bytes each
    assert tn % PW == 0
    tpp = PW // 8  # threads of one square-sum partial (PW columns)
    rpp = 64 * nwv // tpr  # rows per store pass
    pitch = bm * 128
    sc_bytes = (
        (bm * (I // 32) + 1023) // 1024 * 1024
    )  # the block's activation scale tile, staged in LDS
    row_b = (
        tn * 2 + 16
    )  # bytes per row of the bf16 output tile: the pad rotates the 16 rows of a store over the banks
    lds = max(nbuf * pitch + (sc_bytes if nbuf else 0), bm * row_b, 16)
    apipe = (
        nbuf > 0 and bm >= 32
    )  # the MFMAs of one row tile run under the LDS read of the next
    kb = kpb_for(nbuf, KT2) if apipe else 1
    ng, nkg = nbuf // max(kb, 1), KT2 // kb  # ring groups, K-step groups
    arena = world * TM
    slots_off = pool_layout(world, epr)["slots"]
    ssq_off = pool_layout(world, epr)["ssq"]
    assert tpr <= 64 and 64 % tpr == 0  # a row's threads sit in one wave
    retire = _retire_fin_for(world)

    @flyc.jit
    def tile(
        base,
        mb,
        nb,
        expert,
        j0,
        js,
        cnt,
        multi,
        meta,
        pi,
        A,
        AS,
        W,
        WS,
        pools,
        rows,
        ready,
        done,
        nblk,
        ctls,
        me,
        plan,
    ):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16

        def run(wcm):
            # the activation descriptors ``ar`` / ``sr`` are made after the READY wait (below): a tile that gave up
            # gets empty ones, so it reads nothing of the rows its block's GEMM1 tiles are still writing
            wr = buffer_ops.create_buffer_resource(
                W,
                max_size=False,
                num_records_bytes=H * I // 2,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = buffer_ops.create_buffer_resource(
                WS, max_size=False, num_records_bytes=epr * H * (I // 32)
            )
            mr_ = buffer_ops.create_buffer_resource_from_addr(
                meta, num_records_bytes=epr * arena * 8
            )
            ad = [
                ((mb * mr + mi) * (KT2 * 2048) + lane * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [(mb * mr + mi) * (KT2 * 16) + l16 for mi in range_constexpr(mr)]
            wd = [
                ((nb * (tn // 16) + wave * ni + j) * KT2 * 1024 + q16 * 256 + l16 * 16)
                // 4
                for j in range_constexpr(ni)
            ]
            swd = [
                (
                    (expert * (H // 32) + nb * (tn // 32) + (wave * ni + j) // 2)
                    * (KT2 // 2)
                )
                * 64
                + q16 * 16
                + l16
                for j in range_constexpr(ni)
            ]
            if const_expr(nbuf):
                # DMA slot d of a stage: row tile d // 2, half d % 2; this wave issues d = wave + nwv j
                dma_src = [
                    (
                        (mb * mr + (wave + nwv * j) // 2) * (KT2 * 2048)
                        + ((wave + nwv * j) % 2) * 1024
                        + lane * 16
                    )
                    for j in range_constexpr(2 * mr // nwv)
                ]

                def issue(t, mark=True):
                    for j in range_constexpr(2 * mr // nwv):
                        _dma(
                            ar,
                            base + (t % nbuf) * pitch + (wave + nwv * j) * 1024,
                            dma_src[j],
                            t * 2048,
                        )
                    if const_expr(t == 0):
                        for q in range_constexpr((sc_bytes // 1024 + nwv - 1) // nwv):
                            if const_expr((q + 1) * nwv <= sc_bytes // 1024):
                                _dma(
                                    sr,
                                    base + nbuf * pitch + (q * nwv + wave) * 1024,
                                    lane * 16,
                                    mb * bm * (I // 32) + (q * nwv + wave) * 1024,
                                )
                            else:
                                if wave < sc_bytes // 1024 - q * nwv:
                                    _dma(
                                        sr,
                                        base + nbuf * pitch + (q * nwv + wave) * 1024,
                                        lane * 16,
                                        mb * bm * (I // 32) + (q * nwv + wave) * 1024,
                                    )
                    if const_expr(mark):
                        fx.rocdl.asyncmark()

                def issue_g(g):
                    """Ring group ``g``: K steps ``g kb`` .. ``g kb + kb - 1``, one asyncmark."""
                    for u in range_constexpr(kb):
                        issue(g * kb + u, mark=False)
                    fx.rocdl.asyncmark()

            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_w(k):
                bb = [
                    buffer_ops.buffer_load(
                        wr,
                        wd[j],
                        vec_width=4,
                        dtype=fx.Int32,
                        soffset_bytes=k * 1024,
                        cache_modifier=wcm,
                    )
                    for j in range_constexpr(ni)
                ]
                if const_expr(k % 2 == 0):
                    sbv[0] = [
                        buffer_ops.buffer_load(
                            sw,
                            swd[j],
                            vec_width=1,
                            dtype=fx.Int32,
                            soffset_bytes=(k // 2) * 256,
                        )
                        for j in range_constexpr(ni)
                    ]
                return bb, sbv[0]

            def load_a(k):
                if const_expr(nbuf):
                    return None, None
                aa = [_load8(ar, ad[mi], k * 2048, 1024) for mi in range_constexpr(mr)]
                sa = [
                    (
                        fx.Int32(
                            buffer_ops.buffer_load(
                                sr,
                                sd[mi],
                                vec_width=1,
                                dtype=fx.Int32,
                                soffset_bytes=k * 64,
                            )
                        )
                        >> (q16 * 8)
                    )
                    & 255
                    for mi in range_constexpr(mr)
                ]
                return aa, sa

            def lds_sa(k):
                return [
                    (
                        fx.Int32(
                            llvm.load(
                                T.i32,
                                _lds_ptr(
                                    base, nbuf * pitch + ((mi * KT2 + k) * 16 + l16) * 4
                                ),
                                alignment=4,
                            )
                        )
                        >> (q16 * 8)
                    )
                    & 255
                    for mi in range_constexpr(mr)
                ]

            acc = [[None] * ni for _ in range(mr)]

            def meta_word(row, which):
                j = j0 + _row_rec(row, bm) * js
                return fx.Int32(
                    buffer_ops.buffer_load(
                        mr_,
                        _rec_slot(pi, expert, j, world) * 2 + which,
                        vec_width=1,
                        dtype=fx.Int32,
                        mask=j < cnt,
                        cache_modifier=SYS,
                    )
                )

            epi_dst = []
            for rr in range_constexpr(bm // rpp):
                row = rr * rpp + tx // tpr
                ok = (j0 + _row_rec(row, bm) * js) < cnt
                w0 = meta_word(row, 0)
                token_row, slot = w0 & 0xFFFFFF, w0.shrui(fx.Int32(24))
                src = ok.select(token_row // TM, fx.Int32(0))
                route = fx.Int64(token_row % TM) * TOPK + fx.Int64(slot)
                inbox = _sel(pools, src) + slots_off
                epi_dst.append(
                    (
                        ok,
                        inbox + route * (H if fp8_ret else H * 2),
                        inbox + TM * TOPK * H + route * (H // 32),
                        _sel(pools, src)
                        + ssq_off
                        + (route * NPART + fx.Int64(nb) * (tn // PW)) * 4,
                    )
                )
            counter = ready + fx.Int64(mb) * READY_STRIDE
            got = _poll(counter)
            wring = [load_w(k) for k in range_constexpr(pf)]
            _await_or_defer(counter, signal, got, plan, help_polls)

            # a tile whose wait gave up runs the same K loop (no branch around it) on empty activation descriptors:
            # every load of the block's rows and scales is out of range (no memory access, zeros), so no stale line of
            # them enters this XCD's caches before the retry; it stores nothing and does not count itself
            ab = _uniform(llvm.load(T.i32, _lds_ptr(plan, PW_ABORT * 4), alignment=4))
            live = ab == 0
            ar = buffer_ops.create_buffer_resource(
                A, max_size=False, num_records_bytes=live.select(rows * I, fx.Int32(0))
            )
            sr = buffer_ops.create_buffer_resource(
                AS,
                max_size=False,
                num_records_bytes=live.select(rows * (I // 32), fx.Int32(0)),
            )
            if const_expr(nbuf):
                if const_expr(apipe):
                    for g in range_constexpr(ng - 1):
                        issue_g(g)
                else:
                    for t in range_constexpr(nbuf - 1):
                        issue(t)
            aring = [load_a(k) for k in range_constexpr(pf)]

            def lds_frag(k, mi):
                st = base + (k % nbuf) * pitch
                return _lds_load8(
                    st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16
                )

            if const_expr(apipe):
                fx.rocdl.wait_asyncmark(min(ng - 2, nkg - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                if const_expr(ng - 1 < nkg):
                    issue_g(ng - 1)
            for k in range_constexpr(KT2):
                if const_expr(nbuf and not apipe):
                    fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1 - k))
                    fx.gpu.barrier()
                if const_expr(k + pf < KT2):
                    wring.append(load_w(k + pf))
                    aring.append(load_a(k + pf))
                bb, sb = wring.pop(0)
                aa, sa = aring.pop(0)
                if const_expr(nbuf):
                    sa = lds_sa(k)
                if const_expr(apipe):
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < KT2 and (k + 1) % kb == 0):
                            g = (k + 1) // kb
                            fx.rocdl.wait_asyncmark(min(ng - 2, nkg - 1 - g))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(g + ng - 1 < nkg):
                                issue_g(g + ng - 1)
                        elif const_expr(k + 1 < KT2):
                            nxt = lds_frag(k + 1, 0)  # in LDS since its group's barrier
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(
                                bb[j],
                                cur,
                                acc[mi][j],
                                sb[j],
                                sa[mi],
                                (k % 2) * 2 + j % 2,
                                w_first=True,
                            )
                else:
                    if const_expr(nbuf):
                        aa = [lds_frag(k, mi) for mi in range_constexpr(mr)]
                        if const_expr(k + nbuf - 1 < KT2):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(
                                bb[j],
                                aa[mi],
                                acc[mi][j],
                                sb[j],
                                sa[mi],
                                (k % 2) * 2 + j % 2,
                                w_first=True,
                            )
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            fx.gpu.barrier()
            for mi in range_constexpr(mr):
                for j in range_constexpr(ni):
                    v = Vec(flat[mi * ni + j])
                    lo = Vec.from_elements([v[0], v[1]], fx.Float32).to(fx.BFloat16)
                    hi = Vec.from_elements([v[2], v[3]], fx.Float32).to(fx.BFloat16)
                    col = wave * (16 * ni) + j * 16 + q16 * 4
                    llvm.StoreOp(
                        _raw(
                            Vec.from_elements(
                                [lo.bitcast(fx.Int32)[0], hi.bitcast(fx.Int32)[0]],
                                fx.Int32,
                            )
                        ),
                        _lds_ptr(base, (mi * 16 + l16) * row_b + col * 2),
                        alignment=8,
                    )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            for rr in range_constexpr(bm // rpp):
                row = rr * rpp + tx // tpr
                ok, dst, sdst, ssq_dst = epi_dst[rr]
                col = tx % tpr * 8
                v = llvm.load(
                    T.vec(4, T.i32), _lds_ptr(base, row * row_b + col * 2), alignment=16
                )
                vv = Vec(v)
                part = fx.Float32(0.0)
                if const_expr(fp8_ret):
                    xs = []
                    for jj in range_constexpr(4):
                        dw = fx.Int32(vv[jj])
                        xs += [
                            (dw << 16).bitcast(fx.Float32),
                            (dw & fx.Int32(-65536)).bitcast(fx.Float32),
                        ]
                    amax = fx.math.absf(xs[0])
                    for jj in range_constexpr(1, 8):
                        z = fx.math.absf(xs[jj])
                        amax = (amax > z).select(amax, z)
                    for sh in range_constexpr(
                        2
                    ):  # four threads own one 32-column scale group
                        z = amax.shuffle_xor(1 << sh, 64)
                        amax = (amax > z).select(amax, z)
                    e = _e8m0(amax)
                    scale = (e << 23).bitcast(fx.Float32)
                    lo = _fp8(
                        _fp8(fx.Int32(0), xs[0], xs[1], scale, False),
                        xs[2],
                        xs[3],
                        scale,
                        True,
                    )
                    hi = _fp8(
                        _fp8(fx.Int32(0), xs[4], xs[5], scale, False),
                        xs[6],
                        xs[7],
                        scale,
                        True,
                    )
                    for word in (lo, hi):
                        for x in _fp8x4_to_f32(word):
                            xd = x * scale
                            part = fx.math.fma(xd, xd, part)
                else:
                    for jj in range_constexpr(4):
                        dw = fx.Int32(vv[jj])
                        for x in (
                            (dw << 16).bitcast(fx.Float32),
                            (dw & fx.Int32(-65536)).bitcast(fx.Float32),
                        ):
                            part = fx.math.fma(x, x, part)
                for sh in range_constexpr(
                    tpp.bit_length() - 1
                ):  # a partial covers PW columns: tpp threads
                    part = part + part.shuffle_xor(1 << sh, 64)
                if ok & (ab == 0):
                    if const_expr(fp8_ret):
                        _store64_sys(
                            dst + nb * tn + col,
                            (fx.Int64(hi) << 32)
                            | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF)),
                        )
                        if tx % 4 == 0:
                            _store8_sys(sdst + (nb * tn + col) // 32, e)
                    else:
                        _store128_sys(dst + (nb * tn + col) * 2, v)
                    if tx % tpp == 0:
                        _store32_sys(
                            ssq_dst + fx.Int64((tx % tpr) // tpp) * 4,
                            part.bitcast(fx.Int32),
                        )
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if live:
                retire(counter, H // tn, done, nblk, ctls, me)

        # an expert with several blocks reads its weights once per block: cached loads let concurrent blocks
        # share them in L2, a lone block streams them non-temporally
        if const_expr(hot):
            if multi:
                run(0)
            else:
                run(2)
        else:
            run(2)

    return tile, lds


def reduce_split(nt):
    """Tiles per token in the combine: one 8-column chunk per thread, every thread of the workgroup busy (4 at 256
    threads, 2 at 512)."""
    assert H // 8 % nt == 0
    return H // 8 // nt


@functools.cache
def _reduce_tile(*, world, epr, tn2, nt, fp8_ret=False):
    """The combine body ``tile(base, token, split, TID, TW, SCALE, slots, ssq, OUT, m, eps)``: columns
    ``split * 2048`` .. of the bf16 inbox rows of ``token``. Slot ``s`` (global expert ``e = TID[token, s]``) becomes
    ``bf16(y * rstd * SCALE[e])`` with ``rstd = rsq(sum of its row's square-sum partials / 8192 + eps)``, the partials
    summed in column order; the slots are weighted by ``TW`` and summed in slot order in FP32, rounded once to
    ``OUT[token]``; a slot whose expert id is outside [0, epr * world) counts as zero. ``base``: LDS for the
    partials. ``fp8_ret``: the inbox rows are MXFP8 (``y`` their dequantized values)."""
    cols = 8  # bf16 per thread
    per = H // cols // reduce_split(nt)  # chunks per split
    npart = H // PW
    loads = TOPK * npart
    assert per <= nt and npart <= NPART
    rounds = (loads + nt - 1) // nt

    def unpack(raw):
        out = []
        for j in range(cols // 2):
            dw = fx.Int32(raw[j])
            out += [
                (dw << 16).bitcast(fx.Float32),
                (dw & fx.Int32(-65536)).bitcast(fx.Float32),
            ]
        return out

    @flyc.jit
    def tile(base, token, split, TID, TW, SCALE, slots, ssq, OUT, m, eps):
        tx = fx.thread_idx.x
        sr = buffer_ops.create_buffer_resource_from_addr(
            slots, num_records_bytes=TM * TOPK * H * 2
        )
        qr = buffer_ops.create_buffer_resource_from_addr(
            ssq, num_records_bytes=TM * TOPK * NPART * 4
        )
        scr = buffer_ops.create_buffer_resource(
            SCALE, max_size=False, num_records_bytes=epr * world * H * 4
        )
        outr = buffer_ops.create_buffer_resource(
            OUT, max_size=False, num_records_bytes=m * H * 2
        )
        ids, routed, weights = [], [], []
        for s in range_constexpr(TOPK):
            e_s = fx.Int32(TID[token * TOPK + s])
            ok_s = (e_s >= 0) & (e_s < epr * world)
            ids.append(ok_s.select(e_s, fx.Int32(0)))
            routed.append(ok_s)
            weights.append(fx.Float32(TW[token * TOPK + s]))
        for q in range_constexpr(rounds):
            i = tx + q * nt
            okq = i < loads
            ic = okq.select(i, fx.Int32(0))
            v = fx.Int32(
                buffer_ops.buffer_load(
                    qr,
                    (token * TOPK + ic // npart) * NPART + ic % npart,
                    vec_width=1,
                    dtype=fx.Int32,
                    mask=okq,
                    cache_modifier=SYS,
                )
            )
            if okq:
                llvm.StoreOp(_raw(v), _lds_ptr(base, i * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if tx < TOPK:
            tot = fx.Float32(
                llvm.load(T.f32, _lds_ptr(base, tx * npart * 4), alignment=4)
            )
            for p in range_constexpr(1, npart):
                tot = tot + fx.Float32(
                    llvm.load(T.f32, _lds_ptr(base, (tx * npart + p) * 4), alignment=4)
                )
            r = fx.Float32(fx.rocdl.rsq(T.f32, _raw(tot / fx.Float32(float(H)) + eps)))
            llvm.StoreOp(_raw(r), _lds_ptr(base, (loads + tx) * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        # an unrouted slot's partials are stale pool bytes, possibly NaN: its rstd is 0
        rstd = [
            routed[s].select(
                fx.Float32(
                    llvm.load(T.f32, _lds_ptr(base, (loads + s) * 4), alignment=4)
                ),
                fx.Float32(0.0),
            )
            for s in range_constexpr(TOPK)
        ]
        c = split * per + tx
        ok = tx < per
        acc = [None] * cols
        for s in range_constexpr(TOPK):
            if const_expr(fp8_ret):
                codes = Vec(
                    buffer_ops.buffer_load(
                        sr,
                        ((token * TOPK + s) * H + c * cols) // 4,
                        vec_width=2,
                        dtype=fx.Int32,
                        mask=ok & routed[s],
                        cache_modifier=SYS,
                    )
                )
                sbyte = TM * TOPK * H + (token * TOPK + s) * (H // 32) + c * cols // 32
                sword = fx.Int32(
                    buffer_ops.buffer_load(
                        sr,
                        sbyte // 4,
                        vec_width=1,
                        dtype=fx.Int32,
                        mask=ok & routed[s],
                        cache_modifier=SYS,
                    )
                )
                xscale = (((sword >> ((sbyte % 4) * 8)) & 255) << 23).bitcast(
                    fx.Float32
                )
                v = [
                    x * xscale
                    for x in _fp8x4_to_f32(codes[0]) + _fp8x4_to_f32(codes[1])
                ]
            else:
                v = unpack(
                    Vec(
                        buffer_ops.buffer_load(
                            sr,
                            ((token * TOPK + s) * H + c * cols) // 2,
                            vec_width=4,
                            dtype=fx.Int32,
                            mask=ok & routed[s],
                            cache_modifier=SYS,
                        )
                    )
                )
            sc_off = ids[s] * H + c * cols
            sc = [
                Vec(
                    buffer_ops.buffer_load(
                        scr,
                        sc_off + h * 4,
                        vec_width=4,
                        dtype=fx.Float32,
                        mask=ok & routed[s],
                    )
                )
                for h in range_constexpr(2)
            ]
            y = [
                v[j] * rstd[s] * fx.Float32(sc[j // 4][j % 4])
                for j in range_constexpr(cols)
            ]
            nb = unpack(
                [
                    Vec.from_elements([y[2 * j], y[2 * j + 1]], fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)[0]
                    for j in range_constexpr(cols // 2)
                ]
            )
            for j in range_constexpr(cols):
                t = nb[j] * weights[s]
                acc[j] = t if s == 0 else acc[j] + t
        packed = [
            Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
            for j in range_constexpr(cols // 2)
        ]
        buffer_ops.buffer_store(
            Vec.from_elements(packed, fx.Int32),
            outr,
            (token * H + c * cols) // 2,
            mask=ok,
        )

    return tile


def _uniform(v):
    """An i32 value that is the same in every lane, in SGPRs."""
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def _xcc_id():
    """The XCD (die) this wave runs on, the same in every lane."""
    return fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)",
            "=s",
            has_side_effects=True,
        ).result
    )


@flyc.jit
def _spin_cap(lim, *, cap):
    """One poll of a wait on another rank. ``cap`` > 0 (100 MHz ticks): the first poll sets the deadline ``lim`` (0
    before it) ``cap`` ticks ahead, and a poll past it traps (``s_trap 2``: the process aborts with a GPU exception
    instead of spinning forever when a peer never launched its part of the call). ``cap`` 0 emits nothing.
    """
    if const_expr(cap > 0):
        now = communication_ops_utils.memrealtime()
        lim = (lim == fx.Int64(0)).select(now + fx.Int64(cap), lim)
        if now > lim:
            communication_ops_utils._device_trap()
    return lim


def _store8_sys(addr, value):
    """System-scope write-through store of the low byte of an i32."""
    llvm.InlineAsmOp(
        None,
        [_raw(fx.Int64(addr)), _raw(fx.Int32(value))],
        "global_store_byte $0, $1, off sc0 sc1",
        "v,v",
        has_side_effects=True,
    )


def _fp8x4_to_f32(word):
    """4 e4m3 codes of an i32 -> 4 f32."""
    wd = _raw(fx.Int32(word))
    a = Vec(_rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), wd, False))
    b = Vec(_rocdl.cvt_pk_f32_fp8(T.vec(2, T.f32), wd, True))
    return [fx.Float32(a[0]), fx.Float32(a[1]), fx.Float32(b[0]), fx.Float32(b[1])]


def _store32_sys(addr, value):
    fx.generic_store(
        _gptr(addr),
        fx.Int32(value),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=fx.rocdl.SyncScope.OneAs,
    )


PLAN_IDS = 1024  # BYTE offset of the dispatch's route ids in the plan region of LDS (PL_PI below is in words)
# plan region of LDS (i32 words): 0..63 every local expert's record count, 64..127 the experts' inclusive block
# prefix, 128 the next item, 129 the retire flag, 131 the highest dispatch group seen complete; PLAN_IDS: the
# dispatch's route ids; PL_PI (word index): per expert (64 words apart) the inclusive record prefix over the source
# ranks' segments
PL_PI = 512
# plan words of the forward-progress protocol: 130 the GEMM2 tile gave up its READY wait, 132 the loop's
# mode (0 own queue with the pop one item ahead, 1 help: pop the lowest unpopped item of any queue at the end of an
# item), 133 the number of held-back items, 134 a role's or the arrival wait's verdict (0 done / role lost, 1 wait
# again / role won, r + 2 run role r), 136 the finish wait's verdict (0 every rank finished, 1 not yet), from word 160
# the held-back items
PW_ABORT, PW_MODE, PW_NDEF, PW_HELP, PW_FIN, PW_DEF = 130, 132, 133, 134, 136, 160
NGROUP = 16  # dispatch groups: a (token, rank) row goes out in the group of the lowest local expert it serves there


def _groups(epr):
    return min(NGROUP, epr)


def _lds_atomic_add(addr, value):
    llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add,
        _lds_ptr(addr, 0),
        fx.Int32(value).ir_value(),
        llvm.AtomicOrdering.monotonic,
        syncscope="workgroup",
        alignment=4,
    )


@functools.cache
def _count_phase(*, world, epr, nt, claim=False):
    """The route-count push of one workgroup per rank (``bid == nd``, idle during the dispatch): the records this
    rank's tokens send to every global expert, into the ``cnts`` table of the call's parity at the expert's owner,
    then the rank's arrival flag (the call's epoch) on every rank. Every owner then builds its whole block table before
    a row lands. ``claim``: the role's own workgroup first takes its claim word (``claim_addr``; ``plan`` an LDS word
    for the verdict; the exchange overlaps the token-id loads) and pushes nothing if a helper took the role first.
    """
    layout = pool_layout(world, epr)
    nbin = world * epr
    rounds = (nbin + nt - 1) // nt
    half = cnts_half(world, epr)

    @flyc.jit
    def count(base, me, m, ep, TID, pools, ctls, claim_addr=None, plan=None):
        tx = fx.thread_idx.x
        if const_expr(claim):
            won = fx.Int32(1)
            if tx == 0:
                old = _atomic_agent(llvm.AtomicBinOp.xchg, claim_addr, ep + 1)
                won = (old != ep + 1).select(fx.Int32(1), fx.Int32(0))
        for w in range_constexpr(rounds):
            idx = tx + w * nt
            if idx < nbin:
                llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(base, idx * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        tidr = buffer_ops.create_buffer_resource(
            TID, max_size=False, num_records_bytes=m * TOPK * 4
        )
        for i in range(tx, m * TOPK, fx.Int32(nt)):
            e = fx.Int32(buffer_ops.buffer_load(tidr, i, vec_width=1, dtype=fx.Int32))
            if (e >= 0) & (e < epr * world):
                _lds_atomic_add(base + e * 4, 1)
        if const_expr(claim):  # noqa: SIM102 - a trace-time gate around a dynamic if
            if tx == 0:
                llvm.StoreOp(_raw(won), _lds_ptr(plan, PW_HELP * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        def push():
            cnts = fx.Int64(ep & 1) * half + layout["cnts"]
            for w in range_constexpr(rounds):
                idx = tx + w * nt
                if idx < nbin:
                    d = idx // epr
                    r = idx - d * epr
                    v = fx.Int32(llvm.load(T.i32, _lds_ptr(base, idx * 4), alignment=4))
                    _store32_sys(_sel(pools, d) + cnts + fx.Int64(me * epr + r) * 4, v)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tx < world:
                _store32_sys(_sel(ctls, tx) + (CTL_ARRIVE + 64 * me), ep + 1)

        if const_expr(claim):
            verdict = _uniform(
                llvm.load(T.i32, _lds_ptr(plan, PW_HELP * 4), alignment=4)
            )
            # every wave has read the verdict before any wave goes on (the arrival wait rewrites the word; a lost
            # role skips push and its barriers, so without this a late wave could read the next verdict)
            fx.gpu.barrier()
            if verdict != 0:
                push()
        else:
            push()

    return count


TOKB = (
    H + H // 32
)  # LDS bytes of one quantized token in the dispatch: fp8 codes, then e8m0 scale words


def dispatch_lds(nd):
    """Tile-region LDS bytes the dispatch holds: its tokens' quantized rows and per (token, slot) one send word."""
    max_tok = (TM + nd - 1) // nd
    return max_tok * TOKB + max_tok * TOPK * 4


@functools.cache
def _dispatch_phase(*, world, epr, nd, nt, quant_in, claim=False):
    """The dispatch of workgroup ``bid`` (tokens ``bid * tc`` .. of ``tc = ceil(m / nd)``). The last wave takes a
    record slot of every route of the workgroup's tokens from a local counter per global expert and writes the
    record into the owner's segment (expert, source rank) of ``TM`` slots; the other waves quantize the tokens and
    send each token's fp8 row and e8m0 scales to the arena row ``me * TM + token`` of every distinct rank that owns
    one of its experts (a thread owns 16 columns, two threads one scale group, eight threads one scale word), in
    ``_groups(epr)`` groups: a (token, rank) row in the group of the lowest local expert it serves on that rank.
    Once a group's stores retired the workgroup adds 1 to that group's counter on every rank, so an owner's experts
    of group g have every row once all workgroups of all ranks passed g. ``claim``: the role's own workgroup first
    takes its claim word (the record wave's exchange overlaps the row loads; verdict in plan word PW_HELP) and sends
    nothing if a helper took the role first (forward progress)."""
    layout = pool_layout(world, epr)
    pw = nt - 64  # threads that send rows
    chunks = H // 16
    passes = (chunks + pw - 1) // pw
    max_tok = (TM + nd - 1) // nd
    ng = _groups(epr)
    assert max_tok * TOPK <= 64

    @flyc.jit
    def dispatch(
        tbase, base, bid, me, m, ep, X, XS, TID, TW, pools, ctls, loc, claim_addr=None
    ):
        tx = fx.thread_idx.x
        if const_expr(claim):
            won = fx.Int32(1)
            if tx == nt - 64:
                old = _atomic_agent(llvm.AtomicBinOp.xchg, claim_addr, ep + 1)
                won = (old != ep + 1).select(fx.Int32(1), fx.Int32(0))
        ids_lds = base + PLAN_IDS
        tc = (m + (nd - 1)) // nd
        tok0 = bid * tc
        ntok = (m - tok0 < tc).select(m - tok0, tc)
        ntok = (ntok > 0).select(ntok, fx.Int32(0))
        tidr = buffer_ops.create_buffer_resource(
            TID, max_size=False, num_records_bytes=m * TOPK * 4
        )
        twr = buffer_ops.create_buffer_resource(
            TW, max_size=False, num_records_bytes=m * TOPK * 4
        )
        xr = buffer_ops.create_buffer_resource(
            X, max_size=False, num_records_bytes=m * (H * 2 if quant_in else H)
        )
        if const_expr(not quant_in):
            xsr = buffer_ops.create_buffer_resource(
                XS, max_size=False, num_records_bytes=m * (H // 32)
            )
        r = tx - pw
        tt, k = r // TOPK, r % TOPK
        ok = (tt < ntok) & (r < max_tok * TOPK)
        idx = (tok0 + tt) * TOPK + k
        eid = fx.Int32(0)
        wbits = fx.Int32(0)
        if tx >= pw:
            eid = fx.Int32(
                buffer_ops.buffer_load(tidr, idx, vec_width=1, dtype=fx.Int32, mask=ok)
            )
            wbits = fx.Int32(
                buffer_ops.buffer_load(twr, idx, vec_width=1, dtype=fx.Int32, mask=ok)
            )
            llvm.StoreOp(_raw(eid), _lds_ptr(ids_lds, r * 4), alignment=4)
        if tx < max_tok * TOPK:  # no sends until a present token's slot says otherwise
            llvm.StoreOp(
                _raw(fx.Int32(-1)),
                _lds_ptr(tbase, max_tok * TOKB + tx * 4),
                alignment=4,
            )

        def load_row(token, live):
            res = []
            for p in range_constexpr(passes):
                c = tx + p * pw
                msk = live & (c < chunks)
                if const_expr(quant_in):
                    for h in range_constexpr(2):
                        res.append(
                            Vec(
                                buffer_ops.buffer_load(
                                    xr,
                                    (token * H + c * 16) // 2 + 4 * h,
                                    vec_width=4,
                                    dtype=fx.Int32,
                                    mask=msk,
                                )
                            )
                        )
                else:
                    res.append(
                        Vec(
                            buffer_ops.buffer_load(
                                xr,
                                (token * H + c * 16) // 4,
                                vec_width=4,
                                dtype=fx.Int32,
                                mask=msk,
                            )
                        )
                    )
            return res

        per_row = 2 if quant_in else 1
        cur = load_row(tok0, (ntok > 0) & (tx < pw))
        if const_expr(claim):  # noqa: SIM102 - a trace-time gate around a dynamic if
            if tx == nt - 64:
                llvm.StoreOp(_raw(won), _lds_ptr(base, PW_HELP * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        def rest(cur):
            if tx >= pw:
                valid = ok & (eid >= 0) & (eid < epr * world)
                if valid:
                    dest = eid // epr
                    le = eid - dest * epr
                    pos = _atomic_agent(
                        llvm.AtomicBinOp.add, loc + (LOC_POS + eid) * 4, 1
                    )
                    rec = (fx.Int64(fx.Uint32(wbits)) << 32) | fx.Int64(
                        (me * TM + tok0 + tt) | (k << 24)
                    )
                    slot = (le * world + me) * TM + pos
                    _store64_sys(
                        _sel(pools, dest) + layout["meta"] + fx.Int64(slot) * 8, rec
                    )
            # rounds of consecutive groups, two per token held from 3 tokens on; with fewer (a short dispatch, little
            # to hide) one round, and every token goes out as soon as it is quantized
            nr0 = (2 * tc < ng).select(2 * tc, fx.Int32(ng))
            nr0 = (tc < 3).select(fx.Int32(1), nr0)
            gpr = (ng + nr0 - 1) // nr0  # groups per round
            nr = (ng + gpr - 1) // gpr
            direct = nr == 1
            # every token quantized once (the next one's row loading meanwhile) into the idle tile LDS: a thread reads
            # back only the chunks it wrote; per (token, slot) one word: -1, or the destination << 8 | dispatch group
            for i in range_constexpr(max_tok):
                token = tok0 + i
                nxt = (
                    load_row(token + 1, (ntok > i + 1) & (tx < pw))
                    if i + 1 < max_tok
                    else None
                )
                if (
                    ntok > i
                ):  # an absent token: no sends, no bookkeeping (its send words stay -1)
                    ids = [
                        _uniform(
                            fx.Int32(
                                llvm.load(
                                    T.i32,
                                    _lds_ptr(ids_lds, (i * TOPK + kk) * 4),
                                    alignment=4,
                                )
                            )
                        )
                        for kk in range_constexpr(TOPK)
                    ]
                    vld = [
                        (ids[kk] >= 0) & (ids[kk] < epr * world)
                        for kk in range_constexpr(TOPK)
                    ]
                    dst = [
                        vld[kk].select(ids[kk] // epr, fx.Int32(0))
                        for kk in range_constexpr(TOPK)
                    ]
                    lex = [
                        vld[kk].select(ids[kk] - dst[kk] * epr, fx.Int32(epr))
                        for kk in range_constexpr(TOPK)
                    ]
                    gos, infos = [], []
                    for kk in range_constexpr(TOPK):
                        dup = fx.Boolean(False)
                        for j in range_constexpr(kk):
                            dup = dup | (vld[j] & (dst[j] == dst[kk]))
                        lmin = lex[kk]
                        for j in range_constexpr(kk + 1, TOPK):
                            same = vld[j] & (dst[j] == dst[kk])
                            lmin = (same & (lex[j] < lmin)).select(lex[j], lmin)
                        go = vld[kk] & ~dup & (ntok > i)
                        gos.append(go)
                        infos.append(
                            go.select(
                                (dst[kk] << 8) | ((lmin * ng) // epr), fx.Int32(-1)
                            )
                        )
                    if tx < pw:
                        held = []
                        for p in range_constexpr(passes):
                            c = tx + p * pw
                            okc = c < chunks
                            if const_expr(quant_in):
                                v = []
                                for h in range_constexpr(2):
                                    for j in range_constexpr(4):
                                        dw = fx.Int32(cur[p * per_row + h][j])
                                        v += [
                                            (dw << 16).bitcast(fx.Float32),
                                            (dw & fx.Int32(-65536)).bitcast(fx.Float32),
                                        ]
                                amax = fx.math.absf(v[0])
                                for j in range_constexpr(1, 16):
                                    z = fx.math.absf(v[j])
                                    amax = (amax > z).select(amax, z)
                                z = amax.shuffle_xor(1, 64)
                                amax = (amax > z).select(amax, z)
                                e = _e8m0(amax)
                                scale = (e << 23).bitcast(fx.Float32)
                                w = [
                                    _fp8(
                                        _fp8(
                                            fx.Int32(0),
                                            v[4 * q],
                                            v[4 * q + 1],
                                            scale,
                                            False,
                                        ),
                                        v[4 * q + 2],
                                        v[4 * q + 3],
                                        scale,
                                        True,
                                    )
                                    for q in range_constexpr(4)
                                ]
                                code = Vec.from_elements(w, fx.Int32)
                                e1, e2, e3 = (
                                    e.shuffle_xor(2, 64),
                                    e.shuffle_xor(4, 64),
                                    e.shuffle_xor(6, 64),
                                )
                                word = (
                                    (e & 255)
                                    | ((e1 & 255) << 8)
                                    | ((e2 & 255) << 16)
                                    | ((e3 & 255) << 24)
                                )
                            else:
                                code = cur[p]
                                word = fx.Int32(
                                    buffer_ops.buffer_load(
                                        xsr,
                                        token * (H // 128) + c // 8,
                                        vec_width=1,
                                        dtype=fx.Int32,
                                        mask=okc & (tx % 8 == 0),
                                    )
                                )
                            held.append((c, okc, code, word))
                        if direct:
                            row = me * TM + token
                            for kk in range_constexpr(TOPK):
                                if gos[kk]:
                                    dbase = _sel(pools, dst[kk])
                                    rxr = buffer_ops.create_buffer_resource_from_addr(
                                        dbase + layout["rx"],
                                        num_records_bytes=world * TM * H,
                                    )
                                    rsr = buffer_ops.create_buffer_resource_from_addr(
                                        dbase + layout["rxs"],
                                        num_records_bytes=world * TM * (H // 32),
                                    )
                                    for c, okc, code, word in held:
                                        buffer_ops.buffer_store(
                                            code,
                                            rxr,
                                            (row * H + c * 16) // 4,
                                            mask=okc,
                                            cache_modifier=SYS,
                                        )
                                        buffer_ops.buffer_store(
                                            word,
                                            rsr,
                                            row * (H // 128) + c // 8,
                                            mask=okc & (tx % 8 == 0),
                                            cache_modifier=SYS,
                                        )
                        else:
                            for c, okc, code, word in held:
                                if okc:
                                    llvm.StoreOp(
                                        _raw(code),
                                        _lds_ptr(tbase, i * TOKB + c * 16),
                                        alignment=16,
                                    )
                                    if tx % 8 == 0:
                                        llvm.StoreOp(
                                            _raw(word),
                                            _lds_ptr(
                                                tbase, i * TOKB + H + (c // 8) * 4
                                            ),
                                            alignment=4,
                                        )
                    if tx == 0:
                        for kk in range_constexpr(TOPK):
                            llvm.StoreOp(
                                _raw(infos[kk]),
                                _lds_ptr(tbase, max_tok * TOKB + (i * TOPK + kk) * 4),
                                alignment=4,
                            )
                if i + 1 < max_tok:
                    cur = nxt
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            # lane l of every wave holds send word l (token l // 8, slot l % 8)
            sinfo = fx.Int32(
                llvm.load(
                    T.i32, _lds_ptr(tbase, max_tok * TOKB + (tx % 64) * 4), alignment=4
                )
            )
            for rd in range(fx.Int32(0), nr, fx.Int32(1)):
                g_lo = rd * gpr
                g_hi = g_lo + gpr
                if tx < pw:
                    for sl in range(fx.Int32(0), fx.Int32(max_tok * TOPK), fx.Int32(1)):
                        info = fx.Int32(fx.rocdl.readlane(T.i32, _raw(sinfo), _raw(sl)))
                        gk = info & 255
                        if (info >= 0) & (gk >= g_lo) & (gk < g_hi) & ~direct:
                            i = sl // TOPK
                            row = me * TM + tok0 + i
                            dbase = _sel(pools, info >> 8)
                            rxr = buffer_ops.create_buffer_resource_from_addr(
                                dbase + layout["rx"], num_records_bytes=world * TM * H
                            )
                            rsr = buffer_ops.create_buffer_resource_from_addr(
                                dbase + layout["rxs"],
                                num_records_bytes=world * TM * (H // 32),
                            )
                            for p in range_constexpr(passes):
                                c = tx + p * pw
                                okc = c < chunks
                                cc = okc.select(c, fx.Int32(0))
                                code = Vec(
                                    llvm.load(
                                        T.vec(4, T.i32),
                                        _lds_ptr(tbase, i * TOKB + cc * 16),
                                        alignment=16,
                                    )
                                )
                                word = fx.Int32(
                                    llvm.load(
                                        T.i32,
                                        _lds_ptr(tbase, i * TOKB + H + (cc // 8) * 4),
                                        alignment=4,
                                    )
                                )
                                buffer_ops.buffer_store(
                                    code,
                                    rxr,
                                    (row * H + c * 16) // 4,
                                    mask=okc,
                                    cache_modifier=SYS,
                                )
                                buffer_ops.buffer_store(
                                    word,
                                    rsr,
                                    row * (H // 128) + c // 8,
                                    mask=okc & (tx % 8 == 0),
                                    cache_modifier=SYS,
                                )
                    fx.rocdl.s_waitcnt(vmcnt=0)
                else:
                    fx.rocdl.s_waitcnt(
                        vmcnt=0
                    )  # the record wave: its records (and earlier signals) retired
                # the round's groups landed: their rows (and every record of the workgroup) retired on every rank; the
                # record wave signals each of them on every rank and never waits for its signals, so they do not hold
                # up the next round's stores
                fx.gpu.barrier()
                if tx >= pw:
                    # one lane per group of the round counts this workgroup locally; the rank's last workgroup past the
                    # group adds 1 to its counter on every rank (one remote atomic per rank and group, not per workgroup)
                    lg = tx - pw
                    gg = g_lo + lg
                    if (lg < gpr) & (gg < ng):
                        old = _atomic_agent(
                            llvm.AtomicBinOp.add, loc + (LOC_PHC + gg * 16) * 4, 1
                        )
                        if old == (ep + 1) * nd - 1:
                            for d in range_constexpr(world):
                                _atomic_sys_add(ctls[d] + (CTL_PH + gg * CNT_STRIDE), 1)

        if const_expr(claim):
            verdict = _uniform(
                llvm.load(T.i32, _lds_ptr(base, PW_HELP * 4), alignment=4)
            )
            # every wave has read the verdict before any wave goes on (the arrival wait rewrites the word; a lost
            # role skips rest and its barriers, so without this a late wave could read the next verdict)
            fx.gpu.barrier()
            if verdict != 0:
                rest(cur)
        else:
            rest(cur)

    return dispatch


@functools.cache
def compile_fused(
    *,
    world,
    epr,
    nd,
    nw,
    bm,
    kw,
    pf1,
    ni,
    nb1,
    tn2,
    pf2,
    nb2,
    hot,
    nwv,
    quant_in=True,
    fp8_ret=False,
    spin_cap=0,
    help_polls=HELP_POLLS,
):
    """One persistent launch of ``nw`` workgroups: dispatch (the first ``nd`` of them), GEMM1, GEMM2, combine.
    ``spin_cap``: 100 MHz ticks a wait on another rank may last before the launch traps (0: no cap).
    ``help_polls`` (1 .. ``HELP_POLLS_MAX``; any value gives the same output bits): the polls a wait on this rank's
    own work lasts before its waiter does that work itself (an untaken dispatch / count role, the lowest unpopped items
    of any queue) or holds its GEMM2 item back (its GEMM1 tiles sit unpopped), so no wait depends on a workgroup of
    this rank being resident. Waits on another rank stay waits: that rank's own resident workgroups do its work the
    same way, so every launch completes while any one of its workgroups runs.
    """
    assert isinstance(help_polls, int) and 1 <= help_polls <= HELP_POLLS_MAX
    nt = 64 * nwv
    g1, tn1, lds1 = _gemm1_tile(
        world=world, epr=epr, kw=kw, pf=pf1, bm=bm, ni=ni, nbuf=nb1, nwv=nwv, hot=hot
    )
    c1 = I // tn1
    g2, lds2 = _gemm2_tile(
        world=world,
        epr=epr,
        tn=tn2,
        bm=bm,
        pf=pf2,
        nbuf=nb2,
        signal=c1,
        hot=hot,
        nwv=nwv,
        fp8_ret=fp8_ret,
        help_polls=help_polls,
    )
    c2 = H // tn2
    lag = -(-LAG_WAVES * nw // c1)  # blocks of GEMM1 ahead of the first GEMM2 item
    dispatch = _dispatch_phase(
        world=world, epr=epr, nd=nd, nt=nt, quant_in=quant_in, claim=True
    )
    count = _count_phase(world=world, epr=epr, nt=nt, claim=True)
    # a waiter runs a role nobody took
    dispatch_h = _dispatch_phase(world=world, epr=epr, nd=nd, nt=nt, quant_in=quant_in)
    count_h = _count_phase(world=world, epr=epr, nt=nt)
    half = cnts_half(world, epr)
    assert PW_DEF + DEFER_CAP <= PLAN_IDS // 4 and nd + 2 <= LOC_POS - LOC_CLAIM
    ng = _groups(epr)
    plan_bytes = (PL_PI + epr * 64) * 4
    assert nd < nw and PLAN_IDS // 4 + 64 <= PL_PI
    red = _reduce_tile(world=world, epr=epr, tn2=tn2, nt=nt, fp8_ret=fp8_ret)
    rsplit = reduce_split(nt)  # tiles per token of the combine
    layout = pool_layout(world, epr)
    assert epr <= NE_MAX
    lds = max(lds1, lds2, world * epr * 4, dispatch_lds(nd))
    name = (
        f"moe_fused_ep{world}x{epr}_a8w4_relu2_norm_h8192_i4096_bm{bm}_g1_tn{tn1}_kw{kw}_pf{pf1}_r{nb1}"
        f"_g2_tn{tn2}_pf{pf2}_r{nb2}"
        f"_nd{nd}_nw{nw}_w{nwv}"
        + (
            f"_kb{kpb_for(nb1, KT1)}x{kpb_for(nb2, KT2)}"
            if max(kpb_for(nb1, KT1), kpb_for(nb2, KT2)) > 1
            else ""
        )
        + ("" if quant_in else "_fp8in")
        + ("_fp8ret" if fp8_ret else "")
        + (f"_cap{spin_cap}" if spin_cap else "")
        + (f"_h{help_polls}" if help_polls != HELP_POLLS else "")
    )

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds + plan_bytes, 16]

    @flyc.kernel(name=name, known_block_size=[nt, 1, 1])
    def kernel(
        X: fx.Tensor,
        XS: fx.Tensor,
        TID: fx.Tensor,
        TW: fx.Tensor,
        W13: fx.Tensor,
        WS13: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        W2: fx.Tensor,
        WS2: fx.Tensor,
        OUT: fx.Tensor,
        SCALE: fx.Tensor,
        LOC: fx.Tensor,
        READY: fx.Tensor,
        me: fx.Int32,
        m: fx.Int32,
        rows: fx.Int32,
        eps_bits: fx.Int32,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        p4: fx.Int64,
        p5: fx.Int64,
        p6: fx.Int64,
        p7: fx.Int64,
        c0: fx.Int64,
        c1_: fx.Int64,
        c2_: fx.Int64,
        c3: fx.Int64,
        c4: fx.Int64,
        c5: fx.Int64,
        c6: fx.Int64,
        c7: fx.Int64,
    ):
        pools = [p0, p1, p2, p3, p4, p5, p6, p7][:world]
        ctls = [c0, c1_, c2_, c3, c4, c5, c6, c7][:world]
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        plan = base + lds
        tx = fx.thread_idx.x
        lane, wave = tx % 64, fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        bid = fx.Int32(fx.block_idx.x)
        loc = _tensor_addr(LOC)
        ready = _tensor_addr(READY)
        pool = _sel(pools, me)
        ctl = _sel(ctls, me)
        xcd = _xcc_id()
        qh = loc + (LOC_QH + 16 * xcd) * 4
        done = loc + LOC_DONE * 4
        ep = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(LOC[LOC_EP]))))
        if bid < nd:
            dispatch(
                base,
                plan,
                bid,
                me,
                m,
                ep,
                X,
                XS,
                TID,
                TW,
                pools,
                ctls,
                loc,
                loc + (LOC_CLAIM + bid) * 4,
            )
        if bid == nd:
            count(base, me, m, ep, TID, pools, ctls, loc + (LOC_CLAIM + nd) * 4, plan)

        def plan_word(i):
            return fx.Int32(
                fx.rocdl.readfirstlane(
                    T.i32,
                    _raw(
                        fx.Int32(llvm.load(T.i32, _lds_ptr(plan, i * 4), alignment=4))
                    ),
                )
            )

        def roles_free():
            """(any role untaken, the lowest untaken role), uniform."""
            fr = fx.Int64(0)
            for r_ in range_constexpr((nd + 1 + 63) // 64):
                role = lane + 64 * r_
                ok_r = role <= nd
                cw = _load_sys(loc + (LOC_CLAIM + ok_r.select(role, fx.Int32(0))) * 4)
                fm = fx.Int64(fx.rocdl.ballot(T.i64, ok_r & (cw != ep + 1)))
                lo = fx.Int64(
                    llvm.call_intrinsic(
                        T.i64,
                        "llvm.ctpop.i64",
                        [_raw((fm & (fx.Int64(0) - fm)) - 1)],
                        [],
                        [],
                    )
                ) + fx.Int64(64 * r_)
                fr = ((fr == 0) & (fm != 0)).select(lo + 1, fr)
            return fr

        def steal():
            """Wave 0, a uniform result: pop the lowest unpopped item of any XCD's queue (``total`` if every
            queue is drained). Popping a queue's next item keeps each queue in index order.
            """
            hd = fx.Int32(0)
            if lane < XCDS:
                hd = _atomic_agent(
                    llvm.AtomicBinOp.add, loc + (LOC_QH + 16 * lane) * 4, 0
                )
            pos = lane + XCDS * hd
            key = ((lane < XCDS) & (pos < total)).select(pos, total)
            for sh in range_constexpr(3):
                o = key.shuffle_xor(1 << sh, 64)
                key = (o < key).select(o, key)
            kmin = _uniform(key)
            st = total
            if kmin < total:
                z = kmin % XCDS
                got = fx.Int32(0)
                if lane == 0:
                    got = z + XCDS * _atomic_agent(
                        llvm.AtomicBinOp.add, loc + (LOC_QH + 16 * z) * 4, 1
                    )
                st = _uniform(got)
            return st

        def pop():
            """Thread 0: the next work item, ``8 k + xcd`` from this XCD's queue (a die keeps the same weight slices in
            its L2). Each queue pops in index order; a queue whose XCD runs no workgroup of this launch is drained by
            ``steal`` once a wait gives up.
            """
            return xcd + XCDS * _atomic_agent(llvm.AtomicBinOp.add, qh, 1)

        first = fx.Int32(0)
        if tx == 0:
            first = pop()
        # Before any item: every rank's count flag, and every local role (dispatch workgroup b < nd, count nd)
        # taken, by its own workgroup at entry or, past help_polls polls, by this waiter, which then runs it here (its
        # workgroup is not resident, e.g. its XCD is held by another kernel). A role once taken runs to its end
        # without waiting, so every group wait of every rank then waits only for work that is running. The claim
        # words are read with the count flags, in the same round trip.
        a_aw = fx.Int32(1)
        a_lim = fx.Int64(0)
        while a_aw != 0:
            if wave == 0:
                a_got = (lane < world).select(
                    _load_sys(ctl + CTL_ARRIVE + lane * 64), ep + 1
                )
                a_fr = roles_free()
                a_n = fx.Int32(0)
                while (
                    (fx.rocdl.ballot(T.i64, (a_got - (ep + 1)) < 0) != 0) | (a_fr != 0)
                ) & (a_n < help_polls):
                    fx.rocdl.s_sleep(1)
                    a_lim = _spin_cap(a_lim, cap=spin_cap)
                    a_got = (lane < world).select(
                        _load_sys(ctl + CTL_ARRIVE + lane * 64), ep + 1
                    )
                    a_fr = roles_free()
                    a_n = a_n + 1
                a_st = fx.Int32(0)
                if (fx.rocdl.ballot(T.i64, (a_got - (ep + 1)) < 0) != 0) | (a_fr != 0):
                    a_st = fx.Int32(1)
                    if a_fr != 0:
                        a_rl = fx.Int32(a_fr - 1)
                        if lane == 0:
                            a_old = _atomic_agent(
                                llvm.AtomicBinOp.xchg,
                                loc + (LOC_CLAIM + a_rl) * 4,
                                ep + 1,
                            )
                            a_st = (a_old != ep + 1).select(a_rl + 2, fx.Int32(1))
                if lane == 0:
                    llvm.StoreOp(_raw(a_st), _lds_ptr(plan, PW_HELP * 4), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            a_aw = plan_word(PW_HELP)
            fx.gpu.barrier()  # every wave read the verdict before wave 0 writes the next one
            if a_aw >= 2:
                if a_aw - 2 < nd:
                    dispatch_h(
                        base,
                        plan,
                        a_aw - 2,
                        me,
                        m,
                        ep,
                        X,
                        XS,
                        TID,
                        TW,
                        pools,
                        ctls,
                        loc,
                    )
                else:
                    count_h(base, me, m, ep, TID, pools, ctls)
                fx.gpu.barrier()

        # every expert's records per source rank, as the sources counted them: inclusive prefix over the sources
        cnt_base = pool + layout["cnts"]
        cnt_base = (
            cnt_base + fx.Int64(ep & 1) * half
        )  # the count table of this call's parity
        okq = lane < world
        q_s = okq.select(lane, fx.Int32(0))
        nie = (epr + nwv - 1) // nwv
        # every load in flight before the first scan: one uncached round trip, not one per expert group
        vs = []
        for ie in range_constexpr(nie):
            e_c = wave + nwv * ie
            e_c = (e_c < epr).select(e_c, fx.Int32(0))
            vs.append(
                okq.select(
                    _load_sys(cnt_base + fx.Int64(q_s * epr + e_c) * 4), fx.Int32(0)
                )
            )
        for ie in range_constexpr(nie):
            e_w = wave + nwv * ie
            if e_w < epr:
                inc = _wave_incl_scan(vs[ie])
                llvm.StoreOp(
                    _raw(inc),
                    _lds_ptr(plan, (PL_PI + e_w * 64 + lane) * 4),
                    alignment=4,
                )
                if lane == 63:
                    llvm.StoreOp(_raw(inc), _lds_ptr(plan, e_w * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            c = (lane < epr).select(
                fx.Int32(llvm.load(T.i32, _lds_ptr(plan, lane * 4), alignment=4)),
                fx.Int32(0),
            )
            blocks = (c + (bm - 1)) // bm
            end = _wave_incl_scan(blocks)
            llvm.StoreOp(_raw(end), _lds_ptr(plan, 256 + lane * 4), alignment=4)
        if tx == 0:
            llvm.StoreOp(_raw(first), _lds_ptr(plan, 512), alignment=4)
            llvm.StoreOp(_raw(fx.Int32(-1)), _lds_ptr(plan, 131 * 4), alignment=4)
            for w_ in (PW_ABORT, PW_MODE, PW_NDEF):
                llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(plan, w_ * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        nblk = plan_word(64 + 63)
        need_ph = (
            ep + 1
        ) * world  # a group counter's value once every rank's workgroups all passed it
        n1 = nblk * c1
        total = n1 + nblk * c2
        nba = (nblk < lag).select(nblk, fx.Int32(lag))
        nbb = (
            nblk - nba
        )  # blocks whose GEMM1 runs interleaved with an earlier block's GEMM2
        ia = nba * c1
        ib = ia + nbb * (c1 + c2)
        meta = pool + layout["meta"]
        rx = pool + layout["rx"]
        rxs = pool + layout["rxs"]

        # a rank that received no block has no last GEMM2 tile to post its finish counter: the first workgroup here
        # takes the post (an epoch-tagged exchange, as the roles), so it does not wait for any one workgroup. The word
        # holds the epoch + 1 of the last call that posted (LOC starts zeroed, epoch 0 -> 1); a stale word can only
        # equal ep + 1 again after 2^32 calls, the same bound as every epoch-tagged word here
        if (nblk == 0) & (tx == 0):
            f_old = _atomic_agent(
                llvm.AtomicBinOp.xchg, loc + (LOC_CLAIM + nd + 1) * 4, ep + 1
            )
            if f_old != ep + 1:
                for r in range_constexpr(world):
                    _atomic_sys_add(ctls[r] + (CTL_FIN + 64 * me), 1)

        item = plan_word(128)
        go = fx.Int32(1)
        f_lim = fx.Int64(0)
        while go != 0:
            while item < total:
                f_mode = plan_word(PW_MODE)
                f_nxt = fx.Int32(0)
                if (tx == 0) & (f_mode == 0):
                    f_nxt = pop()
                # interleaved order: GEMM1 of the first `lag` blocks, then groups (GEMM1 of block lag + g, GEMM2 of block
                # g), then the last GEMM2 blocks; a GEMM2 item always follows its block's GEMM1 items by >= lag * c1
                # items, and the return stores spread over the whole GEMM phase instead of crowding its second half
                in_a = item < ia
                in_b = item < ib
                rb = item - ia
                g = rb // (c1 + c2)
                o = rb - g * (c1 + c2)
                rc = item - ib
                is1 = in_a | (in_b & (o < c1))
                mb = in_a.select(
                    item // c1,
                    in_b.select((o < c1).select(g + lag, g), nbb + rc // c2),
                )
                nbt = in_a.select(
                    item % c1, in_b.select((o < c1).select(o, o - c1), rc % c2)
                )
                e = fx.Int32(0)
                for sh in range_constexpr(5, -1, -1):
                    cand = e + (1 << sh)
                    e = ((cand <= epr) & (plan_word(64 + cand - 1) <= mb)).select(
                        cand, e
                    )
                fb = (e == 0).select(
                    fx.Int32(0), plan_word(64 + (e > 0).select(e - 1, fx.Int32(0)))
                )
                # block b of an expert with nbe blocks takes records b, b + nbe, ...: records arrive clustered by source
                # rank, so a contiguous split sends a hot expert's GEMM2 returns over one or two links at a time
                j0 = mb - fb
                js = plan_word(64 + e) - fb
                cnt = plan_word(e)
                multi = (plan_word(64 + e) - fb) > 1
                # the expert's rows and records landed once every workgroup of every rank passed its dispatch group
                ph = (e * ng) // epr
                # wave 0 reads every group counter at once and keeps the longest complete prefix of groups (wrap-safe:
                # the counters only grow)
                if wave == 0:
                    g_seen = fx.Int32(
                        llvm.load(T.i32, _lds_ptr(plan, 131 * 4), alignment=4)
                    )
                    if ph > g_seen:
                        g_gp = (lane < ng).select(
                            _load_sys(ctl + CTL_PH + lane * CNT_STRIDE), need_ph
                        )
                        g_pend = fx.Int64(fx.rocdl.ballot(T.i64, (g_gp - need_ph) < 0))
                        g_lim = fx.Int64(0)
                        while (g_pend & ((fx.Int64(2) << fx.Int64(ph)) - 1)) != 0:
                            fx.rocdl.s_sleep(1)
                            g_lim = _spin_cap(g_lim, cap=spin_cap)
                            g_gp = (lane < ng).select(
                                _load_sys(ctl + CTL_PH + lane * CNT_STRIDE), need_ph
                            )
                            g_pend = fx.Int64(
                                fx.rocdl.ballot(T.i64, (g_gp - need_ph) < 0)
                            )
                        g_low = g_pend & (fx.Int64(0) - g_pend)
                        g_done_n = fx.Int64(
                            llvm.call_intrinsic(
                                T.i64, "llvm.ctpop.i64", [_raw(g_low - 1)], [], []
                            )
                        )
                        g_done_n = (g_pend == 0).select(fx.Int64(ng), g_done_n)
                        if lane == 0:
                            llvm.StoreOp(
                                _raw(fx.Int32(g_done_n) - 1),
                                _lds_ptr(plan, 131 * 4),
                                alignment=4,
                            )
                fx.gpu.barrier()

                pi = plan + (PL_PI + e * 64) * 4
                if is1:
                    g1(
                        base,
                        mb,
                        nbt,
                        e,
                        j0,
                        js,
                        cnt,
                        multi,
                        rx,
                        rxs,
                        meta,
                        pi,
                        W13,
                        WS13,
                        Q,
                        S,
                        rows,
                        ready,
                    )
                else:
                    g2(
                        base,
                        mb,
                        nbt,
                        e,
                        j0,
                        js,
                        cnt,
                        multi,
                        meta,
                        pi,
                        Q,
                        S,
                        W2,
                        WS2,
                        pools,
                        rows,
                        ready,
                        done,
                        nblk,
                        ctls,
                        me,
                        plan,
                    )
                fx.gpu.barrier()
                # the next item: the own queue's (popped one item ahead) until a READY wait gave up or the finish wait
                # found undrained queues; from then on (help) the lowest unpopped item of any queue, popped here, and
                # once every queue is drained the held-back items, last first
                if wave == 0:
                    f_ab = plan_word(PW_ABORT)
                    f_ndf = plan_word(PW_NDEF)
                    f_md = plan_word(PW_MODE)
                    f_nx = (f_mode == 0).select(_uniform(f_nxt), total)
                    # a wave-uniform branch around lane 0's stores
                    if f_ab != 0:  # noqa: SIM102
                        if lane == 0:
                            llvm.StoreOp(
                                _raw(item),
                                _lds_ptr(plan, (PW_DEF + f_ndf) * 4),
                                alignment=4,
                            )
                            llvm.StoreOp(
                                _raw(f_ndf + 1),
                                _lds_ptr(plan, PW_NDEF * 4),
                                alignment=4,
                            )
                            llvm.StoreOp(
                                _raw(fx.Int32(0)),
                                _lds_ptr(plan, PW_ABORT * 4),
                                alignment=4,
                            )
                            llvm.StoreOp(
                                _raw(fx.Int32(1)),
                                _lds_ptr(plan, PW_MODE * 4),
                                alignment=4,
                            )
                    f_ndf = f_ndf + f_ab
                    if (f_nx >= total) & ((f_md | f_ab) != 0):
                        f_nx = steal()
                        if (f_nx >= total) & (f_ndf > 0):
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            f_nx = plan_word(PW_DEF + f_ndf - 1)
                            if lane == 0:
                                llvm.StoreOp(
                                    _raw(f_ndf - 1),
                                    _lds_ptr(plan, PW_NDEF * 4),
                                    alignment=4,
                                )
                    if lane == 0:
                        llvm.StoreOp(_raw(f_nx), _lds_ptr(plan, 512), alignment=4)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                item = plan_word(128)

            # every rank's GEMM2 done (bounded): past help_polls polls a waiter pops what is left in the queues (a queue of
            # an XCD with no resident workgroup of this launch), then waits again
            if wave == 0:
                f_got = (lane < world).select(
                    _load_sys(ctl + CTL_FIN + lane * 64), ep + 1
                )
                f_n = fx.Int32(0)
                while (fx.rocdl.ballot(T.i64, (f_got - (ep + 1)) < 0) != 0) & (
                    f_n < help_polls
                ):
                    fx.rocdl.s_sleep(1)
                    f_lim = _spin_cap(f_lim, cap=spin_cap)
                    f_got = (lane < world).select(
                        _load_sys(ctl + CTL_FIN + lane * 64), ep + 1
                    )
                    f_n = f_n + 1
                f_still = fx.Int32(0)
                f_sti = total
                if fx.rocdl.ballot(T.i64, (f_got - (ep + 1)) < 0) != 0:
                    f_still = fx.Int32(1)
                    f_sti = steal()
                if lane == 0:
                    llvm.StoreOp(_raw(f_sti), _lds_ptr(plan, 512), alignment=4)
                    llvm.StoreOp(_raw(f_still), _lds_ptr(plan, PW_FIN * 4), alignment=4)
                    if f_sti < total:
                        llvm.StoreOp(
                            _raw(fx.Int32(1)),
                            _lds_ptr(plan, PW_MODE * 4),
                            alignment=4,
                        )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            go = plan_word(PW_FIN)
            item = plan_word(128)
            fx.gpu.barrier()  # every wave read the verdicts before wave 0 writes the next ones

        fx.gpu.barrier()
        for t in range(bid, m * rsplit, fx.Int32(nw)):
            red(
                base,
                t // rsplit,
                t % rsplit,
                TID,
                TW,
                SCALE,
                pool + layout["slots"],
                pool + layout["ssq"],
                OUT,
                m,
                eps_bits.bitcast(fx.Float32),
            )

        fx.gpu.barrier()
        if tx == 0:
            last = fx.Int32(0)
            old = _atomic_agent(
                llvm.AtomicBinOp.add,
                loc + (LOC_RETIRE_G + 16 * (bid % RETIRE_GROUPS)) * 4,
                1,
            )
            if old == nw // RETIRE_GROUPS - 1:
                old2 = _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_RETIRE * 4, 1)
                last = (old2 == RETIRE_GROUPS - 1).select(fx.Int32(1), fx.Int32(0))
            llvm.StoreOp(_raw(last), _lds_ptr(plan, 516), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if plan_word(129) == 1:
            for w in range_constexpr((world * epr + nt - 1) // nt):
                if tx + w * nt < world * epr:
                    _atomic_agent(
                        llvm.AtomicBinOp.xchg, loc + (LOC_POS + tx + w * nt) * 4, 0
                    )
            if tx < RETIRE_GROUPS:
                _atomic_agent(
                    llvm.AtomicBinOp.xchg, loc + (LOC_RETIRE_G + 16 * tx) * 4, 0
                )
            if tx < XCDS:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + (LOC_QH + 16 * tx) * 4, 0)
            if tx == 0:
                _atomic_agent(llvm.AtomicBinOp.xchg, done, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_RETIRE * 4, 0)
                _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_EP * 4, 1)

    @flyc.jit
    def launch(
        X: fx.Tensor,
        XS: fx.Tensor,
        TID: fx.Tensor,
        TW: fx.Tensor,
        W13: fx.Tensor,
        WS13: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        W2: fx.Tensor,
        WS2: fx.Tensor,
        OUT: fx.Tensor,
        SCALE: fx.Tensor,
        LOC: fx.Tensor,
        READY: fx.Tensor,
        me: fx.Int32,
        m: fx.Int32,
        rows: fx.Int32,
        eps_bits: fx.Int32,
        p0: fx.Int64,
        p1: fx.Int64,
        p2: fx.Int64,
        p3: fx.Int64,
        p4: fx.Int64,
        p5: fx.Int64,
        p6: fx.Int64,
        p7: fx.Int64,
        c0: fx.Int64,
        c1_: fx.Int64,
        c2_: fx.Int64,
        c3: fx.Int64,
        c4: fx.Int64,
        c5: fx.Int64,
        c6: fx.Int64,
        c7: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(
            X,
            XS,
            TID,
            TW,
            W13,
            WS13,
            Q,
            S,
            W2,
            WS2,
            OUT,
            SCALE,
            LOC,
            READY,
            me,
            m,
            rows,
            eps_bits,
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            c0,
            c1_,
            c2_,
            c3,
            c4,
            c5,
            c6,
            c7,
        ).launch(grid=(nw, 1, 1), block=(nt, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
