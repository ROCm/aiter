# SPDX-License-Identifier: MIT
"""Naive MegaMoE step 3: mori's dispatch and combine replaced by plain pushes
over one cco symmetric arena per rank.

Every rank keeps the same regions at the same offsets (arena_regions), so rank
p's region is ``peers[p] + offset``: ``peers`` is the device table of every
rank's arena base that peer_table fills once from the cco window. The other
kernels take that table instead of the window, so a single-GPU test can point
it at plain buffers standing in for the ranks.

The recv rows are token-major like mori's, without its slot atomics: source
rank s's token t lands in row s * max_tokens + t of every rank it goes to, so
the expert compute reads them as it read mori's.

    peer_table  one wave: peers[p] = cco lsa_ptr(window, p, 0)
    dispatch    a workgroup per token slot of this rank: its topk ids and weights
                to every rank (-1 ids past the token count, so no rank keeps a
                stale row), its fp4 / e8m0 row to every rank owning one of its
                experts
    barrier     one wave, a lane per peer: release, push this rank's phase to
                every peer's slot, wait for every peer's push, acquire
    combine     a workgroup per recv row that hit a local expert: its result
                (the expert compute already summed the token's local routes) to
                comb[this rank, token] of the source rank
    reduce      a workgroup per local token: sum of comb[p, token] over the ranks
                p it went to, in rank order, fp32
    combine_pull
                combine + barrier + reduce in one kernel, reading instead of
                pushing: a workgroup per local token; workgroup 0 first tells
                every rank this rank's y is ready, then the workgroup waits for
                the ranks its token went to and reads their y rows of it (per
                lane into VGPRs, or one TDM per row into LDS), summed as reduce
                sums them

A push reaches the peer by the time its kernel retires; the barrier after it
orders it before the peer's reads, the kernel-boundary ordering production's
fused combine relies on too. The pull reads rows an earlier kernel wrote on the
peer: the peer's release before its ready store and the reader's acquire after
its wait order them.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
import torch
from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import _ArenaLayout
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import tdm_prims as TDM
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import readfirstlane
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

WAVE = 32
BLOCK = 256  # dispatch / combine / reduce workgroup


def ceildiv(a, b):
    return (a + b - 1) // b


def arena_regions(*, world, max_tokens, hidden, topk):
    """(name, bytes) of every region of one rank's arena, in layout order."""
    rows = world * max_tokens  # recv rows: source rank s's token t at s * max_tokens + t
    return [
        ("recv_x", rows * hidden // 2),  # fp4 rows
        ("recv_scale", rows * hidden // 32),  # e8m0 rows
        ("recv_ids", rows * topk * 4),  # global topk ids
        ("recv_wts", rows * topk * 4),  # topk weights
        # [recv row, hidden] bf16: each recv row's result (the weighted sum of its
        # local routes), in the arena so its source rank can read it from here
        ("y", rows * hidden * 2),
        ("comb", world * max_tokens * hidden * 2),  # [from rank, token, hidden] bf16
        ("barrier", world * 8),  # the last phase each peer pushed here
        ("ready", world * 8),  # the last phase each peer said its y is ready at
    ]


def arena_layout(**geometry):
    """Offsets (256 B aligned) and total bytes of arena_regions(**geometry)."""
    return _ArenaLayout.of(arena_regions(**geometry))


def region(arena, layout, name, dtype, shape):
    """A region of one arena (a uint8 tensor over all of it) as a `shape` tensor."""
    off = layout.offsets[name]
    n = dict(layout.regions)[name]
    count = torch.Size(shape).numel()
    return arena[off : off + n].view(dtype)[:count].view(shape)


def global_load(addr, elem=fx.Int32, count=1):
    """`count` elements at a 64-bit global address (per lane), in one load."""
    ptr = fx.inttoptr(
        fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, count * elem.width // 8),
        fx.Int64(addr),
    )
    return fx.generic_load(ptr, count=count)


def lds_load(addr, elem=fx.Int32, count=1):
    """`count` elements at a 32-bit LDS byte address (per lane), in one load."""
    ptr = fx.inttoptr(
        fx.PointerType.get(elem.ir_type, fx.AddressSpace.Shared, count * elem.width // 8),
        fx.Int32(addr),
    )
    return fx.generic_load(ptr, count=count)


def global_store(addr, value):
    """Store a scalar or vector at a 64-bit global address (per lane)."""
    elem = value.dtype if isinstance(value, Vec) else type(value)
    count = value.shape[0] if isinstance(value, Vec) else 1
    ptr = fx.inttoptr(
        fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, count * elem.width // 8),
        fx.Int64(addr),
    )
    fx.generic_store(ptr, value)


@flyc.jit
def copy_row(dst, src, tid, *, nbytes):
    """The block copies nbytes (a multiple of 16) from src to dst, 16 B per lane."""
    units = nbytes // 16
    for i in range_constexpr(ceildiv(units, BLOCK)):
        u = tid + i * BLOCK
        if u < units:
            global_store(dst + fx.Int64(u) * 16, global_load(src + fx.Int64(u) * 16, count=4))


def peer_base(peers, rank):
    """Arena base of `rank` (per lane), from the peer table."""
    return global_load(fx.Int64(fx.ptrtoint(peers)) + fx.Int64(rank) * 8, fx.Int64)


def on_rank(eid, rank, experts_per_rank):
    """Whether global expert eid (-1: none) lives on `rank`."""
    return (eid >= rank * experts_per_rank) & (eid < (rank + 1) * experts_per_rank)


def went_to(ids, rank, experts_per_rank):
    """Whether a token with global topk ids `ids` (a list) went to `rank`."""
    hit = on_rank(ids[0], rank, experts_per_rank)
    for k in range(1, len(ids)):
        hit = hit | on_rank(ids[k], rank, experts_per_rank)
    return hit


@functools.cache
def build_peer_table(world):
    assert world <= WAVE

    @flyc.kernel(name=f"naive_moe_peer_table_w{world}", known_block_size=[WAVE, 1, 1])
    def kernel(window: fx.Int64, peers: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        if tid < world:
            ptr_buf_tensor(peers, fx.Int64)[tid] = fx.Int64(cco.Window(window).lsa_ptr(tid, 0))

    @flyc.jit
    def launch(window: fx.Int64, peers: fx.Pointer, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        kernel(window, peers).launch(grid=(1, 1, 1), block=(WAVE, 1, 1), stream=stream)

    return launch


@functools.cache
def build_barrier(world):
    assert world <= WAVE

    @flyc.kernel(name=f"naive_moe_barrier_w{world}", known_block_size=[WAVE, 1, 1])
    def kernel(
        peers: fx.Pointer,  # [world] int64 arena bases
        off_slots: fx.Int64,  # the "barrier" region: [world] int64, slot p = p's phase
        phase: fx.Pointer,  # [1] int64, this rank's next phase (starts at 1)
        rank: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        phase_t = ptr_buf_tensor(phase, fx.Int64)
        now = phase_t[0]
        if tid < world:
            comm_ops.fence_system_release()
            comm_ops.store_i64_global_system(
                peer_base(peers, tid) + off_slots + fx.Int64(rank) * 8, now
            )
            # `>=`: a faster peer may already have pushed its next phase.
            comm_ops.spin_until_ge_i64(
                peer_base(peers, rank) + off_slots + fx.Int64(tid) * 8, now
            )
            comm_ops.fence_system_acquire()
        if tid == 0:
            phase_t[0] = now + 1

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_slots: fx.Int64,
        phase: fx.Pointer,
        rank: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(peers, off_slots, phase, rank).launch(
            grid=(1, 1, 1), block=(WAVE, 1, 1), stream=stream
        )

    return launch


@functools.cache
def build_dispatch(world, max_tokens, hidden, topk, experts_per_rank):
    ROW, SCALE = hidden // 2, hidden // 32  # bytes of one fp4 row, one e8m0 row
    assert ROW % 16 == 0 and SCALE % 16 == 0 and topk <= BLOCK

    @flyc.kernel(
        name=f"naive_moe_dispatch_w{world}_t{max_tokens}_h{hidden}_k{topk}",
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,
        off_x: fx.Int64,
        off_scale: fx.Int64,
        off_ids: fx.Int64,
        off_wts: fx.Int64,
        x: fx.Pointer,  # [>= tokens, hidden/2] fp4
        x_scale: fx.Pointer,  # [>= tokens, hidden/32] e8m0
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids
        topk_weights: fx.Pointer,  # [tokens, topk] fp32
        rank: fx.Int32,
        tokens: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        t = fx.Int32(fx.block_idx.x)  # token slot, < max_tokens
        live = t < tokens
        tt = live.select(t, 0)  # reads stay inside the tensors
        ids_t = ptr_buf_tensor(topk_ids)
        ids = [live.select(fx.Int32(ids_t[tt * topk + k]), -1) for k in range_constexpr(topk)]
        slot = fx.Int64(rank) * max_tokens + fx.Int64(t)  # row on every rank
        x_row = fx.Int64(fx.ptrtoint(x)) + fx.Int64(tt) * ROW
        s_row = fx.Int64(fx.ptrtoint(x_scale)) + fx.Int64(tt) * SCALE
        for p in range_constexpr(world):
            base = peer_base(peers, p)
            if tid < topk:  # ids and weights to every rank
                k_id = live.select(fx.Int32(ids_t[tt * topk + tid]), -1)
                k_w = ptr_buf_tensor(topk_weights, fx.Float32)[tt * topk + tid]
                global_store(base + off_ids + (slot * topk + fx.Int64(tid)) * 4, k_id)
                global_store(base + off_wts + (slot * topk + fx.Int64(tid)) * 4, k_w)
            hit = on_rank(ids[0], p, experts_per_rank)
            for k in range_constexpr(1, topk):
                hit = hit | on_rank(ids[k], p, experts_per_rank)
            if hit:  # the row only to the ranks that need it
                copy_row(base + off_x + slot * ROW, x_row, tid, nbytes=ROW)
                copy_row(base + off_scale + slot * SCALE, s_row, tid, nbytes=SCALE)

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_x: fx.Int64,
        off_scale: fx.Int64,
        off_ids: fx.Int64,
        off_wts: fx.Int64,
        x: fx.Pointer,
        x_scale: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        rank: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            peers, off_x, off_scale, off_ids, off_wts, x, x_scale, topk_ids,
            topk_weights, rank, tokens,
        ).launch(grid=(max_tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream)  # fmt: skip

    return launch


@functools.cache
def build_combine(world, max_tokens, hidden, topk, experts_per_rank):
    ROW_BYTES = hidden * 2

    @flyc.kernel(
        name=f"naive_moe_combine_w{world}_t{max_tokens}_h{hidden}_k{topk}",
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,
        off_comb: fx.Int64,
        recv_ids: fx.Pointer,  # [world * max_tokens, topk] int32, this rank's recv rows
        out: fx.Pointer,  # [world * max_tokens, hidden] bf16, their results
        rank: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        j = fx.Int32(fx.block_idx.x)  # recv row = src * max_tokens + t
        src = j // max_tokens
        t = j - src * max_tokens
        ids_t = ptr_buf_tensor(recv_ids)
        hit = on_rank(fx.Int32(ids_t[j * topk]), rank, experts_per_rank)
        for k in range_constexpr(1, topk):
            hit = hit | on_rank(fx.Int32(ids_t[j * topk + k]), rank, experts_per_rank)
        if hit:
            dst = peer_base(peers, src) + off_comb + (fx.Int64(rank) * max_tokens + fx.Int64(t)) * ROW_BYTES
            copy_row(dst, fx.Int64(fx.ptrtoint(out)) + fx.Int64(j) * ROW_BYTES, tid, nbytes=ROW_BYTES)

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_comb: fx.Int64,
        recv_ids: fx.Pointer,
        out: fx.Pointer,
        rank: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(peers, off_comb, recv_ids, out, rank).launch(
            grid=(world * max_tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


@functools.cache
def build_reduce(world, max_tokens, hidden, topk, experts_per_rank):
    UNITS = hidden // 8  # 8 bf16 (16 B) per lane per step
    ROW_BYTES = hidden * 2

    @flyc.kernel(
        name=f"naive_moe_reduce_w{world}_t{max_tokens}_h{hidden}_k{topk}",
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        comb: fx.Pointer,  # [world, max_tokens, hidden] bf16, this rank's comb region
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids
        out: fx.Pointer,  # [tokens, hidden] bf16
    ):
        tid = fx.Int32(fx.thread_idx.x)
        t = fx.Int32(fx.block_idx.x)
        ids_t = ptr_buf_tensor(topk_ids)
        ids = [fx.Int32(ids_t[t * topk + k]) for k in range_constexpr(topk)]
        used = []  # per rank: did the token go there
        for p in range_constexpr(world):
            hit = on_rank(ids[0], p, experts_per_rank)
            for k in range_constexpr(1, topk):
                hit = hit | on_rank(ids[k], p, experts_per_rank)
            used.append(hit)
        comb_addr = fx.Int64(fx.ptrtoint(comb))
        out_row = fx.Int64(fx.ptrtoint(out)) + fx.Int64(t) * ROW_BYTES
        for i in range_constexpr(ceildiv(UNITS, BLOCK)):
            u = tid + i * BLOCK
            if u < UNITS:
                acc = [fx.Float32(0.0)] * 8
                for p in range_constexpr(world):
                    row = comb_addr + (fx.Int64(p * max_tokens) + fx.Int64(t)) * ROW_BYTES
                    v = Vec(global_load(row + fx.Int64(u) * 16, fx.Int16, 8))
                    v = v.bitcast(fx.BFloat16).to(fx.Float32)
                    # a rank the token did not go to left a stale row: select, not add
                    acc = [acc[e] + used[p].select(v[e], fx.Float32(0.0)) for e in range_constexpr(8)]
                res = Vec.from_elements(acc, fx.Float32).to(fx.BFloat16).bitcast(fx.Int16)
                global_store(out_row + fx.Int64(u) * 16, res)

    @flyc.jit
    def launch(
        comb: fx.Pointer,
        topk_ids: fx.Pointer,
        out: fx.Pointer,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(comb, topk_ids, out).launch(
            grid=(tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


STAMP_SLOTS = 64  # combine_pull stamps: the last 64 calls, slot = phase % 64 (a power of 2)
# start, signalled, polled, acquired, loaded, stored (steady_now ticks), phase, rank,
# mask of the ranks the token went to, -
STAMP_FIELDS = 10


def steady_now():
    """Constant-rate device clock, i64 ticks. gfx12 has no s_memrealtime
    (comm_ops.memrealtime does not select there); FlyDSL has no timer API, and
    llvm.readsteadycounter lowers to s_sendmsg_rtn_b64 REALTIME, as
    mega_moe_gfx1250.s1f_stage1._now uses it."""
    return fx.Int64(_llvm.call_intrinsic(T.i64, "llvm.readsteadycounter", [], [], []))


@functools.cache
def build_combine_pull(
    world, max_tokens, hidden, topk, experts_per_rank, max_iters=0, stamps=False, read="vgpr"
):
    """read: how the rows are pulled.
      "vgpr"  every lane global_loads its 16 B of every rank's row into VGPRs; every
              wave waits for the ranks the token went to and acquires.
      "tdm"   wave p < world waits for rank p (if the token went there), acquires,
              and moves the whole row into LDS with one TDM; after a workgroup
              barrier every lane sums its 16 B out of LDS.
    Both sum in rank order, fp32: the same bits.
    max_iters > 0 (tests): a wait traps after that many polls instead of hanging.
    stamps (diagnostics): thread 0 of every workgroup records when it starts, has
    signalled, has polled, has acquired, has its loads back (tdm: past the
    barrier, every row in LDS) and has its stores done into ts[phase %
    STAMP_SLOTS, t]; the waits it adds for that cost a little. Under "tdm" thread
    0's poll and acquire are wave 0's, i.e. rank 0's row's."""
    UNITS = hidden // 8  # 8 bf16 (16 B) per lane per step
    STEPS = ceildiv(UNITS, BLOCK)
    ROW_BYTES = hidden * 2
    assert world <= WAVE and hidden % 8 == 0 and read in ("vgpr", "tdm")
    # TDM: one 1 x hidden bf16 tile per row; rows start on 128 B (y's rows do:
    # the region is 256 B aligned and ROW_BYTES a multiple of 128).
    # A wave per source rank.
    assert read != "tdm" or (
        hidden <= TDM.TDM_MAX_DIM and ROW_BYTES % 128 == 0 and world <= BLOCK // WAVE
    )

    @flyc.kernel(
        name=f"naive_moe_combine_pull_w{world}_t{max_tokens}_h{hidden}_k{topk}"
        + ("_tdm" if read == "tdm" else ""),
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,  # [world] int64 arena bases
        off_y: fx.Int64,  # the "y" region: [world * max_tokens, hidden] bf16
        off_ready: fx.Int64,  # the "ready" region: [world] int64, slot p = p's phase
        phase: fx.Pointer,  # [1] int64, the barrier's next phase: read, not advanced
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids
        out: fx.Pointer,  # [tokens, hidden] bf16
        rank: fx.Int32,
        ts: fx.Pointer,  # stamps only: [STAMP_SLOTS, max_tokens, STAMP_FIELDS] int64
    ):
        tid = fx.Int32(fx.thread_idx.x)
        t = fx.Int32(fx.block_idx.x)
        if const_expr(stamps):
            s_start = steady_now()
        now = ptr_buf_tensor(phase, fx.Int64)[0]
        # 1. This rank's y is ready (gather_reduce, the kernel before, wrote it):
        # one lane per rank of workgroup 0. It only signals, so it never waits on
        # a workgroup that is not running yet.
        if (t == 0) & (tid < world):
            comm_ops.fence_system_release()
            comm_ops.store_i64_global_system(
                peer_base(peers, tid) + off_ready + fx.Int64(rank) * 8, now
            )
        if const_expr(stamps):
            s_signal = steady_now()

        ids_t = ptr_buf_tensor(topk_ids)
        ids = [fx.Int32(ids_t[t * topk + k]) for k in range_constexpr(topk)]
        used = [went_to(ids, p, experts_per_rank) for p in range_constexpr(world)]
        row = (fx.Int64(rank) * max_tokens + fx.Int64(t)) * ROW_BYTES

        def unit(i):
            """Lane's 16 B unit of the row at step i (lanes past the row: unit 0)."""
            u = tid + i * BLOCK
            if const_expr((i + 1) * BLOCK > UNITS):
                u = (u < UNITS).select(u, 0)
            return u

        if const_expr(read == "tdm"):
            # 2. Wave p < world pulls rank p's row of the token, if the token went
            # there, with one TDM into LDS slot p: it waits for p's ready signal
            # (not for its own rank's: gather_reduce ran before on this stream),
            # acquires, then issues. The other waves only sum. The peer table is
            # static: read before the wait.
            smem = fx.SharedAllocator(static=False)
            tiles_ptr = smem.allocate(world * ROW_BYTES, 128)._ptr
            tiles = fx.Int32(
                arith.index_cast(T.i32, fx.index_cast(T.index, fx.ptrtoint(tiles_ptr)))
            )
            wave = fx.Int32(readfirstlane(T.i32, fx.Int32(tid // WAVE).ir_value()))
            src = (wave < world).select(wave, rank)
            pull = (wave < world) & went_to(ids, src, experts_per_rank)
            remote = pull & (src != rank)
            src_row = peer_base(peers, src) + off_y + row
            row_tile = TDM.tdm_group1(hidden, 1, 2)
            if remote & (tid % WAVE == 0):
                comm_ops.spin_until_ge_i64(
                    peer_base(peers, rank) + off_ready + fx.Int64(src) * 8, now,
                    max_iters=max_iters,
                )  # fmt: skip
            if const_expr(stamps):
                s_poll = steady_now()
            if remote:
                comm_ops.fence_system_acquire()
            if const_expr(stamps):
                s_wait = steady_now()
            if pull:
                TDM.tdm_load(TDM.tdm_group0(tiles + src * ROW_BYTES, src_row), row_tile)
            TDM.tdm_wait(0)
            # Every row this workgroup pulled is in LDS. A slot of a rank the token
            # did not go to stays unwritten; the sum selects 0 for it.
            gpu.barrier()
            if const_expr(stamps):
                s_load = steady_now()
            # 3. vals[step][rank] out of LDS
            vals = [
                [Vec(lds_load(tiles + p * ROW_BYTES + unit(i) * 16, fx.Int16, 8))
                 for p in range_constexpr(world)]
                for i in range_constexpr(STEPS)
            ]  # fmt: skip
        else:
            # Row rank * max_tokens + t of every rank's y. A rank the token did not
            # go to reads this rank's own row instead (local, no wait) and adds 0,
            # as reduce selects 0 for it. The peer table is static: read before
            # the wait.
            bases = [
                peer_base(peers, used[p].select(fx.Int32(p), rank)) + off_y + row
                for p in range_constexpr(world)
            ]

            # 2. Every wave waits for the other ranks the token went to (a lane per
            # rank), then acquires for its own reads below. This rank's y needs no
            # wait: gather_reduce ran before on this stream.
            lane = tid % WAVE
            if (lane < world) & (lane != rank) & went_to(ids, lane, experts_per_rank):
                comm_ops.spin_until_ge_i64(
                    peer_base(peers, rank) + off_ready + fx.Int64(lane) * 8, now,
                    max_iters=max_iters,
                )  # fmt: skip
            if const_expr(stamps):
                s_poll = steady_now()
            comm_ops.fence_system_acquire()
            if const_expr(stamps):
                s_wait = steady_now()

            # 3. Every load issued before the first add: one cross-GPU round trip.
            vals = [
                [Vec(global_load(bases[p] + fx.Int64(unit(i)) * 16, fx.Int16, 8))
                 for p in range_constexpr(world)]
                for i in range_constexpr(STEPS)
            ]  # fmt: skip
            # Without it the scheduler issues the last step's loads only after the
            # first steps' adds, behind a wait for all of them (ISA: s_wait_loadcnt 0x0).
            rocdl.sched_barrier(0)
            if const_expr(stamps):
                fx.rocdl.s_wait_loadcnt(0)
                s_load = steady_now()

        # 4. Sum in rank order, fp32, as reduce does: bitwise its result.
        out_row = fx.Int64(fx.ptrtoint(out)) + fx.Int64(t) * ROW_BYTES
        for i in range_constexpr(STEPS):
            u = tid + i * BLOCK
            acc = [fx.Float32(0.0)] * 8
            for p in range_constexpr(world):
                v = vals[i][p].bitcast(fx.BFloat16).to(fx.Float32)
                acc = [acc[e] + used[p].select(v[e], fx.Float32(0.0)) for e in range_constexpr(8)]
            res = Vec.from_elements(acc, fx.Float32).to(fx.BFloat16).bitcast(fx.Int16)
            if const_expr((i + 1) * BLOCK > UNITS):
                if u < UNITS:
                    global_store(out_row + fx.Int64(u) * 16, res)
            else:
                global_store(out_row + fx.Int64(u) * 16, res)
        if const_expr(stamps):
            fx.rocdl.s_wait_storecnt(0)
            s_store = steady_now()
            if tid == 0:
                ts_t = ptr_buf_tensor(ts, fx.Int64)
                base = ((now & (STAMP_SLOTS - 1)) * max_tokens + fx.Int64(t)) * STAMP_FIELDS
                mask = fx.Int64(0)
                for p in range_constexpr(world):
                    mask = mask + used[p].select(fx.Int64(1 << p), fx.Int64(0))
                ts_t[base] = s_start
                ts_t[base + 1] = s_signal
                ts_t[base + 2] = s_poll
                ts_t[base + 3] = s_wait
                ts_t[base + 4] = s_load
                ts_t[base + 5] = s_store
                ts_t[base + 6] = now
                ts_t[base + 7] = fx.Int64(rank)
                ts_t[base + 8] = mask

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_y: fx.Int64,
        off_ready: fx.Int64,
        phase: fx.Pointer,
        topk_ids: fx.Pointer,
        out: fx.Pointer,
        rank: fx.Int32,
        ts: fx.Pointer,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(peers, off_y, off_ready, phase, topk_ids, out, rank, ts).launch(
            grid=(tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


def peer_table(window, world, device):
    """[world] int64: every rank's arena base in this rank's address space."""
    peers = torch.empty(world, dtype=torch.int64, device=device)
    _run_compiled(build_peer_table(world), int(window), ptr_arg(peers), current_stream_arg())
    return peers


def barrier(peers, layout, phase, rank):
    """Every rank past its previous kernels' writes into the arenas; graph-capturable."""
    _run_compiled(
        build_barrier(peers.numel()), ptr_arg(peers), layout.offsets["barrier"],
        ptr_arg(phase), rank, current_stream_arg(),
    )  # fmt: skip


def dispatch(peers, layout, x, x_scale, topk_ids, topk_weights, *, rank, max_tokens, experts_per_rank):
    """This rank's tokens into row rank * max_tokens + t of the ranks they go to.

    x [>= tokens, hidden/2] fp4, x_scale [>= tokens, hidden/32] e8m0, topk_ids /
    topk_weights [tokens, topk]: global ids, fp32 weights.
    """
    tokens, topk = topk_ids.shape
    off = layout.offsets
    _run_compiled(
        build_dispatch(peers.numel(), max_tokens, 2 * x.shape[1], topk, experts_per_rank),
        ptr_arg(peers), off["recv_x"], off["recv_scale"], off["recv_ids"], off["recv_wts"],
        ptr_arg(x), ptr_arg(x_scale), ptr_arg(topk_ids.contiguous()),
        ptr_arg(topk_weights.contiguous()), rank, tokens, current_stream_arg(),
    )  # fmt: skip


def combine(peers, layout, recv_ids, out, *, rank, max_tokens, experts_per_rank):
    """Each recv row that hit a local expert: out[row] to comb[rank, token] of its
    source rank. recv_ids [world * max_tokens, topk], out [world * max_tokens, hidden]."""
    world, topk, hidden = peers.numel(), recv_ids.shape[1], out.shape[1]
    _run_compiled(
        build_combine(world, max_tokens, hidden, topk, experts_per_rank),
        ptr_arg(peers), layout.offsets["comb"], ptr_arg(recv_ids), ptr_arg(out), rank,
        current_stream_arg(),
    )  # fmt: skip


def reduce(comb, topk_ids, out, *, experts_per_rank):
    """out[t] = sum of comb[p, t] over the ranks p token t went to. comb [world,
    max_tokens, hidden] is this rank's comb region. Returns out[:tokens]."""
    world, max_tokens, hidden = comb.shape
    tokens, topk = topk_ids.shape
    if tokens:
        _run_compiled(
            build_reduce(world, max_tokens, hidden, topk, experts_per_rank),
            ptr_arg(comb), ptr_arg(topk_ids.contiguous()), ptr_arg(out), tokens,
            current_stream_arg(),
        )  # fmt: skip
    return out[:tokens]


def combine_pull(
    peers, layout, phase, topk_ids, out, *, rank, max_tokens, experts_per_rank, max_iters=0,
    stamps=None, read="vgpr",
):
    """combine + barrier + reduce in one kernel: out[t] = sum, over the ranks p
    token t went to, of row rank * max_tokens + t of p's y region, fp32 in rank
    order, after telling every rank this rank's y is ready. phase [1] int64 is
    the barrier's counter (read, not advanced: the barrier after the dispatch
    already advanced it this layer). stamps: None, or a [STAMP_SLOTS, max_tokens,
    STAMP_FIELDS] int64 tensor for build_combine_pull's diagnostics. read: "vgpr"
    or "tdm", see build_combine_pull. Returns out[:tokens]."""
    world, (tokens, topk), hidden = peers.numel(), topk_ids.shape, out.shape[1]
    # Workgroup 0 sends this rank's ready: an empty grid would hang the peers.
    assert tokens > 0, "combine_pull needs at least one token"
    off = layout.offsets
    _run_compiled(
        build_combine_pull(world, max_tokens, hidden, topk, experts_per_rank, max_iters,
                           stamps is not None, read),
        ptr_arg(peers), off["y"], off["ready"], ptr_arg(phase),
        ptr_arg(topk_ids.contiguous()), ptr_arg(out), rank,
        ptr_arg(peers if stamps is None else stamps), tokens, current_stream_arg(),
    )  # fmt: skip
    return out[:tokens]
