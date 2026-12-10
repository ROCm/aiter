# SPDX-License-Identifier: MIT
"""Naive MegaMoE transport over one cco symmetric arena per rank: a plan, a
push dispatch straight into the receiver's GEMM1 layout, a pull combine.

Every rank keeps the same regions at the same offsets (arena_regions), so rank
p's region is ``peers[p] + offset``: ``peers`` is the device table of every
rank's arena base that peer_table fills once from the cco window. The other
kernels take that table instead of the window, so a single-GPU test can point
it at plain buffers standing in for the ranks.

The sender picks the receiver's rows, the way production's compact plan does:
rank p's experts own runs of its ``a`` rows (GEMM1's A), each starting on an
``align`` boundary, and inside expert e's run source rank s's routes come after
every lower rank's. So the receiver neither maps routes nor gathers rows: the
plan hands it psum (and starts), the dispatch its A rows and scales.

    peer_table  one wave: peers[p] = cco lsa_ptr(window, p, 0)
    plan        one workgroup: count this rank's routes per global expert, send
                the counts to every rank, then the barrier (release, push this
                rank's phase to every peer's slot, wait for every peer's push,
                acquire); from every rank's counts: each receiver's expert
                starts (tile-padded scan), this rank's psum / starts, and each of
                this rank's routes' row on its expert's rank. The counts are
                double-buffered by phase parity: a fast rank's next counts must
                not land on ones a slow rank has not read yet.
    dispatch    a workgroup per token slot of this rank: per route, its fp4 row
                and e8m0 scales (GEMM1's (M tile, K tile) layout) into the row
                the plan gave it; to every rank, each (recv row, k)'s row (-1:
                not there, or past the token count) and weight; then, after all
                of that, one count per route on its M tile's arrived rows there
    combine_pull
                a workgroup per local token: workgroup 0 first tells every rank
                this rank's y (each recv row's result: the expert compute already
                summed the token's local routes) is ready; wave p waits for rank p
                if the token went there and moves its y row of the token into LDS
                with one TDM; the sum over those ranks, in rank order, fp32

There is no barrier after the dispatch: GEMM1 waits per M tile until the rows
the plan put there have all been counted, and acquires. The plan's barrier
orders everything else: a rank passes it only after every rank finished its
previous layer, so no write of this layer lands on something a peer still
reads. The pull reads rows an earlier kernel wrote on the peer: the peer's
release before its ready store and the reader's acquire after its wait order
them.
"""

import functools
import os  # EXP
DX = os.environ.get("NAIVE_DX", "")  # EXP

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
import torch
from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import buffer_store, create_buffer_resource_from_addr
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import _ArenaLayout
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import tdm_prims as TDM
from flydsl.expr import arith, const_expr, gpu, range_constexpr
from flydsl.expr.rocdl import readfirstlane
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

WAVE = 32
BLOCK = 256  # dispatch / combine_pull workgroup
PLAN_BLOCK = 1024  # plan: one workgroup, a lane per global expert
SCOPE_SYS = 3 << 3  # buffer store cache policy: written through to system scope


def ceildiv(a, b):
    return (a + b - 1) // b


def arena_regions(*, world, max_tokens, hidden, topk, experts_per_rank, m_rows, tile_m):
    """(name, bytes) of every region of one rank's arena, in layout order. m_rows
    bounds the rows of GEMM1's A, tile_m is GEMM1's."""
    rows = world * max_tokens  # recv rows: source rank s's token t at s * max_tokens + t
    return [
        ("a", m_rows * hidden // 2),  # GEMM1's A: fp4 rows, grouped by expert
        ("a_scale", m_rows * hidden // 32),  # their e8m0, GEMM1's (M tile, K tile) layout
        ("route_rows", rows * topk * 4),  # row of a of each (recv row, k), -1: none
        ("recv_wts", rows * topk * 4),  # topk weights
        # [recv row, hidden] bf16: each recv row's result (the weighted sum of its
        # local routes), in the arena so its source rank can read it from here
        ("y", rows * hidden * 2),
        # [phase parity, source rank, global expert] int32 route counts
        ("hist", 2 * world * world * experts_per_rank * 4),
        ("tile_rows", m_rows // tile_m * 4),  # rows of each GEMM1 M tile arrived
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


def sys_store(addr, offset, value, mask, nbytes):
    """Each lane's value at byte `offset` past the wave-uniform address `addr`,
    written through to system scope (S1F's stores); lanes off `mask` store
    nothing. nbytes (< 2^31) bounds the span: past it a store is dropped."""
    rsrc = create_buffer_resource_from_addr(
        comm_ops.wave_uniform_i64(addr), num_records_bytes=nbytes
    )
    buffer_store(value, rsrc, offset, mask=mask, cache_modifier=SCOPE_SYS, offset_is_bytes=True)


def peer_base(peers, rank):
    """Arena base of `rank` (per lane), from the peer table."""
    return global_load(fx.Int64(fx.ptrtoint(peers)) + fx.Int64(rank) * 8, fx.Int64)


def on_rank(eid, rank, experts_per_rank):
    """Whether global expert eid (-1: none) lives on `rank`."""
    return (eid >= rank * experts_per_rank) & (eid < (rank + 1) * experts_per_rank)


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


@fx.struct
class _PlanLds:
    cnt: fx.Array[fx.Int32, PLAN_BLOCK, 16]  # per global expert: count, then first row
    scan0: fx.Array[fx.Int32, PLAN_BLOCK, 16]
    scan1: fx.Array[fx.Int32, PLAN_BLOCK, 16]


@functools.cache
def build_plan(world, max_tokens, topk, experts_per_rank, align, tiles, max_iters=0):
    """tiles: GEMM1 M tiles of this rank (their arrived-row counts go back to 0).
    max_iters > 0 (tests): a wait traps after that many polls instead of hanging."""
    EPR, EXPERTS, ROUTES = experts_per_rank, world * experts_per_rank, max_tokens * topk
    assert EXPERTS <= PLAN_BLOCK and world <= WAVE

    @flyc.kernel(
        name=f"naive_moe_plan_w{world}_t{max_tokens}_k{topk}_e{EPR}_a{align}",
        known_block_size=[PLAN_BLOCK, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,  # [world] int64 arena bases
        off_hist: fx.Int64,  # the "hist" region
        off_slots: fx.Int64,  # the "barrier" region: [world] int64, slot p = p's phase
        off_tile_rows: fx.Int64,  # the "tile_rows" region
        phase: fx.Pointer,  # [1] int64, this rank's next phase (starts at 1)
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids
        plan_rows: fx.Pointer,  # [max_tokens, topk] int32 out: each route's row there
        starts: fx.Pointer,  # [experts_per_rank] int32 out: this rank's expert starts
        psum: fx.Pointer,  # [experts_per_rank] int32 out: ... and ends
        rank: fx.Int32,
        tokens: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        phase_t = ptr_buf_tensor(phase, fx.Int64)
        now = phase_t[0]
        ids_t, rows_t = ptr_buf_tensor(topk_ids), ptr_buf_tensor(plan_rows)
        lds = fx.SharedAllocator().allocate(_PlanLds).peek()
        cnt = lds.cnt.ptr
        cnt[tid] = fx.Int32(0)
        gpu.barrier()
        # 1. Each route's place among this rank's routes on its expert.
        routes = tokens * topk
        for i in range(ceildiv(ROUTES, PLAN_BLOCK)):
            r = fx.Int32(i) * PLAN_BLOCK + tid
            if r < routes:
                eid = fx.Uint32(fx.Int32(ids_t[r]))
                rows_t[r] = fx.Int32(fx.atomic_add(cnt + eid, fx.Int32(1), syncscope="workgroup"))
        gpu.barrier()
        # 2. The counts to every rank's hist[parity][rank]; this rank's M tiles
        # back to no rows arrived (no peer counts on them before the barrier).
        # System-scope stores, complete before the barrier: no fence.
        mine = peer_base(peers, rank)
        hist = off_hist + (now % 2) * (world * EXPERTS * 4)
        n = cnt[tid]
        for p in range_constexpr(world):
            sys_store(peer_base(peers, p) + hist + fx.Int64(rank) * (EXPERTS * 4), tid * 4, n,
                      tid < EXPERTS, EXPERTS * 4)  # fmt: skip
        for i in range_constexpr(ceildiv(tiles, PLAN_BLOCK)):
            sys_store(mine + off_tile_rows + i * PLAN_BLOCK * 4, tid * 4, fx.Int32(0),
                      tid + i * PLAN_BLOCK < tiles, PLAN_BLOCK * 4)  # fmt: skip
        comm_ops.waitcnt_stores()
        gpu.barrier()
        # 3. The barrier, a lane per peer (relaxed system-scope store and polls;
        # the counts are read with system-scope loads).
        if tid < world:
            fx.generic_store(
                fx.inttoptr(
                    fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                    peer_base(peers, tid) + off_slots + fx.Int64(rank) * 8,
                ),
                now, memory_order=fx.AtomicOrdering.Monotonic, syncscope=fx.rocdl.SyncScope.OneAs,
            )  # fmt: skip
            # `>=`: a faster peer may already have pushed its next phase.
            comm_ops.spin_until_ge_i64(
                mine + off_slots + fx.Int64(tid) * 8, now, max_iters=max_iters
            )
        gpu.barrier()
        # 4. A lane per global expert g: its total over every rank and the routes
        # of the ranks before this one; an exclusive scan of the tile-padded
        # totals inside each receiver's experts gives g's start there.
        g = (tid < EXPERTS).select(tid, EXPERTS - 1)
        total, before = fx.Int32(0), fx.Int32(0)
        for s in range_constexpr(world):
            h = fx.Int32(comm_ops.load_i32_global_system(mine + hist + (fx.Int64(s * EXPERTS) + fx.Int64(g)) * 4))
            total = total + h
            before = before + (rank > s).select(h, 0)
        padded = (total + (align - 1)) // align * align
        src, dst = lds.scan0.ptr, lds.scan1.ptr
        src[tid] = padded
        gpu.barrier()
        seg = tid % EPR  # g's place among its receiver's experts
        for i in range_constexpr((EPR - 1).bit_length()):
            prev = fx.Int32(0)
            if seg >= (1 << i):
                prev = src[tid - (1 << i)]
            dst[tid] = src[tid] + prev
            gpu.barrier()
            src, dst = dst, src
        start = src[tid] - padded
        cnt[tid] = start + before  # this rank's first row on expert g
        e = tid - rank * EPR
        if (e >= 0) & (e < EPR):
            ptr_buf_tensor(starts)[e] = start
            ptr_buf_tensor(psum)[e] = start + total
        gpu.barrier()
        # 5. Each route's row: its expert's first row for this rank + its place.
        for i in range(ceildiv(ROUTES, PLAN_BLOCK)):
            r = fx.Int32(i) * PLAN_BLOCK + tid
            if r < routes:
                rows_t[r] = cnt[fx.Uint32(fx.Int32(ids_t[r]))] + fx.Int32(rows_t[r])
        if tid == 0:
            phase_t[0] = now + 1

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_hist: fx.Int64,
        off_slots: fx.Int64,
        off_tile_rows: fx.Int64,
        phase: fx.Pointer,
        topk_ids: fx.Pointer,
        plan_rows: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        rank: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            peers, off_hist, off_slots, off_tile_rows, phase, topk_ids, plan_rows,
            starts, psum, rank, tokens,
        ).launch(grid=(1, 1, 1), block=(PLAN_BLOCK, 1, 1), stream=stream)  # fmt: skip

    return launch


@functools.cache
def build_dispatch(world, max_tokens, hidden, topk, experts_per_rank, tile_m, tile_k):
    ROW, SCALE = hidden // 2, hidden // 32  # bytes of one fp4 row, one e8m0 row
    UNITS = ROW // 16
    K_TILES, CHUNK = hidden // tile_k, tile_k // 32  # GEMM1's K tiles, e8m0 bytes of one
    assert ROW % 16 == 0 and hidden % tile_k == 0 and CHUNK % 4 == 0
    assert topk <= BLOCK and K_TILES <= BLOCK and UNITS <= BLOCK

    @flyc.kernel(
        name=f"naive_moe_dispatch_w{world}_t{max_tokens}_h{hidden}_k{topk}_m{tile_m}_k{tile_k}" + DX,  # EXP
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,
        off_a: fx.Int64,
        off_a_scale: fx.Int64,
        off_rows: fx.Int64,
        off_wts: fx.Int64,
        off_tile_rows: fx.Int64,
        x: fx.Pointer,  # [>= tokens, hidden/2] fp4
        x_scale: fx.Pointer,  # [>= tokens, hidden/32] e8m0
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids
        topk_weights: fx.Pointer,  # [tokens, topk] fp32
        plan_rows: fx.Pointer,  # [max_tokens, topk] int32, the plan's
        rank: fx.Int32,
        tokens: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        t = fx.Int32(fx.block_idx.x)  # token slot, < max_tokens
        live = t < tokens
        tt = live.select(t, 0)  # reads stay inside the tensors
        ids_t, rows_t = ptr_buf_tensor(topk_ids), ptr_buf_tensor(plan_rows)
        ids = [fx.Int32(ids_t[tt * topk + k]) for k in range_constexpr(topk)]
        rows = [fx.Int64(fx.Int32(rows_t[tt * topk + k])) for k in range_constexpr(topk)]
        slot = fx.Int64(rank) * max_tokens + fx.Int64(t)  # recv row on every rank
        # The token's row and scales, read once: lane u < UNITS holds 16 B of the
        # row, lane j < K_TILES the scales of K tile j.
        u = (tid < UNITS).select(tid, 0)
        x_v = global_load(fx.Int64(fx.ptrtoint(x)) + fx.Int64(tt) * ROW + fx.Int64(u) * 16, count=4)
        j = (tid < K_TILES).select(tid, 0)
        s_v = global_load(
            fx.Int64(fx.ptrtoint(x_scale)) + fx.Int64(tt) * SCALE + fx.Int64(j) * CHUNK,
            fx.Int32, CHUNK // 4,
        )  # fmt: skip
        # 1. Per route: the row and its scales into the plan's row on the route's
        # rank, the scales in GEMM1's (M tile, K tile) layout.
        for k in range_constexpr(topk):
            base = peer_base(peers, ids[k] // experts_per_rank)
            if const_expr("norow" not in DX):
                if const_expr("plain" in DX):
                    if live & (tid < UNITS):
                        global_store(base + off_a + rows[k] * ROW + fx.Int64(tid) * 16, x_v)
                else:
                    sys_store(base + off_a + rows[k] * ROW, tid * 16, x_v, live & (tid < UNITS), ROW)
            blk = rows[k] // tile_m * (K_TILES * tile_m) + rows[k] % tile_m
            if const_expr("noscale" not in DX):
                sys_store(base + off_a_scale + blk * CHUNK, tid * (tile_m * CHUNK), s_v,
                          live & (tid < K_TILES), K_TILES * tile_m * CHUNK)  # fmt: skip
        # 2. To every rank: each (recv row, k)'s row there and weight.
        kk = (tid < topk).select(tid, 0)
        k_id = live.select(fx.Int32(ids_t[tt * topk + kk]), -1)
        k_row = fx.Int32(rows_t[tt * topk + kk])
        k_w = ptr_buf_tensor(topk_weights, fx.Float32)[tt * topk + kk]
        for p in range_constexpr(world):
            base = peer_base(peers, p)
            here = on_rank(k_id, p, experts_per_rank).select(k_row, -1)
            if const_expr("noroute" not in DX):
                sys_store(base + off_rows + slot * (topk * 4), tid * 4, here, tid < topk, topk * 4)
                sys_store(base + off_wts + slot * (topk * 4), tid * 4, k_w, tid < topk, topk * 4)
        # 3. Once every store above is done: each route counts its row on its M
        # tile there.
        if const_expr("nowait" not in DX):
            comm_ops.waitcnt_stores()
            gpu.barrier()
        if live & (tid < topk) & fx.Boolean("noatomic" not in DX):
            comm_ops.atomic_add_system(
                peer_base(peers, k_id // experts_per_rank) + off_tile_rows
                + fx.Int64(k_row // tile_m) * 4, 1,
            )  # fmt: skip

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_a: fx.Int64,
        off_a_scale: fx.Int64,
        off_rows: fx.Int64,
        off_wts: fx.Int64,
        off_tile_rows: fx.Int64,
        x: fx.Pointer,
        x_scale: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        plan_rows: fx.Pointer,
        rank: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            peers, off_a, off_a_scale, off_rows, off_wts, off_tile_rows, x, x_scale,
            topk_ids, topk_weights, plan_rows, rank, tokens,
        ).launch(grid=(max_tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream)  # fmt: skip

    return launch


@functools.cache
def build_combine_pull(world, max_tokens, hidden, topk, experts_per_rank, max_iters=0):
    """max_iters > 0 (tests): a wait traps after that many polls instead of hanging."""
    UNITS = hidden // 8  # 8 bf16 (16 B) per lane per step
    ROW_BYTES = hidden * 2
    # TDM: one 1 x hidden bf16 tile per row; rows start on 128 B (y's rows do: the
    # region is 256 B aligned and ROW_BYTES a multiple of 128). A wave per rank.
    assert hidden <= TDM.TDM_MAX_DIM and ROW_BYTES % 128 == 0 and world <= BLOCK // WAVE

    @flyc.kernel(
        name=f"naive_moe_combine_pull_w{world}_t{max_tokens}_h{hidden}_k{topk}",
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,  # [world] int64 arena bases
        off_y: fx.Int64,  # the "y" region: [world * max_tokens, hidden] bf16
        off_ready: fx.Int64,  # the "ready" region: [world] int64, slot p = p's phase
        phase: fx.Pointer,  # [1] int64, the plan's next phase: read, not advanced
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids
        out: fx.Pointer,  # [tokens, hidden] bf16
        rank: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        t = fx.Int32(fx.block_idx.x)
        now = ptr_buf_tensor(phase, fx.Int64)[0]
        # 1. This rank's y is ready (gather_reduce, the kernel before, wrote it):
        # one lane per rank of workgroup 0. It only signals, so it never waits on
        # a workgroup that is not running yet.
        if (t == 0) & (tid < world):
            comm_ops.fence_system_release()
            comm_ops.store_i64_global_system(
                peer_base(peers, tid) + off_ready + fx.Int64(rank) * 8, now
            )
        ids_t = ptr_buf_tensor(topk_ids)
        ids = [fx.Int32(ids_t[t * topk + k]) for k in range_constexpr(topk)]
        used = []  # per rank: did the token go there
        for p in range_constexpr(world):
            hit = on_rank(ids[0], p, experts_per_rank)
            for k in range_constexpr(1, topk):
                hit = hit | on_rank(ids[k], p, experts_per_rank)
            used.append(hit)
        # 2. Wave p < world pulls rank p's row of the token (row rank * max_tokens
        # + t of p's y), if the token went there, with one TDM into LDS slot p: it
        # waits for p's ready signal (not for its own rank's: gather_reduce ran
        # before on this stream), acquires, then issues. The peer table is static:
        # read before the wait.
        smem = fx.SharedAllocator(static=False)
        tiles_ptr = smem.allocate(world * ROW_BYTES, 128)._ptr
        tiles = fx.Int32(arith.index_cast(T.i32, fx.index_cast(T.index, fx.ptrtoint(tiles_ptr))))
        wave = fx.Int32(readfirstlane(T.i32, fx.Int32(tid // WAVE).ir_value()))
        src = (wave < world).select(wave, rank)
        pull = on_rank(ids[0], src, experts_per_rank)
        for k in range_constexpr(1, topk):
            pull = pull | on_rank(ids[k], src, experts_per_rank)
        pull = pull & (wave < world)
        remote = pull & (src != rank)
        src_row = peer_base(peers, src) + off_y + (fx.Int64(rank) * max_tokens + fx.Int64(t)) * ROW_BYTES
        if remote & (tid % WAVE == 0):
            comm_ops.spin_until_ge_i64(
                peer_base(peers, rank) + off_ready + fx.Int64(src) * 8, now,
                max_iters=max_iters,
            )  # fmt: skip
        if remote:
            comm_ops.fence_system_acquire()
        if pull:
            TDM.tdm_load(TDM.tdm_group0(tiles + src * ROW_BYTES, src_row), TDM.tdm_group1(hidden, 1, 2))
        TDM.tdm_wait(0)
        # Every row this workgroup pulled is in LDS.
        gpu.barrier()
        # 3. The sum, in rank order, fp32
        out_row = fx.Int64(fx.ptrtoint(out)) + fx.Int64(t) * ROW_BYTES
        for i in range_constexpr(ceildiv(UNITS, BLOCK)):
            u = tid + i * BLOCK
            if u < UNITS:
                acc = [fx.Float32(0.0)] * 8
                for p in range_constexpr(world):
                    v = Vec(lds_load(tiles + p * ROW_BYTES + u * 16, fx.Int16, 8))
                    v = v.bitcast(fx.BFloat16).to(fx.Float32)
                    # a rank the token did not go to left its slot unwritten: select, not add
                    acc = [acc[e] + used[p].select(v[e], fx.Float32(0.0)) for e in range_constexpr(8)]
                res = Vec.from_elements(acc, fx.Float32).to(fx.BFloat16).bitcast(fx.Int16)
                global_store(out_row + fx.Int64(u) * 16, res)

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_y: fx.Int64,
        off_ready: fx.Int64,
        phase: fx.Pointer,
        topk_ids: fx.Pointer,
        out: fx.Pointer,
        rank: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(peers, off_y, off_ready, phase, topk_ids, out, rank).launch(
            grid=(tokens, 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


def peer_table(window, world, device):
    """[world] int64: every rank's arena base in this rank's address space."""
    peers = torch.empty(world, dtype=torch.int64, device=device)
    _run_compiled(build_peer_table(world), int(window), ptr_arg(peers), current_stream_arg())
    return peers


def plan(peers, layout, phase, topk_ids, plan_rows, starts, psum, *, rank, max_tokens,
         experts_per_rank, align, max_iters=0):  # fmt: skip
    """Every rank's routes counted and exchanged, then a barrier (phase [1] int64,
    advanced). Fills plan_rows [max_tokens, topk] int32 (row t, k: the row of
    this rank's route (t, k) on its expert's rank) and this rank's starts / psum
    [experts_per_rank] int32 (expert e owns rows [starts[e], psum[e]) of a, every
    start a multiple of align); this rank's tile_rows back to 0. Graph-capturable."""
    world, (tokens, topk) = peers.numel(), topk_ids.shape
    off = layout.offsets
    tiles = dict(layout.regions)["tile_rows"] // 4
    _run_compiled(
        build_plan(world, max_tokens, topk, experts_per_rank, align, tiles, max_iters),
        ptr_arg(peers), off["hist"], off["barrier"], off["tile_rows"], ptr_arg(phase),
        ptr_arg(topk_ids.contiguous()), ptr_arg(plan_rows), ptr_arg(starts), ptr_arg(psum),
        rank, tokens, current_stream_arg(),
    )  # fmt: skip


def dispatch(peers, layout, x, x_scale, topk_ids, topk_weights, plan_rows, *, rank, max_tokens,
             experts_per_rank, tile_m, tile_k):  # fmt: skip
    """This rank's routes into the rows plan_rows gives them on their experts'
    ranks (GEMM1's A, tile_m / tile_k its tile), each counted on its M tile's
    tile_rows there; route_rows / recv_wts of row rank * max_tokens + t to
    every rank.

    x [>= tokens, hidden/2] fp4, x_scale [>= tokens, hidden/32] e8m0, topk_ids /
    topk_weights [tokens, topk]: global ids, fp32 weights.
    """
    tokens, topk = topk_ids.shape
    off = layout.offsets
    _run_compiled(
        build_dispatch(peers.numel(), max_tokens, 2 * x.shape[1], topk, experts_per_rank, tile_m, tile_k),
        ptr_arg(peers), off["a"], off["a_scale"], off["route_rows"], off["recv_wts"],
        off["tile_rows"], ptr_arg(x), ptr_arg(x_scale), ptr_arg(topk_ids.contiguous()),
        ptr_arg(topk_weights.contiguous()), ptr_arg(plan_rows), rank, tokens, current_stream_arg(),
    )  # fmt: skip


def combine_pull(peers, layout, phase, topk_ids, out, *, rank, max_tokens, experts_per_rank, max_iters=0):
    """out[t] = sum, over the ranks p token t went to, of row rank * max_tokens + t
    of p's y region, fp32 in rank order, after telling every rank this rank's y is
    ready. phase [1] int64 is the barrier's counter (read, not advanced: the
    barrier after the dispatch already advanced it this layer). Returns out[:tokens]."""
    world, (tokens, topk), hidden = peers.numel(), topk_ids.shape, out.shape[1]
    # Workgroup 0 sends this rank's ready: an empty grid would hang the peers.
    assert tokens > 0, "combine_pull needs at least one token"
    off = layout.offsets
    _run_compiled(
        build_combine_pull(world, max_tokens, hidden, topk, experts_per_rank, max_iters),
        ptr_arg(peers), off["y"], off["ready"], ptr_arg(phase),
        ptr_arg(topk_ids.contiguous()), ptr_arg(out), rank, tokens, current_stream_arg(),
    )  # fmt: skip
    return out[:tokens]
