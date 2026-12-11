# SPDX-License-Identifier: MIT
"""Naive MegaMoE: mori's dispatch and combine replaced by a plain push over one
cco symmetric arena per rank, and GEMM2 writing every route's result straight
into its source rank's arena (step 5).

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
    (GEMM2)     its EP scatter epilogue writes route (t, k) of source rank s,
                times the route weight, into comb[t, k] of s (comb_scatter gives
                it the geometry)
    combine     a workgroup per local token: workgroup 0 first tells every rank
                this rank's GEMM2 (the kernel before) is done writing into their
                comb; wave 0 waits for the ranks the token went to, acquires; the
                sum of the local comb[t, 0..topk-1], in k order, fp32

A push reaches the peer by the time its kernel retires; the barrier after it
orders it before the peer's reads, the kernel-boundary ordering production's
fused combine relies on too. The combine reads rows other ranks' GEMM2 wrote
here: their release before their ready store and the acquire after the wait
order them.
"""

import functools
from typing import NamedTuple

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
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

WAVE = 32
BLOCK = 256  # dispatch / combine workgroup


def ceildiv(a, b):
    return (a + b - 1) // b


def arena_regions(*, world, max_tokens, hidden, topk, experts_per_rank, m_rows, tile_m):
    """(name, bytes) of every region of one rank's arena, in layout order. m_rows
    bounds GEMM1's rows, tile_m is GEMM1's (one flag per tile and source)."""
    rows = world * max_tokens  # recv rows: source rank s's token t at s * max_tokens + t
    return [
        ("recv_x", rows * hidden // 2),  # fp4 rows
        ("recv_scale", rows * hidden // 32),  # e8m0 rows
        ("recv_ids", rows * topk * 4),  # global topk ids
        ("recv_wts", rows * topk * 4),  # topk weights
        # [max_tokens, topk, hidden] bf16: route (t, k) of this rank's token t,
        # times its weight, written here by the GEMM2 of the rank that ran it
        ("comb", max_tokens * topk * hidden * 2),
        ("barrier", world * 8),  # the last phase each peer pushed here
        ("ready", world * 8),  # the last phase each peer's GEMM2 finished at
        # [phase parity][source rank][global expert, rounded up to whole waves]
        # int32 phase tag << 16 | route count (naive_moe_plan)
        ("hist", 2 * world * ceildiv(world * experts_per_rank, WAVE) * WAVE * 4),
        # GEMM1's A, written by the source ranks (naive_moe_plan's producer): fp4 rows
        # grouped by expert, their e8m0 rows, GEMM2's row map (TDM row of the
        # route's comb slot, fp32 weight bits), and [GEMM1 tile][source rank]
        # int64: the phase the source's rows of that tile were sent at
        ("a", m_rows * hidden // 2),
        ("a_scale", m_rows * hidden // 32),
        ("row_map", m_rows * 8),
        ("flags", m_rows // tile_m * world * 8),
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
def build_combine(world, max_tokens, hidden, topk, experts_per_rank, max_iters=0):
    """max_iters > 0 (tests): a wait traps after that many polls instead of hanging."""
    UNITS = hidden // 8  # 8 bf16 (16 B) per lane per step
    ROW_BYTES = hidden * 2
    assert hidden % 8 == 0 and world <= WAVE

    @flyc.kernel(
        name=f"naive_moe_combine_w{world}_t{max_tokens}_h{hidden}_k{topk}",
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,  # [world] int64 arena bases
        off_comb: fx.Int64,  # the "comb" region: [max_tokens, topk, hidden] bf16
        off_ready: fx.Int64,  # the "ready" region: [world] int64, slot p = p's phase
        phase: fx.Pointer,  # [1] int64, the barrier's next phase: read, not advanced
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids
        out: fx.Pointer,  # [tokens, hidden] bf16
        rank: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        t = fx.Int32(fx.block_idx.x)
        now = ptr_buf_tensor(phase, fx.Int64)[0]
        # 1. This rank's GEMM2 (the kernel before) is done writing into every
        # rank's comb: one lane per rank of workgroup 0. It only signals, so it
        # never waits on a workgroup that is not running yet.
        if (t == 0) & (tid < world):
            comm_ops.fence_system_release()
            comm_ops.store_i64_global_system(
                peer_base(peers, tid) + off_ready + fx.Int64(rank) * 8, now
            )
        ids_t = ptr_buf_tensor(topk_ids)
        ids = [fx.Int32(ids_t[t * topk + k]) for k in range_constexpr(topk)]
        # 2. Wave 0, lane p: wait for rank p if the token went there (not for this
        # rank: its GEMM2 ran before on this stream). One acquire, then the
        # workgroup barrier hands it to the other waves.
        local = on_rank(ids[0], rank, experts_per_rank) | (ids[0] < 0)
        for k in range_constexpr(1, topk):
            local = local & (on_rank(ids[k], rank, experts_per_rank) | (ids[k] < 0))
        any_remote = ~local  # some route ran on another rank
        here = ptr_buf_tensor(peers, fx.Int64)[rank]
        if any_remote & (tid < WAVE):
            hit = on_rank(ids[0], tid, experts_per_rank)
            for k in range_constexpr(1, topk):
                hit = hit | on_rank(ids[k], tid, experts_per_rank)
            if hit & (tid < world) & (tid != rank):
                comm_ops.spin_until_ge_i64(
                    here + off_ready + fx.Int64(tid) * 8, now, max_iters=max_iters
                )
            comm_ops.fence_system_acquire()
        gpu.barrier()
        # 3. The sum of the token's routes, in k order, fp32: every load first.
        comb_row = here + off_comb + fx.Int64(t) * (topk * ROW_BYTES)
        out_row = fx.Int64(fx.ptrtoint(out)) + fx.Int64(t) * ROW_BYTES
        for i in range_constexpr(ceildiv(UNITS, BLOCK)):
            u = tid + i * BLOCK
            if u < UNITS:
                rows = [
                    global_load(comb_row + (k * ROW_BYTES) + fx.Int64(u) * 16, fx.Int16, 8)
                    for k in range_constexpr(topk)
                ]
                acc = [fx.Float32(0.0)] * 8
                for k in range_constexpr(topk):
                    v = Vec(rows[k]).bitcast(fx.BFloat16).to(fx.Float32)
                    # a dropped route (id < 0) left its slot unwritten: select, not add
                    acc = [acc[e] + (ids[k] >= 0).select(v[e], fx.Float32(0.0)) for e in range_constexpr(8)]
                res = Vec.from_elements(acc, fx.Float32).to(fx.BFloat16).bitcast(fx.Int16)
                global_store(out_row + fx.Int64(u) * 16, res)

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_comb: fx.Int64,
        off_ready: fx.Int64,
        phase: fx.Pointer,
        topk_ids: fx.Pointer,
        out: fx.Pointer,
        rank: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(peers, off_comb, off_ready, phase, topk_ids, out, rank).launch(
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


class CombScatter(NamedTuple):
    """Where GEMM2's scatter epilogue writes: every rank's comb region as rows of
    one TDM view (the cco window maps the arenas into one VA range, so they are
    `stride`-byte rows of a single base, production's pe * K + slot fold)."""

    base: int  # address of TDM row 0: the lowest rank's comb
    row0: torch.Tensor  # [world] int32 (device): rank s's comb starts at row row0[s]
    stride: int  # bytes per TDM row: the largest power of two dividing a comb slot
    row_units: int  # TDM rows per comb slot (route row) = hidden * 2 / stride
    rows: int  # TDM rows up to the end of the highest comb: the OOB index
    max_tokens: int


def comb_scatter(peers, layout, *, max_tokens, hidden, topk):
    """CombScatter of the arenas in `peers` (read back to the host once)."""
    row_bytes = hidden * 2
    stride = row_bytes & -row_bytes
    bases = [int(p) + layout.offsets["comb"] for p in peers.tolist()]
    low = min(bases)
    assert low % 16 == 0 and all((b - low) % stride == 0 for b in bases), (
        f"comb regions are not {stride} B apart: {[hex(b) for b in bases]}"
    )
    row0 = [(b - low) // stride for b in bases]
    row_units = row_bytes // stride
    rows = max(row0) + max_tokens * topk * row_units
    assert rows < 2**31, f"comb regions span {rows} TDM rows: past a 32-bit index"
    return CombScatter(
        low,
        torch.tensor(row0, dtype=torch.int32, device=peers.device),
        stride,
        row_units,
        rows,
        max_tokens,
    )


def combine(peers, layout, phase, topk_ids, out, *, rank, max_tokens, experts_per_rank, max_iters=0):
    """out[t] = sum over k of this rank's comb[t, k] (route k of token t, weighted,
    written by the rank that ran it), fp32 in k order, after telling every rank
    this rank's GEMM2 is done and waiting for the ranks token t went to. phase
    [1] int64 is the barrier's counter (read, not advanced: the barrier after the
    dispatch already advanced it this layer). Returns out[:tokens]."""
    world, (tokens, topk), hidden = peers.numel(), topk_ids.shape, out.shape[1]
    # Workgroup 0 sends this rank's ready: an empty grid would hang the peers.
    assert tokens > 0, "combine needs at least one token"
    off = layout.offsets
    _run_compiled(
        build_combine(world, max_tokens, hidden, topk, experts_per_rank, max_iters),
        ptr_arg(peers), off["comb"], off["ready"], ptr_arg(phase),
        ptr_arg(topk_ids.contiguous()), ptr_arg(out), rank, tokens, current_stream_arg(),
    )  # fmt: skip
    return out[:tokens]
