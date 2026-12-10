# SPDX-License-Identifier: MIT
"""Naive MegaMoE step 4: the dispatch plan, one workgroup per rank, a lane per
global expert.

Every rank counts its routes per global expert and pushes the counts, tagged with
its phase, into every rank's ``hist``. Once it holds every rank's counts, every
rank lays out the same rows:

    expert g lives on rank p = g // experts_per_rank and owns rows
        [start_g, start_g + total_g) of p's A, start_g = the sum of
        round_up(total, align) over p's experts before g;
    source rank s's routes to g take rows [start_g + before_s, + count_s),
        sources in rank order.

so a source knows where its rows land without asking. Outputs (this rank's):

    starts / psum  this rank's experts own rows [starts[e], psum[e]) (the route
                   kernels' starts / psum)
    send_list      this rank's routes (t * topk + k), grouped by expert
    pieces         [n_pieces, 4] int32 (g, first row on g's rank, rows, offset in
                   send_list): this rank's rows on each expert, split at tile_m
                   boundaries of the receiver's rows, so one piece feeds one GEMM1
                   tile; in expert order
    src_mask       this rank's GEMM1 tiles (up to the last expert's padded end):
                   bit s set when source s has rows in the tile

The counts carry their phase (``phase << 32 | count``), so a poll that sees this
phase sees the count: relaxed stores and polls, no fence. hist has a slot per
phase parity: a rank that pushes the next phase's counts has seen this phase's
counts of every rank, so every rank has pushed (and so read) the phase before.
Every rank waits for every rank's counts, after its own kernels of the previous
layer, so the plan is also the layer barrier the dispatch barrier was.
"""

import functools
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.compact_plan import (
    _wave32_inclusive_scan_i32,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)
from flydsl.expr import gpu, range_constexpr
from naive_moe_p2p import WAVE, ceildiv, peer_base

PIECE = 4  # int32 per piece: expert, first row, rows, send_list offset


def store_relaxed_system(addr, val):
    """Relaxed system-scope i64 store: a value that is its own flag."""
    fx.generic_store(
        comm_ops._to_ptr_global(addr, fx.Int64, 8), fx.Int64(val),
        memory_order=fx.AtomicOrdering.Monotonic, syncscope="one-as",
    )  # fmt: skip


@flyc.jit
def block_scan(v, wsum, lane, wave, *, waves):
    """(exclusive prefix, total) of v over the workgroup: wave scans, then the
    wave totals through `waves` int32 of LDS at wsum."""
    incl = _wave32_inclusive_scan_i32(v, lane)
    if lane == WAVE - 1:
        wsum[wave] = incl
    gpu.barrier()
    pre, total = fx.Int32(0), fx.Int32(0)
    for w in range_constexpr(waves):
        x = wsum[w]
        pre = pre + (wave > w).select(x, fx.Int32(0))
        total = total + x
    return incl - v + pre, total


def max_pieces(*, max_tokens, topk, world, experts_per_rank, tile_m):
    """Pieces bound: an expert's count c splits into at most c / tile_m + 2."""
    routes = max_tokens * topk
    return min(routes, routes // tile_m + 2 * world * experts_per_rank)


@functools.cache
def build_plan(world, max_tokens, topk, experts_per_rank, align, tile_m, max_iters=0):
    """max_iters > 0 (tests): a poll traps after that many tries instead of hanging."""
    EPR, EXPERTS, ROUTES = experts_per_rank, world * experts_per_rank, max_tokens * topk
    LANES = ceildiv(EXPERTS, WAVE) * WAVE
    WAVES = LANES // WAVE
    assert LANES <= 1024 and world <= WAVE and align % tile_m == 0

    @fx.struct
    class Lds:
        cnt: fx.Array[fx.Int32, LANES, 16]  # count, then send_list offset, per expert
        start: fx.Array[fx.Int32, LANES, 16]  # padded-total prefix per expert
        w0: fx.Array[fx.Int32, WAVES, 16]  # block_scan wave totals, one per scan
        w1: fx.Array[fx.Int32, WAVES, 16]
        w2: fx.Array[fx.Int32, WAVES, 16]

    @flyc.kernel(
        name=f"naive_moe_plan_w{world}_t{max_tokens}_k{topk}_e{EPR}_a{align}_m{tile_m}",
        known_block_size=[LANES, 1, 1],
    )
    def kernel(
        peers: fx.Pointer,  # [world] int64 arena bases
        off_hist: fx.Int64,  # the "hist" region: [2][world][EXPERTS] int64
        phase: fx.Pointer,  # [1] int64, this rank's phase (from 1), advanced here
        topk_ids: fx.Pointer,  # [tokens, topk] int32 global ids, -1: none
        starts: fx.Pointer,  # [EPR] int32 out
        psum: fx.Pointer,  # [EPR] int32 out
        send_list: fx.Pointer,  # [max_tokens * topk] int32 out
        pieces: fx.Pointer,  # [max_pieces, PIECE] int32 out
        n_pieces: fx.Pointer,  # [1] int32 out
        src_mask: fx.Pointer,  # [GEMM1 M tiles] int32 out
        rank: fx.Int32,
        tokens: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane, wave = tid % WAVE, tid // WAVE
        phase_t = ptr_buf_tensor(phase, fx.Int64)
        now = phase_t[0]
        ids_t = ptr_buf_tensor(topk_ids)
        lds = fx.SharedAllocator().allocate(Lds).peek()
        cnt = lds.cnt.ptr
        cnt[tid] = fx.Int32(0)
        gpu.barrier()

        # 1. Each route's place among this rank's routes on its expert.
        routes = tokens * topk
        gs, places = [], []
        for i in range_constexpr(ceildiv(ROUTES, LANES)):  # every load in flight at once
            r = tid + i * LANES
            gs.append((r < routes).select(fx.Int32(ids_t[(r < routes).select(r, 0)]), fx.Int32(-1)))
        for i in range_constexpr(len(gs)):
            g = gs[i]
            place = fx.Int32(0)
            if (g >= 0) & (g < EXPERTS):
                place = fx.Int32(fx.atomic_add(cnt + fx.Uint32(g), fx.Int32(1), syncscope="workgroup"))
            places.append(place)
        gpu.barrier()

        # 2. The counts to slot [parity][rank][g] of every rank's hist, then every
        # rank's counts of g from this rank's (lanes past the experts repeat the
        # last one's stores and polls).
        g = (tid < EXPERTS).select(tid, fx.Int32(EXPERTS - 1))
        tag = now << 32
        hist = off_hist + (now % 2) * (world * EXPERTS * 8)
        val = tag | fx.Int64(cnt[g])
        for p in range_constexpr(world):
            store_relaxed_system(peer_base(peers, p) + hist + fx.Int64(rank * EXPERTS + g) * 8, val)
        mine = peer_base(peers, rank)
        slots = [mine + hist + fx.Int64(s * EXPERTS + g) * 8 for s in range(world)]
        first_try = [fx.Int64(comm_ops.load_i64_acquire(a)) for a in slots]  # all in flight at once
        hs = []
        for s in range_constexpr(world):
            h = first_try[s]
            if h < tag:
                h = comm_ops.spin_until_ge_i64(slots[s], tag, max_iters=max_iters)
            hs.append((tid < EXPERTS).select(fx.Int32(h & 0xFFFFFFFF), fx.Int32(0)))
        total, before = fx.Int32(0), fx.Int32(0)
        for s in range_constexpr(world):
            total = total + hs[s]
            before = before + (rank > s).select(hs[s], fx.Int32(0))
        count = cnt[tid]  # 0 past the experts

        # 3. g's rows on its rank: the padded totals' prefix from its rank's first
        # expert; this rank's first row there; this rank's send_list offset.
        padded = (total + (align - 1)) // align * align
        prefix, _ = block_scan(padded, lds.w0.ptr, lane, wave, waves=WAVES)
        send_off, _ = block_scan(count, lds.w1.ptr, lane, wave, waves=WAVES)
        lds.start.ptr[tid] = prefix
        gpu.barrier()
        start = prefix - lds.start.ptr[g // EPR * EPR]
        first = start + before

        # 4. This rank's experts: starts / psum, and each tile's sources (padding
        # tiles too: none).
        if (tid >= rank * EPR) & (tid < rank * EPR + EPR):
            ptr_buf_tensor(starts)[tid - rank * EPR] = start
            ptr_buf_tensor(psum)[tid - rank * EPR] = start + total
            for j in range(start // tile_m, (start + padded) // tile_m, 1):
                lo = fx.Int32(j) * tile_m
                mask, row = fx.Int32(0), start
                for s in range_constexpr(world):
                    hit = (hs[s] > 0) & (row < lo + tile_m) & (row + hs[s] > lo)
                    mask = mask | hit.select(fx.Int32(1 << s), fx.Int32(0))
                    row = row + hs[s]
                ptr_buf_tensor(src_mask)[j] = mask

        # 5. Pieces: this rank's rows [first, first + count) on g, split at tile_m.
        n = (count > 0).select((first + count - 1) // tile_m - first // tile_m + 1, fx.Int32(0))
        piece0, n_total = block_scan(n, lds.w2.ptr, lane, wave, waves=WAVES)
        if tid == 0:
            ptr_buf_tensor(n_pieces)[0] = n_total
        pcs = ptr_buf_tensor(pieces)
        for j in range(0, n, 1):
            lo = (first // tile_m + fx.Int32(j)) * tile_m
            r0 = (lo > first).select(lo, first)
            r1 = (lo + tile_m < first + count).select(lo + tile_m, first + count)
            at = (piece0 + fx.Int32(j)) * PIECE
            pcs[at] = tid
            pcs[at + 1] = r0
            pcs[at + 2] = r1 - r0
            pcs[at + 3] = send_off + r0 - first

        # 6. send_list[g's offset + place] = route.
        cnt[tid] = send_off
        gpu.barrier()
        sl = ptr_buf_tensor(send_list)
        for i in range_constexpr(ceildiv(ROUTES, LANES)):
            if (gs[i] >= 0) & (gs[i] < EXPERTS):
                sl[cnt[gs[i]] + places[i]] = tid + i * LANES
        if tid == 0:
            phase_t[0] = now + 1

    @flyc.jit
    def launch(
        peers: fx.Pointer,
        off_hist: fx.Int64,
        phase: fx.Pointer,
        topk_ids: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        send_list: fx.Pointer,
        pieces: fx.Pointer,
        n_pieces: fx.Pointer,
        src_mask: fx.Pointer,
        rank: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            peers, off_hist, phase, topk_ids, starts, psum, send_list, pieces,
            n_pieces, src_mask, rank, tokens,
        ).launch(grid=(1, 1, 1), block=(LANES, 1, 1), stream=stream)  # fmt: skip

    return launch


class Plan(NamedTuple):
    """One rank's plan outputs (see the module docstring)."""

    starts: torch.Tensor  # [experts_per_rank] int32
    psum: torch.Tensor  # [experts_per_rank] int32
    send_list: torch.Tensor  # [max_tokens * topk] int32
    pieces: torch.Tensor  # [max_pieces, PIECE] int32
    n_pieces: torch.Tensor  # [1] int32
    src_mask: torch.Tensor  # [m_rows // tile_m] int32


def plan_buffers(*, world, max_tokens, topk, experts_per_rank, tile_m, m_rows, device):
    i32 = dict(dtype=torch.int32, device=device)
    n = max_pieces(max_tokens=max_tokens, topk=topk, world=world,
                   experts_per_rank=experts_per_rank, tile_m=tile_m)  # fmt: skip
    return Plan(
        torch.empty(experts_per_rank, **i32), torch.empty(experts_per_rank, **i32),
        torch.empty(max_tokens * topk, **i32), torch.empty((n, PIECE), **i32),
        torch.empty(1, **i32), torch.empty(m_rows // tile_m, **i32),
    )  # fmt: skip


def plan(peers, layout, phase, topk_ids, out, *, rank, max_tokens, experts_per_rank,
         align, tile_m, max_iters=0):  # fmt: skip
    """Fill `out` (plan_buffers) for this rank's topk_ids [tokens, topk] (global
    ids, -1: none) and advance phase [1] int64; every rank must run it."""
    tokens, topk = topk_ids.shape
    _run_compiled(
        build_plan(peers.numel(), max_tokens, topk, experts_per_rank, align, tile_m, max_iters),
        ptr_arg(peers), layout.offsets["hist"], ptr_arg(phase), ptr_arg(topk_ids.contiguous()),
        *(ptr_arg(t) for t in out), rank, tokens, current_stream_arg(),
    )  # fmt: skip
    return out
