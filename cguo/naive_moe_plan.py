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

so a source knows where its rows land without asking. "p's experts before g"
are in position order: with rot (build_plan) a rank's last expert, the fused
shared one, comes first. Outputs (this rank's):

    starts / psum  this rank's experts own rows [starts[e], psum[e]), e the
                   position (the route kernels' starts / psum when rot = 0)
    send_list      this rank's routes (t * topk + k), grouped by expert
    pieces         [n_pieces, 4] int32 (slot p * EPR + position, first row on
                   p, rows, offset in send_list): this rank's rows on each expert,
                   split at tile_m boundaries of the receiver's rows, so one piece
                   feeds one GEMM1 tile; in slot order, or with interleave in
                   (position, receiver) order
    src_mask       this rank's GEMM1 tiles (up to the last expert's padded end):
                   bit s set when source s has rows in the tile

The counts carry their phase (``phase << 32 | count``), so a poll that sees this
phase sees the count: relaxed stores and polls, no fence. hist has a slot per
phase parity: a rank that pushes the next phase's counts has seen this phase's
counts of every rank, so every rank has pushed (and so read) the phase before.
Every rank waits for every rank's counts, after its own kernels of the previous
layer, so the plan is also the layer barrier the dispatch barrier was.

The producer (build_producer) then ships every piece, a wave per piece: TDM
gather-loads of its rows of x and x_scale (8 token rows per load, the runs
`slots` at a time), TDM gather-stores of them to its rows of the receiver's a /
a_scale and a row_map entry per row (the route's comb TDM row here, its weight),
all written through to system scope; once they are done, the phase into the
receiver's flags[tile][this rank], relaxed (production's S1F producer, without
its pipeline). GEMM1 waits on those flags per M tile. Step 4.4 runs it in
GEMM1's first workgroups (producer: their waves that fit the tile's LDS, one
run each); send runs it as a kernel of its own (step 4.3: every run of a piece
in flight at once, the single-GPU test's).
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
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.tdm_gather_shim import (
    make_tensor_gather_descriptor,
    tensor_store_gather,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from naive_moe_p2p import WAVE, ceildiv, peer_base

PIECE = 4  # int32 per piece: expert, first row, rows, send_list offset
RUN = 8  # rows per TDM gather (32-bit indices)
SCOPE_SYS = 3 << 3  # TDM cache policy: written through to the system scope
SEND_WAVES = 512  # send workgroups (one wave each): about one piece each at tpr 256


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


def position(g, experts_per_rank, rot):
    """Global expert g -> its slot p * EPR + q (rank p, position q = (local + rot)
    % EPR): the order a rank's experts are laid out in (see build_plan's rot)."""
    if rot == 0:
        return g
    local = g % experts_per_rank
    q = local + rot
    q = (q >= experts_per_rank).select(q - experts_per_rank, q)
    return g - local + q


@functools.cache
def build_plan(world, max_tokens, topk, experts_per_rank, align, tile_m, rot=0,
               interleave=False, max_iters=0):  # fmt: skip
    """rot: a rank lays out its local expert l at position (l + rot) % EPR (rot 1:
    the last one, the fused shared expert, first; its tiles need no other rank's
    rows). Every output indexes experts by position: starts / psum [position],
    a piece's expert p * EPR + position. interleave: pieces in (position,
    receiver p - rank mod world) order, the order every receiver's GEMM1 starts
    its tiles in, instead of (receiver, position). max_iters > 0 (tests): a poll
    traps after that many tries instead of hanging."""
    EPR, EXPERTS, ROUTES = experts_per_rank, world * experts_per_rank, max_tokens * topk
    LANES = ceildiv(EXPERTS, WAVE) * WAVE
    WAVES = LANES // WAVE
    assert LANES <= 1024 and world <= WAVE and align % tile_m == 0 and 0 <= rot < EPR

    @fx.struct
    class Lds:
        cnt: fx.Array[fx.Int32, LANES, 16]  # count, then send_list offset, per expert
        start: fx.Array[fx.Int32, LANES, 16]  # padded-total prefix per expert
        order: fx.Array[fx.Int32, LANES, 16]  # interleave: piece counts, then offsets
        w0: fx.Array[fx.Int32, WAVES, 16]  # block_scan wave totals, one per scan
        w1: fx.Array[fx.Int32, WAVES, 16]
        w2: fx.Array[fx.Int32, WAVES, 16]

    @flyc.kernel(
        name=f"naive_moe_plan_w{world}_t{max_tokens}_k{topk}_e{EPR}_a{align}_m{tile_m}"
        + (f"_r{rot}" if rot else "") + ("_il" if interleave else ""),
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

        # 1. Each route's place among this rank's routes on its expert (from here
        # on an expert is its slot, position(g); lane tid is slot tid).
        routes = tokens * topk
        gs, places = [], []
        for i in range_constexpr(ceildiv(ROUTES, LANES)):  # every load in flight at once
            r = tid + i * LANES
            gs.append((r < routes).select(fx.Int32(ids_t[(r < routes).select(r, 0)]), fx.Int32(-1)))
        for i in range_constexpr(len(gs)):
            g = gs[i]
            ok = (g >= 0) & (g < EXPERTS)
            g = ok.select(position(ok.select(g, 0), EPR, rot), fx.Int32(-1))
            gs[i] = g
            place = fx.Int32(0)
            if g >= 0:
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

        # 5. Pieces: this rank's rows [first, first + count) on g, split at tile_m;
        # numbered in slot order, or with interleave in (position, receiver) order:
        # the counts go to LDS at that index, are scanned there and come back.
        n = (count > 0).select((first + count - 1) // tile_m - first // tile_m + 1, fx.Int32(0))
        if const_expr(interleave):
            order = lds.order.ptr
            p = g // EPR
            pr = p - rank
            pr = (pr < 0).select(pr + world, pr)
            at_order = (tid < EXPERTS).select((g - p * EPR) * world + pr, tid)
            order[at_order] = n
            gpu.barrier()
            n_at = order[tid]
            pre, n_total = block_scan(n_at, lds.w2.ptr, lane, wave, waves=WAVES)
            order[tid] = pre  # every lane read its count before block_scan's barrier
            gpu.barrier()
            piece0 = order[at_order]
        else:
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
            if gs[i] >= 0:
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


def uniform(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def lane_value(v, i):
    """Lane i's v, wave-uniform."""
    return fx.Int32(rocdl.readlane(T.i32, _raw(fx.Int32(v)), _raw(fx.Int32(i))))


def global_view(addr):
    """A dword view at a 64-bit global address: what the TDM descriptor wants."""
    ptr = fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16), fx.Int64(addr))
    return fx.Tensor(fx.make_view(ptr, fx.make_layout(1, 1)))


class Producer(NamedTuple):
    """A producer that GEMM1 runs in its first `blocks` workgroups (step 4.4):
    `fn` (build_producer's) in each of their waves that has `wave_bytes` of the
    workgroup's LDS."""

    blocks: int
    fn: object
    wave_bytes: int


@functools.cache
def build_producer(world, max_tokens, hidden, topk, experts_per_rank, tile_m, offsets,
                   row_units, m_rows, slots):  # fmt: skip
    """The producer, one wave: pieces worker, worker + workers, ... of the plan
    to their rows on their experts' ranks, through `slots` runs of LDS (a run:
    8 rows of x and x_scale, slot_bytes). offsets: the "a", "a_scale",
    "row_map", "flags" regions. Returns (produce, slot_bytes)."""
    EPR = experts_per_rank
    ROW_DW, SC_DW = hidden // 8, hidden // 128  # dwords of one fp4 row, one e8m0 row
    assert hidden % 128 == 0 and tile_m % RUN == 0
    RUNS, H = tile_m // RUN, ceildiv(tile_m, WAVE)  # runs of a piece (<= tile_m rows), rows per lane
    SLOTS = min(slots, RUNS)
    BATCHES = ceildiv(RUNS, SLOTS)
    SLOT = RUN * (ROW_DW + SC_DW) * 4  # LDS bytes of one run: fp4 rows, then e8m0 rows
    off_a, off_a_scale, off_row_map, off_flags = offsets

    @flyc.jit
    def produce(lds, lds_off, worker, phase, peers, x, x_scale, topk_weights, comb_row0,
                send_list, pieces, n_pieces, rank, *, workers):  # fmt: skip
        lane = fx.Int32(fx.thread_idx.x) % WAVE
        l_rows = fx.Tensor(fx.make_view(
            fx.recast_iter(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16), lds),
            fx.make_layout(1, 1),
        ))  # fmt: skip
        g_x, g_xs = global_view(fx.ptrtoint(x)), global_view(fx.ptrtoint(x_scale))
        now = ptr_buf_tensor(phase, fx.Int64)[0]
        pcs, sl = ptr_buf_tensor(pieces), ptr_buf_tensor(send_list)
        my_row0 = ptr_buf_tensor(comb_row0)[rank]

        def gather(global_ptr, idx, row_dw, bound, stride, slot, scale):
            at = lds_off + slot * SLOT + (RUN * ROW_DW * 4 if scale else 0)
            return make_tensor_gather_descriptor(
                global_ptr, l_rows, idx, row_width=row_dw, tensor_dim0=row_dw,
                tensor_dim1=bound, stride=stride, elem_bytes=4, lds_byte_offset=at,
            )  # fmt: skip

        for i in range(worker, uniform(ptr_buf_tensor(n_pieces)[0]), workers):
            g, row0 = uniform(pcs[i * PIECE]), uniform(pcs[i * PIECE + 1])
            n, off = uniform(pcs[i * PIECE + 2]), uniform(pcs[i * PIECE + 3])
            dst = fx.Int64(rocdl.readfirstlane(T.i64, _raw(peer_base(peers, g // EPR))))
            g_a, g_as = global_view(dst + off_a), global_view(dst + off_a_scale)
            # Row q of the piece is lane q % WAVE's route q // WAVE.
            routes = []
            for h in range_constexpr(H):
                q = lane + h * WAVE
                routes.append(sl[off + (q < n).select(q, 0)])

            def rows(j, value):  # run j's 8 per-row values (wave-uniform), past n: none
                return [(fx.Int32(j * RUN + r) < n).select(value(j * RUN + r), fx.Int32(-1))
                        for r in range(RUN)]  # fmt: skip

            # The runs, SLOTS at a time (all in flight): rows of x and x_scale
            # (token rows past max_tokens: none) into the slots, then to their rows
            # there (past m_rows: none).
            for b in range_constexpr(BATCHES):
                if fx.Int32(b * SLOTS * RUN) < n:
                    j0, j1 = b * SLOTS, min(RUNS, (b + 1) * SLOTS)
                    for j in range_constexpr(j0, j1):
                        if fx.Int32(j * RUN) < n:
                            src = rows(j, lambda q: lane_value(routes[q // WAVE] // topk, q % WAVE))
                            src = [(t >= 0).select(t, max_tokens) for t in src]
                            tdm_ops.tensor_load_gather(gather(g_x, src, ROW_DW, max_tokens, ROW_DW, j - j0, False))
                            tdm_ops.tensor_load_gather(gather(g_xs, src, SC_DW, max_tokens, SC_DW, j - j0, True))
                    fx.rocdl.s_wait_tensorcnt(0)
                    for j in range_constexpr(j0, j1):
                        if fx.Int32(j * RUN) < n:
                            dst_rows = rows(j, lambda q: row0 + q)
                            dst_rows = [(r >= 0).select(r, m_rows) for r in dst_rows]
                            tensor_store_gather(gather(g_a, dst_rows, ROW_DW, m_rows, ROW_DW, j - j0, False), SCOPE_SYS)
                            tensor_store_gather(gather(g_as, dst_rows, SC_DW, m_rows, SC_DW, j - j0, True), SCOPE_SYS)
                    if const_expr(b + 1 < BATCHES):
                        fx.rocdl.s_wait_tensorcnt(0)  # the next batch reuses the slots
            # ... and GEMM2's row map: the route's comb slot (t * topk + k = route)
            # on this rank, and its weight.
            for h in range_constexpr(H):
                q = lane + h * WAVE
                if q < n:
                    w = fx.Int64(fx.Uint32(ptr_buf_tensor(topk_weights)[routes[h]]))
                    store_relaxed_system(
                        dst + off_row_map + fx.Int64(row0 + q) * 8,
                        (w << 32) | fx.Int64(fx.Uint32(my_row0 + routes[h] * row_units)),
                    )
            fx.rocdl.s_wait_tensorcnt(0)
            # Every row of the piece has landed: its tile's flag for this rank.
            fx.rocdl.s_wait_storecnt(0)
            if lane == 0:
                store_relaxed_system(dst + off_flags + fx.Int64((row0 // tile_m) * world + rank) * 8, now)

    return produce, SLOT


def producer(layout, comb, *, world, max_tokens, hidden, topk, experts_per_rank, tile_m,
             blocks, slots=1):  # fmt: skip
    """GEMM1's Producer (step 4.4): `blocks` workgroups, `slots` runs of LDS per
    wave (GEMM1 runs it in the waves that fit its LDS)."""
    off = layout.offsets
    m_rows = dict(layout.regions)["row_map"] // 8
    fn, slot = build_producer(world, max_tokens, hidden, topk, experts_per_rank, tile_m,
                              (off["a"], off["a_scale"], off["row_map"], off["flags"]),
                              comb.row_units, m_rows, slots)  # fmt: skip
    return Producer(blocks, fn, min(slots, tile_m // RUN) * slot)


def producer_args(peers, phase, x, x_scale, topk_weights, out, comb, *, rank):
    """The producer's kernel arguments after its phase (see build_producer)."""
    return (ptr_arg(peers), ptr_arg(x), ptr_arg(x_scale), ptr_arg(topk_weights.contiguous()),
            ptr_arg(comb.row0), ptr_arg(out.send_list), ptr_arg(out.pieces),
            ptr_arg(out.n_pieces), rank)  # fmt: skip


@functools.cache
def build_send(world, max_tokens, hidden, topk, experts_per_rank, tile_m, offsets, row_units, m_rows,
               slots):  # fmt: skip
    """The producer as a kernel of its own (step 4.3): SEND_WAVES one-wave
    workgroups, `slots` runs of a piece in flight at once (4.3: all of them;
    1: GEMM1's producer, for the single-GPU test)."""
    slots = min(slots, tile_m // RUN)
    produce, slot = build_producer(world, max_tokens, hidden, topk, experts_per_rank, tile_m,
                                   offsets, row_units, m_rows, slots)  # fmt: skip

    @flyc.kernel(
        name=f"naive_moe_send_w{world}_t{max_tokens}_h{hidden}_k{topk}_e{experts_per_rank}_m{tile_m}"
        + ("" if slots == tile_m // RUN else f"_s{slots}"),
        known_block_size=[WAVE, 1, 1],
    )
    def kernel(
        phase: fx.Pointer,  # [1] int64, after this layer's plan
        peers: fx.Pointer,  # [world] int64 arena bases
        x: fx.Pointer,  # [>= tokens, hidden/2] fp4
        x_scale: fx.Pointer,  # [>= tokens, hidden/32] e8m0
        topk_weights: fx.Pointer,  # [tokens, topk] fp32
        comb_row0: fx.Pointer,  # [world] int32: rank s's first comb TDM row
        send_list: fx.Pointer,  # the plan's
        pieces: fx.Pointer,
        n_pieces: fx.Pointer,
        rank: fx.Int32,
    ):
        lds = fx.SharedAllocator(static=True).allocate(slots * slot)._ptr
        produce(lds, fx.Int32(0), fx.Int32(fx.block_idx.x), phase, peers, x, x_scale,
                topk_weights, comb_row0, send_list, pieces, n_pieces, rank, workers=SEND_WAVES)  # fmt: skip

    @flyc.jit
    def launch(
        phase: fx.Pointer,
        peers: fx.Pointer,
        x: fx.Pointer,
        x_scale: fx.Pointer,
        topk_weights: fx.Pointer,
        comb_row0: fx.Pointer,
        send_list: fx.Pointer,
        pieces: fx.Pointer,
        n_pieces: fx.Pointer,
        rank: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            phase, peers, x, x_scale, topk_weights, comb_row0, send_list, pieces, n_pieces, rank,
        ).launch(grid=(SEND_WAVES, 1, 1), block=(WAVE, 1, 1), stream=stream)  # fmt: skip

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
         align, tile_m, rot=0, interleave=False, max_iters=0):  # fmt: skip
    """Fill `out` (plan_buffers) for this rank's topk_ids [tokens, topk] (global
    ids, -1: none) and advance phase [1] int64; every rank must run it with the
    same rot / interleave (build_plan)."""
    tokens, topk = topk_ids.shape
    _run_compiled(
        build_plan(peers.numel(), max_tokens, topk, experts_per_rank, align, tile_m, rot,
                   interleave, max_iters),  # fmt: skip
        ptr_arg(peers), layout.offsets["hist"], ptr_arg(phase), ptr_arg(topk_ids.contiguous()),
        *(ptr_arg(t) for t in out), rank, tokens, current_stream_arg(),
    )  # fmt: skip
    return out


def send(peers, layout, phase, x, x_scale, topk_weights, out, comb, *, rank, max_tokens,
         experts_per_rank, tile_m, slots=None):  # fmt: skip
    """Every route of this rank's plan `out` to its row on its expert's rank:
    x [>= tokens, hidden/2] fp4 and x_scale [>= tokens, hidden/32] e8m0 rows
    (contiguous) into its a / a_scale, the route's comb slot here (comb_scatter's
    geometry) and weight into its row_map, then one flag per piece. slots: runs
    of a piece in flight at once (None: all, step 4.3's; 1: GEMM1's producer)."""
    hidden = 2 * x.shape[1]
    assert x.is_contiguous() and x_scale.is_contiguous() and x_scale.shape[1] == hidden // 32
    off = layout.offsets
    m_rows = dict(layout.regions)["row_map"] // 8
    offsets = (off["a"], off["a_scale"], off["row_map"], off["flags"])
    _run_compiled(
        build_send(peers.numel(), max_tokens, hidden, topk_weights.shape[1], experts_per_rank,
                   tile_m, offsets, comb.row_units, m_rows, slots or tile_m // RUN),
        ptr_arg(phase), *producer_args(peers, phase, x, x_scale, topk_weights, out, comb, rank=rank),
        current_stream_arg(),
    )  # fmt: skip
