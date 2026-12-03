# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The kernels around the mega kernel (``mega.py``): x quant + out zeroing, the count
exchange (prep), the routing plan (plan) and the completion barrier (finish).

Cross-rank data is written through (system scope) or lives in the uncached MORI heap; a
flag is stored after the stores it guards completed and read with system-scope loads.
Peers are int64 tables of their symmetric buffers' addresses. A call's epoch is
``calls[0] + 1``, a device counter finish advances (right in CUDA graph replays, where a
launch argument would be frozen). Expert ids out of [0, E_GLOBAL) are no route.

``ws`` (symmetric, int32; ``protocol.ws_layout``): counts [NPES][E_GLOBAL] (row s by rank
s), flags [2][NPES] (count row / combine of rank s done: the epoch), arrived [blocks]
(routes written into each block here). ``sched`` (local): the 8 ticket counters, then
from SCHED_EXPECTED the routes each block receives, its GEMM1 tiles done and large_M's
flag of its transposed A scales.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .atomic import _atomic_add_at, _sys_load_at, _sys_store_at
from .cvt import _quant_fp8
from .hw import _sleep, _u, kernel_launcher
from .mem import (
    _ld,
    _load_i32,
    _pointer,
    _rsrc,
    _rsrc_of,
    _store,
    buffer_store,
    global_typed_ptr,
)
from .protocol import ws_layout

QUEUES = 8  # the mega kernel's task queues (one per XCD, two per XCD on MI308X)
SCHED_EXPECTED = 16
# Send-order keys: a route's block position in its destination's queue (the last key:
# later or dropped).
MAX_KEYS = 64
# Routes per thread with their loads issued together (prep); plan slices of up to
# PLAN_THREADS * SLICE_PER_THREAD routes.
ROUTE_BATCH = 8
SLICE_PER_THREAD = 4
PLAN_TOTAL = 0
# send_info: destination row in bits [0, ROW_BITS), global expert above.
ROW_BITS = 19
PREP_THREADS = 1024
PLAN_THREADS = 256


def row_bits(e_global, wide):
    """send_info's row bits: ROW_BITS, or with wide receive rows (past 2 GiB) every bit
    the global expert and the sign (-1: not sent) leave."""
    return 31 - (e_global - 1).bit_length() if wide else ROW_BITS


@flyc.jit
def _flag_wait(addr, epoch):
    while _sys_load_at(addr) != epoch:
        _sleep(1)


def mega_quant_kernel(*, H):
    """x bf16 [T, H] -> x8 fp8 [T, H] + xs f32 scales [T, H / 128], one per (token, 128
    columns): max(amax, 2^-117) / 240, 1 for an all-zero group; and out [T, H] bf16 (the
    combine target) zeroed; quant == 0: only the zeroing. One wave per (token, 512
    columns): a lane holds 8 columns, a 128-column group is 16 lanes."""
    NT = 256
    CH = H // 512
    G = H // 128
    assert H % 512 == 0, H

    def kernel(
        x: fx.Int64,
        x8: fx.Int64,
        xs: fx.Int64,
        out: fx.Int64,
        tokens: fx.Int32,
        quant: fx.Int32,
    ):
        tx = fx.Int32(fx.thread_idx.x)
        lane = tx % 64
        w = fx.Int32(fx.block_idx.x) * (NT // 64) + _u(tx // 64)
        t = w // CH
        c = w - t * CH
        if t < tokens:
            u16 = (t * H + c * 512) // 8 + lane  # 16 B unit
            buffer_store(
                Vec.filled(4, 0, fx.Int32),
                _rsrc(out, fx.Int64(tokens) * (H * 2)),
                u16 * 4,
            )
            if quant != 0:
                v = Vec(
                    _ld(
                        _rsrc(x, fx.Int64(tokens) * (H * 2)),
                        u16 * 4,
                        4,
                    )
                )
                f = Vec(v.bitcast(fx.BFloat16)).to(fx.Float32)
                # 16 lanes x 8 columns: one 128-column group
                words, scale = _quant_fp8([f[i] for i in range(8)], 16)
                q = Vec.from_elements(words, fx.Int32)
                buffer_store(q, _rsrc(x8, fx.Int64(tokens) * H), u16 * 2)
                buffer_store(
                    scale,
                    _rsrc(xs, fx.Int64(tokens) * (G * 4)),
                    t * G + c * 4 + lane // 16,
                    mask=lane % 16 == 0,
                )

    return kernel_launcher(kernel, name=f"a8w4_megamoe_quant_h{H}", threads=NT)


def layout(E_LOCAL, NPES):
    """The int32 offsets of the buffers with E_LOCAL experts on each of NPES ranks:
    ws: protocol.ws_layout's CFLAG / FFLAG [NPES] each, ARRIVED [blocks].
    prep -> plan tables (PLAN_*): totals, fewest routes from one source, expert bases
    (+ rows per destination), first block of each destination's 8 queues and its block
    count [NPES][9], first send position of each key, the keys' cursors.
    prep's LDS (P_*): its own route counts, all count rows, then as the tables, and the
    routes per send key. plan's LDS (L_*): the tables, the routes and first send
    position per key of this workgroup, then the count rows.
    """
    E_GLOBAL, CFLAG, FFLAG, ARRIVED = ws_layout(E_LOCAL, NPES)
    o = {"E_GLOBAL": E_GLOBAL, "CFLAG": CFLAG, "FFLAG": FFLAG, "ARRIVED": ARRIVED}
    o["PLAN_MIN"] = E_GLOBAL
    o["PLAN_BASE"] = 2 * E_GLOBAL
    o["PLAN_QSTART"] = 3 * E_GLOBAL + NPES
    o["PLAN_KEY_BASE"] = o["PLAN_QSTART"] + NPES * 9
    o["PLAN_KEY_CURSOR"] = o["PLAN_KEY_BASE"] + MAX_KEYS
    o["PLAN_INTS"] = o["PLAN_KEY_CURSOR"] + MAX_KEYS
    o["P_HIST"] = 0
    o["P_COUNTS"] = E_GLOBAL
    o["P_BASE"] = o["P_COUNTS"] + NPES * E_GLOBAL
    o["P_TOTAL"] = o["P_BASE"] + E_GLOBAL + NPES
    o["P_MIN"] = o["P_TOTAL"] + E_GLOBAL
    o["P_QSTART"] = o["P_MIN"] + E_GLOBAL
    o["P_KEY_HIST"] = o["P_QSTART"] + NPES * 9
    o["P_INTS"] = o["P_KEY_HIST"] + MAX_KEYS
    o["L_KEY_COUNT"] = o["PLAN_INTS"]
    o["L_KEY_NEXT"] = o["L_KEY_COUNT"] + MAX_KEYS
    o["L_COUNTS"] = o["L_KEY_NEXT"] + MAX_KEYS
    o["L_INTS"] = o["L_COUNTS"] + NPES * E_GLOBAL
    return o


def _addr(ptr, index, elem_bytes=4):
    """i64 byte address of element ``index`` of a global pointer."""
    return fx.Int64(fx.ptrtoint(ptr)) + fx.Int64(index) * elem_bytes


def _gload(addr):
    """i32 at an i64 global address."""
    return fx.generic_load(_pointer(addr, fx.Int32, 4))


def _gstore(addr, value):
    fx.generic_store(_pointer(addr, fx.Int32, 4), fx.Int32(value))


def _load_i64(addr):
    return fx.generic_load(_pointer(addr, fx.Int64, 8))


def _lds_ptr(lds, index):
    return fx.inttoptr(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 4),
        lds + fx.Int32(index) * 4,
    )


def _lds_load(lds, index):
    """i32 at element ``index`` of an LDS array at byte address ``lds``."""
    return fx.generic_load(_lds_ptr(lds, index))


def _lds_store(lds, index, value):
    fx.generic_store(_lds_ptr(lds, index), fx.Int32(value))


def _lds_add(lds, index, value):
    """LDS fetch-add; returns the old value."""
    return fx.atomic_add(_lds_ptr(lds, index), fx.Int32(value), syncscope="workgroup")


def _lds_base(storage):
    return fx.Int32(fx.ptrtoint(storage.words.ptr))


def _min(a, b):
    return (a < b).select(a, b)


def _div_pow2(x, d):
    """x // d for a power-of-two d as one arithmetic shift, which rounds toward -inf like
    //. FlyDSL expands // on an Int32 into a signed division plus a floor fix-up (about
    1 us of prep's tables in its loops over LDS values)."""
    return x >> (d.bit_length() - 1)


def _valid_expert(g, E_GLOBAL):
    """Whether global expert id g routes anywhere."""
    return (g >= 0) & (g < E_GLOBAL)


def _scan(v, lane):
    """Inclusive prefix sum of the i32 ``v`` over the lanes of a wave."""
    for bit in range_constexpr(6):
        d = fx.Int32(1 << bit)
        other = fx.Int32(fx.gpu.shuffle_idx(v, fx.max(lane - d, fx.Int32(0)), 64))
        v = v + (lane >= d).select(other, fx.Int32(0))
    return v


def _mega_row_fn(E_GLOBAL, COUNTS, NPES):
    """_mega_row for E_GLOBAL experts over NPES ranks, the count rows [NPES][E_GLOBAL]
    at LDS element ``COUNTS``."""

    @flyc.jit
    def _mega_row(g, idx, me, fewest, base, lds):
        """Row of this rank's idx-th route to global expert g: source s's i-th route
        sits at virtual position NPES i + s (compacted where sources run out); fewest
        and base are expert g's."""
        pos = idx * NPES + me
        if idx >= fewest:
            pos = fx.Int32(0)
            for s in range_constexpr(NPES):
                c = _lds_load(lds, COUNTS + s * E_GLOBAL + g)
                k = idx + (me > s).select(fx.Int32(1), fx.Int32(0))
                pos = pos + _min(c, k)
        return base + pos

    return _mega_row


def _route_key(g, row, s_cap, lds, qstart, E_LOCAL, block_m):
    """Send-order key of a route to ``row`` of global expert g: the block's position in
    its destination's queue (the [NPES][9] queue starts at LDS element ``qstart``);
    MAX_KEYS - 1 for later positions and dropped routes."""
    dest = _div_pow2(g, E_LOCAL) if E_LOCAL & (E_LOCAL - 1) == 0 else g // E_LOCAL
    qs = qstart + dest * 9
    block = _div_pow2(row, block_m)
    q = (block >= _lds_load(lds, qs + 4)).select(fx.Int32(4), fx.Int32(0))
    q = q + (block >= _lds_load(lds, qs + q + 2)).select(fx.Int32(2), fx.Int32(0))
    q = q + (block >= _lds_load(lds, qs + q + 1)).select(fx.Int32(1), fx.Int32(0))
    key = _min(block - _lds_load(lds, qs + q), fx.Int32(MAX_KEYS - 1))
    return (row >= s_cap).select(fx.Int32(MAX_KEYS - 1), key)


def compile_ep_prep(E_LOCAL, NPES, *, block_m):
    """One workgroup of 1024 threads per rank: route numbering, count exchange and the
    plan tables (blocks of ``block_m`` rows).
    route_idx [T*TOPK]: rank of each route among this rank's routes to its global expert
    (unset for no route). num_valid [1]: rows this rank receives (capped at s_cap).
    plan [PLAN_INTS]: the plan kernel's tables. calls [1]: the epoch is calls[0] + 1."""
    o = layout(E_LOCAL, NPES)
    E_GLOBAL, CFLAG, ARRIVED = o["E_GLOBAL"], o["CFLAG"], o["ARRIVED"]
    PLAN_MIN, PLAN_BASE, PLAN_QSTART = o["PLAN_MIN"], o["PLAN_BASE"], o["PLAN_QSTART"]
    PLAN_KEY_BASE, PLAN_KEY_CURSOR = o["PLAN_KEY_BASE"], o["PLAN_KEY_CURSOR"]
    P_HIST, P_COUNTS, P_BASE = o["P_HIST"], o["P_COUNTS"], o["P_BASE"]
    P_TOTAL, P_MIN, P_QSTART = o["P_TOTAL"], o["P_MIN"], o["P_QSTART"]
    P_KEY_HIST, P_INTS = o["P_KEY_HIST"], o["P_INTS"]
    # A thread per global expert; the count rows in passes of the workgroup (the last
    # one partial unless the workgroup divides them).
    COUNTS = NPES * E_GLOBAL
    COUNT_PASSES = (COUNTS + PREP_THREADS - 1) // PREP_THREADS
    assert E_GLOBAL + NPES <= PREP_THREADS and NPES * 9 <= PREP_THREADS
    _mega_row = _mega_row_fn(E_GLOBAL, P_COUNTS, NPES)

    def round_block(rows):
        """rows rounded up to whole blocks (a mask, see _div_pow2)."""
        return (rows + (block_m - 1)) & -block_m

    @fx.struct
    class Shared:
        words: fx.Array[fx.Int32, P_INTS, 16]

    def ep_prep_kernel(
        pTopkIds: fx.Pointer,
        pRouteIdx: fx.Pointer,
        pWs: fx.Pointer,
        pWsPeers: fx.Pointer,
        pNumValid: fx.Pointer,
        pSched: fx.Pointer,
        pPlan: fx.Pointer,
        pCalls: fx.Pointer,
        num_routes: fx.Int32,
        me: fx.Int32,
        s_cap: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lds = _lds_base(fx.SharedAllocator().allocate(Shared).peek())
        epoch = _gload(_addr(pCalls, 0)) + 1
        blocks = s_cap // block_m
        if tid < E_GLOBAL:
            _lds_store(lds, P_HIST + tid, 0)
        # Before the count flag: no source adds to arrived before it saw this flag.
        for b in range(tid, blocks, PREP_THREADS):
            _sys_store_at(_addr(pWs, ARRIVED + fx.Int32(b)), 0)
        gpu.barrier()
        # Route numbering, ROUTE_BATCH routes per thread with their loads issued
        # together (0 past the routes).
        topk_rsrc = _rsrc_of(pTopkIds, num_routes * 4)
        for r0 in range(0, num_routes, ROUTE_BATCH * PREP_THREADS):
            first = fx.Int32(r0) + tid
            experts = [
                _load_i32(topk_rsrc, (first + j * PREP_THREADS) * 4)
                for j in range_constexpr(ROUTE_BATCH)
            ]
            for j in range_constexpr(ROUTE_BATCH):
                r = first + j * PREP_THREADS
                if (r < num_routes) & _valid_expert(experts[j], E_GLOBAL):
                    _gstore(_addr(pRouteIdx, r), _lds_add(lds, P_HIST + experts[j], 1))
        gpu.barrier()
        for j in range_constexpr(COUNT_PASSES):
            i = tid + j * PREP_THREADS
            if i < COUNTS:
                peer_ws = _load_i64(_addr(pWsPeers, i // E_GLOBAL, 8))
                e = i % E_GLOBAL
                _sys_store_at(
                    peer_ws + fx.Int64(me * E_GLOBAL + e) * 4,
                    _lds_load(lds, P_HIST + e),
                )
        # this thread's count row stores and arrived zeroing landed
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if tid < NPES:
            # flag[me] = epoch on rank tid, then wait for its flag here
            peer = _load_i64(_addr(pWsPeers, tid, 8))
            _sys_store_at(peer + fx.Int64(CFLAG + me) * 4, epoch)
            _flag_wait(_addr(pWs, CFLAG + tid), epoch)
        gpu.barrier()
        for j in range_constexpr(COUNT_PASSES):
            i = tid + j * PREP_THREADS
            if i < COUNTS:
                _lds_store(lds, P_COUNTS + i, _sys_load_at(_addr(pWs, i)))
        gpu.barrier()
        # Per global expert: routes from all sources (total) and the fewest from one.
        if tid < E_GLOBAL:
            total = fx.Int32(0)
            fewest = fx.Int32(1 << 30)
            for s in range_constexpr(NPES):
                c = _lds_load(lds, P_COUNTS + s * E_GLOBAL + tid)
                total = total + c
                fewest = _min(c, fewest)
            _lds_store(lds, P_TOTAL + tid, total)
            _lds_store(lds, P_MIN + tid, fewest)
        gpu.barrier()
        # Destination d's experts start on block boundaries in expert order: every
        # thread adds the padded totals of the experts of its destination before it.
        if tid < E_GLOBAL:
            d = tid // E_LOCAL
            expert_base = fx.Int32(0)
            for k in range_constexpr(E_LOCAL - 1):
                g = d * E_LOCAL + k
                rows = round_block(_lds_load(lds, P_TOTAL + g))
                expert_base = expert_base + (g < tid).select(rows, fx.Int32(0))
            _lds_store(lds, P_BASE + tid, expert_base)
            if tid % E_LOCAL == E_LOCAL - 1:
                _lds_store(
                    lds,
                    P_BASE + E_GLOBAL + d,
                    expert_base + round_block(_lds_load(lds, P_TOTAL + tid)),
                )
        for b in range(tid, blocks, PREP_THREADS):
            _gstore(_addr(pSched, SCHED_EXPECTED + blocks + fx.Int32(b)), 0)
            _gstore(_addr(pSched, SCHED_EXPECTED + 2 * blocks + fx.Int32(b)), 0)
        if tid < SCHED_EXPECTED:
            _gstore(_addr(pSched, tid), 0)
        gpu.barrier()
        # Plan tables: totals, fewest routes from one source, expert bases, and the first
        # block of each of destination d's queues (its valid blocks split in eight), then
        # the block count.
        if tid < E_GLOBAL:
            _gstore(_addr(pPlan, PLAN_TOTAL + tid), _lds_load(lds, P_TOTAL + tid))
            _gstore(_addr(pPlan, PLAN_MIN + tid), _lds_load(lds, P_MIN + tid))
        if tid < E_GLOBAL + NPES:
            _gstore(_addr(pPlan, PLAN_BASE + tid), _lds_load(lds, P_BASE + tid))
        if tid < NPES * 9:
            dest_rows = _lds_load(lds, P_BASE + E_GLOBAL + tid // 9)
            qstart = _min(dest_rows, s_cap) // block_m * (tid % 9) // 8
            _lds_store(lds, P_QSTART + tid, qstart)
            _gstore(_addr(pPlan, PLAN_QSTART + tid), qstart)
        if tid < MAX_KEYS:
            _lds_store(lds, P_KEY_HIST + tid, 0)
            _gstore(_addr(pPlan, PLAN_KEY_CURSOR + tid), 0)
        gpu.barrier()
        # Routes per send key: the plan places every route at its key's base plus its
        # rank within the key. This rank's routes to expert g are idx = 0 .. C[me][g] - 1
        # and their rows grow with idx, so each block takes a range of idx.
        if tid < E_GLOBAL:
            n_g = _lds_load(lds, P_COUNTS + me * E_GLOBAL + tid)
            fewest_g = _lds_load(lds, P_MIN + tid)
            base_g = _lds_load(lds, P_BASE + tid)
            lo = fx.Int32(0)
            while lo < n_g:
                row = _mega_row(tid, lo, me, fewest_g, base_g, lds)
                end = (_div_pow2(row, block_m) + 1) * block_m
                hi = n_g
                if lo < fewest_g:
                    # Rows base + NPES idx + me up to fewest: the first idx at or past
                    # the next block.
                    hi = _min(_div_pow2(end - base_g - me + NPES - 1, NPES), fewest_g)
                else:
                    search_lo = lo + 1
                    search_hi = n_g
                    while search_lo < search_hi:
                        mid = _div_pow2(search_lo + search_hi, 2)
                        if _mega_row(tid, mid, me, fewest_g, base_g, lds) >= end:
                            search_hi = mid
                            hi = mid
                        else:
                            search_lo = mid + 1
                hi = _min(hi, n_g)
                key = _route_key(tid, row, s_cap, lds, P_QSTART, E_LOCAL, block_m)
                _lds_add(lds, P_KEY_HIST + key, hi - lo)
                lo = hi
        gpu.barrier()
        if tid < MAX_KEYS:  # wave 0: the keys' first send positions
            routes = _lds_load(lds, P_KEY_HIST + tid)
            first = _scan(routes, tid) - routes
            _gstore(_addr(pPlan, PLAN_KEY_BASE + tid), first)
        if tid == 0:
            my_rows = _lds_load(lds, P_BASE + E_GLOBAL + me)
            _gstore(_addr(pNumValid, 0), _min(my_rows, s_cap))

    return kernel_launcher(ep_prep_kernel, threads=PREP_THREADS, grid=1)


def compile_ep_plan(E_LOCAL, NPES, *, block_m, wide=False):
    """Routing plan, one workgroup of 256 threads per slice of this rank's routes:
    send_route / send_info [T*TOPK]: all routes sorted by when the destinations' queues
    need them (block position in the queue, the send key): workgroup j places the routes
    of slice j at their key's base (prep) plus a range reserved with an atomic on the
    key's cursor. info = destination row | global expert << row_bits(E_GLOBAL, wide), -1
    past s_cap; slots without a route go last, with info -1.
    gu_ids [s_cap] (row ids, -1 for padding) / expert_ids / sched expected rows per
    block: this rank's blocks of ``block_m`` rows; down_ids (the local view): padding
    rows -1 (producers fill the valid ones). The rows of an expert interleave the sources
    (_mega_row), so every block holds about as many routes of each source."""
    o = layout(E_LOCAL, NPES)
    E_GLOBAL, PLAN_MIN, PLAN_BASE = o["E_GLOBAL"], o["PLAN_MIN"], o["PLAN_BASE"]
    PLAN_QSTART, PLAN_KEY_BASE = o["PLAN_QSTART"], o["PLAN_KEY_BASE"]
    PLAN_KEY_CURSOR, PLAN_INTS = o["PLAN_KEY_CURSOR"], o["PLAN_INTS"]
    L_KEY_COUNT, L_KEY_NEXT, L_INTS = o["L_KEY_COUNT"], o["L_KEY_NEXT"], o["L_INTS"]
    L_COUNTS, COUNTS = o["L_COUNTS"], NPES * E_GLOBAL
    _mega_row = _mega_row_fn(E_GLOBAL, L_COUNTS, NPES)
    # A closure value, in FlyDSL's cache key (module globals are not).
    info_row_bits = row_bits(E_GLOBAL, wide)
    assert block_m <= PLAN_THREADS

    @fx.struct
    class Shared:
        words: fx.Array[fx.Int32, L_INTS, 16]

    def ep_plan_kernel(
        pTopkIds: fx.Pointer,
        pRouteIdx: fx.Pointer,
        pPlan: fx.Pointer,
        pWs: fx.Pointer,
        pSendRoute: fx.Pointer,
        pSendInfo: fx.Pointer,
        pGuIds: fx.Pointer,
        pDownIds: fx.Pointer,
        pExpertIds: fx.Pointer,
        pSched: fx.Pointer,
        num_routes: fx.Int32,
        me: fx.Int32,
        s_cap: fx.Int32,
        num_slices: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        wg = fx.Int32(fx.block_idx.x)
        lds = _lds_base(fx.SharedAllocator().allocate(Shared).peek())
        for j in range_constexpr((PLAN_INTS + PLAN_THREADS - 1) // PLAN_THREADS):
            i = tid + j * PLAN_THREADS
            if i < PLAN_INTS:
                _lds_store(lds, i, _gload(_addr(pPlan, i)))
        # the count rows, complete since prep's count flags
        for j in range_constexpr((COUNTS + PLAN_THREADS - 1) // PLAN_THREADS):
            i = tid + j * PLAN_THREADS
            if i < COUNTS:
                _lds_store(lds, L_COUNTS + i, _gload(_addr(pWs, i)))
        if tid < MAX_KEYS:
            _lds_store(lds, L_KEY_COUNT + tid, 0)
        gpu.barrier()
        per = (num_routes + num_slices - 1) // num_slices
        begin = wg * per
        end = _min(begin + per, num_routes)
        routes, infos, keys, ranks = [], [], [], []
        for j in range_constexpr(SLICE_PER_THREAD):
            route = begin + j * PLAN_THREADS + tid
            info = fx.Int32(0)
            key = fx.Int32(0)
            rank = fx.Int32(0)
            if route < end:
                g = _gload(_addr(pTopkIds, route))
                info = fx.Int32(-1)
                key = fx.Int32(MAX_KEYS - 1)
                if _valid_expert(g, E_GLOBAL):
                    row = _mega_row(
                        g,
                        _gload(_addr(pRouteIdx, route)),
                        me,
                        _lds_load(lds, PLAN_MIN + g),
                        _lds_load(lds, PLAN_BASE + g),
                        lds,
                    )
                    info = (row < s_cap).select(
                        row | (g << info_row_bits), fx.Int32(-1)
                    )
                    key = _route_key(g, row, s_cap, lds, PLAN_QSTART, E_LOCAL, block_m)
                rank = _lds_add(lds, L_KEY_COUNT + key, 1)
            routes.append(route)
            infos.append(info)
            keys.append(key)
            ranks.append(rank)
        gpu.barrier()
        if tid < MAX_KEYS:
            key_routes = _lds_load(lds, L_KEY_COUNT + tid)
            reserved = fx.Int32(0)
            if key_routes > 0:
                reserved = _atomic_add_at(
                    _addr(pPlan, PLAN_KEY_CURSOR + tid), key_routes, "agent"
                )
            _lds_store(
                lds, L_KEY_NEXT + tid, _lds_load(lds, PLAN_KEY_BASE + tid) + reserved
            )
        gpu.barrier()
        for j in range_constexpr(SLICE_PER_THREAD):
            if routes[j] < end:
                at = _lds_load(lds, L_KEY_NEXT + keys[j]) + ranks[j]
                _gstore(_addr(pSendRoute, at), routes[j])
                _gstore(_addr(pSendInfo, at), infos[j])
        # This rank's blocks, one per workgroup at a time (a thread per row): expert,
        # routes and row ids.
        blocks = _min(_lds_load(lds, PLAN_BASE + E_GLOBAL + me), s_cap) // block_m
        for b in range(wg, blocks, num_slices):
            block = fx.Int32(b)
            first_row = block * block_m
            # the block's expert: the last one whose rows start at or before it
            e = fx.Int32(0)
            for k in range_constexpr((E_LOCAL - 1).bit_length() - 1, -1, -1):
                step = e + (1 << k)
                at = _min(step, fx.Int32(E_LOCAL - 1))
                start = _lds_load(lds, PLAN_BASE + me * E_LOCAL + at)
                e = ((step < E_LOCAL) & (start <= first_row)).select(step, e)
            block_g = me * E_LOCAL + e
            left = _lds_load(lds, PLAN_TOTAL + block_g) - (
                first_row - _lds_load(lds, PLAN_BASE + block_g)
            )
            block_n = _min(left, fx.Int32(block_m))
            if tid == 0:
                _gstore(_addr(pExpertIds, block), e)
                _gstore(_addr(pSched, SCHED_EXPECTED + block), block_n)
            pos = first_row + tid
            if const_expr(block_m < PLAN_THREADS):
                if tid < block_m:  # the threads past a block's rows write nothing
                    row_id = (tid < block_n).select(pos, fx.Int32(-1))
                    _gstore(_addr(pGuIds, pos), row_id)
                    if tid >= block_n:
                        _gstore(_addr(pDownIds, pos), -1)
            else:
                _gstore(_addr(pGuIds, pos), (tid < block_n).select(pos, fx.Int32(-1)))
                if tid >= block_n:
                    _gstore(_addr(pDownIds, pos), -1)

    return kernel_launcher(ep_plan_kernel, threads=PLAN_THREADS, grid="num_slices")


def mega_finish_kernel(*, E_LOCAL, NPES):
    """After the mega kernel (same stream): tell every rank this rank's remote adds are
    done, wait for all ranks, then advance the epoch (calls[0]).
    ``E_LOCAL``: experts per rank, ``NPES``: ranks (the workspace layout)."""
    _, _, FFLAG, _ = ws_layout(E_LOCAL, NPES)

    def kernel(ws: fx.Int64, ws_tab: fx.Int64, calls: fx.Int64, me: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        calls_p = global_typed_ptr(calls, T.i32)
        epoch = calls_p[fx.Int32(0)] + 1
        if tid < NPES:
            tab = global_typed_ptr(ws_tab, T.i64, align=8)
            _sys_store_at(
                fx.Int64(tab[tid]) + fx.Int64((FFLAG + me) * 4),
                epoch,
            )
            _flag_wait(fx.Int64(ws) + fx.Int64((FFLAG + tid) * 4), epoch)
        if tid == 0:  # one wave: every lane's wait is over
            _store(calls_p, fx.Int32(0), epoch)

    return kernel_launcher(
        kernel,
        name=f"a8w4_megamoe_finish_e{E_LOCAL}" + ("" if NPES == 8 else f"_n{NPES}"),
        threads=64,
        grid=1,
    )
