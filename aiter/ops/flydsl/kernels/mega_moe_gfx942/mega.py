# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The mega kernel of the main path and large_M (gfx942): dispatch, GEMM1 and GEMM2 (with
the combine) in one persistent launch, after ``comm.py``'s prep and plan.

Workgroups take task tickets from 8 per-XCD queues until all are empty. Each queue holds
an eighth of the blocks and:
  [0, producers / 8)  producers: P2P-write this rank's routes in the order the
                      destinations' queues need them (the plan's send list), then add
                      each route to arrived[its block] on its destination;
  then                units of the GEMM1 tiles of block pair u and the GEMM2 tiles of pair
                      u - lag, so GEMM2 and its combine traffic run under later GEMM1s.
GEMM1(b) waits until arrived[b] reaches the routes block b receives and counts its tiles
done; GEMM2(b) waits until all GEMM1 tiles of b are done. A ticket scan takes any queue's
untaken producer ticket before a compute ticket (so every producer runs), and a task only
waits for lower tickets of its queue or for producers, which never wait: the grid needs
no co-residency. The engines (``main.py``, ``large_m/mega.py``) supply the GEMM tasks.
"""

from types import SimpleNamespace

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .atomic import (
    _atomic_add_at,
    _atomic_load_at,
    _home_queue,
    _latomic_add,
    lane0_add,
)
from .comm import QUEUES, layout, row_bits
from .hw import _opaque_tx, _readlane, kernel_launcher, reload_kernargs
from .hw import _u as _uniform
from .mem import _load_i32, _rsrc_of, buffer_rsrc_at, raw_load, raw_store

# Routes per producer wave between two signals.
CHUNK = 8
# sc0 nt sc1: written through to the destination, so a vmcnt wait covers visibility
# before the signal.
P2P_AUX = 19
# Past every descriptor used here; stays out of range after adding a tile-local offset.
OOB_OFFSET = 0x7FFF0000
# The kernel's arguments every engine has (each lists them in its kernarg order).
POINTERS = (
    ["pRecvA", "pW1", "pA2", "pA2Scale", "pRecvScale", "pW1Scale", "pW2", "pW2Scale"]
    + ["pDownIds", "pRecvW", "pOutTable", "pExpertIds", "pNumValid", "pSched", "pWs"]
    + ["pX", "pXScale", "pTopkW", "pSendRoute", "pSendInfo", "pPeerA", "pPeerScale"]
    + ["pPeerIds", "pPeerW", "pPeerWs"]
)
SCALARS = ("num_routes", "num_tokens", "me", "num_blocks")


def kernel_params(pointers):
    """The kernel's arguments in kernarg order: ``pointers`` (fx.Pointer), then the
    i32 scalars."""
    return tuple((n, fx.Pointer) for n in pointers) + tuple(
        (n, fx.Int32) for n in SCALARS
    )


def mega_grid(H, I, s_cap, block_m, producers):
    """Workgroups covering every task (each queue may add one empty pair partner)."""
    return producers + (H // 256 + I // 128) * (s_cap // block_m + QUEUES)


def mega_kernel(
    *,
    name,
    params,
    shared,
    block_m,
    gate,
    down,
    gate_tiles,
    down_tiles,
    H,
    topk,
    e_local,
    token_shift,
    producers,
    lag,
    xcds,
    npes,
    wide,
    setup=None,
    prefetch=False,
    small_chunks=False,
    attrs=None,
):
    """The mega kernel's launcher (512 threads per workgroup, about one per CU).

    ``params``: the kernel's arguments (``kernel_params``); ``shared``: the LDS struct,
    an i32 array ``ab`` whose words 0 .. 2 the ticket scan and the producers use between
    tasks; ``block_m``: rows per block. ``gate(t, block, tile, expert)`` / ``down``: the
    GEMM1 / GEMM2 task of a tile (``gate_tiles`` / ``down_tiles`` per block), ``t`` the
    task's arguments ``a``, ``tid`` / ``lane`` / ``wave``, ``lds``, ``sched`` (i64),
    ``rows_cap``, ``state`` (``setup(lds)``, called once) and ``prefetch_hook()``; a task
    returns the ticket it took in its epilogue with the hook (-1: none), which the next
    ticket scan uses with ``prefetch``. ``wide``: receive rows or a2 past 2 GiB (a 64-bit
    base per route row in the producers' x stores, send_info's wide row field).
    """
    # A closure value: FlyDSL's cache key holds closure scalars but not the module
    # globals that nested functions read.
    info_row_bits = row_bits(npes * e_local, wide)
    ARRIVED = layout(e_local, npes)["ARRIVED"]
    unit = gate_tiles + down_tiles
    topk_shift = topk.bit_length() - 1
    topk_pow2 = 1 << topk_shift == topk
    e_shift = e_local.bit_length() - 1
    e_pow2 = 1 << e_shift == e_local
    assert 0 < topk <= 8 and H % 1024 == 0 and H // 128 * 4 <= 16 * 64
    scale_lanes = H // 128 * 4 // 16
    queues = QUEUES
    assert producers % queues == 0
    queue_producers = producers // queues
    # Blocks of a queue go in pairs.
    pair = 2

    def mega_kernel(**args):
        # this task's arguments: re-read from the kernarg segment before every task
        a = dict(args)
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _uniform(tid // 64)
        lds = fx.SharedAllocator().allocate(shared).peek()
        state = setup(lds) if setup is not None else None
        sched = fx.Int64(fx.ptrtoint(a["pSched"]))
        rows_cap = a["num_blocks"] * block_m

        def ticket_slot(index):
            return fx.make_view(lds.ab.ptr + index, fx.make_layout(1, 1))

        valid_rows = _uniform(_load_i32(_rsrc_of(a["pNumValid"], 4), 0))
        blocks = (valid_rows + (block_m - 1)) // block_m
        blocks = (blocks < a["num_blocks"]).select(blocks, a["num_blocks"])

        def queue_layout(queue):
            """(first block, block stride, blocks) of a queue."""
            first = blocks * queue // queues
            return first, 1, blocks * (queue + 1) // queues - first

        def queue_tasks(queue):
            return queue_producers + unit * pair * (
                (queue_layout(queue)[2] + (pair - 1)) // pair
            )

        def take_ticket(after_task=False, prefetched=None):
            """(queue, ticket) of this workgroup's next task; ticket -1 when every queue
            is empty. ``prefetched``: wave 0's ticket of the home queue taken during the
            previous task (possibly past its end). Without one, untaken producer tickets
            of any queue come before compute tickets: a GEMM1 may wait for every
            producer, so with fewer workgroups than the queues need (a grid on some XCDs
            only) producers left in another queue would never run. Producer tasks
            prefetch nothing, so the workgroup that takes the last producer scans again
            after it, and none is left."""
            if const_expr(after_task):
                # The previous task's last LDS reads are done before the slots are
                # overwritten.
                gpu.barrier()
            # Wave-uniform branches only around barriers (a lane-divergent one lets LLVM
            # move the barrier).
            if wave == 0:
                # This XCD's queue first (its blocks then share the XCD's L2), the
                # others once it is empty. Plain loads find the queues that may still
                # hold tasks: once all are handed out, the leftover workgroups exit
                # after one round of loads instead of contending atomics (an atomic per
                # leftover workgroup, even on the home queue only, slows the tasks
                # still running).
                home = _home_queue(xcds) & (queues - 1)
                cand = home
                got = fx.Int32(-1)
                if const_expr(prefetched is not None):
                    early = _uniform(prefetched)
                    got = (early < queue_tasks(home)).select(early, fx.Int32(-1))
                if got < 0:
                    open_mask = fx.Int32(0)
                    prod_mask = fx.Int32(0)
                    for q in range_constexpr(queues):
                        seen = _uniform(_atomic_load_at(sched + q * 4, "agent-one-as"))
                        bit = fx.Int32(1 << q)
                        open_mask = open_mask | (
                            seen < queue_tasks(fx.Int32(q))
                        ).select(bit, fx.Int32(0))
                        prod_mask = prod_mask | (seen < queue_producers).select(
                            bit, fx.Int32(0)
                        )
                    mask = (prod_mask != 0).select(prod_mask, open_mask)
                    tries = fx.Int32(0)
                    while (got < 0) & (tries < queues):
                        cand = (home + tries) & (queues - 1)
                        if ((mask >> cand) & 1) != 0:
                            taken = _uniform(
                                lane0_add(lane, sched + fx.Int64(cand * 4), 1)
                            )
                            got = (taken < queue_tasks(cand)).select(
                                taken, fx.Int32(-1)
                            )
                        tries = tries + 1
                ticket_slot(0).store(Vec.from_elements([cand], fx.Int32))
                ticket_slot(1).store(Vec.from_elements([got], fx.Int32))
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            queue = _uniform(Vec(ticket_slot(0).load())[0])
            ticket = _uniform(Vec(ticket_slot(1).load())[0])
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            return queue, ticket

        def produce(index):
            num_routes = a["num_routes"]
            x_rsrc = _rsrc_of(a["pX"], a["num_tokens"] * H)
            xs_rsrc = _rsrc_of(a["pXScale"], a["num_tokens"] * (scale_lanes * 16))
            w_rsrc = _rsrc_of(a["pTopkW"], num_routes * 4)
            route_rsrc = _rsrc_of(a["pSendRoute"], num_routes * 4)
            info_rsrc = _rsrc_of(a["pSendInfo"], num_routes * 4)
            oob = fx.Int32(OOB_OFFSET)
            scale_lane = lane < scale_lanes
            # Lane r < npes holds the (lo, hi) halves of rank r's buffer bases.
            peer_lane = (lane & (npes - 1)) * 8
            bases = []
            for table in ("pPeerA", "pPeerScale", "pPeerIds", "pPeerW", "pPeerWs"):
                table_rsrc = _rsrc_of(a[table], npes * 8)
                bases.append(
                    (
                        _load_i32(table_rsrc, peer_lane),
                        _load_i32(table_rsrc, peer_lane + 4),
                    )
                )

            def peer_rsrc(which, rank, num_bytes, row=None):
                """rank's buffer ``which``; with ``row`` (wave uniform), from that row of
                H bytes on."""
                lo, hi = [fx.Uint32(_readlane(half, rank)) for half in bases[which]]
                base = (fx.Uint64(hi) << 32) | fx.Uint64(lo)
                if const_expr(row is not None):
                    base = base + fx.Uint64(row) * H
                return buffer_rsrc_at(base, num_bytes)

            def lane_value(values, j):
                return _readlane(values, fx.Int32(j))

            def token_slot(route):
                """(token, slot) of a route index token * topk + slot (route >= 0)."""
                if const_expr(topk_pow2):
                    return route >> topk_shift, route & (topk - 1)
                token = fx.Int32(fx.Uint32(route) // topk)
                return token, route - token * topk

            def expert_rank(expert):
                """Rank holding global expert ``expert`` (garbage for an id < 0)."""
                if const_expr(e_pow2):
                    return expert >> e_shift
                return fx.Int32(fx.Uint32(expert) // e_local)

            # The send list is sorted by when the destinations' queues need the routes.
            # Producer workgroup ``index`` sends its chunks index, index + producers, ...
            # of CHUNK routes, its waves taking the next one from a counter in LDS word
            # 2: all producers send the earliest blocks first, and a workgroup's waves
            # finish together. (One global counter for all 128 producer waves measured
            # the same, with its atomics on the ticket counters' cache line. Sending
            # faster, the previous chunk's stores retiring under this chunk's loads,
            # measured slower overall: the first blocks' GEMM1s then run against more
            # memory and power contention.)
            chunks = (num_routes + (CHUNK - 1)) // CHUNK
            span = CHUNK
            if const_expr(small_chunks):
                # A call of fewer than CHUNK routes per producer wave sends spans of
                # that many: every wave sends, each fewer routes.
                waves = producers * 8
                span = _uniform((num_routes + (waves - 1)) // waves)
                span = (span < CHUNK).select(span, fx.Int32(CHUNK))
                span = (span > 0).select(span, fx.Int32(1))
                chunks = (num_routes + (span - 1)) // span
            if wave == 0:
                ticket_slot(2).store(Vec.from_elements([fx.Int32(0)], fx.Int32))
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()

            def claim():
                taken = fx.Int32(0)
                if lane == 0:
                    taken = _latomic_add(fx.Int32(fx.ptrtoint(lds.ab.ptr)), 2, 1)
                return taken

            chunk = index + producers * _uniform(claim())
            while chunk < chunks:
                position = chunk * span + lane
                claimed = claim()
                mine = (lane < span) & (position < num_routes)
                offset = mine.select(position * 4, oob)
                routes = _load_i32(route_rsrc, offset)
                infos = _load_i32(info_rsrc, offset)
                send = mine & (infos >= 0)
                sends = send.select(fx.Int32(1), fx.Int32(0))
                # All loads of the chunk before any store: a store may alias a later
                # load for all LLVM knows.
                pending = []
                for j in range_constexpr(CHUNK):
                    route = lane_value(routes, j)
                    ok = lane_value(sends, j) != 0
                    token, slot = token_slot(route)
                    data = [
                        raw_load(
                            T.i32x4,
                            x_rsrc,
                            ok.select(lane * 16 + part * 1024 + token * H, oob),
                        )
                        for part in range_constexpr(H // 1024)
                    ]
                    scales = raw_load(
                        T.i32x4,
                        xs_rsrc,
                        (ok & scale_lane).select(
                            lane * 16 + token * (scale_lanes * 16), oob
                        ),
                    )
                    weight = _load_i32(w_rsrc, ok.select(route * 4, oob))
                    pending.append(
                        (
                            route,
                            lane_value(infos, j),
                            ok,
                            token,
                            slot,
                            data,
                            scales,
                            weight,
                        )
                    )
                for route, info, ok, token, slot, data, scales, weight in pending:
                    row = info & ((1 << info_row_bits) - 1)
                    dest = ok.select(expert_rank(info >> info_row_bits), fx.Int32(0))
                    if const_expr(wide):
                        # a route not sent: an empty descriptor drops the stores, so
                        # their offsets are the same for every route
                        a_dst = peer_rsrc(
                            0, dest, ok.select(fx.Int32(H), fx.Int32(0)), row=row
                        )
                    else:
                        a_dst = peer_rsrc(0, dest, rows_cap * H)
                    for part in range_constexpr(H // 1024):
                        a_off = lane * 16 + part * 1024
                        raw_store(
                            data[part],
                            a_dst,
                            a_off if wide else ok.select(a_off + row * H, oob),
                            aux=P2P_AUX,
                        )
                    raw_store(
                        scales,
                        peer_rsrc(1, dest, rows_cap * (scale_lanes * 16)),
                        (ok & scale_lane).select(
                            lane * 16 + row * (scale_lanes * 16), oob
                        ),
                        aux=P2P_AUX,
                    )
                    row_off = (ok & (lane == 0)).select(row * 4, oob)
                    down_id = (a["me"] << token_shift | token) | (slot << 24)
                    raw_store(
                        down_id.ir_value(),
                        peer_rsrc(2, dest, rows_cap * 4),
                        row_off,
                        aux=P2P_AUX,
                    )
                    raw_store(
                        weight.ir_value(),
                        peer_rsrc(3, dest, rows_cap * 4),
                        row_off,
                        aux=P2P_AUX,
                    )
                rocdl.s_waitcnt(vmcnt=0)
                expert = infos >> info_row_bits
                source = expert_rank(expert) & (npes - 1)
                ws_lo, ws_hi = [
                    fx.Uint32(fx.gpu.shuffle_idx(half, source, 64)) for half in bases[4]
                ]
                block_of_row = (infos & ((1 << info_row_bits) - 1)) // block_m
                arrived = fx.Int64(
                    (fx.Uint64(ws_hi) << 32) | fx.Uint64(ws_lo)
                ) + fx.Int64((ARRIVED + block_of_row) * 4)
                if send:
                    _atomic_add_at(arrived, 1, "one-as")
                chunk = index + producers * _uniform(claimed)

        def prefetch_hook():
            """Epilog hook taking the next ticket of the home queue while the epilogue
            runs: the task has no waits left, so holding a ticket cannot delay one it
            depends on. Returns (hook, holder of wave 0's ticket)."""
            holder = []

            def hook():
                queue_addr = sched + fx.Int64((_home_queue(xcds) & (queues - 1)) * 4)
                taken = fx.Int32(-1)
                if wave == 0:
                    # Read back only at the next take_ticket: the epilogue's own loads
                    # retire it on the way.
                    taken = lane0_add(lane, queue_addr, 1)
                holder.append(taken)

            return hook, holder

        def run_task(queue, ticket):
            """Runs a task; returns the ticket prefetched during it (wave 0; -1 if
            none)."""
            next_ticket = fx.Int32(-1)
            if ticket < queue_producers:
                produce(queue * queue_producers + ticket)
            else:
                index = ticket - queue_producers
                first, stride, own = queue_layout(queue)
                # Groups of ``pair`` blocks; their GEMM1 (GEMM2) tasks alternate between
                # the blocks tile by tile, so neighbouring blocks of one expert read each
                # W tile at about the same time.
                groups = (own + (pair - 1)) // pair
                gate_tasks, down_tasks = pair * gate_tiles, pair * down_tiles
                group_tasks = gate_tasks + down_tasks
                lead = (groups < lag).select(groups, fx.Int32(lag))
                # GEMM1 of the first ``lead`` groups; then units of GEMM1(group u) and
                # GEMM2(group u - lead); then the GEMM2 of the last ``lead`` groups.
                in_head = index < gate_tasks * lead
                mid = index - gate_tasks * lead
                unit_of = mid // group_tasks
                slot = mid - unit_of * group_tasks
                in_mid = mid < group_tasks * (groups - lead)
                tail = mid - group_tasks * (groups - lead)
                is_gate = in_head | (in_mid & (slot < gate_tasks))
                group = in_head.select(
                    index // gate_tasks,
                    in_mid.select(
                        lead + unit_of - (slot >= gate_tasks).select(lead, fx.Int32(0)),
                        groups - lead + tail // down_tasks,
                    ),
                )
                sub = in_head.select(
                    index % gate_tasks,
                    in_mid.select(
                        (slot < gate_tasks).select(slot, slot - gate_tasks),
                        tail % down_tasks,
                    ),
                )
                local = group * pair + sub % pair
                tile = sub // pair
                block = first + local * stride
                t = SimpleNamespace(
                    a=a,
                    tid=tid,
                    lane=lane,
                    wave=wave,
                    lds=lds,
                    sched=sched,
                    rows_cap=rows_cap,
                    state=state,
                    prefetch_hook=prefetch_hook,
                )
                # An odd last block leaves its pair partner's tasks empty.
                if local < own:
                    expert = _uniform(
                        _load_i32(
                            _rsrc_of(a["pExpertIds"], a["num_blocks"] * 4), block * 4
                        )
                    )
                    if is_gate:
                        next_ticket = gate(t, block, tile, expert)
                    else:
                        next_ticket = down(t, block, tile, expert)
            return next_ticket

        def rebind():
            """Re-read the arguments and the thread id through values LLVM cannot see
            through: with the plain arguments LLVM hoists every task kind's address math
            out of the task loop (large_M: VGPR spills 2 -> 26, SGPR spills 56 -> 252;
            gfx942 compile-only probe)."""
            nonlocal tid, lane, wave, sched, rows_cap
            a.update(reload_kernargs(params, like=args))
            tid, lane, wave = _opaque_tx(fx.Int32(fx.thread_idx.x))
            sched = fx.Int64(fx.ptrtoint(a["pSched"]))
            rows_cap = a["num_blocks"] * block_m

        # A workgroup takes its next ticket in the epilogue of its task (``prefetch``),
        # when that task waits for nothing more: a task still only waits for tickets
        # that running workgroups hold (or for producers, which never wait), and the
        # ticket's atomic latency hides under the epilogue.
        queue, ticket = take_ticket()
        while ticket >= 0:
            rebind()
            next_ticket = run_task(queue, ticket)
            queue, ticket = take_ticket(True, next_ticket if prefetch else None)

    return kernel_launcher(
        mega_kernel, params=list(params), name=name, threads=512, attrs=attrs
    )
