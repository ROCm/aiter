# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Inlinable VMEM and uc48 SDMA roles, including dispatch completion.

The enclosing kernel selects the communication workgroup count. VMEM
workgroups use the original flat, lane-metadata token/peer exchange. SDMA
retains uc48's Q4, dense COPY, published origin, M64 metadata and C512 ready
chunks. Its three peer workgroups each own four waves/queues; the remaining
workgroups produce one M64 metadata tile at a time. T8192 has 16 ready
counters, each with eight producers; the preceding kernel clears all 16.
At T8192 both the default 128-WG and legacy 192-WG roles do useful work. No separate
dispatch-ready kernel is launched.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64, buf_copy_load as load, buf_copy_store as store,
    ptr_buf_tensor as view,
)

THREADS = 128
DISPATCH_WORKERS = 192
SYS_NT = (3 << 3) | 1


def build_communication(*, rank, world, tokens, hidden, experts, route_k, offsets,
                        mode, stage_rows=64, chunk_rows=512,
                        dispatch_workers=DISPATCH_WORKERS, variant="d268_readyreset_c512_m64",
                        ready_reset_each_dispatch=True):
    queues = 4
    if variant != 'd268_readyreset_c512_m64' or (chunk_rows, stage_rows) != (512, 64):
        raise ValueError('The side-conversation default requires C512/M64')
    metadata_parts, source_ht = 1, True
    auto_commit, commit_each, scale_first = True, True, True
    ready_release, self_dev_ht = True, False
    pair_scale_first, pair_same_queue = True, False
    parallel_ready, sticky_terminals = True, True
    sticky_rank, sticky_ready = True, True
    terminal_pause, rank_pause = 2, 0
    thread_copy = True
    defer_terminals, parallel_terminals = True, True
    local_completion = terminal_completion = True
    parallel_poll, uniform_state = True, variant != 'd76_counter_epoch'
    ready_order = fx.AtomicOrdering.Release if ready_release else fx.AtomicOrdering.AcqRel
    single_ready_fence = True
    chunk_metadata = chunk_payload = False
    vector_metadata = False
    assert tokens % (queues * chunk_rows) == 0
    if dispatch_workers not in (128, 192):
        raise ValueError("The default fused roles support 128 or 192 dispatch WG")
    if world != 4 or mode not in ("vmem", "sdma_uc48"):
        raise ValueError("The fused experiment supports EP4 VMEM or uc48 SDMA")
    if hidden % 512 or route_k != 8 or tokens % 128:
        raise ValueError("Dispatch requires aligned H512/T128 and routed topk8")
    chunk_rows = min(chunk_rows, tokens)
    chunks = (tokens + chunk_rows - 1) // chunk_rows
    peer_partition = variant == "d51_peer_vector4"
    stage_rows = 256 if peer_partition else stage_rows
    metadata_parts = 4 if peer_partition else metadata_parts
    aggregate_four = False
    remote_metadata = True
    vmem_scales = variant == "d50_vmem_scales_vector4"
    tasks = (tokens + stage_rows - 1) // stage_rows * metadata_parts
    payload_bytes, scale_bytes = hidden // 2, hidden // 32
    sdma_fields = (("payload", payload_bytes),) if vmem_scales else (
        (("scales", scale_bytes), ("payload", payload_bytes)) if scale_first else (
        ("payload", payload_bytes), ("scales", scale_bytes)))
    epr = experts + 1
    peers = world - 1

    @flyc.jit
    def retire(arena: fx.Int64, counters: fx.Pointer, state: fx.Pointer,
               slot: fx.Constexpr[int], count: fx.Constexpr[int],
               wait_peers: fx.Constexpr[bool]):
        comm.waitcnt_stores()
        fx.gpu.barrier()
        if fx.thread_idx.x == 0:
            ptr_type = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
            counter = fx.inttoptr(ptr_type, buf_base_i64(state) + slot * 8)
            old = fx.Int64(fx.atomic_add(
                counter, fx.Int64(1), ordering=fx.AtomicOrdering.AcqRel,
                syncscope=fx.rocdl.SyncScope.AgentOneAs))
            if old % count == count - 1:
                epoch = old // count + fx.Int64(1)
                store(view(counters, fx.Int64), 0, epoch, fx.Int64)
                window = cco.Window(arena)
                for peer in range_constexpr(world):
                    remote = fx.Int64(window.lsa_ptr(fx.Int32(peer), offsets["flags"]))
                    comm.store_i64_global_system(remote + rank * 8, epoch)
                comm.waitcnt_stores()
                if const_expr(wait_peers):
                    local = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["flags"]))
                    for peer in range_constexpr(world):
                        comm.spin_until_ge_i64(local + peer * 8, epoch)
                comm.fence_system_acquire()

    @flyc.jit
    def wait_terminals(dev_comm: fx.Int64, phase: fx.Int64):
        # Only wave0 calls this helper. Every Q4 slot still reaches the real
        # phase*peers count, which follows all payload/scales COPY packets.
        lane = fx.thread_idx.x % 32
        sdma = cco.DevComm(dev_comm).sdma()
        if const_expr(parallel_terminals):
            if const_expr(sticky_terminals):
                terminal_address = fx.Int64(0)
                if lane < queues:
                    terminal_address = fx.Int64(sdma.signal_slot(rank, lane))
                completed = fx.Int32(0)
                while completed != (1 << queues) - 1:
                    observed = fx.Int64(0)
                    # A queue's observed real monotonic terminal is retained;
                    # the remaining queues still require their actual signals.
                    if (lane < queues) & ((completed & (fx.Int32(1) << lane)) == 0):
                        observed = comm.load_i64_acquire(terminal_address)
                    complete_now = fx.Int32(fx.rocdl.ballot(
                        fx.Int32.ir_type, (lane < queues) & (observed >= phase * peers)))
                    completed = completed | complete_now
                    if const_expr(terminal_pause):
                        if completed != (1 << queues) - 1:
                            # ISA 5.2: one unit is approximately 64 clocks.
                            # Never sleep after observing the real target.
                            fx.rocdl.s_sleep(terminal_pause)
            else:
                completed = fx.Int32(0)
                while completed != (1 << queues) - 1:
                    observed = fx.Int64(0)
                    if lane < queues:
                        slot = fx.Int64(sdma.signal_slot(rank, lane))
                        observed = comm.load_i64_acquire(slot)
                    completed = fx.Int32(fx.rocdl.ballot(
                        fx.Int32.ir_type, (lane < queues) & (observed >= phase * peers)))
        else:
            if lane == 0:
                for queue in range_constexpr(queues):
                    slot = fx.Int64(sdma.signal_slot(rank, fx.Int32(queue)))
                    comm.spin_until_ge_i64(slot, phase * peers)

    @flyc.jit
    def retire_sdma(arena: fx.Int64, counters: fx.Pointer, state: fx.Pointer,
                    epoch_lds: fx.Pointer, dev_comm: fx.Int64, phase: fx.Int64):
        comm.waitcnt_stores()
        fx.gpu.barrier()
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32

        def fetch_old():
            counter = fx.inttoptr(
                fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                buf_base_i64(state) + 8)
            return fx.Int64(fx.atomic_add(
                counter, fx.Int64(1), ordering=fx.AtomicOrdering.AcqRel,
                syncscope=fx.rocdl.SyncScope.AgentOneAs))

        def complete(old):
            # Only the final retired peer WG publishes. All of its Q4 terminal
            # signals have already completed. Keep every rank/source-lifetime
            # dependency and the original all-rank flag array ABI.
            if old % peers == peers - 1:
                if const_expr(defer_terminals):
                    # All peer WGs have committed and retired metadata.
                    # The final publisher now observes every queue's real
                    # terminal count before publishing any rank flag.
                    wait_terminals(dev_comm, phase)
                    comm.fence_system_acquire()
                epoch = old // peers + fx.Int64(1)
                if lane == 0:
                    store(view(counters, fx.Int64), 0, epoch, fx.Int64)
                window = cco.Window(arena)
                if lane < world:
                    remote = fx.Int64(window.lsa_ptr(lane, offsets["flags"]))
                    comm.store_i64_global_system(remote + rank * 8, epoch)
                comm.waitcnt_stores()
                local = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["flags"]))
                if const_expr(parallel_poll):
                    if const_expr(sticky_rank):
                        completed = fx.Int32(0)
                        while completed != (1 << world) - 1:
                            observed = fx.Int64(0)
                            if (lane < world) & ((completed & (fx.Int32(1) << lane)) == 0):
                                observed = fx.Int64(comm.load_i64_acquire(local + lane * 8))
                            # Keep only bits backed by actual acquired peer flags.
                            # No source can be reused before all flags are seen.
                            complete_now = fx.Int32(fx.rocdl.ballot(
                                fx.Int32.ir_type, (lane < world) & (observed >= epoch)))
                            completed = completed | complete_now
                            if const_expr(rank_pause):
                                if completed != (1 << world) - 1:
                                    fx.rocdl.s_sleep(rank_pause)
                    else:
                        completed = fx.Int32(0)
                        while completed != (1 << world) - 1:
                            observed = fx.Int64(0)
                            if lane < world:
                                observed = fx.Int64(comm.load_i64_acquire(local + lane * 8))
                            # FlyDSL 0.5 has no typed wave-all operation. CDNA5
                            # VOPC ballot observes all four peer publications in
                            # one uniform wave loop; no flag is skipped or preset.
                            completed = fx.Int32(fx.rocdl.ballot(
                                fx.Int32.ir_type, (lane < world) & (observed >= epoch)))
                else:
                    if lane == 0:
                        for peer in range_constexpr(world):
                            comm.spin_until_ge_i64(local + peer * 8, epoch)
                comm.fence_system_acquire()

        if const_expr(uniform_state):
            if wave == 0:
                old = fx.Int64(0)
                if lane == 0:
                    old = fetch_old()
                # Reuse the shared helper's two readfirstlane operations;
                # preserve all 64 bits of the monotonic retirement counter.
                old = fx.Int64(comm.wave_uniform_i64(old))
                complete(old)
        else:
            if tid == 0:
                epoch_lds[1] = fetch_old()
            fx.gpu.barrier()
            if wave == 0:
                complete(fx.Int64(epoch_lds[1]))

    @flyc.jit
    def vmem_role(q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer,
                  weights: fx.Pointer, arena: fx.Int64, counters: fx.Pointer,
                  state: fx.Pointer, worker: fx.Int32):
        tid = fx.thread_idx.x
        lane = tid % 32
        peer = worker % world
        window = cco.Window(arena)
        qb = view(q, fx.Int32, unit_elems=4, unit_stride=1)
        sb = view(scales, fx.Int32)
        ib, wb = view(ids), view(weights, fx.Float32)
        recv_q = fx.Int64(window.lsa_ptr(peer, offsets["payload"]))
        recv_s = fx.Int64(window.lsa_ptr(peer, offsets["scales"]))
        recv_i = view(fx.Int64(window.lsa_ptr(peer, offsets["ids"])))
        recv_w = view(fx.Int64(window.lsa_ptr(peer, offsets["weights"])), fx.Float32)
        for group in range(worker // world, (tokens + 3) // 4,
                           dispatch_workers // world):
            row = group * 4 + tid // 32
            if row < tokens:
                destination = rank * tokens + row
                gid = fx.Int32(-1)
                if lane < route_k:
                    gid = fx.Int32(load(ib, row * (route_k + 1) + lane))
                owned = (gid >= 0) & (gid // epr == peer) & (gid % epr < experts)
                # FlyDSL 0.5 lacks a typed wave-any operation. Ballot preserves
                # the original lane-metadata peer-hit reduction.
                hit = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, owned))
                if lane < route_k:
                    store(recv_i, destination * route_k + lane,
                          owned.select(gid, -1), cache_modifier=SYS_NT)
                    weight = fx.Float32(0.0)
                    if owned:
                        weight = load(wb, row * (route_k + 1) + lane, fx.Float32)
                    store(recv_w, destination * route_k + lane, weight,
                          fx.Float32, cache_modifier=SYS_NT)
                if hit != 0:
                    dstq = view(recv_q, fx.Int32, unit_elems=4, unit_stride=1)
                    for part in range_constexpr((payload_bytes + 511) // 512):
                        col = part * 128 + lane * 4
                        if col < payload_bytes // 4:
                            values = load(qb, row * (payload_bytes // 4) + col,
                                          fx.Int32, 4)
                            store(dstq, destination * (payload_bytes // 4) + col,
                                  values, fx.Int32, 4, cache_modifier=SYS_NT)
                    dsts = view(recv_s + fx.Int64(destination) * scale_bytes)
                    for part in range_constexpr((scale_bytes // 4 + 31) // 32):
                        col = part * 32 + lane
                        if col < scale_bytes // 4:
                            value = load(sb, row * (scale_bytes // 4) + col)
                            store(dsts, col, value, cache_modifier=SYS_NT)
        # Only the last retired producer waits across ranks, so an unlaunched
        # producer cannot be starved by a grid-wide spin barrier.
        retire(arena, counters, state, 0, dispatch_workers, True)

    @flyc.jit
    def sdma_role(ids: fx.Pointer, weights: fx.Pointer, arena: fx.Int64,
                  counters: fx.Pointer, ready: fx.Pointer, dev_comm: fx.Int64,
                  sdma_epoch: fx.Pointer, state: fx.Pointer, worker: fx.Int32,
                  epoch_lds: fx.Pointer):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        window = cco.Window(arena)
        # The preceding quant/fixture clears every current ready chunk.
        # No producer or communication WG may reset these counters here.
        metadata_epoch = fx.Int64(1)
        if const_expr(not ready_reset_each_dispatch):
            metadata_epoch = fx.Int64(load(view(counters, fx.Int64), 0, fx.Int64)) + fx.Int64(1)
        ready_base = buf_base_i64(ready)
        if worker < peers:
            # SDMA completion phases remain independent, monotonic and
            # never reset. Each of the three peer WGs allocates one unit;
            # their old values form one replay phase before any can retire.
            if tid == 0:
                counter = fx.inttoptr(
                    fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                    buf_base_i64(sdma_epoch))
                epoch_lds[0] = fx.Int64(fx.atomic_add(
                    counter, fx.Int64(1), ordering=fx.AtomicOrdering.AcqRel,
                    syncscope=fx.rocdl.SyncScope.AgentOneAs)) // peers + fx.Int64(1)
            fx.gpu.barrier()
            phase = fx.Int64(epoch_lds[0])
            peer = (worker < rank).select(worker, worker + 1)
            sdma = cco.DevComm(dev_comm).sdma()
            source_base = fx.Int64(window.lsa_ptr(fx.Int32(rank), 0))
            remote_base = fx.Int64(window.lsa_ptr(peer, 0))
            lo, hi = tokens * wave // queues, tokens * (wave + 1) // queues
            position = fx.Int64(rank * tokens + lo)

            if const_expr(aggregate_four):
                for chunk in range(lo // chunk_rows, hi // chunk_rows):
                    producers = chunk_rows // stage_rows * metadata_parts
                    if lane == 0:
                        comm.spin_until_ge_i64(ready_base + fx.Int64(chunk) * 8,
                                              metadata_epoch * fx.Int64(producers))
                    comm.fence_agent_acquire()
            # Cached pointers avoid repeated Window address calculations. COPY
            # packets remain on the original Q4 queues and keep full row spans.
            # Two active lanes target the same (peer, Q4 queue). MORI's
            # documented THREAD grouping reserves two COPY packets and one
            # terminal ATOMIC, then rings one doorbell after both writers have
            # published. The signal remains one increment per peer/queue.
            # Every pair preserves the full payload/scale spans and addresses.
            if lane < 2:
                scale_lane = 0 if const_expr(pair_scale_first) else 1
                row_bytes = (lane == scale_lane).select(scale_bytes, payload_bytes)
                field_offset = (lane == scale_lane).select(
                    fx.Int64(offsets["scales"]), fx.Int64(offsets["payload"]))
                offset = field_offset + position * fx.Int64(row_bytes)
                sdma.put_ptr(peer, remote_base + offset, source_base + offset,
                             fx.Int64(hi - lo) * fx.Int64(row_bytes), wave,
                             coop=cco.CoopScope.THREAD, local_signal=True,
                             remote_signal=False, aggregate=False,
                             signal_per_copy=False, same_queue=pair_same_queue)
            if const_expr(not aggregate_four):
                if const_expr(not commit_each):
                    if lane == 0:
                        sdma.commit(peer, wave)
                producers = chunk_rows // stage_rows * metadata_parts
                if const_expr(parallel_ready):
                    # The Q4 span contains independently produced
                    # chunks. Observe both real counters with acquire loads;
                    # no ready flag is synthesized or omitted.
                    span_chunks = tokens // queues // chunk_rows
                    assert 0 < span_chunks <= 32
                    completed = fx.Int32(0)
                    while completed != (1 << span_chunks) - 1:
                        observed = fx.Int64(0)
                        if (lane < span_chunks) & (
                            ((completed & (fx.Int32(1) << lane)) == 0)
                            if sticky_ready else True
                        ):
                            chunk = lo // chunk_rows + lane
                            observed = comm.load_i64_acquire(
                                ready_base + fx.Int64(chunk) * 8)
                        complete_now = fx.Int32(fx.rocdl.ballot(
                            fx.Int32.ir_type, (lane < span_chunks)
                            & (observed >= metadata_epoch * fx.Int64(producers))))
                        completed = completed | complete_now if sticky_ready else complete_now
                    for _ in range_constexpr(1 if single_ready_fence else span_chunks):
                        comm.fence_agent_acquire()
                else:
                    for chunk in range(lo // chunk_rows, hi // chunk_rows):
                        if lane == 0:
                            comm.spin_until_ge_i64(ready_base + fx.Int64(chunk) * 8,
                                                  metadata_epoch * fx.Int64(producers))
                        if const_expr(not single_ready_fence):
                            comm.fence_agent_acquire()
                    if const_expr(single_ready_fence):
                        # No metadata consumption occurs between counter polls.
                        # One acquire after all real counters precedes retirement
                        # and the unchanged full-rank source-lifetime rendezvous.
                        comm.fence_agent_acquire()
            if const_expr(not remote_metadata):
                for field in ("ids", "weights"):
                    offset = fx.Int64(offsets[field]) + position * route_k * 4
                    sdma.put_ptr(peer, remote_base + offset, source_base + offset,
                                 fx.Int64(hi - lo) * route_k * 4, wave,
                                 coop=cco.CoopScope.WARP,
                                 local_signal=field == "weights", remote_signal=False,
                                 aggregate=True)
                if lane == 0:
                    sdma.commit(peer, wave)
            if const_expr(not defer_terminals):
                if wave == 0:
                    wait_terminals(dev_comm, phase)
                comm.fence_system_acquire()
            # A terminal ATOMIC follows all COPY packets on each queue.
            # The no-quiet variants retain a full rank rendezvous: every
            # receiver has observed its terminal signals before any rank
            # may overwrite source data in the next replay. Local signals
            # use one terminal count per submitted metadata chunk and peer.
            retire_sdma(arena, counters, state, epoch_lds, dev_comm, phase)
        else:
            ib, wb = view(ids), view(weights, fx.Float32)
            dst_i = view(fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["ids"])))
            dst_w = view(fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["weights"])),
                         fx.Float32)
            for task in range(worker - peers, tasks, dispatch_workers - peers):
                first = task // metadata_parts * stage_rows
                part = task % metadata_parts
                count = fx.min(stage_rows, fx.Int32(tokens - first))
                src_i = view(ids, fx.Int32, unit_elems=4, unit_stride=1)
                src_w = view(weights, fx.Float32, unit_elems=4, unit_stride=1)
                start = tid if peer_partition else tid + part * THREADS
                stride = THREADS if peer_partition else THREADS * metadata_parts
                for index in range(start, count * (route_k // 4), stride):
                    row = first + index // (route_k // 4)
                    slot = index % (route_k // 4) * 4
                    origin = row * (route_k + 1) + slot
                    destination = (rank * tokens + row) * route_k + slot
                    gid = load(src_i, origin, fx.Int32, 4, cache_modifier=2 if source_ht else 0)
                    weight = load(src_w, origin, fx.Float32, 4, cache_modifier=2 if source_ht else 0)
                    for target in range_constexpr(1 if peer_partition else world):
                        destination_rank = part if peer_partition else fx.Int32(target)
                        out_i = view(fx.Int64(window.lsa_ptr(destination_rank, offsets["ids"])),
                                     fx.Int32, unit_elems=4, unit_stride=1)
                        out_w = view(fx.Int64(window.lsa_ptr(destination_rank, offsets["weights"])),
                                     fx.Float32, unit_elems=4, unit_stride=1)
                        store(out_i, destination, gid, fx.Int32, 4,
                              # Only local metadata uses DEV; remote stores remain SYS.
                              cache_modifier=18 if self_dev_ht and target == rank else SYS_NT)
                        store(out_w, destination, weight, fx.Float32, 4,
                              # Only local metadata uses DEV; remote stores remain SYS.
                              cache_modifier=18 if self_dev_ht and target == rank else SYS_NT)
                if const_expr(vmem_scales):
                    # The fixture has published the origin scale slots. COPY
                    # remains SDMA for payload; these stores join metadata-ready
                    # before any terminal rank/source-lifetime rendezvous.
                    source_s = view(fx.Int64(window.lsa_ptr(
                        fx.Int32(rank), offsets["scales"])),
                        fx.Int32, unit_elems=4, unit_stride=1)
                    for index in range(tid + part * THREADS, count * (scale_bytes // 16),
                                       THREADS * metadata_parts):
                        row = first + index // (scale_bytes // 16)
                        column = index % (scale_bytes // 16) * 4
                        position = (rank * tokens + row) * (scale_bytes // 4) + column
                        value = load(source_s, position, fx.Int32, 4)
                        for target in range_constexpr(world):
                            if const_expr(target != rank):
                                remote_s = view(fx.Int64(window.lsa_ptr(
                                    fx.Int32(target), offsets["scales"])),
                                    fx.Int32, unit_elems=4, unit_stride=1)
                                store(remote_s, position, value, fx.Int32, 4,
                                      cache_modifier=SYS_NT)

                comm.waitcnt_stores()
                fx.gpu.barrier()
                if tid == 0:
                    ptr_type = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
                    counter = fx.inttoptr(ptr_type, ready_base + fx.Int64(first // chunk_rows) * 8)
                    fx.atomic_add(counter, fx.Int64(1), ordering=ready_order,
                                  syncscope=fx.rocdl.SyncScope.AgentOneAs)

    return vmem_role, sdma_role, chunks


def build_origin_publication(*, tokens, hidden):
    """Untimed fixture setup for uc48's SYS-visible quant output ABI."""
    threads = 256
    payload_words, scale_words = tokens * hidden // 8, tokens * hidden // 128

    @flyc.kernel(name="uniq_fused_fixture_origin_sys_publication",
                 known_block_size=(threads, 1, 1))
    def kernel(q: fx.Pointer, scales: fx.Pointer):
        first = (fx.block_idx.x * threads + fx.thread_idx.x) * 4
        for pointer, words in ((q, payload_words), (scales, scale_words)):
            if first < words:
                buffer = view(pointer, fx.Int32, unit_elems=4, unit_stride=1)
                value = load(buffer, first, fx.Int32, 4)
                store(buffer, first, value, fx.Int32, 4, cache_modifier=SYS_NT)
        comm.waitcnt_stores()

    @flyc.jit
    def launch(q: fx.Pointer, scales: fx.Pointer, stream: fx.Stream):
        kernel(q, scales).launch(
            grid=((payload_words + threads * 4 - 1) // (threads * 4),),
            block=(threads,), stream=stream)

    return launch
