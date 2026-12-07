# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unique token/peer dispatch using contiguous, independently ready SDMA chunks."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64, buf_copy_load as load, buf_copy_store as store,
    ptr_buf_tensor as view,
)


def build_sdma_dispatch(*, rank, world, tokens, hidden, experts, route_k,
                        offsets, chunk_rows=1024, queues=4, threads=256,
                        copy_payload=True, stage_rows=16, boundary_ready=False, dense_chunks=False, warp_comm=False, stage_prefetch=0, payload_published=False, scales_published=False, metadata_vector=1, paired_signal_phases=False, ready_reset_each_dispatch=False):
    """Pack metadata once, then send each live token chunk once per peer.

    The receive ABI remains [origin, token], with contiguous payload/scales
    and the first route_k metadata columns. A COPY may cover unused rows inside
    a live chunk; receive routing still ignores them. Empty chunks do not send
    payload. No token is duplicated for two experts on the same peer.

    WG0 owns the queue bank, while every other WG owns a small staging tile.
    Several staging tiles feed one COPY chunk. SYS stores and a WG barrier
    precede each monotonic ready publication. WG0 never
    requires producers to spin at a cross-WG barrier. Metadata/scales use one
    whole-origin COPY per queue after the last staging chunk becomes ready.

    Quiet protects outgoing source reads. One ordered remote signal per peer
    queue covers all incoming COPYs. The incoming waits replace dispatch_ready
    and advance its counter, also protecting the preceding layer's partial
    reads before this layer may overwrite partials. A shared SDMA epoch is used
    by dispatch and scatter; it must advance for every operation on the bank.
    """
    if (world != 4 or not 0 <= rank < world or queues not in (1, 2, 4, 8)
            or tokens < queues or hidden % 512 or experts <= 0
            or not 0 < route_k <= 32 or threads not in (128, 256, 512)
            or chunk_rows <= 0 or stage_rows <= 0):
        raise ValueError("SDMA dispatch requires EP4, aligned H512 and valid chunk/queue sizes")
    chunk_rows = min(chunk_rows, tokens)
    stage_rows = min(stage_rows, tokens)
    if chunk_rows < tokens and chunk_rows % stage_rows:
        raise ValueError("COPY chunks must align to staging tiles")
    if warp_comm and (queues != 4 or not dense_chunks or not (boundary_ready or ready_reset_each_dispatch)):
        raise ValueError("Peer-wave dispatch requires Q4, dense chunks and a boundary or ready reset")
    if ready_reset_each_dispatch and paired_signal_phases:
        raise ValueError("Ready reset requires independent SDMA completion phases")
    if payload_published and (copy_payload or not warp_comm):
        raise ValueError('Published origin ABI requires no payload staging and peer roles')
    if scales_published and not payload_published:
        raise ValueError('Published scales require a published SYS origin')
    if metadata_vector not in (1, 4, 8) or route_k % metadata_vector:
        raise ValueError("Metadata vectors must evenly divide the routed columns")
    if metadata_vector > 1 and not dense_chunks:
        raise ValueError("Vector metadata currently requires dense peer chunks")
    comm_blocks = world - 1 if warp_comm else 1
    chunks = (tokens + chunk_rows - 1) // chunk_rows
    tasks = (tokens + stage_rows - 1) // stage_rows
    waves = threads // 32
    payload_bytes, scale_bytes = hidden // 2, hidden // 32
    payload_words, scale_words = payload_bytes // 4, scale_bytes // 4
    epr = experts + 1
    sys_nt = (3 << 3) | 1

    @fx.struct
    class Storage:
        masks: fx.Array[fx.Int32, waves]
        epoch: fx.Array[fx.Int64, 1]

    name = f"uniq_dispatch_sdma_q{queues}c{chunk_rows}p{int(copy_payload)}t{threads}m{stage_rows}_origin{int(payload_published)}_s{int(scales_published)}"

    name += f"_meta_v{metadata_vector}"
    name += "_phasepair" if paired_signal_phases else ""
    name += "_readyreset" if ready_reset_each_dispatch else ""

    @flyc.kernel(name=name, known_block_size=(threads, 1, 1))
    def kernel(q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer,
               weights: fx.Pointer, arena: fx.Int64, counters: fx.Pointer,
               ready: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        storage = fx.SharedAllocator().allocate(Storage)
        masks = storage.masks.peek()
        epoch_lds = storage.epoch.peek()
        window = cco.Window(arena)
        if const_expr(ready_reset_each_dispatch):
            epoch = fx.Int64(0)
        else:
            epoch = fx.Int64(load(view(counters, fx.Int64), 0, fx.Int64)) + fx.Int64(1)
        local_ready = buf_base_i64(ready)
        if fx.block_idx.x < comm_blocks:
            if tid == 0:
                ptype = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
                if const_expr(paired_signal_phases):
                    # One dispatch and one scatter signal per queue per layer.
                    # Dispatch d publishes signal 2*d-1; scatter d publishes 2*d.
                    # The completed dispatch boundary and final combine advance
                    # their two local counters once each before the next layer.
                    phase = epoch * fx.Int64(2) - fx.Int64(1)
                else:
                    counter = fx.inttoptr(ptype, buf_base_i64(sdma_epoch))
                    phase = fx.Int64(fx.atomic_add(
                        counter, fx.Int64(1), ordering=fx.AtomicOrdering.AcqRel,
                        syncscope=fx.rocdl.SyncScope.AgentOneAs)) // fx.Int64(comm_blocks) + fx.Int64(1)
                epoch_lds.ptr[0] = phase
            fx.gpu.barrier()
            phase = fx.Int64(epoch_lds.ptr[0])
            if const_expr(warp_comm):
                # MORI ccoSdmaPutWarp in the pinned installation submits only
                # its wave leader and honors qid. Each peer has a separate WG;
                # each queue has one complete wave, avoiding THREAD divergence.
                peer = (fx.block_idx.x < rank).select(fx.block_idx.x, fx.block_idx.x + 1)
                if wave < queues:
                    sdma = cco.DevComm(dev_comm).sdma()
                    if const_expr(payload_published):
                        lo, hi = tokens * wave // queues, tokens * (wave + 1) // queues
                        position = fx.Int64(rank * tokens + lo)
                        offset = fx.Int64(offsets["payload"]) + position * payload_bytes
                        sdma.put(peer, window, offset, window, offset,
                                 fx.Int64(hi - lo) * payload_bytes, wave,
                                 coop=cco.CoopScope.WARP,
                                 local_signal=False, remote_signal=False)
                    if const_expr(scales_published):
                        lo, hi = tokens * wave // queues, tokens * (wave + 1) // queues
                        offset = fx.Int64(offsets["scales"]) + fx.Int64(rank * tokens + lo) * scale_bytes
                        sdma.put(peer, window, offset, window, offset,
                                 fx.Int64(hi - lo) * scale_bytes, wave,
                                 coop=cco.CoopScope.WARP,
                                 local_signal=False, remote_signal=False)
                    for chunk in range(chunks):
                        first = chunk * chunk_rows
                        last = fx.min(first + chunk_rows, fx.Int32(tokens))
                        producers = (last - first + stage_rows - 1) // stage_rows
                        threshold = fx.Int64(producers) if const_expr(ready_reset_each_dispatch) else epoch * fx.Int64(producers)
                        if lane == 0:
                            comm.spin_until_ge_i64(local_ready + fx.Int64(chunk) * 8,
                                                  threshold)
                        comm.fence_agent_acquire()
                        if const_expr(not payload_published):
                            lo = first + (last - first) * wave // queues
                            hi = first + (last - first) * (wave + 1) // queues
                            position = fx.Int64(rank * tokens + lo)
                            source = fx.Int64(offsets["payload"]) + position * payload_bytes
                            sdma.put(peer, window, source, window, source,
                                     fx.Int64(hi - lo) * payload_bytes, wave,
                                     coop=cco.CoopScope.WARP,
                                     local_signal=False, remote_signal=False)
                    lo, hi = tokens * wave // queues, tokens * (wave + 1) // queues
                    position = fx.Int64(rank * tokens + lo)
                    for field, row_bytes in (("scales", scale_bytes),
                                             ("ids", route_k * 4), ("weights", route_k * 4)):
                        if const_expr(not scales_published or field != "scales"):
                            offset = fx.Int64(offsets[field]) + position * row_bytes
                            sdma.put(peer, window, offset, window, offset,
                                     fx.Int64(hi - lo) * row_bytes, wave,
                                     coop=cco.CoopScope.WARP,
                                     local_signal=False, remote_signal=field == "weights")
                    if lane == 0:
                        sdma.quiet_queue(peer, wave)
                        sdma.wait_signal(peer, wave, phase)
                    comm.fence_system_acquire()
            else:
                if (wave < world) & (wave != rank):
                    sdma = cco.DevComm(dev_comm).sdma()
                    for chunk in range(chunks):
                        first = chunk * chunk_rows
                        last = fx.min(first + chunk_rows, fx.Int32(tokens))
                        address = local_ready + fx.Int64(chunk) * 8
                        producers = (last - first + stage_rows - 1) // stage_rows
                        threshold = fx.Int64(producers) if const_expr(ready_reset_each_dispatch) else epoch * fx.Int64(producers)
                        if lane == 0:
                            comm.spin_until_ge_i64(address, threshold)
                            comm.fence_agent_acquire()
                        if const_expr(dense_chunks):
                            # One contiguous COPY per token/peer stripe is still
                            # deduplicated. Unowned rows are ignored by receive
                            # routing; the already-required stage-ready counter
                            # makes every byte in the full chunk safe to send.
                            if lane < queues:
                                lo = first + (last - first) * lane // queues
                                hi = first + (last - first) * (lane + 1) // queues
                                if hi > lo:
                                    position = fx.Int64(rank * tokens + lo)
                                    source = fx.Int64(offsets["payload"]) + position * payload_bytes
                                    sdma.put(wave, window, source, window, source,
                                             fx.Int64(hi - lo) * payload_bytes, lane,
                                             coop=cco.CoopScope.THREAD,
                                             local_signal=False, remote_signal=False)
                        else:
                            status = fx.Int64(0)
                            for producer in range(first // stage_rows,
                                                  (last + stage_rows - 1) // stage_rows):
                                status = status | fx.Int64(load(
                                    view(ready, fx.Int64), chunks + producer, fx.Int64))
                            if (status & (fx.Int64(1) << wave)) != 0:
                                if lane < queues:
                                    lo = first + (last - first) * lane // queues
                                    hi = first + (last - first) * (lane + 1) // queues
                                    if hi > lo:
                                        position = fx.Int64(rank * tokens + lo)
                                        source = fx.Int64(offsets["payload"]) + position * payload_bytes
                                        sdma.put(wave, window, source, window, source,
                                                 fx.Int64(hi - lo) * payload_bytes, lane,
                                                 coop=cco.CoopScope.THREAD,
                                                 local_signal=False, remote_signal=False)
                    # Every producer has published before the last chunk is read.
                    # Batch small fields into full-origin stripes instead of
                    # creating three small packets for each payload chunk.
                    if lane < queues:
                        lo, hi = tokens * lane // queues, tokens * (lane + 1) // queues
                        position = fx.Int64(rank * tokens + lo)
                        scale_offset = fx.Int64(offsets["scales"]) + position * scale_bytes
                        sdma.put(wave, window, scale_offset, window, scale_offset,
                                 fx.Int64(hi - lo) * scale_bytes, lane,
                                 coop=cco.CoopScope.THREAD,
                                 local_signal=False, remote_signal=False)
                        ids_offset = fx.Int64(offsets["ids"]) + position * route_k * 4
                        sdma.put(wave, window, ids_offset, window, ids_offset,
                                 fx.Int64(hi - lo) * route_k * 4, lane,
                                 coop=cco.CoopScope.THREAD,
                                 local_signal=False, remote_signal=False)
                        weights_offset = fx.Int64(offsets["weights"]) + position * route_k * 4
                        sdma.put(wave, window, weights_offset, window, weights_offset,
                                 fx.Int64(hi - lo) * route_k * 4, lane,
                                 coop=cco.CoopScope.THREAD,
                                 local_signal=False, remote_signal=True)
                        sdma.quiet_queue(wave, lane)
                        sdma.wait_signal(wave, lane, phase)
                    comm.fence_system_acquire()
            fx.gpu.barrier()
            if const_expr(not boundary_ready and not ready_reset_each_dispatch):
                if tid == 0:
                    store(view(counters, fx.Int64), 0, epoch, fx.Int64)
                    comm.waitcnt_stores()
            # boundary_ready retains a separate rank rendezvous. That kernel
            # advances counters[0] once; this SDMA operation already covers all
            # incoming copies and must not advance the same counter again.
        else:
            task = fx.block_idx.x - comm_blocks
            first = task * stage_rows
            last = fx.min(first + stage_rows, fx.Int32(tokens))
            chunk = first // chunk_rows
            count = last - first
            local_ids = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["ids"]))
            local_weights = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["weights"]))
            local_first = rank * tokens + first
            ib, wb = view(ids), view(weights, fx.Float32)
            output_ids, output_weights = view(local_ids), view(local_weights, fx.Float32)
            hit_mask = fx.Int32(0)
            if const_expr(metadata_vector > 1):
                vector_ids = view(ids, fx.Int32, unit_elems=4, unit_stride=1)
                vector_weights = view(weights, fx.Float32,
                                      unit_elems=4, unit_stride=1)
                vector_out_ids = view(local_ids, fx.Int32,
                                      unit_elems=4, unit_stride=1)
                vector_out_weights = view(local_weights, fx.Float32,
                                          unit_elems=4, unit_stride=1)
                for unit in range(tid, count * route_k // metadata_vector, threads):
                    row = first + unit // (route_k // metadata_vector)
                    slot = unit % (route_k // metadata_vector) * metadata_vector
                    offset = row * (route_k + 1) + slot
                    destination = local_first * route_k + unit * metadata_vector
                    for part in range_constexpr(metadata_vector // 4):
                        gids = load(vector_ids, offset + part * 4, fx.Int32, 4)
                        values = load(vector_weights, offset + part * 4, fx.Float32, 4)
                        store(vector_out_ids, destination + part * 4, gids, fx.Int32, 4,
                              cache_modifier=sys_nt)
                        store(vector_out_weights, destination + part * 4, values, fx.Float32,
                              4, cache_modifier=sys_nt)
            else:
                for index in range(tid, count * route_k, threads):
                    row, slot = first + index // route_k, index % route_k
                    gid = fx.Int32(load(ib, row * (route_k + 1) + slot))
                    value = load(wb, row * (route_k + 1) + slot, fx.Float32)
                    destination = local_first * route_k + index
                    store(output_ids, destination, gid, cache_modifier=sys_nt)
                    store(output_weights, destination, value, fx.Float32, cache_modifier=sys_nt)
                    if const_expr(not dense_chunks) and (gid >= 0) & (gid < world * epr) & (gid % epr < experts):
                        hit_mask = hit_mask | (fx.Int32(1) << (gid // epr))
            if const_expr(not dense_chunks):
                for delta in range_constexpr(5):
                    hit_mask = hit_mask | hit_mask.shuffle_xor(1 << delta, 32)
                if lane == 0:
                    masks.ptr[wave] = hit_mask
            if const_expr(copy_payload):
                # Conservative staging path: quant outputs may be cached.
                # ISA 4.1 Scope/SYS stores acknowledge at system scope;
                # do not publish SDMA-ready using only ordinary cached stores.
                source_q = view(q, fx.Int32, unit_elems=4, unit_stride=1)
                source_s = view(scales, fx.Int32, unit_elems=4, unit_stride=1)
                local_q = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["payload"]))
                local_s = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["scales"]))
                output_q = view(local_q, fx.Int32, unit_elems=4, unit_stride=1)
                output_s = view(local_s, fx.Int32, unit_elems=4, unit_stride=1)
                if const_expr(stage_prefetch):
                    for batch in range_constexpr((stage_rows * payload_words // 4 +
                                                  threads * stage_prefetch - 1) // (threads * stage_prefetch)):
                        loaded = []
                        for part in range_constexpr(stage_prefetch):
                            unit = (batch * stage_prefetch + part) * threads + tid
                            value = fx.Vector.filled(4, 0, fx.Int32)
                            if unit < count * payload_words // 4:
                                value = load(source_q, first * payload_words + unit * 4,
                                             fx.Int32, 4, cache_modifier=22)
                            loaded.append(value)
                        # FlyDSL 0.5 exposes independent VMEM issue boundaries
                        # through ROCDL. Keep the local load batch in flight
                        # before SYS stores consume it and publish readiness.
                        fx.rocdl.sched_barrier(0)
                        for part in range_constexpr(stage_prefetch):
                            unit = (batch * stage_prefetch + part) * threads + tid
                            if unit < count * payload_words // 4:
                                store(output_q, local_first * payload_words + unit * 4,
                                      loaded[part], fx.Int32, 4, cache_modifier=sys_nt)
                else:
                    for unit in range(tid, count * payload_words // 4, threads):
                        word = unit * 4
                        values = load(source_q, first * payload_words + word, fx.Int32, 4)
                        store(output_q, local_first * payload_words + word, values,
                              fx.Int32, 4, cache_modifier=sys_nt)
                for unit in range(tid, count * scale_words // 4, threads):
                    word = unit * 4
                    values = load(source_s, first * scale_words + word, fx.Int32, 4)
                    store(output_s, local_first * scale_words + word, values,
                          fx.Int32, 4, cache_modifier=sys_nt)
            comm.waitcnt_stores()
            fx.gpu.barrier()
            if tid == 0:
                if const_expr(not dense_chunks):
                    combined = fx.Int32(0)
                    for index in range_constexpr(waves):
                        combined = combined | fx.Int32(masks.ptr[index])
                    store(view(ready, fx.Int64), chunks + task, fx.Int64(combined), fx.Int64,
                          cache_modifier=sys_nt)
                    comm.waitcnt_stores()
                ptype = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
                counter = fx.inttoptr(ptype, local_ready + fx.Int64(chunk) * 8)
                fx.atomic_add(counter, fx.Int64(1), ordering=fx.AtomicOrdering.AcqRel,
                              syncscope=fx.rocdl.SyncScope.AgentOneAs)

    @flyc.jit
    def run(q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer,
            weights: fx.Pointer, arena: fx.Int64, counters: fx.Pointer,
            ready: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer,
            stream: fx.Stream):
        kernel(q, scales, ids, weights, arena, counters, ready, dev_comm,
               sdma_epoch).launch(grid=(tasks + comm_blocks,), block=(threads,), stream=stream)

    return run



def build_completed_dispatch_boundary(*, rank, world, flag_offset):
    """Publish real flags after timed all-peer SDMA completion, without rewaiting."""
    @flyc.kernel(name="uniq_dispatch_sdma_completed_epoch", known_block_size=(32, 1, 1))
    def kernel(arena: fx.Int64, counters: fx.Pointer):
        tid = fx.thread_idx.x
        epochs = view(counters, fx.Int64)
        epoch = fx.Int64(load(epochs, 0, fx.Int64)) + fx.Int64(1)
        if tid == 0:
            store(epochs, 0, epoch, fx.Int64)
        if tid < world:
            remote = fx.Int64(cco.Window(arena).lsa_ptr(tid, flag_offset))
            comm.store_i64_global_system(remote + rank * 8, epoch)
        comm.waitcnt_stores()
        comm.fence_system_acquire()

    @flyc.jit
    def run(arena: fx.Int64, counters: fx.Pointer, stream: fx.Stream):
        kernel(arena, counters).launch(grid=(1,), block=(32,), stream=stream)

    return run
