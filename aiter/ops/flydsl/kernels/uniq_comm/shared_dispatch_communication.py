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


def build_queue_probe(*, world, queues):
    @flyc.kernel(name="uniq_sdma_queue_probe", known_block_size=(32, 1, 1))
    def kernel(dev_comm: fx.Int64, result: fx.Pointer):
        tid = fx.thread_idx.x
        if tid < world * queues:
            address = (
                cco.DevComm(dev_comm).sdma().signal_slot(tid // queues, tid % queues)
            )
            output = view(result, fx.Int64)
            fx.rocdl.s_wait_loadcnt(0)
            output[tid] = fx.Int64(address)

    @flyc.jit
    def run(dev_comm: fx.Int64, result: fx.Pointer, stream: fx.Stream):
        kernel(dev_comm, result).launch(grid=(1,), block=(32,), stream=stream)

    return run


from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)

THREADS = 128
SYS_NT = (3 << 3) | 1


def build_communication(*, rank, world, tokens, hidden, experts, route_k, offsets, dispatch_workers=128, metadata_workers=None, prepacked_dispatch=False,
                        token_capacity=None, local_tokens=None, runtime_extent=False, metadata_only=False):
    if (
        (world, hidden, experts, route_k)
        not in ((4, 7168, 64, 8), (4, 5120, 96, 6))
        or tokens < 4096
        or not 0 <= rank < world
    ):
        raise ValueError("Unsupported EP4 unique-communication dispatch profile")
    if local_tokens is not None and local_tokens != tokens:
        raise ValueError("Dispatch token counts are runtime launch arguments, not factory configuration")
    physical_tokens = tokens if token_capacity is None else token_capacity
    live_tokens = tokens
    if not 0 <= live_tokens <= tokens <= physical_tokens:
        raise ValueError("Dispatch execution exceeds its fixed peer-plane capacity")
    fixed_queue_protocol = token_capacity is not None
    # Native MXFP8 uses two ready payload/scales COPY fields; all metadata
    # is produced by the original SYS VMEM writers, including the local rank.
    assert not prepacked_dispatch or hidden == 5120 and 8192 < tokens < 16384
    metadata_vmem = prepacked_dispatch
    generic_tokens = hidden == 5120 and 4096 <= tokens <= 32768 and tokens not in (4096, 6144, 8192, 16384)
    metadata_sdma = False if metadata_only or metadata_vmem else (prepacked_dispatch or generic_tokens and hidden == 5120 and (tokens >= 7680 or 4864 <= tokens < 6144))
    stage_rows = (256 if tokens >= 8192 else 128) if metadata_sdma else (128 if hidden == 7168 and generic_tokens and 8192 < tokens < 16384 else 64)
    stage_rows = 64 if metadata_vmem else stage_rows
    chunk_rows = 512
    assert dispatch_workers > world - 1
    metadata_workers = dispatch_workers if metadata_workers is None else metadata_workers
    assert metadata_workers >= dispatch_workers
    assert metadata_workers > world - 1
    variant = "d268_readyreset_c512_m64"
    # Keep the allocated Q4 bank and use its first two queues at small T.
    queues = 4 if prepacked_dispatch else (2 if tokens in (4096, 6144) else 4)
    metadata_parts, source_ht = 1, True
    scale_first = True
    ready_release, self_dev_ht = True, generic_tokens and not metadata_sdma
    pair_scale_first, pair_same_queue = not (generic_tokens and not metadata_sdma), False
    terminal_pause = 0 if generic_tokens and tokens >= 4864 else 2
    _parallel_poll, _uniform_state = True, variant != "d76_counter_epoch"
    ready_order = (
        fx.AtomicOrdering.Release if ready_release else fx.AtomicOrdering.AcqRel
    )
    chunks = (live_tokens + chunk_rows - 1) // chunk_rows
    terminal_queues = 4 if fixed_queue_protocol else queues
    peer_partition = variant == "d51_peer_vector4"
    stage_rows = 256 if peer_partition else stage_rows
    metadata_parts = 4 if peer_partition else metadata_parts
    vmem_scales = variant == "d50_vmem_scales_vector4"
    tasks = (live_tokens + stage_rows - 1) // stage_rows * metadata_parts
    payload_bytes, scale_bytes = hidden // 2, hidden // 32
    metadata_vector = 4 if route_k % 4 == 0 else 2
    _sdma_fields = (
        (("payload", payload_bytes),)
        if vmem_scales
        else (
            (("scales", scale_bytes), ("payload", payload_bytes))
            if scale_first
            else (("payload", payload_bytes), ("scales", scale_bytes))
        )
    )
    peers = world - 1

    @flyc.jit
    def await_metadata(ready_base: fx.Int64, first_chunk: fx.Int32, span: fx.Int32, execution_tokens: fx.Int32):
        lane = fx.thread_idx.x % 32
        target = fx.Int32(0)
        if span > 0:
            target = fx.Int32(fx.Uint32(0xFFFFFFFF) >> (fx.Uint32(32) - fx.Uint32(span)))
        completed = fx.Int32(0)
        while completed != target:
            observed = fx.Int64(0)
            chunk = first_chunk + lane
            if (lane < span) & ((completed & (fx.Int32(1) << lane)) == 0):
                observed = comm.load_i64_acquire(ready_base + fx.Int64(chunk) * 8)
            if const_expr(not runtime_extent and live_tokens % chunk_rows == 0):
                producers = fx.Int32(chunk_rows // stage_rows * metadata_parts)
            else:
                # The final C512 chunk has ceil(live_rows/M64) producers;
                # waiting for eight would hang when the token tail is shorter.
                live_rows = fx.min(
                    fx.Int32(chunk_rows), (execution_tokens if const_expr(runtime_extent) else fx.Int32(live_tokens)) - chunk * chunk_rows
                )
                producers = (live_rows + stage_rows - 1) // stage_rows * metadata_parts
            complete_now = fx.Int32(
                fx.rocdl.ballot(
                    fx.Int32.ir_type, (lane < span) & (observed >= fx.Int64(producers))
                )
            )
            completed = completed | complete_now

    @flyc.jit
    def wait_terminals(dev_comm: fx.Int64, phase: fx.Int64):
        # Only wave0 calls this helper. Every Q4 slot still reaches the real
        # phase*peers count, which follows all payload/scales COPY packets.
        lane = fx.thread_idx.x % 32
        sdma = cco.DevComm(dev_comm).sdma()
        terminal_address = fx.Int64(0)
        if lane < terminal_queues:
            terminal_address = fx.Int64(sdma.signal_slot(rank, lane))
        completed = fx.Int32(0)
        while completed != (1 << terminal_queues) - 1:
            observed = fx.Int64(0)
            # A queue's observed real monotonic terminal is retained;
            # the remaining queues still require their actual signals.
            if (lane < terminal_queues) & ((completed & (fx.Int32(1) << lane)) == 0):
                observed = comm.load_i64_acquire(terminal_address)
            complete_now = fx.Int32(
                fx.rocdl.ballot(
                    fx.Int32.ir_type, (lane < terminal_queues) & (observed >= phase * peers)
                )
            )
            completed = completed | complete_now
            if completed != (1 << terminal_queues) - 1:
                # ISA 5.2: one unit is approximately 64 clocks.
                # Never sleep after observing the real target.
                fx.rocdl.s_sleep(terminal_pause)

    @flyc.jit
    def retire_sdma(
        arena: fx.Int64,
        counters: fx.Pointer,
        state: fx.Pointer,
        epoch_lds: fx.Pointer,
        dev_comm: fx.Int64,
        phase: fx.Int64,
    ):
        comm.waitcnt_stores()
        fx.gpu.barrier()
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32

        def fetch_old():
            counter = fx.inttoptr(
                fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                buf_base_i64(state) + 8,
            )
            return fx.Int64(
                fx.atomic_add(
                    counter,
                    fx.Int64(1),
                    ordering=fx.AtomicOrdering.AcqRel,
                    syncscope=fx.rocdl.SyncScope.AgentOneAs,
                )
            )

        def complete(old):
            # Only the final retired peer WG publishes. All of its Q4 terminal
            # signals have already completed. Keep every rank/source-lifetime
            # dependency and the original all-rank flag array ABI.
            if old % peers == peers - 1:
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
                completed = fx.Int32(0)
                while completed != (1 << world) - 1:
                    observed = fx.Int64(0)
                    if (lane < world) & ((completed & (fx.Int32(1) << lane)) == 0):
                        observed = fx.Int64(comm.load_i64_acquire(local + lane * 8))
                    # Keep only bits backed by actual acquired peer flags.
                    # No source can be reused before all flags are seen.
                    complete_now = fx.Int32(
                        fx.rocdl.ballot(
                            fx.Int32.ir_type, (lane < world) & (observed >= epoch)
                        )
                    )
                    completed = completed | complete_now
                comm.fence_system_acquire()

        if wave == 0:
            old = fx.Int64(0)
            if lane == 0:
                old = fetch_old()
            # Reuse the shared helper's two readfirstlane operations;
            # preserve all 64 bits of the monotonic retirement counter.
            old = fx.Int64(comm.wave_uniform_i64(old))
            complete(old)

    @flyc.jit
    def sdma_role(
        ids: fx.Pointer,
        weights: fx.Pointer,
        arena: fx.Int64,
        counters: fx.Pointer,
        ready: fx.Pointer,
        dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer,
        state: fx.Pointer,
        worker: fx.Int32,
        epoch_lds: fx.Pointer,
        execution_tokens: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        live = execution_tokens if const_expr(runtime_extent) else fx.Int32(live_tokens)
        live_chunks = (live + chunk_rows - 1) // chunk_rows
        live_tasks = (live + stage_rows - 1) // stage_rows * metadata_parts
        window = cco.Window(arena)
        # The preceding quant/fixture clears every current ready chunk.
        # No producer or communication WG may reset these counters here.
        ready_base = buf_base_i64(ready)
        if not const_expr(metadata_only) and worker < peers:
            # SDMA completion phases remain independent, monotonic and
            # never reset. Each of the three peer WGs allocates one unit;
            # their old values form one replay phase before any can retire.
            if tid == 0:
                counter = fx.inttoptr(
                    fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                    buf_base_i64(sdma_epoch),
                )
                epoch_lds[0] = fx.Int64(
                    fx.atomic_add(
                        counter,
                        fx.Int64(1),
                        ordering=fx.AtomicOrdering.AcqRel,
                        syncscope=fx.rocdl.SyncScope.AgentOneAs,
                    )
                ) // peers + fx.Int64(1)
            fx.gpu.barrier()
            phase = fx.Int64(epoch_lds[0])
            peer = (worker < rank).select(worker, worker + 1)
            sdma = cco.DevComm(dev_comm).sdma()
            source_base = fx.Int64(window.lsa_ptr(fx.Int32(rank), 0))
            remote_base = fx.Int64(window.lsa_ptr(peer, 0))
            # Only active queue waves submit COPY packets or poll metadata.
            # All four waves still join retire_sdma and its WG barrier.
            if wave < terminal_queues if terminal_queues < THREADS // 32 else True:
                lo, hi = fx.Int32(0), fx.Int32(0)
                if wave < queues:
                    if const_expr(prepacked_dispatch):
                        # Quant completed every source field. Disjoint balanced
                        # row spans cover the exact live range, including one tail.
                        lo = (live * wave // queues // 32) * 32
                        hi = (wave == queues - 1).select(
                            fx.Int32(live),
                            fx.Int32((live * (wave + 1) // queues // 32) * 32),
                        )
                    elif const_expr(not runtime_extent and live_tokens % (queues * chunk_rows) == 0):
                        lo, hi = live * wave // queues, live * (wave + 1) // queues
                    else:
                        # Queue boundaries follow complete ready chunks, including
                        # exactly one truncated final chunk; COPY ranges remain disjoint.
                        if const_expr(generic_tokens and ((hidden == 5120 and 7680 <= tokens < 8192) or (hidden == 7168 and 8192 < tokens < 16384))):
                            lo = (live * wave // queues // 64) * 64
                            hi = (wave == queues - 1).select(
                                fx.Int32(live),
                                fx.Int32((live * (wave + 1) // queues // 64) * 64),
                            )
                        else:
                            lo = live_chunks * wave // queues * chunk_rows
                            hi = fx.min(
                                fx.Int32(live), live_chunks * (wave + 1) // queues * chunk_rows
                            )
                position = fx.Int64(rank * physical_tokens + lo)
                live_span = hi - lo
                # MORI ccoSdmaPutThread skips zero-byte copies. A private,
                # pre-zeroed control word supplies a real terminal for empty
                # spans and unused Q4 slots; no payload or route is fabricated.
                control_offset = fx.Int64(offsets["sdma_ready"] + rank * 32) + fx.Int64(wave) * 8

                # Cached pointers avoid repeated Window address calculations. COPY
                # packets remain on the original Q4 queues and keep full row spans.
                # Two active lanes target the same (peer, Q4 queue). MORI's
                # documented THREAD grouping reserves two COPY packets and one
                # terminal ATOMIC, then rings one doorbell after both writers have
                # published. The signal remains one increment per peer/queue.
                # Every pair preserves the full payload/scale spans and addresses.
                if not const_expr(prepacked_dispatch) and lane < 2:
                    scale_lane = 0 if const_expr(pair_scale_first) else 1
                    row_bytes = (lane == scale_lane).select(scale_bytes, payload_bytes)
                    field_offset = (lane == scale_lane).select(
                        fx.Int64(offsets["scales"]), fx.Int64(offsets["payload"])
                    )
                    offset = (live_span > 0).select(
                        field_offset + position * fx.Int64(row_bytes), control_offset)
                    copy_bytes = (live_span > 0).select(
                        fx.Int64(live_span) * fx.Int64(row_bytes), fx.Int64(4))
                    sdma.put_ptr(
                        peer,
                        remote_base + offset,
                        source_base + offset,
                        copy_bytes,
                        wave,
                        coop=cco.CoopScope.THREAD,
                        local_signal=not metadata_sdma,
                        remote_signal=False,
                        aggregate=False,
                        signal_per_copy=False,
                        same_queue=True if metadata_sdma else pair_same_queue,
                    )
                if not const_expr(prepacked_dispatch):
                    if const_expr(not runtime_extent and (chunks + queues - 1) // queues <= 32):
                        span_chunks = (hi + chunk_rows - 1) // chunk_rows - lo // chunk_rows
                        await_metadata(ready_base, lo // chunk_rows, span_chunks, execution_tokens)
                    else:
                        # A ballot covers at most 32 chunks. Larger inputs keep Q4 and
                        # their terminal signal ABI while checking readiness in batches.
                        for first_chunk in range(
                            lo // chunk_rows, (hi + chunk_rows - 1) // chunk_rows, 32
                        ):
                            span_chunks = fx.min(
                                fx.Int32(32), (hi + chunk_rows - 1) // chunk_rows - first_chunk
                            )
                            await_metadata(ready_base, first_chunk, span_chunks, execution_tokens)
                    comm.fence_agent_acquire()
                if const_expr(prepacked_dispatch):
                    # Ready quant sources: two WARP COPY packets only.
                    # Scale carries the real queue terminal after payload.
                    offset = (live_span > 0).select(
                        fx.Int64(offsets["payload"]) + position * fx.Int64(payload_bytes), control_offset)
                    sdma.put_ptr(peer, remote_base + offset, source_base + offset,
                                 (live_span > 0).select(fx.Int64(live_span) * fx.Int64(payload_bytes), fx.Int64(4)), wave,
                                 coop=cco.CoopScope.WARP,
                                 local_signal=False, remote_signal=False,
                                 aggregate=False, signal_per_copy=False, same_queue=False)
                    offset = (live_span > 0).select(
                        fx.Int64(offsets["scales"]) + position * fx.Int64(scale_bytes), control_offset)
                    sdma.put_ptr(peer, remote_base + offset, source_base + offset,
                                 (live_span > 0).select(fx.Int64(live_span) * fx.Int64(scale_bytes), fx.Int64(4)), wave,
                                 coop=cco.CoopScope.WARP,
                                 local_signal=True, remote_signal=False,
                                 aggregate=False, signal_per_copy=False, same_queue=False)
                    # Remote metadata is published only after SYS stores
                    # and every producer wave finish; never reset ready here.
                    if const_expr(not runtime_extent and (chunks + queues - 1) // queues <= 32):
                        span_chunks = (hi + chunk_rows - 1) // chunk_rows - lo // chunk_rows
                        await_metadata(ready_base, lo // chunk_rows, span_chunks, execution_tokens)
                    else:
                        # A ballot covers at most 32 chunks. Larger inputs keep Q4 and
                        # their terminal signal ABI while checking readiness in batches.
                        for first_chunk in range(
                            lo // chunk_rows, (hi + chunk_rows - 1) // chunk_rows, 32
                        ):
                            span_chunks = fx.min(
                                fx.Int32(32), (hi + chunk_rows - 1) // chunk_rows - first_chunk
                            )
                            await_metadata(ready_base, first_chunk, span_chunks, execution_tokens)
                    comm.fence_agent_acquire()
                elif const_expr(metadata_sdma):
                    # Earlier payload/scales COPY groups are unsignalled.
                    # This same-queue group appends the only real terminal,
                    # following both metadata COPY packets and all prior data.
                    if lane < 2:
                        metadata_row_bytes = fx.Int64(route_k * 4)
                        metadata_field_offset = (lane == 0).select(
                            fx.Int64(offsets["ids"]), fx.Int64(offsets["weights"])
                        )
                        metadata_offset = (live_span > 0).select(
                            metadata_field_offset + position * metadata_row_bytes, control_offset)
                        sdma.put_ptr(
                            peer, remote_base + metadata_offset, source_base + metadata_offset,
                            (live_span > 0).select(fx.Int64(live_span) * metadata_row_bytes, fx.Int64(4)), wave,
                            coop=cco.CoopScope.THREAD,
                            local_signal=True, remote_signal=False,
                            aggregate=False, signal_per_copy=False,
                            same_queue=True,
                        )
                # A terminal ATOMIC follows all COPY packets on each queue.
                # The no-quiet variants retain a full rank rendezvous: every
                # receiver has observed its terminal signals before any rank
                # may overwrite source data in the next replay. Local signals
                # use one terminal count per submitted metadata chunk and peer.
            retire_sdma(arena, counters, state, epoch_lds, dev_comm, phase)
        else:
            _ib, _wb = view(ids), view(weights, fx.Float32)
            _dst_i = view(fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["ids"])))
            _dst_w = view(
                fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["weights"])), fx.Float32
            )
            for task in range(worker - peers, live_tasks, metadata_workers - peers):
                first = task // metadata_parts * stage_rows
                part = task % metadata_parts
                count = fx.min(stage_rows, fx.Int32(live - first))
                src_i = view(ids, fx.Int32, unit_elems=metadata_vector, unit_stride=1)
                src_w = view(weights, fx.Float32, unit_elems=metadata_vector, unit_stride=1)
                start = tid if peer_partition else tid + part * THREADS
                stride = THREADS if peer_partition else THREADS * metadata_parts
                for index in range(start, count * (route_k // metadata_vector), stride):
                    row = first + index // (route_k // metadata_vector)
                    slot = index % (route_k // metadata_vector) * metadata_vector
                    origin = row * (route_k + 1) + slot
                    destination = (rank * physical_tokens + row) * route_k + slot
                    gid = load(
                        src_i, origin, fx.Int32, metadata_vector, cache_modifier=2 if source_ht else 0
                    )
                    weight = load(
                        src_w,
                        origin,
                        fx.Float32,
                        metadata_vector,
                        cache_modifier=2 if source_ht else 0,
                    )
                    for target in range_constexpr(1 if metadata_sdma or peer_partition else world):
                        destination_rank = fx.Int32(rank) if const_expr(metadata_sdma) else (part if peer_partition else fx.Int32(target))
                        out_i = view(
                            fx.Int64(window.lsa_ptr(destination_rank, offsets["ids"])),
                            fx.Int32,
                            unit_elems=metadata_vector,
                            unit_stride=1,
                        )
                        out_w = view(
                            fx.Int64(
                                window.lsa_ptr(destination_rank, offsets["weights"])
                            ),
                            fx.Float32,
                            unit_elems=metadata_vector,
                            unit_stride=1,
                        )
                        store(
                            out_i,
                            destination,
                            gid,
                            fx.Int32,
                            metadata_vector,
                            # Only local metadata uses DEV; remote stores remain SYS.
                            cache_modifier=(
                                SYS_NT if metadata_sdma else (18 if self_dev_ht and target == rank else SYS_NT)
                            ),
                        )
                        store(
                            out_w,
                            destination,
                            weight,
                            fx.Float32,
                            metadata_vector,
                            # Only local metadata uses DEV; remote stores remain SYS.
                            cache_modifier=(
                                SYS_NT if metadata_sdma else (18 if self_dev_ht and target == rank else SYS_NT)
                            ),
                        )

                comm.waitcnt_stores()
                fx.gpu.barrier()
                if tid == 0:
                    ptr_type = fx.PointerType.get(
                        fx.Int64.ir_type, fx.AddressSpace.Global, 8
                    )
                    counter = fx.inttoptr(
                        ptr_type, ready_base + fx.Int64(first // chunk_rows) * 8
                    )
                    fx.atomic_add(
                        counter,
                        fx.Int64(1),
                        ordering=ready_order,
                        syncscope=fx.rocdl.SyncScope.AgentOneAs,
                    )

    return sdma_role, chunks
