# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FP32 reduction and chunk-ready contiguous SDMA scatter in one kernel."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64, buf_copy_load as load, buf_scalar_load, ptr_buf_tensor as view,
)


def build_queue_probe(*, world, queues):
    @flyc.kernel(name="uniq_sdma_queue_probe", known_block_size=(32, 1, 1))
    def kernel(dev_comm: fx.Int64, result: fx.Pointer):
        tid = fx.thread_idx.x
        if tid < world * queues:
            address = cco.DevComm(dev_comm).sdma().signal_slot(tid // queues, tid % queues)
            output = view(result, fx.Int64)
            fx.rocdl.s_wait_loadcnt(0)
            output[tid] = fx.Int64(address)

    @flyc.jit
    def run(dev_comm: fx.Int64, result: fx.Pointer, stream: fx.Stream):
        kernel(dev_comm, result).launch(grid=(1,), block=(32,), stream=stream)

    return run


def build_sdma_reduce_scatter(*, rank, world, tokens, hidden, route_k,
                              partial_offset, staging_offset, ready_offset,
                              queues=4, chunk_rows=1024, workers=512,
                              tile_m=8, chunk_h=1024, interleave_origins=False,
                              mask_oob_routes=False, source_rows=0,
                              alias_epoch_storage=False, paired_signal_phases=False):
    """WG0 owns the queues; persistent workers reduce into continuous S.

    One peer wave in WG0 submits disjoint queue stripes. Its COPYs start as
    soon as that peer's M chunk is ready, while other workgroups reduce later
    chunks. Each producer retires SYS-scoped TDM stores and joins a WG barrier
    before incrementing its chunk's monotonic ready counter. There is no
    producer-side cross-WG spin barrier. Quiet drains outgoing source reads;
    final remote signals cover incoming partials. The caller retains the rank
    rendezvous and combine-consumed boundary before reusing the arena.

    GEMM2 has already applied routed weights. This operation only sums the
    weighted BF16 rows in FP32, then rounds each rank's partial once to BF16.
    """
    if world != 4 or queues not in (1, 2, 4, 8):
        raise ValueError("SDMA scatter requires EP4 and 1/2/4/8 queues")
    if tile_m not in (4, 8) or tokens % tile_m or workers < world or workers % world:
        raise ValueError("SDMA reduction requires M4/M8 and resident producer capacity")
    if mask_oob_routes and (source_rows <= 0 or (source_rows + 1) * hidden * 2 > 0xFFFFFFFF):
        raise ValueError("OOB route masking requires a positive BF16 source extent below 4 GiB")
    chunk_rows = min(chunk_rows, tokens)
    chunk_h = min(chunk_h, hidden)
    if chunk_rows % tile_m or hidden % chunk_h or chunk_h % 256:
        raise ValueError("SDMA chunks must align to the reduction's M and H tiles")
    parts_per_group = 4 if chunk_h % 1024 == 0 else 2 if chunk_h % 512 == 0 else 1
    threads = tile_m * 32
    chunks = (tokens + chunk_rows - 1) // chunk_rows
    tasks = world * tokens // tile_m
    pitch = tile_m * chunk_h
    row_bytes = hidden * 2
    tile = (tile_m, chunk_h)

    @fx.struct
    class SeparateStorage:
        data: fx.Array[fx.BFloat16, pitch * 2]
        epoch: fx.Array[fx.Int64, 1]

    @fx.union
    class RoleStorage:
        data: fx.Array[fx.BFloat16, pitch * 2]
        epoch: fx.Array[fx.Int64, 1]

    # WG0 only uses epoch, while every producer WG only uses data. Aliasing
    # these mutually exclusive roles removes a separate LDS allocation without
    # changing ready-counter publication or queue completion semantics.
    storage_type = RoleStorage if alias_epoch_storage else SeparateStorage
    name = f"uniq_reduce_scatter_sdma_m{tile_m}q{queues}c{chunk_rows}w{workers}i{int(interleave_origins)}"
    name += f"_h{chunk_h}" if chunk_h != 1024 else ""
    name += f"_oob{source_rows}" if mask_oob_routes else ""
    name += "_alias" if alias_epoch_storage else ""
    name += "_liveslots4_batchloads"
    name += "_phasepair" if paired_signal_phases else ""

    @flyc.kernel(name=name,
                 known_block_size=(threads, 1, 1))
    def kernel(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
               counters: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        storage = fx.SharedAllocator().allocate(storage_type)
        # FlyDSL unions select member pointers. Peeking the whole union is
        # undefined; each selected Array member supports peek independently.
        data_storage = storage.data.peek()
        epoch_storage = storage.epoch.peek()
        data = data_storage.view(fx.make_layout((pitch * 2, 8), (1, 1)))
        epoch_lds = epoch_storage.view(fx.make_layout(1, 1))
        window = cco.Window(arena)
        local_ready = fx.Int64(window.lsa_ptr(fx.Int32(rank), ready_offset))
        epoch = load(view(counters, fx.Int64), 1, fx.Int64) + fx.Int64(1)
        ptype_i64 = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)

        if fx.block_idx.x == 0:
            if tid == 0:
                if const_expr(paired_signal_phases):
                    phase = epoch * fx.Int64(2)
                else:
                    counter = fx.inttoptr(ptype_i64, buf_base_i64(sdma_epoch))
                    phase = fx.Int64(fx.atomic_add(
                        counter, fx.Int64(1), ordering=fx.AtomicOrdering.AcqRel,
                        syncscope=fx.rocdl.SyncScope.AgentOneAs)) + fx.Int64(1)
                epoch_lds[0] = phase
            fx.gpu.barrier()
            phase = fx.Int64(epoch_lds[0])
            if (wave < world) & (wave != rank):
                sdma = cco.DevComm(dev_comm).sdma()
                for chunk in range(chunks):
                    first = chunk * chunk_rows
                    last = fx.min(first + chunk_rows, fx.Int32(tokens))
                    ready = local_ready + fx.Int64(wave * chunks + chunk) * 8
                    if lane == 0:
                        comm.spin_until_ge_i64(
                            ready, epoch * fx.Int64((last - first) // tile_m))
                        comm.fence_agent_acquire()
                    if lane < queues:
                        lo = first + (last - first) * lane // queues
                        hi = first + (last - first) * (lane + 1) // queues
                        source = fx.Int64(staging_offset) + fx.Int64(wave * tokens + lo) * row_bytes
                        destination = fx.Int64(partial_offset) + fx.Int64(rank * tokens + lo) * row_bytes
                        if chunk == chunks - 1:
                            sdma.put(wave, window, destination, window, source,
                                     fx.Int64(hi - lo) * row_bytes, lane,
                                     coop=cco.CoopScope.THREAD,
                                     local_signal=False, remote_signal=True)
                        else:
                            sdma.put(wave, window, destination, window, source,
                                     fx.Int64(hi - lo) * row_bytes, lane,
                                     coop=cco.CoopScope.THREAD,
                                     local_signal=False, remote_signal=False)
                if lane < queues:
                    sdma.quiet_queue(wave, lane)
                    sdma.wait_signal(wave, lane, phase)
                comm.fence_system_acquire()
        else:
            route_map = view(routes)
            source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1,
                          num_records_bytes=source_rows * hidden * 2 if mask_oob_routes else None)
            lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
            staging = fx.Int64(window.lsa_ptr(fx.Int32(rank), staging_offset))
            partial = fx.Int64(window.lsa_ptr(fx.Int32(rank), partial_offset))
            ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
            lds_box = data_storage.view(
                fx.make_layout((tile, 2), ((chunk_h, 1), pitch)))
            for task in range(fx.block_idx.x - 1, tasks, workers):
                # Interleaving makes each origin's first chunk ready in the
                # first producer sweep, rather than reducing entire origins
                # serially before the other peer queues can submit a COPY.
                if const_expr(interleave_origins):
                    first_row = task % world * tokens + task // world * tile_m
                else:
                    first_row = task * tile_m
                row = first_row + wave
                origin = first_row // tokens
                if const_expr(mask_oob_routes):
                    mapped_rows = []
                    for slot in range_constexpr(route_k):
                        mapped = fx.Int32(buf_scalar_load(route_map, row * route_k + slot))
                        mapped_rows.append((mapped >= 0).select(mapped, fx.Int32(source_rows)))
                else:
                    mapped_lane = fx.Int32(-1)
                    if lane < route_k:
                        mapped_lane = fx.Int32(load(route_map, row * route_k + lane))
                    # FlyDSL 0.5 has no typed wave ballot. Reuse the public
                    # ROCDL ballot from the validated original-slot sparse path.
                    # cttz visits slots in increasing order and skips empty rows.
                    live_mask = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, mapped_lane >= 0))
                    live_count = fx.Int32(fx.ctpop(live_mask))
                base = (origin == rank).select(partial, staging)
                dst = base + fx.Int64(first_row) * row_bytes
                global_rows = fx.make_view(fx.inttoptr(ptype, dst),
                                           fx.make_layout((tile_m, hidden), (hidden, 1)))
                atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorStore(cache_modifier=(3 << 3) | 1), global_rows,
                    fx.make_layout(tile, (chunk_h, 1)), tile, num_warps=tile_m)
                block = fx.zipped_divide(coordinates, tile)[None, (0, None)]
                shared_part, global_part = fx.rocdl.cdna5.tdm_partition(
                    atom, wave, fx.make_layout(tile_m, 1), lds_box, block)
                for h_chunk in range_constexpr(hidden // chunk_h):
                    if h_chunk >= 2:
                        fx.rocdl.s_wait_tensorcnt(1)
                    if const_expr(not mask_oob_routes):
                        for part_group in range_constexpr(chunk_h // (parts_per_group * 256)):
                            initials = []
                            for part in range_constexpr(parts_per_group):
                                initials.append(fx.Vector.filled(8, 0.0, fx.Float32))
                            for _, state in range(fx.Int32(0), live_count, fx.Int32(1),
                                                  init=[live_mask] + initials):
                                rest = state[0]
                                slot = fx.Int32(fx.cttz(rest))
                                mapped = fx.gpu.shuffle_idx(mapped_lane, slot, 32)
                                next_state = [rest & (rest - fx.Int32(1))]
                                loaded_parts = []
                                for part in range_constexpr(parts_per_group):
                                    within = (part_group * parts_per_group + part) * 256 + lane * 8
                                    col = h_chunk * chunk_h + within
                                    loaded_parts.append(load(
                                        source, fx.Int64(mapped) * hidden + col, fx.BFloat16, 8))
                                for part in range_constexpr(parts_per_group):
                                    next_state.append(state[part + 1] + loaded_parts[part].to(fx.Float32))
                                reduced = yield next_state
                            for part in range_constexpr(parts_per_group):
                                within = (part_group * parts_per_group + part) * 256 + lane * 8
                                fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                                fragment.store(reduced[part + 1].to(fx.BFloat16))
                                offset = (h_chunk % 2) * pitch + wave * chunk_h + within
                                fx.copy(lds_copy, fragment, fx.slice(data, (offset, None)))
                    else:
                        for part in range_constexpr(chunk_h // 256):
                            within = part * 256 + lane * 8
                            col = h_chunk * chunk_h + within
                            acc = fx.Vector.filled(8, 0.0, fx.Float32)
                            if const_expr(mask_oob_routes):
                                prefetched = []
                                for slot in range_constexpr(route_k):
                                    # CDNA5 ISA section 9.4.1: bounded buffer loads
                                    # return zero beyond V#.num_records. Invalid
                                    # routes therefore neither read NaN padding nor
                                    # add a divergent branch. Keep original slot
                                    # order when accumulating the weighted BF16 rows.
                                    prefetched.append(load(
                                        source, fx.Int64(mapped_rows[slot]) * hidden + col,
                                        fx.BFloat16, 8))
                                for slot in range_constexpr(route_k):
                                    acc = acc + prefetched[slot].to(fx.Float32)
                            fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                            fragment.store(acc.to(fx.BFloat16))
                            offset = (h_chunk % 2) * pitch + wave * chunk_h + within
                            fx.copy(lds_copy, fragment, fx.slice(data, (offset, None)))
                    fx.rocdl.s_wait_dscnt(0)
                    fx.copy(atom, shared_part[None, h_chunk % 2], global_part[None, h_chunk])
                fx.rocdl.s_wait_tensorcnt(0)
                fx.gpu.barrier()
                if tid == 0:
                    slot = origin * chunks + first_row % tokens // chunk_rows
                    pointer = fx.inttoptr(ptype_i64, local_ready + fx.Int64(slot) * 8)
                    fx.atomic_add(pointer, fx.Int64(1), ordering=fx.AtomicOrdering.AcqRel,
                                  syncscope=fx.rocdl.SyncScope.AgentOneAs)

    @flyc.jit
    def run(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
            counters: fx.Pointer, dev_comm: fx.Int64, sdma_epoch: fx.Pointer,
            stream: fx.Stream):
        kernel(grouped, routes, arena, counters, dev_comm, sdma_epoch).launch(
            grid=(workers + 1,), block=(threads,), stream=stream)

    return run
