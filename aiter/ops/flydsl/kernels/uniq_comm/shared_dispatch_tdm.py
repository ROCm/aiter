# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Exact runtime-bounded TDM dispatch inside the native shared kernel.

Payload and scales are copied as raw 32-bit words through private LDS. Original
metadata stores and the monotonic all-rank completion protocol are retained.
CDNA5 ISA 10.11.1 tracks tensor completion per issuing wave; EXEC is ignored.
Only the wave-uniform wave0 branch issues tensor operations, and every tile
is drained before LDS reuse or workgroup retirement.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store as store
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view
from .shared_dispatch_communication import build_communication


def build_tdm_communication(
    *, rank, world, tokens, hidden, experts, route_k, offsets,
    dispatch_workers, metadata_workers=None, prepacked_dispatch=False,
    token_capacity=None, local_tokens=None, runtime_extent=False,
):
    if (world, hidden, experts, route_k) != (4, 5120, 96, 6) or not runtime_extent:
        raise ValueError("The prepared TDM transport requires runtime H5120 EP4")
    if token_capacity is None or tokens > token_capacity or dispatch_workers != 64:
        raise ValueError("Use the frozen capacity and fixed D64/S192 pool")
    if local_tokens is not None and local_tokens != tokens:
        raise ValueError("Exact counts remain runtime inputs")
    metadata, chunks = build_communication(
        rank=rank, world=world, tokens=tokens, hidden=hidden, experts=experts,
        route_k=route_k, offsets=offsets, dispatch_workers=dispatch_workers,
        metadata_workers=dispatch_workers + world - 1,
        prepacked_dispatch=False, token_capacity=token_capacity,
        local_tokens=local_tokens, runtime_extent=True, metadata_only=True,
    )
    tile_rows = 64
    arrival_unit = 256 // dispatch_workers
    fields = (("payload", hidden // 2), ("scales", hidden // 32))
    peers = tuple(peer for peer in range(world) if peer != rank)

    @flyc.jit
    def run(
        ids: fx.Pointer, weights: fx.Pointer, arena: fx.Int64,
        counters: fx.Pointer, ready: fx.Pointer, dev_comm: fx.Int64,
        sdma_epoch: fx.Pointer, state: fx.Pointer, worker: fx.Int32,
        staging_lds: fx.Pointer, execution_tokens: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave = comm.wave_uniform_i32(tid // 32)
        lane = tid % 32
        metadata(ids, weights, arena, counters, ready, dev_comm,
                 sdma_epoch, state, worker + world - 1, staging_lds, execution_tokens)
        window = cco.Window(arena)
        # The native communication caller passes the task LDS base, not its
        # ticket_lds slot. metadata_only never uses that pointer for an epoch.
        # Communication clusters do not execute shared GEMMs, so their task
        # LDS is private staging. Reuse the existing sole SharedAllocator;
        # do not subtract an offset from the zero-based LDS address.
        data = fx.recast_iter(fx.Int32, staging_lds)
        if wave == 0:
            for field_index in range_constexpr(2):
                field, row_bytes = fields[field_index]
                row_words = row_bytes // 4
                tile = (tile_rows, row_words)
                tile_layout = fx.make_layout(tile, (row_words, 1))
                box = fx.make_view(data, fx.make_layout((tile, 1), ((row_words, 1), tile_rows * row_words)))
                pointer_type = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
                source_address = comm.wave_uniform_i64(
                    fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets[field])))
                source_plane = fx.make_view(
                    fx.inttoptr(pointer_type, source_address + fx.Int64(rank * token_capacity * row_bytes)),
                    fx.make_layout((execution_tokens, row_words), (row_words, 1)))
                atom_in, coordinates_in = fx.rocdl.cdna5.make_tiled_tdm_atom(
                    fx.rocdl.TensorLoad(cache_modifier=3), source_plane,
                    tile_layout, tile, num_warps=1)
                atoms_out, coordinates_out = [], []
                for peer_index in range_constexpr(world - 1):
                    address = comm.wave_uniform_i64(
                        fx.Int64(window.lsa_ptr(fx.Int32(peers[peer_index]), offsets[field])))
                    plane = fx.make_view(
                        fx.inttoptr(pointer_type, address + fx.Int64(rank * token_capacity * row_bytes)),
                        fx.make_layout((execution_tokens, row_words), (row_words, 1)))
                    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
                        fx.rocdl.TensorStore(cache_modifier=31), plane,
                        tile_layout, tile, num_warps=1)
                    atoms_out.append(atom)
                    coordinates_out.append(coordinates)
                for tile_index in range(worker, (execution_tokens + tile_rows - 1) // tile_rows,
                                        dispatch_workers):
                    source_s, source_g = fx.rocdl.cdna5.tdm_partition(
                        atom_in, fx.Int32(0), fx.make_layout(1, 1), box,
                        fx.zipped_divide(coordinates_in, tile)[None, (tile_index, None)])
                    fx.copy(atom_in, source_g[None, 0], source_s[None, 0])
                    fx.rocdl.s_wait_tensorcnt(0)
                    for peer_index in range_constexpr(world - 1):
                        destination_s, destination_g = fx.rocdl.cdna5.tdm_partition(
                            atoms_out[peer_index], fx.Int32(0), fx.make_layout(1, 1), box,
                            fx.zipped_divide(coordinates_out[peer_index], tile)[None, (tile_index, None)])
                        fx.copy(atoms_out[peer_index], destination_s[None, 0], destination_g[None, 0])
                    # All SYS stores from this issuing wave must finish before
                    # its LDS bytes are reused, including the final ragged tile.
                    fx.rocdl.s_wait_tensorcnt(0)
        # Metadata producers drain their stores too. The barrier collects all
        # waves before the single AcqRel retirement RMW, including empty ranks.
        comm.waitcnt_stores()
        comm.fence_system_release()
        fx.gpu.barrier()
        if wave == 0:
            old = fx.Int64(0)
            if lane == 0:
                counter = fx.inttoptr(
                    fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8),
                    buf_base_i64(state) + 8,
                )
                old = fx.Int64(fx.atomic_add(
                    counter, fx.Int64(arrival_unit),
                    ordering=fx.AtomicOrdering.AcqRel,
                    syncscope=fx.rocdl.SyncScope.AgentOneAs,
                ))
            old = fx.Int64(comm.wave_uniform_i64(old))
            # Every finite profile contributes exactly 256 units per replay.
            # This stays monotonic when the communication pool changes size.
            if old % 256 == 256 - arrival_unit:
                epoch = old // 256 + fx.Int64(1)
                comm.fence_system_acquire()
                if lane == 0:
                    store(view(counters, fx.Int64), 0, epoch, fx.Int64)
                if lane < world:
                    remote = fx.Int64(window.lsa_ptr(lane, offsets["flags"]))
                    comm.store_i64_global_system(remote + rank * 8, epoch)
                comm.waitcnt_stores()
                local = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["flags"]))
                completed = fx.Int32(0)
                while completed != (1 << world) - 1:
                    observed = fx.Int64(0)
                    if (lane < world) & ((completed & (fx.Int32(1) << lane)) == 0):
                        observed = comm.load_i64_acquire(local + lane * 8)
                    now = fx.Int32(fx.rocdl.ballot(
                        fx.Int32.ir_type, (lane < world) & (observed >= epoch)))
                    completed = completed | now
                comm.fence_system_acquire()

    return run, chunks
