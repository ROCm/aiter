# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Token-local FP32 reduction followed by a contiguous P2P TDM store."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
    buf_scalar_load,
    ptr_buf_tensor as view,
)


def build_tdm_reduce_scatter(*, rank, world, tokens, hidden, route_k,
                             partial_offset, tile_m=8):
    """A WG reduces M token rows into LDS and drains them to their origin.

    The preceding GEMM2 already applied routed weights in FP32 before writing
    BF16. This kernel only sums those weighted rows in FP32. All TDM stores
    retire at SYS scope before exit; a subsequent rank-rendezvous kernel
    publishes completion. Different WGs overlap their reduction and DMA.
    """
    if tile_m not in (2, 4, 8) or tokens % tile_m or hidden % 256:
        raise ValueError("TDM reduce requires M2/M4/M8 and aligned token rows")
    threads = tile_m * 32
    blocks = world * tokens // tile_m
    tile = (tile_m, hidden)

    @flyc.kernel(name=f"uniq_reduce_scatter_tdm_m{tile_m}",
                 known_block_size=(threads, 1, 1))
    def kernel(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
               counters: fx.Pointer):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        first_row = fx.block_idx.x * tile_m
        row = first_row + wave
        route_map = view(routes)
        source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1)
        mapped_rows = []
        for slot in range_constexpr(route_k):
            mapped_rows.append(fx.Int32(buf_scalar_load(route_map, row * route_k + slot)))
        storage = fx.SharedAllocator().allocate(fx.Array[fx.BFloat16, tile_m * hidden]).peek()
        lds_units = fx.make_view(storage.ptr, fx.make_layout((tile_m * hidden, 8), (1, 1)))
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        for part in range_constexpr(hidden // 256):
            col = part * 256 + lane * 8
            acc = fx.Vector.filled(8, 0.0, fx.Float32)
            for slot in range_constexpr(route_k):
                mapped = mapped_rows[slot]
                if mapped >= 0:
                    values = load(source, fx.Int64(mapped) * hidden + col, fx.BFloat16, 8)
                    acc = acc + values.to(fx.Float32)
            fragment = fx.make_rmem_tensor(8, fx.BFloat16)
            fragment.store(acc.to(fx.BFloat16))
            fx.copy(lds_copy, fragment, fx.slice(lds_units, (wave * hidden + col, None)))
        fx.gpu.barrier()
        window = cco.Window(arena)
        origin = first_row // tokens
        dst = fx.Int64(window.lsa_ptr(origin, partial_offset))
        dst = dst + fx.Int64(rank * tokens + first_row % tokens) * hidden * 2
        ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        global_tile = fx.make_view(fx.inttoptr(ptype, dst), fx.make_layout(tile, (hidden, 1)))
        box_layout = fx.make_layout(tile, (hidden, 1))
        lds_box = fx.make_view(storage.ptr,
                               fx.make_layout((tile, 1), ((hidden, 1), tile_m * hidden)))
        atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=(3 << 3) | 1),
            global_tile, box_layout, tile, num_warps=tile_m)
        block = fx.zipped_divide(coordinates, tile)[None, (0, None)]
        shared_part, global_part = fx.rocdl.cdna5.tdm_partition(
            atom, wave, fx.make_layout(tile_m, 1), lds_box, block)
        fx.copy(atom, shared_part[None, 0], global_part[None, 0])
        fx.rocdl.s_wait_tensorcnt(0)

    @flyc.jit
    def run(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
            counters: fx.Pointer, stream: fx.Stream):
        kernel(grouped, routes, arena, counters).launch(
            grid=(blocks,), block=(threads,), stream=stream)

    return run


def build_ring_reduce_scatter(*, rank, world, tokens, hidden, route_k,
                              partial_offset, tile_m=4, chunk_h=1024,
                              data_prefetch=False, late_tensor_wait=False):
    """Reduce the next H chunk while the previous chunk drains through TDM.

    Row-major partitioning gives one entire token row to each wave. Its LDS
    writes and TDM reads therefore never cross wave boundaries. DS completion
    orders each publication, and wait_tensorcnt(1) protects the two-buffer reuse
    after the earlier of the in-order stores has completed. The final drain
    precedes the separate rank rendezvous. No routed GEMM is changed here.

    The experimental late-wait mode keeps the next chunk's BF16 partials in
    registers until the LDS reuse fence. Its input reads and reduction can
    then execute before the old Tensor store completes.
    """
    if tile_m not in (2, 4, 8) or tokens % tile_m or hidden % chunk_h or chunk_h % 256:
        raise ValueError("ring reduce requires aligned M rows and H256 chunks")
    threads = tile_m * 32
    tile = (tile_m, chunk_h)
    pitch = tile_m * chunk_h

    name = f"uniq_reduce_scatter_ring_m{tile_m}h{chunk_h}"
    name += "_late" if late_tensor_wait else ""

    @flyc.kernel(name=name,
                 known_block_size=(threads, 1, 1))
    def kernel(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
               counters: fx.Pointer):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        first_row = fx.block_idx.x * tile_m
        row = first_row + wave
        route_map = view(routes)
        source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1)
        mapped_rows = []
        for slot in range_constexpr(route_k):
            mapped_rows.append(fx.Int32(buf_scalar_load(route_map, row * route_k + slot)))
        storage = fx.SharedAllocator().allocate(fx.Array[fx.BFloat16, pitch * 2]).peek()
        lds_units = fx.make_view(storage.ptr, fx.make_layout((pitch * 2, 8), (1, 1)))
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        window = cco.Window(arena)
        origin = first_row // tokens
        dst = fx.Int64(window.lsa_ptr(origin, partial_offset))
        dst = dst + fx.Int64(rank * tokens + first_row % tokens) * hidden * 2
        ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        global_rows = fx.make_view(fx.inttoptr(ptype, dst),
                                   fx.make_layout((tile_m, hidden), (hidden, 1)))
        lds_box = fx.make_view(storage.ptr,
                               fx.make_layout((tile, 2), ((chunk_h, 1), pitch)))
        atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=(3 << 3) | 1), global_rows,
            fx.make_layout(tile, (chunk_h, 1)), tile, num_warps=tile_m)
        block = fx.zipped_divide(coordinates, tile)[None, (0, None)]
        shared_part, global_part = fx.rocdl.cdna5.tdm_partition(
            atom, wave, fx.make_layout(tile_m, 1), lds_box, block)
        for chunk in range_constexpr(hidden // chunk_h):
            if const_expr(not late_tensor_wait):
                if chunk >= 2:
                    fx.rocdl.s_wait_tensorcnt(1)
            pending_results = []
            for part in range_constexpr(chunk_h // 256):
                within = part * 256 + lane * 8
                col = chunk * chunk_h + within
                acc = fx.Vector.filled(8, 0.0, fx.Float32)
                prefetched_values = []
                for slot in range_constexpr(route_k):
                    mapped = mapped_rows[slot]
                    values = fx.Vector.filled(8, 0.0, fx.BFloat16)
                    if mapped >= 0:
                        values = load(source, fx.Int64(mapped) * hidden + col, fx.BFloat16, 8)
                        if const_expr(not data_prefetch):
                            acc = acc + values.to(fx.Float32)
                    if const_expr(data_prefetch):
                        prefetched_values.append(values)
                if const_expr(data_prefetch):
                    for slot in range_constexpr(route_k):
                        acc = acc + prefetched_values[slot].to(fx.Float32)
                if const_expr(late_tensor_wait):
                    pending_results.append(acc.to(fx.BFloat16))
                else:
                    fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    fragment.store(acc.to(fx.BFloat16))
                    offset = (chunk % 2) * pitch + wave * chunk_h + within
                    fx.copy(lds_copy, fragment, fx.slice(lds_units, (offset, None)))
            if const_expr(late_tensor_wait):
                # The new chunk's VMEM reads and FP32 reduction do not touch
                # the old scatter's LDS slot. Only the overwrite needs this
                # in-order Tensor retirement (CDNA5 ISA section 10.11.1).
                if chunk >= 2:
                    fx.rocdl.s_wait_tensorcnt(1)
                for part in range_constexpr(chunk_h // 256):
                    within = part * 256 + lane * 8
                    fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    fragment.store(pending_results[part])
                    offset = (chunk % 2) * pitch + wave * chunk_h + within
                    fx.copy(lds_copy, fragment, fx.slice(lds_units, (offset, None)))
            fx.rocdl.s_wait_dscnt(0)
            fx.copy(atom, shared_part[None, chunk % 2], global_part[None, chunk])
        fx.rocdl.s_wait_tensorcnt(0)

    @flyc.jit
    def run(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
            counters: fx.Pointer, stream: fx.Stream):
        kernel(grouped, routes, arena, counters).launch(
            grid=(world * tokens // tile_m,), block=(threads,), stream=stream)

    return run
