# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sparse or buffer-predicated reduction before a token-contiguous TDM scatter."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load, ptr_buf_tensor as view,
)


def build_sparse_ring_reduce_scatter(*, rank, world, tokens, hidden, route_k,
                                     partial_offset, tile_m=8, chunk_h=1024,
                                     mask_oob_routes=False, source_rows=0,
                                     late_tensor_wait=False):
    """Walk a wave's live-slot ballot in original route order.

    The independent reference sums GEMM2's weighted BF16 values in FP32, in
    increasing slot order. The cttz walk preserves that order and therefore
    the exact BF16 partial. Empty rows perform no input loads. No routing or
    GEMM layout changes are needed, and all remote stores complete at SYS
    scope before the caller's existing rank rendezvous.

    The optional OOB mode independently prefetches all original slots through
    a bounded buffer. Invalid slots load zero beyond source_rows, and the FP32
    adds still follow original slot order. It uses no sparse loop or ballot.
    """
    if (tile_m not in (2, 4, 8) or tokens % tile_m or hidden % chunk_h
            or chunk_h % 256 or not 0 < route_k <= 32):
        raise ValueError("sparse ring requires aligned M rows, H256 and topk <= 32")
    if mask_oob_routes and (source_rows <= 0 or (source_rows + 1) * hidden * 2 > 0xFFFFFFFF):
        raise ValueError("OOB route masking requires a positive BF16 source extent below 4 GiB")
    threads, pitch = tile_m * 32, tile_m * chunk_h
    buffers = min(2, hidden // chunk_h)
    tile = (tile_m, chunk_h)
    name = (f"uniq_oob_reduce_scatter_m{tile_m}h{chunk_h}s{source_rows}" if mask_oob_routes else
            f"uniq_sparse_reduce_scatter_m{tile_m}h{chunk_h}")
    name += "_late" if late_tensor_wait else ""

    @flyc.kernel(name=name, known_block_size=(threads, 1, 1))
    def kernel(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
               counters: fx.Pointer):
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        first_row = fx.block_idx.x * tile_m
        row = first_row + wave
        mapped_lane = fx.Int32(-1)
        if lane < route_k:
            mapped_lane = fx.Int32(load(view(routes), row * route_k + lane))
        if const_expr(mask_oob_routes):
            mapped_rows = []
            for slot in range_constexpr(route_k):
                mapped = fx.gpu.shuffle_idx(mapped_lane, slot, 32)
                mapped_rows.append((mapped >= 0).select(mapped, fx.Int32(source_rows)))
            # CDNA5 ISA section 9.4.1: an out-of-range raw-buffer load returns
            # zero. Narrow V#.num_records to the real source allocation and
            # map invalid slots just beyond it; the factory also prevents
            # 32-bit byte-offset wrap. Padding in the allocation can remain NaN.
            source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1,
                          num_records_bytes=source_rows * hidden * 2)
        else:
            # FlyDSL 0.5 has no typed wave-any/ballot wrapper. The public ROCDL
            # ballot returns one wave-uniform mask for the live route lanes.
            live_mask = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, mapped_lane >= 0))
            live_count = fx.Int32(fx.ctpop(live_mask))
            source = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1)
        storage = fx.SharedAllocator().allocate(fx.Array[fx.BFloat16, pitch * buffers]).peek()
        data = fx.make_view(storage.ptr, fx.make_layout((pitch * buffers, 8), (1, 1)))
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        window = cco.Window(arena)
        origin = first_row // tokens
        dst = fx.Int64(window.lsa_ptr(origin, partial_offset))
        dst = dst + fx.Int64(rank * tokens + first_row % tokens) * hidden * 2
        ptype = fx.PointerType.get(fx.BFloat16.ir_type, fx.AddressSpace.Global, 16)
        global_rows = fx.make_view(fx.inttoptr(ptype, dst),
                                   fx.make_layout((tile_m, hidden), (hidden, 1)))
        box = fx.make_view(storage.ptr,
                           fx.make_layout((tile, buffers), ((chunk_h, 1), pitch)))
        atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=(3 << 3) | 1), global_rows,
            fx.make_layout(tile, (chunk_h, 1)), tile, num_warps=tile_m)
        block = fx.zipped_divide(coordinates, tile)[None, (0, None)]
        shared_part, global_part = fx.rocdl.cdna5.tdm_partition(
            atom, wave, fx.make_layout(tile_m, 1), box, block)
        for chunk in range_constexpr(hidden // chunk_h):
            if const_expr(not late_tensor_wait):
                if chunk >= 2:
                    fx.rocdl.s_wait_tensorcnt(1)
            pending_results = []
            for part in range_constexpr(chunk_h // 256):
                within = part * 256 + lane * 8
                col = chunk * chunk_h + within
                initial = fx.Vector.filled(8, 0.0, fx.Float32)
                result = initial
                if const_expr(mask_oob_routes):
                    prefetched = []
                    for slot in range_constexpr(route_k):
                        prefetched.append(load(source, fx.Int64(mapped_rows[slot]) * hidden + col,
                                               fx.BFloat16, 8))
                    # Keep FP32 summation in the reference's original slot
                    # order even though the source loads are independent.
                    for slot in range_constexpr(route_k):
                        result = result + prefetched[slot].to(fx.Float32)
                else:
                    for _, state in range(fx.Int32(0), live_count, fx.Int32(1),
                                          init=[live_mask, initial]):
                        rest, accumulator = state
                        slot = fx.Int32(fx.cttz(rest))
                        mapped = fx.gpu.shuffle_idx(mapped_lane, slot, 32)
                        values = load(source, fx.Int64(mapped) * hidden + col,
                                      fx.BFloat16, 8)
                        reduced = yield [rest & (rest - fx.Int32(1)),
                                         accumulator + values.to(fx.Float32)]
                    result = reduced[1]
                if const_expr(late_tensor_wait):
                    pending_results.append(result.to(fx.BFloat16))
                else:
                    fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    fragment.store(result.to(fx.BFloat16))
                    offset = chunk % buffers * pitch + wave * chunk_h + within
                    fx.copy(lds_copy, fragment, fx.slice(data, (offset, None)))
            if const_expr(late_tensor_wait):
                # Preserve the same slot-reuse fence, but allow independent
                # VMEM reads and reduction to overlap the previous TDM store.
                if chunk >= 2:
                    fx.rocdl.s_wait_tensorcnt(1)
                for part in range_constexpr(chunk_h // 256):
                    within = part * 256 + lane * 8
                    fragment = fx.make_rmem_tensor(8, fx.BFloat16)
                    fragment.store(pending_results[part])
                    offset = chunk % buffers * pitch + wave * chunk_h + within
                    fx.copy(lds_copy, fragment, fx.slice(data, (offset, None)))
            fx.rocdl.s_wait_dscnt(0)
            fx.copy(atom, shared_part[None, chunk % buffers], global_part[None, chunk])
        fx.rocdl.s_wait_tensorcnt(0)

    @flyc.jit
    def run(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
            counters: fx.Pointer, stream: fx.Stream):
        kernel(grouped, routes, arena, counters).launch(
            grid=(world * tokens // tile_m,), block=(threads,), stream=stream)

    return run
