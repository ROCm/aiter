# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unique token exchange, receive-side grouping and weighted reduce-scatter.

Only the last retired workgroup participates in each cross-rank rendezvous.
It cannot starve an unlaunched producer: its acq_rel counter observes completion
of every other workgroup. System-scoped stores retire before publication. The
combine rendezvous additionally protects arena reads against the next layer.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_mx_e8m0_scale,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load as load,
    buf_copy_store as store,
    buf_scalar_load,
    ptr_buf_tensor as view,
)
from aiter.utility.mx_types import MxDtypeInt


def build_kernels(*, rank, world, tokens, hidden, experts, route_k, capacity,
                  offsets, dispatch_threads=128, reduce_threads=128,
                  combine_threads=256, partial_bf16=False,
                  boundary_rendezvous=False, reduce_prefetch=False,
                  system_stores=False, partial_vector8=False, reduce_flat=False,
                  quant_threads=256, quant_tile_h=0, quant_unroll=False,
                  combine_workers=0, combine_prefetch=False,
                  combine_items=1, combine_local_finish=False,
                  dispatch_workers=0, dispatch_lane_metadata=False,
                  dispatch_flat=False, reduce_workers=0,
                  reduce_data_prefetch=False, sdma_completion_in_combine=False):
    """Build per-instance launchers; their cached handles belong to one device."""
    epr = experts + 1
    source_rows = tokens * world
    payload_bytes = hidden // 2
    scale_bytes = hidden // 32
    if quant_threads not in (128, 256, 512) or quant_tile_h % 256:
        raise ValueError("quant requires 128/256/512 threads and K256 tiles")
    if combine_items not in (1, 2, 4) or tokens * hidden % (8 * combine_items):
        raise ValueError("combine requires 1/2/4 aligned eight-element items")
    if combine_local_finish and not boundary_rendezvous:
        raise ValueError("local combine finish requires boundary rendezvous")
    if sdma_completion_in_combine and (not boundary_rendezvous or not partial_bf16):
        raise ValueError("SDMA completion requires BF16 partials and the next dispatch boundary")
    q_waves = quant_threads // 32
    q_tile_h = quant_tile_h or hidden
    q_h_tiles = (hidden + q_tile_h - 1) // q_tile_h
    partial_type = fx.BFloat16 if partial_bf16 else fx.Float32
    partial_bytes = 2 if partial_bf16 else 4
    # CDNA5 CPOL has TH[2:0] and SCOPE[4:3]. A raw 17 is DEV/NT, despite
    # communication_ops_utils.CACHE_SYSTEM's name. 25 explicitly requests
    # SYS/NT (ISA section 4.1.1); verify SCOPE_SYS in the generated ISA.
    store_cpol = (3 << 3) | 1 if system_stores else comm.CACHE_SYSTEM
    dispatch_blocks = ((tokens + dispatch_threads // 32 - 1)
                       // (dispatch_threads // 32)) * world
    if dispatch_workers:
        if dispatch_workers % world:
            raise ValueError("dispatch_workers must be divisible by world")
        dispatch_blocks = dispatch_workers
    reduce_blocks = reduce_workers or source_rows
    combine_blocks = combine_workers or (
        tokens * (hidden // 8) + combine_threads * combine_items - 1
    ) // (combine_threads * combine_items)

    @flyc.jit
    def retire_grid(arena, counters, phase: fx.Constexpr[int], grid: fx.Constexpr[int]):
        # SYS payload stores acknowledge at system scope (CDNA5 ISA §9.1).
        # The acq_rel chain hands completed workgroups' payload visibility to
        # the last workgroup before it publishes the epoch to every peer.
        comm.waitcnt_stores()
        fx.gpu.barrier()
        if const_expr(not boundary_rendezvous):
            if fx.thread_idx.x == 0:
                ptype = fx.PointerType.get(fx.Int64.ir_type, fx.AddressSpace.Global, 8)
                counter = fx.inttoptr(ptype, buf_base_i64(counters) + phase * 8)
                old = fx.Int64(fx.atomic_add(
                    counter, fx.Int64(1),
                    ordering=fx.AtomicOrdering.AcqRel,
                    syncscope=fx.rocdl.SyncScope.AgentOneAs,
                ))
                if old % fx.Int64(grid) == fx.Int64(grid - 1):
                    epoch = old // fx.Int64(grid) + fx.Int64(1)
                    window = cco.Window(arena)
                    for peer in range_constexpr(world):
                        remote = fx.Int64(window.lsa_ptr(fx.Int32(peer), offsets["flags"]))
                        comm.store_i64_global_system(remote + (phase * world + rank) * 8, epoch)
                    local = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["flags"]))
                    for peer in range_constexpr(world):
                        comm.spin_until_ge_i64(local + (phase * world + peer) * 8, epoch)
                    comm.fence_system_acquire()

    @flyc.kernel(name="uniq_rank_rendezvous", known_block_size=(32, 1, 1))
    def rendezvous_kernel(arena: fx.Int64, counters: fx.Pointer,
                          phase: fx.Constexpr[int]):
        # The preceding producer kernel has retired SYS stores before exit.
        # A single WG per rank avoids a globally contended atomic per token.
        if fx.thread_idx.x == 0:
            local_epoch = view(counters, fx.Int64)
            epoch = load(local_epoch, phase, fx.Int64) + fx.Int64(1)
            store(local_epoch, phase, epoch, fx.Int64)
            window = cco.Window(arena)
            for peer in range_constexpr(world):
                remote = fx.Int64(window.lsa_ptr(fx.Int32(peer), offsets["flags"]))
                comm.store_i64_global_system(remote + (phase * world + rank) * 8, epoch)
            local = fx.Int64(window.lsa_ptr(fx.Int32(rank), offsets["flags"]))
            for peer in range_constexpr(world):
                comm.spin_until_ge_i64(local + (phase * world + peer) * 8, epoch)
            comm.fence_system_acquire()

    @flyc.jit
    def dispatch_ready(arena: fx.Int64, counters: fx.Pointer, stream: fx.Stream):
        rendezvous_kernel(arena, counters, 0).launch(grid=(1,), block=(32,), stream=stream)

    @flyc.jit
    def scatter_ready(arena: fx.Int64, counters: fx.Pointer, stream: fx.Stream):
        rendezvous_kernel(arena, counters, 1).launch(grid=(1,), block=(32,), stream=stream)

    @flyc.kernel(name="uniq_origin_quant_fp4_tiled" if quant_tile_h else "uniq_origin_quant_fp4",
                 known_block_size=(quant_threads, 1, 1))
    def quant_kernel(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer):
        tid = fx.thread_idx.x
        row = fx.block_idx.x // q_h_tiles * q_waves + tid // 32
        h_base = fx.block_idx.x % q_h_tiles * q_tile_h
        lane = tid % 32
        xb = view(x, fx.BFloat16, unit_elems=8, unit_stride=1)
        qb = view(q, fx.Int32)
        sb = view(scales, fx.Uint8)
        if row < tokens:
            for chunk in (range_constexpr(q_tile_h // 256) if const_expr(quant_unroll)
                          else range(q_tile_h // 256)):
                col = h_base + chunk * 256 + lane * 8
                if col < hidden:
                    values = load(xb, row * hidden + col, fx.BFloat16, 8)
                    vals = values.to(fx.Float32)
                    amax = abs(vals[0])
                    for i in range_constexpr(1, 8):
                        amax = fx.maxnumf(amax, abs(vals[i]))
                    amax = fx.maxnumf(amax, amax.shuffle_xor(1, 32))
                    amax = fx.maxnumf(amax, amax.shuffle_xor(2, 32))
                    exponent = fx.Int32(emit_mx_e8m0_scale(amax, dtype=MxDtypeInt.FP4_E2M1))
                    forward = (exponent << 23).bitcast(fx.Float32)
                    word = fx.Int32(emit_cvt_scalef32_pk8_fp4_bf16(
                        values, forward, i32_ty=fx.Int32.ir_type))
                    store(qb, row * (payload_bytes // 4) + col // 8, word)
                    if lane % 4 == 0:
                        store(sb, row * scale_bytes + col // 32,
                              fx.Uint8(exponent), fx.Uint8)

    @flyc.jit
    def quant(x: fx.Pointer, q: fx.Pointer, scales: fx.Pointer, stream: fx.Stream):
        quant_kernel(x, q, scales).launch(grid=(((tokens + q_waves - 1) // q_waves) * q_h_tiles,),
                                         block=(quant_threads,), stream=stream)

    @flyc.kernel(name="uniq_dispatch_fp4", known_block_size=(dispatch_threads, 1, 1))
    def dispatch_kernel(q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer,
                        weights: fx.Pointer, arena: fx.Int64, counters: fx.Pointer):
        tid = fx.thread_idx.x
        peer = fx.block_idx.x % world
        lane = tid % 32
        ib = view(ids)
        wb = view(weights, fx.Float32)
        qb = view(q, fx.Int32, unit_elems=4, unit_stride=1)
        sb = view(scales, fx.Int32)
        window = cco.Window(arena)
        recv_q = fx.Int64(window.lsa_ptr(peer, offsets["payload"]))
        recv_s = fx.Int64(window.lsa_ptr(peer, offsets["scales"]))
        recv_i = view(fx.Int64(window.lsa_ptr(peer, offsets["ids"])))
        recv_w = view(fx.Int64(window.lsa_ptr(peer, offsets["weights"])), fx.Float32)
        for group in range(fx.block_idx.x // world,
                           (tokens + dispatch_threads // 32 - 1) // (dispatch_threads // 32),
                           dispatch_blocks // world):
            row = group * (dispatch_threads // 32) + tid // 32
            destination = rank * tokens + row
            if row < tokens:
                if const_expr(dispatch_lane_metadata):
                    gid = fx.Int32(-1)
                    if lane < route_k:
                        gid = fx.Int32(load(ib, row * (route_k + 1) + lane))
                    owned = (gid >= 0) & (gid // epr == peer) & (gid % epr < experts)
                    # FlyDSL 0.5 has no typed wave-any reduction; ballot
                    # shares the eight route lanes' peer-hit predicate.
                    hit = fx.Int32(fx.rocdl.ballot(fx.Int32.ir_type, owned))
                    if lane < route_k:
                        store(recv_i, destination * route_k + lane,
                              owned.select(gid, -1), cache_modifier=store_cpol)
                        weight = fx.Float32(0.0)
                        if owned:
                            weight = load(wb, row * (route_k + 1) + lane, fx.Float32)
                        store(recv_w, destination * route_k + lane, weight,
                              fx.Float32, cache_modifier=store_cpol)
                else:
                    hit = fx.Int32(0)
                    for slot in range_constexpr(route_k):
                        gid = fx.Int32(buf_scalar_load(ib, row * (route_k + 1) + slot))
                        hit = hit | (((gid >= 0) & (gid // epr == peer)
                                      & (gid % epr < experts)).select(1, 0))
                        if lane == slot:
                            store(recv_i, destination * route_k + slot, gid,
                                  cache_modifier=store_cpol)
                            weight = load(wb, row * (route_k + 1) + slot, fx.Float32)
                            store(recv_w, destination * route_k + slot, weight, fx.Float32,
                                  cache_modifier=store_cpol)
                if hit != 0:
                # A wave owns one row. The row bases stay wave-uniform, avoiding
                # a waterfall of peer buffer descriptors on every vector copy.
                    if const_expr(dispatch_flat):
                        srcq = qb
                        dstq = view(recv_q, fx.Int32, unit_elems=4, unit_stride=1)
                        source_base, destination_base = row * (payload_bytes // 4), destination * (payload_bytes // 4)
                    else:
                        srcq = view(buf_base_i64(q) + fx.Int64(row) * payload_bytes,
                                    fx.Int32, unit_elems=4, unit_stride=1)
                        dstq = view(recv_q + fx.Int64(destination) * payload_bytes,
                                    fx.Int32, unit_elems=4, unit_stride=1)
                        source_base, destination_base = fx.Int32(0), fx.Int32(0)
                    for part in range_constexpr((payload_bytes + 511) // 512):
                        col = part * 128 + lane * 4
                        if col < payload_bytes // 4:
                            value = load(srcq, source_base + col, fx.Int32, 4)
                            store(dstq, destination_base + col, value, fx.Int32, 4,
                                  cache_modifier=store_cpol)
                    dsts = view(recv_s + fx.Int64(destination) * scale_bytes)
                    for part in range_constexpr((scale_bytes // 4 + 31) // 32):
                        col = part * 32 + lane
                        if col < scale_bytes // 4:
                            value = load(sb, row * (scale_bytes // 4) + col)
                            store(dsts, col, value, cache_modifier=store_cpol)
        retire_grid(arena, counters, 0, dispatch_blocks)

    @flyc.jit
    def dispatch(q: fx.Pointer, scales: fx.Pointer, ids: fx.Pointer,
                 weights: fx.Pointer, arena: fx.Int64, counters: fx.Pointer,
                 stream: fx.Stream):
        dispatch_kernel(q, scales, ids, weights, arena, counters).launch(
            grid=(dispatch_blocks,), block=(dispatch_threads,), stream=stream)

    @flyc.kernel(name="uniq_receive_route_count", known_block_size=(256, 1, 1))
    def count_kernel(ids: fx.Pointer, counts: fx.Pointer):
        index = fx.block_idx.x * 256 + fx.thread_idx.x
        if index < source_rows * route_k:
            gid = fx.Int32(load(view(ids), index))
            if (gid >= 0) & (gid // epr == rank) & (gid % epr < experts):
                comm.atomic_add_agent_one_as(buf_base_i64(counts) + (gid % epr) * 4, 1)

    @flyc.jit
    def count(ids: fx.Pointer, counts: fx.Pointer, stream: fx.Stream):
        count_kernel(ids, counts).launch(grid=((source_rows * route_k + 255) // 256,),
                                        block=(256,), stream=stream)

    @flyc.kernel(name="uniq_receive_route_prefix", known_block_size=(64, 1, 1))
    def prefix_kernel(counts: fx.Pointer, starts: fx.Pointer, prefix: fx.Pointer):
        storage = fx.SharedAllocator().allocate(fx.Array[fx.Int32, experts]).peek()
        tid = fx.thread_idx.x
        if tid < experts:
            amount = fx.Int32(load(view(counts), tid))
            fx.ptr_store(((amount + 255) // 256) * 256, storage.ptr + tid)
        fx.gpu.barrier()
        if tid < experts:
            end = fx.Int32(0)
            for expert in range_constexpr(experts):
                value = storage.ptr[expert]
                end = end + (tid >= expert).select(value, 0)
            store(view(prefix), tid, end)
            store(view(starts), tid, end - storage.ptr[tid])

    @flyc.jit
    def prefix(counts: fx.Pointer, starts: fx.Pointer, ends: fx.Pointer, stream: fx.Stream):
        prefix_kernel(counts, starts, ends).launch(grid=(1,), block=(64,), stream=stream)

    @flyc.kernel(name="uniq_receive_route_assign", known_block_size=(256, 1, 1))
    def assign_kernel(ids: fx.Pointer, weights: fx.Pointer, starts: fx.Pointer,
                      cursors: fx.Pointer, routes: fx.Pointer, inverse: fx.Pointer,
                      row_weights: fx.Pointer):
        index = fx.block_idx.x * 256 + fx.thread_idx.x
        if index < source_rows * route_k:
            gid = fx.Int32(load(view(ids), index))
            output = fx.Int32(-1)
            if (gid >= 0) & (gid // epr == rank) & (gid % epr < experts):
                expert = gid % epr
                relative = fx.Int32(comm.atomic_add_agent_one_as(
                    buf_base_i64(cursors) + expert * 4, 1))
                output = fx.Int32(load(view(starts), expert)) + relative
                store(view(inverse), output, index // route_k)
                store(view(row_weights), output * 2, output)
                bits = load(view(weights, fx.Float32), index, fx.Float32).bitcast(fx.Int32)
                store(view(row_weights), output * 2 + 1, bits)
            store(view(routes), index, output)

    @flyc.jit
    def assign(ids: fx.Pointer, weights: fx.Pointer, starts: fx.Pointer,
               cursors: fx.Pointer, routes: fx.Pointer, inverse: fx.Pointer,
               row_weights: fx.Pointer, stream: fx.Stream):
        assign_kernel(ids, weights, starts, cursors, routes, inverse, row_weights).launch(
            grid=((source_rows * route_k + 255) // 256,), block=(256,), stream=stream)

    @flyc.kernel(name="uniq_weighted_reduce_scatter", known_block_size=(reduce_threads, 1, 1))
    def reduce_kernel(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
                      counters: fx.Pointer):
        tid = fx.thread_idx.x
        route_map = view(routes)
        grouped_buffer = view(grouped, fx.BFloat16, unit_elems=8, unit_stride=1)
        window = cco.Window(arena)
        # Persistent workers can issue the next token's reduction while older
        # SYS stores remain in flight. The final grid retirement drains them.
        for row in range(fx.block_idx.x, source_rows, reduce_blocks):
            origin = row // tokens
            token = row % tokens
            mapped_rows = []
            if const_expr(reduce_prefetch):
                for slot in range_constexpr(route_k):
                    mapped_rows.append(fx.Int32(buf_scalar_load(route_map, row * route_k + slot)))
            dst = fx.Int64(window.lsa_ptr(origin, offsets["partial"]))
            dst = dst + fx.Int64(rank * tokens + token) * hidden * partial_bytes
            partial = view(dst, partial_type,
                           unit_elems=8 if partial_bf16 and partial_vector8 else 4,
                           unit_stride=1)
            for part in range_constexpr((hidden + reduce_threads * 8 - 1) // (reduce_threads * 8)):
                col = part * reduce_threads * 8 + tid * 8
                if col < hidden:
                    acc = fx.Vector.filled(8, 0.0, fx.Float32)
                    prefetched_values = []
                    for slot in range_constexpr(route_k):
                        if const_expr(reduce_prefetch):
                            mapped = mapped_rows[slot]
                        else:
                            mapped = fx.Int32(buf_scalar_load(route_map, row * route_k + slot))
                        value = fx.Vector.filled(8, 0.0, fx.BFloat16)
                        if mapped >= 0:
                            if const_expr(reduce_flat):
                                # Widen before the byte offset can cross 2 GiB;
                                # the buffer instruction ultimately uses u32 voffset.
                                value = load(grouped_buffer, fx.Int64(mapped) * hidden + col,
                                             fx.BFloat16, 8)
                            else:
                                src = view(buf_base_i64(grouped) + fx.Int64(mapped) * hidden * 2,
                                           fx.BFloat16, unit_elems=8, unit_stride=1)
                                value = load(src, col, fx.BFloat16, 8)
                            if const_expr(not reduce_data_prefetch):
                                acc = acc + value.to(fx.Float32)
                        if const_expr(reduce_data_prefetch):
                            # Independent route loads precede the dependent
                            # addition chain. Empty routes remain exact zeros.
                            prefetched_values.append(value)
                    if const_expr(reduce_data_prefetch):
                        for slot in range_constexpr(route_k):
                            acc = acc + prefetched_values[slot].to(fx.Float32)
                    if const_expr(partial_bf16 and partial_vector8):
                        store(partial, col, acc.to(fx.BFloat16), fx.BFloat16, 8,
                              cache_modifier=store_cpol)
                    else:
                        for half in range_constexpr(2):
                            values = fx.Vector.from_elements([acc[half * 4 + i]
                                                              for i in range_constexpr(4)], fx.Float32)
                            if const_expr(partial_bf16):
                                values = values.to(fx.BFloat16)
                            store(partial, col + half * 4, values, partial_type, 4,
                                  cache_modifier=store_cpol)
        retire_grid(arena, counters, 1, reduce_blocks)

    @flyc.jit
    def reduce_scatter(grouped: fx.Pointer, routes: fx.Pointer, arena: fx.Int64,
                       counters: fx.Pointer, stream: fx.Stream):
        reduce_kernel(grouped, routes, arena, counters).launch(
            grid=(reduce_blocks,), block=(reduce_threads,), stream=stream)

    @flyc.kernel(name="uniq_final_combine_sdma_done" if sdma_completion_in_combine else "uniq_final_combine",
                 known_block_size=(combine_threads, 1, 1))
    def combine_kernel(partials: fx.Pointer, shared: fx.Pointer, out: fx.Pointer,
                       arena: fx.Int64, counters: fx.Pointer):
        unit_start = fx.block_idx.x * combine_threads + fx.thread_idx.x
        source = view(partials, partial_type,
                      unit_elems=8 if partial_bf16 and partial_vector8 else 4,
                      unit_stride=1)
        for unit in range(unit_start, tokens * hidden // (8 * combine_items),
                          combine_blocks * combine_threads):
            for item in range_constexpr(combine_items):
                col = (unit * combine_items + item) * 8
                acc = fx.Vector.filled(8, 0.0, fx.Float32)
                peer_vectors = []
                for peer in range_constexpr(world):
                    if const_expr(partial_bf16 and partial_vector8):
                        peer_values = load(source, peer * tokens * hidden + col,
                                           fx.BFloat16, 8).to(fx.Float32)
                    else:
                        low = load(source, peer * tokens * hidden + col, partial_type, 4).to(fx.Float32)
                        high = load(source, peer * tokens * hidden + col + 4, partial_type, 4).to(fx.Float32)
                        peer_values = fx.Vector.from_elements(
                            [low[i] for i in range_constexpr(4)]
                            + [high[i] for i in range_constexpr(4)], fx.Float32)
                    if const_expr(combine_prefetch):
                        peer_vectors.append(peer_values)
                    else:
                        acc = acc + peer_values
                if const_expr(combine_prefetch):
                    for peer in range_constexpr(world):
                        acc = acc + peer_vectors[peer]
                s = load(view(shared, fx.BFloat16, unit_elems=8, unit_stride=1),
                         col, fx.BFloat16, 8).to(fx.Float32)
                store(view(out, fx.BFloat16, unit_elems=8, unit_stride=1),
                      col, (acc + s).to(fx.BFloat16), fx.BFloat16, 8)
        if const_expr(sdma_completion_in_combine):
            # The dense all-peer SDMA kernel has drained outgoing source reads
            # and acquired every peer's final incoming signal before return.
            # Each peer has therefore passed receive packing and GEMM2; it is
            # safe to start the next dispatch after this combine completes.
            # Advance the local ready-counter epoch exactly once, after the
            # preceding entire reduction grid has retired. Doing this in WG0
            # of the reducer could race a not-yet-launched local producer.
            if (fx.block_idx.x == 0) & (fx.thread_idx.x == 0):
                local_epoch = view(counters, fx.Int64)
                epoch = load(local_epoch, 1, fx.Int64) + fx.Int64(1)
                store(local_epoch, 1, epoch, fx.Int64)
        if const_expr(not combine_local_finish):
            retire_grid(arena, counters, 2, combine_blocks)
        # Local completion has no WG/peer consumer before kernel return.
        # CDNA5 ISA §15.5: S_ENDPGM implicitly executes S_WAIT_IDLE. In
        # boundary mode, the next dispatch_ready also protects partial reads.

    @flyc.jit
    def combine(partials: fx.Pointer, shared: fx.Pointer, out: fx.Pointer,
                arena: fx.Int64, counters: fx.Pointer, stream: fx.Stream):
        combine_kernel(partials, shared, out, arena, counters).launch(
            grid=(combine_blocks,), block=(combine_threads,), stream=stream)

    # Boundary mode needs no additional rendezvous after combine: the next
    # dispatch_ready cannot pass until every origin has completed its previous
    # combine. That barrier precedes the next writes to partial. scatter_ready
    # conversely protects the previous receive payload before a new dispatch.
    # Dense all-peer SDMA incoming signals can provide the latter guarantee;
    # that caller skips scatter_ready and advances its epoch inside combine.
    return {"quant": quant, "dispatch": dispatch, "dispatch_ready": dispatch_ready,
            "scatter_ready": scatter_ready, "count": count,
            "prefix": prefix, "assign": assign, "reduce_scatter": reduce_scatter,
            "combine": combine}


def build_preshuffle(*, hidden, capacity, experts=64, scale_rep=8, identity=False):
    """Prequantized rows -> the copied GEMM's M16 payload / M16K4 scales."""
    payload_vectors = hidden // 32
    blocks = capacity // 16

    @flyc.kernel(name="uniq_input_preshuffle", known_block_size=(128, 1, 1))
    def kernel(payload: fx.Pointer, scales: fx.Pointer, output: fx.Pointer,
               output_scales: fx.Pointer, inverse: fx.Pointer, ends: fx.Pointer):
        tid = fx.thread_idx.x
        tile = fx.block_idx.x
        live = fx.Int32(capacity)
        if const_expr(not identity):
            live = fx.Int32(load(view(ends), experts - 1))
        if tile * 16 < live:
            for round in range_constexpr((payload_vectors * 16 + 127) // 128):
                vector = round * 128 + tid
                if vector < payload_vectors * 16:
                    row = tile * 16 + vector % 16
                    k32 = vector // 16
                    source = fx.Int32(row)
                    if const_expr(not identity):
                        source = fx.Int32(load(view(inverse), row))
                    src = view(buf_base_i64(payload) + fx.Int64(fx.max(source, 0)) * (hidden // 2),
                               fx.Int32, unit_elems=4, unit_stride=1)
                    value = load(src, k32 * 4, fx.Int32, 4)
                    value = (source >= 0).select(value, fx.Vector.filled(4, 0, fx.Int32))
                    store(view(output, fx.Int32, unit_elems=4, unit_stride=1),
                          (tile * payload_vectors * 16 + vector) * 4, value, fx.Int32, 4)
            for round in range_constexpr(((hidden // 128) * 16 + 127) // 128):
                vector = round * 128 + tid
                if vector < (hidden // 128) * 16:
                    row = tile * 16 + vector % 16
                    k128 = vector // 16
                    source = fx.Int32(row)
                    if const_expr(not identity):
                        source = fx.Int32(load(view(inverse), row))
                    value = load(view(scales), fx.max(source, 0) * (hidden // 128) + k128)
                    value = (source >= 0).select(value, fx.Int32(0x7F7F7F7F))
                    group = row // (16 * scale_rep)
                    within = row % (16 * scale_rep)
                    destination = group * (hidden // 128) * (16 * scale_rep)
                    destination = destination + k128 * (16 * scale_rep) + within
                    store(view(output_scales), destination, value)

    @flyc.jit
    def run(payload: fx.Pointer, scales: fx.Pointer, output: fx.Pointer,
            output_scales: fx.Pointer, inverse: fx.Pointer, ends: fx.Pointer,
            stream: fx.Stream):
        kernel(payload, scales, output, output_scales, inverse, ends).launch(
            grid=(blocks,), block=(128,), stream=stream)

    return run
