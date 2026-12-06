# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two-kernel receive routing and M16/M128 FP4 input preshuffle."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load as load,
    buf_copy_store as store,
    buf_scalar_load,
    ptr_buf_tensor as view,
)


@flyc.jit
def _copy_row(payload: fx.Pointer, scales: fx.Pointer, output: fx.Pointer,
              output_scales: fx.Pointer, source: fx.Int32, destination: fx.Int32,
              hidden: fx.Constexpr[int], threads: fx.Constexpr[int],
              padding: fx.Constexpr[bool]):
    tid = fx.thread_idx.x
    groups = threads // 16
    payload_vectors, scale_dwords = hidden // 32, hidden // 128
    qb = view(payload, fx.Int32, unit_elems=4, unit_stride=1)
    sb = view(scales)
    ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    os = view(output_scales)
    for part in range_constexpr((payload_vectors + groups - 1) // groups):
        k32 = part * groups + tid // 16
        if k32 < payload_vectors:
            if const_expr(padding):
                value = fx.Vector.filled(4, 0, fx.Int32)
            else:
                value = load(qb, source * (hidden // 8) + k32 * 4, fx.Int32, 4)
            offset = ((destination // 16 * payload_vectors + k32) * 16
                      + destination % 16) * 4
            store(ob, offset, value, fx.Int32, 4)
    for part in range_constexpr((scale_dwords + groups - 1) // groups):
        k128 = part * groups + tid // 16
        if k128 < scale_dwords:
            if const_expr(padding):
                value = fx.Int32(0x7F7F7F7F)
            else:
                value = load(sb, source * scale_dwords + k128)
            # Eight M16 tiles share each scale group in the frozen GEMM ABI.
            offset = ((destination // 128 * scale_dwords + k128) * 128
                      + destination % 128)
            store(os, offset, value)


@flyc.jit
def _copy_tile_coalesced(payload: fx.Pointer, scales: fx.Pointer,
                         output: fx.Pointer, output_scales: fx.Pointer,
                         staging: fx.Pointer, source: fx.Int32,
                         valid: fx.Boolean, destination: fx.Int32,
                         hidden: fx.Constexpr[int], threads: fx.Constexpr[int]):
    """Read complete row segments, then transpose the M16 tile through LDS.

    Every wave has the same sixteen source indices in its first sixteen lanes.
    A wave reads consecutive K values for one source row at a time. After the
    WG barrier, the existing output-aligned mapping writes the frozen M16/M128
    ABI. Padding participates in both barriers and never reads its source.
    """
    tid = fx.thread_idx.x
    wave, lane = tid // 32, tid % 32
    wave_count, groups = threads // 32, threads // 16
    payload_dwords, scale_dwords = hidden // 8, hidden // 128
    payload_vectors = payload_dwords // 4
    scale_base = 16 * payload_dwords
    qb = view(payload, fx.Int32, unit_elems=4, unit_stride=1)
    sb = view(scales)
    ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    os = view(output_scales)
    units = fx.make_view(staging, fx.make_layout((scale_base + 16 * scale_dwords, 4), (1, 1)))
    scalar_units = fx.make_view(staging, fx.make_layout((scale_base + 16 * scale_dwords, 1), (1, 1)))
    copy128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    copy32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
    for row_part in range_constexpr(16 // wave_count):
        local_row = row_part * wave_count + wave
        row_source = fx.gpu.shuffle_idx(source, local_row, 32)
        row_valid = fx.gpu.shuffle_idx(fx.Int32(valid), local_row, 32) != 0
        for part in range_constexpr((payload_vectors + 31) // 32):
            vector = part * 32 + lane
            if vector < payload_vectors:
                value = fx.Vector.filled(4, 0, fx.Int32)
                if row_valid:
                    value = load(qb, row_source * payload_dwords + vector * 4, fx.Int32, 4)
                fragment = fx.make_rmem_tensor(4, fx.Int32)
                fragment.store(value)
                fx.copy(copy128, fragment,
                        fx.slice(units, (local_row * payload_dwords + vector * 4, None)))
        for part in range_constexpr((scale_dwords + 31) // 32):
            column = part * 32 + lane
            if column < scale_dwords:
                value = fx.Int32(0x7F7F7F7F)
                if row_valid:
                    value = fx.Int32(load(sb, row_source * scale_dwords + column))
                fragment = fx.make_rmem_tensor(1, fx.Int32)
                fragment.store(fx.Vector.from_elements([value], fx.Int32))
                fx.copy(copy32, fragment,
                        fx.slice(scalar_units, (scale_base + local_row * scale_dwords + column, None)))
    fx.gpu.barrier()
    row = tid % 16
    for part in range_constexpr((payload_vectors + groups - 1) // groups):
        column = part * groups + tid // 16
        if column < payload_vectors:
            fragment = fx.make_rmem_tensor(4, fx.Int32)
            fx.copy(copy128, fx.slice(units, (row * payload_dwords + column * 4, None)), fragment)
            offset = ((destination // 16 * payload_vectors + column) * 16 + row) * 4
            store(ob, offset, fragment.load(), fx.Int32, 4)
    for part in range_constexpr((scale_dwords + groups - 1) // groups):
        column = part * groups + tid // 16
        if column < scale_dwords:
            value = fx.Int32(fx.ptr_load(staging + scale_base + row * scale_dwords + column))
            output_row = destination + row
            offset = (output_row // 128 * scale_dwords + column) * 128 + output_row % 128
            store(os, offset, value)
    # All LDS reads finish before the next M16 tile reuses this allocation.
    fx.gpu.barrier()


@flyc.jit
def _copy_tile_regtranspose(payload: fx.Pointer, scales: fx.Pointer,
                            output: fx.Pointer, output_scales: fx.Pointer,
                            source: fx.Int32, valid: fx.Boolean,
                            destination: fx.Int32, hidden: fx.Constexpr[int],
                            threads: fx.Constexpr[int], prefetch: fx.Constexpr[int]):
    # A wave reads eight source rows x four K32 vectors (64 bytes per row).
    # Four indexed wave shuffles transpose its 8x4 vector matrix into the
    # output M16 ABI. No LDS allocation or WG-wide copy barrier is needed.
    tid = fx.thread_idx.x
    wave, lane = tid // 32, tid % 32
    wave_count = threads // 32
    payload_vectors, scale_dwords = hidden // 32, hidden // 128
    qb = view(payload, fx.Int32, unit_elems=4, unit_stride=1)
    sb = view(scales)
    ob = view(output, fx.Int32, unit_elems=4, unit_stride=1)
    os = view(output_scales)
    input_row = wave % 2 * 8 + lane // 4
    source_row = fx.gpu.shuffle_idx(source, input_row, 32)
    source_valid = fx.gpu.shuffle_idx(fx.Int32(valid), input_row, 32) != 0
    output_row = wave % 2 * 8 + lane % 8
    transpose_lane = lane % 8 * 4 + lane // 8
    for batch in range_constexpr((payload_vectors + wave_count * 2 * prefetch - 1)
                                     // (wave_count * 2 * prefetch)):
        loaded = []
        for item in range_constexpr(prefetch):
            part = batch * prefetch + item
            first_k32 = (part * (wave_count // 2) + wave // 2) * 4
            input_k32 = first_k32 + lane % 4
            values = fx.Vector.filled(4, 0, fx.Int32)
            if source_valid & (input_k32 < payload_vectors):
                values = load(qb, source_row * (hidden // 8) + input_k32 * 4, fx.Int32, 4)
            loaded.append(values)
        # FlyDSL 0.5 exposes this compiler scheduling primitive through ROCDL.
        # Keep each load batch before the indexed permutes and output stores;
        # the prior candidate emitted one dependent load/transpose group at a time.
        fx.rocdl.sched_barrier(0)
        for item in range_constexpr(prefetch):
            part = batch * prefetch + item
            first_k32 = (part * (wave_count // 2) + wave // 2) * 4
            values = loaded[item]
            transposed = fx.Vector.from_elements(
                [fx.gpu.shuffle_idx(values[dword], transpose_lane, 32)
                 for dword in range_constexpr(4)], fx.Int32)
            output_k32 = first_k32 + lane // 8
            if output_k32 < payload_vectors:
                offset = ((destination // 16 * payload_vectors + output_k32) * 16 + output_row) * 4
                store(ob, offset, transposed, fx.Int32, 4)
    groups = threads // 16
    for part in range_constexpr((scale_dwords + groups - 1) // groups):
        k128 = part * groups + tid // 16
        if k128 < scale_dwords:
            value = fx.Int32(0x7F7F7F7F)
            if valid:
                value = fx.Int32(load(sb, source * scale_dwords + k128))
            row = destination + tid % 16
            offset = (row // 128 * scale_dwords + k128) * 128 + row % 128
            store(os, offset, value)


@flyc.jit
def _copy_tile_tdm(payload: fx.Pointer, scales: fx.Pointer,
                   output: fx.Pointer, output_scales: fx.Pointer,
                   staging: fx.Pointer, source: fx.Int32, valid: fx.Boolean,
                   destination: fx.Int32, hidden: fx.Constexpr[int],
                   rows: fx.Constexpr[int], capacity: fx.Constexpr[int],
                   threads: fx.Constexpr[int], tensor_output: fx.Constexpr[bool],
                   lds_pad: fx.Constexpr[int]):
    # The input descriptor always names the entire receive tensor. Only its
    # coordinate changes per wave, avoiding a different descriptor base for
    # each source row. Each wave owns disjoint row-major LDS rows.
    tid = fx.thread_idx.x
    wave, lane = tid // 32, tid % 32
    waves = threads // 32
    payload_dwords, scale_dwords = hidden // 8, hidden // 128
    payload_vectors = hidden // 32
    q_pitch, s_pitch = payload_dwords + lds_pad, scale_dwords + lds_pad
    q_tile, s_tile = (1, payload_dwords), (1, scale_dwords)
    q_layout = fx.make_layout(q_tile, (q_pitch, 1))
    s_layout = fx.make_layout(s_tile, (s_pitch, 1))
    ptype = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
    gq = fx.make_view(fx.inttoptr(ptype, buf_base_i64(payload)),
                      fx.make_layout((rows, payload_dwords), (payload_dwords, 1)))
    gs = fx.make_view(fx.inttoptr(ptype, buf_base_i64(scales)),
                      fx.make_layout((rows, scale_dwords), (scale_dwords, 1)))
    q_atom, q_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(cache_modifier=22), gq, q_layout, q_tile, num_warps=1)
    s_atom, s_coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(cache_modifier=22), gs, s_layout, s_tile, num_warps=1)
    copy128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    qp, sp = staging, staging + 16 * q_pitch
    q_units = fx.make_view(qp, fx.make_layout((16 * q_pitch, 4), (1, 1)))
    for part in range_constexpr(16 // waves):
        row = part * waves + wave
        row_source = fx.gpu.shuffle_idx(source, row, 32)
        row_valid = fx.gpu.shuffle_idx(fx.Int32(valid), row, 32) != 0
        if row_valid:
            q_box = fx.make_view(qp + row * q_pitch,
                                 fx.make_layout((q_tile, 1), ((q_pitch, 1), q_pitch)))
            s_box = fx.make_view(sp + row * s_pitch,
                                 fx.make_layout((s_tile, 1), ((s_pitch, 1), s_pitch)))
            qs, qg = fx.rocdl.cdna5.tdm_partition(q_atom, 0, fx.make_layout(1, 1), q_box,
                fx.zipped_divide(q_coordinates, q_tile)[None, (row_source, None)])
            ss, sg = fx.rocdl.cdna5.tdm_partition(s_atom, 0, fx.make_layout(1, 1), s_box,
                fx.zipped_divide(s_coordinates, s_tile)[None, (row_source, None)])
            fx.copy(q_atom, qg[None, 0], qs[None, 0])
            fx.copy(s_atom, sg[None, 0], ss[None, 0])
        else:
            for batch in range_constexpr((payload_vectors + 31) // 32):
                unit = batch * 32 + lane
                if unit < payload_vectors:
                    fragment = fx.make_rmem_tensor(4, fx.Int32)
                    fragment.store(fx.Vector.filled(4, 0, fx.Int32))
                    fx.copy(copy128, fragment,
                            fx.slice(q_units, (row * q_pitch + unit * 4, None)))
            for batch in range_constexpr((scale_dwords + 31) // 32):
                column = batch * 32 + lane
                if column < scale_dwords:
                    fx.ptr_store(fx.Int32(0x7F7F7F7F), sp + row * s_pitch + column)
    fx.rocdl.s_wait_tensorcnt(0)
    fx.gpu.barrier()
    if const_expr(tensor_output):
        # Each innermost global and LDS dimension is the same 16-byte vector.
        # Outer strides represent APRE's row/K32 ordering without new buffers.
        tile = (1, 16, payload_vectors, 4)
        layout = fx.make_layout(tile, (16 * q_pitch, q_pitch, 4, 1))
        output_view = fx.make_view(fx.inttoptr(ptype, buf_base_i64(output)),
            fx.make_layout((capacity // 16, 16, payload_vectors, 4),
                           (16 * payload_dwords, 4, 64, 1)))
        atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
            fx.rocdl.TensorStore(cache_modifier=23), output_view, layout, tile, num_warps=waves)
        box = fx.make_view(qp, fx.make_layout((tile, 1),
            ((16 * q_pitch, q_pitch, 4, 1), 16 * payload_dwords)))
        smem, gmem = fx.rocdl.cdna5.tdm_partition(atom, wave, fx.make_layout(waves, 1), box,
            fx.zipped_divide(coordinates, tile)[None, (destination // 16, 0, 0, None)])
        fx.copy(atom, smem[None, 0], gmem[None, 0])
    else:
        for part in range_constexpr((16 * payload_vectors + threads - 1) // threads):
            unit = part * threads + tid
            if unit < 16 * payload_vectors:
                row, column = unit % 16, unit // 16
                fragment = fx.make_rmem_tensor(4, fx.Int32)
                fx.copy(copy128, fx.slice(q_units, (row * q_pitch + column * 4, None)), fragment)
                offset = ((destination // 16 * payload_vectors + column) * 16 + row) * 4
                store(view(output, fx.Int32, unit_elems=4, unit_stride=1), offset,
                      fragment.load(), fx.Int32, 4, cache_modifier=23)
    for part in range_constexpr((16 * scale_dwords + threads - 1) // threads):
        unit = part * threads + tid
        if unit < 16 * scale_dwords:
            row, column = unit % 16, unit // 16
            value = fx.Int32(fx.ptr_load(sp + row * s_pitch + column))
            output_row = destination + row
            offset = (output_row // 128 * scale_dwords + column) * 128 + output_row % 128
            store(view(output_scales), offset, value, cache_modifier=23)
    fx.rocdl.s_wait_tensorcnt(0)
    fx.gpu.barrier()


@flyc.jit
def _scan_histogram_waves(histogram: fx.Pointer, chunks: fx.Constexpr[int],
                           threads: fx.Constexpr[int]):
    # Each lane scans its wave in registers. One additional wave scans the
    # wave totals; three WG barriers replace two per Hillis-Steele step.
    # Scratch follows the chunks and is allocated by the caller.
    tid, lane = fx.thread_idx.x, fx.thread_idx.x % 32
    wave_groups = (chunks + 31) // 32
    for part in range_constexpr((chunks + threads - 1) // threads):
        chunk = part * threads + tid
        value = fx.Int32(0)
        if chunk < chunks:
            value = fx.Int32(histogram[chunk])
        for shift in range_constexpr(5):
            previous = fx.gpu.shuffle_up(value, 1 << shift, 32)
            value = value + (lane >= 1 << shift).select(previous, 0)
        if chunk < chunks:
            fx.ptr_store(value, histogram + chunk)
    fx.gpu.barrier()
    subtotal = fx.Int32(0)
    if tid < wave_groups:
        subtotal = fx.Int32(histogram[fx.min((tid + 1) * 32, chunks) - 1])
    for shift in range_constexpr(5):
        previous = fx.gpu.shuffle_up(subtotal, 1 << shift, 32)
        subtotal = subtotal + (lane >= 1 << shift).select(previous, 0)
    if tid < wave_groups:
        fx.ptr_store(subtotal, histogram + chunks + tid)
    fx.gpu.barrier()
    for part in range_constexpr((chunks + threads - 1) // threads):
        chunk = part * threads + tid
        if chunk < chunks:
            value = fx.Int32(histogram[chunk])
            if chunk >= 32:
                value = value + fx.Int32(histogram[chunks + chunk // 32 - 1])
            fx.ptr_store(value, histogram + chunk)
    fx.gpu.barrier()


def build_route_preshuffle(*, rank, world, tokens, hidden, experts=64, route_k=8,
                          capacity, chunk_size=2048, histogram_threads=256,
                          pack_threads=128, pack_workers=512,
                          expert_partitions=0, proportional_workers=False,
                          adaptive_workers=False, coalesced_input=False, reg_transpose=False, reg_prefetch=1, tdm_input=False, tdm_output=False, tdm_pad=0, wave_scan=False):
    """Bucket routes, then build prefix/maps/preshuffled input in one pass.

    A bucket has a conservative chunk_size slots per expert. Only histogram
    entries below each published count are read. This 64-MiB index workspace
    at EP4/T8192 is independent of the hidden dimension and accommodates skew.
    No host reads of dynamic expert counts or cross-WG spin barriers are used.
    """
    if experts != 64 or hidden % 256 or capacity % 256:
        raise ValueError("route-preshuffle requires E64, K256 and M256 alignment")
    entries = world * tokens * route_k
    if expert_partitions:
        chunk_size = ((entries + expert_partitions - 1) // expert_partitions
                      + histogram_threads - 1) // histogram_threads * histogram_threads
    if histogram_threads not in (128, 256, 512) or chunk_size % histogram_threads:
        raise ValueError("chunk_size must be divisible by 128/256/512 histogram threads")
    if pack_threads not in (128, 256, 512) or pack_workers < experts or pack_workers % experts:
        raise ValueError("pack requires 128/256 threads and an E64-multiple worker count")
    if adaptive_workers and not proportional_workers:
        raise ValueError("adaptive workers require proportional worker support")
    chunks = (entries + chunk_size - 1) // chunk_size
    if tdm_pad not in (0, 4, 8, 16) or (wave_scan and chunks > 1024):
        raise ValueError("Padded TDM uses dword-aligned rows; wave scan supports at most 1024 chunks")
    bucket_blocks = chunks * experts if expert_partitions else chunks
    epr = experts + 1
    count_groups = pack_threads // experts
    worker_groups = pack_workers // experts

    @flyc.kernel(name="uniq_route_expert_partition_bucket" if expert_partitions else "uniq_route_bucket",
                 known_block_size=(histogram_threads, 1, 1))
    def bucket_kernel(ids: fx.Pointer, routes: fx.Pointer, inverse: fx.Pointer,
                      buckets: fx.Pointer, histogram: fx.Pointer):
        tid, block = fx.thread_idx.x, fx.block_idx.x
        chunk = block // experts if const_expr(expert_partitions) else block
        assigned_expert = block % experts
        lds_counts = 1 if const_expr(expert_partitions) else experts
        lds = fx.SharedAllocator().allocate(fx.Array[fx.Int32, lds_counts]).peek()
        if tid < lds_counts:
            fx.ptr_store(fx.Int32(0), lds.ptr + tid)
        fx.gpu.barrier()
        ib, rb, bb = view(ids), view(routes), view(buckets)
        for part in range(chunk_size // histogram_threads):
            index = chunk * chunk_size + part * histogram_threads + tid
            if index < entries:
                gid = fx.Int32(load(ib, index))
                if const_expr(expert_partitions):
                    if assigned_expert == 0:
                        store(rb, index, fx.Int32(-1))
                    hit = (gid >= 0) & (gid // epr == rank) & (gid % epr == assigned_expert)
                else:
                    store(rb, index, fx.Int32(-1))
                    hit = (gid >= 0) & (gid // epr == rank) & (gid % epr < experts)
                if hit:
                    expert = gid % epr
                    slot = fx.Int32(fx.atomic_add(
                        lds.ptr + (0 if const_expr(expert_partitions) else expert),
                        fx.Int32(1), syncscope="workgroup"))
                    store(bb, (chunk * experts + expert) * chunk_size + slot, index)
        # Initialize padding metadata in the same launch; the second kernel
        # overwrites every valid inverse row after this stream dependency.
        for row in range(block * histogram_threads + tid, capacity,
                         bucket_blocks * histogram_threads):
            store(view(inverse), row, fx.Int32(-1))
        fx.gpu.barrier()
        if const_expr(expert_partitions):
            if tid == 0:
                store(view(histogram), chunk * experts + assigned_expert,
                      fx.Int32(lds.ptr[0]))
        else:
            if tid < experts:
                store(view(histogram), chunk * experts + tid, fx.Int32(lds.ptr[tid]))

    @flyc.jit
    def bucket(ids: fx.Pointer, routes: fx.Pointer, inverse: fx.Pointer,
               buckets: fx.Pointer, histogram: fx.Pointer, stream: fx.Stream):
        bucket_kernel(ids, routes, inverse, buckets, histogram).launch(
            grid=(bucket_blocks,), block=(histogram_threads,), stream=stream)

    @flyc.kernel(name=f"uniq_route_prefix_regtranspose_t{pack_threads}w{pack_workers}" if reg_transpose else f"uniq_route_prefix_preshuffle_coalesced_t{pack_threads}w{pack_workers}" if coalesced_input else f"uniq_route_prefix_preshuffle_pad{tdm_pad}_wavescan{int(wave_scan)}",
                 known_block_size=(pack_threads, 1, 1))
    def pack_kernel(payload: fx.Pointer, scales: fx.Pointer, weights: fx.Pointer,
                    buckets: fx.Pointer, histogram: fx.Pointer, counts: fx.Pointer,
                    starts: fx.Pointer, ends: fx.Pointer, cursors: fx.Pointer,
                    routes: fx.Pointer, inverse: fx.Pointer, row_weights: fx.Pointer,
                    output: fx.Pointer, output_scales: fx.Pointer):
        tid, worker = fx.thread_idx.x, fx.block_idx.x
        expert, worker_group = worker % experts, worker // experts
        tile_worker_groups = fx.Int32(worker_groups)
        n = fx.Int32(0)
        wave_count = pack_threads // 32
        # Adaptive maxima remain live until every wave has chosen its worker
        # mapping. Do not alias them with the later per-wave expert-start sums:
        # a faster wave may write its sum while another still reads a maximum.
        maximum_base = count_groups * experts + wave_count
        prefix_base = maximum_base + (2 if adaptive_workers else 0)
        histogram_base = prefix_base + (experts if proportional_workers else 0)
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(
            fx.Array[fx.Int32, histogram_base + chunks + ((chunks + 31) // 32 if wave_scan else 0)]).peek()
        if const_expr(coalesced_input or tdm_input):
            # M16 payload and scale rows: H7168 uses 60,928 bytes, plus the
            # separate histogram allocation above. One allocator prevents
            # metadata and transpose staging from aliasing.
            staging = allocator.allocate(fx.Array[fx.Int32, 16 * (hidden // 8 + hidden // 128 + (2 * tdm_pad if tdm_input else 0))]).peek()
        hb = view(histogram)
        count_expert, count_group = tid % experts, tid // experts
        amount = fx.Int32(0)
        for chunk in range(count_group, chunks, count_groups):
            amount = amount + fx.Int32(load(hb, chunk * experts + count_expert))
        fx.ptr_store(amount, lds.ptr + tid)
        fx.gpu.barrier()
        if tid < experts:
            total = fx.Int32(0)
            for group in range_constexpr(count_groups):
                total = total + fx.Int32(lds.ptr[tid + group * experts])
            fx.ptr_store(total, lds.ptr + tid)
        fx.gpu.barrier()
        if const_expr(proportional_workers):
            # Give every expert one worker and distribute the remaining
            # workers by its actual padded row count. This retains the
            # two-launch protocol and avoids a fixed E64 split under skew.
            n = fx.Int32(lds.ptr[tid % experts])
            prefix = ((n + 255) // 256) * 256
            maximum = prefix
            for shift in range_constexpr(5):
                previous = fx.gpu.shuffle_up(prefix, 1 << shift, 32)
                prefix = prefix + (tid % 32 >= 1 << shift).select(previous, 0)
                if const_expr(adaptive_workers):
                    maximum = fx.max(maximum, maximum.shuffle_xor(1 << shift, 32))
            if tid < experts:
                fx.ptr_store(prefix, lds.ptr + prefix_base + tid)
            if const_expr(adaptive_workers):
                if (tid < experts) & (tid % 32 == 0):
                    fx.ptr_store(maximum, lds.ptr + maximum_base + tid // 32)
            fx.gpu.barrier()
            if (tid >= 32) & (tid < experts):
                prior_wave = fx.Int32(lds.ptr[prefix_base + 31])
                fx.ptr_store(prefix + prior_wave, lds.ptr + prefix_base + tid)
            fx.gpu.barrier()
            all_padded = fx.max(fx.Int32(lds.ptr[prefix_base + experts - 1]), 1)
            use_proportional = fx.Boolean(True)
            if const_expr(adaptive_workers):
                largest = fx.max(fx.Int32(lds.ptr[maximum_base]),
                                 fx.Int32(lds.ptr[maximum_base + 1]))
                # The decision is WG-uniform and uses device counts only.
                # Near-uniform shards keep the cheaper fixed worker mapping.
                use_proportional = largest * experts > all_padded * 2
            if use_proportional:
                worker_lo, worker_hi = fx.Int32(0), fx.Int32(experts)
                for _ in range_constexpr(experts.bit_length()):
                    worker_mid = (worker_lo + worker_hi) // 2
                    worker_cumulative = fx.Int32(lds.ptr[prefix_base + fx.min(worker_mid, experts - 1)])
                    worker_share = fx.Int32(fx.Int64(worker_cumulative) * (pack_workers - experts) // fx.Int64(all_padded))
                    worker_end = worker_mid + 1 + worker_share
                    worker_advance = (worker_mid < experts) & (worker_end <= worker)
                    worker_lo = worker_advance.select(worker_mid + 1, worker_lo)
                    worker_hi = worker_advance.select(worker_hi, worker_mid)
                expert = fx.min(worker_lo, experts - 1)
                expert_start = fx.Int32(0)
                if expert > 0:
                    expert_start = fx.Int32(lds.ptr[prefix_base + expert - 1])
                expert_end = fx.Int32(lds.ptr[prefix_base + expert])
                first_worker = expert + fx.Int32(fx.Int64(expert_start) * (pack_workers - experts) // fx.Int64(all_padded))
                last_worker = expert + 1 + fx.Int32(fx.Int64(expert_end) * (pack_workers - experts) // fx.Int64(all_padded))
                worker_group = worker - first_worker
                tile_worker_groups = fx.max(last_worker - first_worker, 1)
        if (worker == 0) & (tid < experts):
            end = fx.Int32(0)
            if const_expr(proportional_workers):
                end = fx.Int32(lds.ptr[prefix_base + tid])
            else:
                for other in range_constexpr(experts):
                    n = fx.Int32(lds.ptr[other])
                    end = end + (tid >= other).select(((n + 255) // 256) * 256, 0)
            n = fx.Int32(lds.ptr[tid])
            store(view(counts), tid, n)
            store(view(cursors), tid, n)
            store(view(ends), tid, end)
            store(view(starts), tid, end - ((n + 255) // 256) * 256)
        # Each worker needs only its expert's start, rather than all 64
        # inclusive prefixes. Reduce the preceding padded counts per wave.
        n = fx.Int32(lds.ptr[tid % experts])
        start_part = ((tid < experts) & (tid < expert)).select(
            ((n + 255) // 256) * 256, 0)
        for shift in range_constexpr(5):
            start_part = start_part + start_part.shuffle_xor(1 << shift, 32)
        if tid % 32 == 0:
            fx.ptr_store(start_part, lds.ptr + count_groups * experts + tid // 32)
        # Cache this expert's bucket histogram, then scan it within the WG.
        for part in range_constexpr((chunks + pack_threads - 1) // pack_threads):
            chunk = part * pack_threads + tid
            if chunk < chunks:
                fx.ptr_store(fx.Int32(load(hb, chunk * experts + expert)),
                             lds.ptr + histogram_base + chunk)
        fx.gpu.barrier()
        start = fx.Int32(0)
        for wave in range_constexpr(wave_count):
            start = start + fx.Int32(lds.ptr[count_groups * experts + wave])
        total = fx.Int32(lds.ptr[expert])
        padded = ((total + 255) // 256) * 256
        if const_expr(wave_scan):
            _scan_histogram_waves(lds.ptr + histogram_base, chunks, pack_threads)
        else:
            for shift in range_constexpr((chunks - 1).bit_length()):
                values = []
                for part in range_constexpr((chunks + pack_threads - 1) // pack_threads):
                    chunk = part * pack_threads + tid
                    value = fx.Int32(0)
                    if chunk < chunks:
                        value = fx.Int32(lds.ptr[histogram_base + chunk])
                        if chunk >= 1 << shift:
                            value = value + fx.Int32(lds.ptr[histogram_base + chunk - (1 << shift)])
                    values.append(value)
                fx.gpu.barrier()
                for part in range_constexpr((chunks + pack_threads - 1) // pack_threads):
                    chunk = part * pack_threads + tid
                    if chunk < chunks:
                        fx.ptr_store(values[part], lds.ptr + histogram_base + chunk)
                fx.gpu.barrier()
        # Output-aligned M16 tiles keep every payload store contiguous even
        # when a tile straddles metadata chunks or the final padding boundary.
        for tile in range(worker_group, padded // 16, tile_worker_groups):
            relative = tile * 16 + tid % 16
            destination = start + relative
            source = fx.Int32(0)
            if relative < total:
                lo, hi = fx.Int32(0), fx.Int32(chunks)
                for _ in range_constexpr(chunks.bit_length()):
                    mid = (lo + hi) // 2
                    limit = fx.Int32(lds.ptr[histogram_base + fx.min(mid, chunks - 1)])
                    advance = (mid < chunks) & (limit <= relative)
                    lo = advance.select(mid + 1, lo)
                    hi = advance.select(hi, mid)
                chunk = lo
                before = fx.Int32(0)
                if chunk > 0:
                    before = fx.Int32(lds.ptr[histogram_base + chunk - 1])
                index = fx.Int32(load(view(buckets),
                    (chunk * experts + expert) * chunk_size + relative - before))
                source = index // route_k
                if tid < 16:
                    store(view(routes), index, destination)
                    store(view(inverse), destination, source)
                    store(view(row_weights), destination * 2, destination)
                    bits = load(view(weights, fx.Float32), index, fx.Float32).bitcast(fx.Int32)
                    store(view(row_weights), destination * 2 + 1, bits)
                if const_expr(not coalesced_input and not reg_transpose and not tdm_input):
                    _copy_row(payload, scales, output, output_scales, source,
                              destination, hidden, pack_threads, False)
            else:
                if tid < 16:
                    store(view(row_weights), destination * 2, destination)
                    store(view(row_weights), destination * 2 + 1, fx.Int32(0))
                if const_expr(not coalesced_input and not reg_transpose and not tdm_input):
                    _copy_row(payload, scales, output, output_scales, fx.Int32(0),
                              destination, hidden, pack_threads, True)
            if const_expr(coalesced_input):
                _copy_tile_coalesced(payload, scales, output, output_scales,
                                     staging.ptr, source, relative < total,
                                     start + tile * 16, hidden, pack_threads)
            if const_expr(tdm_input):
                _copy_tile_tdm(payload, scales, output, output_scales, staging.ptr,
                               source, relative < total, start + tile * 16, hidden,
                               world * tokens, capacity, pack_threads, tdm_output, tdm_pad)
            if const_expr(reg_transpose):
                _copy_tile_regtranspose(payload, scales, output, output_scales,
                                        source, relative < total,
                                        start + tile * 16, hidden, pack_threads, reg_prefetch)

    @flyc.jit
    def pack(payload: fx.Pointer, scales: fx.Pointer, weights: fx.Pointer,
             buckets: fx.Pointer, histogram: fx.Pointer, counts: fx.Pointer,
             starts: fx.Pointer, ends: fx.Pointer, cursors: fx.Pointer,
             routes: fx.Pointer, inverse: fx.Pointer, row_weights: fx.Pointer,
             output: fx.Pointer, output_scales: fx.Pointer, stream: fx.Stream):
        pack_kernel(payload, scales, weights, buckets, histogram, counts, starts,
                    ends, cursors, routes, inverse, row_weights, output,
                    output_scales).launch(grid=(pack_workers,),
                                          block=(pack_threads,), stream=stream)

    return {"bucket": bucket, "pack": pack, "chunks": chunks,
            "bucket_entries": chunks * experts * chunk_size}
