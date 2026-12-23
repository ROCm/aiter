# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store as store
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view

from .execution_extent import check_extent, runtime_rows
from .route_pack_expert_ranges import copy_expert_range
from .route_pack_balanced_blocks import copy_expert_block
from .route_pack_private_prefix import scan_private_prefix_wide
from .route_pack_histogram_overlap import produce_deferred_hist_ready
from .route_pack_prefix import scan_replicated_prefix_wide
from .route_pack_protocol import CPOL_DEV, _dev_release
from .route_pack_radix_sources import cache_coarse_prefix
from .route_pack_replicated_prefix_narrow import scan_replicated_prefix_narrow
from .route_pack_streaming_bucket import produce_streaming_buckets


def build_route_split(
    *,
    rank,
    world,
    tokens,
    hidden,
    capacity,
    experts=64,
    route_k=8,
    workers=768,
    output_banks=4,
    token_capacity=None,
    token_counts=None,
    runtime_extent=False,
):
    """Frozen M32 named-ASYNC route+pack with canonical M256 padding."""
    if (world, hidden, experts, route_k) not in (
        (4, 7168, 64, 8),
        (4, 5120, 96, 6),
    ) or tokens < 4096:
        raise ValueError("Unsupported EP4 retained route+pack geometry")
    physical_tokens, source_counts = check_extent(tokens, token_capacity, token_counts, world)
    live_capacity = (sum(source_counts) * route_k + experts * 255 + 255) // 256 * 256
    if capacity < live_capacity:
        raise ValueError(
            "Route capacity must include every origin and M256 expert padding"
        )
    if type(rank) is not int or not 0 <= rank < world:
        raise ValueError("rank must identify one of the four EP ranks")
    if hidden == 5120 and experts == 96:
        workers = 384
    chunks = 64
    entries = world * (physical_tokens if runtime_extent else tokens) * route_k
    # Keep the accepted 64-producer prefix/publication ABI. Only each
    # producer's entry span changes; vector8 tails use bounded buffer accesses.
    chunk_size = (entries + chunks * 512 - 1) // (chunks * 512) * 512
    copy_rows = 32
    count_base = 64
    count_vector = 8
    early_hist_flags = 774
    end_base = count_base + experts
    input_cpol = 20
    metadata_entries = 706 if experts == 64 else 800
    output_cpol = 17
    output_lds_lookahead = 2
    pack_batch = 16
    payload_scale_mode = 7
    producer_histogram_groups = 8
    replicated_prefix_prefetch = 8
    replicated_prefix_scan_mode = 2
    replicated_prefix_vector_load = False
    reservation_words = 8
    source_base = end_base + experts
    source_radix = 8
    staging_entries = copy_rows * (hidden // 8 + hidden // 128 + 8)
    tdm_pad = 4
    threads = 512
    # Stream ordering permits a nonresident pack grid without cross-WG polling.
    if (
        type(workers) is not int
        or workers not in (256, 384, 512, 768)
        or workers % experts
        or output_banks not in (4, 8)
    ):
        raise ValueError("Unsupported split route grid")
    expert_slots = 1 << (experts - 1).bit_length()

    @flyc.kernel(
        name=f"uniq_route_split_w{workers}_b{output_banks}_buckets_r{rank}",
        known_block_size=(threads, 1, 1),
    )
    def bucket_kernel(
        ids: fx.Pointer,
        payload: fx.Pointer,
        scales: fx.Pointer,
        weights: fx.Pointer,
        buckets: fx.Pointer,
        histogram: fx.Pointer,
        prefix: fx.Pointer,
        counts: fx.Pointer,
        starts: fx.Pointer,
        ends: fx.Pointer,
        cursors: fx.Pointer,
        routes: fx.Pointer,
        inverse: fx.Pointer,
        row_weights: fx.Pointer,
        output: fx.Pointer,
        output_scales: fx.Pointer,
        state: fx.Pointer,
        n0: fx.Int32, n1: fx.Int32, n2: fx.Int32, n3: fx.Int32,
    ):
        metadata = (
            fx.SharedAllocator().allocate(fx.Array[fx.Int32, metadata_entries]).peek()
        )
        if const_expr(runtime_extent or chunk_size > threads * count_vector * 2):
            produce_streaming_buckets(
                ids,
                buckets,
                histogram,
                routes,
                metadata.ptr,
                rank,
                entries,
                experts,
                chunk_size,
                threads,
                count_vector,
                producer_histogram_groups,
                fx.block_idx.x,
                state,
                fx.Int32(0),
                -1,
                tokens, physical_tokens, source_counts, route_k, runtime_extent, n0, n1, n2, n3,
            )
        else:
            produce_deferred_hist_ready(
                ids,
                buckets,
                histogram,
                routes,
                metadata.ptr,
                state,
                fx.Int32(1),
                early_hist_flags,
                rank,
                entries,
                experts,
                chunk_size,
                threads,
                count_vector,
                producer_histogram_groups,
                fx.block_idx.x,
                tokens, physical_tokens, source_counts, route_k,
            )
        # Complete every producing wave before the sequential pack launch.
        # HIP stream ordering replaces only cross-WG publication/polling.
        _dev_release()
        fx.gpu.barrier()

    @flyc.kernel(
        name=f"uniq_route_split_w{workers}_b{output_banks}_tilebalanced_r{rank}",
        known_block_size=(threads, 1, 1),
    )
    def kernel(
        ids: fx.Pointer,
        payload: fx.Pointer,
        scales: fx.Pointer,
        weights: fx.Pointer,
        buckets: fx.Pointer,
        histogram: fx.Pointer,
        prefix: fx.Pointer,
        counts: fx.Pointer,
        starts: fx.Pointer,
        ends: fx.Pointer,
        cursors: fx.Pointer,
        routes: fx.Pointer,
        inverse: fx.Pointer,
        row_weights: fx.Pointer,
        output: fx.Pointer,
        output_scales: fx.Pointer,
        state: fx.Pointer,
        n0: fx.Int32, n1: fx.Int32, n2: fx.Int32, n3: fx.Int32,
    ):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        allocator = fx.SharedAllocator()
        metadata = allocator.allocate(fx.Array[fx.Int32, metadata_entries]).peek()
        staging = allocator.allocate(fx.Array[fx.Int32, staging_entries]).peek()
        _ib = view(
            ids, unit_elems=count_vector, unit_stride=1, num_records_bytes=entries * 4
        )
        _bb, _hb, _pb = view(buckets), view(histogram), view(prefix)
        _rb = view(routes)
        # FlyDSL's dynamic-if liveness analysis sees assignments in nested
        # constexpr branches. Initialize the carried type for every backend;
        # unused reservations disappear from non-reserved specializations.
        _held_reservations = fx.Vector.filled(reservation_words, -1, fx.Int32)
        # FlyDSL has no typed readfirstlane. Make broadcast values uniform
        # before they control loops containing WG barriers.
        if const_expr(experts == 64):
            scan_replicated_prefix_narrow(
                histogram,
                prefix,
                counts,
                cursors,
                starts,
                ends,
                metadata.ptr,
                bid // (workers // experts),
                workers // experts,
                threads,
                source_base,
                replicated_prefix_prefetch,
                replicated_prefix_scan_mode,
                replicated_prefix_vector_load,
            )
        else:
            scan_replicated_prefix_wide(
                histogram,
                prefix,
                counts,
                cursors,
                starts,
                ends,
                metadata.ptr,
                bid // (workers // experts),
                workers // experts,
                threads,
                source_base,
                experts,
                expert_slots,
                chunks,
                replicated_prefix_prefetch,
            )
        total_end = fx.Int32(
            fx.rocdl.readfirstlane(
                fx.Int32.ir_type, fx.Int32(metadata.ptr[end_base + experts - 1])
            )
        )
        inv4 = view(inverse, fx.Int32, unit_elems=4, unit_stride=1)
        for row in range(
            total_end + (bid * threads + tid) * 4,
            runtime_rows(n0, n1, n2, n3, experts, route_k) if const_expr(runtime_extent) else fx.Int32(live_capacity),
            workers * threads * 4
        ):
            store(
                inv4,
                row,
                fx.Vector.filled(4, -1, fx.Int32),
                fx.Int32,
                4,
                cache_modifier=CPOL_DEV,
            )
        if const_expr(experts == 96):
            # Every canonical expert interval has M256 boundaries, so a block
            # belongs to exactly one expert. No live count selects compiler
            # parameters, and no WG waits for another pack WG.
            for block_begin in range(bid * 256, total_end, workers * 256):
                expert = fx.Int32(0)
                for bit in range_constexpr(6, -1, -1):
                    probe = expert + (1 << bit)
                    last = fx.min(probe - 1, fx.Int32(experts - 1))
                    prior_end = fx.Int32(metadata.ptr[end_base + last])
                    expert = ((probe < experts) & (prior_end <= block_begin)).select(probe, expert)
                expert = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, expert))
                scan_private_prefix_wide(
                    histogram, prefix, counts, cursors, starts, ends,
                    metadata.ptr, expert, workers // experts, threads,
                    source_base, experts, expert_slots, chunks,
                    replicated_prefix_prefetch,
                )
                total = fx.Int32(fx.rocdl.readfirstlane(
                    fx.Int32.ir_type, fx.Int32(metadata.ptr[count_base + expert])))
                expert_end = fx.Int32(fx.rocdl.readfirstlane(
                    fx.Int32.ir_type, fx.Int32(metadata.ptr[end_base + expert])))
                padded = ((total + 255) // 256) * 256
                start = expert_end - padded
                coarse_prefix = cache_coarse_prefix(metadata.ptr, source_radix, chunks)
                copy_expert_block(
                    payload, scales, output, output_scales, staging.ptr,
                    metadata.ptr, buckets, weights, routes, inverse,
                    row_weights, expert, total, start, padded, fx.Int32(0),
                    1, block_begin, block_begin + 256, hidden, chunks, experts,
                    chunk_size, route_k, pack_batch * 16, copy_rows, threads,
                    source_base, tdm_pad, input_cpol, output_cpol,
                    output_banks, coarse_prefix, source_radix,
                    output_lds_lookahead, payload_scale_mode,
                    capacity * (hidden // 2) > 0xFFFFFFFF,
                )
        else:
            worker_quota = workers // experts
            expert = bid // worker_quota
            worker = bid % worker_quota
            total = fx.Int32(
                fx.rocdl.readfirstlane(
                    fx.Int32.ir_type, fx.Int32(metadata.ptr[count_base + expert])
                )
            )
            end = fx.Int32(
                fx.rocdl.readfirstlane(
                    fx.Int32.ir_type, fx.Int32(metadata.ptr[end_base + expert])
                )
            )
            padded = ((total + 255) // 256) * 256
            start = end - padded
            coarse_prefix = fx.Vector.filled(max(7, source_radix - 1), 0, fx.Int32)
            coarse_prefix = cache_coarse_prefix(metadata.ptr, source_radix, chunks)
            copy_expert_range(
                payload,
                scales,
                output,
                output_scales,
                staging.ptr,
                metadata.ptr,
                buckets,
                weights,
                routes,
                inverse,
                row_weights,
                expert,
                total,
                start,
                padded,
                worker,
                worker_quota,
                hidden,
                chunks,
                experts,
                chunk_size,
                route_k,
                pack_batch * 16,
                copy_rows,
                threads,
                source_base,
                tdm_pad,
                input_cpol,
                output_cpol,
                output_banks,
                coarse_prefix,
                source_radix,
                output_lds_lookahead,
                payload_scale_mode,
                capacity * (hidden // 2) > 0xFFFFFFFF,
            )
        # The ordinary fixed-batch loop has no tasks in this backend.
        _dev_release()
        fx.gpu.barrier()

    @flyc.jit
    def run(
        ids: fx.Pointer,
        payload: fx.Pointer,
        scales: fx.Pointer,
        weights: fx.Pointer,
        buckets: fx.Pointer,
        histogram: fx.Pointer,
        prefix: fx.Pointer,
        counts: fx.Pointer,
        starts: fx.Pointer,
        ends: fx.Pointer,
        cursors: fx.Pointer,
        routes: fx.Pointer,
        inverse: fx.Pointer,
        row_weights: fx.Pointer,
        output: fx.Pointer,
        output_scales: fx.Pointer,
        state: fx.Pointer,
        stream: fx.Stream,
    ):
        bucket_kernel(
            ids,
            payload,
            scales,
            weights,
            buckets,
            histogram,
            prefix,
            counts,
            starts,
            ends,
            cursors,
            routes,
            inverse,
            row_weights,
            output,
            output_scales,
            state, fx.Int32(source_counts[0]), fx.Int32(source_counts[1]),
            fx.Int32(source_counts[2]), fx.Int32(source_counts[3]),
        ).launch(grid=(chunks, 1, 1), block=(threads, 1, 1), stream=stream)
        kernel(
            ids,
            payload,
            scales,
            weights,
            buckets,
            histogram,
            prefix,
            counts,
            starts,
            ends,
            cursors,
            routes,
            inverse,
            row_weights,
            output,
            output_scales,
            state, fx.Int32(source_counts[0]), fx.Int32(source_counts[1]),
            fx.Int32(source_counts[2]), fx.Int32(source_counts[3]),
        ).launch(
            grid=(workers, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )


    @flyc.jit
    def run_runtime(
        ids: fx.Pointer,
        payload: fx.Pointer,
        scales: fx.Pointer,
        weights: fx.Pointer,
        buckets: fx.Pointer,
        histogram: fx.Pointer,
        prefix: fx.Pointer,
        counts: fx.Pointer,
        starts: fx.Pointer,
        ends: fx.Pointer,
        cursors: fx.Pointer,
        routes: fx.Pointer,
        inverse: fx.Pointer,
        row_weights: fx.Pointer,
        output: fx.Pointer,
        output_scales: fx.Pointer,
        state: fx.Pointer,
        n0: fx.Int32, n1: fx.Int32, n2: fx.Int32, n3: fx.Int32, stream: fx.Stream,
    ):
        bucket_kernel(
            ids,
            payload,
            scales,
            weights,
            buckets,
            histogram,
            prefix,
            counts,
            starts,
            ends,
            cursors,
            routes,
            inverse,
            row_weights,
            output,
            output_scales,
            state, n0, n1,
            n2, n3,
        ).launch(grid=(chunks, 1, 1), block=(threads, 1, 1), stream=stream)
        kernel(
            ids,
            payload,
            scales,
            weights,
            buckets,
            histogram,
            prefix,
            counts,
            starts,
            ends,
            cursors,
            routes,
            inverse,
            row_weights,
            output,
            output_scales,
            state, n0, n1,
            n2, n3,
        ).launch(
            grid=(workers, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    run = run_runtime if runtime_extent else run

    return {
        "run": run,
        "live_capacity": live_capacity,
        "token_capacity": physical_tokens,
        "token_counts": source_counts,
        "backend": "split",
        "chunks": chunks,
        "compile_hints": {"waves_per_eu": 8},
        "chunk_size": chunk_size,
        "bucket_entries": chunks * experts * chunk_size,
        "histogram_entries": chunks * experts,
        "prefix_entries": chunks * experts,
        "state_entries": 839,
        "lds_bytes": (metadata_entries + staging_entries) * 4,
        "workers": workers,
        "threads": 512,
        "pack_batch": 16,
        "cooperative": False,
        "ticket_base": 130,
        "count_vector": 8,
    }
