# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import hashlib
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from aiter.ops.flydsl.kernels.kernels_common import kernel_signature
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load, buf_copy_store as store, ptr_buf_tensor as view,
)
from aiter.ops.flydsl.kernels.uniq_comm.route_preshuffle import _scan_histogram_waves
from .route_pack_copy_blocks import copy_blocks
from .route_pack_copy_block_task import copy_block_task
from .route_pack_early_private_histogram import await_histograms
from .route_pack_expert_ranges import copy_expert_range
from .route_pack_replicated_prefix_narrow import scan_replicated_prefix_narrow
from .route_pack_copy_task_schedule import copy_task_number
from .route_pack_histogram_overlap import produce_deferred_hist_ready, publish_complete_buckets, await_complete_buckets
from .route_pack_radix_sources import cache_coarse_prefix, prepare_radix_sources
from .route_pack_barriers import stage_barrier
from .route_pack_protocol import CPOL_DEV, _dev_acquire, _dev_release


@flyc.jit
def rendezvous(state: fx.Pointer, temporary: fx.Pointer, ticket: fx.Int32,
               flags: fx.Constexpr[int], participants: fx.Constexpr[int],
               gate: fx.Constexpr[int], threads: fx.Constexpr[int],
               sleep: fx.Constexpr[int]):
    """Publish DEV writes, then let resident WG0 collect completion flags."""
    tid, bid = fx.thread_idx.x, fx.block_idx.x
    sb = view(state)
    _dev_release()
    fx.gpu.barrier()
    if (bid < participants) & (tid == 0):
        store(sb, flags + bid, ticket, cache_modifier=CPOL_DEV)
    if bid == 0:
        pending = fx.Int32(1)
        while pending != 0:
            _dev_acquire()
            mismatch = fx.Int32(0)
            for part in range_constexpr((participants + threads - 1) // threads):
                index = part * threads + tid
                if index < participants:
                    value = fx.Int32(load(sb, flags + index, cache_modifier=CPOL_DEV))
                    mismatch = mismatch | fx.Int32(value != ticket)
            for shift in range_constexpr(5):
                mismatch = mismatch | fx.gpu.shuffle_xor(mismatch, 1 << shift, 32)
            if tid % 32 == 0:
                fx.ptr_store(mismatch, temporary + tid // 32)
            fx.gpu.barrier()
            pending = fx.Int32(0)
            for wave in range_constexpr(threads // 32):
                pending = pending | fx.Int32(temporary[wave])
            pending = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, pending))
            fx.gpu.barrier()
            if pending != 0:
                # FlyDSL has no typed sleep wrapper. Yield issue cycles while
                # waiting for already-resident producers, not queued WGs.
                fx.rocdl.s_sleep(sleep)
        if tid == 0:
            store(sb, gate, ticket, cache_modifier=CPOL_DEV)
    if tid < 32:
        _dev_acquire()
        ready = fx.Int32(load(sb, gate, cache_modifier=CPOL_DEV))
        ready = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, ready))
        while ready != ticket:
            fx.rocdl.s_sleep(sleep)
            _dev_acquire()
            ready = fx.Int32(load(sb, gate, cache_modifier=CPOL_DEV))
            ready = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, ready))
    fx.gpu.barrier()
    _dev_acquire()


@flyc.jit
def rendezvous_wave(state: fx.Pointer, temporary: fx.Pointer, ticket: fx.Int32,
                    flags: fx.Constexpr[int], participants: fx.Constexpr[int],
                    gate: fx.Constexpr[int], threads: fx.Constexpr[int],
                    sleep: fx.Constexpr[int]):
    """One prefetched collector wave; no LDS reduction inside the poll loop."""
    tid, bid = fx.thread_idx.x, fx.block_idx.x
    sb = view(state)
    _dev_release()
    fx.gpu.barrier()
    if (bid < participants) & (tid == 0):
        store(sb, flags + bid, ticket, cache_modifier=CPOL_DEV)
    if (bid == 0) & (tid < 32):
        pending = fx.Int32(1)
        while pending != 0:
            _dev_acquire()
            loaded = []
            for part in range_constexpr((participants + 31) // 32):
                index = part * 32 + tid
                loaded.append(load(sb, flags + index, cache_modifier=CPOL_DEV))
            pending = fx.Int32(0)
            for part in range_constexpr(len(loaded)):
                index = part * 32 + tid
                if index < participants:
                    pending = pending | fx.Int32(fx.Int32(loaded[part]) != ticket)
            for shift in range_constexpr(5):
                pending = pending | fx.gpu.shuffle_xor(pending, 1 << shift, 32)
            pending = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, pending))
            if pending != 0:
                # FlyDSL has no typed sleep wrapper. Only the collector wave
                # polls; every participating WG is resident by launch contract.
                fx.rocdl.s_sleep(sleep)
        if tid == 0:
            store(sb, gate, ticket, cache_modifier=CPOL_DEV)
    if tid < 32:
        _dev_acquire()
        ready = fx.Int32(load(sb, gate, cache_modifier=CPOL_DEV))
        ready = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, ready))
        while ready != ticket:
            fx.rocdl.s_sleep(sleep)
            _dev_acquire()
            ready = fx.Int32(load(sb, gate, cache_modifier=CPOL_DEV))
            ready = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, ready))
    fx.gpu.barrier()
    _dev_acquire()


@flyc.jit
def prefix_after_producers(state: fx.Pointer, ticket: fx.Int32,
                            flags: fx.Constexpr[int], participants: fx.Constexpr[int],
                            prefix_workers: fx.Constexpr[int], gate: fx.Constexpr[int],
                            sleep: fx.Constexpr[int]):
    """Only prefix WGs wait for histograms; pack WGs wait for prefix later.

    Producer flags publish all DEV bucket/histogram stores. Each resident
    prefix worker observes every producer before reading any histogram.
    The following ordinary prefix rendezvous still protects all pack reads.
    """
    tid, bid = fx.thread_idx.x, fx.block_idx.x
    sb = view(state)
    if bid < participants:
        _dev_release()
        stage_barrier(True)
        if tid == 0:
            store(sb, flags + bid, ticket, cache_modifier=CPOL_DEV)
    if bid < prefix_workers:
        if tid < 32:
            pending = fx.Int32(1)
            while pending != 0:
                _dev_acquire()
                values = []
                for part in range_constexpr((participants + 31) // 32):
                    values.append(load(sb, flags + part * 32 + tid, cache_modifier=CPOL_DEV))
                pending = fx.Int32(0)
                for part in range_constexpr(len(values)):
                    if part * 32 + tid < participants:
                        pending = pending | fx.Int32(fx.Int32(values[part]) != ticket)
                for shift in range_constexpr(5):
                    pending = pending | fx.gpu.shuffle_xor(pending, 1 << shift, 32)
                # FlyDSL 0.5 has no typed readfirstlane or sleep. All
                # publishers are resident by the cooperative launch contract.
                pending = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, pending))
                if pending != 0:
                    fx.rocdl.s_sleep(sleep)
            if (bid == 0) & (tid == 0):
                # Keep the serial-replay state contract. Pack consumers do
                # not consult this gate; they observe the later prefix gate.
                store(sb, gate, ticket, cache_modifier=CPOL_DEV)
        stage_barrier(True)
        _dev_acquire()


@flyc.jit
def scan_prefix_wg(histogram: fx.Pointer, prefix: fx.Pointer,
                   counts: fx.Pointer, cursors: fx.Pointer, temporary: fx.Pointer,
                   expert: fx.Int32, chunks: fx.Constexpr[int],
                   experts: fx.Constexpr[int], threads: fx.Constexpr[int],
                   histogram_transposed: fx.Constexpr[bool] = False):
    """One expert per WG; chunk waves are scanned in parallel."""
    tid = fx.thread_idx.x
    hb, pb = view(histogram), view(prefix)
    loaded = []
    for part in range_constexpr((chunks + threads - 1) // threads):
        chunk = part * threads + tid
        offset = (expert * chunks + fx.min(chunk, chunks - 1) if const_expr(histogram_transposed)
                  else fx.min(chunk, chunks - 1) * experts + expert)
        loaded.append(load(hb, offset, cache_modifier=CPOL_DEV))
    for part in range_constexpr(len(loaded)):
        chunk = part * threads + tid
        if chunk < chunks:
            fx.ptr_store(fx.Int32(loaded[part]), temporary + chunk)
    fx.gpu.barrier()
    _scan_histogram_waves(temporary, chunks, threads)
    for part in range_constexpr((chunks + threads - 1) // threads):
        chunk = part * threads + tid
        if chunk < chunks:
            store(pb, expert * chunks + chunk, fx.Int32(temporary[chunk]), cache_modifier=CPOL_DEV)
    if tid == 0:
        total = fx.Int32(temporary[chunks - 1])
        store(view(counts), expert, total, cache_modifier=CPOL_DEV)
        store(view(cursors), expert, total, cache_modifier=CPOL_DEV)


@flyc.jit
def scan_prefix_wave(histogram: fx.Pointer, prefix: fx.Pointer,
                     counts: fx.Pointer, cursors: fx.Pointer,
                     chunks: fx.Constexpr[int], experts: fx.Constexpr[int],
                     threads: fx.Constexpr[int], histogram_transposed: fx.Constexpr[bool] = False,
                     block_base: fx.Constexpr[int] = 0):
    """Original expert-per-wave prefix, kept as the isolated control."""
    tid = fx.thread_idx.x
    expert = (fx.block_idx.x - block_base) * (threads // 32) + tid // 32
    lane = tid % 32
    hb, pb = view(histogram), view(prefix)
    carry = fx.Int32(0)
    for batch in range_constexpr((chunks + 31) // 32):
        chunk = batch * 32 + lane
        amount = fx.Int32(0)
        if chunk < chunks:
            offset = expert * chunks + chunk if const_expr(histogram_transposed) else chunk * experts + expert
            amount = fx.Int32(load(hb, offset, cache_modifier=CPOL_DEV))
        subtotal = amount
        for shift in range_constexpr(5):
            earlier = fx.gpu.shuffle_up(subtotal, 1 << shift, 32)
            subtotal = subtotal + (lane >= 1 << shift).select(earlier, 0)
        subtotal = subtotal + carry
        if chunk < chunks:
            store(pb, expert * chunks + chunk, subtotal, cache_modifier=CPOL_DEV)
        carry = fx.gpu.shuffle_idx(subtotal, 31, 32)
    if lane == 31:
        store(view(counts), expert, carry, cache_modifier=CPOL_DEV)
        store(view(cursors), expert, carry, cache_modifier=CPOL_DEV)


def build_route_cooperative(*, rank, world, tokens, hidden, capacity,
                            experts=64, route_k=8, workers=256, threads=256,
                            pack_batch=4, tdm_pad=4, output_group=4,
                            input_mode="async", output_cpol=23,
                            count_vector=4, count_prefetch=1,
                            diagnostic_stage=3, poll_sleep=1, k_parts=1, copy_mode="staged",
                            prefix_mode="wave", wave_barrier=False, compact_bucket=False,
                            input_cpol=22, histogram_transposed=False, copy_rows=16,
                            writeback_output=False, map_stage=False, collector_offsets=False,
                            producer_chunks=None, bucket_in_registers=False, vector_inverse=False,
                            lds_only_barriers=False, global_tasks=False,
                            expert_interleave=False, record_stages=False,
                            scale_async=False, compact_scales=False, vector_scales=False,
                            input_prefetch=False, prefetch_policy=18,
                            prefetch_divisor=1, prefetch_reverse=True,
                            source_neighbors=0, direct_tile_group=1,
                            async_scalar_group=0, gather_block_words=64,
                            bounded_output="vmem", output_fence=False, inline_query="ballot",
                            inline_maps=False, register_compact=False, direct_reserved=False,
                            pipeline_vector_scales=False, tensor_output_warps=1,
                            early_prefix=False, pipeline_input_warps=0,
                            prefix_register_scan=False, pipeline_unroll_stages=False,
                            pipeline_unsigned_output=False, pipeline_skip_padding=False,
                            private_input_cache=False, block_unroll_stages=False,
                            block_unsigned_output=False, block_reuse_at_source=False,
                            source_lifting=False, register_scale_copy=False,
                            bounded_gather_rows=0, register_scale_warps=0,
                            ready_pipeline_unroll=False, ready_pipeline_live_input=False,
                            producer_histogram_groups=0, prefix_publisher_wait=False,
                            offsets_lds_barriers=False, early_input_maps=False,
                            source_window=0, prefix_group=0, output_banks=1,
                            output_bank_address=False, range_tasks=False,
                            expert_group=1, overlap_prefix=False, q_then_s_input=False,
                            producer_maps=False, expert_ranges=False, overlap_collector=False,
                            source_radix=2, compact_private_delta=False,
                            compact_offsets_expert_major=True, radix_vector_probes=False,
                            radix_reuse_before=False, radix_copyatom_probes=False,
                            radix_packed_prefix=False, live_double_buffer=0,
                            live_vector_scales=False, register_payload_group=0,
                            apre_tensor_output=False, tensor_input_warps=8,
                            tensor_transpose_group=1, tensor_stage_rows=32,
                            inline_radix_input=False, inline_radix_defer_maps=True,
                            async_live_group=0, payload_block_words=0,
                            immediate_payload_group=0, compile_waves_per_eu=0,
                            wave_owned_input="", named_group_threads=0,
                            producer_route_init=0, padding_pipeline=False,
                            padding_pipeline_lookahead=2, stage_tail_banks=0,
                            large_async_group=0, named_banked_output=False,
                            prefix_publisher_only=False, prefix_lds_join=False,
                            offsets_one_wave=False, block_load_words=0,
                            block_load_scale_warps=4, block_load_backend="block",
                            register_stage_rows=0, register_stage_keep=False,
                            register_stage_scale_warps=4, register_stage_v2=False,
                            register_stage_tdm_scales=False, register_stage_current_banks=False,
                            lane_gather_rows=0, role_banks_warps=0, role_banks_gather=0,
                            role_banks_sleep=1, role_banks_early=True,
                            role_banks_ballot=False, role_banks_output=1,
                            role_banks_full_stripes=False,
                            live_window_mode=-1, live_window_scale_first=False,
                            live_window_counted=False, live_window_uniform_wait=False,
                            half_tile_staging=False, output_lds_lookahead=0,
                            prefix_maps_lanes=0, range_slice_hidden=0,
                            packed_input_vmem=False, replicated_prefix=False,
                            replicated_prefix_prefetch=4, payload_scale_mode=0,
                            atomic_bucket_shards=0, atomic_bucket_publisher_only=True,
                            input_m32_prefetch=0, input_prefetch_rows=32,
                            atomic_bucket_dev_ack=False, async_input_grouped_rows=0,
                            replicated_prefix_scan_mode=0, replicated_prefix_vector_load=False,
                            async_input_payload_layout=0, wave_row_slice_hidden=0,
                            wave_row_slice_swizzled=False, wave_full_rows=0,
                            wave_full_swizzled=False, atomic_bucket_prefix=False,
                            async_output_block_words=0, async_output_block_tiles=2,
                            async_named_groups=False, producer_deferred_slots=False,
                            producer_unconditional_slots=False,
                            async_named_cohort_rows=16, async_named_double_buffer=False,
                            live_register_rows=0, live_register_group=4,
                            live_register_scale_staging=False,
                            radix_source_wholewave=False,
                            radix_source_live_specialization=False,
                            async_named_prefetch=False, async_named_prefetch_tail=0,
                            async_named_prefetch_threads=256, async_named_prefetch_carry=False,
                            async_named_source_mode=0, deferred_histogram_early=False,
                            deferred_histogram_copy_collector=False,
                            async_named_split_prefetch=0,
                            async_named_live_prefix=False, async_named_zero_padding=False,
                            async_named_payload_layout=0, async_named_source_planning=0,
                            deferred_histogram_reader_group=0, async_named_fine=False,
                            async_named_fine_wg=False, async_named_fine_packet=0,
                            async_named_fine_packet_group=2, async_named_fine_packet_shuffle=False,
                            replicated_prefix_shared=False, async_named_input_tdm=False,
                            async_named_roles=0, async_named_role_tdm=False,
                            replicated_prefix_shared_direct=0, async_named_roles_split=False,
                            async_named_role_cohorts=1, async_named_role_output_banks=0,
                            async_named_role_buffered=False,
                            source_ready_scope=0, source_ready_vector=1,
                            async_named_role_half_buffered=False,
                            async_named_direct_packets=0,
                            async_named_packed_tdm=0, async_named_direct_banks=0,
                            async_named_register_scale=False,
                            async_named_direct_allrows=False,
                            async_named_double_buffer_fullwave=False,
                            async_named_uniform_m16=0, copy_task_order=0,
                            async_named_role_output_async=0,
                            async_named_role_native_ready=0,
                            async_named_native_prefetch_width=0,
                            async_named_input_gvs=False, padding_gvs_group=0,
                            async_named_register_prefetch=0,
                            async_named_register_output_group=4,
                            async_named_register_prefetch_wg=False,
                            async_named_apre_tensor_output=0,
                            async_named_apre_tensor_group=4,
                            async_named_padded_tdm_output_warps=0):
    """Return one cooperative launch and exact, replay-safe workspace sizes."""
    integers = (rank, world, tokens, hidden, capacity, experts, route_k,
                workers, threads, pack_batch, tdm_pad, output_group,
                output_cpol, count_vector, count_prefetch, diagnostic_stage, poll_sleep,
                k_parts, input_cpol, copy_rows, range_slice_hidden)
    if any(not isinstance(value, int) for value in integers):
        raise TypeError("cooperative dimensions must be integers")
    replicated_async_input = replicated_prefix and input_mode == "async"
    fine_replicated_prefix = (replicated_prefix and copy_rows == 16
                              and threads == 256 and workers in (512, 768, 1024))
    if not isinstance(async_named_fine, bool):
        raise TypeError("fine named scheduling must be a boolean")
    if not isinstance(async_named_fine_wg, bool) or (async_named_fine_wg and not async_named_fine):
        raise ValueError("whole-WG joins require the isolated single-bank fine path")
    if (not isinstance(async_named_fine_packet, int) or async_named_fine_packet not in (0, 4, 8)
            or async_named_fine_packet_group not in (2, 4)
            or (async_named_fine_packet and (not async_named_fine or async_named_fine_wg))):
        raise ValueError("direct fine packets require the isolated resident M16 source plan")
    if (not isinstance(async_named_fine_packet_shuffle, bool)
            or (async_named_fine_packet_shuffle and not async_named_fine_packet)):
        raise ValueError("packet lane ownership transpose requires the isolated fine packets")
    if (not isinstance(source_ready_scope, int) or source_ready_scope not in (0, 1, 2)
            or source_ready_vector not in (1, 4)
            or (not source_ready_scope and source_ready_vector != 1)):
        raise ValueError("source readiness requires scope0/1/2 and aligned vector1/4")
    if source_ready_scope and (
            not expert_ranges or not replicated_prefix or not deferred_histogram_early
            or producer_chunks != 64 or source_radix != 8 or threads != 512
            or workers != 512 or not producer_deferred_slots or not atomic_bucket_dev_ack
            or atomic_bucket_shards != 4 or async_named_source_planning
            or inline_radix_input or producer_maps or prefix_maps_lanes
            or compact_private_delta or range_slice_hidden or half_tile_staging
            or named_group_threads or wave_owned_input or range_tasks):
        raise ValueError("selective source readiness requires the complete C64 DEV producer contract")
    if (not isinstance(async_named_role_half_buffered, bool)
            or (async_named_role_half_buffered and (
                not async_named_roles_split or async_named_roles != 4
                or async_named_role_tdm or async_named_role_cohorts != 1
                or async_named_role_buffered or hidden % 1024 or tdm_pad not in (4, 8, 16)))):
        raise ValueError("buffered M8 roles require two independent4+4-wave cohorts and pad4/8/16")
    if (not isinstance(async_named_direct_packets, int)
            or async_named_direct_packets not in (0, 1, 2, 4)
            or (async_named_direct_packets and (
                not async_named_groups or not async_named_live_prefix
                or async_named_cohort_rows != 16 or workers != 512 or threads != 512
                or copy_rows != 32 or producer_chunks != 64 or hidden % 1024
                or not expert_ranges or async_named_double_buffer or async_named_prefetch
                or async_named_fine or async_named_fine_packet or async_named_roles
                or async_named_split_prefetch or async_named_source_mode
                or async_named_source_planning or async_named_payload_layout
                or async_named_input_tdm or live_register_rows))):
        raise ValueError("direct M16 packets require the isolated complete-live resident source plan")
    if (not isinstance(async_named_register_scale, bool)
            or (async_named_register_scale and not async_named_direct_packets)):
        raise ValueError("register ScaleA requires the complete-live M16 direct packets")
    if (not isinstance(async_named_packed_tdm, int)
            or async_named_packed_tdm not in (0, 1, 2, 4)
            or (async_named_packed_tdm and (
                not async_named_groups or not async_named_live_prefix
                or async_named_cohort_rows != 16 or workers != 512 or threads != 512
                or copy_rows != 32 or producer_chunks != 64 or hidden % 1024
                or capacity % 16 or not expert_ranges or async_named_direct_packets
                or async_named_double_buffer or async_named_prefetch or async_named_fine
                or async_named_fine_packet or async_named_roles or async_named_split_prefetch
                or async_named_source_mode or async_named_source_planning
                or async_named_payload_layout or async_named_input_tdm or live_register_rows))):
        raise ValueError("packed M16 TDM output requires the isolated complete-live resident source plan")
    if (not isinstance(async_named_direct_banks, int)
            or async_named_direct_banks not in (0, 1, 2, 4, 8)
            or (async_named_direct_banks and not async_named_direct_packets)):
        raise ValueError("short direct output banks require the isolated complete M16 register copier")
    if (not isinstance(async_named_direct_allrows, bool)
            or (async_named_direct_allrows and (
                not async_named_direct_packets or not async_named_register_scale
                or threads != 512 or copy_rows != 32 or hidden % 1024
                or not expert_ranges or async_named_source_planning
                or block_load_words or register_stage_rows or lane_gather_rows
                or role_banks_warps or half_tile_staging or range_slice_hidden
                or wave_row_slice_hidden or wave_full_rows))):
        raise ValueError("all-row register packets require the isolated guarded M16 source plan")
    if (not isinstance(async_named_double_buffer_fullwave, bool)
            or (async_named_double_buffer_fullwave and (
                not async_named_double_buffer
                or not ((threads == 512 and workers == 512 and copy_rows == 32)
                        or (async_named_fine and fine_replicated_prefix))
                or hidden % 1024 or async_named_direct_allrows))):
        raise ValueError("full-wave M8 input requires the complete-live resident pipeline")
    if (not isinstance(async_named_uniform_m16, int)
            or async_named_uniform_m16 not in (0, 1, 2)
            or (async_named_uniform_m16 and (
                not async_named_groups or not async_named_live_prefix
                or async_named_cohort_rows != 16 or threads != 512 or workers != 512
                or copy_rows != 32 or hidden % 1024 or not expert_ranges
                or async_named_double_buffer or async_named_input_tdm
                or async_named_direct_packets or async_named_packed_tdm
                or async_named_prefetch or async_named_split_prefetch
                or async_named_roles or async_named_fine or live_register_rows
                or async_named_source_planning or async_named_source_mode
                or async_named_payload_layout))):
        raise ValueError("uniform M16 rows require the retained full-live named copier")
    if (not isinstance(copy_task_order, int) or copy_task_order not in (0, 1, 2, 3, 4, 5, 6)
            or (copy_task_order and (
                experts != 64 or producer_chunks != 64 or route_k != 8
                or workers != 512 or threads != 512 or copy_rows != 32
                or not expert_ranges or not replicated_prefix or not async_named_groups
                or replicated_prefix_scan_mode != 2 or replicated_prefix_vector_load
                or replicated_prefix_shared or atomic_bucket_prefix
                or global_tasks or expert_interleave or expert_group != 1
                or range_slice_hidden or k_parts != 1 or map_stage or producer_maps
                or prefix_maps_lanes or range_tasks))):
        raise ValueError("copy task order requires isolated C64/E64/W512 narrow private headers")
    if (not isinstance(async_named_role_output_async, int)
            or async_named_role_output_async not in (0, 1, 2, 3, 4, 5, 6)
            or (async_named_role_output_async and (
                not async_named_role_buffered or not async_named_roles_split
                or async_named_roles not in (4, 8, 12) or async_named_role_cohorts != 1
                or async_named_role_half_buffered or async_named_uniform_m16
                or async_named_role_tdm or hidden % 1024
                or workers != 512 or threads != 512 or copy_rows != 32
                or producer_chunks != 64 or not async_named_live_prefix))):
        raise ValueError("role ASYNC output requires guarded input/output roles and protected M16 banks")
    if (not isinstance(async_named_role_native_ready, int)
            or async_named_role_native_ready not in (0, 21, 28, 29, 31)
            or (async_named_role_native_ready and (
                not async_named_role_buffered or not async_named_roles_split
                or async_named_roles != 8 or async_named_role_output_async not in (0, 1, 2)
                or async_named_role_tdm or not async_named_live_prefix
                or workers != 512 or threads != 512 or copy_rows != 32))):
        raise ValueError("native-ready requires audited input8/output8 M16 banks and observed phase width")
    if (not isinstance(async_named_native_prefetch_width, int)
            or async_named_native_prefetch_width not in (0, 21, 28, 29, 31)
            or (async_named_native_prefetch_width and (
                not async_named_groups or not async_named_live_prefix
                or async_named_roles or async_named_prefetch or async_named_uniform_m16
                or async_named_input_tdm or async_named_role_native_ready
                or workers != 512 or threads != 512 or copy_rows != 32
                or hidden % 1024 or input_mode != "async"))):
        raise ValueError("whole-WG native prefetch requires complete M32 source plans and observed phase width")
    if (not isinstance(async_named_input_gvs, int)
            or async_named_input_gvs not in (0, 1, 2, 3)
            or (async_named_input_gvs and (
                not async_named_groups or not async_named_live_prefix
                or async_named_roles or async_named_prefetch or async_named_uniform_m16
                or async_named_input_tdm or async_named_role_native_ready
                or async_named_native_prefetch_width or async_named_double_buffer
                or workers != 512 or threads != 512 or copy_rows != 32
                or hidden % 1024 or hidden > 7168 or input_mode != "async"
                or world * tokens * (hidden // 2) > 2**32))):
        raise ValueError("GVS input requires guarded M16 cohorts and unsigned32 byte offsets")
    if (not isinstance(padding_gvs_group, int)
            or padding_gvs_group not in (0, 1, 4, 14)
            or (padding_gvs_group and (
                not async_named_zero_padding or not async_named_groups
                or not async_named_live_prefix or not expert_ranges
                or workers != 512 or threads != 512 or copy_rows != 32
                or hidden % 1024 or hidden > 7168 or output_cpol not in (16, 17)))):
        raise ValueError("padding GVS requires the retained owned M32 zero-payload path")
    if (not isinstance(async_named_register_prefetch_wg, bool)
            or (async_named_register_prefetch_wg and not async_named_register_prefetch)):
        raise ValueError("WG register prefetch requires the complete guarded live-prefix path")
    if (not isinstance(async_named_register_prefetch, int)
            or async_named_register_prefetch not in (0, 1, 2, 3)
            or not isinstance(async_named_register_output_group, int)
            or async_named_register_output_group not in (1, 2, 4, 7, 14)
            or (async_named_register_prefetch and (
                not async_named_groups or not async_named_live_prefix
                or not async_named_zero_padding or not async_named_prefetch
                or async_named_cohort_rows != 16
                or async_named_prefetch_threads != (512 if async_named_register_prefetch_wg else 256)
                or async_named_prefetch_tail or async_named_prefetch_carry
                or workers != 512 or threads != 512 or copy_rows != 32
                or producer_chunks != 64 or not expert_ranges or global_tasks
                or expert_interleave or range_tasks or input_mode != "async"
                or hidden % 1024 or hidden > 7168 or output_cpol not in (16, 17)
                or world * tokens * (hidden // 2) > 2**32
                or async_named_roles or async_named_roles_split
                or async_named_double_buffer or async_named_double_buffer_fullwave
                or async_named_uniform_m16 or async_named_direct_packets
                or async_named_packed_tdm or async_named_direct_allrows
                or async_named_input_tdm or async_named_input_gvs
                or async_named_role_native_ready or async_named_native_prefetch_width
                or async_named_source_mode or async_named_source_planning
                or async_named_payload_layout or async_named_split_prefetch
                or async_named_fine or async_named_fine_packet or live_register_rows
                or padding_gvs_group))):
        raise ValueError("register prefetch requires two guarded live-M16 cohorts and the original M32 fallback")
    if (not isinstance(async_named_apre_tensor_output, int)
            or async_named_apre_tensor_output not in (0, 1, 3)
            or not isinstance(async_named_apre_tensor_group, int)
            or async_named_apre_tensor_group not in (1, 2, 4, 7)
            or (async_named_apre_tensor_output and (
                not async_named_groups or not async_named_live_prefix
                or not async_named_zero_padding or not expert_ranges
                or workers != 512 or threads != 512 or copy_rows != 32
                or producer_chunks != 64 or experts != 64 or route_k != 8
                or world != 4 or hidden % 1024 or hidden > 7168
                or tdm_pad != 4 or input_mode != "async" or output_cpol not in (16, 17)
                or world * tokens * (hidden // 2) > 2**32
                or global_tasks or expert_interleave or range_tasks
                or async_named_prefetch or async_named_register_prefetch
                or async_named_roles or async_named_roles_split
                or async_named_double_buffer or async_named_double_buffer_fullwave
                or async_named_uniform_m16 or async_named_direct_packets
                or async_named_packed_tdm or async_named_direct_allrows
                or async_named_input_tdm or async_named_input_gvs
                or async_named_role_native_ready or async_named_native_prefetch_width
                or async_named_source_mode or async_named_source_planning
                or async_named_payload_layout or async_named_split_prefetch
                or async_named_fine or async_named_fine_packet or live_register_rows
                or padding_gvs_group))):
        raise ValueError("ASYNC/APRE Tensor output requires guarded live M16 banks and the original M32 fallback")
    if (not isinstance(async_named_padded_tdm_output_warps, int)
            or async_named_padded_tdm_output_warps not in (0, 4, 8)
            or (async_named_padded_tdm_output_warps and (
                not async_named_groups or not async_named_live_prefix
                or not async_named_zero_padding or not expert_ranges
                or workers != 512 or threads != 512 or copy_rows != 32
                or producer_chunks != 64 or experts != 64 or route_k != 8
                or world != 4 or hidden % 1024 or hidden > 7168
                or tdm_pad != 4 or input_mode != "async" or output_cpol not in (16, 17)
                or global_tasks or expert_interleave or range_tasks
                or async_named_apre_tensor_output
                or async_named_prefetch or async_named_register_prefetch
                or async_named_roles or async_named_roles_split
                or async_named_double_buffer or async_named_double_buffer_fullwave
                or async_named_uniform_m16 or async_named_direct_packets
                or async_named_packed_tdm or async_named_direct_allrows
                or async_named_input_tdm or async_named_input_gvs
                or async_named_role_native_ready or async_named_native_prefetch_width
                or async_named_source_mode or async_named_source_planning
                or async_named_payload_layout or async_named_split_prefetch
                or async_named_fine or async_named_fine_packet or live_register_rows
                or padding_gvs_group))):
        raise ValueError("padded TDM banks require guarded live M16 and the original M32 fallback")
    shared_large = replicated_prefix_shared and producer_chunks in (128, 256)
    if (not isinstance(async_named_roles_split, bool)
            or (async_named_roles_split and not async_named_roles)):
        raise ValueError("one-sided named arrivals require the guarded input/output role path")
    if (not isinstance(async_named_role_output_banks, int)
            or async_named_role_output_banks not in (0, 1, 2, 4, 8)
            or (async_named_role_output_banks and not async_named_roles_split)):
        raise ValueError("role output banks require the isolated one-sided M16 copier")
    if (not isinstance(async_named_role_buffered, bool)
            or (async_named_role_buffered and (
                not async_named_roles_split or async_named_role_cohorts != 1))):
        raise ValueError("buffered roles require two disjoint banks in the isolated 512-thread path")
    if (not isinstance(async_named_role_cohorts, int)
            or async_named_role_cohorts not in (1, 2)
            or (async_named_role_cohorts == 2 and (
                not async_named_roles_split or async_named_roles not in (2, 4)
                or async_named_role_tdm))):
        raise ValueError("two named role cohorts require disjoint live-M16 ASYNC banks")
    if (not isinstance(replicated_prefix_shared_direct, int)
            or replicated_prefix_shared_direct not in (0, 1, 2)
            or (replicated_prefix_shared_direct and (
                not replicated_prefix_shared or producer_chunks != 64
                or threads != 512 or workers != 512 or copy_rows != 32
                or not expert_ranges or global_tasks or expert_interleave
                or range_tasks or not async_named_groups or not deferred_histogram_early))):
        raise ValueError("expert-local shared headers require fixed resident C64/E64 ranges")
    if (not isinstance(async_named_roles, int) or async_named_roles not in (0, 2, 4, 8, 12)
            or (async_named_roles == 12 and not async_named_role_output_async)
            or (async_named_roles == 2 and async_named_role_cohorts != 2)
            or not isinstance(async_named_role_tdm, bool)
            or (async_named_role_tdm and not async_named_roles)
            or (async_named_roles and (not async_named_groups
                or not async_named_live_prefix or async_named_cohort_rows != 16
                or workers != 512 or threads != 512 or copy_rows != 32
                or producer_chunks != 64 or hidden % 1024
                or async_named_double_buffer or async_named_prefetch
                or async_named_fine or async_named_fine_packet
                or async_named_split_prefetch or async_named_source_mode
                or async_named_source_planning or async_named_payload_layout
                or async_named_input_tdm or live_register_rows))):
        raise ValueError("independent named roles require the isolated resident live-M16 schedule")
    if (not isinstance(async_named_input_tdm, bool) or (async_named_input_tdm and (
            not async_named_groups or threads != 512 or workers != 512
            or copy_rows != 32 or producer_chunks != 64 or hidden % 1024
            or async_named_fine or async_named_double_buffer or async_named_prefetch
            or async_named_split_prefetch or async_named_source_mode
            or async_named_source_planning or async_named_payload_layout
            or live_register_rows or async_named_cohort_rows != 16))):
        raise ValueError("named TDM input requires the isolated full-live resident M16 cohorts")
    if (not isinstance(replicated_prefix_shared, bool) or (replicated_prefix_shared and (
            not replicated_prefix
            or replicated_prefix_scan_mode != (0 if shared_large else 2)
            or replicated_prefix_vector_load or producer_chunks not in (64, 128, 256)
            or not deferred_histogram_early or atomic_bucket_prefix
            or deferred_histogram_reader_group))):
        raise ValueError("shared headers require complete C64/128/256 early histograms and audited resident leaders")
    if async_named_fine and (
            not fine_replicated_prefix or not async_named_groups
            or (producer_chunks != 64 and not shared_large)
            or (async_named_cohort_rows != 16 and not async_named_double_buffer_fullwave)
            or (async_named_double_buffer and not async_named_double_buffer_fullwave)
            or async_named_prefetch
            or async_named_split_prefetch or async_named_source_mode
            or async_named_source_planning or async_named_payload_layout
            or live_register_rows or not deferred_histogram_early
            or replicated_prefix_vector_load):
        raise ValueError("fine named scheduling requires isolated resident M16/C64 early-histogram workgroups")
    row_sliced_replicated_prefix = (replicated_prefix and wave_row_slice_hidden
                                    and copy_rows == 32 and threads == 512
                                    and workers in (512, 768, 1024))
    full_wave_replicated_prefix = (replicated_prefix and wave_full_rows
                                    and copy_rows == 32 and threads in (256, 512)
                                    and workers in (256, 512))
    if (not isinstance(wave_full_rows, int) or wave_full_rows not in (0, 4, 8)
            or not isinstance(wave_full_swizzled, bool)
            or (wave_full_swizzled and not wave_full_rows)):
        raise ValueError("invalid complete-K private wave-row schedule")
    if wave_full_rows and (
            not full_wave_replicated_prefix or producer_chunks != 64
            or input_mode != "async" or hidden % 1024 or pack_batch != 16
            or async_input_grouped_rows or async_input_payload_layout
            or wave_row_slice_hidden or input_m32_prefetch
            or scale_async or compact_scales or register_scale_copy):
        raise ValueError("complete-K wave rows require isolated resident C64 source plans")
    if (not isinstance(wave_row_slice_hidden, int) or wave_row_slice_hidden not in (0, 512, 1024)
            or not isinstance(wave_row_slice_swizzled, bool)
            or (wave_row_slice_swizzled and not wave_row_slice_hidden)):
        raise ValueError("invalid isolated wave-row K-slice schedule")
    if wave_row_slice_hidden and (
            not row_sliced_replicated_prefix or producer_chunks != 64 or input_mode != "async"
            or hidden % wave_row_slice_hidden or pack_batch != 16
            or async_input_grouped_rows or async_input_payload_layout
            or input_m32_prefetch or scale_async or compact_scales
            or register_scale_copy):
        raise ValueError("wave-row slices require complete resident C64/M32 async source plans")
    if replicated_async_input and input_m32_prefetch:
        raise ValueError("replicated async input uses the original complete-M32 single bank")
    if (not isinstance(async_input_grouped_rows, int)
            or async_input_grouped_rows not in (0, 2, 4)):
        raise ValueError("invalid complete-live async input row grouping")
    if async_input_grouped_rows and (not replicated_async_input
            or copy_rows not in (16, 32) or threads != copy_rows * 16
            or hidden % 1024 or payload_scale_mode not in (1, 7)
            or input_m32_prefetch or output_lds_lookahead < 1
            or scale_async or compact_scales or register_scale_copy):
        raise ValueError("grouped async input requires complete live replicated M16/M32 stages")
    if (not isinstance(async_input_payload_layout, int) or async_input_payload_layout not in (0, 1, 2)
            or (async_input_payload_layout and not async_input_grouped_rows)):
        raise ValueError("async input LDS layouts require the complete-live grouped copier")
    if (not isinstance(replicated_prefix_scan_mode, int) or replicated_prefix_scan_mode not in (0, 1, 2)
            or not isinstance(replicated_prefix_vector_load, bool)):
        raise ValueError("invalid isolated private-prefix scan/load schedule")
    if not isinstance(compile_waves_per_eu, int) or not 0 <= compile_waves_per_eu <= 16:
        raise ValueError("invalid isolated waves-per-EU hint")
    if any(not isinstance(value, bool) for value in
           (prefix_publisher_only, prefix_lds_join, offsets_one_wave)):
        raise TypeError("isolated prefix handshake options must be booleans")
    if (prefix_publisher_only or prefix_lds_join) and (
            not wave_barrier or not overlap_prefix or overlap_collector
            or collector_offsets or prefix_publisher_wait or private_input_cache
            or map_stage or producer_maps or direct_reserved or input_prefetch
            or early_input_maps):
        raise ValueError("scoped prefix handshake requires the disjoint producer/prefix path")
    if register_stage_rows not in (0, 16, 32) or not isinstance(register_stage_keep, bool):
        raise ValueError("invalid isolated payload register stage")
    if register_stage_scale_warps not in (1, 2, 4, 8):
        raise ValueError("invalid direct scale-copy wave quota")
    if register_stage_keep and not register_stage_rows:
        raise ValueError("register stage retention requires an enabled register stage")
    if any(not isinstance(value, bool) for value in (register_stage_v2,
            register_stage_tdm_scales, register_stage_current_banks)):
        raise ValueError("register stage v2 options must be booleans")
    if register_stage_v2 and (register_stage_rows != 16 or register_stage_keep):
        raise ValueError("register stage v2 requires M16 and no old-stage loop retention")
    if (register_stage_tdm_scales or register_stage_current_banks) and not register_stage_v2:
        raise ValueError("v2 ScaleA/operand banks require the v2 copier")
    if register_stage_rows and (
            not expert_ranges or copy_mode != "blocks" or copy_rows != 32
            or threads not in (256, 512) or k_parts != 1 or not vector_scales
            or not lds_only_barriers or 16 * (hidden // 32) % threads
            or threads // 32 < register_stage_scale_warps
            or any((block_load_words, live_double_buffer, apre_tensor_output,
                    padding_pipeline, named_group_threads, wave_owned_input,
                    inline_radix_input, stage_tail_banks, large_async_group,
                    register_payload_group, payload_block_words, immediate_payload_group,
                    producer_maps, compact_private_delta, radix_vector_probes,
                    radix_reuse_before, radix_copyatom_probes, radix_packed_prefix))):
        raise ValueError("register stages require immutable full-K plans and M32 worker ranges")
    if offsets_one_wave and (experts != 64 or collector_offsets
            or overlap_collector or not lds_only_barriers):
        raise ValueError("one-wave offsets require E64 and private LDS offsets")
    if block_load_backend not in ("block", "vector"):
        raise ValueError("invalid isolated register input backend")
    if block_load_words and private_input_cache and overlap_prefix:
        raise ValueError("private block input requires the all-WG acquire completion gate")
    if block_load_words not in (0, 8, 16, 32) or block_load_scale_warps not in (1, 2, 4, 8):
        raise ValueError("invalid isolated block-load fragment or scale wave quota")
    if block_load_words and (
            not expert_ranges or copy_mode != "blocks" or copy_rows != 32
            or threads not in (256, 512) or hidden % (8 * block_load_words)
            or not vector_scales or not lds_only_barriers or k_parts != 1
            or threads // 32 < block_load_scale_warps
            or any((live_double_buffer, apre_tensor_output, padding_pipeline,
                    named_group_threads, wave_owned_input, inline_radix_input,
                    stage_tail_banks, large_async_group, register_payload_group,
                    payload_block_words, immediate_payload_group, producer_maps,
                    compact_private_delta, radix_vector_probes, radix_reuse_before,
                    radix_copyatom_probes, radix_packed_prefix))):
        raise ValueError("block loads require immutable full-K M256 plans with M32 scale groups")
    if wave_owned_input not in ("", "async", "tdm"):
        raise ValueError("invalid wave-private input path")
    if named_group_threads and (named_group_threads not in (128, 256)
            or threads != 2 * named_group_threads or not expert_ranges
            or copy_mode != "blocks" or copy_rows != 32 or k_parts != 1
            or wave_owned_input or live_double_buffer or apre_tensor_output
            or inline_radix_input or register_payload_group or payload_block_words
            or immediate_payload_group or register_scale_copy or bounded_gather_rows
            or scale_async or compact_scales or not vector_scales):
        raise ValueError("named subgroups require two full-row M16 banks and the direct vector-scale path")
    if wave_owned_input and (not expert_ranges or copy_mode != "blocks" or copy_rows != 16
            or k_parts != 1 or threads != 256 or live_double_buffer or apre_tensor_output
            or inline_radix_input or register_payload_group or payload_block_words
            or immediate_payload_group or register_scale_copy or bounded_gather_rows
            or compact_private_delta or radix_packed_prefix):
        raise ValueError("wave-private stages require the direct full-K M16 expert-range path")
    if experts != 64 or world < 1 or not 0 <= rank < world or tokens < 1 or route_k < 1:
        raise ValueError("cooperative route requires E64 and positive dimensions")
    if hidden < 256 or hidden % 256 or capacity % 256:
        raise ValueError("cooperative route requires K256/M256 alignment")
    if range_slice_hidden not in (0, 512, 1024) or (range_slice_hidden and hidden % range_slice_hidden):
        raise ValueError("resident range slices require complete K512/K1024 bands")
    range_slices = hidden // range_slice_hidden if range_slice_hidden else 1
    ordinary_workers = (128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 2560)
    slice_workers = (1792, 2688, 3584, 4096) if range_slice_hidden else ()
    if workers not in ordinary_workers + slice_workers or workers % experts:
        raise ValueError("invalid cooperative resident WG quota")
    if k_parts not in (1, 2, 4) or workers % (experts * k_parts) or hidden % (k_parts * 256):
        raise ValueError("K slices need K256 alignment and integral expert WG quotas")
    if k_parts != 1 and not ((input_mode == "async" and copy_mode == "staged")
                             or (input_mode == "tdm" and copy_mode == "tdm_pipe")):
        raise ValueError("K slicing currently uses asynchronous input")
    if threads not in (64, 128, 256, 512, 1024) or pack_batch not in (1, 2, 4, 8, 16, 32):
        raise ValueError("invalid WG or M16 task batch")
    if not range_slice_hidden and (threads == 1024 or pack_batch == 32 or (expert_ranges and copy_rows == 64)) and (
            not expert_ranges or copy_rows not in (32, 64) or workers not in (256, 512)
            or (copy_rows == 64 and workers != 256)
            or (pack_batch == 32 and copy_rows != 64) or copy_mode != "blocks"
            or input_mode != "tdm" or k_parts != 1 or live_double_buffer
            or apre_tensor_output or producer_maps or padding_pipeline
            or named_group_threads or wave_owned_input or inline_radix_input
            or register_payload_group or payload_block_words or immediate_payload_group):
        raise ValueError("large WG/range batches require the isolated full-K M32/M64 consecutive copier")
    if copy_rows not in (8, 16, 32, 64) or pack_batch * 16 % copy_rows:
        raise ValueError("copy rows must divide the prepared source batch")
    if not isinstance(live_double_buffer, int) or live_double_buffer not in (0, 1, 2):
        raise ValueError("live pipeline lookahead must be 0, 1 or 2")
    if live_double_buffer and (not expert_ranges or copy_mode != "blocks"
            or input_mode != "tdm" or copy_rows != 32 or threads not in (256, 512)
            or k_parts != 1 or tdm_pad != 4 or not lds_only_barriers):
        raise ValueError("live M16 pipeline requires full-K M32 staging and fixed expert ranges")
    if not isinstance(live_vector_scales, bool) or (live_vector_scales and not live_double_buffer):
        raise ValueError("live vector scales require the live M16 pipeline")
    if register_payload_group not in (0, 1, 2, 4, 7, 14) or (register_payload_group and (
            not expert_ranges or copy_mode != "blocks" or copy_rows not in (16, 32)
            or k_parts != 1 or bounded_gather_rows or live_double_buffer
            or compact_scales or register_scale_copy or not lds_only_barriers)):
        raise ValueError("retained register payload requires the fixed complete-row expert-range path")
    if not isinstance(apre_tensor_output, bool) or (apre_tensor_output and (
            not expert_ranges or workers not in (256, 512) or copy_rows != 32
            or copy_mode != "blocks" or input_mode != "tdm" or k_parts != 1
            or threads not in (256, 512) or tdm_pad != 4 or not lds_only_barriers
            or live_double_buffer or register_payload_group or compact_scales
            or bounded_gather_rows or register_scale_copy)):
        raise ValueError("APRE Tensor output requires full-K M32 storage and fixed expert ranges")
    if tensor_stage_rows not in (16, 32) or (apre_tensor_output and (
            copy_rows % tensor_stage_rows or (tensor_stage_rows == 32 and workers != 256))):
        raise ValueError("M32 Tensor stages need one WG/WGP; M16 stages alias the existing M32 storage")
    if tensor_input_warps not in (4, 8) or (apre_tensor_output and (
            tensor_input_warps >= threads // 32 or tensor_stage_rows % tensor_input_warps)):
        raise ValueError("Tensor input waves must leave an independent output wave")
    if tensor_transpose_group not in (1, 2, 4, 7):
        raise ValueError("invalid complete B128 LDS transpose group")
    if any(not isinstance(value, bool) for value in (inline_radix_input, inline_radix_defer_maps)):
        raise ValueError("inline radix switches must be booleans")
    if inline_radix_input and (not expert_ranges or source_radix != 8
            or copy_rows % (threads // 32) or not vector_scales
            or compact_private_delta or radix_packed_prefix or live_double_buffer
            or apre_tensor_output or register_payload_group or output_bank_address):
        raise ValueError("inline radix input requires the direct fixed radix8 vector-scale range path")
    if async_live_group not in (0, 1, 2, 4, 7) or (async_live_group and (
            live_double_buffer != 1 or not live_vector_scales or inline_radix_input
            or 16 * (hidden // 32) % threads or output_cpol not in (16, 17))):
        raise ValueError("ASYNC live output requires complete M16 banks and audited GVS DEV output")
    if immediate_payload_group not in (0, 1, 2, 4, 7, 14) or (immediate_payload_group and (
            not expert_ranges or copy_mode != "blocks" or copy_rows not in (16, 32)
            or copy_rows * (hidden // 32) % threads
            or inline_radix_input or live_double_buffer or apre_tensor_output
            or register_payload_group or payload_block_words
            or output_cpol not in (16, 17))):
        raise ValueError("literal GVS bundles require complete thread stripes and the fixed expert-range path")
    if payload_block_words not in (0, 8, 16, 28, 32) or (payload_block_words and (
            not expert_ranges or copy_rows not in (16, 32) or 16 * (hidden // 8) % payload_block_words
            or inline_radix_input or live_double_buffer or apre_tensor_output
            or register_payload_group or output_cpol not in (16, 17))):
        raise ValueError("block payload stores require whole M16 tiles and direct expert-range output")
    if (threads == 64 or copy_rows == 8) and (copy_mode != "blocks" or k_parts != 1):
        raise ValueError("small WGs and M8 halves require the full-K block backend")
    if (count_vector not in (1, 2, 4) and not (producer_deferred_slots and count_vector == 8)) or count_prefetch not in (1, 2, 4, 8):
        raise ValueError("invalid bucket input vector/prefetch")
    if input_mode not in ("tdm", "async") or output_group not in (1, 2, 4, 8):
        raise ValueError("invalid coalesced M16 copy configuration")
    if copy_mode not in ("staged", "shuffle4", "blocks", "swizzled", "asyncpipe", "asyncpipe_swizzle", "gather", "sorted_gather", "bulkstore", "regblocks", "asyncout", "async_single", "async_single_vec", "bounded_direct", "bounded_tdm", "column_gather", "blocked_gather", "inlineplan", "tdm_pipe", "tensor3d", "ready_pipe", "input_interleaved"):
        raise ValueError("invalid cooperative payload copy backend")
    if copy_mode in ("swizzled", "asyncpipe", "asyncpipe_swizzle") and (input_mode != "async" or k_parts != 1):
        raise ValueError("XOR LDS vectors require async input and a full K slice")
    if prefix_mode not in ("wave", "wg", "single") or not isinstance(wave_barrier, bool):
        raise ValueError("invalid prefix/rendezvous backend")
    chunks = workers if producer_chunks is None else producer_chunks
    if not isinstance(chunks, int) or chunks not in (32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048) or chunks > workers:
        raise ValueError("producer chunks must fit the resident workgroup quota")
    if not isinstance(input_prefetch, bool) or not isinstance(prefetch_reverse, bool):
        raise ValueError("input prefetch switches must be booleans")
    if prefetch_policy not in (8, 10, 16, 18) or prefetch_divisor not in (1, 2, 4):
        raise ValueError("invalid bounded input prefetch policy")
    if input_prefetch and chunks == workers:
        raise ValueError("input prefetch needs nonproducer WGs")
    if prefix_mode == "wg" and chunks > 1024:
        raise ValueError("the hierarchical WG prefix supports at most 1024 chunks")
    if not isinstance(prefix_register_scan, bool) or (prefix_register_scan and
            (prefix_mode != "wg" or chunks > threads or chunks % 32)):
        raise ValueError("register prefix scans need one complete chunk per lane")
    if prefix_group not in (0, 1, 2, 4, 8, 16) or (prefix_group and (
            chunks != 64 or prefix_mode != "wg" or prefix_register_scan
            or prefix_group > threads // 32 or experts % prefix_group)):
        raise ValueError("grouped prefix scans require complete C64 expert waves")
    if prefix_mode == "single" and (chunks != 64 or not histogram_transposed
                                    or not collector_offsets or not wave_barrier):
        raise ValueError("single prefix requires C64, transposed histogram and collector offsets")
    if not isinstance(early_prefix, bool) or (early_prefix and
            (prefix_mode != "wg" or not wave_barrier or not lds_only_barriers
             or collector_offsets or map_stage or direct_reserved or register_compact)):
        raise ValueError("early prefix requires resident WG scans and the direct bucket consumer")
    if not isinstance(compact_bucket, bool):
        raise ValueError("compact_bucket must be a boolean")
    if not isinstance(map_stage, bool) or (map_stage and not compact_bucket and not direct_reserved):
        raise ValueError("the producer map stage requires compact buckets")
    if chunks != workers and map_stage and not direct_reserved:
        raise ValueError("the producer map stage requires one producer per workgroup")
    if not isinstance(bucket_in_registers, bool) or (bucket_in_registers and compact_bucket and not register_compact):
        raise ValueError("register-held bucket slots use the expert-strided workspace")
    if not isinstance(register_compact, bool) or (register_compact and
            (not compact_bucket or not bucket_in_registers or map_stage or k_parts != 1
             or copy_mode != "blocks" or not lds_only_barriers or global_tasks
             or expert_interleave or source_neighbors)):
        raise ValueError("register compact buckets require the audited full-K block consumer")
    if not isinstance(direct_reserved, bool) or (direct_reserved and
            (not map_stage or compact_bucket or not bucket_in_registers or k_parts != 1
             or copy_mode != "blocks" or not lds_only_barriers or collector_offsets
             or global_tasks or expert_interleave or source_neighbors)):
        raise ValueError("direct reservations require the audited inverse-map pack path")
    if not isinstance(vector_inverse, bool):
        raise ValueError("vector_inverse must be a boolean")
    if source_neighbors not in (0, 1, 2, 3, 4):
        raise ValueError("invalid adjacent source lookup width")
    if source_neighbors and (chunks != 64 or compact_bucket or map_stage or k_parts != 1
                             or copy_mode not in ("blocks", "bounded_direct") or not lds_only_barriers):
        raise ValueError("ballot source lookup requires the audited full-K C64 block path")
    if not isinstance(lds_only_barriers, bool) or (lds_only_barriers and
            (copy_mode not in ("blocks", "bulkstore", "regblocks", "asyncout", "async_single", "async_single_vec", "sorted_gather", "bounded_direct", "bounded_tdm", "column_gather", "blocked_gather", "inlineplan", "tdm_pipe", "tensor3d", "ready_pipe", "input_interleaved")
             or (k_parts != 1 and copy_mode != "tdm_pipe"))):
        raise ValueError("LDS-only handshakes require a full-K audited copy backend")
    if lds_only_barriers and writeback_output and copy_mode != "blocks":
        raise ValueError("WGP output with LDS-only reuse is audited only for register-owned block stores")
    if not isinstance(global_tasks, bool) or (global_tasks and
            (k_parts != 1 or map_stage or collector_offsets or 256 % (pack_batch * 16))):
        raise ValueError("global task groups must divide M256 and use direct shared prefixes")
    if not isinstance(expert_interleave, bool) or (expert_interleave and (global_tasks or k_parts != 1)):
        raise ValueError("expert interleaving uses the fixed full-K expert quota")
    if not isinstance(record_stages, bool):
        raise ValueError("record_stages must be a boolean")
    if any(not isinstance(value, bool) for value in (scale_async, compact_scales, vector_scales)):
        raise ValueError("scale copy options must be booleans")
    if (scale_async or compact_scales or vector_scales) and (copy_mode != "blocks" or k_parts != 1):
        raise ValueError("scale copy options require the full-K block backend")
    if compact_scales and not scale_async:
        raise ValueError("compact scale rows require the byte-addressed ASYNC loader")
    if copy_mode == "bulkstore" and (copy_rows != 16 or k_parts != 1):
        raise ValueError("bulkstore requires one full-K input/output M16 box")
    if copy_mode in ("regblocks", "asyncout", "async_single", "async_single_vec") and (copy_rows not in (16, 32) or k_parts != 1
            or input_mode != "tdm" or not lds_only_barriers):
        raise ValueError("register block pipeline requires full-K M16/M32 TDM and LDS-only barriers")
    if direct_tile_group not in (1, 2, 4) or pack_batch % direct_tile_group:
        raise ValueError("direct register tile group must divide the source batch")
    if async_scalar_group not in (0, 1, 2, 4, 8, 16):
        raise ValueError("invalid scalar-addressed ASYNC store group")
    if async_scalar_group and (copy_mode not in ("async_single_vec", "bounded_tdm") or output_cpol not in (16, 17)
                               or copy_rows * (hidden // 32) % threads):
        raise ValueError("scalar ASYNC output needs complete coalesced vector-scale tiles and DEV scope")
    if bounded_output not in ("vmem", "async", "gvs"):
        raise ValueError("invalid bounded TDM output backend")
    if not isinstance(output_fence, bool) or (output_fence and
            (copy_mode not in ("blocks", "bounded_tdm", "inlineplan", "tdm_pipe", "ready_pipe")
             or (k_parts != 1 and copy_mode != "tdm_pipe")
             or (copy_mode == "bounded_tdm" and bounded_output != "vmem"))):
        raise ValueError("output compiler fences require the audited register-output backend")
    if inline_query not in ("binary", "ballot"):
        raise ValueError("invalid inline input prefix query")
    if not isinstance(inline_maps, bool) or (inline_maps and copy_mode != "inlineplan"):
        raise ValueError("inline LDS map staging requires the inline input backend")
    if copy_mode == "inlineplan" and (k_parts != 1 or compact_bucket or map_stage
            or input_mode != "tdm" or not lds_only_barriers or chunks % 32
            or copy_rows % (threads // 32)):
        raise ValueError("inline row maps require full-K TDM and complete per-wave rows")
    if copy_mode == "bounded_tdm" and (copy_rows not in (16, 32) or k_parts != 1
                                       or input_mode != "tdm" or not lds_only_barriers
                                       or (bounded_output == "gvs" and not async_scalar_group)):
        raise ValueError("bounded full-row TDM requires audited M16/M32 staging and an explicit GVS group")
    if not isinstance(pipeline_vector_scales, bool) or (pipeline_vector_scales and copy_mode != "tdm_pipe"):
        raise ValueError("pipeline scale vectors require the two-stage TDM backend")
    if not isinstance(pipeline_input_warps, int) or pipeline_input_warps not in (0, 1, 2, 4):
        raise ValueError("invalid dedicated TDM producer wave quota")
    if pipeline_input_warps and (copy_mode != "tdm_pipe" or pipeline_input_warps >= threads // 32
                                 or copy_rows % pipeline_input_warps):
        raise ValueError("dedicated TDM waves require complete rows and at least one output wave")
    if not isinstance(pipeline_unroll_stages, bool) or not isinstance(pipeline_unsigned_output, bool):
        raise ValueError("pipeline specialization controls must be booleans")
    if not isinstance(pipeline_skip_padding, bool):
        raise ValueError("padding bypass must be a boolean")
    if (pipeline_unroll_stages or pipeline_unsigned_output or pipeline_skip_padding) and not pipeline_input_warps:
        raise ValueError("pipeline specialization requires dedicated input/output waves")
    if copy_mode == "tdm_pipe" and (k_parts not in (1, 2, 4) or input_mode != "tdm" or not lds_only_barriers
            or copy_rows not in (16, 32, 64) or copy_rows % (threads // 32) or not output_fence):
        raise ValueError("two-stage TDM requires complete bounded rows and audited register output")
    if not isinstance(tensor_output_warps, int) or tensor_output_warps not in (1, 2, 4, 8, 16):
        raise ValueError("invalid strided Tensor output warp count")
    if copy_mode == "tensor3d" and (k_parts != 1 or input_mode != "tdm" or not lds_only_barriers
            or tdm_pad != 0 or output_cpol != 17 or tensor_output_warps > threads // 32
            or copy_rows not in (16, 32)):
        raise ValueError("strided Tensor output requires a dense full-K stage and DEV output")
    if copy_mode == "bounded_direct" and (k_parts != 1 or compact_bucket or not lds_only_barriers):
        raise ValueError("bounded register gather requires full K and the audited source barrier")
    if copy_mode == "column_gather" and (copy_rows != 16 or k_parts != 1 or compact_bucket
                                        or world * tokens > 65536 or map_stage
                                        or hidden // 32 % (threads // 32)):
        raise ValueError("column gather requires M16, 16-bit rows and complete K32 wave slices")
    if gather_block_words not in (32, 64, 128):
        raise ValueError("blocked gather requires 128/256/512-byte aligned row segments")
    if copy_mode == "blocked_gather" and (copy_rows != 16 or k_parts != 1 or compact_bucket
                                         or world * tokens > 65536 or map_stage
                                         or hidden // 8 % gather_block_words
                                         or not lds_only_barriers):
        raise ValueError("blocked gather requires complete M16, 16-bit rows and aligned K blocks")
    if not isinstance(collector_offsets, bool) or (collector_offsets and (map_stage or not wave_barrier)):
        raise ValueError("the offset collector requires wave rendezvous and direct source preparation")
    if not isinstance(histogram_transposed, bool):
        raise ValueError("histogram_transposed must be a boolean")
    valid_output_cpol = (0, 1, 2, 4, 5, 6, 7, 16, 17, 18, 21, 23) if writeback_output else (16, 17, 18, 21, 23)
    if not isinstance(writeback_output, bool) or tdm_pad not in (0, 4, 8, 16) or output_cpol not in valid_output_cpol:
        raise ValueError("invalid LDS pad or DEV output cache policy")
    if not isinstance(private_input_cache, bool):
        raise ValueError("private input-cache switch must be a boolean")
    if private_input_cache and (input_mode != "tdm" or copy_mode != "blocks"
            or not early_prefix or not wave_barrier or collector_offsets
            or map_stage or input_prefetch or k_parts != 1):
        raise ValueError("private input reads require the acquired full-K early-prefix block backend")
    valid_input_cpol = (0, 2, 8, 10) if private_input_cache else (16, 17, 18, 20, 21, 22)
    if input_cpol not in valid_input_cpol:
        raise ValueError("invalid acquired input cache policy")
    if any(not isinstance(value, bool) for value in
           (block_unroll_stages, block_unsigned_output, block_reuse_at_source)):
        raise ValueError("block task specialization switches must be booleans")
    if (block_unroll_stages or block_unsigned_output or block_reuse_at_source) and (
            copy_mode != "blocks" or k_parts != 1 or not lds_only_barriers or map_stage
            or register_compact or direct_reserved or source_neighbors):
        raise ValueError("block task specializations require the audited batched source consumer")
    if not isinstance(source_lifting, bool) or (source_lifting and (
            chunks & (chunks - 1) or k_parts != 1 or compact_bucket or map_stage
            or direct_reserved or source_neighbors or not lds_only_barriers
            or copy_mode not in ("blocks", "ready_pipe", "input_interleaved"))):
        raise ValueError("prefix lifting requires power-of-two chunks and the full-K block consumer")
    if source_window not in (0, 4, 8, 16) or (source_window and (
            not source_lifting or chunks < source_window or early_input_maps)):
        raise ValueError("validated prefix windows require the exact lifting fallback")
    if output_banks not in (1, 2, 3, 4, 8, 16) or (output_banks > 1 and (
            copy_mode != "blocks" or copy_rows not in (16, 32, 64)
            or k_parts != 1 or bounded_gather_rows or early_input_maps
            or not block_unsigned_output or not lds_only_barriers)):
        raise ValueError("banked output requires the unsigned complete-M16 block path")
    if output_banks == 16 and (not expert_ranges or output_group != 1
                              or (input_mode != "tdm" and not replicated_async_input) or named_group_threads):
        raise ValueError("sixteen operand banks require isolated whole-WG expert ranges")
    if not isinstance(output_bank_address, bool) or (output_bank_address and output_banks == 1):
        raise ValueError("retained output addresses require multiple live banks")
    if not isinstance(named_banked_output, bool) or (named_banked_output and (
            not named_group_threads or output_banks < 2 or not vector_scales)):
        raise ValueError("banked named output requires complete subgroup payload/scale vectors")
    if not isinstance(range_tasks, bool) or (range_tasks and (
            not global_tasks or copy_mode != "blocks" or k_parts != 1
            or expert_interleave or map_stage or register_compact or direct_reserved
            or 256 % (pack_batch * 16))):
        raise ValueError("contiguous ranges require complete, aligned global M16 tasks")
    if expert_group not in (1, 2, 4, 8, 16, 32, 64) or (expert_group > 1 and (
            k_parts != 1 or global_tasks or expert_interleave)):
        raise ValueError("grouped expert placement requires disjoint fixed full-K quotas")
    if not isinstance(overlap_prefix, bool) or (overlap_prefix and (
            not producer_histogram_groups or not early_prefix or not bucket_in_registers
            or prefix_mode != "wg" or not (prefix_register_scan or prefix_group)
            or private_input_cache or collector_offsets or prefix_publisher_wait
            or workers < chunks + experts)):
        raise ValueError("overlapped private prefixes require a disjoint resident register-scan cohort")
    if not isinstance(overlap_collector, bool) or (overlap_collector and (
            not overlap_prefix or global_tasks or map_stage or producer_maps
            or collector_offsets or compact_bucket or direct_reserved or register_compact)):
        raise ValueError("overlapped offset collection requires fixed direct bucket consumers")
    if producer_route_init not in (0, 1, 2) or (producer_route_init and (
            not overlap_prefix or not producer_histogram_groups or producer_maps
            or compact_private_delta or register_compact or direct_reserved)):
        raise ValueError("late route initialization requires the early private-histogram producer")
    if padding_pipeline_lookahead not in (1, 2) or not isinstance(padding_pipeline, bool) or (
            padding_pipeline and (not expert_ranges or copy_mode != "blocks"
            or threads != 512 or copy_rows != 32 or hidden % 1024
            or live_double_buffer or apre_tensor_output or named_group_threads
            or wave_owned_input or inline_radix_input or register_payload_group
            or immediate_payload_group or payload_block_words)):
        raise ValueError("padding pipeline requires complete M16 stripes in the ordinary M32 expert-range path")
    if stage_tail_banks not in (0, 1, 2, 4, 8) or (stage_tail_banks and (
            not expert_ranges or copy_mode != "blocks" or copy_rows != 32
            or threads != 512 or hidden % 1024 or output_group != 1
            or output_cpol not in (16, 17) or not vector_scales
            or live_double_buffer or apre_tensor_output or padding_pipeline
            or named_group_threads or wave_owned_input or inline_radix_input
            or register_payload_group or payload_block_words or immediate_payload_group)):
        raise ValueError("output-tail lifetimes require complete M32/M16 group1 ranges")
    if large_async_group not in (0, 1, 2, 4, 7) or (large_async_group and (
            not expert_ranges or copy_mode != "blocks" or copy_rows != 64
            or workers != 256 or threads not in (512, 1024) or hidden % 1024
            or output_cpol not in (16, 17) or not vector_scales
            or live_double_buffer or apre_tensor_output or padding_pipeline
            or named_group_threads or wave_owned_input or inline_radix_input
            or stage_tail_banks or register_payload_group or payload_block_words
            or immediate_payload_group)):
        raise ValueError("large ASYNC output requires two complete M32 banks in a 256-WG grid")
    if not isinstance(q_then_s_input, bool) or (q_then_s_input and (
            copy_mode != "blocks" or input_mode != "tdm" or k_parts != 1
            or scale_async or compact_scales or register_scale_copy or bounded_gather_rows)):
        raise ValueError("grouped Q/Scale input requires the ordinary complete-row TDM block path")
    if not isinstance(producer_maps, bool) or (producer_maps and (
            not producer_histogram_groups or not early_prefix or not bucket_in_registers
            or map_stage or direct_reserved or compact_bucket or collector_offsets
            or register_compact or global_tasks or k_parts != 1 or copy_mode != "blocks")):
        raise ValueError("producer row maps require fixed full-K private bucket tasks")
    if not isinstance(expert_ranges, bool) or (expert_ranges and (
            copy_mode != "blocks" or (input_mode != "tdm" and not replicated_async_input) or k_parts != 1
            or not source_lifting or not lds_only_barriers or map_stage
            or global_tasks or register_compact or direct_reserved or compact_bucket
            or copy_rows not in (16, 32, 64) or source_neighbors or early_input_maps
            or source_window or scale_async or compact_scales
            or register_scale_copy or bounded_gather_rows or q_then_s_input)):
        raise ValueError("expert ranges require the fixed full-K lifting block path")
    if source_radix not in (2, 4, 8, 16, 32) or (source_radix > 2 and (
            chunks not in (32, 64, 128, 256) or source_radix > chunks
            or (chunks != 64 and not expert_ranges)
            or not source_lifting or global_tasks or source_window
            or map_stage or producer_maps or direct_reserved or register_compact
            or compact_bucket or source_neighbors or early_input_maps)):
        raise ValueError("radix prefix queries require fixed C64 direct bucket tasks")
    if not isinstance(compact_private_delta, bool) or (compact_private_delta and (
            not expert_ranges or not overlap_prefix or not producer_histogram_groups
            or experts != 64 or chunks != 64 or compact_bucket or register_compact
            or direct_reserved or map_stage or producer_maps or global_tasks
            or source_window or source_neighbors or early_input_maps)):
        raise ValueError("private compact deltas require E64/C64 overlapped fixed expert ranges")
    if not isinstance(compact_offsets_expert_major, bool):
        raise ValueError("compact offset layout must be a boolean")
    if (not isinstance(radix_vector_probes, bool) or not isinstance(radix_reuse_before, bool)
            or ((radix_vector_probes or radix_reuse_before) and
                (source_radix not in (4, 8) or chunks != 64))):
        raise ValueError("vector/reused prefix probes require the C64 radix query backend")
    if not isinstance(radix_copyatom_probes, bool) or (radix_copyatom_probes and not radix_vector_probes):
        raise ValueError("prefix copy atoms require complete aligned radix vectors")
    if not isinstance(radix_packed_prefix, bool) or (radix_packed_prefix and (
            source_radix != 8 or not expert_ranges or compact_private_delta
            or radix_vector_probes or radix_copyatom_probes)):
        raise ValueError("packed fine prefixes require disjoint C64/radix8 expert ranges")
    if copy_mode == "input_interleaved" and (k_parts != 1 or input_mode != "tdm"
            or not lds_only_barriers or copy_rows not in (16, 32)
            or copy_rows % (threads // 32) or hidden % 512 or output_group > threads // 32
            or compact_bucket or map_stage or source_neighbors or early_input_maps
            or any((block_unroll_stages, block_unsigned_output, block_reuse_at_source))):
        raise ValueError("interleaved input needs complete M16 rows and dense Tensor output")
    if not isinstance(register_scale_copy, bool) or (register_scale_copy and (
            copy_mode != "blocks" or k_parts != 1 or input_mode != "tdm"
            or hidden % 512 or scale_async or vector_scales or compact_scales
            or copy_rows not in (16, 32, 64) or threads < copy_rows * 4)):
        raise ValueError("register scale copies require complete full-K payload-TDM blocks")
    if bounded_gather_rows not in (0, 2, 4, 8, 16) or (bounded_gather_rows and (
            copy_mode != "blocks" or k_parts != 1 or input_mode != "tdm"
            or world * tokens > 65536 or copy_rows % bounded_gather_rows
            or scale_async or compact_scales or vector_scales)):
        raise ValueError("bounded gather needs full-K TDM blocks and in-range 16-bit rows")
    if lane_gather_rows not in (0, 2, 4, 8, 16) or (lane_gather_rows and (
            not expert_ranges or copy_mode != "blocks" or input_mode != "tdm"
            or k_parts != 1 or copy_rows not in (16, 32) or threads not in (256, 512)
            or world * tokens > 65536 or copy_rows % lane_gather_rows
            or not lds_only_barriers or output_group != 1 or producer_maps
            or register_stage_rows or block_load_words or live_double_buffer
            or apre_tensor_output or bounded_gather_rows or register_scale_copy
            or compact_private_delta or radix_packed_prefix or register_compact)):
        raise ValueError("lane gathers require isolated full-K ranges and bounded 16-bit sources")
    if role_banks_warps not in (0, 2, 4, 8) or (role_banks_warps and (
            not expert_ranges or copy_mode != "blocks" or input_mode != "tdm"
            or k_parts != 1 or copy_rows != 32 or threads != 512
            or not lds_only_barriers or lane_gather_rows or register_stage_rows
            or block_load_words or producer_maps or register_scale_copy
            or bounded_gather_rows or live_double_buffer or apre_tensor_output
            or compact_private_delta or radix_packed_prefix or register_compact)):
        raise ValueError("M256 copy roles require isolated complete M32 source ownership")
    if role_banks_gather not in (0, 2, 4, 8, 16) or (role_banks_gather and (
            not role_banks_warps or world * tokens > 65536)):
        raise ValueError("copy-role gathers require bounded 16-bit input rows")
    if role_banks_sleep not in (0, 1, 2) or not isinstance(role_banks_early, bool):
        raise ValueError("invalid copy-role polling or slot-publication mode")
    if any(not isinstance(v, bool) for v in (role_banks_ballot, role_banks_full_stripes)) or role_banks_output not in (1, 2, 4, 8):
        raise ValueError("invalid copy-role vote or output operand banks")
    if (role_banks_ballot or role_banks_output > 1 or role_banks_full_stripes) and not role_banks_warps:
        raise ValueError("copy-role votes and banks require enabled roles")
    if live_window_mode not in (-1, 0, 1, 2) or not isinstance(live_window_scale_first, bool):
        raise ValueError("invalid live-window lookahead or output order")
    if live_window_mode >= 0 and (
            not expert_ranges or copy_mode != "blocks" or input_mode != "tdm"
            or k_parts != 1 or copy_rows != 32 or threads != 512 or hidden % 1024
            or source_radix <= 2 or not lds_only_barriers or output_group != 1
            or any((role_banks_warps, lane_gather_rows, register_stage_rows,
                    block_load_words, producer_maps, register_scale_copy,
                    bounded_gather_rows, live_double_buffer, apre_tensor_output,
                    compact_private_delta, radix_packed_prefix, register_compact,
                    named_group_threads, wave_owned_input, padding_pipeline,
                    payload_block_words, immediate_payload_group, large_async_group))):
        raise ValueError("live windows require isolated M32 ownership and complete wave-scale stripes")
    if live_window_mode < 0 and live_window_scale_first:
        raise ValueError("live-window output order requires enabled windows")
    if any(not isinstance(v, bool) for v in (live_window_counted, live_window_uniform_wait)):
        raise ValueError("invalid counted input or uniform wait mode")
    if (live_window_counted and live_window_mode not in (1, 2)) or (
            live_window_uniform_wait and live_window_mode != 2):
        raise ValueError("counted inputs need M16 windows; uniform waits need lookahead2")
    if not isinstance(half_tile_staging, bool):
        raise TypeError("half-tile staging must be a boolean")
    if half_tile_staging and (
            not expert_ranges or copy_mode != "blocks" or input_mode != "tdm"
            or k_parts != 1 or copy_rows != 16 or threads not in (128, 256)
            or hidden % 1024 or source_radix <= 2 or not lds_only_barriers
            or output_group != 1 or not output_bank_address or not vector_scales
            or live_window_mode >= 0
            or any((role_banks_warps, lane_gather_rows, register_stage_rows,
                    block_load_words, producer_maps, register_scale_copy,
                    bounded_gather_rows, live_double_buffer, apre_tensor_output,
                    compact_private_delta, radix_packed_prefix, register_compact,
                    named_group_threads, wave_owned_input, padding_pipeline,
                    payload_block_words, immediate_payload_group, large_async_group))):
        raise ValueError("M8 staging requires isolated M16 ownership and full-K radix source plans")
    if not isinstance(output_lds_lookahead, int) or output_lds_lookahead not in (0, 1, 2, 4, 7):
        raise ValueError("invalid bounded LDS output lookahead")
    if output_lds_lookahead and (
            not expert_ranges or copy_mode != "blocks" or (input_mode != "tdm" and not replicated_async_input)
            or k_parts != 1 or hidden % 1024
            or ((copy_rows, threads) not in ((32, 512), (16, 128), (16, 256))
                and not full_wave_replicated_prefix)
            or source_radix <= 2 or not lds_only_barriers or output_group != 1
            or not output_bank_address or live_window_mode >= 0
            or any((half_tile_staging, role_banks_warps, lane_gather_rows,
                    register_stage_rows, block_load_words, producer_maps,
                    register_scale_copy, bounded_gather_rows, live_double_buffer,
                    apre_tensor_output, compact_private_delta, radix_packed_prefix,
                    register_compact, named_group_threads, wave_owned_input,
                    padding_pipeline, payload_block_words, immediate_payload_group,
                    large_async_group, register_payload_group, stage_tail_banks))):
        raise ValueError("LDS output lookahead requires isolated complete M16/M32 staging")
    if not isinstance(prefix_maps_lanes, int) or prefix_maps_lanes not in (0, 8, 16, 32):
        raise ValueError("invalid prefix-owned chunk mapping width")
    if prefix_maps_lanes and (
            experts != 64 or chunks != 64 or threads != 512 or copy_rows != 32
            or not expert_ranges or not overlap_prefix or prefix_mode != "wg"
            or prefix_group or not lds_only_barriers or diagnostic_stage != 3
            or copy_mode != "blocks" or input_mode != "tdm" or k_parts != 1
            or any((producer_maps, map_stage, direct_reserved, register_compact,
                    compact_bucket, compact_private_delta, radix_packed_prefix,
                    global_tasks, early_input_maps, private_input_cache,
                    collector_offsets, overlap_collector, prefix_publisher_only,
                    prefix_lds_join, prefix_publisher_wait, source_neighbors,
                    source_window, half_tile_staging, live_window_mode >= 0,
                    role_banks_warps, register_stage_rows, block_load_words,
                    lane_gather_rows, named_group_threads, wave_owned_input,
                    apre_tensor_output, live_double_buffer, padding_pipeline))):
        raise ValueError("prefix maps require resident disjoint E64/C64 cohorts and complete M32 output")
    if range_slice_hidden and (
            not expert_ranges or copy_mode != "blocks" or input_mode != "tdm"
            or k_parts != 1 or workers % (experts * range_slices)
            or experts != 64 or chunks not in (64, 128, 256) or threads not in (128, 256)
            or copy_rows not in (32, 64) or pack_batch != 16 or hidden % 1024
            or source_radix != 8 or not lds_only_barriers or output_group != 1
            or not output_bank_address or not vector_scales or expert_group != 1
            or any((half_tile_staging, live_window_mode >= 0, role_banks_warps,
                    lane_gather_rows, register_stage_rows, block_load_words,
                    producer_maps, register_scale_copy, bounded_gather_rows,
                    live_double_buffer, apre_tensor_output, compact_private_delta,
                    radix_packed_prefix, register_compact, named_group_threads,
                    wave_owned_input, padding_pipeline, payload_block_words,
                    immediate_payload_group, large_async_group, register_payload_group,
                    stage_tail_banks, prefix_maps_lanes, output_lds_lookahead,
                    inline_radix_input, async_live_group, global_tasks, expert_interleave,
                    packed_input_vmem))):
        raise ValueError("resident K ranges require isolated aligned M256 plans and disjoint M16/M128 output bands")
    if not isinstance(packed_input_vmem, bool):
        raise TypeError("packed input VMEM mode must be a boolean")
    if not isinstance(payload_scale_mode, int) or payload_scale_mode not in range(8):
        raise ValueError("invalid payload/ScaleA output schedule")
    if input_m32_prefetch not in (0, 1, 2, 3):
        raise ValueError("invalid complete-M32 input-bank experiment")
    if input_prefetch_rows not in (16, 32):
        raise ValueError("complete input banks require M16/M32 granules")
    if input_m32_prefetch and (
            not replicated_prefix or copy_rows != 32 or threads != 512
            or workers != (256 if input_prefetch_rows == 32 else 512)
            or payload_scale_mode != 1
            or output_lds_lookahead not in (1, 2) or tdm_pad != 4
            or atomic_bucket_shards):
        raise ValueError("complete-M32 banks require the isolated resident wide-LDS replicated-prefix path")
    if payload_scale_mode and (
            not expert_ranges or copy_mode != "blocks" or (input_mode != "tdm" and not replicated_async_input)
            or (not (fine_replicated_prefix or row_sliced_replicated_prefix or full_wave_replicated_prefix) and (copy_rows != 32 or threads != 512
                or workers != (256 if input_m32_prefetch and input_prefetch_rows == 32 else 512)))
            or k_parts != 1
            or hidden % 1024 or not vector_scales or not output_bank_address
            or output_lds_lookahead < 1 or not lds_only_barriers
            or any((packed_input_vmem, range_slice_hidden, half_tile_staging,
                    live_window_mode >= 0, role_banks_warps, lane_gather_rows,
                    register_stage_rows, block_load_words, producer_maps,
                    register_scale_copy, bounded_gather_rows, live_double_buffer,
                    apre_tensor_output, named_group_threads, wave_owned_input,
                    padding_pipeline, payload_block_words, immediate_payload_group,
                    large_async_group, register_payload_group, stage_tail_banks,
                    inline_radix_input, async_live_group))):
        raise ValueError("payload/ScaleA schedules require isolated full-M32 TDM input and retained LDS output")
    if not isinstance(replicated_prefix, bool) or replicated_prefix_prefetch not in (1, 2, 4, 8):
        raise ValueError("invalid replicated-prefix mode or prefetch")
    if (replicated_prefix_scan_mode or replicated_prefix_vector_load) and (
            not replicated_prefix or chunks != 64
            or (not async_named_fine and (threads != 512 or workers != 512 or copy_rows != 32))
            or input_m32_prefetch or input_mode not in ("tdm", "async")):
        raise ValueError("narrow/vector headers require the isolated complete resident C64/M32 path")
    if (not isinstance(atomic_bucket_shards, int) or atomic_bucket_shards not in (0, 1, 2, 4, 8)
            or not isinstance(atomic_bucket_publisher_only, bool)):
        raise ValueError("invalid complete-producer counter gate")
    if atomic_bucket_shards and (not replicated_prefix or (chunks not in (32, 64, 128) and not shared_large)
                                 or overlap_prefix or early_prefix or not wave_barrier):
        raise ValueError("counter gates require replicated headers after complete resident producers")
    if not isinstance(atomic_bucket_dev_ack, bool) or (atomic_bucket_dev_ack and not atomic_bucket_shards):
        raise ValueError("DEV-ack counter ordering requires the complete-producer sharded gate")
    if not isinstance(atomic_bucket_prefix, bool) or (atomic_bucket_prefix and (
            not replicated_prefix or atomic_bucket_shards != 4 or not atomic_bucket_dev_ack
            or not atomic_bucket_publisher_only or chunks != 64 or experts != 64
            or threads != 512 or workers != 512 or histogram_transposed
            or replicated_prefix_scan_mode or replicated_prefix_vector_load)):
        raise ValueError("partial-prefix publication requires the isolated resident C64/E64 DEV-ack4 gate")
    if (not isinstance(async_output_block_words, int) or async_output_block_words not in (0, 8, 16, 32)
            or not isinstance(async_output_block_tiles, int) or async_output_block_tiles not in (1, 2)
            or (async_output_block_words and (not replicated_prefix or chunks != 64
                or input_mode != "async" or async_input_grouped_rows != 2
                or copy_rows != 32 or threads != 512 or workers != 512
                or hidden % 1024 or async_input_payload_layout
                or wave_row_slice_hidden or wave_full_rows or input_m32_prefetch
                or atomic_bucket_prefix or payload_block_words
                or output_cpol not in (16, 17)))):
        raise ValueError("held block stores require the isolated full-live M32 grouped-async path")
    if not isinstance(async_named_groups, bool) or (async_named_groups and (
            not replicated_prefix or (chunks != 64 and not shared_large) or input_mode != "async"
            or async_input_grouped_rows != 2
            or (not async_named_fine and (threads != 512 or workers != 512 or copy_rows != 32))
            or hidden % 1024 or async_output_block_words
            or async_input_payload_layout or wave_row_slice_hidden or wave_full_rows
            or input_m32_prefetch or atomic_bucket_prefix)):
        raise ValueError("named async cohorts require isolated resident M32 sources and full-live grouped input")
    if (not isinstance(async_named_cohort_rows, int) or async_named_cohort_rows not in (8, 16)
            or (async_named_cohort_rows == 8 and not async_named_groups)):
        raise ValueError("named cohorts support only complete M8/M16 banks")
    if not isinstance(async_named_double_buffer, bool) or (async_named_double_buffer and (
            not async_named_groups or async_named_cohort_rows != 8)):
        raise ValueError("named double buffering requires isolated complete M8 banks")
    if (not isinstance(live_register_rows, int) or live_register_rows not in (0, 4, 8)
            or not isinstance(live_register_group, int) or live_register_group not in (2, 4, 7, 14)
            or (live_register_rows and (not async_named_groups
                or async_named_double_buffer or async_named_cohort_rows != 16))):
        raise ValueError("register packets require isolated full-live M4/M8 sources and the retained M32 fallback")
    if (not isinstance(live_register_scale_staging, bool)
            or (live_register_scale_staging and not live_register_rows)):
        raise ValueError("ScaleA prefetch requires the isolated full-live direct-register payload")
    if (not isinstance(radix_source_wholewave, bool)
            or not isinstance(radix_source_live_specialization, bool)
            or ((radix_source_wholewave or radix_source_live_specialization) and (
                not replicated_prefix or not expert_ranges or source_radix != 8
                or threads != 512 or workers != 512 or copy_rows != 32
                or pack_batch != 16 or live_register_rows))):
        raise ValueError("whole-wave radix sources require complete M32 ranges and the retained coalesced payload path")
    if (not isinstance(async_named_prefetch, bool)
            or not isinstance(async_named_prefetch_tail, int)
            or async_named_prefetch_tail not in (0, 2, 4, 7, 8, 14)
            or async_named_prefetch_threads not in (256, 512)
            or (async_named_prefetch_threads == 512 and hidden % 1024)
            or not isinstance(async_named_prefetch_carry, bool)
            or (async_named_prefetch_carry and (not async_named_prefetch
                or not async_named_prefetch_tail))
            or (async_named_prefetch_tail and not async_named_prefetch)
            or (async_named_prefetch and (not async_named_groups
                or async_named_cohort_rows != 16 or async_named_double_buffer
                or live_register_rows))):
        raise ValueError("same-bank prefetch requires complete named M16 cohorts and the retained M32 fallback")
    if (not isinstance(async_named_source_mode, int) or async_named_source_mode not in (0, 1, 2, 3)
            or (async_named_source_mode and (not async_named_groups
                or async_named_cohort_rows != 16 or async_named_double_buffer
                or async_named_prefetch or live_register_rows))):
        raise ValueError("shared source indices require isolated complete named M16 input")
    if (not isinstance(async_named_split_prefetch, int)
            or async_named_split_prefetch not in (0, 4, 7, 10)
            or (async_named_split_prefetch and (not async_named_groups
                or async_named_cohort_rows != 16 or threads != 512 or hidden < 1024
                or hidden % 512 or async_named_double_buffer or async_named_prefetch
                or async_named_source_mode or live_register_rows))):
        raise ValueError("split prefetch requires isolated full-live named M16 K windows")
    if (not isinstance(async_named_live_prefix, bool)
            or not isinstance(async_named_zero_padding, bool)
            or ((async_named_live_prefix or async_named_zero_padding) and (
                not async_named_groups
                or (async_named_cohort_rows != 16 and not async_named_double_buffer_fullwave)
                or (async_named_double_buffer and not async_named_double_buffer_fullwave)
                or (async_named_prefetch and not async_named_register_prefetch)
                or async_named_split_prefetch or async_named_source_mode
                or live_register_rows
                or (not async_named_fine and (copy_rows != 32 or threads != 512))))):
        raise ValueError("live-prefix and direct padding require the retained complete M32 named path")
    if (not isinstance(async_named_payload_layout, int)
            or async_named_payload_layout not in (0, 1, 2)
            or (async_named_payload_layout and (not async_named_groups
                or async_named_cohort_rows != 16 or async_named_double_buffer
                or async_named_prefetch or async_named_split_prefetch
                or async_named_source_mode or live_register_rows))):
        raise ValueError("named LDS payload layouts require isolated complete live M16 cohorts")
    if (not isinstance(async_named_source_planning, int)
            or async_named_source_planning not in (0, 1, 2, 3, 4)
            or (async_named_source_planning and (
                not async_named_groups or async_named_cohort_rows != 16
                or threads != 512 or copy_rows != 32 or pack_batch != 16
                or not expert_ranges or not replicated_prefix or source_radix != 8
                or producer_maps or prefix_maps_lanes or compact_private_delta
                or radix_vector_probes or radix_reuse_before or radix_copyatom_probes
                or radix_packed_prefix or async_named_payload_layout
                or async_named_double_buffer or async_named_prefetch
                or async_named_split_prefetch or async_named_source_mode
                or live_register_rows or inline_radix_input))):
        raise ValueError("cohort source planning requires the isolated full-live M256 radix8 path")
    if (not isinstance(deferred_histogram_early, bool) or (deferred_histogram_early and (
            not replicated_prefix or not producer_deferred_slots
            or producer_unconditional_slots or not atomic_bucket_shards
            or not atomic_bucket_publisher_only or not atomic_bucket_dev_ack
            or atomic_bucket_prefix))):
        raise ValueError("early private histograms require deferred slots and a complete DEV-ack gate")
    if (not isinstance(deferred_histogram_copy_collector, bool)
            or (deferred_histogram_copy_collector and not deferred_histogram_early)):
        raise ValueError("a histogram-only copy collector requires the early histogram protocol")
    if (not isinstance(deferred_histogram_reader_group, int)
            or deferred_histogram_reader_group not in (0, 64, 128, 256, 512)
            or (deferred_histogram_reader_group and (
                not deferred_histogram_early or deferred_histogram_copy_collector
                or not replicated_prefix or producer_chunks != 64 or threads != 512
                or replicated_prefix_prefetch != 8 or replicated_prefix_vector_load
                or replicated_prefix_scan_mode != 2))):
        raise ValueError("histogram reader readiness requires exact C64 scalar reader sets")
    if replicated_prefix and (
            (chunks not in (32, 64, 128) and not shared_large) or experts != 64
            or (not (fine_replicated_prefix or row_sliced_replicated_prefix or full_wave_replicated_prefix) and (threads != 512 or copy_rows != 32
                or workers != (256 if input_m32_prefetch and input_prefetch_rows == 32 else 512)))
            or not expert_ranges or copy_mode != "blocks" or input_mode not in ("tdm", "async")
            or k_parts != 1 or expert_group != 1
            or histogram_transposed or not lds_only_barriers or not wave_barrier
            or diagnostic_stage != 3 or not bucket_in_registers
            or producer_histogram_groups not in (1, 2, 4, 8, 16) or overlap_prefix or early_prefix
            or not output_bank_address or not vector_scales or source_radix != 8
            or any((range_slice_hidden, packed_input_vmem, producer_maps,
                    prefix_maps_lanes, private_input_cache, collector_offsets,
                    overlap_collector, map_stage, direct_reserved, compact_bucket,
                    compact_private_delta, radix_packed_prefix, register_compact,
                    global_tasks, expert_interleave, prefix_publisher_wait,
                    prefix_publisher_only, prefix_lds_join, offsets_one_wave,
                    source_neighbors, source_window, early_input_maps,
                    half_tile_staging, live_window_mode >= 0, role_banks_warps,
                    register_stage_rows, block_load_words, lane_gather_rows,
                    wave_owned_input, named_group_threads, padding_pipeline,
                    apre_tensor_output, live_double_buffer, inline_radix_input))):
        raise ValueError("replicated prefix requires isolated C64/E64 resident copy WGs and complete producer publication")
    if packed_input_vmem and (
            not expert_ranges or copy_mode != "blocks" or input_mode != "tdm"
            or k_parts != 1 or copy_rows != 32 or threads != 512 or workers != 512
            or hidden % 1024 or source_radix != 8 or not lds_only_barriers
            or output_lds_lookahead < 1 or not output_bank_address or not vector_scales
            or any((range_slice_hidden, half_tile_staging, live_window_mode >= 0,
                    role_banks_warps, lane_gather_rows, register_stage_rows,
                    block_load_words, producer_maps, register_scale_copy,
                    bounded_gather_rows, live_double_buffer, apre_tensor_output,
                    compact_private_delta, radix_packed_prefix, register_compact,
                    named_group_threads, wave_owned_input, padding_pipeline,
                    payload_block_words, immediate_payload_group, large_async_group,
                    register_payload_group, stage_tail_banks, prefix_maps_lanes,
                    inline_radix_input, async_live_group, private_input_cache))):
        raise ValueError("packed-input VMEM needs isolated full-M32 APRE staging and retained output banks")
    if register_scale_warps not in (0, 1, 2, 4, 8) or (register_scale_warps and (
            not register_scale_copy or threads // 32
            < (copy_rows + 31) // 32 * register_scale_warps)):
        raise ValueError("coalesced scales require enough waves per M32 row group")
    if not isinstance(ready_pipeline_unroll, bool) or (ready_pipeline_unroll and copy_mode != "ready_pipe"):
        raise ValueError("ready pipeline unroll only applies to its isolated backend")
    if not isinstance(ready_pipeline_live_input, bool) or (ready_pipeline_live_input and copy_mode != "ready_pipe"):
        raise ValueError("conditional ready input only applies to its isolated backend")
    if copy_mode == "ready_pipe" and (k_parts != 1 or input_mode != "tdm"
            or not lds_only_barriers or copy_rows not in (16, 32)
            or register_compact or direct_reserved or map_stage or source_neighbors
            or scale_async or compact_scales or vector_scales or bounded_gather_rows):
        raise ValueError("ready pipeline requires the full-K, disjoint-metadata source consumer")
    if producer_histogram_groups not in (0, 1, 2, 4, 8, 16, 32) or (producer_histogram_groups and (
            not bucket_in_registers or compact_bucket or register_compact or direct_reserved
            or threads % (producer_histogram_groups * 32))):
        raise ValueError("private producer histograms require complete wave groups and strided buckets")
    if not isinstance(producer_deferred_slots, bool) or (producer_deferred_slots and (
            not bucket_in_registers or not producer_histogram_groups
            or (not async_named_fine and (threads != 512 or workers != 512))
            or (chunks != 64 and not shared_large) or experts != 64
            or histogram_transposed or overlap_prefix or early_prefix
            or register_compact or direct_reserved or compact_bucket
            or compact_private_delta or producer_maps or not replicated_prefix)):
        raise ValueError("deferred atomic slots require isolated resident C64/E64 private producers")
    if not isinstance(producer_unconditional_slots, bool) or (
            producer_unconditional_slots and not producer_deferred_slots):
        raise ValueError("unconditional zero-add slots require deferred private producers")
    if not isinstance(early_input_maps, bool) or (early_input_maps and (
            not source_lifting or copy_mode != "blocks" or input_mode != "tdm"
            or not lds_only_barriers or map_stage or compact_bucket or direct_reserved
            or register_compact or k_parts != 1 or copy_rows not in (16, 32)
            or scale_async or compact_scales or vector_scales or register_scale_copy
            or bounded_gather_rows or source_neighbors)):
        raise ValueError("early input maps require the audited full-K M16/M32 lifting consumer")
    if diagnostic_stage not in (2, 3) or not 1 <= poll_sleep <= 64:
        raise ValueError("invalid stage or polling sleep")
    entries = world * tokens * route_k
    minimum = ((entries + experts * 255 + 255) // 256) * 256
    if capacity < minimum:
        raise ValueError("capacity must cover arbitrary routing skew and M256 padding")
    chunk_size = ((entries + chunks * threads - 1) // (chunks * threads)) * threads
    if radix_packed_prefix and 8 * chunk_size > 65535:
        raise ValueError("eight complete producer chunks must fit unsigned 16-bit prefix differences")
    bucket_entries = 1 if direct_reserved else chunks * (1 if compact_bucket or compact_private_delta else experts) * chunk_size
    if entries % count_vector:
        count_vector = 1
    reservation_words = ((chunk_size + threads * count_vector - 1)
                         // (threads * count_vector)) * count_vector
    prefix_workers = (experts // prefix_group if prefix_group else
                      1 if prefix_mode == "single" else
                      experts if prefix_mode == "wg" else experts // (threads // 32))
    if not isinstance(prefix_publisher_wait, bool) or (prefix_publisher_wait and (
            not early_prefix or not wave_barrier or not lds_only_barriers
            or chunks < prefix_workers or private_input_cache or collector_offsets or map_stage)):
        raise ValueError("publisher-only prefix waits require C=E resident producers and direct pack consumers")
    if not isinstance(offsets_lds_barriers, bool) or (offsets_lds_barriers and (
            collector_offsets or not lds_only_barriers)):
        raise ValueError("LDS offset handshakes require private padded offsets")
    barrier_impl = rendezvous_wave if wave_barrier else rendezvous
    count_base, end_base = chunks, chunks + experts
    offset_cache = chunks + 2 * experts
    source_base = offset_cache + (chunks if register_compact or compact_private_delta else 32 if radix_packed_prefix else 0)
    source_records = max(pack_batch * 16, 2 * copy_rows) if inline_maps else pack_batch * 16
    if early_input_maps:
        source_records = 2 * pack_batch * 16
    metadata_entries = max(threads, source_base + source_records)
    role_flags_base = source_base + source_records
    if role_banks_warps:
        metadata_entries = max(metadata_entries, role_flags_base + threads // 16)
    if producer_histogram_groups:
        metadata_entries = max(metadata_entries, producer_histogram_groups * (experts + 1))
    if replicated_prefix:
        prefix_carries = 2 if chunks == 64 else 2 + chunks // 32
        metadata_entries = max(metadata_entries, source_base + threads + prefix_carries)
    staging_rows = 32 if copy_mode in ("asyncpipe", "asyncpipe_swizzle") else copy_rows if copy_mode in ("blocks", "swizzled", "regblocks", "async_single", "async_single_vec", "bounded_tdm", "inlineplan", "tensor3d") else 16
    if copy_mode == "asyncout":
        staging_rows = 2 * copy_rows
    if copy_mode in ("tdm_pipe", "ready_pipe"):
        staging_rows = 2 * copy_rows
    if input_m32_prefetch:
        staging_rows = 2 * input_prefetch_rows
    padding_words = tdm_pad if copy_mode in ("swizzled", "asyncpipe_swizzle") else 2 * tdm_pad
    if compact_scales:
        padding_words = tdm_pad + 1
    if copy_mode == "tdm_pipe" and k_parts != 1:
        padding_words = tdm_pad + 1
    staging_entries = (staging_rows * (hidden // (8 * k_parts) + hidden // (128 * k_parts) + padding_words)
                       if copy_mode != "shuffle4" else 0)
    if register_scale_copy:
        staging_entries = staging_rows * (hidden // 8 + tdm_pad)
    if apre_tensor_output and tensor_stage_rows == 32:
        staging_entries += copy_rows * (hidden // 8)
    pass
    if copy_mode == "bounded_direct":
        staging_entries = 0
    if copy_mode == "bulkstore":
        staging_entries += 16 * (hidden // 8)
    if copy_mode == "input_interleaved":
        staging_entries = copy_rows * (hidden // 8 + hidden // 128 + tdm_pad)
    q_interval, s_interval = 0, 0
    pass
    pass
    pass
    pass
    if block_load_words:
        # The unused pointer preserves the existing range helper signature;
        # the register copier has no payload/scale LDS staging allocation.
        staging_entries = 1
    if register_stage_rows:
        staging_entries = register_stage_rows * (hidden // 8 + tdm_pad)
        if register_stage_tdm_scales:
            staging_entries += 32 * (hidden // 128 + tdm_pad)
    pass
    pass
    if half_tile_staging:
        staging_rows = 8
        staging_entries = 8 * (hidden // 8 + hidden // 128 + 2 * tdm_pad)
    if range_slice_hidden:
        staging_entries = copy_rows * (range_slice_hidden // 8 + range_slice_hidden // 128 + 2 * tdm_pad)
    if packed_input_vmem:
        staging_entries = copy_rows * (hidden // 8 + hidden // 128 + tdm_pad)
    pass
    pass
    if async_named_fine_packet:
        # Payload, including mixed/padding rows, uses bounded register loads.
        # Only the complete M16 ScaleA bank survives. Producer scratch and the
        # immutable prefix/source plan remain in their disjoint metadata area.
        staging_entries = 16 * (hidden // 128 + tdm_pad)
    if live_register_scale_staging and pack_batch * 16 * (hidden // 128 + tdm_pad) > staging_entries:
        raise ValueError("full-live ScaleA prefetch must fit the existing disjoint staging allocation")
    if async_named_direct_allrows:
        # Complete, mixed and padded rows use no shared payload/ScaleA bank.
        # Keep one unused word only for the existing helper ABI.
        staging_entries = 1
    compact_entries = chunk_size if compact_bucket and not register_compact else 0
    lds_bytes = (metadata_entries + staging_entries + compact_entries) * 4
    if async_named_role_native_ready or async_named_native_prefetch_width:
        lds_bytes += 32  # Four native64 ready/free barriers in a disjoint LDS symbol.
    if lds_bytes > 320 * 1024:
        raise ValueError("cooperative LDS exceeds the gfx1250 WGP limit")
    if apre_tensor_output and workers == 512 and (lds_bytes + 2047) // 2048 * 2048 > 160 * 1024:
        raise ValueError("512 cooperative WGs require two rounded LDS allocations per WGP")
    bucket_flags, prefix_flags = 0, chunks
    prefix_role_base = chunks if overlap_prefix else 0
    prefix_participants = chunks + prefix_workers if overlap_prefix else workers if private_input_cache else prefix_workers
    map_flags = chunks + prefix_participants
    map_participants = chunks if direct_reserved else workers
    map_participants = chunks if producer_maps else map_participants
    if prefix_maps_lanes:
        map_participants = experts
    gates_base = map_flags + (map_participants if map_stage or producer_maps or prefix_maps_lanes else 0)
    bucket_gate, prefix_gate = gates_base, gates_base + 1
    map_gate = gates_base + 2
    ticket_base = gates_base + (3 if map_stage or producer_maps else 2)
    compact_offsets_base = ticket_base + workers
    state_entries = compact_offsets_base + (chunks * experts if compact_bucket or compact_private_delta else 0)
    atomic_bucket_counter_base = state_entries
    atomic_bucket_flags = state_entries + atomic_bucket_shards * 32
    if atomic_bucket_shards:
        state_entries = atomic_bucket_flags + atomic_bucket_shards
    atomic_bucket_prefix_base = state_entries
    atomic_bucket_count_base = atomic_bucket_prefix_base + (64 * 64 if atomic_bucket_prefix else 0)
    if atomic_bucket_prefix:
        state_entries = atomic_bucket_count_base + 4 * 64
    early_hist_flags, early_hist_gate = state_entries, state_entries + chunks
    if deferred_histogram_early:
        state_entries += chunks + 1
    shared_header_flags, shared_header_gate = state_entries, state_entries + experts
    if replicated_prefix_shared:
        state_entries += experts + 1
    record_base = (state_entries + 1) // 2 * 2
    if record_stages:
        state_entries = record_base + workers * 8
    if max(entries, bucket_entries, capacity * (hidden // 2)) >= 2**31:
        raise ValueError("cooperative offsets exceed signed i32 bounds")
    signature = kernel_signature(rank=rank, ep=world, t=tokens, h=hidden,
                                 e=experts, k=route_k, cap=capacity, w=workers,
                                 th=threads, p=pack_batch, pad=tdm_pad, og=output_group,
                                 ai=int(input_mode == "async"), out=output_cpol,
                                 cv=count_vector, cp=count_prefetch,
                                 stage=diagnostic_stage, sl=poll_sleep, kp=k_parts,
                                 sh4=int(copy_mode == "shuffle4"), pw=2 if prefix_mode == "single" else int(prefix_mode == "wg"),
                                 wb=int(wave_barrier), cb=int(compact_bucket), inp=input_cpol,
                                 ht=int(histogram_transposed), cbm=int(copy_mode == "blocks"), cr=copy_rows,
                                 sv=int(copy_mode in ("swizzled", "asyncpipe_swizzle")),
                                 ap=int(copy_mode in ("asyncpipe", "asyncpipe_swizzle")),
                                 owb=int(writeback_output), maps=int(map_stage), co=int(collector_offsets),
                                 ga=3 if copy_mode == "column_gather" else 2 if copy_mode == "sorted_gather" else int(copy_mode == "gather"), pc=chunks,
                                 br=int(bucket_in_registers), vi=int(vector_inverse),
                                 lb=int(lds_only_barriers), bs=int(copy_mode == "bulkstore"),
                                 gt=int(global_tasks), rp=int(copy_mode == "regblocks"),
                                 ei=int(expert_interleave), ao=3 if copy_mode == "async_single_vec" else 2 if copy_mode == "async_single" else int(copy_mode == "asyncout"),
                                 rt=int(record_stages), sa=int(scale_async),
                                 sc=int(compact_scales), vs=int(vector_scales),
                                 ip=int(input_prefetch), pp=prefetch_policy,
                                 pd=prefetch_divisor, pr=int(prefetch_reverse))
    if source_neighbors:
        signature += f"_sn{source_neighbors}"
    if copy_mode == "bounded_direct":
        signature += f"_bd{direct_tile_group}"
    if async_scalar_group:
        signature += f"_asg{async_scalar_group}"
    if copy_mode == "blocked_gather":
        signature += f"_gb{gather_block_words}"
    if copy_mode == "bounded_tdm":
        signature += f"_bt{('vmem', 'async', 'gvs').index(bounded_output)}"
    if output_fence:
        signature += "_of1"
    if copy_mode == "inlineplan":
        signature += f"_ip{int(inline_query == 'ballot')}"
        if inline_maps:
            signature += "_ims1"
    if register_compact:
        signature += "_rc1"
    if direct_reserved:
        signature += "_dr1"
    if copy_mode == "tdm_pipe":
        signature += f"_tp1vs{int(pipeline_vector_scales)}"
        if pipeline_input_warps:
            signature += f"_iw{pipeline_input_warps}"
            if pipeline_unroll_stages or pipeline_unsigned_output:
                signature += f"_us{int(pipeline_unroll_stages)}{int(pipeline_unsigned_output)}"
            if pipeline_skip_padding:
                signature += "_zp1"
    if copy_mode == "tensor3d":
        signature += f"_ts{tensor_output_warps}"
    if early_prefix:
        signature += "_ep1"
    if prefix_register_scan:
        signature += "_psr1"
    if prefix_group:
        signature += f"_px{prefix_group}"
    if private_input_cache:
        signature += "_ica1"
    if block_unroll_stages or block_unsigned_output or block_reuse_at_source:
        signature += f"_bu{int(block_unroll_stages)}{int(block_unsigned_output)}r{int(block_reuse_at_source)}"
    if producer_histogram_groups:
        signature += f"_ph{producer_histogram_groups}"
        if producer_deferred_slots:
            signature += "_deferredslots"
            if producer_unconditional_slots:
                signature += "_zeroadd"
    if prefix_publisher_wait or offsets_lds_barriers:
        signature += f"_pl{int(prefix_publisher_wait)}o{int(offsets_lds_barriers)}"
    if early_input_maps:
        signature += "_em1"
    if source_lifting:
        signature += "_slift1"
    if source_window:
        signature += f"_swin{source_window}"
    if output_banks > 1:
        signature += f"_ob{output_banks}"
        if output_bank_address:
            signature += "a1"
    if range_tasks:
        signature += "_range1"
    if expert_group > 1:
        signature += f"_eg{expert_group}"
    if overlap_prefix:
        signature += "_op1"
    if q_then_s_input:
        signature += "_qs1"
    if producer_maps:
        signature += "_pm1"
    if expert_ranges:
        signature += "_er1"
    if range_slice_hidden:
        signature += f"_krange{range_slice_hidden}"
    if packed_input_vmem:
        signature += "_packedvmem1"
    if replicated_prefix:
        signature += f"_replp{replicated_prefix_prefetch}"
    if overlap_collector:
        signature += "_oc1"
    if producer_route_init:
        signature += f"_rinit{producer_route_init}"
    if padding_pipeline:
        signature += f"_padpipe{padding_pipeline_lookahead}"
    if stage_tail_banks:
        signature += f"_stail{stage_tail_banks}"
    if large_async_group:
        signature += f"_lasync{large_async_group}"
    if compact_private_delta:
        signature += f"_pcd{int(compact_offsets_expert_major)}"
    if radix_vector_probes or radix_reuse_before:
        signature += f"_rpv{int(radix_vector_probes)}r{int(radix_reuse_before)}"
    if radix_copyatom_probes:
        signature += "_rpa1"
    if radix_packed_prefix:
        signature += "_rpp1"
    if live_double_buffer:
        signature += f"_lbuf{live_double_buffer}v{int(live_vector_scales)}"
    if register_payload_group:
        signature += f"_rpg{register_payload_group}"
    if apre_tensor_output:
        signature += f"_atdm_m{tensor_stage_rows}i{tensor_input_warps}g{tensor_transpose_group}"
    if inline_radix_input:
        signature += f"_irad{int(inline_radix_defer_maps)}"
    if async_live_group:
        signature += f"_aliv{async_live_group}"
    if payload_block_words:
        signature += f"_pblk{payload_block_words}"
    if immediate_payload_group:
        signature += f"_pimm{immediate_payload_group}"
    if compile_waves_per_eu:
        signature += f"_wpe{compile_waves_per_eu}"
    if wave_owned_input:
        signature += f"_wown{wave_owned_input}"
    if named_group_threads:
        signature += f"_namedg{named_group_threads}"
    if named_banked_output:
        signature += "_namedbanks"
    if prefix_publisher_only or prefix_lds_join or offsets_one_wave:
        signature += f"_pp{int(prefix_publisher_only)}j{int(prefix_lds_join)}s{int(offsets_one_wave)}"
    if block_load_words:
        signature += f"_glb{block_load_words}s{block_load_scale_warps}{block_load_backend}"
    if register_stage_rows:
        signature += f"_rgstage{register_stage_rows}k{int(register_stage_keep)}s{register_stage_scale_warps}"
        if register_stage_v2:
            signature += f"v2s{int(register_stage_tdm_scales)}b{int(register_stage_current_banks)}"
    if source_radix > 2:
        signature += f"_rad{source_radix}"
    if register_scale_copy:
        signature += "_sreg1"
    if bounded_gather_rows:
        signature += f"_bg{bounded_gather_rows}"
    if lane_gather_rows:
        signature += f"_lg{lane_gather_rows}"
    if role_banks_warps:
        signature += (f"_rbw{role_banks_warps}g{role_banks_gather}"
                      f"s{role_banks_sleep}e{int(role_banks_early)}")
        if role_banks_ballot or role_banks_output > 1:
            signature += f"v{int(role_banks_ballot)}b{role_banks_output}"
        if role_banks_full_stripes:
            signature += "f1"
    if live_window_mode >= 0:
        signature += f"_lw{live_window_mode}s{int(live_window_scale_first)}"
        if live_window_counted or live_window_uniform_wait:
            signature += f"c{int(live_window_counted)}u{int(live_window_uniform_wait)}"
    if half_tile_staging:
        signature += "_half8_m16owner"
    if output_lds_lookahead:
        signature += f"_oldsp{output_lds_lookahead}"
    if payload_scale_mode:
        signature += f"_ps{payload_scale_mode}"
    if atomic_bucket_shards:
        signature += f"_ab{atomic_bucket_shards}p{int(atomic_bucket_publisher_only)}"
        if atomic_bucket_dev_ack:
            signature += "_devack"
        if atomic_bucket_prefix:
            signature += "_partialprefix"
    if input_m32_prefetch:
        signature += f"_ipfm{input_prefetch_rows}l{input_m32_prefetch}"
    if async_input_grouped_rows:
        signature += f"_aigr{async_input_grouped_rows}"
    if async_input_payload_layout:
        signature += f"_ail{async_input_payload_layout}"
    if async_output_block_words:
        signature += f"_aob{async_output_block_words}hold{async_output_block_tiles}"
    if async_named_groups:
        signature += ("_anamed2m8pipe" if async_named_double_buffer else
                      "_anamed4m8" if async_named_cohort_rows == 8 else "_anamed2")
    if live_register_rows:
        signature += f"_lrpm{live_register_rows}g{live_register_group}s{int(live_register_scale_staging)}"
    if radix_source_wholewave or radix_source_live_specialization:
        signature += f"_rsww{int(radix_source_wholewave)}live{int(radix_source_live_specialization)}"
    if async_named_prefetch:
        signature += f"_anprefetchh{async_named_prefetch_tail}th{async_named_prefetch_threads}c{int(async_named_prefetch_carry)}"
    if async_named_source_mode:
        signature += f"_ansrc{async_named_source_mode}"
    if async_named_split_prefetch:
        signature += f"_ansplit{async_named_split_prefetch}"
    if async_named_live_prefix or async_named_zero_padding:
        signature += f"_anliveprefix{int(async_named_live_prefix)}zero{int(async_named_zero_padding)}"
    if async_named_fine:
        signature += "_anfine1"
    if async_named_fine_wg:
        signature += "_anfinewg1"
    if async_named_fine_packet:
        signature += f"_anfinepacket{async_named_fine_packet}g{async_named_fine_packet_group}"
    if async_named_fine_packet_shuffle:
        signature += "_packetshuffled"
    if replicated_prefix_shared:
        signature += f"_sharedheader{chunks}"
    if replicated_prefix_shared_direct:
        signature += f"_directheader{replicated_prefix_shared_direct}"
    if async_named_input_tdm:
        signature += "_namedinputtdm1"
    if async_named_input_gvs:
        signature += f"_namedinputgvs{int(async_named_input_gvs)}"
    if padding_gvs_group:
        signature += f"_paddinggvs{padding_gvs_group}"
    if async_named_register_prefetch:
        signature += f"_regprefetchi{async_named_register_prefetch}g{async_named_register_output_group}wg{int(async_named_register_prefetch_wg)}"
    if async_named_apre_tensor_output:
        signature += f"_asyncapretensori{async_named_apre_tensor_output}g{async_named_apre_tensor_group}"
    if async_named_padded_tdm_output_warps:
        signature += f"_paddedtdmbanksw{async_named_padded_tdm_output_warps}"
    if async_named_roles:
        signature += f"_namedroles{async_named_roles}tdm{int(async_named_role_tdm)}"
    if async_named_roles_split:
        signature += "_rolesonesided"
    if async_named_role_cohorts != 1:
        signature += f"_rolecohorts{async_named_role_cohorts}"
    if async_named_role_output_banks:
        signature += f"_roleob{async_named_role_output_banks}"
    if async_named_role_buffered:
        signature += "_rolebuffered"
    if async_named_role_half_buffered:
        signature += "_rolehalfbuffered"
    if async_named_direct_packets:
        signature += f"_andirectpacket{async_named_direct_packets}"
    if async_named_packed_tdm:
        signature += f"_anpackedtdm{async_named_packed_tdm}"
    if async_named_direct_banks:
        signature += f"_andirectbanks{async_named_direct_banks}"
    if async_named_register_scale:
        signature += "_andirectscale1"
    if async_named_direct_allrows:
        signature += "_andirectallrows1"
    if async_named_double_buffer_fullwave:
        signature += "_anfullwave_m8"
    if async_named_uniform_m16:
        signature += f"_anum16src{async_named_uniform_m16}"
    if copy_task_order:
        signature += f"_ctorder{copy_task_order}"
    if async_named_role_output_async:
        signature += f"_roleasyncout{async_named_role_output_async}"
    if async_named_role_native_ready:
        signature += f"_nativeready{async_named_role_native_ready}"
    if async_named_native_prefetch_width:
        signature += f"_nativewgpf{async_named_native_prefetch_width}"
    if source_ready_scope:
        signature += f"_srcrange{source_ready_scope}v{source_ready_vector}"
    if async_named_payload_layout:
        signature += f"_anpayloadlayout{async_named_payload_layout}"
    if async_named_source_planning:
        signature += f"_anplan{async_named_source_planning}"
    if deferred_histogram_early:
        signature += "_deferredhistearly"
    if deferred_histogram_copy_collector:
        signature += "_deferredhistcopycollector"
    if deferred_histogram_reader_group:
        signature += f"_histreadg{deferred_histogram_reader_group}"
    if wave_row_slice_hidden:
        signature += f"_wrm8k{wave_row_slice_hidden}x{int(wave_row_slice_swizzled)}"
    if wave_full_rows:
        signature += f"_wfullm{wave_full_rows}x{int(wave_full_swizzled)}"
    if replicated_prefix_scan_mode or replicated_prefix_vector_load:
        signature += f"_rps{replicated_prefix_scan_mode}v{int(replicated_prefix_vector_load)}"
    if prefix_maps_lanes:
        signature += f"_pxmaps{prefix_maps_lanes}"
    if register_scale_warps:
        signature += f"_sw{register_scale_warps}"
    if copy_mode == "ready_pipe":
        signature += f"_ru{int(ready_pipeline_unroll)}l{int(ready_pipeline_live_input)}"
    kernel_name = f"uniq_route_cooperative_{signature}"
    if len(kernel_name) > 250:
        # Keep dump directory components below the Linux NAME_MAX limit while
        # retaining a unique, deterministic specialization name.
        kernel_name = kernel_name[:215] + "_" + hashlib.sha256(signature.encode()).hexdigest()[:16]

    @flyc.kernel(name=kernel_name, known_block_size=(threads, 1, 1))
    def kernel(ids: fx.Pointer, payload: fx.Pointer, scales: fx.Pointer,
               weights: fx.Pointer, buckets: fx.Pointer, histogram: fx.Pointer,
               prefix: fx.Pointer, counts: fx.Pointer, starts: fx.Pointer,
               ends: fx.Pointer, cursors: fx.Pointer, routes: fx.Pointer,
               inverse: fx.Pointer, row_weights: fx.Pointer, output: fx.Pointer,
               output_scales: fx.Pointer, state: fx.Pointer):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        copy_bid = copy_task_number(bid, copy_task_order)
        allocator = fx.SharedAllocator()
        metadata = allocator.allocate(fx.Array[fx.Int32, metadata_entries]).peek()
        pass
        staging = allocator.allocate(fx.Array[fx.Int32, staging_entries]).peek()
        pass
        ib = view(ids, unit_elems=count_vector, unit_stride=1, num_records_bytes=entries * 4)
        bb, hb, pb, sb = view(buckets), view(histogram), view(prefix), view(state)
        rb = view(routes)
        # FlyDSL's dynamic-if liveness analysis sees assignments in nested
        # constexpr branches. Initialize the carried type for every backend;
        # unused reservations disappear from non-reserved specializations.
        held_reservations = fx.Vector.filled(reservation_words, -1, fx.Int32)
        # FlyDSL has no typed readfirstlane. Make broadcast values uniform
        # before they control loops containing WG barriers.
        ticket = fx.Int32(load(sb, ticket_base + bid, cache_modifier=CPOL_DEV)) ^ 1
        ticket = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, ticket))
        pass
        pass
        if bid < chunks:
            produce_deferred_hist_ready(ids, buckets, histogram, routes,
                metadata.ptr, state, ticket, early_hist_flags,
                rank, entries, experts, chunks, chunk_size,
                threads, count_vector, producer_histogram_groups, bid)
        pass
        publish_complete_buckets(state, ticket, bucket_flags, chunks, bucket_gate,
            atomic_bucket_counter_base, atomic_bucket_flags, atomic_bucket_shards)
        # Only immutable histogram data is consumed before private
        # prefix/header work. Source planning still waits complete shards.
        # A nonproducer collector can observe histogram-ready while
        # producers are still writing their buckets. Only this gate's
        # collector changes; the later full bucket acquire stays intact.
        await_histograms(state, ticket, early_hist_flags, chunks,
                         0, workers, early_hist_gate, poll_sleep)
        pass

        pass
        scan_replicated_prefix_narrow(histogram, prefix, counts, cursors, starts, ends,
            metadata.ptr, copy_bid // (workers // experts), workers // experts,
            threads, source_base, replicated_prefix_prefetch,
            replicated_prefix_scan_mode, replicated_prefix_vector_load, copy_task_order)
        # This mode has no readers of prefix flags/gate during the launch.
        # Keep their serial-replay bookkeeping without a cross-WG wait.
        if (bid < prefix_workers) & (tid == 0):
            store(sb, prefix_flags + bid, ticket, cache_modifier=CPOL_DEV)
        if (bid == 0) & (tid == 0):
            store(sb, prefix_gate, ticket, cache_modifier=CPOL_DEV)
        await_complete_buckets(state, ticket, atomic_bucket_flags,
                               atomic_bucket_shards, poll_sleep)

        pass  # Padded offsets already belong to this WG's private header.

        pass
        pass
        total_end = fx.Int32(fx.rocdl.readfirstlane(
            fx.Int32.ir_type, fx.Int32(metadata.ptr[end_base + experts - 1])))
        inv4 = view(inverse, fx.Int32, unit_elems=4, unit_stride=1)
        for row in range(total_end + (bid * threads + tid) * 4,
                         capacity, workers * threads * 4):
            store(inv4, row, fx.Vector.filled(4, -1, fx.Int32),
                  fx.Int32, 4, cache_modifier=CPOL_DEV)
        pass
        worker_quota = workers // (experts * (range_slices if const_expr(range_slice_hidden) else k_parts))
        pass
        expert = copy_bid // (worker_quota * k_parts)
        worker, k_part = copy_bid // k_parts % worker_quota, copy_bid % k_parts
        pass
        total = fx.Int32(fx.rocdl.readfirstlane(
            fx.Int32.ir_type, fx.Int32(metadata.ptr[count_base + expert])))
        end = fx.Int32(fx.rocdl.readfirstlane(
            fx.Int32.ir_type, fx.Int32(metadata.ptr[end_base + expert])))
        padded = ((total + 255) // 256) * 256
        start = end - padded
        pass
        coarse_prefix = fx.Vector.filled(max(7, source_radix - 1), 0, fx.Int32)
        coarse_prefix = cache_coarse_prefix(metadata.ptr, source_radix, chunks)
        pass
        copy_expert_range(payload, scales, output, output_scales,
            staging.ptr, metadata.ptr, metadata.ptr, buckets, weights, routes, inverse,
            row_weights, state, ticket, expert, total, start, padded, worker, worker_quota,
            hidden, world * tokens, chunks, experts, chunk_size, route_k,
            pack_batch * 16, copy_rows, threads, source_base, tdm_pad,
            output_group, input_cpol, output_cpol, output_banks, coarse_prefix, source_radix,
            offset_cache if const_expr(compact_private_delta) else 0,
            radix_vector_probes, radix_reuse_before, radix_copyatom_probes,
            offset_cache if const_expr(radix_packed_prefix) else 0,
            live_double_buffer, live_vector_scales, vector_scales, register_payload_group,
            apre_tensor_output, tensor_input_warps, tensor_transpose_group, capacity,
            tensor_stage_rows, inline_radix_input, inline_radix_defer_maps, async_live_group,
            payload_block_words, immediate_payload_group, wave_owned_input,
            named_group_threads, padding_pipeline, padding_pipeline_lookahead,
            producer_maps or prefix_maps_lanes > 0, output_bank_address, stage_tail_banks, large_async_group,
            named_banked_output, output_lds_lookahead, packed_input_vmem, payload_scale_mode,
            input_m32_prefetch, input_prefetch_rows, input_mode,
            async_input_grouped_rows, async_input_payload_layout,
            wave_row_slice_hidden, wave_row_slice_swizzled,
            wave_full_rows, wave_full_swizzled, async_output_block_words,
            async_output_block_tiles, async_named_groups, async_named_cohort_rows,
            async_named_double_buffer, live_register_rows, live_register_group,
            live_register_scale_staging, radix_source_wholewave,
            radix_source_live_specialization, async_named_prefetch,
            async_named_prefetch_tail, async_named_prefetch_threads,
            async_named_prefetch_carry, async_named_source_mode,
            async_named_split_prefetch=async_named_split_prefetch,
            async_named_live_prefix=async_named_live_prefix,
            async_named_zero_padding=async_named_zero_padding,
            async_named_payload_layout=async_named_payload_layout,
            async_named_source_planning=async_named_source_planning,
            async_named_fine=async_named_fine,
            async_named_fine_wg=async_named_fine_wg,
            async_named_fine_packet=async_named_fine_packet,
            async_named_fine_packet_group=async_named_fine_packet_group,
            async_named_fine_packet_shuffle=async_named_fine_packet_shuffle,
            async_named_input_tdm=async_named_input_tdm,
            async_named_roles=async_named_roles,
            async_named_role_tdm=async_named_role_tdm,
            async_named_roles_split=async_named_roles_split,
            async_named_role_cohorts=async_named_role_cohorts,
            async_named_role_output_banks=async_named_role_output_banks,
            async_named_role_buffered=async_named_role_buffered,
            async_named_role_half_buffered=async_named_role_half_buffered,
            async_named_direct_packets=async_named_direct_packets,
            async_named_packed_tdm=async_named_packed_tdm,
            async_named_direct_banks=async_named_direct_banks,
            async_named_register_scale=async_named_register_scale,
            async_named_direct_allrows=async_named_direct_allrows,
            async_named_double_buffer_fullwave=async_named_double_buffer_fullwave,
            async_named_uniform_m16=async_named_uniform_m16,
            async_named_role_output_async=async_named_role_output_async,
            async_named_role_native_ready=async_named_role_native_ready,
            async_named_native_prefetch_width=async_named_native_prefetch_width,
            async_named_input_gvs=async_named_input_gvs,
            padding_gvs_group=padding_gvs_group,
            async_named_register_prefetch=async_named_register_prefetch,
            async_named_register_output_group=async_named_register_output_group,
            async_named_register_prefetch_wg=async_named_register_prefetch_wg,
            async_named_apre_tensor_output=async_named_apre_tensor_output,
            async_named_apre_tensor_group=async_named_apre_tensor_group,
            async_named_padded_tdm_output_warps=async_named_padded_tdm_output_warps,
            source_ready_scope=source_ready_scope,
            source_ready_vector=source_ready_vector,
            source_ready_flags=bucket_flags, source_ready_sleep=poll_sleep)
        # The ordinary fixed-batch loop has no tasks in this backend.
        task_begin, task_limit, task_stride = fx.Int32(0), fx.Int32(0), pack_batch * 16
        selected_expert, selected_total = fx.Int32(0), fx.Int32(0)
        selected_start, selected_end = fx.Int32(0), fx.Int32(0)
        for task in range(task_begin, task_limit, task_stride):
            task_expert, task_total, task_start = expert, total, start
            relative, destination = task, start + task
            pass
            prepare_radix_sources(metadata.ptr, buckets, weights, routes, inverse, row_weights,
                task_expert, task_total, task_start, destination, fx.Int32(pack_batch * 16),
                experts, chunk_size, route_k, pack_batch * 16, threads,
                source_base, coarse_prefix, source_radix, 0,
                radix_vector_probes, radix_reuse_before, radix_copyatom_probes)
            copy_block_task(payload, scales, output, output_scales, staging.ptr,
                metadata.ptr + source_base, destination, task_total - relative,
                hidden, world * tokens, copy_rows, threads, tdm_pad, pack_batch,
                output_group, input_mode, input_cpol, output_cpol, lds_only_barriers,
                scale_async, compact_scales, vector_scales, output_fence,
                block_unroll_stages, block_unsigned_output, block_reuse_at_source,
                register_scale_copy, bounded_gather_rows, register_scale_warps,
                output_banks, output_bank_address, q_then_s_input)
            pass
        _dev_release()
        pass
        fx.gpu.barrier()
        if tid == 0:
            store(sb, ticket_base + bid, ticket, cache_modifier=CPOL_DEV)
        pass

    @flyc.jit
    def run(ids: fx.Pointer, payload: fx.Pointer, scales: fx.Pointer,
            weights: fx.Pointer, buckets: fx.Pointer, histogram: fx.Pointer,
            prefix: fx.Pointer, counts: fx.Pointer, starts: fx.Pointer,
            ends: fx.Pointer, cursors: fx.Pointer, routes: fx.Pointer,
            inverse: fx.Pointer, row_weights: fx.Pointer, output: fx.Pointer,
            output_scales: fx.Pointer, state: fx.Pointer, stream: fx.Stream):
        kernel(ids, payload, scales, weights, buckets, histogram, prefix, counts,
               starts, ends, cursors, routes, inverse, row_weights, output,
               output_scales, state).launch(grid=(workers, 1, 1), block=(threads, 1, 1),
                                           stream=stream, unit_attrs=["cooperative"])

    return {"run": run, "backend": "cooperative", "chunks": chunks,
            "compile_hints": {"waves_per_eu": compile_waves_per_eu} if compile_waves_per_eu else {},
            "immediate_payload_group": immediate_payload_group,
            "wave_owned_input": wave_owned_input,
            "chunk_size": chunk_size, "bucket_entries": bucket_entries,
            "histogram_entries": chunks * experts, "prefix_entries": experts * chunks,
            "state_entries": state_entries, "lds_bytes": lds_bytes,
            "workers": workers, "threads": threads, "pack_batch": pack_batch,
            "diagnostic_stage": diagnostic_stage, "epoch_reset": False,
            "cooperative": True, "ticket_base": ticket_base,
            "prefix_workers": prefix_workers, "count_vector": count_vector,
            "k_parts": k_parts, "copy_mode": copy_mode,
            "prefix_mode": prefix_mode, "wave_barrier": wave_barrier,
            "compact_bucket": compact_bucket, "compact_offsets_base": compact_offsets_base,
            "compact_private_delta": compact_private_delta,
            "compact_offsets_expert_major": compact_offsets_expert_major,
            "expert_ranges": expert_ranges, "source_radix": source_radix,
            "range_slice_hidden": range_slice_hidden, "range_slices": range_slices,
            "packed_input_vmem": packed_input_vmem,
            "replicated_prefix": replicated_prefix,
            "replicated_prefix_prefetch": replicated_prefix_prefetch,
            "replicated_prefix_scan_mode": replicated_prefix_scan_mode,
            "replicated_prefix_vector_load": replicated_prefix_vector_load,
            "deferred_histogram_early": deferred_histogram_early,
            "deferred_histogram_copy_collector": deferred_histogram_copy_collector,
            "async_named_split_prefetch": async_named_split_prefetch,
            "async_named_live_prefix": async_named_live_prefix,
            "async_named_fine": async_named_fine,
            "async_named_fine_wg": async_named_fine_wg,
            "async_named_fine_packet": async_named_fine_packet,
            "async_named_fine_packet_group": async_named_fine_packet_group,
            "async_named_fine_packet_shuffle": async_named_fine_packet_shuffle,
            "replicated_prefix_shared": replicated_prefix_shared,
            "async_named_input_tdm": async_named_input_tdm,
            "async_named_roles": async_named_roles,
            "async_named_role_tdm": async_named_role_tdm,
            "async_named_roles_split": async_named_roles_split,
            "async_named_role_cohorts": async_named_role_cohorts,
            "async_named_role_output_banks": async_named_role_output_banks,
            "async_named_role_buffered": async_named_role_buffered,
            "async_named_role_half_buffered": async_named_role_half_buffered,
            "async_named_direct_packets": async_named_direct_packets,
            "async_named_packed_tdm": async_named_packed_tdm,
            "async_named_direct_banks": async_named_direct_banks,
            "async_named_register_scale": async_named_register_scale,
            "async_named_direct_allrows": async_named_direct_allrows,
            "async_named_double_buffer_fullwave": async_named_double_buffer_fullwave,
            "async_named_uniform_m16": async_named_uniform_m16,
            "copy_task_order": copy_task_order,
            "async_named_role_output_async": async_named_role_output_async,
            "async_named_role_native_ready": async_named_role_native_ready,
            "async_named_native_prefetch_width": async_named_native_prefetch_width,
            "async_named_input_gvs": async_named_input_gvs,
            "padding_gvs_group": padding_gvs_group,
            "async_named_register_prefetch": async_named_register_prefetch,
            "async_named_register_output_group": async_named_register_output_group,
            "async_named_register_prefetch_wg": async_named_register_prefetch_wg,
            "async_named_apre_tensor_output": async_named_apre_tensor_output,
            "async_named_apre_tensor_group": async_named_apre_tensor_group,
            "async_named_padded_tdm_output_warps": async_named_padded_tdm_output_warps,
            "source_ready_scope": source_ready_scope,
            "source_ready_vector": source_ready_vector,
            "shared_header_flags": shared_header_flags,
            "shared_header_gate": shared_header_gate,
            "async_named_zero_padding": async_named_zero_padding,
            "async_named_payload_layout": async_named_payload_layout,
            "async_named_source_planning": async_named_source_planning,
            "deferred_histogram_reader_group": deferred_histogram_reader_group,
            "early_hist_flags": early_hist_flags,
            "early_hist_gate": early_hist_gate,
            "payload_scale_mode": payload_scale_mode,
            "atomic_bucket_shards": atomic_bucket_shards,
            "atomic_bucket_counter_base": atomic_bucket_counter_base,
            "atomic_bucket_flags": atomic_bucket_flags,
            "atomic_bucket_publisher_only": atomic_bucket_publisher_only,
            "atomic_bucket_dev_ack": atomic_bucket_dev_ack,
            "atomic_bucket_prefix": atomic_bucket_prefix,
            "atomic_bucket_prefix_base": atomic_bucket_prefix_base,
            "atomic_bucket_count_base": atomic_bucket_count_base,
            "async_input_grouped_rows": async_input_grouped_rows,
            "async_input_payload_layout": async_input_payload_layout,
            "async_output_block_words": async_output_block_words,
            "async_output_block_tiles": async_output_block_tiles,
            "async_named_groups": async_named_groups,
            "async_named_cohort_rows": async_named_cohort_rows,
            "async_named_double_buffer": async_named_double_buffer,
            "live_register_rows": live_register_rows,
            "live_register_group": live_register_group,
            "live_register_scale_staging": live_register_scale_staging,
            "radix_source_wholewave": radix_source_wholewave,
            "radix_source_live_specialization": radix_source_live_specialization,
            "async_named_prefetch": async_named_prefetch,
            "async_named_prefetch_tail": async_named_prefetch_tail,
            "async_named_prefetch_threads": async_named_prefetch_threads,
            "async_named_prefetch_carry": async_named_prefetch_carry,
            "async_named_source_mode": async_named_source_mode,
            "wave_row_slice_hidden": wave_row_slice_hidden,
            "wave_row_slice_swizzled": wave_row_slice_swizzled,
            "wave_full_rows": wave_full_rows,
            "wave_full_swizzled": wave_full_swizzled,
            "input_m32_prefetch": input_m32_prefetch,
            "input_prefetch_rows": input_prefetch_rows,
            "producer_route_init": producer_route_init,
            "stage_tail_banks": stage_tail_banks,
            "large_async_group": large_async_group,
            "named_banked_output": named_banked_output,
            "block_load_words": block_load_words,
            "block_load_scale_warps": block_load_scale_warps,
            "block_load_backend": block_load_backend,
            "register_stage_rows": register_stage_rows,
            "register_stage_keep": register_stage_keep,
            "register_stage_scale_warps": register_stage_scale_warps,
            "register_stage_v2": register_stage_v2,
            "register_stage_tdm_scales": register_stage_tdm_scales,
            "register_stage_current_banks": register_stage_current_banks,
            "prefix_publisher_only": prefix_publisher_only,
            "prefix_lds_join": prefix_lds_join,
            "offsets_one_wave": offsets_one_wave,
            "padding_pipeline": padding_pipeline,
            "padding_pipeline_lookahead": padding_pipeline_lookahead,
            "radix_vector_probes": radix_vector_probes, "radix_reuse_before": radix_reuse_before,
            "radix_copyatom_probes": radix_copyatom_probes,
            "radix_packed_prefix": radix_packed_prefix,
            "live_double_buffer": live_double_buffer, "live_vector_scales": live_vector_scales,
            "register_payload_group": register_payload_group,
            "apre_tensor_output": apre_tensor_output, "tensor_input_warps": tensor_input_warps,
            "tensor_transpose_group": tensor_transpose_group,
            "tensor_stage_rows": tensor_stage_rows,
            "histogram_transposed": histogram_transposed, "copy_rows": copy_rows,
            "writeback_output": writeback_output, "map_stage": map_stage,
            "collector_offsets": collector_offsets, "producer_chunks": chunks,
            "bucket_in_registers": bucket_in_registers, "vector_inverse": vector_inverse,
            "lds_only_barriers": lds_only_barriers, "global_tasks": global_tasks,
            "expert_interleave": expert_interleave,
            "record_stages": record_stages, "record_base": record_base,
            "lane_gather_rows": lane_gather_rows,
            "role_banks_warps": role_banks_warps, "role_banks_gather": role_banks_gather,
            "role_banks_sleep": role_banks_sleep, "role_banks_early": role_banks_early,
            "role_banks_ballot": role_banks_ballot, "role_banks_output": role_banks_output,
            "role_banks_full_stripes": role_banks_full_stripes,
            "live_window_mode": live_window_mode,
            "live_window_scale_first": live_window_scale_first,
            "live_window_counted": live_window_counted,
            "live_window_uniform_wait": live_window_uniform_wait,
            "half_tile_staging": half_tile_staging,
            "output_lds_lookahead": output_lds_lookahead,
            "prefix_maps_lanes": prefix_maps_lanes,
            "role_flags_base": role_flags_base,
            "kernel_name": kernel_name, "source_neighbors": source_neighbors,
            "direct_tile_group": direct_tile_group,
            "async_scalar_group": async_scalar_group,
            "gather_block_words": gather_block_words, "bounded_output": bounded_output,
            "output_fence": output_fence, "inline_query": inline_query,
            "inline_maps": inline_maps, "register_compact": register_compact,
            "direct_reserved": direct_reserved, "pipeline_vector_scales": pipeline_vector_scales,
            "tensor_output_warps": tensor_output_warps, "early_prefix": early_prefix,
            "pipeline_input_warps": pipeline_input_warps,
            "prefix_register_scan": prefix_register_scan,
            "pipeline_unroll_stages": pipeline_unroll_stages,
            "pipeline_unsigned_output": pipeline_unsigned_output,
            "pipeline_skip_padding": pipeline_skip_padding,
            "private_input_cache": private_input_cache,
            "prefix_participants": prefix_participants,
            "block_unroll_stages": block_unroll_stages,
            "block_unsigned_output": block_unsigned_output,
            "block_reuse_at_source": block_reuse_at_source,
            "source_lifting": source_lifting,
            "register_scale_copy": register_scale_copy,
            "bounded_gather_rows": bounded_gather_rows,
            "register_scale_warps": register_scale_warps,
            "ready_pipeline_unroll": ready_pipeline_unroll,
            "ready_pipeline_live_input": ready_pipeline_live_input,
            "producer_histogram_groups": producer_histogram_groups,
            "producer_deferred_slots": producer_deferred_slots,
            "producer_unconditional_slots": producer_unconditional_slots,
            "prefix_publisher_wait": prefix_publisher_wait,
            "offsets_lds_barriers": offsets_lds_barriers,
            "early_input_maps": early_input_maps}
