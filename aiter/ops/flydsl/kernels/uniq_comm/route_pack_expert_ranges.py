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
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load, buf_copy_store as store, ptr_buf_tensor as view,
)
from .route_pack_barriers import stage_barrier
from .route_pack_copy_blocks import copy_blocks
from .route_pack_copy_padding_zeros import fill_padding_stage
from .route_pack_copy_named_subgroups import allocate_named_barrier
from .route_pack_copy_grouped_async_live import copy_grouped_async_live
from .route_pack_copy_named_async_live import copy_named_async_live
from .route_pack_protocol import CPOL_DEV
from .route_pack_radix_sources import prepare_radix_sources


@flyc.jit
def copy_expert_range(payload: fx.Pointer, scales: fx.Pointer,
                       output: fx.Pointer, output_scales: fx.Pointer,
                       staging: fx.Pointer, metadata: fx.Pointer,
                       native_barriers: fx.Pointer,
                       buckets: fx.Pointer, weights: fx.Pointer,
                       routes: fx.Pointer, inverse: fx.Pointer,
                       row_weights: fx.Pointer, state: fx.Pointer, ticket: fx.Int32,
                       expert: fx.Int32,
                       total: fx.Int32, start: fx.Int32, padded: fx.Int32,
                       worker: fx.Int32, quota: fx.Constexpr[int],
                       hidden: fx.Constexpr[int], receive_rows: fx.Constexpr[int],
                       chunks: fx.Constexpr[int], experts: fx.Constexpr[int],
                       chunk_size: fx.Constexpr[int], route_k: fx.Constexpr[int],
                       batch_rows: fx.Constexpr[int], rows: fx.Constexpr[int],
                       threads: fx.Constexpr[int], source_base: fx.Constexpr[int],
                       pad: fx.Constexpr[int], group: fx.Constexpr[int],
                       input_cpol: fx.Constexpr[int], output_cpol: fx.Constexpr[int],
                       output_banks: fx.Constexpr[int],
                       coarse: fx.Vector, radix: fx.Constexpr[int],
                       compact_delta_base: fx.Constexpr[int] = 0,
                       vector_probes: fx.Constexpr[bool] = False,
                       reuse_before: fx.Constexpr[bool] = False,
                       copy_atom_probes: fx.Constexpr[bool] = False,
                       packed_prefix_base: fx.Constexpr[int] = 0,
                       live_double_buffer: fx.Constexpr[int] = 0,
                       live_vector_scales: fx.Constexpr[bool] = False,
                       output_scale_vectors: fx.Constexpr[bool] = False,
                       register_payload_group: fx.Constexpr[int] = 0,
                       apre_tensor_output: fx.Constexpr[bool] = False,
                       tensor_input_warps: fx.Constexpr[int] = 8,
                       tensor_transpose_group: fx.Constexpr[int] = 1,
                       capacity: fx.Constexpr[int] = 0,
                       tensor_stage_rows: fx.Constexpr[int] = 32,
                       inline_radix_input: fx.Constexpr[bool] = False,
                       inline_radix_defer_maps: fx.Constexpr[bool] = True,
                       async_live_group: fx.Constexpr[int] = 0,
                       payload_block_words: fx.Constexpr[int] = 0,
                       immediate_payload_group: fx.Constexpr[int] = 0,
                       wave_owned_input: fx.Constexpr[str] = "",
                       named_group_threads: fx.Constexpr[int] = 0,
                       padding_pipeline: fx.Constexpr[bool] = False,
                       padding_pipeline_lookahead: fx.Constexpr[int] = 2,
                       producer_mapped: fx.Constexpr[bool] = False,
                       output_addresses: fx.Constexpr[bool] = False,
                       stage_tail_banks: fx.Constexpr[int] = 0,
                       large_async_group: fx.Constexpr[int] = 0,
                       named_banked_output: fx.Constexpr[bool] = False,
                       output_lds_lookahead: fx.Constexpr[int] = 0,
                       packed_input_vmem: fx.Constexpr[bool] = False,
                       payload_scale_mode: fx.Constexpr[int] = 0,
                       input_m32_prefetch: fx.Constexpr[int] = 0,
                       input_prefetch_rows: fx.Constexpr[int] = 32,
                       input_mode: fx.Constexpr[str] = "tdm",
                       async_input_grouped_rows: fx.Constexpr[int] = 0,
                       async_input_payload_layout: fx.Constexpr[int] = 0,
                       wave_row_slice_hidden: fx.Constexpr[int] = 0,
                       wave_row_slice_swizzled: fx.Constexpr[bool] = False,
                       wave_full_rows: fx.Constexpr[int] = 0,
                        wave_full_swizzled: fx.Constexpr[bool] = False,
                        async_output_block_words: fx.Constexpr[int] = 0,
                        async_output_block_tiles: fx.Constexpr[int] = 2,
                         async_named_groups: fx.Constexpr[bool] = False,
                         async_named_cohort_rows: fx.Constexpr[int] = 16,
                         async_named_double_buffer: fx.Constexpr[bool] = False,
                         live_register_rows: fx.Constexpr[int] = 0,
                         live_register_group: fx.Constexpr[int] = 4,
                         live_register_scale_staging: fx.Constexpr[bool] = False,
                         radix_source_wholewave: fx.Constexpr[bool] = False,
                         radix_source_live_specialization: fx.Constexpr[bool] = False,
                         async_named_prefetch: fx.Constexpr[bool] = False,
                         async_named_prefetch_tail: fx.Constexpr[int] = 0,
                         async_named_prefetch_threads: fx.Constexpr[int] = 256,
                         async_named_prefetch_carry: fx.Constexpr[bool] = False,
                         async_named_source_mode: fx.Constexpr[int] = 0,
                          async_named_split_prefetch: fx.Constexpr[int] = 0,
                          async_named_live_prefix: fx.Constexpr[bool] = False,
                          async_named_zero_padding: fx.Constexpr[bool] = False,
                          async_named_payload_layout: fx.Constexpr[int] = 0,
                          async_named_source_planning: fx.Constexpr[int] = 0,
                          async_named_fine: fx.Constexpr[bool] = False,
                          async_named_fine_wg: fx.Constexpr[bool] = False,
                          async_named_fine_packet: fx.Constexpr[int] = 0,
                          async_named_fine_packet_group: fx.Constexpr[int] = 2,
                          async_named_fine_packet_shuffle: fx.Constexpr[bool] = False,
                          async_named_input_tdm: fx.Constexpr[bool] = False,
                          dense_entries: fx.Constexpr[int] = 0,
                          dense_paired_weights: fx.Constexpr[bool] = True,
                          async_named_roles: fx.Constexpr[int] = 0,
                          async_named_role_tdm: fx.Constexpr[bool] = False,
                          async_named_roles_split: fx.Constexpr[bool] = False,
                           async_named_role_cohorts: fx.Constexpr[int] = 1,
                           async_named_role_output_banks: fx.Constexpr[int] = 0,
                           async_named_role_buffered: fx.Constexpr[bool] = False,
                           async_named_role_half_buffered: fx.Constexpr[bool] = False,
                           source_ready_scope: fx.Constexpr[int] = 0,
                           source_ready_vector: fx.Constexpr[int] = 1,
                           source_ready_flags: fx.Constexpr[int] = 0,
                           source_ready_sleep: fx.Constexpr[int] = 1,
                           async_named_direct_packets: fx.Constexpr[int] = 0,
                           async_named_packed_tdm: fx.Constexpr[int] = 0,
                           async_named_direct_banks: fx.Constexpr[int] = 0,
                           async_named_register_scale: fx.Constexpr[bool] = False,
                           async_named_direct_allrows: fx.Constexpr[bool] = False,
                           async_named_double_buffer_fullwave: fx.Constexpr[bool] = False,
                           async_named_uniform_m16: fx.Constexpr[int] = 0,
                           async_named_role_output_async: fx.Constexpr[int] = 0,
                           async_named_role_native_ready: fx.Constexpr[int] = 0,
                           async_named_native_prefetch_width: fx.Constexpr[int] = 0,
                           async_named_input_gvs: fx.Constexpr[int] = 0,
                           padding_gvs_group: fx.Constexpr[int] = 0,
                           async_named_register_prefetch: fx.Constexpr[int] = 0,
                           async_named_register_output_group: fx.Constexpr[int] = 4,
                           async_named_register_prefetch_wg: fx.Constexpr[bool] = False,
                           async_named_apre_tensor_output: fx.Constexpr[int] = 0,
                           async_named_apre_tensor_group: fx.Constexpr[int] = 4,
                           async_named_padded_tdm_output_warps: fx.Constexpr[int] = 0):
    span = ((padded + quota * rows - 1) // (quota * rows)) * rows
    begin = start + worker * span
    limit = fx.min(begin + span, start + padded)
    pass
    register_banks = output_banks
    pass
    held_tail = fx.Vector.filled(max(1, stage_tail_banks) * 5, 0, fx.Int32)
    plan_first, plan_second = fx.Int32(0), fx.Int32(0)
    pass
    for destination in range(begin, limit, batch_rows):
        actual_rows = fx.min(batch_rows, limit - destination)
        pass
        source_planned = fx.Int32(0)
        pass
        prepare_radix_sources(metadata, buckets, weights, routes, inverse, row_weights,
            expert, total, start, destination, actual_rows, experts, chunk_size,
            route_k, batch_rows, threads, source_base, coarse, radix, compact_delta_base,
            vector_probes, reuse_before, copy_atom_probes, packed_prefix_base, chunks,
            radix_source_wholewave, False)
        live_rows = total - (destination - start)
        pipeline_batch = actual_rows <= 0
        pass
        stages = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, actual_rows // rows))
        pass
        first_stage = fx.Int32(0)
        named_rows = actual_rows
        named_rows = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type,
            fx.max(fx.Int32(0), fx.min(actual_rows, live_rows // rows * rows))))
        complete = fx.Int32(named_rows > 0)
        pass
        if complete != 0:
            copy_named_async_live(payload, scales, output, output_scales,
                staging, metadata + source_base, destination, named_rows,
                hidden, pad, output_banks, output_lds_lookahead,
                input_cpol, output_cpol, async_named_input_tdm, receive_rows,
                async_named_input_gvs)
            first_stage = fx.Int32(fx.rocdl.readfirstlane(
                fx.Int32.ir_type, named_rows // rows))
        for item in range(first_stage, stages):
            stage_live = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type,
                total - (destination - start) - item * rows))
            if stage_live <= 0:
                fill_padding_stage(output, output_scales, staging,
                    destination + item * rows, hidden, rows, threads, pad, output_cpol,
                    padding_gvs_group)
            elif stage_live >= rows:
                copy_grouped_async_live(payload, scales, output, output_scales,
                    staging, metadata + source_base + item * rows,
                    destination + item * rows, fx.Int32(item + 1 == stages),
                    hidden, rows, threads, pad, async_input_grouped_rows,
                    output_banks, output_lds_lookahead, input_cpol, output_cpol,
                    async_input_payload_layout, async_output_block_words,
                    async_output_block_tiles)
            else:
                copy_blocks(payload, scales, output, output_scales, staging,
                    metadata + source_base + item * rows, destination + item * rows,
                    stage_live, hidden, receive_rows, rows, threads, pad, group,
                    input_mode, input_cpol, output_cpol, True, False, False,
                    output_scale_vectors, True, True, True,
                    fx.Int32(item + 1 == stages), False, 0, 0,
                    output_banks, output_addresses, False, register_payload_group,
                    payload_block_words, immediate_payload_group,
                    output_lds_lookahead, payload_scale_mode)
    pass
