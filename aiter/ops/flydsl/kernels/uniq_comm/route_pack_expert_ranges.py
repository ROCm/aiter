# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx

from .route_pack_copy_blocks import copy_blocks
from .route_pack_copy_grouped_async_live import copy_grouped_async_live
from .route_pack_copy_named_async_live import copy_named_async_live
from .route_pack_copy_padding_zeros import fill_padding_stage
from .route_pack_radix_sources import prepare_radix_sources


@flyc.jit
def copy_expert_range(
    payload: fx.Pointer,
    scales: fx.Pointer,
    output: fx.Pointer,
    output_scales: fx.Pointer,
    staging: fx.Pointer,
    metadata: fx.Pointer,
    buckets: fx.Pointer,
    weights: fx.Pointer,
    routes: fx.Pointer,
    inverse: fx.Pointer,
    row_weights: fx.Pointer,
    expert: fx.Int32,
    total: fx.Int32,
    start: fx.Int32,
    padded: fx.Int32,
    worker: fx.Int32,
    quota: fx.Constexpr[int],
    hidden: fx.Constexpr[int],
    chunks: fx.Constexpr[int],
    experts: fx.Constexpr[int],
    chunk_size: fx.Constexpr[int],
    route_k: fx.Constexpr[int],
    batch_rows: fx.Constexpr[int],
    rows: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    source_base: fx.Constexpr[int],
    pad: fx.Constexpr[int],
    input_cpol: fx.Constexpr[int],
    output_cpol: fx.Constexpr[int],
    output_banks: fx.Constexpr[int],
    coarse: fx.Vector,
    radix: fx.Constexpr[int],
    stage_tail_banks: fx.Constexpr[int] = 0,
    output_lds_lookahead: fx.Constexpr[int] = 0,
    payload_scale_mode: fx.Constexpr[int] = 0,
    async_input_grouped_rows: fx.Constexpr[int] = 0,
    async_input_payload_layout: fx.Constexpr[int] = 0,
):
    span = ((padded + quota * rows - 1) // (quota * rows)) * rows
    begin = start + worker * span
    limit = fx.min(begin + span, start + padded)
    _held_tail = fx.Vector.filled(max(1, stage_tail_banks) * 5, 0, fx.Int32)
    _plan_first, _plan_second = fx.Int32(0), fx.Int32(0)
    for destination in range(begin, limit, batch_rows):
        actual_rows = fx.min(batch_rows, limit - destination)
        _source_planned = fx.Int32(0)
        prepare_radix_sources(
            metadata,
            buckets,
            weights,
            routes,
            inverse,
            row_weights,
            expert,
            total,
            start,
            destination,
            actual_rows,
            experts,
            chunk_size,
            route_k,
            batch_rows,
            threads,
            source_base,
            coarse,
            radix,
            chunks,
        )
        live_rows = total - (destination - start)
        _pipeline_batch = actual_rows <= 0
        stages = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, actual_rows // rows))
        first_stage = fx.Int32(0)
        named_rows = actual_rows
        named_rows = fx.Int32(
            fx.rocdl.readfirstlane(
                fx.Int32.ir_type,
                fx.max(fx.Int32(0), fx.min(actual_rows, live_rows // rows * rows)),
            )
        )
        complete = fx.Int32(named_rows > 0)
        if complete != 0:
            copy_named_async_live(
                payload,
                scales,
                output,
                output_scales,
                staging,
                metadata + source_base,
                destination,
                named_rows,
                hidden,
                pad,
                output_banks,
                output_lds_lookahead,
                input_cpol,
                output_cpol,
            )
            first_stage = fx.Int32(
                fx.rocdl.readfirstlane(fx.Int32.ir_type, named_rows // rows)
            )
        for item in range(first_stage, stages):
            stage_live = fx.Int32(
                fx.rocdl.readfirstlane(
                    fx.Int32.ir_type, total - (destination - start) - item * rows
                )
            )
            if stage_live <= 0:
                fill_padding_stage(
                    output,
                    output_scales,
                    staging,
                    destination + item * rows,
                    hidden,
                    rows,
                    threads,
                    pad,
                    output_cpol,
                )
            elif stage_live >= rows:
                copy_grouped_async_live(
                    payload,
                    scales,
                    output,
                    output_scales,
                    staging,
                    metadata + source_base + item * rows,
                    destination + item * rows,
                    fx.Int32(item + 1 == stages),
                    hidden,
                    rows,
                    threads,
                    pad,
                    async_input_grouped_rows,
                    output_banks,
                    output_lds_lookahead,
                    input_cpol,
                    output_cpol,
                    async_input_payload_layout,
                )
            else:
                copy_blocks(
                    payload,
                    scales,
                    output,
                    output_scales,
                    staging,
                    metadata + source_base + item * rows,
                    destination + item * rows,
                    stage_live,
                    hidden,
                    rows,
                    threads,
                    pad,
                    input_cpol,
                    output_cpol,
                    True,
                    False,
                    True,
                    fx.Int32(item + 1 == stages),
                    0,
                    output_banks,
                    False,
                    output_lds_lookahead,
                    payload_scale_mode,
                )
