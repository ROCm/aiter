# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Frozen helpers for the retained receive route+pack configuration.

Only the fixed public route_pack factory selects these helpers.
Function bodies retain the validated constexpr branches, memory
completion waits and publication protocol.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr

from .route_pack_gather_async import gather_async
from .route_pack_gather_tail import gather_tail
from .route_pack_padding import fill_padding_stage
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
    output_lds_lookahead: fx.Constexpr[int] = 0,
    payload_scale_mode: fx.Constexpr[int] = 0,
    wide_addresses: fx.Constexpr[bool] = False,
):
    span = ((padded + quota * rows - 1) // (quota * rows)) * rows
    begin = start + worker * span
    limit = fx.min(begin + span, start + padded)
    for destination in range(begin, limit, batch_rows):
        actual_rows = fx.min(batch_rows, limit - destination)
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
        payload_output, scale_output, output_destination = (
            output,
            output_scales,
            destination,
        )
        if const_expr(wide_addresses):
            # M128 is a common boundary of the payload's M16 and scale's M128
            # layouts. Rebase each batch in 64 bits; inner buffer offsets stay
            # small even when the canonical APRE allocation exceeds 4 GiB.
            base_rows = destination // 128 * 128
            payload_output = fx.add_offset(output, fx.Int64(base_rows) * (hidden // 2))
            scale_output = fx.add_offset(
                output_scales, fx.Int64(base_rows) * (hidden // 32)
            )
            output_destination = destination - base_rows
        live_rows = total - (destination - start)
        stages = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, actual_rows // rows))
        first_stage = fx.Int32(0)
        named_rows = fx.Int32(
            fx.rocdl.readfirstlane(
                fx.Int32.ir_type,
                fx.max(fx.Int32(0), fx.min(actual_rows, live_rows // rows * rows)),
            )
        )
        complete = fx.Int32(named_rows > 0)
        if complete != 0:
            gather_async(
                payload,
                scales,
                payload_output,
                scale_output,
                staging,
                metadata + source_base,
                output_destination,
                named_rows,
                hidden,
                pad,
                output_banks,
                output_lds_lookahead,
                input_cpol,
                output_cpol,
                wide_addresses,
            )
            first_stage = fx.Int32(
                fx.rocdl.readfirstlane(fx.Int32.ir_type, named_rows // rows)
            )
        # All complete M32 blocks were consumed by the named cohorts.
        # The remaining stages contain a partial M32 block or pure padding.
        for item in range(first_stage, stages):
            stage_live = fx.Int32(
                fx.rocdl.readfirstlane(
                    fx.Int32.ir_type, total - (destination - start) - item * rows
                )
            )
            if stage_live <= 0:
                fill_padding_stage(
                    payload_output,
                    scale_output,
                    staging,
                    output_destination + item * rows,
                    hidden,
                    rows,
                    threads,
                    pad,
                    output_cpol,
                )
            else:
                gather_tail(
                    payload,
                    scales,
                    payload_output,
                    scale_output,
                    staging,
                    metadata + source_base + item * rows,
                    output_destination + item * rows,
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
                    wide_addresses,
                )
