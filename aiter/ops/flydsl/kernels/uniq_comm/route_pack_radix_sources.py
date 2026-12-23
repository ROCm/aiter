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
    buf_base_i64,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)

from .route_pack_barriers import stage_barrier
from .route_pack_protocol import CPOL_DEV


@flyc.jit
def cache_coarse_prefix(
    metadata: fx.Pointer, radix: fx.Constexpr[int], chunks: fx.Constexpr[int] = 64
):
    stride = chunks // radix
    values = []
    for index in range_constexpr(radix - 1):
        value = fx.Int32(metadata[(index + 1) * stride - 1])
        # Prefix data is identical in every lane after the WG cache barrier.
        # Keep the coarse bounds in SGPRs across the batched payload loop.
        values.append(fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, value)))
    for index in range_constexpr(max(0, 8 - radix)):
        values.append(fx.Int32(0))
    return fx.Vector.from_elements(values, fx.Int32)


@flyc.jit
def query_radix_prefix(
    metadata: fx.Pointer,
    relative: fx.Int32,
    coarse: fx.Vector,
    radix: fx.Constexpr[int],
    chunks: fx.Constexpr[int] = 64,
):
    coarse_stride = chunks // radix
    selected = fx.Uint32(0)
    for index in range_constexpr(radix - 1):
        selected = selected + fx.Uint32(coarse[index] <= relative)
    producer = selected * coarse_stride
    if const_expr(radix == 4 and chunks == 64):
        for step in range_constexpr(2):
            stride = 4 if const_expr(step == 0) else 1
            limits = []
            for index in range_constexpr(3):
                limits.append(fx.Int32(metadata[producer + (index + 1) * stride - 1]))
            advance = fx.Uint32(0)
            for index in range_constexpr(3):
                advance = advance + fx.Uint32(limits[index] <= relative)
            producer = producer + advance * stride
    elif const_expr(radix == 8 and chunks in (128, 256)):
        # C64 keeps its retained one-level probes. For larger experimental
        # grids, eight subgroups followed by two/four chunks avoid reading
        # all 15/31 fine thresholds. Inclusive comparisons preserve empty
        # chunks: only live rows (relative < expert total) enter this query.
        fine_stride = coarse_stride // 8
        limits = []
        for index in range_constexpr(7):
            limits.append(fx.Int32(metadata[producer + (index + 1) * fine_stride - 1]))
        advance = fx.Uint32(0)
        for index in range_constexpr(7):
            advance = advance + fx.Uint32(limits[index] <= relative)
        producer = producer + advance * fine_stride
        limits = []
        for index in range_constexpr(fine_stride - 1):
            limits.append(fx.Int32(metadata[producer + index]))
        advance = fx.Uint32(0)
        for index in range_constexpr(fine_stride - 1):
            advance = advance + fx.Uint32(limits[index] <= relative)
        producer = producer + advance
    else:
        limits = []
        for index in range_constexpr(coarse_stride - 1):
            limits.append(fx.Int32(metadata[producer + index]))
        advance = fx.Uint32(0)
        for index in range_constexpr(coarse_stride - 1):
            advance = advance + fx.Uint32(limits[index] <= relative)
        producer = producer + advance
    return producer


@flyc.jit
def prepare_radix_sources(
    metadata: fx.Pointer,
    buckets: fx.Pointer,
    weights: fx.Pointer,
    routes: fx.Pointer,
    inverse: fx.Pointer,
    row_weights: fx.Pointer,
    expert: fx.Int32,
    total: fx.Int32,
    start: fx.Int32,
    destination: fx.Int32,
    actual_rows: fx.Int32,
    experts: fx.Constexpr[int],
    chunk_size: fx.Constexpr[int],
    route_k: fx.Constexpr[int],
    batch_rows: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    source_base: fx.Constexpr[int],
    coarse: fx.Vector,
    radix: fx.Constexpr[int],
    chunks: fx.Constexpr[int] = 64,
):
    tid = fx.Uint32(fx.thread_idx.x)
    bb, wb = view(buckets), view(weights)
    rb, inv = view(routes), view(inverse)
    rw = view(row_weights, fx.Int32, unit_elems=2, unit_stride=1)
    for part in range_constexpr((batch_rows + threads - 1) // threads):
        row = fx.Uint32(part * threads) + tid
        active = row < actual_rows
        if active:
            dest = destination + fx.Int32(row)
            relative = dest - start
            source, bits = fx.Int32(-1), fx.Int32(0)
            live = relative < total
            if live:
                lower = fx.Int32(0)
                producer = query_radix_prefix(metadata, relative, coarse, radix, chunks)
                before = lower
                if producer > 0:
                    before = fx.Int32(metadata[producer - 1])
                if const_expr(chunks * experts * chunk_size * 4 > 0xFFFFFFFF):
                    wide_bucket_index = (
                        fx.Int64(producer) * experts + fx.Int64(expert)
                    ) * chunk_size + fx.Int64(relative - before)
                    pointer = fx.inttoptr(
                        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                        buf_base_i64(buckets) + wide_bucket_index * 4,
                    )
                    entry = fx.Int32(fx.generic_load(pointer))
                else:
                    bucket_index = (
                        producer * experts + fx.Uint32(expert)
                    ) * chunk_size + fx.Uint32(relative - before)
                    entry = fx.Int32(load(bb, bucket_index, cache_modifier=CPOL_DEV))
                source = fx.Int32(fx.Uint32(entry) // route_k)
                bits = fx.Int32(load(wb, entry, cache_modifier=CPOL_DEV))
                store(rb, entry, dest, cache_modifier=CPOL_DEV)
            store(inv, dest, source, cache_modifier=CPOL_DEV)
            store(
                rw,
                dest * 2,
                fx.Vector.from_elements([dest, bits], fx.Int32),
                fx.Int32,
                2,
                cache_modifier=CPOL_DEV,
            )
            fx.ptr_store(source, metadata + source_base + row)
    stage_barrier(True)
