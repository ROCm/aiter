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
    buf_copy_load as load,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_store as store,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    ptr_buf_tensor as view,
)

from .route_pack_barriers import compiler_barrier, stage_barrier
from .route_pack_copy_task_schedule import copy_task_number
from .route_pack_protocol import CPOL_DEV


@flyc.jit
def finish_prefix(
    metadata: fx.Pointer,
    prefix: fx.Pointer,
    counts: fx.Pointer,
    cursors: fx.Pointer,
    starts: fx.Pointer,
    ends: fx.Pointer,
    expert: fx.Int32,
    quota: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    source_base: fx.Constexpr[int],
    mode: fx.Constexpr[int],
    task_order: fx.Constexpr[int] = 0,
):
    tid, bid, lane = fx.thread_idx.x, fx.block_idx.x, fx.thread_idx.x % 32
    virtual = copy_task_number(bid, task_order)
    groups, count_base, end_base = threads // 64, 64, 128
    # Typed initial values also cover SSA joins introduced for mode1's
    # runtime first-wave branch by the FlyDSL AST rewriter.
    amount, padded, end, local_prefix = (
        fx.Int32(0),
        fx.Int32(0),
        fx.Int32(0),
        fx.Int32(0),
    )
    if const_expr(mode == 0):
        amount, local_prefix = fx.Int32(0), fx.Int32(0)
        if tid < 64:
            for group in range_constexpr(groups):
                amount = amount + fx.Int32(metadata[source_base + group * 64 + tid])
            fx.ptr_store(amount, metadata + count_base + tid)
            local_prefix = fx.Int32(metadata[tid])
        padded, end = ((amount + 255) // 256) * 256, ((amount + 255) // 256) * 256
        for shift in range_constexpr(5):
            previous_end = fx.gpu.shuffle_up(end, 1 << shift, 32)
            previous_chunk = fx.gpu.shuffle_up(local_prefix, 1 << shift, 32)
            end = end + (lane >= 1 << shift).select(previous_end, 0)
            local_prefix = local_prefix + (lane >= 1 << shift).select(previous_chunk, 0)
        if tid == 31:
            fx.ptr_store(end, metadata + source_base + threads)
            fx.ptr_store(local_prefix, metadata + source_base + threads + 1)
        stage_barrier(True)
        if (tid >= 32) & (tid < 64):
            end = end + fx.Int32(metadata[source_base + threads])
            local_prefix = local_prefix + fx.Int32(metadata[source_base + threads + 1])
        if tid < 64:
            fx.ptr_store(end, metadata + end_base + tid)
            fx.ptr_store(local_prefix, metadata + tid)
            if virtual % quota == 0:
                store(
                    view(prefix),
                    expert * 64 + tid,
                    local_prefix,
                    cache_modifier=CPOL_DEV,
                )
            if bid == 0:
                store(view(starts), tid, end - padded, cache_modifier=CPOL_DEV)
                store(view(ends), tid, end, cache_modifier=CPOL_DEV)
        if (virtual % quota == 0) & (tid == 0):
            total = fx.Int32(metadata[count_base + expert])
            store(view(counts), expert, total, cache_modifier=CPOL_DEV)
            store(view(cursors), expert, total, cache_modifier=CPOL_DEV)
    else:
        first_wave = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, tid // 32))
        if first_wave == 0:
            if const_expr(mode == 1):
                end_carry, chunk_carry = fx.Int32(0), fx.Int32(0)
                for band in range_constexpr(2):
                    index = band * 32 + lane
                    amount = fx.Int32(0)
                    for group in range_constexpr(groups):
                        amount = amount + fx.Int32(
                            metadata[source_base + group * 64 + index]
                        )
                    fx.ptr_store(amount, metadata + count_base + index)
                    padded = ((amount + 255) // 256) * 256
                    end, local_prefix = padded, fx.Int32(metadata[index])
                    for shift in range_constexpr(5):
                        previous_end = fx.gpu.shuffle_up(end, 1 << shift, 32)
                        previous_chunk = fx.gpu.shuffle_up(local_prefix, 1 << shift, 32)
                        end = end + (lane >= 1 << shift).select(previous_end, 0)
                        local_prefix = local_prefix + (lane >= 1 << shift).select(
                            previous_chunk, 0
                        )
                    end, local_prefix = end + end_carry, local_prefix + chunk_carry
                    end_carry = fx.gpu.shuffle_idx(end, 31, 32)
                    chunk_carry = fx.gpu.shuffle_idx(local_prefix, 31, 32)
                    fx.ptr_store(end, metadata + end_base + index)
                    fx.ptr_store(local_prefix, metadata + index)
                    if virtual % quota == 0:
                        store(
                            view(prefix),
                            expert * 64 + index,
                            local_prefix,
                            cache_modifier=CPOL_DEV,
                        )
                        if index == expert:
                            store(view(counts), expert, amount, cache_modifier=CPOL_DEV)
                            store(
                                view(cursors), expert, amount, cache_modifier=CPOL_DEV
                            )
                    if bid == 0:
                        store(
                            view(starts), index, end - padded, cache_modifier=CPOL_DEV
                        )
                        store(view(ends), index, end, cache_modifier=CPOL_DEV)
            else:
                pending0, pending1 = [], []
                for group in range_constexpr(groups):
                    pending0.append(fx.Int32(metadata[source_base + group * 64 + lane]))
                    pending1.append(
                        fx.Int32(metadata[source_base + group * 64 + lane + 32])
                    )
                amount0, amount1 = fx.Int32(0), fx.Int32(0)
                for group in range_constexpr(groups):
                    amount0, amount1 = (
                        amount0 + pending0[group],
                        amount1 + pending1[group],
                    )
                fx.ptr_store(amount0, metadata + count_base + lane)
                fx.ptr_store(amount1, metadata + count_base + lane + 32)
                pad0, pad1 = ((amount0 + 255) // 256) * 256, (
                    (amount1 + 255) // 256
                ) * 256
                end0, end1 = pad0, pad1
                chunk0, chunk1 = fx.Int32(metadata[lane]), fx.Int32(metadata[lane + 32])
                for shift in range_constexpr(5):
                    earlier0, earlier1 = fx.gpu.shuffle_up(
                        end0, 1 << shift, 32
                    ), fx.gpu.shuffle_up(end1, 1 << shift, 32)
                    earlierc0, earlierc1 = fx.gpu.shuffle_up(
                        chunk0, 1 << shift, 32
                    ), fx.gpu.shuffle_up(chunk1, 1 << shift, 32)
                    end0 = end0 + (lane >= 1 << shift).select(earlier0, 0)
                    end1 = end1 + (lane >= 1 << shift).select(earlier1, 0)
                    chunk0 = chunk0 + (lane >= 1 << shift).select(earlierc0, 0)
                    chunk1 = chunk1 + (lane >= 1 << shift).select(earlierc1, 0)
                end1 = end1 + fx.gpu.shuffle_idx(end0, 31, 32)
                chunk1 = chunk1 + fx.gpu.shuffle_idx(chunk0, 31, 32)
                fx.ptr_store(end0, metadata + end_base + lane)
                fx.ptr_store(end1, metadata + end_base + lane + 32)
                fx.ptr_store(chunk0, metadata + lane)
                fx.ptr_store(chunk1, metadata + lane + 32)
                if virtual % quota == 0:
                    store(
                        view(prefix),
                        expert * 64 + lane,
                        chunk0,
                        cache_modifier=CPOL_DEV,
                    )
                    store(
                        view(prefix),
                        expert * 64 + lane + 32,
                        chunk1,
                        cache_modifier=CPOL_DEV,
                    )
                    if lane == expert % 32:
                        amount = (expert < 32).select(amount0, amount1)
                        store(view(counts), expert, amount, cache_modifier=CPOL_DEV)
                        store(view(cursors), expert, amount, cache_modifier=CPOL_DEV)
                if bid == 0:
                    store(view(starts), lane, end0 - pad0, cache_modifier=CPOL_DEV)
                    store(view(ends), lane, end0, cache_modifier=CPOL_DEV)
                    store(view(starts), lane + 32, end1 - pad1, cache_modifier=CPOL_DEV)
                    store(view(ends), lane + 32, end1, cache_modifier=CPOL_DEV)
    # All consumers wait for completed local header writes. Global prefix/
    # counts/offsets are consumed only after the final kernel DEV release.
    stage_barrier(True)


@flyc.jit
def scan_replicated_prefix_narrow(
    histogram: fx.Pointer,
    prefix: fx.Pointer,
    counts: fx.Pointer,
    cursors: fx.Pointer,
    starts: fx.Pointer,
    ends: fx.Pointer,
    metadata: fx.Pointer,
    expert: fx.Int32,
    quota: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    source_base: fx.Constexpr[int],
    prefetch: fx.Constexpr[int],
    scan_mode: fx.Constexpr[int],
    vector_load: fx.Constexpr[bool],
    task_order: fx.Constexpr[int] = 0,
):
    tid = fx.thread_idx.x
    if const_expr(vector_load):
        hb = view(histogram, fx.Int32, unit_elems=4, unit_stride=1)
        reader_wave = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, tid // 32))
        if reader_wave < 4:
            group, block = tid // 16, tid % 16 * 4
            subtotal = [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)]
            for batch in range_constexpr(64 // (8 * prefetch)):
                pending = []
                for item in range_constexpr(prefetch):
                    chunk = (batch * prefetch + item) * 8 + group
                    pending.append(
                        load(
                            hb, chunk * 64 + block, fx.Int32, 4, cache_modifier=CPOL_DEV
                        )
                    )
                for item in range_constexpr(prefetch):
                    chunk = (batch * prefetch + item) * 8 + group
                    for word in range_constexpr(4):
                        value = fx.Int32(pending[item][word])
                        subtotal[word] = subtotal[word] + value
                        if block + word == expert:
                            fx.ptr_store(value, metadata + chunk)
                compiler_barrier()
            fragment = fx.make_rmem_tensor(4, fx.Int32)
            fragment.store(fx.Vector.from_elements(subtotal, fx.Int32))
            units = fx.make_view(
                metadata, fx.make_layout((source_base + threads, 4), (1, 1))
            )
            atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
            fx.copy(
                atom,
                fragment,
                fx.slice(units, (source_base + group * 64 + block, None)),
            )
    else:
        groups = threads // 64
        hb, subtotal = view(histogram), fx.Int32(0)
        for batch in range_constexpr(64 // (groups * prefetch)):
            pending = []
            for item in range_constexpr(prefetch):
                chunk = (batch * prefetch + item) * groups + tid // 64
                pending.append(load(hb, chunk * 64 + tid % 64, cache_modifier=CPOL_DEV))
            for item in range_constexpr(prefetch):
                chunk = (batch * prefetch + item) * groups + tid // 64
                value = fx.Int32(pending[item])
                subtotal = subtotal + value
                if tid % 64 == expert:
                    fx.ptr_store(value, metadata + chunk)
            compiler_barrier()
        fx.ptr_store(subtotal, metadata + source_base + tid)
    stage_barrier(True)
    finish_prefix(
        metadata,
        prefix,
        counts,
        cursors,
        starts,
        ends,
        expert,
        quota,
        threads,
        source_base,
        scan_mode,
        task_order,
    )
