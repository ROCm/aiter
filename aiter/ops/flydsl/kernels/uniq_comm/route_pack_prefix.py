# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Replicated receive prefixes for the 96-routed-expert EP4 profile.

Source chunks and experts use separate LDS carries. Each global header and
source-prefix row has one writer, after complete histogram publication.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load as load,
    buf_copy_store as store,
    ptr_buf_tensor as view,
)

from .route_pack_barriers import compiler_barrier, stage_barrier
from .route_pack_protocol import CPOL_DEV


@flyc.jit
def scan_replicated_prefix_wide(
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
    experts: fx.Constexpr[int],
    slots: fx.Constexpr[int],
    chunks: fx.Constexpr[int],
    prefetch: fx.Constexpr[int],
):
    tid, bid, lane = fx.thread_idx.x, fx.block_idx.x, fx.thread_idx.x % 32
    groups = threads // slots
    count_base, end_base = chunks, chunks + experts
    carry_base = source_base + threads
    chunk_carry_base = carry_base + (experts + 31) // 32
    hb, subtotal = view(histogram), fx.Int32(0)
    for batch in range_constexpr((chunks + groups * prefetch - 1) // (groups * prefetch)):
        pending = []
        for item in range_constexpr(prefetch):
            chunk = (batch * prefetch + item) * groups + tid // slots
            value = fx.Int32(0)
            if (chunk < chunks) & (tid % slots < experts):
                value = fx.Int32(
                    load(hb, chunk * experts + tid % slots, cache_modifier=CPOL_DEV)
                )
            pending.append(value)
        for item in range_constexpr(prefetch):
            chunk = (batch * prefetch + item) * groups + tid // slots
            value = pending[item]
            subtotal = subtotal + value
            if (chunk < chunks) & (tid % slots == expert):
                fx.ptr_store(value, metadata + chunk)
        compiler_barrier()
    fx.ptr_store(subtotal, metadata + source_base + tid)
    stage_barrier(True)

    amount, local_prefix = fx.Int32(0), fx.Int32(0)
    if tid < experts:
        for group in range_constexpr(groups):
            amount = amount + fx.Int32(metadata[source_base + group * slots + tid])
        fx.ptr_store(amount, metadata + count_base + tid)
    if tid < chunks:
        local_prefix = fx.Int32(metadata[tid])
    padded = ((amount + 255) // 256) * 256
    end = padded
    for shift in range_constexpr(5):
        previous_count = fx.gpu.shuffle_up(end, 1 << shift, 32)
        previous_chunk = fx.gpu.shuffle_up(local_prefix, 1 << shift, 32)
        end = end + (lane >= 1 << shift).select(previous_count, 0)
        local_prefix = local_prefix + (lane >= 1 << shift).select(previous_chunk, 0)
    if (lane == 31) & (tid < experts):
        fx.ptr_store(end, metadata + carry_base + tid // 32)
    if (lane == 31) & (tid < chunks):
        fx.ptr_store(local_prefix, metadata + chunk_carry_base + tid // 32)
    stage_barrier(True)

    for band in range_constexpr((experts + 31) // 32):
        if (tid < experts) & (tid // 32 > band):
            end = end + fx.Int32(metadata[carry_base + band])
    for band in range_constexpr((chunks + 31) // 32):
        if (tid < chunks) & (tid // 32 > band):
            local_prefix = local_prefix + fx.Int32(metadata[chunk_carry_base + band])
    if tid < experts:
        fx.ptr_store(end, metadata + end_base + tid)
        if bid == 0:
            store(view(starts), tid, end - padded, cache_modifier=CPOL_DEV)
            store(view(ends), tid, end, cache_modifier=CPOL_DEV)
    if tid < chunks:
        fx.ptr_store(local_prefix, metadata + tid)
        if bid % quota == 0:
            store(view(prefix), expert * chunks + tid, local_prefix, cache_modifier=CPOL_DEV)
    if (bid % quota == 0) & (tid == 0):
        total = fx.Int32(metadata[count_base + expert])
        store(view(counts), expert, total, cache_modifier=CPOL_DEV)
        store(view(cursors), expert, total, cache_modifier=CPOL_DEV)
    stage_barrier(True)
