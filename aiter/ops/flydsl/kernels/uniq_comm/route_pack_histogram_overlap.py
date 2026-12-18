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

from .execution_extent import clear_routes, load_ids, physical_entry
from .route_pack_barriers import stage_barrier
from .route_pack_protocol import CPOL_DEV, _dev_acquire, _dev_release


@flyc.jit
def produce_deferred_hist_ready(
    ids: fx.Pointer,
    buckets: fx.Pointer,
    histogram: fx.Pointer,
    routes: fx.Pointer,
    metadata: fx.Pointer,
    state: fx.Pointer,
    ticket: fx.Int32,
    flags: fx.Constexpr[int],
    rank: fx.Constexpr[int],
    entries: fx.Constexpr[int],
    experts: fx.Constexpr[int],
    chunk_size: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    vector: fx.Constexpr[int],
    groups: fx.Constexpr[int],
    producer: fx.Int32,
    tokens: fx.Constexpr[int] = 0,
    token_capacity: fx.Constexpr[int] = 0,
    token_counts: fx.Constexpr[tuple] = (),
    route_k: fx.Constexpr[int] = 8,
):
    tid, pitch = fx.thread_idx.x, experts + 1
    group = tid // (threads // groups)
    for part in range_constexpr((groups * pitch + threads - 1) // threads):
        slot = part * threads + tid
        if slot < groups * pitch:
            fx.ptr_store(fx.Int32(0), metadata + slot)
    stage_barrier(True)
    access = min(vector, 4)
    ib = view(
        ids, fx.Int32, unit_elems=access, unit_stride=1, num_records_bytes=entries * 4
    )
    rb = view(
        routes,
        fx.Int32,
        unit_elems=access,
        unit_stride=1,
        num_records_bytes=entries * 4,
    )
    bb, hb = view(buckets), view(histogram)
    if const_expr(64 * experts * chunk_size * 4 > 0xFFFFFFFF):
        bb = view(buf_base_i64(buckets) + fx.Int64(producer) * experts * chunk_size * 4)
    iterations = (chunk_size + threads * vector - 1) // (threads * vector)
    incoming = []
    for part in range_constexpr(iterations):
        base = producer * chunk_size + (part * threads + tid) * vector
        values = []
        for packet in range_constexpr(vector // access):
            if const_expr(tokens > 0):
                value = load_ids(ids, base + packet * access, access,
                                 tokens, token_capacity, route_k, token_counts)
            else:
                value = load(ib, base + packet * access, fx.Int32, access,
                             cache_modifier=CPOL_DEV)
            values.append(value)
        incoming.append(values)
        if (base < entries) & (base < (producer + 1) * chunk_size):
            if const_expr(tokens > 0):
                for packet in range_constexpr(vector // access):
                    clear_routes(routes, base + packet * access, access,
                                 tokens, token_capacity, route_k, token_counts)
            elif const_expr(access == 1):
                store(rb, base, fx.Int32(-1), cache_modifier=CPOL_DEV)
            else:
                for packet in range_constexpr(vector // access):
                    store(
                        rb,
                        base + packet * access,
                        fx.Vector.filled(access, -1, fx.Int32),
                        fx.Int32,
                        access,
                        cache_modifier=CPOL_DEV,
                    )
    pending = []
    for part in range_constexpr(iterations):
        base = producer * chunk_size + (part * threads + tid) * vector
        valid = (base < entries) & (base < (producer + 1) * chunk_size)
        for item in range_constexpr(vector):
            packet = incoming[part][item // access]
            gid = (
                fx.Int32(packet[item % access])
                if const_expr(access > 1)
                else fx.Int32(packet)
            )
            hit = (
                valid
                & (gid >= rank * (experts + 1))
                & (gid < rank * (experts + 1) + experts)
            )
            expert, slot = hit.select(
                gid - rank * (experts + 1), fx.Int32(0)
            ), fx.Int32(0)
            if hit:
                slot = fx.Int32(
                    fx.atomic_add(
                        metadata + group * pitch + expert,
                        fx.Int32(1),
                        syncscope=fx.rocdl.SyncScope.Workgroup,
                    )
                )
            entry = base + item
            if const_expr(tokens > 0):
                entry = physical_entry(entry, tokens, token_capacity, route_k)
            pending.append((hit, expert, slot, entry))
    stage_barrier(True)
    if tid < experts:
        total = fx.Int32(0)
        for part in range_constexpr(groups):
            amount = fx.Int32(metadata[part * pitch + tid])
            if const_expr(groups > 1):
                fx.ptr_store(total, metadata + part * pitch + tid)
            total = total + amount
        store(hb, producer * experts + tid, total, cache_modifier=CPOL_DEV)
    # Unlike the complete gate, this cut point publishes only immutable
    # counts. Real DEV acknowledgments precede the flag; the LDS join also
    # makes group offsets ready for the following bucket-address resolution.
    _dev_release()
    stage_barrier(True)
    if tid == 0:
        store(view(state), flags + producer, ticket, cache_modifier=CPOL_DEV)
    for item in range_constexpr(len(pending)):
        hit, expert, slot, entry = pending[item]
        if hit:
            before = fx.Int32(0)
            if const_expr(groups > 1):
                before = fx.Int32(metadata[group * pitch + expert])
            store(
                bb,
                (
                    (
                        expert
                        if const_expr(64 * experts * chunk_size * 4 > 0xFFFFFFFF)
                        else producer * experts + expert
                    )
                    * chunk_size
                    + before
                    + slot
                ),
                entry,
                cache_modifier=CPOL_DEV,
            )


@flyc.jit
def publish_complete_buckets(
    state: fx.Pointer,
    ticket: fx.Int32,
    flags: fx.Constexpr[int],
    participants: fx.Constexpr[int],
    canonical_gate: fx.Constexpr[int],
    counter_base: fx.Constexpr[int],
    shard_flags: fx.Constexpr[int],
    shards: fx.Constexpr[int],
):
    tid, bid = fx.thread_idx.x, fx.block_idx.x
    sb = view(state)
    counters = fx.recast_iter(
        fx.PointerType.get(fx.Int32.ir_type, state.address_space, 4), state
    )
    if bid < participants:
        _dev_release()
        fx.gpu.barrier()
    if (bid < participants) & (tid == 0):
        store(sb, flags + bid, ticket, cache_modifier=CPOL_DEV)
        shard, batch = bid % shards, participants // shards
        previous = fx.Uint32(
            fx.atomic_add(
                counters + counter_base + shard * 32,
                fx.Int32(1),
                ordering=fx.AtomicOrdering.Monotonic,
                syncscope=fx.rocdl.SyncScope.AgentOneAs,
            )
        )
        if previous % batch == batch - 1:
            # Identical to the retained DEV-ack publication protocol: every
            # wave's complete writes reached DEV before the counter increment.
            # No histogram-only flag participates in this release sequence.
            _dev_acquire()
            store(sb, shard_flags + shard, ticket, cache_modifier=CPOL_DEV)
            if shard == 0:
                store(sb, canonical_gate, ticket, cache_modifier=CPOL_DEV)


@flyc.jit
def await_complete_buckets(
    state: fx.Pointer,
    ticket: fx.Int32,
    shard_flags: fx.Constexpr[int],
    shards: fx.Constexpr[int],
    sleep: fx.Constexpr[int],
):
    sb = view(state)
    if fx.thread_idx.x < 32:
        ready = fx.Int32(0)
        while ready == 0:
            _dev_acquire()
            pending = []
            for shard in range_constexpr(shards):
                pending.append(load(sb, shard_flags + shard, cache_modifier=CPOL_DEV))
            mismatch = fx.Int32(0)
            for shard in range_constexpr(shards):
                mismatch = mismatch | fx.Int32(fx.Int32(pending[shard]) != ticket)
            # Pinned FlyDSL has no typed readfirstlane/sleep wrapper. All
            # complete shards must match, uniformly across the polling wave.
            mismatch = fx.Int32(fx.rocdl.readfirstlane(fx.Int32.ir_type, mismatch))
            ready = fx.Int32(mismatch == 0)
            if ready == 0:
                fx.rocdl.s_sleep(sleep)
    # Synchronize the acquired readiness and private LDS header. Global
    # prefix outputs have no in-kernel readers in this guarded mode; their
    # actual final DEV release remains in the unchanged kernel epilogue.
    stage_barrier(True)
    _dev_acquire()
