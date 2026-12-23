# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Bounded-register bucket production for ordered EP4 route launches."""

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

from .execution_extent import (clear_routes, load_ids, physical_entry, runtime_width,
                               runtime_load_ids, runtime_clear_routes, runtime_physical_entry)
from .route_pack_barriers import stage_barrier
from .route_pack_protocol import CPOL_DEV, _dev_release


@flyc.jit
def produce_streaming_buckets(
    ids: fx.Pointer,
    buckets: fx.Pointer,
    histogram: fx.Pointer,
    routes: fx.Pointer,
    metadata: fx.Pointer,
    rank: fx.Constexpr[int],
    entries: fx.Constexpr[int],
    experts: fx.Constexpr[int],
    chunk_size: fx.Constexpr[int],
    threads: fx.Constexpr[int],
    vector: fx.Constexpr[int],
    groups: fx.Constexpr[int],
    producer: fx.Int32,
    state: fx.Pointer,
    ticket: fx.Int32,
    flags: fx.Constexpr[int],
    tokens: fx.Constexpr[int] = 0,
    token_capacity: fx.Constexpr[int] = 0,
    token_counts: fx.Constexpr[tuple] = (),
    route_k: fx.Constexpr[int] = 8,
    runtime_extent: fx.Constexpr[bool] = False,
    n0: fx.Int32 = 0, n1: fx.Int32 = 0, n2: fx.Int32 = 0, n3: fx.Int32 = 0,
):
    tid, pitch = fx.thread_idx.x, experts + 1
    group = tid // (threads // groups)
    for part in range_constexpr((groups * pitch + threads - 1) // threads):
        slot = part * threads + tid
        if slot < groups * pitch:
            fx.ptr_store(fx.Int32(0), metadata + slot)
    stage_barrier(True)
    access = min(vector, 4)
    scan_tokens = runtime_width(n0, n1, n2, n3) if const_expr(runtime_extent) else fx.Int32(tokens)
    scan_entries = 4 * scan_tokens * route_k if const_expr(runtime_extent) else fx.Int32(entries)
    scan_chunk = ((scan_entries + 64 * 512 - 1) // (64 * 512) * 512
                  if const_expr(runtime_extent) else fx.Int32(chunk_size))
    source_base = producer * scan_chunk
    remaining = fx.max(fx.Int32(0), fx.min(scan_chunk, scan_entries - source_base))
    ib = view(
        buf_base_i64(ids) + fx.Int64(source_base) * 4,
        fx.Int32,
        unit_elems=access,
        unit_stride=1,
        num_records_bytes=remaining * 4,
    )
    rb = view(
        buf_base_i64(routes) + fx.Int64(source_base) * 4,
        fx.Int32,
        unit_elems=access,
        unit_stride=1,
        num_records_bytes=remaining * 4,
    )
    bb, hb = view(buckets), view(histogram)
    if const_expr(64 * experts * chunk_size * 4 > 0xFFFFFFFF):
        bb = view(buf_base_i64(buckets) + fx.Int64(producer) * experts * chunk_size * 4)
    # Two runtime scans hold one vector per thread, independently of T.
    # The first scan counts and clears routes; the second places the entries.
    # HIP stream ordering publishes both histogram and buckets to the pack.
    for phase in range_constexpr(2):
        for offset in range(0, scan_chunk, threads * vector):
            local = offset + tid * vector
            values = []
            for packet in range_constexpr(vector // access):
                if const_expr(runtime_extent):
                    value = runtime_load_ids(ids, source_base + local + packet * access, access,
                                             scan_tokens, token_capacity, route_k, n0, n1, n2, n3)
                elif const_expr(tokens > 0):
                    value = load_ids(ids, source_base + local + packet * access, access,
                                     tokens, token_capacity, route_k, token_counts)
                else:
                    value = load(ib, local + packet * access, fx.Int32, access,
                                 cache_modifier=CPOL_DEV)
                values.append(value)
                if const_expr(phase == 0):  # noqa: SIM102
                    if const_expr(runtime_extent):
                        runtime_clear_routes(routes, source_base + local + packet * access, access,
                                             scan_tokens, token_capacity, route_k, n0, n1, n2, n3)
                    elif const_expr(tokens > 0):
                        clear_routes(routes, source_base + local + packet * access, access,
                                     tokens, token_capacity, route_k, token_counts)
                    elif local + packet * access < remaining:
                        store(
                            rb,
                            local + packet * access,
                            fx.Vector.filled(access, -1, fx.Int32),
                            fx.Int32,
                            access,
                            cache_modifier=CPOL_DEV,
                        )
            for item in range_constexpr(vector):
                packet = values[item // access]
                gid = fx.Int32(packet[item % access])
                hit = (
                    (local + item < remaining)
                    & (gid >= rank * (experts + 1))
                    & (gid < rank * (experts + 1) + experts)
                )
                if hit:
                    expert = gid - rank * (experts + 1)
                    slot = fx.Int32(
                        fx.atomic_add(
                            metadata + group * pitch + expert,
                            fx.Int32(1),
                            syncscope=fx.rocdl.SyncScope.Workgroup,
                        )
                    )
                    if const_expr(phase == 1):
                        entry = source_base + local + item
                        if const_expr(runtime_extent):
                            entry = runtime_physical_entry(entry, scan_tokens, token_capacity, route_k)
                        elif const_expr(tokens > 0):
                            entry = physical_entry(entry, tokens, token_capacity, route_k)
                        index = expert * chunk_size + slot
                        if const_expr(64 * experts * chunk_size * 4 <= 0xFFFFFFFF):
                            index = (producer * experts + expert) * chunk_size + slot
                        if const_expr(experts * chunk_size * 4 > 0xFFFFFFFF):
                            address = (
                                buf_base_i64(buckets)
                                + (fx.Int64(producer) * experts + fx.Int64(expert))
                                * chunk_size
                                * 4
                                + fx.Int64(slot) * 4
                            )
                            pointer = fx.inttoptr(
                                fx.PointerType.get(
                                    fx.Int32.ir_type, fx.AddressSpace.Global, 4
                                ),
                                address,
                            )
                            fx.generic_store(pointer, entry)
                        else:
                            store(
                                bb,
                                index,
                                entry,
                                cache_modifier=CPOL_DEV,
                            )
        if const_expr(phase == 0):
            stage_barrier(True)
            if tid < experts:
                total = fx.Int32(0)
                for part in range_constexpr(groups):
                    amount = fx.Int32(metadata[part * pitch + tid])
                    fx.ptr_store(total, metadata + part * pitch + tid)
                    total = total + amount
                store(hb, producer * experts + tid, total, cache_modifier=CPOL_DEV)
            stage_barrier(True)
            if const_expr(flags >= 0):
                # Cooperative consumers may read immutable counts early;
                # the original later bucket-complete publication is retained.
                _dev_release()
                stage_barrier(True)
                if tid == 0:
                    store(
                        view(state), flags + producer, ticket, cache_modifier=CPOL_DEV
                    )
