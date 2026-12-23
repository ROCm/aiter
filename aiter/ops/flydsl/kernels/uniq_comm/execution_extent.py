# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Map bounded logical receive scans onto immutable peer-plane strides."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load as load
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_store as store
from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor as view


def check_extent(tokens, token_capacity, token_counts, world):
    if token_counts is not None:
        raise ValueError("EP token counts are runtime launch arguments, not factory configuration")
    capacity = tokens if token_capacity is None else token_capacity
    counts = (tokens,) * world
    if (type(capacity) is not int or not 0 <= tokens <= capacity or len(counts) != world
            or any(type(n) is not int or not 0 <= n <= tokens for n in counts)):
        raise ValueError("Execution bounds exceed the fixed EP token capacity")
    return capacity, counts


@flyc.jit
def source_limit(peer: fx.Int32, counts: fx.Constexpr[tuple]):
    limit = fx.Int32(counts[0])
    for p in range_constexpr(1, len(counts)):
        limit = (peer == p).select(fx.Int32(counts[p]), limit)
    return limit


@flyc.jit
def runtime_source_limit(peer: fx.Int32, n0: fx.Int32, n1: fx.Int32,
                         n2: fx.Int32, n3: fx.Int32):
    """Current EP4 counts arrive as scalars in the launch argument buffer."""
    return (peer == 3).select(n3, (peer == 2).select(n2, (peer == 1).select(n1, n0)))


@flyc.jit
def runtime_width(n0: fx.Int32, n1: fx.Int32, n2: fx.Int32, n3: fx.Int32):
    return fx.max(fx.max(n0, n1), fx.max(n2, n3))


@flyc.jit
def runtime_rows(n0: fx.Int32, n1: fx.Int32, n2: fx.Int32, n3: fx.Int32,
                 experts: fx.Constexpr[int], route_k: fx.Constexpr[int]):
    return ((n0 + n1 + n2 + n3) * route_k + experts * 255 + 255) // 256 * 256


@flyc.jit
def runtime_physical_entry(index: fx.Int32, tokens: fx.Int32,
                           capacity: fx.Constexpr[int], route_k: fx.Constexpr[int]):
    peer = index // (tokens * route_k)
    return peer * (capacity * route_k) + index % (tokens * route_k)


@flyc.jit
def runtime_load_ids(ids: fx.Pointer, index: fx.Int32, access: fx.Constexpr[int],
                     tokens: fx.Int32, capacity: fx.Constexpr[int],
                     route_k: fx.Constexpr[int], n0: fx.Int32, n1: fx.Int32,
                     n2: fx.Int32, n3: fx.Int32):
    source = view(ids, fx.Int32, unit_elems=1, unit_stride=1)
    values = []
    for item in range_constexpr(access):
        logical = index + item
        peer = logical // (tokens * route_k)
        row = logical // route_k % tokens
        value = fx.Int32(-1)
        if (logical < 4 * tokens * route_k) & (row < runtime_source_limit(peer, n0, n1, n2, n3)):
            value = fx.Int32(load(source, runtime_physical_entry(logical, tokens, capacity, route_k),
                                  cache_modifier=16))
        values.append(value)
    if const_expr(access == 1):
        return values[0]
    return fx.Vector.from_elements(values, fx.Int32)


@flyc.jit
def runtime_clear_routes(routes: fx.Pointer, index: fx.Int32, access: fx.Constexpr[int],
                         tokens: fx.Int32, capacity: fx.Constexpr[int],
                         route_k: fx.Constexpr[int], n0: fx.Int32, n1: fx.Int32,
                         n2: fx.Int32, n3: fx.Int32):
    target = view(routes, fx.Int32, unit_elems=1, unit_stride=1)
    for item in range_constexpr(access):
        logical = index + item
        peer = logical // (tokens * route_k)
        row = logical // route_k % tokens
        if (logical < 4 * tokens * route_k) & (row < runtime_source_limit(peer, n0, n1, n2, n3)):
            store(target, runtime_physical_entry(logical, tokens, capacity, route_k),
                  fx.Int32(-1), cache_modifier=16)


@flyc.jit
def physical_entry(index: fx.Int32, tokens: fx.Constexpr[int],
                   capacity: fx.Constexpr[int], route_k: fx.Constexpr[int]):
    if const_expr(tokens == capacity):
        return index
    peer = index // (tokens * route_k)
    return peer * (capacity * route_k) + index % (tokens * route_k)


@flyc.jit
def live_entry(index: fx.Int32, tokens: fx.Constexpr[int], route_k: fx.Constexpr[int],
               counts: fx.Constexpr[tuple]):
    peer = index // (tokens * route_k)
    row = index // route_k % tokens
    return (index < len(counts) * tokens * route_k) & (row < source_limit(peer, counts))


@flyc.jit
def load_ids(ids: fx.Pointer, index: fx.Int32, access: fx.Constexpr[int],
             tokens: fx.Constexpr[int], capacity: fx.Constexpr[int],
             route_k: fx.Constexpr[int], counts: fx.Constexpr[tuple]):
    if const_expr(tokens == capacity and all(n == tokens for n in counts)):
        source = view(ids, fx.Int32, unit_elems=access, unit_stride=1,
                      num_records_bytes=len(counts) * tokens * route_k * 4)
        return load(source, index, fx.Int32, access, cache_modifier=16)
    source = view(ids, fx.Int32, unit_elems=1, unit_stride=1)
    values = []
    # Scalar predicates also cover a vector crossing a ragged peer boundary.
    for item in range_constexpr(access):
        value = fx.Int32(-1)
        if live_entry(index + item, tokens, route_k, counts):
            value = fx.Int32(load(source, physical_entry(index + item, tokens, capacity, route_k),
                                  cache_modifier=16))
        values.append(value)
    if const_expr(access == 1):
        return values[0]
    return fx.Vector.from_elements(values, fx.Int32)


@flyc.jit
def clear_routes(routes: fx.Pointer, index: fx.Int32, access: fx.Constexpr[int],
                 tokens: fx.Constexpr[int], capacity: fx.Constexpr[int],
                 route_k: fx.Constexpr[int], counts: fx.Constexpr[tuple]):
    if const_expr(tokens == capacity and all(n == tokens for n in counts)):
        target = view(routes, fx.Int32, unit_elems=access, unit_stride=1,
                      num_records_bytes=len(counts) * tokens * route_k * 4)
        if index < len(counts) * tokens * route_k:
            store(target, index, fx.Vector.filled(access, -1, fx.Int32),
                  fx.Int32, access, cache_modifier=16)
    else:
        target = view(routes, fx.Int32, unit_elems=1, unit_stride=1)
        for item in range_constexpr(access):
            if live_entry(index + item, tokens, route_k, counts):
                store(target, physical_entry(index + item, tokens, capacity, route_k),
                      fx.Int32(-1), cache_modifier=16)
