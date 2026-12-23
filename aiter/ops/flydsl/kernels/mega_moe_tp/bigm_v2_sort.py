# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Group every valid route into BigM's expert-major BM64 layout."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from ..kernels_common import ceildiv
from ..moe_sorting_onewg import _wave_incl_scan_i32
from ..tensor_shim import ptr_buf_tensor
from .bigm_v2_frontend import SORT_BLOCK_M

_HIST_THREADS = 256
_MAX_SCAN_THREADS = 1024
_SMALL_CHUNK = 512
_MEDIUM_CHUNK = 1024
_LARGE_CHUNK = 2048
_SMALL_LIMIT = 32768
_MEDIUM_LIMIT = 131072


def _pow2_ceil(n: int) -> int:
    return 1 << (n - 1).bit_length()


def bigm_sort_workspace_groups(max_routes: int) -> int:
    """Maximum histogram rows across all batch sizes up to capacity."""
    return max(
        ceildiv(min(max_routes, _SMALL_LIMIT), _SMALL_CHUNK),
        ceildiv(min(max_routes, _MEDIUM_LIMIT), _MEDIUM_CHUNK),
        min(ceildiv(max_routes, _LARGE_CHUNK), _MAX_SCAN_THREADS),
    )


def bigm_sort_launch(tokens: int, experts: int, topk: int, device: int):
    routes = tokens * topk
    if routes <= _SMALL_LIMIT:
        chunk = _SMALL_CHUNK
    elif routes <= _MEDIUM_LIMIT:
        chunk = _MEDIUM_CHUNK
    else:
        # Keep the per-expert group scan within one workgroup at capacity.
        chunk = max(_LARGE_CHUNK, _pow2_ceil(ceildiv(routes, _MAX_SCAN_THREADS)))
    groups = ceildiv(routes, chunk)
    return (
        _compile_sort(experts, topk, chunk, max(64, _pow2_ceil(groups)), device),
        groups,
    )


@flyc.jit
def _block_prefix(value, scratch, threads: fx.Constexpr[int]):
    """Exclusive offset and total using the shared wave64 scan."""
    lane = gpu.thread_idx.x % 64
    wave = gpu.thread_idx.x // 64
    inclusive = _wave_incl_scan_i32(value)
    if const_expr(threads == 64):
        total = fx.coop.warp_broadcast(inclusive, 63)
    else:
        waves = threads // 64
        if lane == 63:
            scratch[wave] = inclusive
        gpu.barrier()
        if wave == 0:
            wave_value = fx.Int32(0)
            if lane < waves:
                wave_value = scratch[lane]
            wave_sum = _wave_incl_scan_i32(wave_value)
            if lane < waves:
                scratch[lane] = wave_sum
        gpu.barrier()
        if wave > 0:
            inclusive = inclusive + scratch[wave - 1]
        total = scratch[waves - 1]
    return inclusive - value, total


@cache
def _compile_sort(experts: int, topk: int, chunk: int, scan_threads: int, device: int):
    del device  # FlyDSL launch handles are device-bound.
    expert_threads = min(_MAX_SCAN_THREADS, max(64, _pow2_ceil(experts)))
    experts_per_thread = ceildiv(experts, expert_threads)

    @fx.struct
    class Histogram:
        counts: fx.Array[fx.Int32, experts, 16]

    @fx.struct
    class PrefixScratch:
        wave_sums: fx.Array[fx.Int32, scan_threads // 64, 16]

    @fx.struct
    class Placement:
        wave_sums: fx.Array[fx.Int32, expert_threads // 64, 16]
        expert_base: fx.Array[fx.Int32, experts, 16]
        cursor: fx.Array[fx.Int32, experts, 16]

    @flyc.kernel(known_block_size=[_HIST_THREADS, 1, 1])
    def histogram(ids_ptr: fx.Int64, counts_ptr: fx.Int64, routes: fx.Int32):
        tid = fx.Int32(gpu.thread_idx.x)
        group = fx.Int32(gpu.block_idx.x)
        ids = ptr_buf_tensor(ids_ptr)
        counts = ptr_buf_tensor(counts_ptr)
        local = fx.SharedAllocator().allocate(Histogram).peek().counts.ptr
        for expert in range(tid, experts, _HIST_THREADS):
            local[expert] = fx.Int32(0)
        gpu.barrier()
        for slot in range_constexpr(chunk // _HIST_THREADS):
            row = group * chunk + tid + slot * _HIST_THREADS
            if row < routes:
                expert = ids[row]
                if (expert >= 0) & (expert < experts):
                    fx.atomic_add(local + expert, fx.Int32(1), syncscope="workgroup")
        gpu.barrier()
        for expert in range(tid, experts, _HIST_THREADS):
            counts[group * experts + expert] = local[expert]

    @flyc.kernel(known_block_size=[scan_threads, 1, 1])
    def scan_groups(counts_ptr: fx.Int64, totals_ptr: fx.Int64, groups: fx.Int32):
        group = fx.Int32(gpu.thread_idx.x)
        expert = fx.Int32(gpu.block_idx.x)
        counts = ptr_buf_tensor(counts_ptr)
        totals = ptr_buf_tensor(totals_ptr)
        scratch = fx.SharedAllocator().allocate(PrefixScratch).peek().wave_sums.ptr
        count = fx.Int32(0)
        if group < groups:
            count = counts[group * experts + expert]
        prefix, total = _block_prefix(count, scratch, scan_threads)
        if group < groups:
            counts[group * experts + expert] = prefix
        if group == 0:
            totals[expert] = total

    @flyc.kernel(known_block_size=[expert_threads, 1, 1])
    def place(
        ids_ptr: fx.Int64,
        weights_ptr: fx.Int64,
        group_prefix_ptr: fx.Int64,
        totals_ptr: fx.Int64,
        sorted_ptr: fx.Int64,
        sorted_weights_ptr: fx.Int64,
        tile_ids_ptr: fx.Int64,
        valid_ptr: fx.Int64,
        tokens: fx.Int32,
        groups: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        group = fx.Int32(gpu.block_idx.x)
        lane = tid % 64
        groups_prefix = ptr_buf_tensor(group_prefix_ptr)
        totals = ptr_buf_tensor(totals_ptr)
        lds = fx.SharedAllocator().allocate(Placement).peek()

        # Adjacent experts share a lane above 1024 experts. Scan their
        # combined padded counts, then split each lane's range in order.
        padded = fx.Int32(0)
        for item in range_constexpr(experts_per_thread):
            expert = tid * experts_per_thread + item
            if expert < experts:
                padded += (totals[expert] + SORT_BLOCK_M - 1) & -SORT_BLOCK_M
        base, total = _block_prefix(padded, lds.wave_sums.ptr, expert_threads)
        for item in range_constexpr(experts_per_thread):
            expert = tid * experts_per_thread + item
            if expert < experts:
                lds.expert_base.ptr[expert] = base
                lds.cursor.ptr[expert] = base + groups_prefix[group * experts + expert]
                if const_expr(item + 1 < experts_per_thread):
                    base += (totals[expert] + SORT_BLOCK_M - 1) & -SORT_BLOCK_M
        if (tid == 0) & (group == 0):
            valid = ptr_buf_tensor(valid_ptr, n=2)
            valid[0] = total
            valid[1] = tokens
        gpu.barrier()

        ids = ptr_buf_tensor(ids_ptr)
        weights = ptr_buf_tensor(weights_ptr)
        output_ids = ptr_buf_tensor(sorted_ptr)
        # Copy FP32 route weights bitwise through dword loads and stores.
        output_weights = ptr_buf_tensor(sorted_weights_ptr)
        tile_ids = ptr_buf_tensor(tile_ids_ptr)
        routes = tokens * topk
        for block in range_constexpr((chunk + expert_threads - 1) // expert_threads):
            offset = tid + block * expert_threads
            route = group * chunk + offset
            if (offset < chunk) & (route < routes):
                expert = ids[route]
                if (expert >= 0) & (expert < experts):
                    out = fx.atomic_add(
                        lds.cursor.ptr + expert, fx.Int32(1), syncscope="workgroup"
                    )
                    token = route // topk
                    slot = route - token * topk
                    output_ids[out] = token | (slot << 24)
                    output_weights[out] = weights[route]

        waves = expert_threads // 64
        for expert in range(group * waves + tid // 64, experts, groups * waves):
            first = lds.expert_base.ptr[expert]
            n_routes = totals[expert]
            n_padded = (n_routes + SORT_BLOCK_M - 1) & -SORT_BLOCK_M
            pad = n_routes + lane
            if pad < n_padded:
                output_ids[first + pad] = tokens | (topk << 24)
                output_weights[first + pad] = fx.Int32(0)
            for tile in range(lane, n_padded // SORT_BLOCK_M, 64):
                tile_ids[first // SORT_BLOCK_M + tile] = expert

    @flyc.jit
    def launch(
        ids: fx.Int64,
        weights: fx.Int64,
        group_counts: fx.Int64,
        totals: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_weights: fx.Int64,
        tile_ids: fx.Int64,
        valid: fx.Int64,
        tokens: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        histogram(ids, group_counts, tokens * topk).launch(
            grid=(groups, 1, 1), block=(_HIST_THREADS, 1, 1), stream=stream
        )
        scan_groups(group_counts, totals, groups).launch(
            grid=(experts, 1, 1), block=(scan_threads, 1, 1), stream=stream
        )
        place(
            ids,
            weights,
            group_counts,
            totals,
            sorted_ids,
            sorted_weights,
            tile_ids,
            valid,
            tokens,
            groups,
        ).launch(grid=(groups, 1, 1), block=(expert_threads, 1, 1), stream=stream)

    return launch
