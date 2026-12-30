# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""C16 compact M-tile prefix sum and pair-major deque builder (FlyDSL)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    ptr_buf_tensor,
)

MAX_EXPERTS_PER_BLOCK = 512


@fx.struct
class _RoutePsumStorage:
    cnt: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]
    lds0: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]
    lds1: fx.Array[fx.Int32, MAX_EXPERTS_PER_BLOCK, 16]


@aot_factory("moe_route_psum_c16")
@functools.cache
def build_c16_route_psum_module(placed: bool, counted: bool, device):
    """E384 top-6 M16: optional pair-major deque after the compact map.

    The device scopes the cached launcher, not the generated code.
    The first 384 words are expert ends, followed by 512 descriptors.
    In placed mode words 896:1280 belong to the immutable weight bank and
    the deque at 2048 contains (physical m-tile, descriptor) pairs.
    """
    from .dep4 import read_i32_dev

    @flyc.kernel(
        name=f"moe_route_psum_c16_p{int(placed)}_c{int(counted)}",
        known_block_size=[MAX_EXPERTS_PER_BLOCK, 1, 1],
    )
    def route_psum_fused_kernel(
        topk_ids: fx.Pointer,  # (numel,) i32 in
        topids_to_rows: fx.Pointer,  # (numel,) i32 out (contiguous rows)
        masked_m: fx.Pointer,  # (E,) i32 out (per-expert counts)
        starts: fx.Pointer,  # (E,) i32 out (contiguous row base per expert)
        psum: fx.Pointer,  # (E,) i32 out (= m_tile_map)
        numel: Int32,
        experts: Int32,
        max_m: Int32,
        tile_m: Int32,
        scheduled_rows: fx.Pointer,
    ):
        # Uint32: every value here is a non-negative count/index, so `<`, `>=`
        # and `//` lower to ult/uge/divui rather than their signed forms.
        tid = fx.Uint32(fx.thread_idx.x)
        tile_v = fx.Uint32(tile_m)
        tile_minus_1 = tile_v - 1

        lds = fx.SharedAllocator().allocate(_RoutePsumStorage).peek()
        lds_cnt = lds.cnt.ptr
        lds0 = lds.lds0.ptr
        lds1 = lds.lds1.ptr

        topk_p = ptr_buf_tensor(topk_ids)
        rows_p = ptr_buf_tensor(topids_to_rows)
        m_p = ptr_buf_tensor(masked_m)
        s_p = ptr_buf_tensor(starts)
        p_p = ptr_buf_tensor(psum)

        in_expert = tid < fx.Uint32(experts)

        # Phase A: zero the LDS per-expert atomic counter.
        if in_expert:
            lds_cnt[tid] = fx.Int32(0)
        gpu.barrier()

        # Phase B: route + workgroup-scope LDS atomic -> masked-layout rows.
        # The allocator's typed pointer keeps the counter in shared memory.
        # A route to expert -1, or to an id at or past E, claims no slot and
        # gets DROPPED_ROUTE_ROW, as in the split-kernel route. The store is in
        # the else so a valid route is written once.
        numel_i32 = fx.Uint32(numel)
        for route_i32 in range(tid, numel_i32, MAX_EXPERTS_PER_BLOCK):
            e = fx.Int32(topk_p[route_i32])
            routed = (e >= fx.Int32(0)) & (e < experts)
            if const_expr(counted):
                # The bucket size is static; the active prefix changes on replay.
                count = read_i32_dev(scheduled_rows)
                routed = routed & (fx.Int32(route_i32) // 6 < count)
            if routed:
                ptr = lds_cnt + e
                slot = fx.atomic_add(ptr, fx.Int32(1), syncscope="workgroup")
                row = fx.Uint32(slot) + fx.Uint32(e) * fx.Uint32(max_m)
                rows_p[route_i32] = row
            else:
                rows_p[route_i32] = fx.Int32(DROPPED_ROUTE_ROW)
        gpu.barrier()

        # Phase C: tile-aligned inclusive scan of per-expert counts.
        if in_expert:
            m = fx.Uint32(lds_cnt[tid])
            if const_expr(placed):
                # Low half: padded rows. High half: padded owner-1 rows.
                # C16 has at most 512 tiles, i.e. 8192 rows in either half.
                padded = (m + 15) & 0xFFF0
                owner = (fx.Uint32(p_p[896 + tid]) >> 11) & 1
                lds0[tid] = padded | ((owner * padded) << 16)
            else:
                lds0[tid] = (m + tile_minus_1) // tile_v * tile_v
            m_p[tid] = m
        # In the shuffle scan each lane reads only its own initial lds0[tid].
        # Its first inter-wave read is after the wave-total publication barrier.
        if const_expr(not placed):
            gpu.barrier()

        if const_expr(placed):
            # All 16 waves participate. Padded lanes feed zeros; the two
            # 16-bit sums share the same shuffles without a low-half carry.
            scan_lane = tid & 31
            scan_wave = tid >> 5
            partial = fx.Int32(0)
            if in_expert:
                partial = lds0[tid]
            for step in range_constexpr(5):
                peer = gpu.shuffle_up(partial, 1 << step, 32)
                partial = partial + (scan_lane >= (1 << step)).select(peer, fx.Int32(0))
            if scan_lane == 31:
                lds1[scan_wave] = partial
            gpu.barrier()
            if scan_wave == 0:
                subtotal = lds1[scan_lane & 15]
                for step in range_constexpr(4):
                    prior = gpu.shuffle_up(subtotal, 1 << step, 32)
                    subtotal = subtotal + (scan_lane >= (1 << step)).select(
                        prior, fx.Int32(0)
                    )
                if scan_lane < 16:
                    lds0[scan_lane] = subtotal
            gpu.barrier()
            carry_in = fx.Int32(0)
            if scan_wave != 0:
                carry_in = lds0[scan_wave - 1]
            lds1[tid] = partial + carry_in
            gpu.barrier()
            src = lds1
        else:
            src = lds0
            dst = lds1
            for offset in range_constexpr(1, MAX_EXPERTS_PER_BLOCK):
                if const_expr((offset & (offset - 1)) != 0):
                    continue
                if in_expert:
                    val = src[tid]
                    has_prev = tid >= offset
                    prev = fx.Int32(0)
                    if has_prev:
                        prev = src[tid - offset]
                    dst[tid] = val + prev
                gpu.barrier()
                src, dst = dst, src

        if in_expert:
            is_not_first = tid != 0
            start = fx.Int32(0)
            if is_not_first:
                start = src[tid - 1]
            if const_expr(placed):
                start = start & 65535
            m_tid = lds_cnt[tid]
            s_p[tid] = start
            p_p[tid] = start + m_tid
        # Only the inactive suffix is cleared. Phase D below is the sole
        # writer of the live prefix, so no cross-wave WAW dependency exists.
        total_tiles = fx.Uint32(src[383]) >> 4
        if const_expr(placed):
            total_tiles = total_tiles & 4095
        if tid >= total_tiles:
            p_p[tid + 384] = fx.Int32(0)
        gpu.barrier()

        # Phase D: in-place masked -> contiguous row remap.
        for route_i32 in range(tid, numel_i32, MAX_EXPERTS_PER_BLOCK):
            row_raw = rows_p[route_i32]
            if fx.Int32(row_raw) >= 0:
                row = fx.Uint32(row_raw)
                m = fx.Uint32(max_m)
                expert = row // m
                slot = row - expert * m
                has_prev_exp = expert != fx.Uint32(0)
                prev_exp = has_prev_exp.select(expert - fx.Uint32(1), fx.Uint32(0))
                start = has_prev_exp.select(fx.Uint32(src[prev_exp]), fx.Uint32(0))
                if const_expr(placed):
                    start = start & fx.Uint32(65535)
                rows_p[route_i32] = start + slot
                # The route assigned the first slot of a 16-row tile is its
                # only writer. Bits 0..8 hold expert; 9+ hold remaining rows.
                if (slot & 15) == 0:
                    left = fx.Uint32(lds_cnt[expert]) - slot
                    if const_expr(placed):
                        mt = (start + slot) >> 4
                        meta = fx.Uint32(p_p[896 + expert]) & 4095
                        packed = (meta << 19) | ((left & 1023) << 9) | expert
                        p_p[384 + mt] = packed
                        # Inclusive owner-1 tile count through this expert.
                        # For owner 0 it excludes the current tile; for
                        # owner 1 subtract this expert's remaining tiles.
                        ones = fx.Uint32(src[expert]) >> 20
                        front = mt - ones
                        back = total_tiles - 1 - (ones - ((left + 15) >> 4))
                        pos = ((meta & 2048) != 0).select(back, front)
                        # Only the live prefix is defined; both stages
                        # bound their reads by ceil(psum[383] / 16).
                        p_p[2048 + pos * 2] = mt
                        p_p[2049 + pos * 2] = packed
                    else:
                        p_p[384 + ((start + slot) >> 4)] = (left << 9) | expert

    @flyc.jit
    def launch_route_psum_fused(
        topk_ids: fx.Pointer,
        topids_to_rows: fx.Pointer,
        masked_m: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        numel: fx.Int32,
        experts: fx.Int32,
        max_m: fx.Int32,
        tile_m: fx.Int32,
        scheduled_rows: fx.Pointer,
        stream: fx.Stream,
    ):
        route_psum_fused_kernel(
            topk_ids,
            topids_to_rows,
            masked_m,
            starts,
            psum,
            numel,
            experts,
            max_m,
            tile_m,
            scheduled_rows,
        ).launch(
            grid=(1, 1, 1),
            block=(MAX_EXPERTS_PER_BLOCK, 1, 1),
            stream=stream,
        )

    launch_route_psum_fused.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }

    return launch_route_psum_fused
