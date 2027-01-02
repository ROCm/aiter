# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused route + atomic + psum + remap for 512 < E <= 1024 (FlyDSL, one workgroup).

The kernel of ``build_moe_route_psum_fused_module`` keeps one expert per lane, so it
stops at E = 512. Qwen3.8-Flash-Next appends its shared expert as expert 512
(E = 513) and falls back to the counter fill, route and psum-remap launches. This is
the same kernel on a 1024-lane workgroup; the outputs match the split-kernel path
(``topids_to_rows`` in the contiguous layout, ``masked_m``, ``starts``, ``psum`` and
the fine tile -> expert map) bit for bit.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, ptrtoint
from flydsl.expr.typing import Int32

from aiter.ops.flydsl.kernels.kernels_common import get_warp_size
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    ptr_buf_tensor,
)
from aiter.ops.flydsl.kernels.topk.topk_common import _warp_inclusive_prefix_i32

WIDE_ROUTE_EXPERTS = 1024


@fx.struct
class _RoutePsumWideStorage:
    """``cnt``: the per-expert LDS route counter; ``lds0``: per-wave scan totals;
    ``lds1``: the exclusive start of every expert, read by the remap."""

    cnt: fx.Array[fx.Int32, WIDE_ROUTE_EXPERTS, 16]
    lds0: fx.Array[fx.Int32, WIDE_ROUTE_EXPERTS, 16]
    lds1: fx.Array[fx.Int32, WIDE_ROUTE_EXPERTS, 16]


@functools.cache
def build_moe_route_psum_fused_wide_module(emit_aux: bool = True):
    """JIT launcher, same arguments as ``build_moe_route_psum_fused_module``."""

    block = WIDE_ROUTE_EXPERTS
    wave_size = get_warp_size()
    num_waves = block // wave_size
    assert num_waves <= wave_size, "one wave scans the wave totals"

    @flyc.kernel(
        name="moe_route_psum_fused_b1024" + ("" if emit_aux else "_lean"),
        known_block_size=[block, 1, 1],
    )
    def route_psum_fused_wide_kernel(
        topk_ids: fx.Pointer,  # (numel,) i32 in
        topids_to_rows: fx.Pointer,  # (numel,) i32 out (contiguous rows)
        masked_m: fx.Pointer,  # (E,) i32 out (per-expert counts)
        starts: fx.Pointer,  # (E,) i32 out (contiguous row base per expert)
        psum: fx.Pointer,  # (E,) i32 out (= m_tile_map)
        expert_tile_map: fx.Pointer,  # optional fine tile -> expert i32 map
        numel: Int32,
        experts: Int32,
        max_m: Int32,
        tile_m: Int32,
        expert_tile_m: Int32,
    ):
        tid = fx.Uint32(fx.thread_idx.x)
        tile_v = fx.Uint32(tile_m)
        tile_minus_1 = tile_v - 1

        lds = fx.SharedAllocator().allocate(_RoutePsumWideStorage).peek()
        lds_cnt = lds.cnt.ptr
        lds0 = lds.lds0.ptr
        lds1 = lds.lds1.ptr

        topk_p = ptr_buf_tensor(topk_ids)
        rows_p = ptr_buf_tensor(topids_to_rows)
        m_p = ptr_buf_tensor(masked_m)
        s_p = ptr_buf_tensor(starts)
        p_p = ptr_buf_tensor(psum)
        expert_map_p = ptr_buf_tensor(expert_tile_map)

        in_expert = tid < fx.Uint32(experts)

        # Phase A: zero the LDS per-expert atomic counter.
        if in_expert:
            lds_cnt[tid] = fx.Int32(0)
        gpu.barrier()

        # Phase B: route + workgroup-scope LDS atomic -> masked-layout rows. A route
        # to expert -1, or to an id at or past E, claims no slot.
        numel_i32 = fx.Uint32(numel)
        for route_i32 in range(tid, numel_i32, block):
            e = fx.Int32(topk_p[route_i32])
            routed = (e >= fx.Int32(0)) & (e < experts)
            if routed:
                ptr = lds_cnt + e
                slot = fx.atomic_add(ptr, fx.Int32(1), syncscope="workgroup")
                row = fx.Uint32(slot) + fx.Uint32(e) * fx.Uint32(max_m)
                rows_p[route_i32] = row
            else:
                rows_p[route_i32] = fx.Int32(DROPPED_ROUTE_ROW)
        gpu.barrier()

        # Phase C: tile-aligned scan, within each wave, then over the wave totals.
        lane = fx.Int32(tid % wave_size)
        wave = fx.Int32(tid // wave_size)
        aligned_rows = fx.Int32(0)
        if in_expert:
            m = fx.Uint32(lds_cnt[tid])
            aligned_rows = fx.Int32((m + tile_minus_1) // tile_v * tile_v)
            if const_expr(emit_aux):
                m_p[tid] = m
        inclusive = _warp_inclusive_prefix_i32(aligned_rows, lane, wave_size)
        if lane == wave_size - 1:
            lds0[wave] = inclusive
        gpu.barrier()

        if wave == 0:
            active = lane < num_waves
            safe_lane = active.select(lane, fx.Int32(0))
            wave_total = active.select(lds0[safe_lane], fx.Int32(0))
            wave_offset = (
                _warp_inclusive_prefix_i32(wave_total, lane, wave_size) - wave_total
            )
            if active:
                lds0[lane] = wave_offset
        gpu.barrier()

        if in_expert:
            start = lds0[wave] + inclusive - aligned_rows
            m_tid = lds_cnt[tid]
            lds1[tid] = start
            if const_expr(emit_aux):
                s_p[tid] = start
            p_p[tid] = start + m_tid
            expert_map_is_set = fx.Int64(ptrtoint(expert_tile_map)) != 0
            if expert_map_is_set:
                aligned_rows = (fx.Uint32(m_tid) + tile_minus_1) // tile_v * tile_v
                fine_tile = fx.Uint32(expert_tile_m)
                map_start = fx.Uint32(start) // fine_tile
                map_count = aligned_rows // fine_tile
                for local_tile in range(map_count):
                    expert_map_p[map_start + fx.Uint32(local_tile)] = fx.Int32(tid)
        gpu.barrier()

        # Phase D: in-place masked -> contiguous row remap.
        for route_i32 in range(tid, numel_i32, block):
            row_raw = rows_p[route_i32]
            if fx.Int32(row_raw) >= 0:
                row = fx.Uint32(row_raw)
                m = fx.Uint32(max_m)
                expert = row // m
                slot = row - expert * m
                start = fx.Uint32(lds1[expert])
                rows_p[route_i32] = start + slot

    @flyc.jit
    def launch_route_psum_fused_wide(
        topk_ids: fx.Pointer,
        topids_to_rows: fx.Pointer,
        masked_m: fx.Pointer,
        starts: fx.Pointer,
        psum: fx.Pointer,
        expert_tile_map: fx.Pointer,
        numel: fx.Int32,
        experts: fx.Int32,
        max_m: fx.Int32,
        tile_m: fx.Int32,
        expert_tile_m: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        route_psum_fused_wide_kernel(
            topk_ids,
            topids_to_rows,
            masked_m,
            starts,
            psum,
            expert_tile_map,
            numel,
            experts,
            max_m,
            tile_m,
            expert_tile_m,
        ).launch(
            grid=(1, 1, 1),
            block=(block, 1, 1),
            stream=stream,
        )

    launch_route_psum_fused_wide.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }

    return launch_route_psum_fused_wide
