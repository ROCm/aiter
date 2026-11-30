# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B023
"""MegaMoEV2 large-input path: dispatch, GEMM1, GEMM2 and combine fused into one persistent kernel.

Quant runs as a separate kernel. Dispatch plans each destination's rows and publishes them per tile;
GEMM2 work waits only for the GEMM1 tile that feeds it. Used on an instance of 8192 tokens per rank.
"""

import functools
import hashlib
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.shmem as ms
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8, ds_bpermute
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.utility import dtypes

from .. import communication_ops_utils as comm_ops
from . import envs

# The combine accumulation uses the buffer instruction's SGPR soffset field, which the
# copy-atom API does not expose, so it keeps raw buffer loads and stores.
from ..buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from ..flydsl_dispatch_combine_intranode_op import (
    FlyDSLDispatchCombineConfig,
    FlyDSLDispatchCombineIntraNodeOp,
    build_p2p_table,
)
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ..mxfp4_gemm_common import lds_typed_ptr, lds_vec_load
from ..tensor_shim import _preload_compiled, _run_compiled
from .dispatch import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .mega_moe_fused_gemm import (
    LARGE_M_MTPR,
    AddrBuffer,
    MegaMoEConfig,
    _buffer_load,
    _buffer_store,
    _LdsF32View,
    _make_buffer,
    _make_buffer_from_addr,
    _resolve_g2_knobs,
    build_fused_gemm1,
    gemm2_compute_v2,
    issue_a_load_lds_dt,
    kStages,
    load_at,
    select_mega_moe_config,
    store_at,
)
from .mega_moe_stage1 import _validate_dispatch_capacity
from .mega_moe_stage2 import _fp8_scale_for_leader, _stage2_lds_bytes

__all__ = ["LargeMRuntime"]
from .quant import _get_launcher as _get_quant_launcher
from .quant import per_1x32_mx_quant
from .weights import check_bindable, contiguous_weights, weight_spec


class DispatchSlot(IntEnum):
    PAIR_BASE = 0
    P2P_TOKEN = 1
    P2P_SCALE = 2
    P2P_WEIGHT = 3
    P2P_SRCMAP = 4
    SORTED_EXPERT = 5
    TILE_ROW_BASE = 6
    NUM_VALID = 7
    SRCMAP = 8
    LOCAL_HIST = 9
    COUNT_MATRIX = 10
    P2P_COUNT_MATRIX = 11
    COUNT_DONE = 12
    P2P_COUNT_DONE = 13
    TASK_ROW_BASE = 14
    LOCAL_CURSOR = 15
    P2P_PAYLOAD_READY = 16
    PAIR_ORDER = 17
    P2P_TASK_ROW_BASE = 18
    P2P_PLAN_READY = 19
    PLAN_READY = 20
    PAIR_READY = 21
    ENTRY_COUNT = 22
    EPOCH_GATE = 23
    PAIR_ORDER_READY = 24
    WORK_HEAD = 25
    WORK_TAIL = 26
    EXPERT_TILE_END = 27
    GROUP_DONE = 28
    LAUNCH_READY = 29
    P2P_LAUNCH_READY = 30
    MAX_EXPERT_TILES = 31
    PAYLOAD_CHUNK_DONE = 32
    TILE_READY = 33
    P2P_TILE_READY = 34
    TILE_EXPECTED = 35
    ACTIVE_PAYLOAD_BLOCKS = 36
    PAYLOAD_READY_ROWS = 37
    P2P_PAYLOAD_READY_ROWS = 38
    PAYLOAD_BLOCKS_PER_DESTINATION = 39
    PAYLOAD_CHUNKS_PER_DESTINATION = 40
    P2P_TILE_EXPECTED = 41
    READY_TILE_QUEUE = 42
    P2P_READY_TILE_QUEUE = 43
    READY_TILE_EPOCH = 44
    P2P_READY_TILE_EPOCH = 45
    READY_TILE_TAIL = 46
    P2P_READY_TILE_TAIL = 47
    TILE_EXPECTED_SHARED = 48
    TOKEN_DONE = 49


DISPATCH_TABLE_SIZE = max(DispatchSlot) + 1


# Payload producer CTAs for a destination that receives the average share of a rank's rows.
PAYLOAD_PRODUCERS_PER_AVERAGE_DESTINATION = 16


@flyc.jit
def _configure_payload_geometry(
    addr_local_hist,
    addr_chunk_counts,
    addr_block_counts,
    addr_active_blocks,
    lane,
    *,
    fz_npes,
    fz_epr,
    fz_rank,
    payload_chunk_rows,
    dispatch_blocks,
):
    local_hist = AddrBuffer(addr_local_hist)
    chunk_counts = AddrBuffer(addr_chunk_counts)
    block_counts = AddrBuffer(addr_block_counts)
    active_payload_blocks = fx.Int32(0)
    max_blocks = fx.Int32(dispatch_blocks // fz_npes)
    max_source_counts = []
    destination_rows = []
    total_rows = fx.Int32(0)
    for destination in range_constexpr(fz_npes):
        max_source_count = fx.Int32(0)
        rows = fx.Int32(0)
        for local_expert in range(lane, fz_epr, 64):
            ge = fx.Int32(destination * fz_epr) + local_expert
            source_count = load_at(local_hist, ge, fx.Int32, 1)
            max_source_count = (source_count > max_source_count).select(
                source_count, max_source_count
            )
            rows = rows + source_count
        max_source_counts.append(_wave_reduce_max_i32(max_source_count, lane))
        rows = fx.Int32(
            fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(rows, lane), 63)
        )
        destination_rows.append(rows)
        total_rows = total_rows + rows
    for destination in range_constexpr(fz_npes):
        if lane == fx.Int32(0):
            chunks = (
                max_source_counts[destination] + fx.Int32(payload_chunk_rows - 1)
            ) // fx.Int32(payload_chunk_rows)
            chunks = (chunks > fx.Int32(0)).select(chunks, fx.Int32(1))
            chunks = (chunks > fx.Int32(4)).select(chunks, fx.Int32(4))
            store_at(chunks, chunk_counts, fx.Int32(destination))
            # Producers scale with each destination's share of rows; real K3 prefill puts only
            # 1.2-1.6x the average on the busiest destination, so a 2x skew gate never fires.
            scaled_rows = destination_rows[destination] * fx.Int32(fz_npes)
            share_blocks = (
                scaled_rows * fx.Int32(PAYLOAD_PRODUCERS_PER_AVERAGE_DESTINATION)
                + total_rows
                - fx.Int32(1)
            ) // ((total_rows > fx.Int32(0)).select(total_rows, fx.Int32(1)))
            active_blocks = (share_blocks > chunks).select(share_blocks, chunks)
            active_blocks = (active_blocks < max_blocks).select(
                active_blocks, max_blocks
            )
            store_at(active_blocks, block_counts, fx.Int32(destination))
            active_payload_blocks = active_payload_blocks + active_blocks
    if lane == fx.Int32(0):
        store_at(active_payload_blocks, AddrBuffer(addr_active_blocks), fx.Int32(0))


@flyc.jit
def _copy_token_row(source_rsrc, destination_rsrc, lane, *, fz_safe_end_i32, fz_n_i32):
    lane_offset = lane * fx.Int32(4)
    if const_expr(fz_safe_end_i32 > 0):
        for column in range(lane_offset, fz_safe_end_i32, 512):
            value0 = load_at(source_rsrc, column, fx.Int32, 4)
            value1 = load_at(source_rsrc, column + fx.Int32(256), fx.Int32, 4)
            store_at(value0, destination_rsrc, column)
            store_at(value1, destination_rsrc, column + fx.Int32(256))
    if const_expr(fz_safe_end_i32 < fz_n_i32):
        for column in range(lane_offset + fz_safe_end_i32, fz_n_i32, 256):
            value = load_at(source_rsrc, column, fx.Int32, 4)
            store_at(value, destination_rsrc, column)


@flyc.jit
def _publish_tile_range(
    p_tile_ready,
    p_tile_expected,
    p_ready_queue,
    p_ready_epoch,
    p_ready_tail,
    destination,
    destination_base,
    row_begin,
    row_end,
    rows_per_tile,
    payload_epoch,
):
    """Count this chunk into the destination tiles it covers. When the destination's plan enabled ready
    order, the chunk that completes a tile appends the tile to its ready queue (completion order).
    """
    if row_end > row_begin:
        comm_ops.fence_system_release()
        remote_tile_ready = load_at(AddrBuffer(p_tile_ready), destination, fx.Int64, 1)
        remote_tail = load_at(AddrBuffer(p_ready_tail), destination, fx.Int64, 1)
        ready_order = load_at(AddrBuffer(remote_tail), fx.Int32(1), fx.Int32, 1)
        first_tile = (destination_base + row_begin) // rows_per_tile
        last_tile = (destination_base + row_end - fx.Int32(1)) // rows_per_tile
        for tile in range(first_tile, last_tile + fx.Int32(1), 1):
            previous = fx.Int32(
                comm_ops.atomic_add_system(
                    remote_tile_ready + fx.Int64(tile) * fx.Int64(4), fx.Int32(1)
                )
            )
            if ready_order != fx.Int32(0):
                remote_tile_expected = load_at(
                    AddrBuffer(p_tile_expected), destination, fx.Int64, 1
                )
                if previous + fx.Int32(1) == load_at(
                    AddrBuffer(remote_tile_expected), tile, fx.Int32, 1
                ):
                    # The final RMW observes the release sequence of every chunk of the tile.
                    comm_ops.fence_system_acquire()
                    ready_slot = fx.Int32(
                        comm_ops.atomic_add_system(remote_tail, fx.Int32(1))
                    )
                    remote_queue = load_at(
                        AddrBuffer(p_ready_queue), destination, fx.Int64, 1
                    )
                    store_at(tile, AddrBuffer(remote_queue), ready_slot)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    comm_ops.fence_system_release()
                    remote_epoch = load_at(
                        AddrBuffer(p_ready_epoch), destination, fx.Int64, 1
                    )
                    comm_ops.store_i32_system(remote_epoch, ready_slot, payload_epoch)


# fmt: off
@flyc.jit
def emit_dispatch_tokens(
    *, num_waves, fz_npes, fz_epr, fz_k, fz_mtpr, fz_rank, fz_total_experts, fz_nbytes, fz_n_i32, fz_safe_end_i32,
    fz_scale_n_i32, fz_enable_scales, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_sc, dispatch_blocks,
    producer_slot, parity, expected,
):
# fmt: on
    """Destination payload: copy each local token once to every rank that owns one of its experts.

    Producer p serves destination p % npes and token share p // npes. The row lands at source key
    rank * mtpr + token of the destination's indexed payload. When done, p writes this launch's epoch
    to TOKEN_DONE[p]; the route headers of that destination are published only after all its shares.
    """
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(int(i)), fx.Int64, 1)

    p_rx = dp(DispatchSlot.P2P_TOKEN)
    p_sc = dp(DispatchSlot.P2P_SCALE)
    a_token_done = dp(DispatchSlot.TOKEN_DONE)
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    shares = dispatch_blocks // fz_npes
    assert dispatch_blocks % fz_npes == 0
    destination = producer_slot % fx.Int32(fz_npes)
    share = producer_slot // fx.Int32(fz_npes)
    # A probe reads the top-k ids of 64 // group_lanes tokens, one lane per slot.
    group_lanes = 1 << (fz_k - 1).bit_length()
    log2_group = (fz_k - 1).bit_length()
    assert group_lanes <= 64
    probe_tokens = 64 // group_lanes
    member = lane % fx.Int32(group_lanes)
    probe_slot = lane // fx.Int32(group_lanes)
    token_remote = load_at(AddrBuffer(p_rx), destination, fx.Int64, 1)
    if const_expr(fz_enable_scales):
        scale_remote_rsrc = AddrBuffer(load_at(AddrBuffer(p_sc), destination, fx.Int64, 1))
    r_idx = AddrBuffer(addr_in_idx)
    probe0 = (share * fx.Int32(num_waves) + warp) * fx.Int32(probe_tokens)
    probe_stride = fx.Int32(shares * num_waves * probe_tokens)
    for token0 in range(probe0, i32_cur_tok, probe_stride):
        token = token0 + probe_slot
        lane_valid = (member < fx.Int32(fz_k)) & (token < i32_cur_tok)
        safe_route = lane_valid.select(token * fx.Int32(fz_k) + member, fx.Int32(0))
        expert = load_at(r_idx, safe_route, fx.Int32, 1)
        valid_expert = lane_valid & (expert >= fx.Int32(0)) & (expert < fx.Int32(fz_total_experts))
        safe_expert = valid_expert.select(expert, fx.Int32(0))
        hit = valid_expert & (safe_expert // fx.Int32(fz_epr) == destination)
        any_hit = hit.select(fx.Int32(1), fx.Int32(0))
        # Max over the group_lanes lanes of each probed token.
        for step in range_constexpr(log2_group):
            peer = fx.Int32(
                fx.rocdl.ds_bpermute(T.i32, (lane ^ fx.Int32(1 << step)) * fx.Int32(4), any_hit)
            )
            any_hit = (peer > any_hit).select(peer, any_hit)
        for j in range_constexpr(probe_tokens):
            token_hit = fx.Int32(fx.rocdl.readlane(T.i32, any_hit, j * group_lanes))
            if token_hit != fx.Int32(0):
                source_token = token0 + fx.Int32(j)
                payload_row = fx.Int32(fz_rank * fz_mtpr) + source_token
                if const_expr(fz_enable_scales):
                    if const_expr(fz_scale_n_i32 % 4 == 0):
                        scale_offset = lane * fx.Int32(4)
                        if scale_offset < fx.Int32(fz_scale_n_i32):
                            scale = load_at(AddrBuffer(addr_in_sc), source_token * fx.Int32(fz_scale_n_i32) + scale_offset, fx.Int32, 4)
                            store_at(scale, scale_remote_rsrc, payload_row * fx.Int32(fz_scale_n_i32) + scale_offset)
                    elif lane < fx.Int32(fz_scale_n_i32):
                        scale = load_at(AddrBuffer(addr_in_sc), source_token * fx.Int32(fz_scale_n_i32) + lane, fx.Int32, 1)
                        store_at(scale, scale_remote_rsrc, payload_row * fx.Int32(fz_scale_n_i32) + lane)
                source_rsrc = AddrBuffer(addr_in_tok + fx.Int64(source_token) * fx.Int64(fz_nbytes))
                destination_rsrc = AddrBuffer(token_remote + fx.Int64(payload_row) * fx.Int64(fz_nbytes))
                _copy_token_row(
                    source_rsrc,
                    destination_rsrc,
                    lane,
                    fz_safe_end_i32=fz_safe_end_i32,
                    fz_n_i32=fz_n_i32,
                )
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        # Release the rows (system scope: they went to peers) before the share is marked done.
        comm_ops.fence_system_release()
        payload_epoch = (expected // fx.Int32(fz_npes)) * fx.Int32(2) - parity
        comm_ops.store_i32_system(a_token_done, producer_slot, payload_epoch)


# fmt: off
@flyc.jit
def emit_dispatch_plan(
    *, num_waves, fz_npes, fz_epr, fz_mtpr, fz_rank, fz_tile_m, fz_total_experts, addr_disp, parity, expected,
    dispatch_blocks, payload_chunk_rows, lds_plan_base,
):
# fmt: on
    """Build a destination-owned compact plan in one producer-only CTA.

    The producer CTAs count the routes into the local histogram (emit_dispatch_group) and group them after the
    plan publishes the pair prefix.
    """
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(i), fx.Int64, 1)

    a_pair_base = dp(DispatchSlot.PAIR_BASE)
    a_se = dp(DispatchSlot.SORTED_EXPERT)
    a_trb = dp(DispatchSlot.TILE_ROW_BASE)
    a_nv = dp(DispatchSlot.NUM_VALID)
    a_sm = dp(DispatchSlot.SRCMAP)
    a_lh = dp(DispatchSlot.LOCAL_HIST)
    a_bc = dp(DispatchSlot.COUNT_MATRIX)
    p_bc = dp(DispatchSlot.P2P_COUNT_MATRIX)
    a_cd = dp(DispatchSlot.COUNT_DONE)
    p_cd = dp(DispatchSlot.P2P_COUNT_DONE)
    a_lc = dp(DispatchSlot.LOCAL_CURSOR)
    p_mb = dp(DispatchSlot.P2P_TASK_ROW_BASE)
    p_plan_ready = dp(DispatchSlot.P2P_PLAN_READY)
    a_pair_ready = dp(DispatchSlot.PAIR_READY)
    a_pair_order_ready = dp(DispatchSlot.PAIR_ORDER_READY)
    a_expert_tile_end = dp(DispatchSlot.EXPERT_TILE_END)
    a_group_done = dp(DispatchSlot.GROUP_DONE)
    a_max_expert_tiles = dp(DispatchSlot.MAX_EXPERT_TILES)
    a_tile_ready = dp(DispatchSlot.TILE_READY)
    a_tile_expected = dp(DispatchSlot.TILE_EXPECTED)
    a_ready_tail = dp(DispatchSlot.READY_TILE_TAIL)
    a_tile_expected_shared = dp(DispatchSlot.TILE_EXPECTED_SHARED)
    a_active_payload_blocks = dp(DispatchSlot.ACTIVE_PAYLOAD_BLOCKS)
    a_payload_blocks_per_destination = dp(DispatchSlot.PAYLOAD_BLOCKS_PER_DESTINATION)
    a_payload_chunks_per_destination = dp(DispatchSlot.PAYLOAD_CHUNKS_PER_DESTINATION)

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    block_threads = num_waves * 64

    gtid = tid
    gnt = fx.Int32(block_threads)
    # LDS plan table: per local expert [first tile, tiles, rows, rows from each source], then the tile count.
    plan_row_bytes = 4 * (3 + fz_npes)
    plan_tiles_off = fz_epr * plan_row_bytes
    assert payload_chunk_rows % fz_tile_m == 0
    chunk_tiles = payload_chunk_rows // fz_tile_m
    r_lh = AddrBuffer(a_lh)
    r_bc = AddrBuffer(a_bc)
    r_pair_base = AddrBuffer(a_pair_base)
    r_lc = AddrBuffer(a_lc)
    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(a_group_done, fx.Int32(dispatch_blocks))
        comm_ops.fence_agent_acquire()
        store_at(fx.Int32(0), AddrBuffer(a_group_done), fx.Int32(0))
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        comm_ops.fence_agent_release()
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    comm_ops.fence_agent_acquire()

    if const_expr(dispatch_blocks > 32):
        if warp == fx.Int32(0):
            _configure_payload_geometry(
                a_lh,
                a_payload_chunks_per_destination,
                a_payload_blocks_per_destination,
                a_active_payload_blocks,
                lane,
                fz_npes=fz_npes,
                fz_epr=fz_epr,
                fz_rank=fz_rank,
                payload_chunk_rows=payload_chunk_rows,
                dispatch_blocks=dispatch_blocks,
            )
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        comm_ops.fence_agent_release()

    # Transpose the source histogram into each destination's count matrix.
    for ge in range(gtid, fz_total_experts, gnt):
        destination = ge // fx.Int32(fz_epr)
        local_expert = ge - destination * fx.Int32(fz_epr)
        remote_bigcnt = load_at(AddrBuffer(p_bc), destination, fx.Int64, 1)
        count = load_at(r_lh, ge, fx.Int32, 1)
        store_at(count, AddrBuffer(remote_bigcnt), fx.Int32(fz_rank * fz_epr) + local_expert)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()

    # Warp 0 plans local experts after all source matrices arrive.
    if warp == fx.Int32(0):
        comm_ops.fence_system_release()
        for peer in range(lane, fz_npes, 64):
            remote_done = load_at(AddrBuffer(p_cd), peer, fx.Int64, 1)
            done_index = parity * fx.Int32(fz_npes) + fx.Int32(fz_rank)
            comm_ops.store_i32_system(remote_done, done_index, expected)
        for source in range(lane, fz_npes, 64):
            done_index = parity * fx.Int32(fz_npes) + source
            comm_ops.wait_i32_until_equals(a_cd + fx.Int64(done_index) * fx.Int64(4), expected)
        comm_ops.fence_system_acquire()

        r_nv = AddrBuffer(a_nv)
        row_carry = fx.Int32(0)
        max_expert_tiles = fx.Int32(0)
        for expert_chunk in range_constexpr((fz_epr + 63) // 64):
            local_expert = fx.Int32(expert_chunk * 64) + lane
            valid_expert = local_expert < fx.Int32(fz_epr)
            safe_expert = valid_expert.select(local_expert, fx.Int32(0))
            ge = fx.Int32(fz_rank * fz_epr + local_expert)
            source_counts = []
            total_count = fx.Int32(0)
            for source in range_constexpr(fz_npes):
                source_count = load_at(r_bc, fx.Int32(source * fz_epr) + safe_expert, fx.Int32, 1)
                source_count = valid_expert.select(source_count, fx.Int32(0))
                source_counts.append(source_count)
                total_count = total_count + source_count
            num_tiles = (total_count + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
            chunk_max = _wave_reduce_max_i32(num_tiles, lane)
            max_expert_tiles = (chunk_max > max_expert_tiles).select(
                chunk_max, max_expert_tiles
            )
            padded_rows = num_tiles * fx.Int32(fz_tile_m)
            inclusive_rows = _wave_inclusive_scan_i32(padded_rows, lane)
            local_row_base = row_carry + inclusive_rows - padded_rows

            sender_prefix = fx.Int32(0)
            for source in range_constexpr(fz_npes):
                if valid_expert:
                    remote_my_base = load_at(AddrBuffer(p_mb), fx.Int32(source), fx.Int64, 1)
                    store_at(local_row_base + sender_prefix, AddrBuffer(remote_my_base), ge)
                sender_prefix = sender_prefix + source_counts[source]

            if valid_expert:
                store_at((local_row_base + padded_rows) // fx.Int32(fz_tile_m), AddrBuffer(a_expert_tile_end), local_expert)
                # The per-tile metadata is written below by every wave of the CTA, one tile per thread.
                row = lds_plan_base + local_expert * fx.Int32(plan_row_bytes)
                fx.ptr_store(local_row_base // fx.Int32(fz_tile_m), lds_typed_ptr(row, T.i32))
                fx.ptr_store(num_tiles, lds_typed_ptr(row + fx.Int32(4), T.i32))
                fx.ptr_store(total_count, lds_typed_ptr(row + fx.Int32(8), T.i32))
                for source in range_constexpr(fz_npes):
                    fx.ptr_store(source_counts[source], lds_typed_ptr(row + fx.Int32(12 + 4 * source), T.i32))

            last_lane = min(63, fz_epr - expert_chunk * 64 - 1)
            row_carry = row_carry + fx.Int32(fx.rocdl.readlane(T.i32, inclusive_rows, last_lane))

        if lane == fx.Int32(0):
            store_at(row_carry, r_nv, fx.Int32(0))
            store_at(max_expert_tiles, AddrBuffer(a_max_expert_tiles), fx.Int32(0))
            # Skewed routing (one expert holds >= 1/8 of the m-tiles): GEMM1 takes m-tiles in payload
            # completion order from the ready queue, so no CTA waits on a late hot-expert tile while
            # others are ready. [tail, enabled]; no source reads them before it sees this plan.
            ready_order = (max_expert_tiles * fx.Int32(8 * fz_tile_m) >= row_carry).select(
                fx.Int32(1), fx.Int32(0)
            )
            store_at(fx.Int32(0), AddrBuffer(a_ready_tail), fx.Int32(0))
            store_at(ready_order, AddrBuffer(a_ready_tail), fx.Int32(1))
            fx.ptr_store(row_carry // fx.Int32(fz_tile_m), lds_typed_ptr(lds_plan_base + fx.Int32(plan_tiles_off), T.i32))
    elif warp == fx.Int32(1):
        # Build the global-expert exclusive prefix cooperatively.
        pairs_per_lane = (fz_total_experts + 63) // 64
        lane_base = lane * fx.Int32(pairs_per_lane)
        lane_total = fx.Int32(0)
        lane_counts = []
        for item in range_constexpr(pairs_per_lane):
            ge = lane_base + fx.Int32(item)
            valid_ge = ge < fx.Int32(fz_total_experts)
            safe_ge = valid_ge.select(ge, fx.Int32(0))
            source_count = load_at(r_lh, safe_ge, fx.Int32, 1)
            source_count = valid_ge.select(source_count, fx.Int32(0))
            lane_counts.append(source_count)
            lane_total = lane_total + source_count
        lane_prefix = _wave_inclusive_scan_i32(lane_total, lane) - lane_total
        source_prefix = lane_prefix
        for item in range_constexpr(pairs_per_lane):
            ge = lane_base + fx.Int32(item)
            valid_ge = ge < fx.Int32(fz_total_experts)
            if valid_ge:
                store_at(source_prefix, r_pair_base, ge)
                store_at(source_prefix, r_lc, ge)
            source_prefix = source_prefix + lane_counts[item]
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        comm_ops.fence_agent_release()
        if lane == fx.Int32(0):
            comm_ops.store_i32_system(a_pair_ready, parity, expected)

    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    # Per-tile metadata, one tile per thread: the sizes warp 0 parked in LDS give each tile its expert,
    # and its expected payload chunk count follows from the source prefixes (chunks are whole tiles).
    total_tiles = fx.Int32(fx.ptr_load(lds_typed_ptr(lds_plan_base + fx.Int32(plan_tiles_off), T.i32), result_type=T.i32))
    for flat_tile in range(tid, total_tiles, block_threads):
        owner_expert = fx.Int32(0)
        for expert in range(fx.Int32(0), fx.Int32(fz_epr), 1):
            row = lds_plan_base + expert * fx.Int32(plan_row_bytes)
            first = fx.Int32(fx.ptr_load(lds_typed_ptr(row, T.i32), result_type=T.i32))
            count = fx.Int32(fx.ptr_load(lds_typed_ptr(row + fx.Int32(4), T.i32), result_type=T.i32))
            hit = (flat_tile >= first) & (flat_tile < first + count)
            owner_expert = hit.select(expert, owner_expert)
        row = lds_plan_base + owner_expert * fx.Int32(plan_row_bytes)
        base_tile = fx.Int32(fx.ptr_load(lds_typed_ptr(row, T.i32), result_type=T.i32))
        num_tiles = fx.Int32(fx.ptr_load(lds_typed_ptr(row + fx.Int32(4), T.i32), result_type=T.i32))
        total_count = fx.Int32(fx.ptr_load(lds_typed_ptr(row + fx.Int32(8), T.i32), result_type=T.i32))
        tile = flat_tile - base_tile
        expected_chunks = fx.Int32(1)
        sender_prefix = fx.Int32(0)
        for source in range_constexpr(fz_npes):
            source_count = fx.Int32(
                fx.ptr_load(lds_typed_ptr(row + fx.Int32(12 + 4 * source), T.i32), result_type=T.i32)
            )
            unaligned = sender_prefix % fx.Int32(fz_tile_m) != fx.Int32(0)
            prefix_tile = sender_prefix // fx.Int32(fz_tile_m)
            source_boundary = unaligned & (source_count > fx.Int32(0)) & (sender_prefix > fx.Int32(0))
            source_boundary = source_boundary & (tile == prefix_tile)
            step = tile - prefix_tile
            chunk_boundary = unaligned & (step > fx.Int32(0)) & (step % fx.Int32(chunk_tiles) == fx.Int32(0))
            chunk_boundary = chunk_boundary & (step * fx.Int32(fz_tile_m) < source_count)
            expected_chunks = expected_chunks + source_boundary.select(fx.Int32(1), fx.Int32(0))
            expected_chunks = expected_chunks + chunk_boundary.select(fx.Int32(1), fx.Int32(0))
            sender_prefix = sender_prefix + source_count
        store_at(fx.Int32(0), AddrBuffer(a_tile_ready), flat_tile)
        store_at(expected_chunks, AddrBuffer(a_tile_expected), flat_tile)
        # Peers read the expected counts for the ready queue from the symmetric copy; this rank's GEMM1
        # waits read the local one.
        store_at(expected_chunks, AddrBuffer(a_tile_expected_shared), flat_tile)
        store_at(fx.Int32(fz_rank * fz_epr) + owner_expert, AddrBuffer(a_se), flat_tile)
        local_row_base = base_tile * fx.Int32(fz_tile_m)
        store_at(local_row_base + tile * fx.Int32(fz_tile_m), AddrBuffer(a_trb), flat_tile)
        if tile == num_tiles - fx.Int32(1):
            for pad in range(local_row_base + total_count, local_row_base + num_tiles * fx.Int32(fz_tile_m), 1):
                store_at(fx.Int32(fz_npes * fz_mtpr), AddrBuffer(a_sm), pad)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if warp == fx.Int32(0):
        comm_ops.fence_system_release()
        for source in range(lane, fz_npes, 64):
            remote_ready = load_at(AddrBuffer(p_plan_ready), source, fx.Int64, 1)
            ready_index = parity * fx.Int32(fz_npes) + fx.Int32(fz_rank)
            comm_ops.store_i32_system(remote_ready, ready_index, expected)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        active_group_blocks = fx.Int32(dispatch_blocks)
        if const_expr(dispatch_blocks > 32):
            active_group_blocks = load_at(AddrBuffer(a_active_payload_blocks), fx.Int32(0), fx.Int32, 1)
        comm_ops.wait_i32_until_equals(a_group_done, active_group_blocks)
        comm_ops.fence_agent_acquire()
        comm_ops.fence_agent_release()
        comm_ops.store_i32_system(a_pair_order_ready, parity, expected)


# fmt: off
@flyc.jit
def emit_dispatch_group(
    *, num_waves, fz_k, fz_total_experts, addr_disp, i32_cur_tok, addr_in_idx, dispatch_blocks,
    producer_slot, parity, expected, dest_payload, fz_npes, fz_epr, fz_mtpr, fz_rank, fz_nbytes, fz_n_i32,
    fz_safe_end_i32, fz_scale_n_i32, fz_enable_scales, addr_in_tok, addr_in_sc,
):
# fmt: on
    """Count and group disjoint route spans across payload producer CTAs.

    With dest_payload, the token rows are sent after the group pass, while the owner orders the
    pairs (the fz_* and addr_in_* arguments serve only that).
    """
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(int(i)), fx.Int64, 1)

    a_pair_ready = dp(DispatchSlot.PAIR_READY)
    a_pair_order_ready = dp(DispatchSlot.PAIR_ORDER_READY)
    a_local_hist = dp(DispatchSlot.LOCAL_HIST)
    a_local_cursor = dp(DispatchSlot.LOCAL_CURSOR)
    a_pair_order = dp(DispatchSlot.PAIR_ORDER)
    a_group_done = dp(DispatchSlot.GROUP_DONE)
    a_active_payload_blocks = dp(DispatchSlot.ACTIVE_PAYLOAD_BLOCKS)
    r_idx = AddrBuffer(addr_in_idx)
    r_pair = AddrBuffer(a_pair_order)
    tid = fx.thread_idx.x
    block_threads = fx.Int32(num_waves * 64)
    group_tid = producer_slot * block_threads + tid
    group_threads = fx.Int32(dispatch_blocks) * block_threads
    route_limit = i32_cur_tok * fx.Int32(fz_k)

    for route in range(group_tid, route_limit, group_threads):
        expert = load_at(r_idx, route, fx.Int32, 1)
        valid = (expert >= fx.Int32(0)) & (expert < fx.Int32(fz_total_experts))
        if valid:
            comm_ops.atomic_add_agent(a_local_hist + fx.Int64(expert) * fx.Int64(4), fx.Int32(1))
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        comm_ops.fence_agent_release()
        comm_ops.atomic_add_agent(a_group_done, fx.Int32(1))
    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(a_pair_ready + fx.Int64(parity) * fx.Int64(4), expected)
        comm_ops.fence_agent_acquire()
    fx.barrier()

    active_group_blocks = fx.Int32(dispatch_blocks)
    if const_expr(dispatch_blocks > 32):
        active_group_blocks = load_at(AddrBuffer(a_active_payload_blocks), fx.Int32(0), fx.Int32, 1)
    group_active = producer_slot < active_group_blocks
    if group_active:
        active_group_tid = producer_slot * block_threads + tid
        active_group_threads = active_group_blocks * block_threads
        for route in range(active_group_tid, route_limit, active_group_threads):
            expert = load_at(r_idx, route, fx.Int32, 1)
            valid = (expert >= fx.Int32(0)) & (expert < fx.Int32(fz_total_experts))
            if valid:
                position = fx.Int32(
                    comm_ops.atomic_add_agent(a_local_cursor + fx.Int64(expert) * fx.Int64(4), fx.Int32(1))
                )
                store_at(route, r_pair, position)
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if tid == fx.Int32(0):
            comm_ops.fence_agent_release()
            comm_ops.atomic_add_agent(a_group_done, fx.Int32(1))
    # Destination payload: send the token rows after the group pass, so the owner's pair order
    # (which every header waits for) does not wait for the slowest token share.
    if const_expr(dest_payload):
        emit_dispatch_tokens(
            num_waves=num_waves, fz_k=fz_k, fz_total_experts=fz_total_experts, addr_disp=addr_disp,
            i32_cur_tok=i32_cur_tok, addr_in_idx=addr_in_idx, dispatch_blocks=dispatch_blocks,
            producer_slot=producer_slot, parity=parity, expected=expected, fz_npes=fz_npes, fz_epr=fz_epr,
            fz_mtpr=fz_mtpr, fz_rank=fz_rank, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
            fz_safe_end_i32=fz_safe_end_i32, fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales,
            addr_in_tok=addr_in_tok, addr_in_sc=addr_in_sc,
        )
    # Payload-active producers are chosen per destination, so some of them sit
    # out adaptive grouping; all must still see this launch's pair order.
    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(a_pair_order_ready + fx.Int64(parity) * fx.Int64(4), expected)
        comm_ops.fence_agent_acquire()
    fx.barrier()


# fmt: off
@flyc.jit
def emit_dispatch_payload(
    *, num_waves, fz_epr, fz_k, fz_mtpr, fz_rank, fz_total_experts, fz_nbytes, fz_n_i32, fz_safe_end_i32,
    fz_scale_n_i32, fz_enable_scales, addr_disp, addr_in_tok, addr_in_wts, addr_in_sc, dispatch_blocks,
    producer_slot, parity, expected, producers_per_destination, chunks_per_destination, payload_chunk_rows,
):
# fmt: on
    """Produce independently publishable expert payloads from a compact plan.

    Each (expert, chunk of payload_chunk_rows source rows) is one task; a chunk publishes the destination tiles
    it completes, and the last chunk of an expert publishes the expert.
    """
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(i), fx.Int64, 1)

    p_rx = dp(DispatchSlot.P2P_TOKEN)
    p_sc = dp(DispatchSlot.P2P_SCALE)
    p_wts = dp(DispatchSlot.P2P_WEIGHT)
    p_sm = dp(DispatchSlot.P2P_SRCMAP)
    a_pair_base = dp(DispatchSlot.PAIR_BASE)
    a_lh = dp(DispatchSlot.LOCAL_HIST)
    a_mb = dp(DispatchSlot.TASK_ROW_BASE)
    p_payload_ready = dp(DispatchSlot.P2P_PAYLOAD_READY)
    a_pair_order = dp(DispatchSlot.PAIR_ORDER)
    a_plan_ready = dp(DispatchSlot.PLAN_READY)
    a_chunk_done = dp(DispatchSlot.PAYLOAD_CHUNK_DONE)
    p_tile_ready = dp(DispatchSlot.P2P_TILE_READY)
    p_tile_expected = dp(DispatchSlot.P2P_TILE_EXPECTED)
    p_ready_queue = dp(DispatchSlot.P2P_READY_TILE_QUEUE)
    p_ready_epoch = dp(DispatchSlot.P2P_READY_TILE_EPOCH)
    p_ready_tail = dp(DispatchSlot.P2P_READY_TILE_TAIL)
    p_payload_ready_rows = dp(DispatchSlot.P2P_PAYLOAD_READY_ROWS)

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    r_pair_base = AddrBuffer(a_pair_base)
    r_lh = AddrBuffer(a_lh)
    r_mb = AddrBuffer(a_mb)
    r_pair = AddrBuffer(a_pair_order)
    r_wts = AddrBuffer(addr_in_wts)
    r_chunk_done = AddrBuffer(a_chunk_done)
    row0 = warp
    row_stride = fx.Int32(num_waves)

    def _publish_task(destination, local_expert, ge):
        comm_ops.fence_system_release()
        ready_remote = load_at(AddrBuffer(p_payload_ready), destination, fx.Int64, 1)
        ready_index = parity * fx.Int32(fz_epr) + local_expert
        comm_ops.atomic_add_system(ready_remote + fx.Int64(ready_index) * fx.Int64(4), fx.Int32(1))
        store_at(fx.Int32(0), r_lh, ge)

    def _finish_task(destination, local_expert, ge, num_chunks):
        comm_ops.fence_system_release()
        completed = fx.Int32(
            comm_ops.atomic_add_agent(a_chunk_done + fx.Int64(ge) * fx.Int64(4), fx.Int32(1))
        )
        if completed == num_chunks - fx.Int32(1):
            comm_ops.fence_agent_acquire()
            store_at(fx.Int32(0), r_chunk_done, ge)
            _publish_task(destination, local_expert, ge)

    num_destinations = fz_total_experts // fz_epr
    assert payload_chunk_rows > 0 and dispatch_blocks % num_destinations == 0
    # Equal on every rank: all ranks run the same launches.
    payload_epoch = (expected // fx.Int32(num_destinations)) * fx.Int32(2) - parity
    task_limit = fx.Int32(fz_epr) * chunks_per_destination
    task0 = producer_slot // fx.Int32(num_destinations)
    task_stride = fx.Int32(producers_per_destination)
    producer_destination = producer_slot % fx.Int32(num_destinations)
    ready_index = parity * fx.Int32(num_destinations) + producer_destination
    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(a_plan_ready + fx.Int64(ready_index) * fx.Int64(4), expected)
        comm_ops.fence_system_acquire()
    destination_ready_rows = fx.Int32(0)
    if tid == fx.Int32(0):
        remote_ready_rows = load_at(AddrBuffer(p_payload_ready_rows), producer_destination, fx.Int64, 1)
        destination_ready_rows = load_at(AddrBuffer(remote_ready_rows), fx.Int32(0), fx.Int32, 1)
    fx.barrier()
    for task_index in range(task0, task_limit, task_stride):
        chunk_id = task_index // fx.Int32(fz_epr)
        rotated_expert = task_index - chunk_id * fx.Int32(fz_epr)
        rotation = (chunk_id * fx.Int32(17)) % fx.Int32(fz_epr)
        local_expert = (rotated_expert + fx.Int32(fz_epr) - rotation) % fx.Int32(fz_epr)
        destination = producer_destination
        ge = destination * fx.Int32(fz_epr) + local_expert
        source_count_lane = fx.Int32(0)
        source_base_lane = fx.Int32(0)
        destination_base_lane = fx.Int32(0)
        if lane == fx.Int32(0):
            source_count_lane = load_at(r_lh, ge, fx.Int32, 1)
            source_base_lane = load_at(r_pair_base, ge, fx.Int32, 1)
            destination_base_lane = load_at(r_mb, ge, fx.Int32, 1)
        source_count = fx.Int32(fx.rocdl.readfirstlane(T.i32, source_count_lane))
        source_base = fx.Int32(fx.rocdl.readfirstlane(T.i32, source_base_lane))
        destination_base = fx.Int32(fx.rocdl.readfirstlane(T.i32, destination_base_lane))
        num_chunks = (source_count + fx.Int32(payload_chunk_rows - 1)) // fx.Int32(
            payload_chunk_rows
        )
        num_chunks = (num_chunks > fx.Int32(0)).select(num_chunks, fx.Int32(1))
        chunk_active = chunk_id < num_chunks
        chunk_begin = chunk_id * fx.Int32(payload_chunk_rows)
        chunk_limit = chunk_begin + fx.Int32(payload_chunk_rows)
        chunk_end = (source_count < chunk_limit).select(source_count, chunk_limit)
        row_begin = chunk_active.select(chunk_begin, fx.Int32(0))
        row_end = chunk_active.select(chunk_end, fx.Int32(0))
        wts_remote_rsrc = AddrBuffer(load_at(AddrBuffer(p_wts), destination, fx.Int64, 1))
        srcmap_remote_rsrc = AddrBuffer(load_at(AddrBuffer(p_sm), destination, fx.Int64, 1))
        token_remote = load_at(AddrBuffer(p_rx), destination, fx.Int64, 1)
        if const_expr(fz_enable_scales):
            scale_remote_rsrc = AddrBuffer(load_at(AddrBuffer(p_sc), destination, fx.Int64, 1))
        for row in range(row_begin + row0, row_end, row_stride):
            wk_lane = fx.Int32(0)
            if lane == fx.Int32(0):
                wk_lane = load_at(r_pair, source_base + row, fx.Int32, 1)
            wk = fx.Int32(fx.rocdl.readfirstlane(T.i32, wk_lane))
            source_token = wk // fx.Int32(fz_k)
            topk_slot = wk % fx.Int32(fz_k)
            destination_row = destination_base + row

            def _copy_route_header():
                weight = load_at(r_wts, wk, fx.Float32, 1)
                source_encoding = (fx.Int32(fz_rank * fz_mtpr) + source_token) | (topk_slot << fx.Int32(24))
                weight_bits = fx.Vector.from_elements([weight], fx.Float32).bitcast(fx.Int32)[0]
                store_at(weight_bits, wts_remote_rsrc, destination_row)
                store_at(source_encoding, srcmap_remote_rsrc, destination_row)

            if lane == fx.Int32(0):
                _copy_route_header()

            if const_expr(fz_enable_scales):
                scale_lane = lane
                if const_expr(fz_scale_n_i32 % 4 == 0):
                    scale_offset = scale_lane * fx.Int32(4)
                    if scale_offset < fx.Int32(fz_scale_n_i32):
                        scale = load_at(AddrBuffer(addr_in_sc), source_token * fx.Int32(fz_scale_n_i32) + scale_offset, fx.Int32, 4)
                        store_at(scale, scale_remote_rsrc, destination_row * fx.Int32(fz_scale_n_i32) + scale_offset)
                elif scale_lane < fx.Int32(fz_scale_n_i32):
                    scale = load_at(AddrBuffer(addr_in_sc), source_token * fx.Int32(fz_scale_n_i32) + scale_lane, fx.Int32, 1)
                    store_at(scale, scale_remote_rsrc, destination_row * fx.Int32(fz_scale_n_i32) + scale_lane)
            source_rsrc = AddrBuffer(addr_in_tok + fx.Int64(source_token) * fx.Int64(fz_nbytes))
            destination_rsrc = AddrBuffer(token_remote + fx.Int64(destination_row) * fx.Int64(fz_nbytes))
            _copy_token_row(
                source_rsrc,
                destination_rsrc,
                lane,
                fz_safe_end_i32=fz_safe_end_i32,
                fz_n_i32=fz_n_i32,
            )

        if chunk_active:
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                _publish_tile_range(
                    p_tile_ready,
                    p_tile_expected,
                    p_ready_queue,
                    p_ready_epoch,
                    p_ready_tail,
                    destination,
                    destination_base,
                    row_begin,
                    row_end,
                    destination_ready_rows,
                    payload_epoch,
                )
                _finish_task(destination, local_expert, ge, num_chunks)
            fx.barrier()


# fmt: off
@flyc.jit
def emit_dispatch_headers(
    *, num_waves, fz_epr, fz_k, fz_mtpr, fz_rank, fz_total_experts, addr_disp, addr_in_wts, dispatch_blocks,
    producer_slot, parity, expected, producers_per_destination, chunks_per_destination, payload_chunk_rows,
):
# fmt: on
    """Destination payload: the (expert, chunk) tasks of emit_dispatch_payload without the row copies.

    All waves write the route headers (weight, source key) of this producer's tasks, one route per
    thread. Then warp 0 waits until every token share of the destination is done (TOKEN_DONE) and
    publishes the tasks, one per lane, with the same tile accounting as emit_dispatch_payload.
    """
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(i), fx.Int64, 1)

    p_wts = dp(DispatchSlot.P2P_WEIGHT)
    p_sm = dp(DispatchSlot.P2P_SRCMAP)
    a_pair_base = dp(DispatchSlot.PAIR_BASE)
    a_lh = dp(DispatchSlot.LOCAL_HIST)
    a_mb = dp(DispatchSlot.TASK_ROW_BASE)
    p_payload_ready = dp(DispatchSlot.P2P_PAYLOAD_READY)
    a_pair_order = dp(DispatchSlot.PAIR_ORDER)
    a_plan_ready = dp(DispatchSlot.PLAN_READY)
    a_chunk_done = dp(DispatchSlot.PAYLOAD_CHUNK_DONE)
    p_tile_ready = dp(DispatchSlot.P2P_TILE_READY)
    p_tile_expected = dp(DispatchSlot.P2P_TILE_EXPECTED)
    p_ready_queue = dp(DispatchSlot.P2P_READY_TILE_QUEUE)
    p_ready_epoch = dp(DispatchSlot.P2P_READY_TILE_EPOCH)
    p_ready_tail = dp(DispatchSlot.P2P_READY_TILE_TAIL)
    p_payload_ready_rows = dp(DispatchSlot.P2P_PAYLOAD_READY_ROWS)
    a_token_done = dp(DispatchSlot.TOKEN_DONE)

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    block_threads = fx.Int32(num_waves * 64)
    r_pair_base = AddrBuffer(a_pair_base)
    r_lh = AddrBuffer(a_lh)
    r_mb = AddrBuffer(a_mb)
    r_pair = AddrBuffer(a_pair_order)
    r_wts = AddrBuffer(addr_in_wts)
    r_chunk_done = AddrBuffer(a_chunk_done)

    def _publish_task(destination, local_expert, ge):
        comm_ops.fence_system_release()
        ready_remote = load_at(AddrBuffer(p_payload_ready), destination, fx.Int64, 1)
        ready_index = parity * fx.Int32(fz_epr) + local_expert
        comm_ops.atomic_add_system(ready_remote + fx.Int64(ready_index) * fx.Int64(4), fx.Int32(1))
        store_at(fx.Int32(0), r_lh, ge)

    def _finish_task(destination, local_expert, ge, num_chunks):
        comm_ops.fence_system_release()
        completed = fx.Int32(
            comm_ops.atomic_add_agent(a_chunk_done + fx.Int64(ge) * fx.Int64(4), fx.Int32(1))
        )
        if completed == num_chunks - fx.Int32(1):
            comm_ops.fence_agent_acquire()
            store_at(fx.Int32(0), r_chunk_done, ge)
            _publish_task(destination, local_expert, ge)

    num_destinations = fz_total_experts // fz_epr
    assert payload_chunk_rows > 0 and dispatch_blocks % num_destinations == 0
    token_shares = dispatch_blocks // num_destinations
    payload_epoch = (expected // fx.Int32(num_destinations)) * fx.Int32(2) - parity
    task_limit = fx.Int32(fz_epr) * chunks_per_destination
    task0 = producer_slot // fx.Int32(num_destinations)
    task_stride = fx.Int32(producers_per_destination)
    destination = producer_slot % fx.Int32(num_destinations)
    ready_index = parity * fx.Int32(num_destinations) + destination

    def _decode(task_index, uniform):
        # The task's expert and row range; uniform = the same task on every lane.
        chunk_id = task_index // fx.Int32(fz_epr)
        rotated_expert = task_index - chunk_id * fx.Int32(fz_epr)
        rotation = (chunk_id * fx.Int32(17)) % fx.Int32(fz_epr)
        local_expert = (rotated_expert + fx.Int32(fz_epr) - rotation) % fx.Int32(fz_epr)
        ge = destination * fx.Int32(fz_epr) + local_expert
        source_count = load_at(r_lh, ge, fx.Int32, 1)
        source_base = load_at(r_pair_base, ge, fx.Int32, 1)
        destination_base = load_at(r_mb, ge, fx.Int32, 1)
        if const_expr(uniform):
            # Every lane loaded the same words; keep them in SGPRs.
            source_count = fx.Int32(fx.rocdl.readfirstlane(T.i32, source_count))
            source_base = fx.Int32(fx.rocdl.readfirstlane(T.i32, source_base))
            destination_base = fx.Int32(fx.rocdl.readfirstlane(T.i32, destination_base))
        num_chunks = (source_count + fx.Int32(payload_chunk_rows - 1)) // fx.Int32(payload_chunk_rows)
        num_chunks = (num_chunks > fx.Int32(0)).select(num_chunks, fx.Int32(1))
        chunk_active = chunk_id < num_chunks
        chunk_begin = chunk_id * fx.Int32(payload_chunk_rows)
        chunk_limit = chunk_begin + fx.Int32(payload_chunk_rows)
        chunk_end = (source_count < chunk_limit).select(source_count, chunk_limit)
        row_begin = chunk_active.select(chunk_begin, fx.Int32(0))
        row_end = chunk_active.select(chunk_end, fx.Int32(0))
        return local_expert, ge, source_base, destination_base, row_begin, row_end, num_chunks, chunk_active

    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(a_plan_ready + fx.Int64(ready_index) * fx.Int64(4), expected)
        comm_ops.fence_system_acquire()
    fx.barrier()
    wts_remote_rsrc = AddrBuffer(load_at(AddrBuffer(p_wts), destination, fx.Int64, 1))
    srcmap_remote_rsrc = AddrBuffer(load_at(AddrBuffer(p_sm), destination, fx.Int64, 1))
    for task_index in range(task0, task_limit, task_stride):
        _le, _ge, source_base, destination_base, row_begin, row_end, _nc, _ca = _decode(task_index, True)
        for row in range(row_begin + tid, row_end, block_threads):
            wk = load_at(r_pair, source_base + row, fx.Int32, 1)
            source_token = wk // fx.Int32(fz_k)
            topk_slot = wk % fx.Int32(fz_k)
            weight = load_at(r_wts, wk, fx.Float32, 1)
            source_encoding = (fx.Int32(fz_rank * fz_mtpr) + source_token) | (topk_slot << fx.Int32(24))
            weight_bits = fx.Vector.from_elements([weight], fx.Float32).bitcast(fx.Int32)[0]
            store_at(weight_bits, wts_remote_rsrc, destination_base + row)
            store_at(source_encoding, srcmap_remote_rsrc, destination_base + row)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if warp == fx.Int32(0):
        # A tile may hold rows of any token of this rank: wait for every share of the destination.
        for share in range(lane, fx.Int32(token_shares), 64):
            comm_ops.wait_i32_until_equals(
                a_token_done + fx.Int64(share * fx.Int32(num_destinations) + destination) * fx.Int64(4),
                payload_epoch,
            )
        comm_ops.fence_system_acquire()
        remote_ready_rows = load_at(AddrBuffer(p_payload_ready_rows), destination, fx.Int64, 1)
        rows_per_tile = load_at(AddrBuffer(remote_ready_rows), fx.Int32(0), fx.Int32, 1)
        for task_index in range(task0 + lane * task_stride, task_limit, task_stride * fx.Int32(64)):
            local_expert, ge, _sb, destination_base, row_begin, row_end, num_chunks, chunk_active = _decode(
                task_index, False
            )
            if chunk_active:
                _publish_tile_range(
                    p_tile_ready,
                    p_tile_expected,
                    p_ready_queue,
                    p_ready_epoch,
                    p_ready_tail,
                    destination,
                    destination_base,
                    row_begin,
                    row_end,
                    rows_per_tile,
                    payload_epoch,
                )
                _finish_task(destination, local_expert, ge, num_chunks)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()


_BUFFER_OFFSET_ABI_BYTES = 1 << 31


def _split_source_key(t, max_tok):
    """(source rank, source token) of the source key rank * max_tok + token.

    A power-of-two max_tok splits it by shift and mask; any other capacity divides by a constant.
    """
    if const_expr((max_tok & (max_tok - 1)) == 0):
        return t >> fx.Int32(max_tok.bit_length() - 1), t & fx.Int32(max_tok - 1)
    source_rank = t // fx.Int32(max_tok)
    return source_rank, t - source_rank * fx.Int32(max_tok)


# fmt: off
def p2p_scatter_epilog(lds_acc_base, accm, n_block_idx, wave, lane, *, N_OUT, BM, BN, npes, topk,
    max_tok, recv_cap, comb_inp_nbytes, lds_packed_off, lds_weight_off,
    lds_peer_off, g2_bf16_lds=False, p2p_quant_type="none", NW=4, p2p_cache_mod=2):
# fmt: on
    """CShuffle one GEMM2 tile into weighted BF16 rows and scatter them to peers.

    ``NW`` is the Stage2 wave count: each wave owns ``BN // NW`` accumulator columns and
    scatters rows ``wave + row_iter * NW``.  ``p2p_cache_mod`` selects the peer store policy.
    """
    kMChunks = BM // 16
    numAccN = (BN // NW) // 16
    wave_n = BN // NW
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    lds_base_fptr = lds_typed_ptr(lds_acc_base, T.f32)
    lds_base_bf16 = (
        lds_typed_ptr(lds_acc_base, T.bf16, align=2)
        if const_expr(g2_bf16_lds)
        else None
    )

    quant_fp8 = p2p_quant_type == "fp8_blockwise_1x32"
    if p2p_quant_type not in ("none", "fp8_blockwise_1x32"):
        raise ValueError(f"unsupported p2p_quant_type={p2p_quant_type!r}")
    out_elem_bytes = 1 if quant_fp8 else 2
    token_nbytes = N_OUT + N_OUT // 32 if quant_fp8 else N_OUT * out_elem_bytes

    fx.barrier()

    for i in range_constexpr(kMChunks):
        row_base = fx.Int32(i * 16) + lane_div_16 * 4
        if const_expr(g2_bf16_lds):
            w_row = [
                fx.ptr_load(
                    lds_typed_ptr(
                        fx.Int32(lds_weight_off) + (row_base + v) * fx.Int32(4),
                        T.f32,
                        align=4,
                    )
                )
                for v in range_constexpr(4)
            ]
        for J in range_constexpr(numAccN):
            col = wave * fx.Int32(wave_n) + J * 16 + lane_mod_16
            vec = fx.Vector(accm[i][J])
            for v in range_constexpr(4):
                idx = (row_base + v) * BN + col
                if const_expr(g2_bf16_lds):
                    lds_base_bf16[idx] = fx.BFloat16(fx.Float32(vec[v]) * fx.Float32(w_row[v]))
                else:
                    lds_base_fptr[idx] = fx.Float32(vec[v])

    fx.barrier()

    for row_iter in range_constexpr(BM // NW):
        row = wave + fx.Int32(row_iter * NW)
        row_byte_off = row * fx.Int32(4)
        p = fx.ptr_load(
            lds_typed_ptr(fx.Int32(lds_packed_off) + row_byte_off, T.i32, align=4)
        )
        if const_expr(not g2_bf16_lds):
            weight = fx.ptr_load(
                lds_typed_ptr(fx.Int32(lds_weight_off) + row_byte_off, T.f32, align=4)
            )
        p = rocdl.readfirstlane(T.i32, p.ir_value())
        if const_expr(not g2_bf16_lds):
            weight = rocdl.readfirstlane(T.f32, weight.ir_value())
        t = p & fx.Int32(0x00FFFFFF)
        s = p >> fx.Int32(24)
        dest_pe, dest_lid = _split_source_key(t, max_tok)
        valid = (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
        dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
        peer_base = fx.ptr_load(
            lds_typed_ptr(
                fx.Int32(lds_peer_off) + dest_pe_safe * fx.Int32(8),
                T.i64,
                align=8,
            )
        )
        peer_base = rocdl.readfirstlane(T.i64, peer_base.ir_value())
        rsrc_dst = AddrBuffer(peer_base, comb_inp_nbytes)
        slot = dest_lid * fx.Int32(topk) + s
        row_base = slot * fx.Int32(token_nbytes)
        row_off = row_base + n_block_idx * fx.Int32(BN * out_elem_bytes)

        # Inactive lanes read safe LDS and issue a bounded OOB store.
        active = lane < fx.Int32(BN // 8)
        col = active.select(lane * fx.Int32(8), fx.Int32(0))
        idx0 = row * fx.Int32(BN) + col
        if const_expr(g2_bf16_lds):
            pk = fx.Vector(
                lds_vec_load(
                    lds_acc_base,
                    idx0 * fx.Int32(2),
                    fx.Vector.make_type(8, fx.BFloat16),
                    fx.BFloat16,
                    align=16,
                )
            )
        else:
            v8 = fx.Vector(
                lds_vec_load(
                    lds_acc_base,
                    idx0 * fx.Int32(4),
                    fx.Vector.make_type(8, fx.Float32),
                    fx.Float32,
                    align=16,
                )
            )
            weighted_v8 = fx.Vector.from_elements([v8[i] * weight for i in range_constexpr(8)], fx.Float32)
            if const_expr(not quant_fp8):
                pk = weighted_v8.to(fx.BFloat16)
        if const_expr(quant_fp8):
            vals = [fx.Float32(weighted_v8[i]) for i in range_constexpr(8)]
            local_max = fabs_f32(vals[0])
            for q in range_constexpr(1, 8):
                local_max = local_max.maximumf(fabs_f32(vals[q]))
            max_bits = local_max.bitcast(fx.Int32)
            for xor_lane in (1, 2):
                remote_bits = rocdl.ds_bpermute(
                    T.i32,
                    (lane ^ fx.Int32(xor_lane)) * fx.Int32(4),
                    max_bits,
                )
                remote_max = fx.Int32(remote_bits).bitcast(fx.Float32)
                local_max = local_max.maximumf(remote_max)
                max_bits = local_max.bitcast(fx.Int32)
            leader_lane = lane & fx.Int32(~3)
            is_scale_leader = (lane & fx.Int32(3)) == fx.Int32(0)
            leader_e8m0 = _fp8_scale_for_leader(is_scale_leader, local_max)
            e8m0 = fx.Int32(
                rocdl.ds_bpermute(
                    T.i32,
                    leader_lane * fx.Int32(4),
                    leader_e8m0,
                )
            )
            block_scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
            pk_ty = T.vec(2, T.i16)
            packed_lo = fx.Vector.filled(2, 0, fx.Int16).ir_value()
            packed_hi = fx.Vector.filled(2, 0, fx.Int16).ir_value()
            for pair in range_constexpr(4):
                if pair < 2:
                    packed_lo = rocdl.cvt_scalef32_pk_fp8_f32(
                        pk_ty,
                        packed_lo,
                        vals[pair * 2].ir_value(),
                        vals[pair * 2 + 1].ir_value(),
                        block_scale.ir_value(),
                        pair,
                    )
                else:
                    packed_hi = rocdl.cvt_scalef32_pk_fp8_f32(
                        pk_ty,
                        packed_hi,
                        vals[pair * 2].ir_value(),
                        vals[pair * 2 + 1].ir_value(),
                        block_scale.ir_value(),
                        pair - 2,
                    )
            payload = fx.Vector.from_elements(
                [
                    fx.Vector(packed_lo).bitcast(fx.Int32)[0],
                    fx.Vector(packed_hi).bitcast(fx.Int32)[0],
                ],
                fx.Int32,
            )
            scale_leader = active & ((lane & fx.Int32(3)) == fx.Int32(0))
            payload_off = (valid & active).select(
                row_off + col,
                fx.Int32(comb_inp_nbytes),
            )
            # Adjacent active lanes issue contiguous 8-byte stores without ds_bpermute gathers.
            store_at(payload.ir_value(), rsrc_dst, payload_off, p2p_cache_mod, offset_is_bytes=True)

            @flyc.jit
            def store_scale_if_leader():
                if scale_leader:
                    scale_off = valid.select(
                        row_base
                        + fx.Int32(N_OUT)
                        + n_block_idx * fx.Int32(BN // 32)
                        + lane // fx.Int32(4),
                        fx.Int32(comb_inp_nbytes),
                    )
                    store_at(e8m0.to(fx.Int8), rsrc_dst, scale_off, p2p_cache_mod, offset_is_bytes=True)

            store_scale_if_leader()
        else:
            off = (valid & active).select(
                row_off + col * fx.Int32(out_elem_bytes),
                fx.Int32(comb_inp_nbytes),
            )
            store_at(pk.ir_value(), rsrc_dst, off, p2p_cache_mod, offset_is_bytes=True)




_P2P_ROW_NBYTES = {"none": lambda n: n * 2, "fp8_blockwise_1x32": lambda n: n + n // 32}


def stage2_p2p_row_nbytes(model_dim, p2p_quant_type):
    """Receiver row stride for one (token, top-k slot) under the selected transport format."""
    if p2p_quant_type not in _P2P_ROW_NBYTES:
        raise ValueError(f"unsupported p2p_quant_type={p2p_quant_type!r}")
    return int(_P2P_ROW_NBYTES[p2p_quant_type](int(model_dim)))


# fmt: off
def derive_stage2_emit_constants(*, model_dim, topk, rank, npes, max_tok, experts, BM, BN, BK, NW=4,
    a_dtype="fp8", recv_cap=None, comb_inp_nbytes=None, g2_bf16_lds=False, p2p_quant_type="none",
    publish=False):
# fmt: on
    """Validate one Stage2 single-unit geometry and derive its LDS layout and transport sizes."""
    if NW not in (4, 8):
        raise ValueError(f"Stage2 wave count NW must be 4 or 8, got {NW}")
    if BN % NW != 0 or (BN // NW) % 16 != 0:
        raise ValueError(f"BN={BN} must split into NW={NW} waves of 16-column MFMA subblocks")
    if BM % NW != 0:
        raise ValueError(f"BM={BM} must be divisible by NW={NW} (A-load rows / scatter rows per wave)")
    if BN // 8 > 64:
        raise ValueError(f"BN={BN} exceeds one 64-lane scatter row (BN // 8 <= 64)")
    if p2p_quant_type not in _P2P_ROW_NBYTES:
        raise ValueError(f"unsupported p2p_quant_type={p2p_quant_type!r}")
    if p2p_quant_type == "fp8_blockwise_1x32" and g2_bf16_lds:
        raise ValueError("fp8_blockwise_1x32 requires f32 CShuffle input (g2_bf16_lds=False)")
    if (BN // NW) // 16 >= 2 and ((BN // NW) // 16) % 2 != 0:
        raise ValueError(f"per-wave subblock count must be even (BN={BN}, NW={NW})")
    is_f8 = a_dtype == "fp8"
    aStages = kStages + 1
    KH_TILE_A = BK // (1 if is_f8 else 2)
    compute_lds_bytes = _stage2_lds_bytes(BM, BN, BK, a_dtype, aStages, g2_bf16_lds)
    lds_packed_off = compute_lds_bytes
    lds_weight_off = lds_packed_off + BM * 4
    lds_peer_off = lds_weight_off + BM * 4
    lds_flag_off = lds_peer_off + npes * 8
    lds_bytes = lds_flag_off + (16 if publish else 0)
    _recv_cap = npes * max_tok if recv_cap is None else int(recv_cap)
    _row_nbytes = stage2_p2p_row_nbytes(model_dim, p2p_quant_type)
    _comb_inp_nbytes = max_tok * topk * _row_nbytes if comb_inp_nbytes is None else int(comb_inp_nbytes)
    if not 0 < _comb_inp_nbytes < _BUFFER_OFFSET_ABI_BYTES:
        raise ValueError("MegaMoE v2 stage2 P2P buffer exceeds the 32-bit buffer-resource ABI")
    return {
        "is_f8": is_f8, "aStages": aStages, "KH_TILE_A": KH_TILE_A,
        "compute_lds_bytes": compute_lds_bytes, "lds_packed_off": lds_packed_off,
        "lds_weight_off": lds_weight_off, "lds_peer_off": lds_peer_off, "lds_flag_off": lds_flag_off,
        "lds_bytes": lds_bytes, "recv_cap": _recv_cap, "comb_inp_nbytes": _comb_inp_nbytes,
        "row_nbytes": _row_nbytes, "max_tok": int(max_tok),
        "expert_offset": rank * experts, "N_OUT": model_dim, "NW": NW,
    }


# fmt: off
def make_stage2_body_emitter(*, model_dim, topk, rank, npes, max_tok, experts, BM, BN, BK, NW=4, SBM=None,
    a_dtype="fp8", use_nt=True, INTER_MAX=8192, has_pad=False, g2_bhoist=True, g2_ascale_pf=True,
    recv_cap=None, comb_inp_nbytes=None, g2_bf16_lds=False, p2p_quant_type="none", p2p_cache_mod=2,
    publish=False):
# fmt: on
    """Build the single-unit (m_block, n_block) GEMM2 + weighted P2P scatter body.

    The same emitter serves the standalone Stage2 kernel (``publish=False``: no readiness
    side effects) and the persistent kernel (``publish=True``: m-block close + one remote
    token arrival per valid routed row).  Returns ``(_emit_stage2_body, consts)``.
    The caller provides the LDS base (``SharedAllocator().allocate(...).peek()``) sized
    by ``consts["lds_bytes"]`` and must separate consecutive units with a block barrier.
    """
    SBM = BM if SBM is None else int(SBM)
    c = derive_stage2_emit_constants(model_dim=model_dim, topk=topk, rank=rank, npes=npes,
        max_tok=max_tok, experts=experts, BM=BM, BN=BN, BK=BK, NW=NW, a_dtype=a_dtype,
        recv_cap=recv_cap, comb_inp_nbytes=comb_inp_nbytes, g2_bf16_lds=g2_bf16_lds,
        p2p_quant_type=p2p_quant_type, publish=publish)
    is_f8, aStages, KH_TILE_A = c["is_f8"], c["aStages"], c["KH_TILE_A"]
    lds_packed_off, lds_weight_off = c["lds_packed_off"], c["lds_weight_off"]
    lds_peer_off, lds_flag_off = c["lds_peer_off"], c["lds_flag_off"]
    _recv_cap, _comb_inp_nbytes = c["recv_cap"], c["comb_inp_nbytes"]
    _max_tok = c["max_tok"]
    _expert_offset, N_OUT = c["expert_offset"], c["N_OUT"]
    p2p_cache_mod = int(p2p_cache_mod)

    @flyc.jit
    def _publish_tok_ready(tx_i32, m_block_idx, num_n_blocks, addr_close_ctr, addr_p2p_tok_ready):
        # The peer payload/scale stores are cache-19 write-through (system coherent), so each
        # wave only has to drain them and order them at workgroup scope before the barrier; an
        # agent-scope release here would write back the whole L2 once per (m, n) unit.
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        comm_ops.fence_release(fx.rocdl.SyncScope.WorkgroupOneAs)
        fx.barrier()
        close_addr = addr_close_ctr + fx.Int64(m_block_idx) * fx.Int64(4)
        if tx_i32 == fx.Int32(0):
            prev = fx.Int32(comm_ops.atomic_add_agent(close_addr, fx.Int32(1)))
            if prev == num_n_blocks - fx.Int32(1):
                # The closer self-clears so the close arena is reusable by the next launch.
                comm_ops.atomic_add_agent(close_addr, fx.Int32(0) - num_n_blocks)
            fx.ptr_store(prev, lds_typed_ptr(fx.Int32(lds_flag_off), T.i32, align=4))
        fx.barrier()
        prev_b = fx.ptr_load(lds_typed_ptr(fx.Int32(lds_flag_off), T.i32, align=4))
        if prev_b == num_n_blocks - fx.Int32(1):  # noqa: SIM102 - preserve DSL staging
            if tx_i32 < fx.Int32(BM):
                # The closer reads only its own LDS route rows; the close RMW already ordered it
                # after every n-block's drained stores, so no L2 invalidate is needed here.
                p = fx.ptr_load(
                    lds_typed_ptr(fx.Int32(lds_packed_off) + tx_i32 * fx.Int32(4), T.i32, align=4)
                )
                t = p & fx.Int32(0x00FFFFFF)
                s = p >> fx.Int32(24)
                dest_pe, dest_lid = _split_source_key(t, _max_tok)
                valid = (t < fx.Int32(_recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
                if valid:
                    r_tbl = AddrBuffer(addr_p2p_tok_ready)
                    peer_ready = load_at(r_tbl, dest_pe, fx.Int64, 1)
                    comm_ops.atomic_add_system(
                        peer_ready + fx.Int64(dest_lid) * fx.Int64(4), fx.Int32(1)
                    )

    # fmt: off
    @flyc.jit
    def _emit_stage2_body(lds_base_i32, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_stids,
        arg_sweights, arg_trb, arg_p2p_comb_inp, i32_max_m_blocks, i32_inter, i32_hidden, i32_kpad,
        i32_npad, unit_bx, m_block_idx, tx_i32, lane, wave, addr_close_ctr, addr_p2p_tok_ready):
    # fmt: on
        k_bytes = fx.Int32(i32_inter) // fx.Int32(1 if is_f8 else 2)
        m_row = m_block_idx * fx.Int32(BM)
        # A preload first so its DMA overlaps the route/peer staging below.
        for slot in range_constexpr(kStages):
            issue_a_load_lds_dt(arg_aq, lds_base_i32, slot, slot, m_row, wave, lane,
                is_f8, KH_TILE_A, k_bytes, BM=BM, NW=NW)
        rocdl.sched_barrier(0)
        # Unit-local descriptors: routing metadata, weights and the peer-base table.
        trb_rsrc = AddrBuffer(arg_trb)
        r_stids = AddrBuffer(arg_stids)
        r_sweights = AddrBuffer(arg_sweights)
        r_p2p_tbl = AddrBuffer(arg_p2p_comb_inp)
        if tx_i32 < fx.Int32(npes):
            peer_base = load_at(r_p2p_tbl, tx_i32, fx.Int64, 1)
            fx.ptr_store(
                peer_base,
                lds_typed_ptr(fx.Int32(lds_peer_off) + tx_i32 * fx.Int32(8), T.i64, align=8),
            )
        # Map each Stage2 BM sub-tile to its Stage1 SBM metadata row.
        sort_block_idx = m_row // fx.Int32(SBM)
        row_in_sort_block = m_row - sort_block_idx * fx.Int32(SBM)
        srcmap_row_base = (
            load_at(trb_rsrc, sort_block_idx, fx.Int32, 1)
            + row_in_sort_block
        )
        if tx_i32 < fx.Int32(BM):
            sorted_pos = srcmap_row_base + tx_i32
            packed = load_at(r_stids, sorted_pos, fx.Int32, 1)
            weight = load_at(r_sweights, sorted_pos, fx.Float32, 1)
            fx.ptr_store(
                packed,
                lds_typed_ptr(fx.Int32(lds_packed_off) + tx_i32 * fx.Int32(4), T.i32, align=4),
            )
            fx.ptr_store(
                weight,
                lds_typed_ptr(fx.Int32(lds_weight_off) + tx_i32 * fx.Int32(4), T.f32, align=4),
            )
        # fmt: off
        accm_vecs, _m_row, n_block_idx, _n_out_rt = gemm2_compute_v2(lds_base_i32, arg_ascale, arg_bq,
            arg_bscale, arg_eids, arg_aq, i32_max_m_blocks, unit_bx, lane, wave, i32_inter, i32_hidden,
            i32_kpad, i32_npad, BM=BM, BN=BN, BK=BK, use_nt=use_nt, INTER_MAX=INTER_MAX, aStages=aStages,
            a_dtype=a_dtype, has_pad=has_pad, SBM=SBM, g2_bhoist=g2_bhoist, g2_ascale_pf=g2_ascale_pf,
            expert_offset=_expert_offset, NW=NW, early_b_load=True)
        p2p_scatter_epilog(lds_base_i32, accm_vecs, n_block_idx, wave, lane, N_OUT=N_OUT,
            BM=BM, BN=BN, npes=npes, topk=topk,
            max_tok=_max_tok, recv_cap=_recv_cap,
            comb_inp_nbytes=_comb_inp_nbytes, lds_packed_off=lds_packed_off,
            lds_weight_off=lds_weight_off, lds_peer_off=lds_peer_off, g2_bf16_lds=g2_bf16_lds,
            p2p_quant_type=p2p_quant_type, NW=NW, p2p_cache_mod=p2p_cache_mod)
        # fmt: on
        if const_expr(publish):
            num_n_blocks = fx.Int32(i32_hidden) // fx.Int32(BN)
            _publish_tok_ready(tx_i32, m_block_idx, num_n_blocks, addr_close_ctr, addr_p2p_tok_ready)

    return _emit_stage2_body, c



_SC0_CACHE = 1


# Chunks of 3 n-major GEMM2 units keep consecutive m-blocks of one n-block together for W2 reuse while short
# enough to narrow the per-CTA drain tail; the kernel takes them only when the received rows warrant it.
LARGE_M_G2_CHUNK = 3


def large_m_kernel_specs(
    config, *, model_dim, inter_dim, topk, rank, npes, mtpr, experts_per_rank, num_valid_max, a_dtype="fp8"
):
    """The fused Stage2 and Combine specs of the large-input kernel (part of its compile key).

    a_dtype is the GEMM2 A (GEMM1 output) format: "fp8" for a8w4, "fp4" for a4w4.
    """
    if a_dtype not in ("fp8", "fp4"):
        raise ValueError(f"a_dtype must be 'fp8' or 'fp4', got {a_dtype!r}")
    s1, stage2 = config.stage1, config.stage2
    nw = int(s1.num_waves)
    if nw not in (4, 8):
        raise ValueError(f"fused path needs 4 or 8 Stage1 waves, got {nw}")
    s2_bm = int(stage2.block_m)
    s2_bn = int(stage2.block_n) * (nw // 4)
    if model_dim % s2_bn:
        raise ValueError(f"model_dim={model_dim} is not divisible by fused Stage2 BN={s2_bn}")
    p2p_quant = config.p2p_quant
    assert p2p_quant == "fp8_blockwise_1x32", p2p_quant
    g2_bhoist, g2_ascale_pf, _sp, _gn, _m01, _bf = _resolve_g2_knobs(
        stage2.b_hoist, stage2.ascale_prefetch, stage2.spatial_partition, False, False
    )
    # The P2P rows are FP8 with one E8M0 scale per 32 values.
    row_nbytes = model_dim + model_dim // 32
    # fmt: off
    s2_spec = (
        ("model_dim", model_dim), ("topk", topk), ("rank", rank), ("npes", npes), ("max_tok", mtpr),
        ("experts", experts_per_rank), ("BM", s2_bm), ("BN", s2_bn), ("BK", int(stage2.block_k)), ("NW", nw),
        ("SBM", int(s1.sort_block_m)), ("a_dtype", a_dtype), ("use_nt", bool(stage2.use_nt)),
        ("INTER_MAX", inter_dim), ("has_pad", False), ("g2_bhoist", bool(g2_bhoist)),
        ("g2_ascale_pf", bool(g2_ascale_pf)), ("recv_cap", npes * mtpr),
        ("comb_inp_nbytes", mtpr * topk * row_nbytes), ("g2_bf16_lds", False),
        ("p2p_quant_type", p2p_quant), ("p2p_cache_mod", 19),
        ("max_g2_m_blocks", (num_valid_max + s2_bm - 1) // s2_bm), ("inter_dim", inter_dim),
    )
    c_spec = (
        ("blockwise", True), ("topk", topk), ("model_dim", model_dim), ("npes", npes), ("max_tok", mtpr),
        ("combine_token_bytes", 2 * model_dim),
    )
    # fmt: on
    return s2_spec, c_spec


def _torch_stream(stream):
    """The torch stream for ``stream`` (None, a torch stream, an fx.Stream or a raw handle)."""
    if stream is None:
        return torch.cuda.current_stream()
    if isinstance(stream, fx.Stream):
        stream = 0 if stream.value is None else stream.value
    if isinstance(stream, int):
        # ExternalStream(0) would take a new pool stream instead of the null stream the kernel runs on.
        return torch.cuda.default_stream() if stream == 0 else torch.cuda.ExternalStream(stream)
    return stream


def _wave_uniform_i64(addr):
    # Hoist a wave-uniform 64-bit address into SGPRs so buffer resources avoid a waterfall.
    v = fx.Uint64(addr)
    lo = fx.rocdl.readfirstlane(T.i32, fx.Uint32(v))
    hi = fx.rocdl.readfirstlane(T.i32, fx.Uint32(v >> 32))
    return (fx.Uint64(hi) << 32) | fx.Uint64(lo)


# fmt: off
@functools.cache
def compile_mega_moe_stage1(
    *, model_dim: int, inter_dim: int, rank: int, experts_per_rank: int, fuse_npes: int, fuse_topk: int,
    fuse_cap: int, fuse_mtpr: int, fuse_scale_dim: int, fused_stage2: tuple, fused_combine: tuple,
    sort_block_m: int = 32,
    tile_n: int = 256, tile_k: int = 256, num_waves: int = 4, grid_mult: int = 8,
    pipe_weights: bool = True, mfma_amajor: bool = False, swizzle_a: bool = True,
    async_a_copy: bool = False, use_tile_resource: bool = True,
    waves_per_eu_hint: int = 2, num_cu: int = 256, num_dispatch_cu: int = 32, b_nt: int = -1,
    work_shards: int = 4, payload_chunk_rows: int = 384, swiglu_limit: float = 0.0, fused_g2_chunk: int = 1,
    act: str = "silu", situ_beta: float = 1.0, situ_linear_beta: float = 1.0, dest_payload: bool = False,
    a_dtype: str = "fp8",
):
    # fused_stage2 / fused_combine are hashable (key, value) specs and part of the compile key.
    # a_dtype "fp4" (a4w4): MXFP4 dispatch payload, FP4 x FP4 GEMM1, MXFP4 GEMM1 output, FP4 x FP4 GEMM2.
    if a_dtype not in ("fp8", "fp4"):
        raise ValueError(f"a_dtype must be 'fp8' or 'fp4', got {a_dtype!r}")
    IS_FP4 = a_dtype == "fp4"
    A_PACK = 2 if IS_FP4 else 1
    arch = get_gfx_runtime()
    if arch != "gfx950":
        raise RuntimeError(f"MegaMoE stage1 requires gfx950, got {arch}")
    NUM_WAVES = int(num_waves)
    assert NUM_WAVES > 1, "planner needs one communication wave and at least one grouping wave"
    assert 1 <= waves_per_eu_hint <= 4
    assert tile_n % NUM_WAVES == 0
    n_per_wave = tile_n // NUM_WAVES
    assert (2 * inter_dim) % tile_n == 0, "2*inter_dim must tile evenly by tile_n"
    N_TILES = (2 * inter_dim) // tile_n
    GRID_MULT_VALUES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    assert grid_mult in GRID_MULT_VALUES, "grid_mult out of range"
    grid_epoch_slot = GRID_MULT_VALUES.index(grid_mult)
    dispatch_blocks = int(num_dispatch_cu)
    payload_chunk_rows = int(payload_chunk_rows)
    assert 0 < dispatch_blocks < num_cu, "num_dispatch_cu must be in [1, num_cu)"
    assert dispatch_blocks % fuse_npes == 0, "num_dispatch_cu must be divisible by fuse_npes"
    assert payload_chunk_rows > 0 and payload_chunk_rows % sort_block_m == 0
    planner_blocks = 1
    # Keep the fused grid on an exact CU multiple instead of appending control/producer CTAs as a tail.
    grid_x = num_cu * grid_mult - planner_blocks - dispatch_blocks
    assert grid_x > 0, "consumer grid must remain positive"
    launch_grid_x = planner_blocks + dispatch_blocks + grid_x
    assert launch_grid_x <= num_cu * 33 + 1
    M_REPEAT = sort_block_m // 16
    NUM_ACC_N = n_per_wave // 16
    assert NUM_ACC_N % 2 == 0 and M_REPEAT % 2 == 0

    TILE_K_BYTES = tile_k // 2
    assert TILE_K_BYTES % 128 == 0
    assert tile_k == 256, "MegaMoE v2 GEMM1 requires tile_k=256"
    A_K_STEP_BYTES = tile_k // A_PACK
    K_ITERS = model_dim // tile_k
    TOTAL_THREADS = NUM_WAVES * 64
    WORK_SHARDS = int(work_shards)
    assert WORK_SHARDS in (1, 2, 4, 8)

    a_lds_size = sort_block_m * A_K_STEP_BYTES
    a_lds_i32 = a_lds_size // 4
    cs_tile_n = tile_n // 2
    cs_size = sort_block_m * cs_tile_n
    lds_pool_bytes = max(2 * a_lds_size, cs_size * 4)
    n_scale_bytes = sort_block_m * (model_dim // 32)

    _s2 = dict(fused_stage2)
    S2_NW = int(_s2["NW"])
    if S2_NW != NUM_WAVES:
        raise ValueError(f"persistent Stage2 NW={S2_NW} must equal the Stage1 block wave count {NUM_WAVES}")
    S2_BM, S2_BN, S2_SBM = int(_s2["BM"]), int(_s2["BN"]), int(_s2["SBM"])
    if _s2["a_dtype"] != a_dtype:
        raise ValueError(f"fused Stage2 a_dtype={_s2['a_dtype']!r} must match Stage1 a_dtype={a_dtype!r}")
    if S2_SBM != sort_block_m or sort_block_m % S2_BM:
        raise ValueError(f"Stage2 BM={S2_BM}/SBM={S2_SBM} must tile Stage1 sort_block_m={sort_block_m}")
    MAX_G2_M_BLOCKS = int(_s2["max_g2_m_blocks"])
    G2_SHARDS = WORK_SHARDS
    # G1 completion entries occupy [0, MAX_G2_M_BLOCKS) of the arena; G2 claim heads follow,
    # one 64-byte line per shard, so the two domains never alias.
    G2_HEAD_BYTE_OFF = MAX_G2_M_BLOCKS * 4
    _emit_kw = {k: v for k, v in _s2.items() if k not in ("max_g2_m_blocks", "inter_dim")}
    _emit_stage2_body, _s2c = make_stage2_body_emitter(**_emit_kw, publish=True)
    S2_LDS_BYTES = _s2c["lds_bytes"]
    # Stage1 and Stage2 lifetimes never overlap inside a CTA: the pool is their max.
    lds_pool_bytes = max(lds_pool_bytes, S2_LDS_BYTES)
    G1_OUT_CACHE = 17
    # Every Stage2/Combine spec field is part of the JIT identity.
    S2_KEY = hashlib.sha1(repr((tuple(fused_stage2), fused_combine)).encode()).hexdigest()[:10]
    assert int(fused_g2_chunk) >= 1
    # G2 claim granularity: C1 claims one m-major unit; C>1 claims C contiguous units of the n-major
    # linearization (unit = n_block * total_m + m_block), so one CTA runs consecutive m-blocks on one
    # n-block (the W2 slab stays hot across the chunk).
    G2_CHUNK = int(fused_g2_chunk)
    # Rows on this rank / rows of its largest expert from which chunked GEMM2 claims are taken.
    G2_CHUNK_MIN_ROWS = 3072 * fuse_topk
    G2_CHUNK_MIN_EXPERT_ROWS = 2048
    G2_SKEWED_CHUNK = 8
    _c = dict(fused_combine)
    if not _c["blockwise"]:
        raise ValueError("the fused combine reads the FP8 blockwise transport")
    C_TOPK, C_MTPR = int(_c["topk"]), int(_c["max_tok"])
    C_OUT_BYTES = int(_c["combine_token_bytes"])
    if int(_c["model_dim"]) != model_dim or model_dim % 256:
        raise ValueError("fused Combine model_dim must match Stage1 and tile by 256")
    # One i32 (4 FP8 values) per lane step.
    C_N_I32 = model_dim // 4
    C_LOAD_CACHE = 19
    C_STORE_CACHE = 2
    # Reduce unroll: 4 i32 sub-steps per lane step when the row tiles by 256 i32.
    C_U = 4 if C_N_I32 % 256 == 0 else (2 if C_N_I32 % 128 == 0 else 1)
    C_MAIN_END = (C_N_I32 // (64 * C_U)) * (64 * C_U)

    fz_npes, fz_epr, fz_k = int(fuse_npes), int(experts_per_rank), int(fuse_topk)
    fz_cap, fz_mtpr, fz_rank = int(fuse_cap), int(fuse_mtpr), int(rank)
    if fz_npes * fz_mtpr > 1 << 24:
        raise ValueError("MegaMoE v2 source-token encoding exceeds 24 bits")
    if fz_k > 1 << 8:
        raise ValueError("MegaMoE v2 top-k slot encoding exceeds 8 bits")
    fz_tile_m = int(sort_block_m)
    assert fz_cap % fz_tile_m == 0, f"fuse_cap({fz_cap}) % tile_m({fz_tile_m}) != 0"
    fz_total_experts = fz_npes * fz_epr
    # Small batches stream B; large batches cache it across M tiles.
    b_cache_modifier = int(b_nt) if int(b_nt) >= 0 else (3 if fz_mtpr <= 512 else 0)
    # Dispatch payload row: model_dim FP8 bytes, or model_dim / 2 packed FP4 bytes.
    fz_nbytes = model_dim // A_PACK
    fz_n_i32 = fz_nbytes // 4
    fz_scale_bytes = int(fuse_scale_dim)
    fz_scale_n_i32 = (fz_scale_bytes + 3) // 4 if fz_scale_bytes > 0 else 0
    fz_enable_scales = fz_scale_bytes > 0
    fz_safe_end_i32 = (fz_n_i32 // 512) * 512
    _validate_dispatch_capacity(
        fz_mtpr, fz_npes, fz_epr, fz_k, fz_tile_m, fz_nbytes, inter_dim // A_PACK, use_tile_resource
    )
    DEST_PAYLOAD = bool(dest_payload)
    # Destination payload: one row per (source rank, source token) plus the zero sentinel row that
    # padding rows (source key npes * mtpr) read.
    SOURCE_ROWS = fz_npes * fz_mtpr + 1
    if DEST_PAYLOAD:
        if SOURCE_ROWS * fz_nbytes >= _BUFFER_OFFSET_ABI_BYTES:
            raise ValueError("MegaMoE v2 destination payload exceeds the 32-bit buffer-resource ABI")
        if fz_scale_bytes % 16:
            raise ValueError("MegaMoE v2 destination payload needs E8M0 rows of whole 16-byte groups")

    @fx.struct
    class SharedStorage:
        pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
        A_scale: fx.Array[fx.Int8, n_scale_bytes + 32, 16]

    swiglu_suffix = "" if swiglu_limit <= 0 else f"_sl{str(float(swiglu_limit)).replace('.', 'p')}"
    # Same scheme as the staged Stage1: the epilogue bakes act and its betas in.
    act_suffix = "" if act == "silu" else (
        f"_{act}"
        f"b{str(float(situ_beta)).replace('.', 'p')}"
        f"lb{str(float(situ_linear_beta)).replace('.', 'p')}"
    )
    kernel_name = (
        f"megamoe_large_stage1_t{sort_block_m}x{tile_n}x{tile_k}"
        f"_w{NUM_WAVES}_gm{grid_mult}"
        f"_dcu{dispatch_blocks}_pw{int(pipe_weights)}ma{int(mfma_amajor)}sw{int(swizzle_a)}"
        f"aa{int(async_a_copy)}"
        f"_tr{int(use_tile_resource)}wpe{waves_per_eu_hint}_bnt{b_cache_modifier}_ws{WORK_SHARDS}"
        f"_pc{payload_chunk_rows}"
        f"{swiglu_suffix}"
        f"{act_suffix}"
        f"_s2bm{S2_BM}bn{S2_BN}nw{S2_NW}c{G2_CHUNK}_{S2_KEY}_combu{C_U}"
        f"{'_dp' if DEST_PAYLOAD else ''}"
        f"{'_a4w4' if IS_FP4 else ''}"
    )

    def _g2_decode(unit, total_m):
        # Chunked (n-major) G2 unit -> (m_block, n_block).
        dn = unit // total_m
        return unit - dn * total_m, dn

    def _c_accum_step(c_ec, U, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid):
        vals = [[] for _ in range(U)]
        sc_raw = [[] for _ in range(U)]
        for c_k in range_constexpr(C_TOPK):
            for u in range_constexpr(U):
                kw = {"soffset_bytes": u * 256} if u > 0 else {}
                vals[u].append(
                    buffer_load(c_rsrcs[c_k], c_ec, vec_width=1, dtype=T.i32, cache_modifier=C_LOAD_CACHE, **kw)
                )
                # Only the leader lane of each 8-lane group reads the scale byte (masked load);
                # the value is broadcast to the group after every VMEM load is issued.
                sc_b = buffer_load(c_srsrcs[c_k], (c_ec + fx.Int32(u * 64)) // fx.Int32(8), vec_width=1,
                    dtype=T.i8, mask=(c_lane & fx.Int32(7)) == fx.Int32(0), cache_modifier=C_LOAD_CACHE)
                sc_raw[u].append(fx.Uint8(sc_b).to(fx.Uint32).bitcast(fx.Int32))
        for u in range_constexpr(U):
            c_acc = Vec.filled(4, 0.0, fx.Float32)
            for c_k in range_constexpr(C_TOPK):
                sc_b = fx.Int32(ds_bpermute(T.i32, (c_lane & fx.Int32(~7)) * fx.Int32(4), sc_raw[u][c_k]))
                # An invalid (-1) slot's row is never written this launch: zero its values and scale.
                sc_b = c_valid[c_k].select(sc_b, fx.Int32(0))
                c_word = c_valid[c_k].select(fx.Int32(vals[u][c_k]), fx.Int32(0))
                c_sc = (sc_b << fx.Int32(23)).bitcast(fx.Float32)
                c_lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=c_word, word_sel=False)
                c_hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=c_word, word_sel=True)
                c_acc = c_acc + c_lo.shuffle(c_hi, [0, 1, 2, 3]) * c_sc
            skw = {"soffset_bytes": u * 512} if u > 0 else {}
            buffer_store(c_acc.to(fx.BFloat16).bitcast(fx.Int32), c_out_rsrc, c_ec * fx.Int32(2),
                cache_modifier=C_STORE_CACHE, **skw)
    @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
    def kernel(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
        sorted_token_ids: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, out_scale: fx.Tensor,
        tokens: fx.Int32, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
        addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_in_sc: fx.Int64, addr_parity: fx.Int64,
        addr_expected: fx.Int64, addr_mtile_ctr: fx.Int64,
        s2_aq: fx.Int64, s2_ascale: fx.Int64, s2_bq: fx.Int64, s2_bscale: fx.Int64, s2_eids: fx.Int64,
        s2_cumsum: fx.Int64, s2_max_expert_tiles: fx.Int64, s2_stids: fx.Int64, s2_sweights: fx.Int64,
        s2_trb: fx.Int64, s2_p2p_comb_inp: fx.Int64, s2_close_ctr: fx.Int64, s2_p2p_tok_ready: fx.Int64,
        c_comb_inp: fx.Int64, c_comb_out: fx.Int64, c_tok_ready: fx.Int64, c_comb_ctr: fx.Int64,
        c_wait_stats: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_buf = lds.pool
        a_scale_lds = lds.A_scale
        c_tile = _LdsF32View(fx.recast_iter(fx.Float32, lds.pool.ptr))
        disp_rsrc = _make_buffer_from_addr(addr_disp, fx.Int64)
        parity_rsrc = _make_buffer_from_addr(addr_parity, fx.Int32)
        expected_rsrc = _make_buffer_from_addr(addr_expected, fx.Int32)

        def _disp_ptr(slot):
            return _buffer_load(disp_rsrc, fx.Int32(int(slot)), fx.Int64)

        a_entry_count = _disp_ptr(DispatchSlot.ENTRY_COUNT)
        a_epoch_gate = _disp_ptr(DispatchSlot.EPOCH_GATE)
        a_work_head = _disp_ptr(DispatchSlot.WORK_HEAD)
        a_work_tail = _disp_ptr(DispatchSlot.WORK_TAIL)
        a_group_done = _disp_ptr(DispatchSlot.GROUP_DONE)
        a_payload_blocks_per_destination = _disp_ptr(DispatchSlot.PAYLOAD_BLOCKS_PER_DESTINATION)
        a_payload_chunks_per_destination = _disp_ptr(DispatchSlot.PAYLOAD_CHUNKS_PER_DESTINATION)
        a_launch_ready = _disp_ptr(DispatchSlot.LAUNCH_READY)
        p_launch_ready = _disp_ptr(DispatchSlot.P2P_LAUNCH_READY)
        a_payload_ready_rows = _disp_ptr(DispatchSlot.PAYLOAD_READY_ROWS)

        ticket_scratch = fx.recast_iter(fx.Int64, a_buf.ptr)
        ticket_view = fx.make_view(ticket_scratch, fx.make_layout(1, 1))
        if tid == fx.Int32(0):
            ticket64 = fx.Int64(
                comm_ops.atomic_add_agent(a_entry_count + fx.Int64(grid_epoch_slot * 8), fx.Int64(1))
            )
            fx.ptr_store(Vec.from_elements([ticket64], fx.Int64), ticket_scratch)
        fx.barrier()
        ticket64 = Vec(ticket_view.load())[0]
        generation = ticket64 // fx.Int64(launch_grid_x)
        ticket = fx.Int32(ticket64 - generation * fx.Int64(launch_grid_x))
        gate_addr = a_epoch_gate + fx.Int64(grid_epoch_slot * 4)
        gate_epoch = fx.Int32(generation + fx.Int64(1))
        owner = ticket == fx.Int32(0)
        producer = (ticket > fx.Int32(0)) & (ticket <= fx.Int32(dispatch_blocks))
        producer_slot = ticket - fx.Int32(1)

        if owner:
            next_parity_lane = fx.Int32(0)
            launch_epoch_lane = fx.Int32(0)
            if tid == fx.Int32(0):
                old_parity = _buffer_load(parity_rsrc, fx.Int32(0), fx.Int32)
                next_parity_lane = old_parity ^ fx.Int32(1)
                previous_expected = _buffer_load(expected_rsrc, next_parity_lane, fx.Int32)
                next_expected = previous_expected + fx.Int32(fz_npes)
                _buffer_store(expected_rsrc, next_parity_lane, next_expected, fx.Int32)
                launch_epoch_lane = (
                    (next_expected // fx.Int32(fz_npes)) * fx.Int32(2) - next_parity_lane
                )
            next_parity = fx.Int32(fx.rocdl.readfirstlane(T.i32, next_parity_lane))
            launch_epoch = fx.Int32(fx.rocdl.readfirstlane(T.i32, launch_epoch_lane))
            if tid == fx.Int32(0):
                comm_ops.store_i32_system(a_payload_ready_rows, fx.Int32(0), fx.Int32(fz_tile_m))
                comm_ops.fence_system_release()
            fx.barrier()
            if tid < fx.Int32(fz_npes):
                peer = (tid + fx.Int32(fz_rank)) % fx.Int32(fz_npes)
                comm_ops.fence_system_release()
                launch_ready_table = _make_buffer_from_addr(p_launch_ready, fx.Int64)
                remote_launch_ready = _buffer_load(launch_ready_table, peer, fx.Int64)
                comm_ops.store_i32_system(remote_launch_ready, fx.Int32(fz_rank), launch_epoch)
                # Equality, not >=, so the 32-bit epoch may wrap: no peer can be a launch of this slot
                # ahead, since finishing this one needs this rank's dispatch.
                comm_ops.wait_i32_until_equals(
                    a_launch_ready + fx.Int64(peer) * fx.Int64(4), launch_epoch
                )
                comm_ops.fence_system_acquire()
            if tid == fx.Int32(0):
                work_head_rsrc = _make_buffer_from_addr(a_work_head, fx.Int32)
                for shard in range_constexpr(8):
                    _buffer_store(work_head_rsrc, fx.Int32(shard * 16), fx.Int32(0), fx.Int32)
                _buffer_store(_make_buffer_from_addr(a_work_tail, fx.Int32), fx.Int32(0), fx.Int32(0), fx.Int32)
                _buffer_store(_make_buffer_from_addr(a_group_done, fx.Int32), fx.Int32(0), fx.Int32(0), fx.Int32)
            # Rank-local G1 completion entries and G2 claim heads restart every launch; they are
            # cleared before the gate so no CTA of this launch can observe stale values.
            ctr_rsrc = _make_buffer_from_addr(addr_mtile_ctr, fx.Int32)
            if tid == fx.Int32(0):
                for shard in range_constexpr(G2_SHARDS):
                    _buffer_store(ctr_rsrc, fx.Int32(G2_HEAD_BYTE_OFF // 4 + shard * 16), fx.Int32(0), fx.Int32)
            for _ci in range_constexpr((MAX_G2_M_BLOCKS + TOTAL_THREADS - 1) // TOTAL_THREADS):
                clr = tid + fx.Int32(_ci * TOTAL_THREADS)
                if clr < fx.Int32(MAX_G2_M_BLOCKS):
                    _buffer_store(ctr_rsrc, clr, fx.Int32(0), fx.Int32)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            # Combine generation lifecycle: bump the layer-local generation,
            # rewind its claim head, and clear the local G2-finished CTA count.
            comb_ctr_rsrc = _make_buffer_from_addr(c_comb_ctr, fx.Int32)
            c_gen_prev = _buffer_load(comb_ctr_rsrc, fx.Int32(1), fx.Int32, cache_modifier=_SC0_CACHE)
            fx.barrier()
            c_gen_new = c_gen_prev + fx.Int32(1)
            if tid == fx.Int32(0):
                _buffer_store(comb_ctr_rsrc, fx.Int32(1), c_gen_new, fx.Int32)
                _buffer_store(comb_ctr_rsrc, fx.Int32(0), fx.Int32(0), fx.Int32)
                _buffer_store(comb_ctr_rsrc, fx.Int32(2), fx.Int32(0), fx.Int32)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            comm_ops.fence_system_release()
            fx.barrier()
            if tid == fx.Int32(0):
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                comm_ops.fence_agent_release()
                _buffer_store(parity_rsrc, fx.Int32(0), next_parity, fx.Int32)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                comm_ops.fence_agent_release()
                comm_ops.store_i32_system(gate_addr, fx.Int32(0), gate_epoch)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
        else:
            if tid == fx.Int32(0):
                comm_ops.wait_i32_until_equals(gate_addr, gate_epoch)
                comm_ops.fence_agent_acquire()
            fx.barrier()

        payload_parity = _buffer_load(parity_rsrc, fx.Int32(0), fx.Int32, cache_modifier=_SC0_CACHE)
        payload_expected = _buffer_load(expected_rsrc, payload_parity, fx.Int32, cache_modifier=_SC0_CACHE)

        if owner:
            emit_dispatch_plan(
                num_waves=NUM_WAVES, fz_npes=fz_npes, fz_epr=fz_epr, fz_mtpr=fz_mtpr, fz_rank=fz_rank,
                fz_tile_m=fz_tile_m, fz_total_experts=fz_total_experts, addr_disp=addr_disp, parity=payload_parity,
                expected=payload_expected, dispatch_blocks=dispatch_blocks, payload_chunk_rows=payload_chunk_rows,
                lds_plan_base=fx.Int32(fx.ptrtoint(lds.pool.ptr)),
            )

        if producer:
            emit_dispatch_group(
                num_waves=NUM_WAVES, fz_k=fz_k, fz_total_experts=fz_total_experts, addr_disp=addr_disp,
                i32_cur_tok=i32_cur_tok, addr_in_idx=addr_in_idx, dispatch_blocks=dispatch_blocks,
                producer_slot=producer_slot, parity=payload_parity, expected=payload_expected,
                dest_payload=DEST_PAYLOAD, fz_npes=fz_npes, fz_epr=fz_epr, fz_mtpr=fz_mtpr, fz_rank=fz_rank,
                fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32, fz_safe_end_i32=fz_safe_end_i32,
                fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales, addr_in_tok=addr_in_tok,
                addr_in_sc=addr_in_sc,
            )
            producers_per_destination = fx.Int32(dispatch_blocks // fz_npes)
            chunks_per_destination = fx.Int32((fz_mtpr + payload_chunk_rows - 1) // payload_chunk_rows)
            payload_active = fx.Int32(0) == fx.Int32(0)
            if const_expr(dispatch_blocks > 32):
                producer_destination = producer_slot % fx.Int32(fz_npes)
                producer_round = producer_slot // fx.Int32(fz_npes)
                producers_per_destination = _buffer_load(
                    _make_buffer_from_addr(a_payload_blocks_per_destination, fx.Int32),
                    producer_destination, fx.Int32,
                )
                chunks_per_destination = _buffer_load(
                    _make_buffer_from_addr(a_payload_chunks_per_destination, fx.Int32),
                    producer_destination, fx.Int32,
                )
                payload_active = producer_round < producers_per_destination
            # Destination payload: tokens went out in emit_dispatch_group; only route headers remain.
            if const_expr(DEST_PAYLOAD):
                if payload_active:
                    emit_dispatch_headers(
                        num_waves=NUM_WAVES, fz_epr=fz_epr, fz_k=fz_k, fz_mtpr=fz_mtpr, fz_rank=fz_rank,
                        fz_total_experts=fz_total_experts, addr_disp=addr_disp, addr_in_wts=addr_in_wts,
                        dispatch_blocks=dispatch_blocks, producer_slot=producer_slot, parity=payload_parity,
                        expected=payload_expected, producers_per_destination=producers_per_destination,
                        chunks_per_destination=chunks_per_destination, payload_chunk_rows=payload_chunk_rows,
                    )
            else:
                if payload_active:
                    emit_dispatch_payload(
                        num_waves=NUM_WAVES, fz_epr=fz_epr, fz_k=fz_k, fz_mtpr=fz_mtpr, fz_rank=fz_rank,
                        fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                        fz_safe_end_i32=fz_safe_end_i32, fz_scale_n_i32=fz_scale_n_i32,
                        fz_enable_scales=fz_enable_scales, addr_disp=addr_disp, addr_in_tok=addr_in_tok,
                        addr_in_wts=addr_in_wts, addr_in_sc=addr_in_sc, dispatch_blocks=dispatch_blocks,
                        producer_slot=producer_slot, parity=payload_parity, expected=payload_expected,
                        producers_per_destination=producers_per_destination, payload_chunk_rows=payload_chunk_rows,
                        chunks_per_destination=chunks_per_destination,
                    )
        addr_tile_ready = _disp_ptr(DispatchSlot.TILE_READY)
        addr_tile_expected = _disp_ptr(DispatchSlot.TILE_EXPECTED)
        wave_id = fx.thread_idx.x // 64

        w_rsrc = _make_buffer(w, fx.Int32, 4)
        sx_rsrc = _make_buffer(scale_x, fx.Int32, 4)
        sw_rsrc = _make_buffer(scale_w, fx.Int32)
        trb_rsrc = _make_buffer(sorted_token_ids, fx.Int32)
        expert_rsrc = _make_buffer(expert_ids, fx.Int32)
        nv_rsrc = _make_buffer(num_valid_ids, fx.Int32)
        scale_cols = (inter_dim // 32 + 7) // 8 * 8
        os_nbytes = tokens * fx.Int32(scale_cols) + fx.Int32(8192)
        if const_expr(use_tile_resource):
            out_rsrc = None
        else:
            out_nbytes = tokens * fx.Int32(inter_dim // A_PACK)
            out_rsrc = _make_buffer(out, fx.Int8 if IS_FP4 else fx.Int16, max_size=False,
                num_records_bytes=out_nbytes)
        os_rsrc = _make_buffer(out_scale, fx.Int8, max_size=False, num_records_bytes=os_nbytes)

        _, _do_scheduled_tile = build_fused_gemm1(
            x_tensor=x, w_rsrc=w_rsrc,
            sw_rsrc=sw_rsrc, sx_rsrc=sx_rsrc, out_rsrc=out_rsrc, os_rsrc=os_rsrc,
            trb_rsrc=trb_rsrc, expert_rsrc=expert_rsrc, out_tensor=out,
            a_buf=a_buf, a_scale_lds=a_scale_lds, c_tile=c_tile,
            model_dim=model_dim, inter_dim=inter_dim, sort_block_m=sort_block_m,
            tile_n=tile_n, num_waves=NUM_WAVES, n_per_wave=n_per_wave, wave_id=wave_id,
            m_repeat=M_REPEAT, num_acc_n=NUM_ACC_N, a_k_step_bytes=A_K_STEP_BYTES,
            total_threads=TOTAL_THREADS, k_iters=K_ITERS, a_lds_i32=a_lds_i32,
            n_tiles=N_TILES, expert_offset=fz_rank * fz_epr, b_cache_modifier=b_cache_modifier,
            swizzle_a=swizzle_a, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor,
            async_a_copy=async_a_copy, use_tile_resource=use_tile_resource,
            swiglu_limit=swiglu_limit, out_cache_modifier=G1_OUT_CACHE,
            act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
            # Destination payload: A row r of a tile is payload row srcmap[r] & 0xFFFFFF.
            row_map_rsrc=_make_buffer_from_addr(_disp_ptr(DispatchSlot.SRCMAP), fx.Int32) if DEST_PAYLOAD else None,
            source_rows=SOURCE_ROWS, a_dtype=a_dtype, out_dtype=a_dtype,
        )

        if tid == fx.Int32(0):
            local_plan_ready = _buffer_load(disp_rsrc, fx.Int32(int(DispatchSlot.PLAN_READY)), fx.Int64)
            ready_index = payload_parity * fx.Int32(fz_npes) + fx.Int32(fz_rank)
            comm_ops.wait_i32_until_equals(
                local_plan_ready + fx.Int64(ready_index) * fx.Int64(4), payload_expected)
            comm_ops.fence_agent_acquire()
        fx.barrier()

        num_valid = _buffer_load(nv_rsrc, fx.Int32(0), fx.Int32)
        num_m_tiles = ceildiv(num_valid, fx.Int32(sort_block_m))
        total_work = num_m_tiles * fx.Int32(N_TILES)

        def _wait_tile_payload(flat):
            tile_index = flat // fx.Int32(N_TILES)
            expected_tiles = _buffer_load(
                _make_buffer_from_addr(addr_tile_expected, fx.Int32), tile_index, fx.Int32
            )
            comm_ops.wait_i32_until_equals(
                addr_tile_ready + fx.Int64(tile_index) * fx.Int64(4), expected_tiles
            )

        # Control CTAs join the work pool after dispatch.
        consumer_active = fx.Int32(1) == fx.Int32(1)
        work_shard = ticket & fx.Int32(WORK_SHARDS - 1)
        # Thread-0-private LDS word holding the last G1 stripe this CTA finished (-1 = none).
        # Its completion is published at the next claim so no atomic sits in the GEMM1 tail.
        pub_slot = lds_typed_ptr(fx.Int32(fx.ptrtoint(lds.A_scale.ptr)) + fx.Int32(n_scale_bytes), T.i32)
        # The plan's ready-order choice and the launch epoch sit in thread-0-private LDS words next to
        # pub_slot, not in registers that would stay live across the GEMM1 tiles.
        ready_slot_ptr = lds_typed_ptr(
            fx.Int32(fx.ptrtoint(lds.A_scale.ptr)) + fx.Int32(n_scale_bytes + 4), T.i32
        )
        epoch_slot_ptr = lds_typed_ptr(
            fx.Int32(fx.ptrtoint(lds.A_scale.ptr)) + fx.Int32(n_scale_bytes + 8), T.i32
        )
        # Thread 0 broadcasts the claimed G1 unit, then whether it has work, through two LDS words of
        # their own: one reused word could be rewritten before a slower wave read it, and the tile
        # buffers are written by the first waves to start the tile.
        work_word = lds_typed_ptr(
            fx.Int32(fx.ptrtoint(lds.A_scale.ptr)) + fx.Int32(n_scale_bytes + 16), T.i32
        )
        has_work_word = lds_typed_ptr(
            fx.Int32(fx.ptrtoint(lds.A_scale.ptr)) + fx.Int32(n_scale_bytes + 20), T.i32
        )
        if tid == fx.Int32(0):
            fx.ptr_store(fx.Int32(-1), pub_slot)
            ready_order = _buffer_load(
                _make_buffer_from_addr(_disp_ptr(DispatchSlot.READY_TILE_TAIL), fx.Int32),
                fx.Int32(1),
                fx.Int32,
            )
            fx.ptr_store(ready_order, ready_slot_ptr)
            fx.ptr_store(
                (payload_expected // fx.Int32(fz_npes)) * fx.Int32(2) - payload_parity,
                epoch_slot_ptr,
            )
        while consumer_active:
            # G1 stripe publication: every wave drains its cache-17 stores of the previous stripe,
            # one block barrier, then thread 0 issues ONE system-scope increment for that stripe.
            # Kept at the loop head: a drain/barrier in the GEMM1 tail regresses its codegen.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                done_work = fx.Int32(fx.ptr_load(pub_slot, result_type=T.i32))
                if done_work >= fx.Int32(0):
                    comm_ops.atomic_add_system(
                        addr_mtile_ctr + fx.Int64(done_work // fx.Int32(N_TILES)) * fx.Int64(4),
                        fx.Int32(1),
                    )
                work = fx.Int32(0)
                if fx.Int32(fx.ptr_load(ready_slot_ptr, result_type=T.i32)) == fx.Int32(0):
                    local_work = fx.Int32(
                        comm_ops.atomic_add_agent(
                            a_work_head + fx.Int64(work_shard) * fx.Int64(64),
                            fx.Int32(1),
                        )
                    )
                    work = work_shard + local_work * fx.Int32(WORK_SHARDS)
                else:
                    # One shared head; unit `work` is n-tile (work % N_TILES) of the
                    # (work // N_TILES)-th m-tile to complete.
                    work = fx.Int32(comm_ops.atomic_add_agent(a_work_head, fx.Int32(1)))
                    if work < total_work:
                        ready_slot = work // fx.Int32(N_TILES)
                        comm_ops.wait_i32_until_equals(
                            _disp_ptr(DispatchSlot.READY_TILE_EPOCH)
                            + fx.Int64(ready_slot) * fx.Int64(4),
                            fx.Int32(fx.ptr_load(epoch_slot_ptr, result_type=T.i32)),
                        )
                        comm_ops.fence_system_acquire()
                        ready_m_tile = load_at(
                            AddrBuffer(_disp_ptr(DispatchSlot.READY_TILE_QUEUE)),
                            ready_slot,
                            fx.Int32,
                            1,
                        )
                        work = work + (ready_m_tile - ready_slot) * fx.Int32(N_TILES)
                fx.ptr_store(work, work_word)
            fx.barrier()
            work = fx.Int32(fx.ptr_load(work_word, result_type=T.i32))
            if tid == fx.Int32(0):
                has_work = (work < total_work).select(fx.Int32(1), fx.Int32(0))
                if has_work != fx.Int32(0):
                    _wait_tile_payload(work)
                fx.ptr_store(has_work, has_work_word)
            fx.barrier()
            has_work = fx.Int32(fx.ptr_load(has_work_word, result_type=T.i32))
            # Both words are rewritten only after the next loop-head barrier, once every wave read them.
            if has_work != fx.Int32(0):
                comm_ops.fence_system_acquire()
                _do_scheduled_tile(work)
                # Record the finished stripe; it is published at the next loop head.
                if tid == fx.Int32(0):
                    fx.ptr_store(work, pub_slot)
            consumer_active = has_work != fx.Int32(0)

        # Stage-A G2 drain: once this CTA finds the G1 queue exhausted it claims Stage2 units.
        # Each unit is one (m_block, n_block) of the shared Stage2 emitter and waits only on the
        # completion entry of the Stage1 m-tile that produced its rows.
        s2_lane = tid % fx.Int32(64)
        s2_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        s2_lds_base = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        g2_num_n_blocks = model_dim // S2_BN
        g2_total = ceildiv(num_valid, fx.Int32(S2_BM)) * fx.Int32(g2_num_n_blocks)
        g2_scratch = fx.recast_iter(fx.Int32, a_scale_lds.ptr)
        g2_scratch_view = fx.make_view(g2_scratch, fx.make_layout(1, 1))
        g2_shard = ticket & fx.Int32(G2_SHARDS - 1)
        g2_head = addr_mtile_ctr + fx.Int64(G2_HEAD_BYTE_OFF) + fx.Int64(g2_shard) * fx.Int64(64)
        g2_total_m = ceildiv(num_valid, fx.Int32(S2_BM))

        # Chunked claims pay off once the m-blocks of an expert repeat its W2 slab often: many rows on this
        # rank, or one expert with many rows (skewed routing, longer chunks). Otherwise m-major units start
        # GEMM2 earliest.
        g2_chunked = fx.Int32(0)
        g2_chunk_len = fx.Int32(G2_CHUNK)
        if const_expr(G2_CHUNK > 1):
            # Thread-0-private chunk cursor [cur, end) in LDS words 1..2 of the scratch line.
            g2_cur_slot = lds_typed_ptr(fx.Int32(fx.ptrtoint(a_scale_lds.ptr)) + fx.Int32(4), T.i32)
            g2_end_slot = lds_typed_ptr(fx.Int32(fx.ptrtoint(a_scale_lds.ptr)) + fx.Int32(8), T.i32)
            if tid == fx.Int32(0):
                fx.ptr_store(fx.Int32(0), g2_cur_slot)
                fx.ptr_store(fx.Int32(0), g2_end_slot)
            max_expert_rows = _buffer_load(
                _make_buffer_from_addr(_disp_ptr(DispatchSlot.MAX_EXPERT_TILES), fx.Int32),
                fx.Int32(0),
                fx.Int32,
            ) * fx.Int32(sort_block_m)
            g2_skewed = max_expert_rows >= fx.Int32(G2_CHUNK_MIN_EXPERT_ROWS)
            g2_chunked = ((num_valid >= fx.Int32(G2_CHUNK_MIN_ROWS)) | g2_skewed).select(
                fx.Int32(1), fx.Int32(0)
            )
            g2_chunk_len = g2_skewed.select(fx.Int32(G2_SKEWED_CHUNK), fx.Int32(G2_CHUNK))
        g2_active = fx.Int32(1) == fx.Int32(1)
        while g2_active:
            fx.barrier()
            if tid == fx.Int32(0):
                g2_unit = fx.Int32(0)
                g2_has = fx.Int32(0)
                g2_wait_m = fx.Int32(0)
                if g2_chunked != fx.Int32(0):
                    # Continue the claimed chunk; claim the next contiguous chunk only when it is spent.
                    g2_cur0 = fx.Int32(fx.ptr_load(g2_cur_slot, result_type=T.i32))
                    g2_end0 = fx.Int32(fx.ptr_load(g2_end_slot, result_type=T.i32))
                    if g2_cur0 >= g2_end0:
                        g2_local = fx.Int32(comm_ops.atomic_add_agent(g2_head, fx.Int32(1)))
                        g2_cbase = (g2_shard + g2_local * fx.Int32(G2_SHARDS)) * g2_chunk_len
                        g2_cend = g2_cbase + g2_chunk_len
                        # The last chunk is clamped to the dependent extent.
                        g2_cend = (g2_cend < g2_total).select(g2_cend, g2_total)
                        fx.ptr_store(g2_cbase, g2_cur_slot)
                        fx.ptr_store(g2_cend, g2_end_slot)
                    g2_unit = fx.Int32(fx.ptr_load(g2_cur_slot, result_type=T.i32))
                    g2_uend = fx.Int32(fx.ptr_load(g2_end_slot, result_type=T.i32))
                    g2_has = (g2_unit < g2_uend).select(fx.Int32(1), fx.Int32(0))
                    fx.ptr_store(g2_unit + fx.Int32(1), g2_cur_slot)
                    g2_wait_m, _g2_wait_n = _g2_decode(g2_unit, g2_total_m)
                else:
                    g2_local = fx.Int32(comm_ops.atomic_add_agent(g2_head, fx.Int32(1)))
                    g2_unit = g2_shard + g2_local * fx.Int32(G2_SHARDS)
                    g2_has = (g2_unit < g2_total).select(fx.Int32(1), fx.Int32(0))
                    g2_wait_m = g2_unit // fx.Int32(g2_num_n_blocks)
                if g2_has != fx.Int32(0):
                    g1_tile = g2_wait_m * fx.Int32(S2_BM) // fx.Int32(S2_SBM)
                    comm_ops.wait_i32_until_greater_than(
                        addr_mtile_ctr + fx.Int64(g1_tile) * fx.Int64(4), fx.Int32(N_TILES - 1)
                    )
                    comm_ops.fence_agent_acquire()
                fx.ptr_store(
                    Vec.from_elements([(g2_has != fx.Int32(0)).select(g2_unit, fx.Int32(-1))], fx.Int32),
                    g2_scratch,
                )
            fx.barrier()
            g2_unit_b = Vec(g2_scratch_view.load())[0]
            if g2_unit_b >= fx.Int32(0):
                g2_m_b = fx.Int32(0)
                g2_n_b = fx.Int32(0)
                if g2_chunked != fx.Int32(0):
                    g2_m_b, g2_n_b = _g2_decode(g2_unit_b, g2_total_m)
                else:
                    g2_m_b = g2_unit_b // fx.Int32(g2_num_n_blocks)
                    g2_n_b = g2_unit_b - g2_m_b * fx.Int32(g2_num_n_blocks)
                # fmt: off
                _emit_stage2_body(s2_lds_base, s2_aq, s2_ascale, s2_bq, s2_bscale, s2_eids, s2_stids,
                    s2_sweights, s2_trb, s2_p2p_comb_inp, fx.Int32(MAX_G2_M_BLOCKS), fx.Int32(inter_dim),
                    fx.Int32(model_dim), fx.Int32(0), fx.Int32(0),
                    g2_m_b * fx.Int32(g2_num_n_blocks) + g2_n_b, g2_m_b, tid, s2_lane, s2_wave,
                    s2_close_ctr, s2_p2p_tok_ready)
                # fmt: on
            g2_active = g2_unit_b >= fx.Int32(0)

        # Close G2 globally before opening Combine. Per-token readiness
        # is route-sensitive; a layer generation barrier is both
        # cheaper to reason about and guarantees every remote row is
        # visible before any rank starts decoding Combine input.
        c_lane = tid % fx.Int32(64)
        c_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        c_ctr_rsrc = _make_buffer_from_addr(c_comb_ctr, fx.Int32)
        c_gen = _buffer_load(c_ctr_rsrc, fx.Int32(1), fx.Int32, cache_modifier=_SC0_CACHE)
        fx.barrier()
        if tid == fx.Int32(0):
            cta_prev = fx.Int32(
                comm_ops.atomic_add_agent(
                    c_comb_ctr + fx.Int64(2 * 4), fx.Int32(1)
                )
            )
            if cta_prev == fx.Int32(launch_grid_x - 1):
                comm_ops.fence_system_release()
                ready_table = _make_buffer_from_addr(
                    s2_p2p_tok_ready, fx.Int64
                )
                for peer in range_constexpr(fz_npes):
                    peer_ready = _buffer_load(
                        ready_table, fx.Int32(peer), fx.Int64
                    )
                    comm_ops.store_i32_system(
                        peer_ready,
                        fx.Int32(C_MTPR + fz_rank),
                        c_gen,
                    )
        fx.barrier()
        if tid == fx.Int32(0):
            for source in range_constexpr(fz_npes):
                # Equality so the 32-bit generation may wrap; a peer cannot publish the next one
                # before this rank's next dispatch.
                comm_ops.wait_i32_until_equals(
                    c_tok_ready
                    + fx.Int64(C_MTPR + source) * fx.Int64(4),
                    c_gen,
                )
            comm_ops.fence_system_acquire()
        fx.barrier()

        # Combine third queue: block-claim one token per wave, decode
        # top-k Stage2 rows, reduce in FP32, and store BF16 output.
        c_blocks = (c_cur_tok + fx.Int32(NUM_WAVES - 1)) // fx.Int32(NUM_WAVES)
        c_active = fx.Int32(1) == fx.Int32(1)
        while c_active:
            fx.barrier()
            if tid == fx.Int32(0):
                c_claim = fx.Int32(comm_ops.atomic_add_agent(c_comb_ctr, fx.Int32(1)))
                fx.ptr_store(Vec.from_elements([c_claim], fx.Int32), g2_scratch)
            fx.barrier()
            c_claim_b = Vec(g2_scratch_view.load())[0]
            c_tok = c_claim_b * fx.Int32(NUM_WAVES) + c_wave
            if (c_claim_b < c_blocks) & (c_tok < c_cur_tok):
                c_row0 = c_comb_inp + fx.Int64(c_tok * fx.Int32(C_TOPK)) * fx.Int64(c_row_nbytes)
                c_rsrcs = []
                c_srsrcs = []
                c_valid = []
                for c_k in range_constexpr(C_TOPK):
                    c_base_k = _wave_uniform_i64(c_row0 + fx.Int64(c_k) * fx.Int64(c_row_nbytes))
                    c_rsrcs.append(create_buffer_resource_from_addr(c_base_k))
                    # Masked byte loads use an out-of-range offset; bound the
                    # resource so inactive lanes cannot read past the SHMEM heap.
                    c_srsrcs.append(create_buffer_resource_from_addr(
                        c_base_k + fx.Int64(model_dim), num_records_bytes=model_dim // 32
                    ))
                    c_eid = load_at(AddrBuffer(addr_in_idx), c_tok * fx.Int32(C_TOPK) + fx.Int32(c_k), fx.Int32, 1)
                    c_valid.append((c_eid >= fx.Int32(0)) & (c_eid < fx.Int32(fz_total_experts)))
                c_out_rsrc = create_buffer_resource_from_addr(
                    _wave_uniform_i64(c_comb_out + fx.Int64(c_tok) * fx.Int64(C_OUT_BYTES))
                )
                # U-way unrolled reducer: each lane step issues U*topk independent i32
                # loads (U sub-steps 64 i32 apart via soffset) before any decode, so the
                # wave keeps U*topk VMEM requests in flight. Scales are loaded once per
                # 8-lane group (8 lanes x 4 FP8 = one 32-element block) and broadcast.
                for c_ec in range(c_lane, fx.Int32(C_MAIN_END), 64 * C_U):
                    _c_accum_step(c_ec, C_U, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid)
                if const_expr(C_MAIN_END < C_N_I32):
                    for c_ec in range(c_lane + fx.Int32(C_MAIN_END), fx.Int32(C_N_I32), 64):
                        _c_accum_step(c_ec, 1, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid)
            c_active = c_claim_b < c_blocks

    @flyc.jit
    def launch(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
        sorted_token_ids: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, out_scale: fx.Tensor,
        tokens: fx.Int32, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
        addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_in_sc: fx.Int64, addr_parity: fx.Int64,
        addr_expected: fx.Int64, addr_mtile_ctr: fx.Int64,
        s2_aq: fx.Int64, s2_ascale: fx.Int64, s2_bq: fx.Int64, s2_bscale: fx.Int64, s2_eids: fx.Int64,
        s2_cumsum: fx.Int64, s2_max_expert_tiles: fx.Int64, s2_stids: fx.Int64, s2_sweights: fx.Int64,
        s2_trb: fx.Int64, s2_p2p_comb_inp: fx.Int64, s2_close_ctr: fx.Int64, s2_p2p_tok_ready: fx.Int64,
        c_comb_inp: fx.Int64, c_comb_out: fx.Int64, c_tok_ready: fx.Int64, c_comb_ctr: fx.Int64,
        c_wait_stats: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, stream: fx.Stream,
    ):
        kernel(
            out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale, tokens,
            addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc, addr_parity, addr_expected,
            addr_mtile_ctr, s2_aq, s2_ascale, s2_bq, s2_bscale, s2_eids, s2_cumsum, s2_max_expert_tiles,
            s2_stids, s2_sweights, s2_trb, s2_p2p_comb_inp, s2_close_ctr, s2_p2p_tok_ready,
            c_comb_inp, c_comb_out, c_tok_ready, c_comb_ctr, c_wait_stats, c_cur_tok, c_row_nbytes,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu_hint,
                "rocdl.flat_work_group_size": f"{TOTAL_THREADS},{TOTAL_THREADS}",
            },
        ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

    return launch


def run_mega_moe_stage1(out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale,
    tokens, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc,
    addr_parity, addr_expected, stream, *, model_dim, inter_dim, rank, experts_per_rank, fuse_npes,
    fuse_topk, fuse_cap, fuse_mtpr, fuse_scale_dim, num_cu, fused_stage2, fused_args, fused_combine,
    fused_combine_args, sort_block_m=32, tile_n=256, tile_k=256, num_waves=4, grid_mult=4, pipe_weights=True,
    mfma_amajor=False, swizzle_a=True, async_a_copy=False, num_dispatch_cu=32,
    use_tile_resource=True, waves_per_eu_hint=2, b_nt=-1, work_shards=4, payload_chunk_rows=384,
    swiglu_limit=0.0, fused_g2_chunk=1, act="silu", situ_beta=1.0, situ_linear_beta=1.0, preload=False,
    dest_payload=False, a_dtype="fp8"):
    if len(fused_args) != 14:
        raise ValueError("fused Stage2 needs (mtile_ctr, 13 Stage2 runtime addresses)")
    mtile_ctr, s2_args = fused_args[0], tuple(fused_args[1:])
    c_args = tuple(fused_combine_args)
    if len(c_args) != 7:
        raise ValueError("fused Combine needs 7 runtime args")
    launch = compile_mega_moe_stage1(
        model_dim=model_dim, inter_dim=inter_dim, rank=rank, experts_per_rank=experts_per_rank,
        fuse_npes=fuse_npes, fuse_topk=fuse_topk, fuse_cap=fuse_cap, fuse_mtpr=fuse_mtpr,
        fuse_scale_dim=fuse_scale_dim, fused_stage2=tuple(fused_stage2), fused_combine=tuple(fused_combine),
        sort_block_m=sort_block_m, tile_n=tile_n, tile_k=tile_k, num_waves=num_waves,
        grid_mult=grid_mult, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor, swizzle_a=swizzle_a,
        async_a_copy=async_a_copy, use_tile_resource=use_tile_resource,
        waves_per_eu_hint=waves_per_eu_hint, num_cu=num_cu, num_dispatch_cu=num_dispatch_cu,
        b_nt=b_nt, work_shards=int(work_shards), payload_chunk_rows=payload_chunk_rows,
        swiglu_limit=swiglu_limit, fused_g2_chunk=int(fused_g2_chunk),
        act=act, situ_beta=float(situ_beta), situ_linear_beta=float(situ_linear_beta),
        dest_payload=bool(dest_payload), a_dtype=a_dtype,
    )
    # preload: compile and load without dispatching (AOT bundles).
    (_preload_compiled if preload else _run_compiled)(
        launch, out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale,
        tokens, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc,
        addr_parity, addr_expected, fx.Int64(int(mtile_ctr)), *[fx.Int64(int(v)) for v in s2_args],
        *[fx.Int64(int(v)) for v in c_args[:5]], fx.Int32(int(c_args[5])), fx.Int32(int(c_args[6])), stream,
    )
# fmt: on


class LargeMRuntime:
    """GEMM1 -> GEMM2 -> combine persistent pipeline.

    The payload is route-major (one row per (token, expert)) by default; with dest_payload it holds one
    row per (source rank, token) and GEMM1 gathers A rows through the route source keys.
    """

    # fmt: off
    def __init__(self, *, rank: int, world_size: int, model_dim: int, inter_dim: int, experts: int, topk: int,
        quant: str, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
        max_tok_per_rank: int, mega_scheme: str = "fixedslot", swiglu_limit: float = 0.0,
        act: str = "silu", situ_beta: float = 1.0, situ_linear_beta: float = 1.0,
        state_slots: int = 1):
    # fmt: on
        # a8w4: MXFP8 activations; a4w4: MXFP4 activations (dispatch payload, GEMM1 and GEMM2 A operands).
        # The weights (MXFP4, shuffle_weight_a16w4 / shuffle_scale_a16w4) are the same for both.
        if quant not in ("a8w4", "a4w4"):
            raise ValueError(f"LargeMRuntime supports quant='a8w4' or 'a4w4', got {quant!r}")
        self.quant = quant
        self._a_dtype = "fp4" if quant == "a4w4" else "fp8"
        self._a_pack = 2 if quant == "a4w4" else 1
        if experts % world_size != 0:
            raise ValueError(f"experts={experts} must be divisible by world_size={world_size}")
        from .mega_moe_v2 import large_m_eligible

        if not large_m_eligible(
            enabled=True, arch=get_gfx_runtime(), world_size=world_size, model_dim=model_dim,
            inter_dim=inter_dim, experts=experts, topk=topk, quant=quant, max_tok_per_rank=max_tok_per_rank,
            swiglu_limit=swiglu_limit, act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
        ):
            raise ValueError(
                "the large-input path requires gfx950, EP8, a8w4 or a4w4, max_tok_per_rank in "
                "mega_moe_v2.LARGE_M_MTPRS (multiples of 256 in [1024, 8192]) and the "
                "DeepSeek-V4-Pro or Kimi-K3 layout (see mega_moe_v2.LARGE_M_PROFILES)"
            )
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.model_dim = int(model_dim)
        self.inter_dim = int(inter_dim)
        self.experts = int(experts)
        self.epr = int(experts // world_size)
        self.topk = int(topk)
        self.mtpr = int(max_tok_per_rank)
        self.state_slots = int(state_slots)
        if self.state_slots <= 0:
            raise ValueError("state_slots must be positive")
        self.swiglu_limit = float(swiglu_limit)
        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        self.act = act
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = float(situ_linear_beta)
        self.dev = torch.device("cuda", rank)
        self.max_recv = self.world_size * self.mtpr
        self._s1_scale_dim = self.model_dim // 32
        # The payload layout is part of the cross-rank protocol and sizes the receive buffers, so it
        # is fixed here from the MTPR config (or the env override), not per launch.
        dest_env = envs.AITER_MEGA_LARGE_M_DEST_PAYLOAD
        if dest_env not in ("", "0", "1"):
            raise ValueError(f"AITER_MEGA_LARGE_M_DEST_PAYLOAD must be '', '0' or '1', got {dest_env!r}")
        if dest_env:
            self.dest_payload = dest_env == "1"
        else:
            base_config = select_mega_moe_config(LARGE_M_MTPR, LARGE_M_MTPR, experts_per_rank=self.epr,
                model_dim=self.model_dim, inter_dim=self.inter_dim)
            self.dest_payload = bool(base_config.stage1.dest_payload)
        # fmt: off
        self.comb_cfg = FlyDSLDispatchCombineConfig(rank=self.rank, world_size=self.world_size,
            hidden_dim=self.model_dim, max_num_inp_token_per_rank=self.mtpr, num_experts_per_rank=self.epr,
            num_experts_per_token=self.topk, combine_dtype=torch.bfloat16,
            dispatch_dtype=torch.float8_e4m3fn, scale_dim=self._s1_scale_dim, scale_type_size=1,
            enable_std_moe=False, enable_group_major=True, gm_unit_size=128,
            gm_scheme=mega_scheme, gm_compact=True, gm_indexed_payload=self.dest_payload,
            max_total_recv_tokens=self.world_size)
        # fmt: on
        self.comb_op = FlyDSLDispatchCombineIntraNodeOp(self.comb_cfg)
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        # Contiguous copies of strided weights live as long as the runtime: a graph captured with
        # them keeps their pointers even after another bind_weights() call.
        self._construction_weights = contiguous_weights((w1, w1_scale, w2, w2_scale))
        w1, w1_scale, w2, w2_scale = self._construction_weights
        self._weight_spec = weight_spec(self._construction_weights)
        self.w2 = w2
        self.w2_scale = w2_scale
        self._build_fused_stage1(w1, w1_scale)
        self._build_stage2_invariants()
        self._allocate_fused_counters()
        self.select_layer_state(0)

    def _build_fused_stage1(self, w1, w1_scale):
        self.sort_block_m = 32
        self._s1_w1 = w1.contiguous().view(torch.uint8)
        self._s1_w1_scale = w1_scale.contiguous().view(torch.uint8)
        op = self.comb_op._gm
        assert op is not None, "combine op was built without enable_group_major"
        self._s1_op = op
        # Payload capacity follows the largest SBM; metadata covers the smallest candidate.
        metadata_blocks = (op.num_valid_max + self.sort_block_m - 1) // self.sort_block_m
        if metadata_blocks > op.max_blocks:
            op.max_blocks = metadata_blocks
            op.sorted_expert_ids = torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev)
            op.tile_row_base = torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev)
        self._s1_nvm = op.num_valid_max
        self._s1_cap = op.ll_cap
        self._s1_epoch_parity_arena = torch.zeros(
            self.state_slots, 1, dtype=torch.int32, device=self.dev
        )
        self._s1_epoch_expected_arena = torch.zeros(
            self.state_slots, 2, dtype=torch.int32, device=self.dev
        )
        self._s1_num_cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self._s1_dispatch_workspaces = [
            self._allocate_dispatch_workspace(op, metadata_blocks)
            for _ in range(self.state_slots)
        ]
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        for workspace in self._s1_dispatch_workspaces:
            self._wire_dispatch_workspace(op, workspace)
        self._s1_disps = [
            self._build_v2_disp_table(workspace)
            for workspace in self._s1_dispatch_workspaces
        ]
        self._s1_dispatch_workspace = self._s1_dispatch_workspaces[0]
        self._s1_disp = self._s1_disps[0]
        self._s1_epoch_parity = self._s1_epoch_parity_arena[0]
        self._s1_epoch_expected = self._s1_epoch_expected_arena[0]
        self._s1_mega = run_mega_moe_stage1

        v = op._ll_views()
        self._s1_rx = v["rx_em"]
        self._s1_scale_i32 = v["scale_em_i32"]

        inter_dim = self.inter_dim
        a2rows = self._s1_nvm
        # GEMM1 output rows: inter_dim FP8 bytes, or inter_dim / 2 packed FP4 bytes (a4w4).
        self._s1_out = torch.zeros(
            (a2rows, inter_dim // self._a_pack), dtype=torch.float8_e4m3fn, device=self.dev
        )
        prows = ((a2rows + 255) // 256) * 256
        pcols = (((inter_dim // 32) + 7) // 8) * 8
        self._s1_osd = torch.zeros(prows * pcols + inter_dim, dtype=torch.uint8, device=self.dev)
    def _allocate_dispatch_workspace(self, op, metadata_blocks):
        total_experts = self.world_size * self.epr
        workspace = {
            "local_hist": torch.zeros(total_experts, dtype=torch.int32, device=self.dev),
            "local_cursor": torch.zeros(total_experts, dtype=torch.int32, device=self.dev),
            "pair_order": torch.empty(self.mtpr * self.topk, dtype=torch.int32, device=self.dev),
            "pair_base": torch.empty(total_experts, dtype=torch.int32, device=self.dev),
            "pair_ready": torch.zeros(2, dtype=torch.int32, device=self.dev),
            "entry_count": torch.zeros(10, dtype=torch.int64, device=self.dev),
            "epoch_gate": torch.zeros(10, dtype=torch.int32, device=self.dev),
            "pair_order_ready": torch.zeros(2, dtype=torch.int32, device=self.dev),
            "work_head": torch.zeros(8 * 16, dtype=torch.int32, device=self.dev),
            "work_tail": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "expert_tile_end": torch.empty(self.epr, dtype=torch.int32, device=self.dev),
            "max_expert_tiles": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "payload_chunk_done": torch.zeros(total_experts, dtype=torch.int32, device=self.dev),
            "tile_expected": torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev),
            "active_payload_blocks": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "payload_blocks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            "payload_chunks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            "group_done": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            # Destination payload: launch epoch of each producer's token share (num_dispatch_cu < num_cu).
            "token_done": torch.zeros(self._s1_num_cu, dtype=torch.int32, device=self.dev),
        }
        workspace["bigcnt"] = op._sym((self.world_size * self.epr,), torch.int32)
        workspace["count_done"] = op._sym((2 * self.world_size,), torch.int32)
        workspace["my_base"] = op._sym((total_experts,), torch.int32)
        workspace["plan_ready"] = op._sym((2 * self.world_size,), torch.int32)
        workspace["payload_ready"] = op._sym((2 * self.epr,), torch.int32)
        workspace["launch_ready"] = op._sym((self.world_size,), torch.int32)
        workspace["tile_ready"] = op._sym((metadata_blocks,), torch.int32)
        workspace["tile_expected_shared"] = op._sym((metadata_blocks,), torch.int32)
        workspace["ready_tile_queue"] = op._sym((metadata_blocks,), torch.int32)
        workspace["ready_tile_epoch"] = op._sym((metadata_blocks,), torch.int32)
        workspace["ready_tile_tail"] = op._sym((2,), torch.int32)
        workspace["payload_ready_rows"] = op._sym((1,), torch.int32)
        return workspace

    def _wire_dispatch_workspace(self, op, workspace):
        """Build peer pointer tables after every rank allocated every slot."""
        workspace["p2p_bigcnt"] = op._p2p_table(workspace["bigcnt"])
        workspace["p2p_count_done"] = op._p2p_table(workspace["count_done"])
        workspace["p2p_my_base"] = op._p2p_table(workspace["my_base"])
        workspace["p2p_plan_ready"] = op._p2p_table(workspace["plan_ready"])
        workspace["p2p_payload_ready"] = op._p2p_table(workspace["payload_ready"])
        workspace["p2p_launch_ready"] = op._p2p_table(workspace["launch_ready"])
        workspace["p2p_tile_ready"] = op._p2p_table(workspace["tile_ready"])
        workspace["p2p_tile_expected"] = op._p2p_table(workspace["tile_expected_shared"])
        for name in ("ready_tile_queue", "ready_tile_epoch", "ready_tile_tail"):
            workspace[f"p2p_{name}"] = op._p2p_table(workspace[name])
        workspace["p2p_payload_ready_rows"] = op._p2p_table(workspace["payload_ready_rows"])

    def _build_v2_disp_table(self, workspace):
        op = self._s1_op
        table = [0] * DISPATCH_TABLE_SIZE
        table[DispatchSlot.PAIR_BASE] = workspace["pair_base"].data_ptr()
        table[DispatchSlot.P2P_TOKEN] = op.p2p_rx_em.data_ptr()
        table[DispatchSlot.P2P_SCALE] = op.p2p_scale_em.data_ptr()
        table[DispatchSlot.P2P_WEIGHT] = op.p2p_wts_em.data_ptr()
        table[DispatchSlot.P2P_SRCMAP] = op.p2p_srcmap_em.data_ptr()
        table[DispatchSlot.SORTED_EXPERT] = op.sorted_expert_ids.data_ptr()
        table[DispatchSlot.TILE_ROW_BASE] = op.tile_row_base.data_ptr()
        table[DispatchSlot.NUM_VALID] = op.num_valid.data_ptr()
        table[DispatchSlot.SRCMAP] = op.srcmap_em.data_ptr()
        table[DispatchSlot.LOCAL_HIST] = workspace["local_hist"].data_ptr()
        table[DispatchSlot.COUNT_MATRIX] = workspace["bigcnt"].data_ptr()
        table[DispatchSlot.P2P_COUNT_MATRIX] = workspace["p2p_bigcnt"].data_ptr()
        table[DispatchSlot.COUNT_DONE] = workspace["count_done"].data_ptr()
        table[DispatchSlot.P2P_COUNT_DONE] = workspace["p2p_count_done"].data_ptr()
        table[DispatchSlot.TASK_ROW_BASE] = workspace["my_base"].data_ptr()
        table[DispatchSlot.LOCAL_CURSOR] = workspace["local_cursor"].data_ptr()
        table[DispatchSlot.P2P_PAYLOAD_READY] = workspace["p2p_payload_ready"].data_ptr()
        table[DispatchSlot.PAIR_ORDER] = workspace["pair_order"].data_ptr()
        table[DispatchSlot.P2P_TASK_ROW_BASE] = workspace["p2p_my_base"].data_ptr()
        table[DispatchSlot.P2P_PLAN_READY] = workspace["p2p_plan_ready"].data_ptr()
        table[DispatchSlot.PLAN_READY] = workspace["plan_ready"].data_ptr()
        table[DispatchSlot.PAIR_READY] = workspace["pair_ready"].data_ptr()
        table[DispatchSlot.ENTRY_COUNT] = workspace["entry_count"].data_ptr()
        table[DispatchSlot.EPOCH_GATE] = workspace["epoch_gate"].data_ptr()
        table[DispatchSlot.PAIR_ORDER_READY] = workspace["pair_order_ready"].data_ptr()
        table[DispatchSlot.WORK_HEAD] = workspace["work_head"].data_ptr()
        table[DispatchSlot.WORK_TAIL] = workspace["work_tail"].data_ptr()
        table[DispatchSlot.EXPERT_TILE_END] = workspace["expert_tile_end"].data_ptr()
        table[DispatchSlot.GROUP_DONE] = workspace["group_done"].data_ptr()
        table[DispatchSlot.LAUNCH_READY] = workspace["launch_ready"].data_ptr()
        table[DispatchSlot.P2P_LAUNCH_READY] = workspace["p2p_launch_ready"].data_ptr()
        table[DispatchSlot.MAX_EXPERT_TILES] = workspace["max_expert_tiles"].data_ptr()
        table[DispatchSlot.PAYLOAD_CHUNK_DONE] = workspace["payload_chunk_done"].data_ptr()
        table[DispatchSlot.TILE_READY] = workspace["tile_ready"].data_ptr()
        table[DispatchSlot.P2P_TILE_READY] = workspace["p2p_tile_ready"].data_ptr()
        table[DispatchSlot.TILE_EXPECTED] = workspace["tile_expected"].data_ptr()
        table[DispatchSlot.P2P_TILE_EXPECTED] = workspace["p2p_tile_expected"].data_ptr()
        table[DispatchSlot.TILE_EXPECTED_SHARED] = workspace["tile_expected_shared"].data_ptr()
        table[DispatchSlot.READY_TILE_QUEUE] = workspace["ready_tile_queue"].data_ptr()
        table[DispatchSlot.P2P_READY_TILE_QUEUE] = workspace["p2p_ready_tile_queue"].data_ptr()
        table[DispatchSlot.READY_TILE_EPOCH] = workspace["ready_tile_epoch"].data_ptr()
        table[DispatchSlot.P2P_READY_TILE_EPOCH] = workspace["p2p_ready_tile_epoch"].data_ptr()
        table[DispatchSlot.READY_TILE_TAIL] = workspace["ready_tile_tail"].data_ptr()
        table[DispatchSlot.P2P_READY_TILE_TAIL] = workspace["p2p_ready_tile_tail"].data_ptr()
        table[DispatchSlot.ACTIVE_PAYLOAD_BLOCKS] = workspace["active_payload_blocks"].data_ptr()
        table[DispatchSlot.PAYLOAD_READY_ROWS] = workspace["payload_ready_rows"].data_ptr()
        table[DispatchSlot.P2P_PAYLOAD_READY_ROWS] = workspace["p2p_payload_ready_rows"].data_ptr()
        table[DispatchSlot.PAYLOAD_BLOCKS_PER_DESTINATION] = workspace[
            "payload_blocks_per_destination"
        ].data_ptr()
        table[DispatchSlot.PAYLOAD_CHUNKS_PER_DESTINATION] = workspace[
            "payload_chunks_per_destination"
        ].data_ptr()
        table[DispatchSlot.TOKEN_DONE] = workspace["token_done"].data_ptr()
        return torch.tensor(table, dtype=torch.int64, device=self.dev)

    def select_layer_state(self, layer_slot: int) -> None:
        """Select one independent protocol generation without clearing it."""
        slot = int(layer_slot)
        if not 0 <= slot < self.state_slots:
            raise ValueError(
                f"layer_slot={slot} outside [0, {self.state_slots})"
            )
        self._active_layer_slot = slot
        self._s1_dispatch_workspace = self._s1_dispatch_workspaces[slot]
        self._s1_disp = self._s1_disps[slot]
        self._s1_epoch_parity = self._s1_epoch_parity_arena[slot]
        self._s1_epoch_expected = self._s1_epoch_expected_arena[slot]
        self._fused_mtile_ctr = self._fused_mtile_ctr_arena[slot]
        self._fused_comb_mtile_ctr = self._fused_comb_mtile_ctr_arena[slot]
        self._fused_comb_ctr = self._fused_comb_ctr_arena[slot]
        self._tok_ready = self._tok_ready_arena[slot]
        self._p2p_tok_ready = self._p2p_tok_ready_by_slot[slot]

    def bind_weights(self, w1, w1_scale, w2, w2_scale) -> None:
        """Bind layer weights; launch arguments capture these exact pointers."""
        check_bindable((w1, w1_scale, w2, w2_scale), self._weight_spec)
        w1_bytes, w1_scale_bytes = w1.view(torch.uint8), w1_scale.view(torch.uint8)
        self._s1_w1 = w1_bytes
        self._s1_w1_scale = w1_scale_bytes
        self.w2 = w2
        self.w2_scale = w2_scale

    def bind_layer(self, layer_slot: int, w1, w1_scale, w2, w2_scale) -> None:
        """Bind one layer's protocol slot and weight pointers; a refused slot or weight binding
        changes neither."""
        if not 0 <= int(layer_slot) < self.state_slots:
            raise ValueError(f"layer_slot={layer_slot} outside [0, {self.state_slots})")
        self.bind_weights(w1, w1_scale, w2, w2_scale)
        self.select_layer_state(layer_slot)

    def _select_config(self, tokens: int) -> MegaMoEConfig:
        # The large-input config is tuned at MTPR 8192 and reused at smaller capacities.
        config = select_mega_moe_config(
            tokens,
            LARGE_M_MTPR,
            experts_per_rank=self.epr,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
        )
        self._active_config = config
        return config

    def _run_fused_stage1(self, x, wts, scales, topk_ids, stream, config: MegaMoEConfig, *, preload=False):
        if stream is None:
            stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        elif hasattr(stream, "cuda_stream"):
            stream = fx.Stream(stream.cuda_stream)
        cur_tok = int(x.shape[0])
        if cur_tok > self.mtpr:
            raise ValueError(f"run_tokens={cur_tok} > max_tok_per_rank={self.mtpr}")
        if self._a_dtype == "fp4":
            if x.dtype not in (torch.uint8, torch.float4_e2m1fn_x2) or not x.is_contiguous():
                raise ValueError("x must be contiguous packed FP4 (uint8 or float4_e2m1fn_x2) for a4w4")
            x_cols = self.model_dim // 2
        else:
            if x.dtype != torch.float8_e4m3fn or not x.is_contiguous():
                raise ValueError("x must be contiguous float8_e4m3fn")
            x_cols = self.model_dim
        if tuple(x.shape) != (cur_tok, x_cols):
            raise ValueError(f"x must have shape ({cur_tok}, {x_cols})")
        if wts.dtype != torch.float32 or not wts.is_contiguous():
            raise ValueError("wts must be contiguous float32")
        if tuple(wts.shape) != (cur_tok, self.topk):
            raise ValueError(f"wts must have shape ({cur_tok}, {self.topk})")
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous int32")
        if tuple(topk_ids.shape) != (cur_tok, self.topk):
            raise ValueError(f"topk_ids must have shape ({cur_tok}, {self.topk})")
        # Other 1-byte dtypes would be read as E8M0 exponents without error.
        if scales.dtype not in (torch.uint8, dtypes.fp8_e8m0):
            raise ValueError(f"scales must be E8M0 (uint8 or {dtypes.fp8_e8m0}), got {scales.dtype}")
        if not scales.is_contiguous() or scales.device != self.dev:
            raise ValueError(f"scales must be contiguous on {self.dev}")
        if any(t.device != self.dev for t in (x, wts, topk_ids)):
            # A rank that faults on a foreign pointer would leave its peers waiting.
            raise ValueError(f"x, wts and topk_ids must be on {self.dev}")
        if tuple(scales.shape) != (cur_tok, self._s1_scale_dim):
            # The kernel reads a full row of scales per token.
            raise ValueError(f"scales must have shape ({cur_tok}, {self._s1_scale_dim})")
        op = self._s1_op
        s1, fused_kw = self._fused_all_kwargs(cur_tok, config)
        # fmt: off
        self._s1_mega(
            self._s1_out, self._s1_rx, self._s1_w1, self._s1_scale_i32, self._s1_w1_scale,
            op.tile_row_base, op.sorted_expert_ids, op.num_valid, self._s1_osd, fx.Int32(self._s1_nvm),
            fx.Int64(self._s1_disp.data_ptr()), fx.Int32(cur_tok), fx.Int64(x.data_ptr()),
            fx.Int64(topk_ids.data_ptr()), fx.Int64(wts.data_ptr()), fx.Int64(scales.data_ptr()),
            fx.Int64(self._s1_epoch_parity.data_ptr()), fx.Int64(self._s1_epoch_expected.data_ptr()),
            stream, model_dim=self.model_dim, inter_dim=self.inter_dim, rank=self.rank,
            experts_per_rank=self.epr, fuse_npes=self.world_size, fuse_topk=self.topk,
            fuse_cap=self._s1_cap, fuse_mtpr=self.mtpr, fuse_scale_dim=self._s1_scale_dim, num_cu=self._s1_num_cu,
            sort_block_m=s1.sort_block_m, tile_n=s1.tile_n, tile_k=s1.tile_k,
            num_waves=s1.num_waves, grid_mult=s1.grid_mult, pipe_weights=s1.pipe_weights,
            mfma_amajor=s1.mfma_amajor, swizzle_a=s1.swizzle_a,
            async_a_copy=s1.async_a_copy, num_dispatch_cu=s1.num_dispatch_cu,
            use_tile_resource=s1.use_tile_resource,
            waves_per_eu_hint=s1.waves_per_eu_hint, b_nt=s1.b_nt,
            work_shards=s1.work_shards, payload_chunk_rows=s1.payload_chunk_rows,
            swiglu_limit=self.swiglu_limit, act=self.act, situ_beta=self.situ_beta,
            situ_linear_beta=self.situ_linear_beta, preload=preload, dest_payload=self.dest_payload,
            a_dtype=self._a_dtype, **fused_kw)
        # fmt: on
        self._s1_active_tile_m = s1.sort_block_m

    def quantize(self, x_bf16):
        if x_bf16.shape[0] == 0:
            # A zero-token rank still joins the persistent protocol, but HIP
            # rejects a zero-grid quant kernel launch.
            if self._a_dtype == "fp4":
                x_q = torch.empty((0, self.model_dim // 2), dtype=torch.uint8, device=self.dev)
            else:
                x_q = torch.empty((0, self.model_dim), dtype=torch.float8_e4m3fn, device=self.dev)
            return x_q, torch.empty((0, self._s1_scale_dim), dtype=torch.uint8, device=self.dev)
        return per_1x32_mx_quant(x_bf16, quant_mode=self._a_dtype)

    def _run_joint(self, x, scales, wts, topk_ids, run_tokens, stream, slice_output):
        if not 0 <= run_tokens <= self.mtpr:
            raise ValueError(f"run_tokens={run_tokens} outside [0, {self.mtpr}]")
        # Launch geometry, tile_m and producer counts are part of the
        # cross-rank wire protocol, so every rank selects the MTPR config.
        config = self._select_config(self.mtpr)
        self._run_fused_stage1(x, wts, scales, topk_ids, stream, config)
        cfg = self.comb_cfg
        out_tok = (
            self.comb_op.shmem_comb_out_tok.view(torch.int8)[
                : self.mtpr * cfg.combine_token_bytes
            ]
            .view(cfg.combine_dtype)
            .view(self.mtpr, cfg.combine_token_view_dim)
        )
        return out_tok[:run_tokens] if slice_output else out_tok

    def _allocate_fused_counters(self):
        """Rank-local and symmetric counters used only by the fused single-kernel path."""
        nvm = int(self._s1_nvm)
        # Finest Stage2 BM is 16: sizes below cover every selectable Stage2/Stage1 tile pairing.
        self._fused_max_blocks = (nvm + 15) // 16
        # Counters take system-scope atomics, so they live on the (fine-grained) symmetric heap.
        # [0, max_g2_m_blocks): G1 m-tile completion entries; then 8 x 64-byte G2 claim heads.
        self._fused_mtile_ctr_arena = self._s1_op._sym(
            (self.state_slots, self._fused_max_blocks + 8 * 16), torch.int32
        )
        # Per-G2-m-block n-block close counters (self-clearing by the closing block).
        self._fused_comb_mtile_ctr_arena = self._s1_op._sym(
            (self.state_slots, self._fused_max_blocks + 16), torch.int32
        )
        self._fused_comb_ctr_arena = self._s1_op._sym(
            (self.state_slots, 4), torch.int32
        )
        self._tok_ready_arena = self._s1_op._sym(
            (self.state_slots, self.mtpr + 8), torch.int32
        )
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        self._p2p_tok_ready_by_slot = [
            build_p2p_table(
                self._tok_ready_arena[slot],
                self.rank,
                self.world_size,
                self.dev,
            )
            for slot in range(self.state_slots)
        ]

    def _fused_all_kwargs(self, cur_tok: int, config: MegaMoEConfig):
        """Stage1 config plus the fused Stage2/Combine specs (hashable) and runtime args."""
        s1 = config.stage1
        inv = self._g2_inv
        if int(self.comb_cfg.combine_token_bytes) != 2 * self.model_dim:
            raise ValueError("the fused combine writes BF16 output rows")
        s2_spec, c_spec = large_m_kernel_specs(
            config, model_dim=self.model_dim, inter_dim=self.inter_dim, topk=self.topk, rank=self.rank,
            npes=self.world_size, mtpr=self.mtpr, experts_per_rank=self.epr, num_valid_max=int(self._s1_nvm),
            a_dtype=self._a_dtype,
        )
        if dict(s2_spec)["max_g2_m_blocks"] > self._fused_max_blocks:
            raise ValueError("fused counter arena is smaller than the Stage2 m-block count")
        op = self._s1_op
        comb_op = self.comb_op
        s2_args = (
            self._s1_out.data_ptr(), self._s1_osd.data_ptr(), self.w2.data_ptr(), self.w2_scale.data_ptr(),
            op.sorted_expert_ids.data_ptr(), op.num_valid.data_ptr(),
            self._s1_dispatch_workspace["max_expert_tiles"].data_ptr(), op.srcmap_em.data_ptr(),
            op.wts_em.data_ptr(), op.tile_row_base.data_ptr(), comb_op._p2p_comb_inp.data_ptr(),
            self._fused_comb_mtile_ctr.data_ptr(), self._p2p_tok_ready.data_ptr(),
        )
        assert len(s2_args) == 13
        row_nbytes = int(inv["comb_inp_nbytes"]) // (int(inv["max_tok"]) * int(inv["topk"]))
        c_args = (
            comb_op.shmem_comb_inp_tok.data_ptr(), comb_op.shmem_comb_out_tok.data_ptr(),
            self._tok_ready.data_ptr(), self._fused_comb_ctr.data_ptr(), 0, int(cur_tok),
            row_nbytes,
        )
        kw = {
            "fused_stage2": s2_spec,
            "fused_args": (self._fused_mtile_ctr.data_ptr(), *s2_args),
            "fused_combine": c_spec,
            "fused_combine_args": c_args,
            "fused_g2_chunk": LARGE_M_G2_CHUNK,
        }
        return s1, kw

    def preload_aot_bundle(self):
        """Load the quant and persistent kernels without GPU dispatch."""
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        # Two rows: a unit dimension would record a stride signature real inputs never match.
        rows = 2
        x_bf16 = torch.empty((rows, self.model_dim), dtype=torch.bfloat16, device=self.dev)
        if self._a_dtype == "fp4":
            # per_1x32_mx_quant launches on uint8 storage and returns a float4 view of it.
            x_q = torch.empty((rows, self.model_dim // 2), dtype=torch.uint8, device=self.dev)
        else:
            x_q = torch.empty((rows, self.model_dim), dtype=torch.float8_e4m3fn, device=self.dev)
        scales = torch.empty((rows, self._s1_scale_dim), dtype=torch.uint8, device=self.dev)
        quant_blocks = (rows * self._s1_scale_dim + 63) // 64
        _preload_compiled(
            _get_quant_launcher(self.model_dim, self._a_dtype), x_bf16, x_q, scales, rows, quant_blocks,
            stream,
        )
        if self._a_dtype == "fp4":
            x_q = x_q.view(torch.float4_e2m1fn_x2)
        wts = torch.empty((rows, self.topk), dtype=torch.float32, device=self.dev)
        topk_ids = torch.empty((rows, self.topk), dtype=torch.int32, device=self.dev)
        self._run_fused_stage1(
            x_q, wts, scales, topk_ids, stream, self._select_config(self.mtpr), preload=True
        )

    def forward(self, x_bf16, wts, topk_ids, *, stream=None, slice_output=True):
        run_tokens = int(x_bf16.shape[0])
        if run_tokens > self.mtpr:
            raise ValueError(f"run_tokens={run_tokens} > max_tok_per_rank={self.mtpr}")
        if x_bf16.dtype != torch.bfloat16 or not x_bf16.is_contiguous():
            raise ValueError("x_bf16 must be contiguous bfloat16")
        if wts.dtype != torch.float32 or not wts.is_contiguous():
            raise ValueError("wts must be contiguous float32")
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("topk_ids must be contiguous int32")
        if any(t.device != self.dev for t in (x_bf16, wts, topk_ids)):
            # A rank that faults on a foreign pointer would leave its peers waiting.
            raise ValueError(f"x_bf16, wts and topk_ids must be on {self.dev}")
        # The quant kernel runs on the launch stream, ahead of the persistent kernel.
        with torch.cuda.stream(_torch_stream(stream)):
            x_q, scales = self.quantize(x_bf16)
        return self._run_joint(x_q, scales, wts, topk_ids, run_tokens, stream, slice_output)

    def forward_prequant(self, x_q, scales, wts, topk_ids, *, stream=None, slice_output=True):
        run_tokens = int(x_q.shape[0])
        if run_tokens > self.mtpr:
            raise ValueError(f"run_tokens={run_tokens} > max_tok_per_rank={self.mtpr}")
        return self._run_joint(x_q, scales, wts, topk_ids, run_tokens, stream, slice_output)

    __call__ = forward

    def _build_stage2_invariants(self):
        # The P2P rows are FP8 with one E8M0 scale per 32 values (fp8_blockwise_1x32).
        comb_cfg = self.comb_cfg
        k = int(comb_cfg.num_experts_per_token)
        row_nbytes = int(comb_cfg.hidden_dim) + int(comb_cfg.hidden_dim) // 32
        self._g2_inv = {
            "model_dim": int(comb_cfg.hidden_dim), "experts": int(comb_cfg.num_experts_per_rank), "topk": k,
            "rank": int(comb_cfg.rank), "npes": int(comb_cfg.world_size),
            "max_tok": int(comb_cfg.max_num_inp_token_per_rank), "recv_cap": int(self.max_recv),
            "comb_inp_nbytes": int(comb_cfg.max_num_inp_token_per_rank) * k * row_nbytes,
            "INTER_MAX": int(self.inter_dim),
        }
