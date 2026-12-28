# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B023
"""MegaMoEV2 large-input path: dispatch, GEMM1, GEMM2 and combine fused into one persistent kernel.

Quant runs as a separate kernel. Dispatch plans each destination's rows and publishes them per tile;
GEMM2 work waits only for the GEMM1 tile that feeds it. Used on instances whose capacity is in
mega_moe_config.LARGE_M_MTPRS.
"""

import functools
import hashlib
from enum import IntEnum
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.shmem as ms
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.rocdl import cvt_pk_f32_fp8, ds_bpermute
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_gfx_runtime, get_lds_capacity_bytes
from aiter.utility import dtypes

from .. import communication_ops_utils as comm_ops

# The combine accumulation uses the buffer instruction's SGPR soffset field, which the
# copy-atom API does not expose, so it keeps raw buffer loads and stores.
from ..buffer_ops import buffer_load, buffer_store, create_buffer_resource_from_addr
from ..flydsl_dispatch_combine_intranode_op import (
    FlyDSLDispatchCombineConfig,
    FlyDSLDispatchCombineIntraNodeOp,
    _zeroed_sym,
    build_p2p_table,
    group_major_capacity,
)
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import kStages
from ..tensor_shim import (
    _preload_compiled,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
    torch_stream,
)
from .dispatch import (
    _dispatch_dtype,
    _increment_i32,
    _validate_dispatch_capacity,
    _wave_inclusive_scan_i32,
    _wave_reduce_max_i32,
    gemm1_output_buffers,
)
from .gemm1 import _LdsF32View, build_fused_gemm1
from .gemm2 import (
    _resolve_g2_knobs,
    a_scale_lds_rounds,
    gemm2_compute_u128,
    gemm2_compute_v2,
    gemm2_u128_prefetch,
    issue_a_fold_rows_dt,
    issue_a_load_lds_dt,
    issue_a_scale_lds_dt,
    u128_a_scale_bytes,
    u128_pf_words,
)
from .gemm_util import situv2_name_suffix
from .mega_moe_config import (
    FUSED_QUANTS,
    GFX950_CUS,
    K26_INTER_DIM,
    K26_MODEL_DIM,
    LARGE_M_MIN_TOKENS,
    MegaMoEConfig,
    fused_limit_violation,
    fused_quant,
    large_m_bf16_fit_skip_pad,
    large_m_bf16_wire,
    large_m_buckets,
    large_m_cu_fit,
    large_m_layout_mtpr,
    large_m_post_norm,
    large_m_runtime_knobs,
    select_fused_config,
    v41_flash_ep8_short_decode,
)
from .mega_moe_fused_gemm import (
    AddrBuffer,
    load_at,
    store_at,
)
from .scatter_epilog import (
    _SC0_SC1_CACHE,
    ScatterMeta,
    _gemm2_lds_bytes,
    p2p_scatter_epilog,
    p2p_stage_group,
    scatter_row_nbytes,
)

__all__ = ["LargeMRuntime"]
from .quant import _get_launcher as _get_quant_launcher
from .quant import pack_mx_fp4_group, pack_mx_fp8_group, per_1x32_mx_quant
from .shared_expert import (
    dense_gate_up_ksplit,
    make_shared_gemm1,
    make_shared_gemm2,
    shared_ksplits,
    shared_lds_bytes,
)
from .weights import (
    check_bindable,
    check_forward_inputs,
    contiguous_weights,
    shared_in_limit_violation,
    weight_spec,
)

# GEMM1 K splits of the large-input kernel's shared expert (its preload builds each a model_dim takes, shared_ksplits):
# the dense tuned gate_up kernels' splits the tiles reproduce (the decode split-K GEMM's 2, 4 and 5 up to 512 rows
# too); another runs unsplit.
LARGE_SHARED_KSPLITS = (1, 2, 4, 5)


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
    ROW_ARRIVED = 49
    P2P_ROW_ARRIVED = 50
    TILE_ORDER = 51
    ALL_COUNTS = 52
    P2P_ALL_COUNTS = 53
    QUANT_ROWS = 54


DISPATCH_TABLE_SIZE = max(DispatchSlot) + 1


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
    rank,
    payload_chunk_rows,
    dispatch_blocks,
    payload_min_blocks,
    payload_small=None,
    unroll=False,
    payload_max_blocks=0,
    exact_chunks=False,
):
    local_hist = AddrBuffer(addr_local_hist)
    chunk_counts = AddrBuffer(addr_chunk_counts)
    block_counts = AddrBuffer(addr_block_counts)
    active_payload_blocks = fx.Int32(0)
    max_blocks = fx.Int32(dispatch_blocks // fz_npes)
    if const_expr(payload_max_blocks > 0):
        max_blocks = fx.Int32(min(int(payload_max_blocks), dispatch_blocks // fz_npes))
    max_source_counts = []
    destination_rows = []
    total_rows = fx.Int32(0)
    for destination in range_constexpr(fz_npes):
        max_source_count = fx.Int32(0)
        rows = fx.Int32(0)
        if const_expr(unroll):
            # All loads of the destination in flight at once (a dynamic loop waits for each).
            for chunk in range_constexpr((fz_epr + 63) // 64):
                local_expert = lane + fx.Int32(chunk * 64)
                valid = local_expert < fx.Int32(fz_epr)
                ge = fx.Int32(destination * fz_epr) + valid.select(
                    local_expert, fx.Int32(0)
                )
                source_count = valid.select(
                    load_at(local_hist, ge, fx.Int32, 1), fx.Int32(0)
                )
                max_source_count = (source_count > max_source_count).select(
                    source_count, max_source_count
                )
                rows = rows + source_count
        else:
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
            # exact_chunks: the task rounds are the chunks the largest count needs; the producers stay at least 4.
            active_blocks = (chunks > fx.Int32(4)).select(chunks, fx.Int32(4))
            if const_expr(not exact_chunks):
                chunks = active_blocks
            store_at(chunks, chunk_counts, fx.Int32(destination))
            # A remote destination with at least twice the average rows (skewed routing) gets
            # proportionally more producers, so its link is not limited by four CTAs.
            scaled_rows = destination_rows[destination] * fx.Int32(fz_npes)
            skewed = (rank != fx.Int32(destination)) & (
                scaled_rows >= total_rows * fx.Int32(2)
            )
            boost = (scaled_rows * fx.Int32(4) + total_rows - fx.Int32(1)) // (
                (total_rows > fx.Int32(0)).select(total_rows, fx.Int32(1))
            )
            active_blocks = (skewed & (boost > active_blocks)).select(
                boost, active_blocks
            )
            if const_expr(payload_min_blocks > 0):
                # A destination's payload tasks are per expert: more producers than chunks split its experts.
                min_blocks = fx.Int32(payload_min_blocks)
                if const_expr(payload_small is not None):
                    # The source rank's own route count: a sender-local choice, the destinations wait on row stamps.
                    min_blocks = (total_rows <= fx.Int32(payload_small[1])).select(
                        fx.Int32(payload_small[0]), min_blocks
                    )
                active_blocks = (active_blocks > min_blocks).select(
                    active_blocks, min_blocks
                )
            active_blocks = (active_blocks < max_blocks).select(
                active_blocks, max_blocks
            )
            store_at(active_blocks, block_counts, fx.Int32(destination))
            active_payload_blocks = active_payload_blocks + active_blocks
    if lane == fx.Int32(0):
        store_at(active_payload_blocks, AddrBuffer(addr_active_blocks), fx.Int32(0))


@flyc.jit
def _store_expert_metadata(
    addr_sorted_expert,
    addr_tile_row_base,
    addr_srcmap,
    ge,
    local_row_base,
    total_count,
    num_tiles,
    padded_rows,
    *,
    fz_tile_m,
    invalid_source,
):
    sorted_expert = AddrBuffer(addr_sorted_expert)
    tile_row_base = AddrBuffer(addr_tile_row_base)
    srcmap = AddrBuffer(addr_srcmap)
    base_tile = local_row_base // fx.Int32(fz_tile_m)
    for tile in range(fx.Int32(0), num_tiles, 1):
        metadata_index = base_tile + tile
        store_at(ge, sorted_expert, metadata_index)
        store_at(
            local_row_base + tile * fx.Int32(fz_tile_m), tile_row_base, metadata_index
        )
    padding = padded_rows - total_count
    for pad in range(fx.Int32(0), padding, 1):
        store_at(fx.Int32(invalid_source), srcmap, local_row_base + total_count + pad)


def _token_row(addr, unit_i32=4):
    """A token row at ``addr`` as units of unit_i32 dwords: unit ``lane + 64 c`` is lane ``lane``'s of column block c.

    A column block is 64 units: 1 KiB of an FP8 row (dwordx4 units), 1024 values of an FP4 row (dwordx2 units).
    """
    return ptr_buf_tensor(addr, fx.Int32, unit_elems=unit_i32)


def _row_block_split(fz_n_i32, fz_unit_i32):
    """(whole 64-lane column blocks of a token row, lanes of its partial last block (0: none)) for the batched row
    copies; Kimi-K3's 3584-value rows end in a half block."""
    full, rest = divmod(fz_n_i32, 64 * fz_unit_i32)
    assert rest % fz_unit_i32 == 0, "a token row must tile by the lanes' column units"
    return full, rest // fz_unit_i32


def _load_row_tail(source_row, lane, row_blocks, row_tail, fz_unit_i32):
    """The load of a token row's partial last column block (_row_block_split): the lanes past row_tail load its last
    lane's units, which the stores skip."""
    tail_lane = (lane < fx.Int32(row_tail)).select(lane, fx.Int32(row_tail - 1))
    return buf_copy_load(
        source_row, tail_lane + fx.Int32(row_blocks * 64), unit_elems=fz_unit_i32
    )


@flyc.jit
def _copy_token_row(source_rsrc, destination_rsrc, lane, *, fz_safe_end_i32, fz_n_i32):
    assert fz_n_i32 % 4 == 0, "a token row is copied in dwordx4 units"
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
    *,
    system_release=True,
    known_ready_order=None,
):
    """Count this chunk into the destination tiles it covers. When the destination's plan enabled ready
    order, the chunk that completes a tile appends the tile to its ready queue (completion order).
    known_ready_order: the destination plan's ready-order flag, already loaded (None: load it here).
    """
    if row_end > row_begin:
        if const_expr(system_release):
            comm_ops.fence_system_release()
        else:
            # The chunk's peer stores target the uncached symmetric heap and every wave drained them before the
            # barrier, so they are visible to the destination already: order them at workgroup scope only.
            comm_ops.fence_release(fx.rocdl.SyncScope.WorkgroupOneAs)
        remote_tile_ready = load_at(AddrBuffer(p_tile_ready), destination, fx.Int64, 1)
        remote_tail = load_at(AddrBuffer(p_ready_tail), destination, fx.Int64, 1)
        if const_expr(known_ready_order is None):
            ready_order = load_at(AddrBuffer(remote_tail), fx.Int32(1), fx.Int32, 1)
        else:
            ready_order = known_ready_order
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


def _count_tag(expected, parity, npes):
    # Launch tag of a count word (bits 16-30): the launch epoch (as payload_epoch), the same on every rank and new
    # every launch (`expected` alone repeats across the two parities); never 0, so a cleared word never matches.
    epoch = (fx.Int32(expected) // fx.Int32(npes)) * fx.Int32(2) - fx.Int32(parity)
    return (epoch & fx.Int32(0x3FFF)) | fx.Int32(0x4000)


@flyc.jit
def _spin_tagged_counts(a_bc, indices, tag):
    """Counts (low 16 bits) of the count words at `indices`, once every one carries `tag`; all loads in flight."""
    addrs = [fx.Int64(a_bc) + fx.Int64(index) * fx.Int64(4) for index in indices]

    def _load_all():
        words = [fx.Int32(comm_ops.load_i32_acquire(addr)) for addr in addrs]
        late = fx.Int32(0)
        for word in words:
            late = late | ((word >> fx.Int32(16)) ^ tag)
        return Vec.from_elements(words, fx.Int32), late

    words, late = _load_all()
    while late != fx.Int32(0):
        words, late = _load_all()
    return [words[i] & fx.Int32(0xFFFF) for i in range_constexpr(len(indices))]


def _bf16_decode_tile(expected, rows, first, skew):
    """Pack the rank-local header count and tile classes for Flash decode.

    Bits 0..15 are the header count, 16..19 the GEMM1 mode and 20..24 / 25..29
    the classes of the two GEMM2 blocks. On the 128-row walk only the first
    class is used. The plan knows the exact number of remaining expert rows
    before any header arrives.
    """
    more = rows > fx.Int32(128)
    tiny = rows <= fx.Int32(16)
    half = rows <= fx.Int32(64)
    tail = rows <= fx.Int32(80)
    fold = more & (rows <= fx.Int32(144))

    # Same modes as _g1_mode_batched. A folded stripe also publishes its tail.
    groups = (rows + fx.Int32(15)) >> fx.Int32(4)
    mode = (groups < fx.Int32(8)).select(groups + fx.Int32(2), fx.Int32(1))
    mode = (skew & (more | ~first)).select(fx.Int32(6), mode)
    mode = fold.select(fx.Int32(3), mode)
    mode = half.select(fx.Int32(5), mode)
    mode = (rows <= fx.Int32(32)).select(fx.Int32(2), mode)
    mode = tiny.select(first.select(fx.Int32(10), fx.Int32(4)), mode)

    # GEMM2 flags are skip (1), fold (2), stream W2 (4), 128 rows (8)
    # and 16 rows (16). A tail folded across tiles is separate on the 128-row walk.
    lo = (first & tail).select(fx.Int32(4), fx.Int32(0))
    lo = (tail & ~half).select(lo | fx.Int32(2), lo)
    lo = (skew & ~tail).select(fx.Int32(8), lo)
    lo = tiny.select((first | skew).select(fx.Int32(16), fx.Int32(1)), lo)
    hi = tail.select(fx.Int32(1), fold.select(fx.Int32(6), fx.Int32(4)))
    return (
        expected | (mode << fx.Int32(16)) | (lo << fx.Int32(20)) | (hi << fx.Int32(25))
    )


@flyc.jit
def _plan_tiles(
    first,
    stop,
    step,
    counts,
    num_tiles,
    row_base,
    ge,
    total,
    tile_m,
    a_tile_order,
    a_tile_ready,
    a_tile_expected,
    a_tile_expected_shared,
    a_se,
    a_trb,
    a_sm,
    *,
    fz_npes,
    fz_tile_m,
    payload_chunk_rows,
    gate_new,
    g2_skip_bm,
    g2_fold_mark,
    bf16_decode=False,
    src_plan=False,
    tiny_order=None,
):
    """_plan_expert_slice's per-tile entries (plan_spread): every lane holds its expert's counts and takes tiles
    first, first + step, ... of that expert, so an expert's tiles are written `step` per iteration.
    """
    base_tile = row_base // tile_m
    claim_base = base_tile
    if const_expr(tiny_order is not None):
        # Stable partition of experts, not individual tiles: both GEMMs keep any folded pair together.
        prior, tail = tiny_order
        claim_base = (total <= fx.Int32(16)).select(tail + prior, base_tile - prior)
    chunk = fx.Int32(payload_chunk_rows)
    for t_it in range(fx.Int32(0), stop, step):
        tile = t_it + first
        if tile < num_tiles:
            tile_lo = tile * tile_m
            tile_hi = tile_lo + tile_m
            expected_chunks = fx.Int32(1)
            sender_prefix = fx.Int32(0)
            for source in range_constexpr(fz_npes):
                source_count = counts[source]
                starts_inside = (
                    (source_count > fx.Int32(0))
                    & (sender_prefix > tile_lo)
                    & (sender_prefix < tile_hi)
                )
                expected_chunks = expected_chunks + starts_inside.select(
                    fx.Int32(1), fx.Int32(0)
                )
                last_k = (source_count > fx.Int32(0)).select(
                    (source_count - fx.Int32(1)) // chunk, fx.Int32(0)
                )
                below = tile_lo - sender_prefix
                first_k = (below >= fx.Int32(0)).select(
                    below // chunk + fx.Int32(1), fx.Int32(1)
                )
                above = tile_hi - fx.Int32(1) - sender_prefix
                top_k = (above >= fx.Int32(0)).select(above // chunk, fx.Int32(-1))
                top_k = (top_k < last_k).select(top_k, last_k)
                inside = top_k - first_k + fx.Int32(1)
                expected_chunks = expected_chunks + (inside > fx.Int32(0)).select(
                    inside, fx.Int32(0)
                )
                sender_prefix = sender_prefix + source_count
            tile_index = base_tile + tile
            if const_expr(a_tile_order is not None):
                run_starts = [fx.Int32(0)]
                run_prefix = fx.Int32(0)
                for source in range_constexpr(fz_npes - 1):
                    run_prefix = run_prefix + counts[source]
                    run_start = (run_prefix + fx.Int32(fz_tile_m - 1)) // tile_m
                    run_starts.append(
                        (run_start < num_tiles).select(run_start, num_tiles)
                    )
                run_starts.append(num_tiles)
                run_base = fx.Int32(0)
                run_index = fx.Int32(0)
                for source in range_constexpr(1, fz_npes):
                    inside_run = run_starts[source] <= tile
                    run_base = inside_run.select(run_starts[source], run_base)
                    run_index = inside_run.select(fx.Int32(source), run_index)
                depth = tile - run_base
                position = fx.Int32(0)
                for source in range_constexpr(fz_npes):
                    run_tiles = run_starts[source + 1] - run_starts[source]
                    position = position + (run_tiles < depth).select(run_tiles, depth)
                    position = position + (
                        (run_tiles > depth) & (fx.Int32(source) < run_index)
                    ).select(fx.Int32(1), fx.Int32(0))
                position = (num_tiles >= fx.Int32(8)).select(position, tile)
                if const_expr(gate_new is not None):
                    position = gate_new.select(position, tile)
                store_at(tile_index, AddrBuffer(a_tile_order), claim_base + position)
            if const_expr(not src_plan):
                store_at(fx.Int32(0), AddrBuffer(a_tile_ready), tile_index)
            local_expected = expected_chunks
            if const_expr(bf16_decode):
                local_expected = _bf16_decode_tile(
                    expected_chunks, total - tile_lo, tile == fx.Int32(0), gate_new
                )
            store_at(local_expected, AddrBuffer(a_tile_expected), tile_index)
            store_at(expected_chunks, AddrBuffer(a_tile_expected_shared), tile_index)
            store_at(ge, AddrBuffer(a_se), tile_index)
            store_at(tile_lo + row_base, AddrBuffer(a_trb), tile_index)
            if const_expr(g2_skip_bm > 0):
                for block in range_constexpr(fz_tile_m // g2_skip_bm):
                    real_row = tile_lo + fx.Int32(block * g2_skip_bm)
                    if real_row < total:
                        store_at(fx.Int32(0), AddrBuffer(a_sm), row_base + real_row)
                        if const_expr(g2_fold_mark > 0):  # noqa: SIM102
                            if real_row + fx.Int32(g2_fold_mark) < total:
                                store_at(
                                    fx.Int32(0),
                                    AddrBuffer(a_sm),
                                    row_base + real_row + fx.Int32(g2_fold_mark),
                                )


@flyc.jit
def _plan_expert_slice(
    a_bc,
    p_mb,
    a_se,
    a_trb,
    a_sm,
    a_nv,
    a_max_expert_tiles,
    a_ready_tail,
    a_tile_ready,
    a_tile_expected,
    a_tile_expected_shared,
    a_expert_tile_end,
    lane,
    wave,
    *,
    num_waves,
    fz_npes,
    fz_epr,
    fz_mtpr,
    rank,
    fz_tile_m,
    payload_chunk_rows,
    g2_skip_bm=0,
    hoist_loads=False,
    count_tag=None,
    g2_fold_mark=0,
    a_tile_order=None,
    src_plan=False,
    gate=None,
    spread=False,
    wave_headers=False,
    tiny_last=False,
    bf16_decode=False,
):
    """emit_dispatch_plan's per-expert plan for wave `wave`'s slice of the local experts.

    gate = (min_tiles, big_rows, spare head address) (sched_gate): the plan picks this launch's GEMM1 schedule, word
    1 of a_max_expert_tiles: 1 (claims by XCD and n-tile, a_tile_order's arrival order) when the largest expert holds
    at least 1/8 of the m-tiles (1/gate[3] when set) and at least min_tiles of them, or the rank holds at least big_rows
    rows; else 0 (the base schedule: index order within each expert and the spare claim head past any work).

    a_tile_order (ordered_claim): also writes the m-tile of every claim position. An expert's sorted rows are its
    sources' buckets one after the other while the ordered row senders of every source walk their buckets together,
    so the expert's tiles complete round-robin over the sources: an expert of at least 8 tiles is claimed in that
    order (tile a of each source's run of tiles in turn), a smaller one in index order. With tiny_last, experts
    of at most 16 rows come last in the claim order only: the physical rows and headers stay in expert order.

    Every wave sums the padded rows of the experts before its slice itself (no cross-wave exchange), and the
    payload chunks each tile waits for are counted in registers rather than by read-modify-write chains.
    """
    slice_experts = ceildiv(fz_epr, num_waves)
    assert slice_experts <= 64
    r_bc = AddrBuffer(a_bc)
    tile_m = fx.Int32(fz_tile_m)

    slice_begin = wave * fx.Int32(slice_experts)
    if const_expr(count_tag is not None):
        # Every count word this wave reads (the prefix chunks', then its slice's), spun on together until each
        # carries this launch's tag; _expert_counts then takes them from the list.
        assert hoist_loads
        tag_index = []
        for expert_chunk in range_constexpr((fz_epr + 63) // 64):
            chunk_expert = fx.Int32(expert_chunk * 64) + lane
            safe = (chunk_expert < fx.Int32(fz_epr)).select(chunk_expert, fx.Int32(0))
            tag_index += [
                fx.Int32(source * fz_epr) + safe for source in range_constexpr(fz_npes)
            ]
        slice_expert = slice_begin + lane
        slice_safe = (
            (lane < fx.Int32(slice_experts)) & (slice_expert < fx.Int32(fz_epr))
        ).select(slice_expert, fx.Int32(0))
        # Alternate the first source between peers 0 and 4 so neighboring
        # experts spread BF16 writes across the links. Use the same order
        # for the counts and the row-base pointers below.
        if const_expr(bf16_decode):
            shift = (slice_safe & fx.Int32(1)) * fx.Int32(4)
        tag_index += [
            (
                (fx.Int32(source) ^ shift) * fx.Int32(fz_epr)
                if bf16_decode
                else fx.Int32(source * fz_epr)
            )
            + slice_safe
            for source in range_constexpr(fz_npes)
        ]
        tagged = _spin_tagged_counts(a_bc, tag_index, count_tag)

    def _expert_counts(local_expert, valid_expert, words=None):
        safe_expert = valid_expert.select(local_expert, fx.Int32(0))
        source_counts = []
        total_count = fx.Int32(0)
        for source in range_constexpr(fz_npes):
            if const_expr(words is None):
                source_count = load_at(
                    r_bc, fx.Int32(source * fz_epr) + safe_expert, fx.Int32, 1
                )
            else:
                source_count = words[source]
            source_count = valid_expert.select(source_count, fx.Int32(0))
            source_counts.append(source_count)
            total_count = total_count + source_count
        return source_counts, total_count

    if const_expr(hoist_loads):
        # The slice's own counts and the peers' row-base pointers go out with the prefix loads below: one
        # memory round trip instead of three.
        slice_expert = slice_begin + lane
        slice_counts = _expert_counts(
            slice_expert,
            (lane < fx.Int32(slice_experts)) & (slice_expert < fx.Int32(fz_epr)),
            None if count_tag is None else tagged[-fz_npes:],
        )
        remote_bases = [
            load_at(
                AddrBuffer(p_mb),
                (fx.Int32(source) ^ shift) if bf16_decode else fx.Int32(source),
                fx.Int64,
                1,
            )
            for source in range(fz_npes)
        ]
    row_carry = fx.Int32(0)
    row_total = fx.Int32(0)
    max_expert_tiles = fx.Int32(0)
    for expert_chunk in range_constexpr((fz_epr + 63) // 64):
        local_expert = fx.Int32(expert_chunk * 64) + lane
        valid_expert = local_expert < fx.Int32(fz_epr)
        _, total_count = _expert_counts(
            local_expert,
            valid_expert,
            (
                None
                if count_tag is None
                else tagged[expert_chunk * fz_npes : (expert_chunk + 1) * fz_npes]
            ),
        )
        num_tiles = (total_count + fx.Int32(fz_tile_m - 1)) // tile_m
        padded_rows = num_tiles * tile_m
        before = (local_expert < slice_begin).select(padded_rows, fx.Int32(0))
        row_carry = row_carry + fx.Int32(
            fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(before, lane), 63)
        )
        row_total = row_total + fx.Int32(
            fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(padded_rows, lane), 63)
        )
        chunk_max = _wave_reduce_max_i32(num_tiles, lane)
        max_expert_tiles = (chunk_max > max_expert_tiles).select(
            chunk_max, max_expert_tiles
        )
        if const_expr(tiny_last):
            # One lane per expert, using the counts already loaded for the row prefix. Each set bit
            # represents exactly one tile; neither empty experts nor tails of larger experts count.
            assert fz_epr <= 64 and spread and a_tile_order is not None
            tiny = (total_count > fx.Int32(0)) & (total_count <= fx.Int32(16))
            # FlyDSL 0.6 has no high-level wave ballot; use the same wave64 mask as the header scan.
            tiny_mask = fx.Int64(rocdl.ballot(T.i64, tiny))

    def _gate_new():
        den = (gate[3] if len(gate) > 3 else 0) or 8
        return (
            (max_expert_tiles * fx.Int32(den * fz_tile_m) >= row_total)
            & (max_expert_tiles >= fx.Int32(gate[0]))
        ) | (row_total >= fx.Int32(gate[1]))

    local_expert = slice_begin + lane
    valid_expert = (lane < fx.Int32(slice_experts)) & (local_expert < fx.Int32(fz_epr))
    if const_expr(hoist_loads):
        source_counts, total_count = slice_counts
    else:
        source_counts, total_count = _expert_counts(local_expert, valid_expert)
    num_tiles = (total_count + fx.Int32(fz_tile_m - 1)) // tile_m
    padded_rows = num_tiles * tile_m
    local_row_base = (
        row_carry + _wave_inclusive_scan_i32(padded_rows, lane) - padded_rows
    )
    ge = rank * fx.Int32(fz_epr) + local_expert
    sender_prefix = fx.Int32(0)
    for source in range_constexpr(fz_npes):
        if const_expr(not src_plan):  # noqa: SIM102
            if valid_expert:
                if const_expr(hoist_loads):
                    remote_my_base = remote_bases[source]
                else:
                    remote_my_base = load_at(
                        AddrBuffer(p_mb), fx.Int32(source), fx.Int64, 1
                    )
                store_at(local_row_base + sender_prefix, AddrBuffer(remote_my_base), ge)
        sender_prefix = sender_prefix + source_counts[source]

    if const_expr(spread):
        t_slots = 1 << max(slice_experts - 1, 1).bit_length()
        t_slot = lane & fx.Int32(t_slots - 1)

        def _spread(value):
            out = fx.Int32(0)
            for slot in range_constexpr(slice_experts):
                out = (t_slot == fx.Int32(slot)).select(
                    fx.Int32(fx.rocdl.readlane(T.i32, value, slot)), out
                )
            return out

        t_tiles = valid_expert.select(num_tiles, fx.Int32(0))
        tiny_order = None
        if const_expr(tiny_last):
            # Subtract earlier tiny experts from the prefix and append them in slot order.
            slot = (slice_begin + t_slot) & fx.Int32(63)
            lower = (fx.Int64(1) << fx.Int64(slot)) - fx.Int64(1)
            prior = fx.Int32(fx.math.ctpop(tiny_mask & lower))
            tail = row_total // tile_m - fx.Int32(fx.math.ctpop(tiny_mask))
            tiny_order = (prior, tail)
        _plan_tiles(
            lane // fx.Int32(t_slots),
            fx.Int32(
                fx.rocdl.readfirstlane(T.i32, _wave_reduce_max_i32(t_tiles, lane))
            ),
            64 // t_slots,
            [
                _spread(valid_expert.select(count, fx.Int32(0)))
                for count in source_counts
            ],
            _spread(t_tiles),
            _spread(local_row_base),
            _spread(ge),
            _spread(valid_expert.select(total_count, fx.Int32(0))),
            tile_m,
            a_tile_order,
            a_tile_ready,
            a_tile_expected,
            a_tile_expected_shared,
            a_se,
            a_trb,
            a_sm,
            fz_npes=fz_npes,
            fz_tile_m=fz_tile_m,
            payload_chunk_rows=payload_chunk_rows,
            gate_new=_gate_new() if gate is not None else None,
            g2_skip_bm=g2_skip_bm,
            g2_fold_mark=g2_fold_mark,
            bf16_decode=bf16_decode,
            src_plan=src_plan,
            tiny_order=tiny_order,
        )
        if valid_expert:
            store_at(
                (local_row_base + padded_rows) // tile_m,
                AddrBuffer(a_expert_tile_end),
                local_expert,
            )
    elif valid_expert:
        base_tile = local_row_base // tile_m
        chunk = fx.Int32(payload_chunk_rows)
        for tile in range(fx.Int32(0), num_tiles, 1):
            # One payload chunk per tile, plus one per chunk start inside it (a source's first row or a
            # payload_chunk_rows step into a source) that is not the tile's first row.
            tile_lo = tile * tile_m
            tile_hi = tile_lo + tile_m
            expected_chunks = fx.Int32(1)
            sender_prefix = fx.Int32(0)
            for source in range_constexpr(fz_npes):
                source_count = source_counts[source]
                starts_inside = (
                    (source_count > fx.Int32(0))
                    & (sender_prefix > tile_lo)
                    & (sender_prefix < tile_hi)
                )
                expected_chunks = expected_chunks + starts_inside.select(
                    fx.Int32(1), fx.Int32(0)
                )
                # Chunk starts sender_prefix + k * chunk for 1 <= k <= last_k, counted strictly inside the tile.
                last_k = (source_count > fx.Int32(0)).select(
                    (source_count - fx.Int32(1)) // chunk, fx.Int32(0)
                )
                below = tile_lo - sender_prefix
                first_k = (below >= fx.Int32(0)).select(
                    below // chunk + fx.Int32(1), fx.Int32(1)
                )
                above = tile_hi - fx.Int32(1) - sender_prefix
                top_k = (above >= fx.Int32(0)).select(above // chunk, fx.Int32(-1))
                top_k = (top_k < last_k).select(top_k, last_k)
                inside = top_k - first_k + fx.Int32(1)
                expected_chunks = expected_chunks + (inside > fx.Int32(0)).select(
                    inside, fx.Int32(0)
                )
                sender_prefix = sender_prefix + source_count
            tile_index = base_tile + tile
            if const_expr(a_tile_order is not None):
                run_starts = [fx.Int32(0)]
                run_prefix = fx.Int32(0)
                for source in range_constexpr(fz_npes - 1):
                    run_prefix = run_prefix + source_counts[source]
                    run_start = (run_prefix + fx.Int32(fz_tile_m - 1)) // tile_m
                    run_starts.append(
                        (run_start < num_tiles).select(run_start, num_tiles)
                    )
                run_starts.append(num_tiles)
                run_base = fx.Int32(0)
                run_index = fx.Int32(0)
                for source in range_constexpr(1, fz_npes):
                    inside_run = run_starts[source] <= tile
                    run_base = inside_run.select(run_starts[source], run_base)
                    run_index = inside_run.select(fx.Int32(source), run_index)
                depth = tile - run_base
                position = fx.Int32(0)
                for source in range_constexpr(fz_npes):
                    run_tiles = run_starts[source + 1] - run_starts[source]
                    position = position + (run_tiles < depth).select(run_tiles, depth)
                    position = position + (
                        (run_tiles > depth) & (fx.Int32(source) < run_index)
                    ).select(fx.Int32(1), fx.Int32(0))
                position = (num_tiles >= fx.Int32(8)).select(position, tile)
                if const_expr(gate is not None):
                    position = _gate_new().select(position, tile)
                store_at(tile_index, AddrBuffer(a_tile_order), base_tile + position)
            if const_expr(not src_plan):
                store_at(fx.Int32(0), AddrBuffer(a_tile_ready), tile_index)
            store_at(expected_chunks, AddrBuffer(a_tile_expected), tile_index)
            store_at(expected_chunks, AddrBuffer(a_tile_expected_shared), tile_index)
            store_at(ge, AddrBuffer(a_se), tile_index)
            store_at(tile_lo + local_row_base, AddrBuffer(a_trb), tile_index)
        store_at(
            (local_row_base + padded_rows) // tile_m,
            AddrBuffer(a_expert_tile_end),
            local_expert,
        )
        if const_expr(g2_skip_bm > 0):
            # GEMM2 skips an m-block whose first srcmap row is padding before its payload lands, so the first
            # row of every real m-block must not keep a padding entry of an earlier launch: mark it real now
            # (the payload, sent only after this plan publishes, overwrites it).
            for real_row in range(fx.Int32(0), total_count, fx.Int32(g2_skip_bm)):
                store_at(fx.Int32(0), AddrBuffer(a_sm), local_row_base + real_row)
                if const_expr(g2_fold_mark > 0):  # noqa: SIM102
                    # GEMM2 folds an m-block whose row g2_fold_mark is padding into its expert's previous one.
                    if real_row + fx.Int32(g2_fold_mark) < total_count:
                        store_at(
                            fx.Int32(0),
                            AddrBuffer(a_sm),
                            local_row_base + real_row + fx.Int32(g2_fold_mark),
                        )
    # The whole wave writes each expert's padding srcmap rows (fewer than tile_m, contiguous): the expert's own
    # lane storing them one by one, up to tile_m - 1 stores, was the longest part of the plan.
    pad_end = valid_expert.select(local_row_base + padded_rows, fx.Int32(0))
    pad_rows = valid_expert.select(padded_rows - total_count, fx.Int32(0))
    for slot in range_constexpr(slice_experts):
        e_end = fx.Int32(fx.rocdl.readlane(T.i32, pad_end, slot))
        e_rows = fx.Int32(fx.rocdl.readlane(T.i32, pad_rows, slot))
        for r0 in range_constexpr(0, fz_tile_m, 64):
            if lane + fx.Int32(r0) < e_rows:
                store_at(
                    fx.Int32(fz_npes * fz_mtpr),
                    AddrBuffer(a_sm),
                    e_end - e_rows + lane + fx.Int32(r0),
                )

    if (wave == fx.Int32(0)) & (lane == fx.Int32(0)):
        store_at(row_total, AddrBuffer(a_nv), fx.Int32(0))
        store_at(max_expert_tiles, AddrBuffer(a_max_expert_tiles), fx.Int32(0))
        ready_order = (max_expert_tiles * fx.Int32(8 * fz_tile_m) >= row_total).select(
            fx.Int32(1), fx.Int32(0)
        )
        if const_expr(wave_headers):
            # Header waves publish tile counters, never queue entries. This choice is EP-wide,
            # including a peer which runs the shared expert and uses the regular payload tasks.
            ready_order = fx.Int32(0)
        store_at(fx.Int32(0), AddrBuffer(a_ready_tail), fx.Int32(0))
        store_at(ready_order, AddrBuffer(a_ready_tail), fx.Int32(1))
        if const_expr(gate is not None):
            store_at(
                _gate_new().select(fx.Int32(1), fx.Int32(0)),
                AddrBuffer(a_max_expert_tiles),
                fx.Int32(1),
            )
            store_at(
                _gate_new().select(fx.Int32(0), fx.Int32(1 << 28)),
                AddrBuffer(gate[2]),
                fx.Int32(0),
            )


def _tokens_ordered(tokens, big_tokens):
    """1 from big_tokens tokens; (lo, hi, big): also from lo to hi tokens (gate_order_tokens)."""
    if isinstance(big_tokens, tuple):
        lo, hi, big = big_tokens
        take = ((tokens >= fx.Int32(lo)) & (tokens <= fx.Int32(hi))) | (
            tokens >= fx.Int32(big)
        )
        return take.select(fx.Int32(1), fx.Int32(0))
    return (tokens >= fx.Int32(big_tokens)).select(fx.Int32(1), fx.Int32(0))


# fmt: off
@flyc.jit
def emit_early_counts(*, num_waves, fz_npes, fz_epr, fz_total_experts, rank, addr_disp, parity, expected, dispatch_blocks,
    payload_chunk_rows, payload_min_blocks, payload_small, payload_max_blocks, lds_pool_ptr, gate, count_parity=False,
    broadcast=None, choice=None, exact_chunks=False, skew_den=0, lds_hist=None, geo=None):
# fmt: on
    """The last histogram producer CTA, past the epoch gate (early_counts): the source's histogram is complete, so it
    stores the tagged count words to every destination (emit_dispatch_plan's transposition), sizes the payload
    geometry (_configure_payload_geometry's values), makes emit_ordered_choice's choice, and publishes the pair order
    and then the launch gate (`gate` = (address, epoch)).

    Each wave reduces one destination's histogram row (its largest count, its rows, its tiles) into LDS words; after
    one barrier the last wave's first lane, which sends no counts, derives the geometry and the choice from them,
    writes them back and publishes. choice = (tile rows, min_tiles, big_tokens, tokens, presend_all).
    count_parity (free_launch): the count words of a launch go to its parity's half of the matrix.
    broadcast = (address, epoch) of the owner's clear word (source_plan): once it is set, also the whole histogram to
    row `rank` of every rank's ALL_COUNTS (parity halves), after the launch gate is published.

    The launch gate does not wait for the owner's rank-local clears: every CTA reads what they clear (claim heads,
    completion counters, the combine generation) only after this rank's plan, which the owner runs after them.
    """
    assert fz_npes <= num_waves, "one destination a wave"
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(int(i)), fx.Int64, 1)

    a_lh = dp(DispatchSlot.LOCAL_HIST)
    p_bc = dp(DispatchSlot.P2P_COUNT_MATRIX)
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    last = (num_waves - 1) * 64
    stats = fx.recast_iter(fx.Int32, lds_pool_ptr) + 32
    tag = _count_tag(expected, parity, fz_npes)
    # The histogram RMWs of every producer are complete (this CTA's group_done RMW was the last).
    if const_expr(lds_hist is None):
        comm_ops.fence_agent_acquire()

    def _hist(i):
        if const_expr(lds_hist is not None):
            return fx.Int32(fx.ptr_load(lds_hist + i, result_type=T.i32))
        return load_at(AddrBuffer(a_lh), i, fx.Int32, 1)

    # One histogram word a thread and round; every load is issued before the stores (the last wave stores nothing).
    sends = []
    for first in range_constexpr(0, fz_total_experts, last):
        is_sender = tid < fx.Int32(min(last, fz_total_experts - first))
        ge = is_sender.select(tid + fx.Int32(first) if first else tid, fx.Int32(0))
        word = _hist(ge) | (tag << fx.Int32(16))
        remote_row = load_at(AddrBuffer(p_bc), ge // fx.Int32(fz_epr), fx.Int64, 1) + fx.Int64(rank * fx.Int32(fz_epr * 4))
        if const_expr(count_parity):
            remote_row = remote_row + fx.Int64(parity) * fx.Int64(fz_npes * fz_epr * 4)
        sends.append((is_sender, ge, word, remote_row))
    peers = []
    if const_expr(broadcast is not None):
        p_all = dp(DispatchSlot.P2P_ALL_COUNTS)
        for peer in range_constexpr(fz_npes):
            peers.append(
                load_at(AddrBuffer(p_all), fx.Int32(peer), fx.Int64, 1)
                + fx.Int64(rank * fx.Int32(fz_total_experts * 4))
                + fx.Int64(parity) * fx.Int64(fz_npes * fz_total_experts * 4)
            )
    # This wave's destination: its largest count, its rows and (choice) its tiles were every source to send as much.
    has_destination = warp < fx.Int32(fz_npes)
    destination = has_destination.select(warp, fx.Int32(0))
    lane_max = fx.Int32(0)
    lane_rows = fx.Int32(0)
    lane_tiles = fx.Int32(0)
    for j in range_constexpr((fz_epr + 63) // 64):
        local = lane + fx.Int32(j * 64)
        in_row = local < fx.Int32(fz_epr)
        count = _hist(destination * fx.Int32(fz_epr) + in_row.select(local, fx.Int32(0)))
        count = in_row.select(count, fx.Int32(0))
        lane_max = (count > lane_max).select(count, lane_max)
        lane_rows = lane_rows + count
        if const_expr(choice is not None):
            lane_tiles = lane_tiles + (count * fx.Int32(fz_npes) + fx.Int32(choice[0] - 1)) // fx.Int32(choice[0])
    for is_sender, ge, word, remote_row in sends:
        if is_sender:
            store_at(word, AddrBuffer(remote_row), ge % fx.Int32(fz_epr), _SC0_SC1_CACHE)
    row_max = _wave_reduce_max_i32(lane_max, lane)
    row_rows = fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(lane_rows, lane), 63))
    row_tiles = fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(lane_tiles, lane), 63))
    if has_destination & (lane == fx.Int32(0)):
        fx.ptr_store(row_max, stats + warp * fx.Int32(4))
        fx.ptr_store(row_rows, stats + (warp * fx.Int32(4) + fx.Int32(1)))
        fx.ptr_store(row_tiles, stats + (warp * fx.Int32(4) + fx.Int32(2)))
    fx.barrier()
    # Every thread derives the same values from the LDS words; the last wave's first lane stores and publishes.
    max_blocks = dispatch_blocks // fz_npes
    if const_expr(payload_max_blocks > 0):
        max_blocks = min(int(payload_max_blocks), dispatch_blocks // fz_npes)
    maxima = [fx.Int32(fx.ptr_load(stats + (4 * dd), result_type=T.i32)) for dd in range_constexpr(fz_npes)]
    row_counts = [fx.Int32(fx.ptr_load(stats + (4 * dd + 1), result_type=T.i32)) for dd in range_constexpr(fz_npes)]
    tile_counts = [fx.Int32(fx.ptr_load(stats + (4 * dd + 2), result_type=T.i32)) for dd in range_constexpr(fz_npes)]
    total_rows = fx.Int32(0)
    for dd in range_constexpr(fz_npes):
        total_rows = total_rows + row_counts[dd]
    publisher = tid == fx.Int32(last)
    geo_cm = 0
    if const_expr(geo is not None):
        # The gate word carries the choice and leaves first; the geometry words follow past L2 (geo = their flag).
        assert choice is not None and lds_hist is not None
        geo_cm = _SC0_SC1_CACHE
        ordered = _ordered_choice(maxima, tile_counts, choice, fz_npes, skew_den)
        if publisher:
            comm_ops.store_i32_global_system_monotonic(
                gate[0], (gate[1] & fx.Int32(_GATE_EPOCH_MASK)) | (ordered << fx.Int32(28)))
            store_at(ordered, AddrBuffer(dp(DispatchSlot.PAIR_READY)), fx.Int32(2) + parity, geo_cm)
    chunk_counts = AddrBuffer(dp(DispatchSlot.PAYLOAD_CHUNKS_PER_DESTINATION))
    block_counts = AddrBuffer(dp(DispatchSlot.PAYLOAD_BLOCKS_PER_DESTINATION))
    active_payload_blocks = fx.Int32(0)
    for dd in range_constexpr(fz_npes):
        # _configure_payload_geometry's sizes of destination dd.
        chunks = (maxima[dd] + fx.Int32(payload_chunk_rows - 1)) // fx.Int32(payload_chunk_rows)
        chunks = (chunks > fx.Int32(0)).select(chunks, fx.Int32(1))
        active_blocks = (chunks > fx.Int32(4)).select(chunks, fx.Int32(4))
        if const_expr(not exact_chunks):
            chunks = active_blocks
        scaled_rows = row_counts[dd] * fx.Int32(fz_npes)
        skewed = (rank != fx.Int32(dd)) & (scaled_rows >= total_rows * fx.Int32(2))
        boost = (scaled_rows * fx.Int32(4) + total_rows - fx.Int32(1)) // (
            (total_rows > fx.Int32(0)).select(total_rows, fx.Int32(1))
        )
        active_blocks = (skewed & (boost > active_blocks)).select(boost, active_blocks)
        if const_expr(payload_min_blocks > 0):
            min_blocks = fx.Int32(payload_min_blocks)
            if const_expr(payload_small is not None):
                min_blocks = (total_rows <= fx.Int32(payload_small[1])).select(fx.Int32(payload_small[0]), min_blocks)
            active_blocks = (active_blocks > min_blocks).select(active_blocks, min_blocks)
        active_blocks = (active_blocks < fx.Int32(max_blocks)).select(active_blocks, fx.Int32(max_blocks))
        active_payload_blocks = active_payload_blocks + active_blocks
        if publisher:
            store_at(chunks, chunk_counts, fx.Int32(dd), geo_cm)
            store_at(active_blocks, block_counts, fx.Int32(dd), geo_cm)
    if publisher:
        store_at(active_payload_blocks, AddrBuffer(dp(DispatchSlot.ACTIVE_PAYLOAD_BLOCKS)), fx.Int32(0), geo_cm)
    if const_expr(choice is not None and geo is None):
        ordered = _ordered_choice(maxima, tile_counts, choice, fz_npes, skew_den)
        if publisher:
            store_at(ordered, AddrBuffer(dp(DispatchSlot.PAIR_READY)), fx.Int32(2) + parity)
    if const_expr(geo is not None):
        if publisher:
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            comm_ops.store_i32_global_system_monotonic(geo[0], geo[1])
    elif publisher:
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        comm_ops.fence_agent_release()
        comm_ops.store_i32_system(dp(DispatchSlot.PAIR_ORDER_READY), parity, expected)
        comm_ops.store_i32_system(gate[0], fx.Int32(0), gate[1])
    if const_expr(broadcast is not None):
        # A source derives a destination's row bases once it holds every source's row, the destination's own
        # included: this rank's leaves only after its tile counters and srcmap marks are clear.
        if tid == fx.Int32(0):
            comm_ops.wait_i32_until_equals(broadcast[0], broadcast[1])
        fx.barrier()
        for is_sender, ge, word, _ in sends:
            if is_sender:
                for peer_row in peers:
                    store_at(word, AddrBuffer(peer_row), ge, _SC0_SC1_CACHE)


# fmt: off
@flyc.jit
def emit_dispatch_plan(
    *, num_waves, fz_npes, fz_epr, fz_mtpr, rank, fz_tile_m, fz_total_experts, addr_disp, parity, expected,
    dispatch_blocks, payload_chunk_rows, payload_min_blocks=0, parallel_plan=False, g2_skip_bm=0, g2_fold_mark=0,
    lean_plan=False, tag_counts=False, early_counts=False, src_plan=False, count_parity=False, exact_chunks=False,
    bucket_pairs=False, keep_group_done=False,
    payload_small=None,
    payload_max_blocks=0,
    ordered_rows=False, ordered_claim=False, sched_gate=None, plan_spread=False, wave_headers=False, tiny_last=False,
    bf16_decode=False,
):
# fmt: on
    """Build a destination-owned compact plan in one producer-only CTA.

    sched_gate = (min_tiles, big_rows, spare GEMM1 head word): _plan_expert_slice's gate; the senders' snapshot
    (emit_ordered_counts) is taken only when the launch's rows are ordered (emit_ordered_choice).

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
    if const_expr(count_parity):
        # free_launch: this launch's half of the tagged count words.
        a_bc = a_bc + fx.Int64(parity) * fx.Int64(fz_npes * fz_epr * 4)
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
    r_lh = AddrBuffer(a_lh)
    r_bc = AddrBuffer(a_bc)
    r_pair_base = AddrBuffer(a_pair_base)
    r_lc = AddrBuffer(a_lc)
    if const_expr(early_counts):
        # Every producer counted before the launch gate (its publisher counted last) and the counts, the geometry
        # and the choice were made there: the plan reads no rank-local histogram state, so no fence opens it. The
        # reset is for the next launch's producers.
        # keep_group_done: the launch gate no longer waits for the producers; the last one to count resets it.
        if const_expr(not keep_group_done):  # noqa: SIM102
            if tid == fx.Int32(0):
                store_at(fx.Int32(0), AddrBuffer(a_group_done), fx.Int32(0))
    else:
        if tid == fx.Int32(0):
            comm_ops.wait_i32_until_equals(a_group_done, fx.Int32(dispatch_blocks))
            comm_ops.fence_agent_acquire()
            store_at(fx.Int32(0), AddrBuffer(a_group_done), fx.Int32(0))
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            comm_ops.fence_agent_release()
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        comm_ops.fence_agent_acquire()
    if const_expr(ordered_rows):
        assert bucket_pairs
        if const_expr(sched_gate is None):
            assert not early_counts
            emit_ordered_counts(fz_total_experts=fz_total_experts, fz_npes=fz_npes, addr_disp=addr_disp, parity=parity,
                expected=expected)
        else:
            if load_at(AddrBuffer(a_pair_ready), fx.Int32(2) + parity, fx.Int32, 1) == fx.Int32(1):
                if const_expr(early_counts):
                    comm_ops.fence_agent_acquire()
                emit_ordered_counts(fz_total_experts=fz_total_experts, fz_npes=fz_npes, addr_disp=addr_disp,
                    parity=parity, expected=expected)

    if const_expr(dispatch_blocks > 32 and not lean_plan):
        if warp == fx.Int32(0):
            _configure_payload_geometry(
                a_lh,
                a_payload_chunks_per_destination,
                a_payload_blocks_per_destination,
                a_active_payload_blocks,
                lane,
                fz_npes=fz_npes,
                fz_epr=fz_epr,
                rank=rank,
                payload_chunk_rows=payload_chunk_rows,
                dispatch_blocks=dispatch_blocks,
                payload_min_blocks=payload_min_blocks,
                payload_small=payload_small, payload_max_blocks=payload_max_blocks, exact_chunks=exact_chunks,
            )
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        comm_ops.fence_agent_release()

    # Transpose the source histogram into each destination's count matrix.
    assert not tag_counts or fz_mtpr < (1 << 16), "a tagged count word holds 16-bit counts"
    if const_expr(not early_counts):
        for ge in range(gtid, fz_total_experts, gnt):
            destination = ge // fx.Int32(fz_epr)
            local_expert = ge - destination * fx.Int32(fz_epr)
            remote_row = load_at(AddrBuffer(p_bc), destination, fx.Int64, 1) + fx.Int64(rank * fx.Int32(fz_epr * 4))
            if const_expr(count_parity):
                remote_row = remote_row + fx.Int64(parity) * fx.Int64(fz_npes * fz_epr * 4)
            count = load_at(r_lh, ge, fx.Int32, 1)
            if const_expr(tag_counts):
                # The word is its own arrival flag: written through to the peer, no release or count_done behind it.
                store_at(count | (_count_tag(expected, parity, fz_npes) << fx.Int32(16)), AddrBuffer(remote_row),
                    local_expert, _SC0_SC1_CACHE)
            else:
                store_at(count, AddrBuffer(remote_row), local_expert)
    if const_expr(not tag_counts):
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()

    # Warp 0 plans local experts after all source matrices arrive.
    if warp == fx.Int32(0):
        if const_expr(not tag_counts):
            comm_ops.fence_system_release()
            for peer in range(lane, fz_npes, 64):
                remote_done = load_at(AddrBuffer(p_cd), peer, fx.Int64, 1)
                done_index = parity * fx.Int32(fz_npes) + rank
                comm_ops.store_i32_system(remote_done, done_index, expected)
            for source in range(lane, fz_npes, 64):
                done_index = parity * fx.Int32(fz_npes) + source
                comm_ops.wait_i32_until_equals(a_cd + fx.Int64(done_index) * fx.Int64(4), expected)
            comm_ops.fence_system_acquire()

        if const_expr(not parallel_plan):
            r_nv = AddrBuffer(a_nv)
            row_carry = fx.Int32(0)
            max_expert_tiles = fx.Int32(0)
            for expert_chunk in range_constexpr((fz_epr + 63) // 64):
                local_expert = fx.Int32(expert_chunk * 64) + lane
                valid_expert = local_expert < fx.Int32(fz_epr)
                safe_expert = valid_expert.select(local_expert, fx.Int32(0))
                ge = rank * fx.Int32(fz_epr) + local_expert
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
                    base_tile = local_row_base // fx.Int32(fz_tile_m)
                    for tile in range(fx.Int32(0), num_tiles, 1):
                        tile_index = base_tile + tile
                        store_at(fx.Int32(0), AddrBuffer(a_tile_ready), tile_index)
                        store_at(fx.Int32(1), AddrBuffer(a_tile_expected), tile_index)
                    sender_prefix = fx.Int32(0)
                    for source in range_constexpr(fz_npes):
                        source_count = source_counts[source]
                        source_active = source_count > fx.Int32(0)
                        source_boundary = source_active & (sender_prefix > fx.Int32(0))
                        source_boundary = source_boundary & (
                            sender_prefix % fx.Int32(fz_tile_m) != fx.Int32(0)
                        )
                        if source_boundary:
                            tile_index = base_tile + sender_prefix // fx.Int32(fz_tile_m)
                            _increment_i32(ptr_buf_tensor(a_tile_expected, fx.Int32), tile_index)
                        for chunk_offset in range(
                            fx.Int32(payload_chunk_rows), source_count, payload_chunk_rows
                        ):
                            boundary = sender_prefix + chunk_offset
                            boundary_unaligned = boundary % fx.Int32(fz_tile_m) != fx.Int32(0)
                            if boundary_unaligned:
                                tile_index = base_tile + boundary // fx.Int32(fz_tile_m)
                                _increment_i32(ptr_buf_tensor(a_tile_expected, fx.Int32), tile_index)
                        sender_prefix = sender_prefix + source_count
                    # Peers read the expected counts for the ready queue from the symmetric copy; this rank's GEMM1
                    # waits read the local one.
                    for tile in range(fx.Int32(0), num_tiles, 1):
                        tile_index = base_tile + tile
                        store_at(
                            load_at(AddrBuffer(a_tile_expected), tile_index, fx.Int32, 1),
                            AddrBuffer(a_tile_expected_shared),
                            tile_index,
                        )
                    store_at((local_row_base + padded_rows) // fx.Int32(fz_tile_m), AddrBuffer(a_expert_tile_end), local_expert)
                    _store_expert_metadata(
                        a_se,
                        a_trb,
                        a_sm,
                        ge,
                        local_row_base,
                        total_count,
                        num_tiles,
                        padded_rows,
                        fz_tile_m=fz_tile_m,
                        invalid_source=fz_npes * fz_mtpr,
                    )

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
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            comm_ops.fence_system_release()
            for source in range(lane, fz_npes, 64):
                remote_ready = load_at(AddrBuffer(p_plan_ready), source, fx.Int64, 1)
                ready_index = parity * fx.Int32(fz_npes) + rank
                comm_ops.store_i32_system(remote_ready, ready_index, expected)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    elif warp == fx.Int32(1):
        if const_expr(not early_counts):
            if const_expr(dispatch_blocks > 32 and lean_plan):
                # Only the producers read the payload geometry, after pair_ready (released below): warp 1 sizes it
                # while warp 0 exchanges the counts, off the plan's serial path.
                _configure_payload_geometry(
                    a_lh,
                    a_payload_chunks_per_destination,
                    a_payload_blocks_per_destination,
                    a_active_payload_blocks,
                    lane,
                    fz_npes=fz_npes,
                    fz_epr=fz_epr,
                    rank=rank,
                    payload_chunk_rows=payload_chunk_rows,
                    dispatch_blocks=dispatch_blocks,
                    payload_min_blocks=payload_min_blocks,
                    payload_small=payload_small, payload_max_blocks=payload_max_blocks, exact_chunks=exact_chunks,
                    unroll=True,
                )
            # Build the global-expert exclusive prefix cooperatively (bucket_pairs: no prefix, the buckets are fixed).
            if const_expr(not bucket_pairs):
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
                # bucket_pairs: the pair order was complete at group_done (each producer wrote its bucket entries
                # through before its RMW, emit_dispatch_hist), so the producers only wait for the geometry above.
                comm_ops.store_i32_system(a_pair_order_ready if bucket_pairs else a_pair_ready, parity, expected)


    if const_expr(parallel_plan):
        # Every wave plans its own slice of the local experts once warp 0 has all source counts: the per-expert
        # metadata stores are a dependent chain per lane, so slices shorten the serial plan before any payload.
        if const_expr(not tag_counts):
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
        if const_expr(not lean_plan):
            # (lean_plan: warp 0's acquire before the barrier already dropped the CU's L1 and the XCD's L2.)
            comm_ops.fence_system_acquire()
        slice_args = (a_bc, p_mb, a_se, a_trb, a_sm, a_nv, a_max_expert_tiles, a_ready_tail, a_tile_ready,
            a_tile_expected, a_tile_expected_shared, a_expert_tile_end, lane)
        slice_kw = {"fz_npes": fz_npes, "fz_epr": fz_epr, "fz_mtpr": fz_mtpr, "rank": rank,
            "fz_tile_m": fz_tile_m, "payload_chunk_rows": payload_chunk_rows, "src_plan": src_plan,
            "g2_skip_bm": 0 if src_plan else g2_skip_bm,
            "g2_fold_mark": g2_fold_mark, "hoist_loads": lean_plan,
            "count_tag": _count_tag(expected, parity, fz_npes) if tag_counts else None,
            "a_tile_order": dp(DispatchSlot.TILE_ORDER) if ordered_claim else None, "spread": plan_spread,
            "wave_headers": wave_headers, "tiny_last": tiny_last, "bf16_decode": bf16_decode,
            "gate": None if sched_gate is None else (
                sched_gate[0], sched_gate[1], dp(DispatchSlot.WORK_HEAD) + fx.Int64(sched_gate[2] * 4),
                sched_gate[3] if len(sched_gate) > 3 else 0)}
        if const_expr(bucket_pairs):
            # Warp 1 sized the geometry and published the pair order; the other waves plan, so the barrier below
            # does not wait for warp 1's slice behind its geometry.
            if warp != fx.Int32(1):
                slice_wave = (warp > fx.Int32(1)).select(warp - fx.Int32(1), warp)
                _plan_expert_slice(*slice_args, fx.Int32(fx.rocdl.readfirstlane(T.i32, slice_wave)),
                    num_waves=num_waves - 1, **slice_kw)
        else:
            _plan_expert_slice(*slice_args, fx.Int32(fx.rocdl.readfirstlane(T.i32, warp)), num_waves=num_waves,
                **slice_kw)
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        if const_expr(not lean_plan):
            # (lean_plan: every wave drained its stores before the barrier; warp 0's release writes the L2 back.)
            comm_ops.fence_system_release()
        fx.barrier()
        if warp == fx.Int32(0):
            comm_ops.fence_system_release()
            for source in range(lane, fz_npes, 64):
                remote_ready = load_at(AddrBuffer(p_plan_ready), source, fx.Int64, 1)
                ready_index = parity * fx.Int32(fz_npes) + rank
                comm_ops.store_i32_system(remote_ready, ready_index, expected)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if const_expr(not bucket_pairs):  # noqa: SIM102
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
def emit_dispatch_hist(*, num_waves, fz_k, fz_total_experts, addr_disp, i32_cur_tok, addr_in_idx, dispatch_blocks,
    producer_slot, bucket_cap, last_word=None, wave_groups=False, max_routes=0, counting_blocks=0):
# fmt: on
    """The payload producers' bucket-pair histogram and group_done RMW, run before the launch gate.

    wave_groups: the lanes of a wave that hold routes of one expert take their bucket slots with one RMW of that
    expert's counter (its first such lane adds their number, the others take the following slots).

    It touches only rank-local state and the routing input: local_hist (zeroed by the previous launch's payload), the
    pair-order buckets (read by this rank's producers only) and group_done (reset by the previous launch's plan once
    it counted every producer; the owner does not clear it at the gate).
    """
    rdisp = AddrBuffer(addr_disp)
    a_local_hist = load_at(rdisp, fx.Int32(int(DispatchSlot.LOCAL_HIST)), fx.Int64, 1)
    r_pair = AddrBuffer(load_at(rdisp, fx.Int32(int(DispatchSlot.PAIR_ORDER)), fx.Int64, 1))
    r_idx = AddrBuffer(addr_in_idx)
    block_threads = fx.Int32(num_waves * 64)
    group_tid = producer_slot * block_threads + fx.thread_idx.x
    group_threads = fx.Int32(dispatch_blocks) * block_threads
    if const_expr(wave_groups):
        num_routes = i32_cur_tok * fx.Int32(fz_k)
        wg_lane = fx.thread_idx.x & fx.Int32(63)
        for wg_r in range_constexpr(ceildiv(max_routes, dispatch_blocks * num_waves * 64)):
            wg_route = group_tid + group_threads * fx.Int32(wg_r)
            # A wave's routes are consecutive from its first lane's.
            if fx.Int32(fx.rocdl.readfirstlane(T.i32, wg_route)) < num_routes:
                wg_has = wg_route < num_routes
                wg_expert = load_at(r_idx, wg_has.select(wg_route, fx.Int32(0)), fx.Int32, 1)
                wg_valid = wg_has & (wg_expert >= fx.Int32(0)) & (wg_expert < fx.Int32(fz_total_experts))
                wg_key = wg_valid.select(wg_expert, fx.Int32(-1))
                wg_count = fx.Int32(0)
                wg_rank = fx.Int32(0)
                for wg_j in range_constexpr(64):
                    wg_same = wg_valid & (wg_key == fx.Int32(fx.rocdl.readlane(T.i32, wg_key, wg_j)))
                    wg_count = wg_count + wg_same.select(fx.Int32(1), fx.Int32(0))
                    wg_rank = wg_rank + (wg_same & (wg_lane > fx.Int32(wg_j))).select(fx.Int32(1), fx.Int32(0))
                # A leader's word: bit 31 and the slot its RMW returned.
                wg_base = fx.Int32(0)
                if wg_valid & (wg_rank == fx.Int32(0)):
                    wg_base = fx.Int32(
                        comm_ops.atomic_add_agent(a_local_hist + fx.Int64(wg_expert) * fx.Int64(4), wg_count)
                    ) | fx.Int32(-(1 << 31))
                wg_slot = fx.Int32(0)
                for wg_j in range_constexpr(64):
                    wg_bj = fx.Int32(fx.rocdl.readlane(T.i32, wg_base, wg_j))
                    wg_take = (wg_key == fx.Int32(fx.rocdl.readlane(T.i32, wg_key, wg_j))) & (wg_bj < fx.Int32(0))
                    wg_slot = wg_take.select(wg_bj & fx.Int32(0x7FFFFFFF), wg_slot)
                if wg_valid:
                    store_at(wg_route, r_pair, wg_expert * fx.Int32(bucket_cap) + wg_slot + wg_rank, _SC0_SC1_CACHE)
    else:
        for route in range(group_tid, i32_cur_tok * fx.Int32(fz_k), group_threads):
            expert = load_at(r_idx, route, fx.Int32, 1)
            if (expert >= fx.Int32(0)) & (expert < fx.Int32(fz_total_experts)):
                slot = fx.Int32(comm_ops.atomic_add_agent(a_local_hist + fx.Int64(expert) * fx.Int64(4), fx.Int32(1)))
                # Written through: no L2 writeback (release) before group_done.
                store_at(route, r_pair, expert * fx.Int32(bucket_cap) + slot, _SC0_SC1_CACHE)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if fx.thread_idx.x == fx.Int32(0):
        counted = fx.Int32(
            comm_ops.atomic_add_agent(load_at(rdisp, fx.Int32(int(DispatchSlot.GROUP_DONE)), fx.Int64, 1), fx.Int32(1)))
        if const_expr(last_word is not None):
            # early_counts: the last producer to count (an LDS word of this CTA) sends the rank's counts.
            fx.ptr_store((counted == fx.Int32((counting_blocks or dispatch_blocks) - 1)).select(
                fx.Int32(1), fx.Int32(0)), last_word)


_GATE_EPOCH_MASK = 0x0FFFFFFF


@flyc.jit
def _spin_gate_word(addr_i64, epoch):
    """Spin until the launch gate's low 28 bits hold ``epoch``; returns the word (bits 28..: the sender's choice)."""
    cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
    while (cur & fx.Int32(_GATE_EPOCH_MASK)) != fx.Int32(epoch):
        cur = fx.Int32(comm_ops.load_i32_acquire(addr_i64))
    return cur


def _ordered_choice(maxima, tile_counts, choice, fz_npes, skew_den):
    _tile_m, min_tiles, big_tokens, tokens, presend_all = choice
    ordered = _tokens_ordered(tokens, big_tokens)
    for dd in range(fz_npes):
        top = (maxima[dd] * fx.Int32(fz_npes) + fx.Int32(_tile_m - 1)) // fx.Int32(_tile_m)
        skewed = (top * fx.Int32(skew_den or ORDERED_SKEW_DEN) >= tile_counts[dd]) & (top >= fx.Int32(min_tiles))
        ordered = skewed.select(fx.Int32(1), ordered)
    if presend_all > 0:
        ordered = ((ordered != fx.Int32(0)) & (tokens <= fx.Int32(presend_all))).select(fx.Int32(2), ordered)
    return ordered


@flyc.jit
def emit_lds_counts(*, num_waves, fz_k, fz_total_experts, i32_cur_tok, addr_in_idx, max_routes, lds_hist):
    """One workgroup counts the rank's routes per expert into LDS words (the launch gate's counts; the pair order
    and local_hist stay with emit_dispatch_hist)."""
    # Bounded by the rank's routes: a lane past them (every lane of a rank without rows) reads no memory.
    num_routes = i32_cur_tok * fx.Int32(fz_k)
    r_idx = AddrBuffer(addr_in_idx, num_routes * fx.Int32(4))
    tid = fx.thread_idx.x
    threads = num_waves * 64
    base = fx.Int64(fx.ptrtoint(lds_hist))
    for j in range_constexpr(ceildiv(fz_total_experts, threads)):
        e = tid + fx.Int32(j * threads)
        if e < fx.Int32(fz_total_experts):
            fx.ptr_store(fx.Int32(0), lds_hist + e)
    experts = []
    for r in range_constexpr(ceildiv(max_routes, threads)):
        route = tid + fx.Int32(r * threads)
        has = route < num_routes
        expert = load_at(r_idx, route, fx.Int32, 1)
        experts.append((expert, has & (expert >= fx.Int32(0)) & (expert < fx.Int32(fz_total_experts))))
    fx.barrier()
    for expert, valid in experts:
        if valid:
            comm_ops.atomic_add_lds(base + fx.Int64(expert) * fx.Int64(4), fx.Int32(1))
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()


# fmt: off
@flyc.jit
def emit_dispatch_group(
    *, num_waves, fz_k, fz_total_experts, addr_disp, i32_cur_tok, addr_in_idx, dispatch_blocks,
    producer_slot, parity, expected, bucket_cap=0,
):
# fmt: on
    """Count and group disjoint route spans across payload producer CTAs.

    bucket_cap > 0: emit_dispatch_hist already counted this CTA's routes into its experts' buckets (bucket_cap
    routes) of the pair order and bumped group_done before the launch gate; the pair order is complete once every
    producer counted, so there is no prefix wait and no cursor pass.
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

    if const_expr(bucket_cap == 0):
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
    # Payload-active producers are chosen per destination, so some of them sit
    # out adaptive grouping; all must still see this launch's pair order.
    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(a_pair_order_ready + fx.Int64(parity) * fx.Int64(4), expected)
        comm_ops.fence_agent_acquire()
    fx.barrier()


# fmt: off
@flyc.jit
def emit_presend(
    *, num_waves, fz_k, fz_epr, fz_mtpr, rank, fz_npes, fz_total_experts, fz_nbytes, fz_n_i32, fz_scale_n_i32,
    fz_enable_scales, addr_disp, addr_in_tok, addr_in_sc, addr_in_idx, i32_cur_tok, worker, workers, payload_epoch,
    presend_experts, presend_limit=None, fz_unit_i32=4, presend_from=None,
):
# fmt: on
    """Dedup rows, before the plan: send every token row whose lowest expert at a destination is one of that
    destination's first presend_experts local experts (the first payload round), then stamp its arrival.
    presend_limit: a runtime expert count used in place of presend_experts.
    presend_from: only the rows whose lowest expert is at least this (a second pass after an earlier presend).
    fz_unit_i32: the dwords a lane copies per column block of the row (_token_row).
    The token-scale reads are bounded by the mtpr-row scale buffer (see emit_dispatch_payload).

    A dedup row's place (rank * mtpr + token) does not depend on the plan, so the first round's rows cross XGMI while
    the plan runs; that round's payload tasks then send only the route headers.
    """
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(int(i)), fx.Int64, 1)

    p_rx = dp(DispatchSlot.P2P_TOKEN)
    p_sc = dp(DispatchSlot.P2P_SCALE)
    p_row_arrived = dp(DispatchSlot.P2P_ROW_ARRIVED)
    row_blocks, row_tail = _row_block_split(fz_n_i32, fz_unit_i32)
    lane = fx.thread_idx.x & fx.Int32(63)
    warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.thread_idx.x >> fx.Int32(6)))
    r_idx = AddrBuffer(addr_in_idx)
    r_sc = AddrBuffer(addr_in_sc, fx.Int32(fz_mtpr * fz_scale_n_i32 * 4))
    for item in range(worker * fx.Int32(num_waves) + warp, i32_cur_tok * fx.Int32(fz_npes), workers * fx.Int32(num_waves)):
        token = item // fx.Int32(fz_npes)
        destination = item - token * fx.Int32(fz_npes)
        lowest = fx.Int32(fz_epr)
        for j in range_constexpr(fz_k):
            other = load_at(r_idx, token * fx.Int32(fz_k) + fx.Int32(j), fx.Int32, 1)
            local = other - destination * fx.Int32(fz_epr)
            here = (other >= fx.Int32(0)) & (other < fx.Int32(fz_total_experts)) & (local >= fx.Int32(0)) & (
                local < fx.Int32(fz_epr))
            lowest = (here & (local < lowest)).select(local, lowest)
        send_row = lowest < (fx.Int32(presend_experts) if presend_limit is None else presend_limit)
        if const_expr(presend_from is not None):
            send_row = send_row & (lowest >= presend_from)
        if send_row:
            source_row = _token_row(addr_in_tok + fx.Int64(token) * fx.Int64(fz_nbytes), fz_unit_i32)
            row_values = [buf_copy_load(source_row, lane + fx.Int32(c * 64), unit_elems=fz_unit_i32)
                for c in range_constexpr(row_blocks)]
            if const_expr(row_tail):
                row_values.append(_load_row_tail(source_row, lane, row_blocks, row_tail, fz_unit_i32))
            if const_expr(fz_enable_scales):
                row_values.append(load_at(r_sc, token * fx.Int32(fz_scale_n_i32)
                    + lane * fx.Int32(4), fx.Int32, 4, mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32)))
            token_row = rank * fx.Int32(fz_mtpr) + token
            destination_row = _token_row(ptr_buf_tensor(p_rx, fx.Int64)[destination]
                + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
            for c in range_constexpr(row_blocks):
                buf_copy_store(destination_row, lane + fx.Int32(c * 64), row_values[c], unit_elems=fz_unit_i32)
            if const_expr(row_tail):  # noqa: SIM102
                if lane < fx.Int32(row_tail):
                    buf_copy_store(destination_row, lane + fx.Int32(row_blocks * 64), row_values[row_blocks],
                        unit_elems=fz_unit_i32)
            if const_expr(fz_enable_scales):  # noqa: SIM102
                if lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32):
                    store_at(row_values[-1], AddrBuffer(load_at(AddrBuffer(p_sc), destination, fx.Int64, 1)),
                        token_row * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4))
            # The row's peer stores (uncached symmetric heap) completed before the stamp is issued.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if lane == fx.Int32(0):
                store_at(payload_epoch, AddrBuffer(load_at(AddrBuffer(p_row_arrived), destination, fx.Int64, 1)),
                    token_row)


# fmt: off
@flyc.jit
def emit_presend_ordered(
    *, num_waves, fz_k, fz_epr, fz_mtpr, rank, fz_npes, fz_total_experts, fz_nbytes, fz_n_i32, fz_scale_n_i32,
    fz_enable_scales, addr_disp, addr_in_tok, addr_in_sc, addr_in_idx, i32_cur_tok, worker, senders, payload_epoch,
    presend_experts, presend_limit, lds_pool_ptr, batch, classes, fz_unit_i32=4,
):
# fmt: on
    """emit_presend's rows from `senders` workgroups, in the destinations' expert order: a lane resolves one
    (token, destination) item, the wave lists its rows to send by the class (of `classes` equal ranges) of their
    lowest expert at the destination, and sends them `batch` rows at a time, every load ahead of the first store
    and each row stamped once its own stores returned. Only the rows of the classes in class_range [lo, hi) are sent.
    The links then carry the rows of the first experts' tiles first, which GEMM1 claims first.
    """
    assert fz_mtpr * fz_npes <= senders * num_waves * 64 and fz_npes <= 8
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(int(i)), fx.Int64, 1)

    p_rx = dp(DispatchSlot.P2P_TOKEN)
    p_sc = dp(DispatchSlot.P2P_SCALE)
    p_row_arrived = dp(DispatchSlot.P2P_ROW_ARRIVED)
    row_blocks = fz_n_i32 // (64 * fz_unit_i32)
    assert row_blocks * 64 * fz_unit_i32 == fz_n_i32, "a token row must tile by 64-lane column blocks"
    lane = fx.thread_idx.x & fx.Int32(63)
    warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.thread_idx.x >> fx.Int32(6)))
    r_idx = AddrBuffer(addr_in_idx)
    r_sc = AddrBuffer(addr_in_sc, fx.Int32(fz_mtpr * fz_scale_n_i32 * 4))
    item = worker * fx.Int32(num_waves) + warp + lane * fx.Int32(senders * num_waves)
    valid = item < i32_cur_tok * fx.Int32(fz_npes)
    item = valid.select(item, fx.Int32(0))
    token = item // fx.Int32(fz_npes)
    destination = item - token * fx.Int32(fz_npes)
    lowest = fx.Int32(fz_epr)
    for j in range_constexpr(fz_k):
        other = load_at(r_idx, token * fx.Int32(fz_k) + fx.Int32(j), fx.Int32, 1)
        local = other - destination * fx.Int32(fz_epr)
        here = (other >= fx.Int32(0)) & (other < fx.Int32(fz_total_experts)) & (local >= fx.Int32(0)) & (
            local < fx.Int32(fz_epr))
        lowest = (here & (local < lowest)).select(local, lowest)
    send = valid & (lowest < (fx.Int32(presend_experts) if presend_limit is None else presend_limit))
    row_class = (lowest * fx.Int32(classes)) // fx.Int32(fz_epr)
    send = send & (row_class >= fx.Int32(0)) & (row_class < fx.Int32(classes))
    # A sent row's place in the wave's list: the rows of lower classes, then those of its class on lower lanes.
    below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
    place = fx.Int32(0)
    total = fx.Int32(0)
    for c in range_constexpr(classes):
        mask = fx.Int64(rocdl.ballot(T.i64, send & (row_class == fx.Int32(c))))
        count = fx.Int32(fx.Int64(fx.math.ctpop(mask)))
        place = place + (row_class > fx.Int32(c)).select(count, fx.Int32(0)) + (
            row_class == fx.Int32(c)).select(fx.Int32(fx.Int64(fx.math.ctpop(mask & below))), fx.Int32(0))
        total = total + count
    total = fx.Int32(fx.rocdl.readfirstlane(T.i32, total))
    # The idle LDS pool holds each wave's list: (token << 3) | destination.
    listed = fx.recast_iter(fx.Int32, lds_pool_ptr) + (warp * fx.Int32(64) + fx.Int32(2048))
    if send:
        fx.ptr_store((token << fx.Int32(3)) | destination, listed + place)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    row_stores = row_blocks + (1 if fz_enable_scales else 0)
    assert batch * row_stores <= 63

    def _send(first, count):
        rows = []
        for k in range_constexpr(count):
            word = fx.Int32(fx.rocdl.readfirstlane(T.i32, listed[first + fx.Int32(k)]))
            row_token = word >> fx.Int32(3)
            row_destination = word & fx.Int32(7)
            source_row = _token_row(addr_in_tok + fx.Int64(row_token) * fx.Int64(fz_nbytes), fz_unit_i32)
            row_values = [buf_copy_load(source_row, lane + fx.Int32(c * 64), unit_elems=fz_unit_i32)
                for c in range_constexpr(row_blocks)]
            if const_expr(fz_enable_scales):
                row_values.append(load_at(r_sc, row_token * fx.Int32(fz_scale_n_i32)
                    + lane * fx.Int32(4), fx.Int32, 4, mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32)))
            token_row = rank * fx.Int32(fz_mtpr) + row_token
            peers = [load_at(AddrBuffer(p), row_destination, fx.Int64, 1) for p in (p_rx, p_sc, p_row_arrived)]
            rows.append((token_row, peers, row_values))
        for token_row, peers, row_values in rows:
            destination_row = _token_row(peers[0] + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
            for c in range_constexpr(row_blocks):
                buf_copy_store(destination_row, lane + fx.Int32(c * 64), row_values[c], unit_elems=fz_unit_i32)
            if const_expr(fz_enable_scales):  # noqa: SIM102
                if lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32):
                    store_at(row_values[-1], AddrBuffer(peers[1]),
                        token_row * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4))
        # A row is stamped once its own peer stores (uncached symmetric heap) completed: the stores return in
        # order, so the later rows' and the earlier stamps stay in flight.
        for k, (token_row, peers, _) in enumerate(rows):
            fx.rocdl.s_waitcnt(vmcnt=(count - 1 - k) * row_stores + k, lgkmcnt=0, expcnt=0)
            if lane == fx.Int32(0):
                store_at(payload_epoch, AddrBuffer(peers[2]), token_row)

    full = total - total % fx.Int32(batch)
    for first in range(fx.Int32(0), full, fx.Int32(batch)):
        _send(first, batch)
    if const_expr(batch > 1):
        for first in range(full, total, fx.Int32(1)):
            _send(first, 1)


# fmt: off
@flyc.jit
def emit_quant_rows(*, num_waves, addr_bf16, addr_out, addr_scale, groups_per_row, max_rows, rows,
    worker, workers, fp4):
# fmt: on
    """Quantize one group of 32 BF16 values per lane per round, as in per_1x32_mx_quant.
    Store one 16-byte vector for FP4 or two for FP8, plus one E8M0 scale. Readers can be on other XCDs.
    """
    threads = workers * num_waves * 64
    groups = rows * fx.Int32(groups_per_row)
    source = ptr_buf_tensor(addr_bf16, fx.Int32, unit_elems=4, num_records_bytes=groups * fx.Int32(64))
    first = worker * fx.Int32(num_waves * 64) + fx.thread_idx.x
    rounds = ceildiv(max_rows * groups_per_row, threads)
    raw = []
    for r in range_constexpr(rounds):
        group = first + fx.Int32(r * threads)
        raw.append((group, [buf_copy_load(source, group * fx.Int32(4) + fx.Int32(q), unit_elems=4)
            for q in range_constexpr(4)]))
    out = ptr_buf_tensor(addr_out, fx.Int32, unit_elems=4)
    out_scale = ptr_buf_tensor(addr_scale, fx.Int8)
    for r in range_constexpr(rounds):
        group, parts = raw[r]
        if group < groups:
            if const_expr(fp4):
                e8m0, words = pack_mx_fp4_group(parts)
                packed = [words]
            else:
                e8m0, packed = pack_mx_fp8_group(parts)
            for h in range_constexpr(len(packed)):
                buf_copy_store(out, group * fx.Int32(len(packed)) + fx.Int32(h), packed[h], unit_elems=4,
                    cache_modifier=_SC0_SC1_CACHE)
            buf_copy_store(out_scale, group, e8m0.to(fx.Int8), fx.Int8, cache_modifier=_SC0_SC1_CACHE)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()


# fmt: off
@flyc.jit
def emit_presend_links(
    *, num_waves, fz_k, fz_epr, fz_mtpr, rank, fz_npes, fz_nbytes, fz_n_i32, fz_scale_n_i32, addr_disp, addr_in_tok,
    addr_in_sc, addr_in_idx, i32_cur_tok, worker, senders, epoch_gate, lds_pool_ptr, fz_unit_i32=4, bf16_decode=False,
):
# fmt: on
    """emit_presend_ordered's rows with one destination a workgroup: the senders // fz_npes workgroups of a destination deal
    out its deduplicated rows in one order, by lowest expert at the destination and then by token.

    Every workgroup of a destination derives that order itself from the routing input (no state is shared), ahead of
    the epoch gate: rows counted per (expert, block of 64 tokens), an exclusive sum over the counts, and a row's rank
    among its block's rows of the same expert. The LDS pool is idle here.
    """
    disp = AddrBuffer(addr_disp)
    threads = num_waves * 64
    blocks = fz_mtpr // 64
    assert fz_mtpr % 64 == 0 and num_waves == 8 and fz_epr * blocks <= 1024 and senders % fz_npes == 0
    team = senders // fz_npes
    dst = worker % fx.Int32(fz_npes)
    member = worker // fx.Int32(fz_npes)
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid >> fx.Int32(6)))
    pool = fx.recast_iter(fx.Int32, lds_pool_ptr)
    counts, sums, listed = pool + 1024, pool + 2048, pool + 2304
    ids = AddrBuffer(addr_in_idx)
    rounds = ceildiv(fz_mtpr, threads)

    keys = fz_epr * blocks
    words = []
    for r in range_constexpr(rounds):
        token = tid + fx.Int32(r * threads)
        has = token < i32_cur_tok
        first = has.select(token, fx.Int32(0)) * fx.Int32(fz_k)
        words.append((token, has, load_at(ids, first, fx.Int32, 4), load_at(ids, first + fx.Int32(4), fx.Int32, 2)))
    rows = []
    for r in range_constexpr(rounds):
        token, has, w4, w2 = words[r]
        lowest = fx.Int32(fz_epr)
        for s in range_constexpr(fz_k):
            local = (w4[s] if const_expr(s < 4) else w2[s - 4]) - dst * fx.Int32(fz_epr)
            here = has & (local >= fx.Int32(0)) & (local < lowest)
            lowest = here.select(local, lowest)
        below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
        block = warp + fx.Int32(r * num_waves)
        if const_expr(bf16_decode):
            # One validity ballot and six bit planes describe all local expert
            # IDs. Intersect them for each lane's expert and for expert "lane".
            # Only a valid row consumes nth. The sentinel never adds to mine.
            assert fz_epr <= 64
            peers = fx.Int64(rocdl.ballot(T.i64, lowest < fx.Int32(fz_epr)))
            bucket = peers
            for bit in range_constexpr(6):
                mask = fx.Int32(1 << bit)
                row_bit = (lowest & mask) != fx.Int32(0)
                key_bit = (lane & mask) != fx.Int32(0)
                ones = fx.Int64(rocdl.ballot(T.i64, row_bit))
                zeros = ones ^ fx.Int64(-1)
                peers = peers & row_bit.select(ones, zeros)
                bucket = bucket & key_bit.select(ones, zeros)
            nth = fx.Int32(fx.Int64(fx.math.ctpop(peers & below)))
            mine = fx.Int32(fx.Int64(fx.math.ctpop(bucket)))
        else:
            nth = fx.Int32(0)
            mine = fx.Int32(0)
            for e in range_constexpr(fz_epr):
                same = lowest == fx.Int32(e)
                mask = fx.Int64(rocdl.ballot(T.i64, same))
                nth = same.select(fx.Int32(fx.Int64(fx.math.ctpop(mask & below))), nth)
                mine = (lane == fx.Int32(e)).select(fx.Int32(fx.Int64(fx.math.ctpop(mask))), mine)
        if lane < fx.Int32(fz_epr):
            fx.ptr_store(mine, counts + (lane * fx.Int32(blocks) + block))
        rows.append((token, lowest, nth, block))
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    # Exclusive sum over the keys (expert * blocks + block): within a wave's 64 keys, then over the waves' totals.
    scans = []
    for r in range_constexpr(ceildiv(keys, threads)):
        key = tid + fx.Int32(r * threads)
        count = fx.Int32(0)
        if key < fx.Int32(keys):
            count = fx.ptr_load(counts + key, result_type=T.i32)
        incl = _wave_inclusive_scan_i32(count, lane)
        if lane == fx.Int32(63):
            fx.ptr_store(incl, sums + (warp + fx.Int32(r * num_waves)))
        scans.append((key, fx.Int32(incl) - fx.Int32(count)))
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    total = fx.Int32(0)
    lines = ceildiv(keys, threads) * num_waves
    carries = [fx.Int32(0) for _ in range_constexpr(len(scans))]
    for i in range_constexpr(lines):
        part = fx.Int32(fx.ptr_load(sums + fx.Int32(i), result_type=T.i32))
        for r in range_constexpr(len(scans)):
            carries[r] = carries[r] + (fx.Int32(i) < warp + fx.Int32(r * num_waves)).select(part, fx.Int32(0))
        total = total + part
    fx.barrier()
    for r in range_constexpr(len(scans)):
        key, excl = scans[r]
        if key < fx.Int32(keys):
            fx.ptr_store(excl + carries[r], counts + key)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    for r in range_constexpr(rounds):
        token, lowest, nth, block = rows[r]
        if lowest < fx.Int32(fz_epr):
            place = fx.Int32(fx.ptr_load(counts + (lowest * fx.Int32(blocks) + block), result_type=T.i32)) + nth
            turn = place // fx.Int32(team)
            if place - turn * fx.Int32(team) == member:
                at = (turn & fx.Int32(num_waves - 1)) * fx.Int32(64) + turn // fx.Int32(num_waves)
                fx.ptr_store(token, listed + at)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    total = fx.Int32(fx.rocdl.readfirstlane(T.i32, total))
    slot = member + warp * fx.Int32(team)
    step = team * num_waves
    mine_rows = (total - slot + fx.Int32(step - 1)) // fx.Int32(step)
    mine_rows = (total > slot).select(mine_rows, fx.Int32(0))

    row_blocks = fz_n_i32 // (64 * fz_unit_i32)
    assert row_blocks * 64 * fz_unit_i32 == fz_n_i32, "a token row must tile by 64-lane column blocks"
    r_sc = AddrBuffer(addr_in_sc, fx.Int32(fz_mtpr * fz_scale_n_i32 * 4))
    peer_rows, peer_scales, peer_stamps = [
        load_at(AddrBuffer(load_at(disp, fx.Int32(int(p)), fx.Int64, 1)), dst, fx.Int64, 1)
        for p in (DispatchSlot.P2P_TOKEN, DispatchSlot.P2P_SCALE, DispatchSlot.P2P_ROW_ARRIVED)
    ]
    parity, expected = epoch_gate()
    payload_epoch = (expected // fx.Int32(fz_npes)) * fx.Int32(2) - parity
    for i in range(fx.Int32(0), mine_rows, fx.Int32(1)):
        token = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(
            fx.ptr_load(listed + (warp * fx.Int32(64) + i), result_type=T.i32))))
        source_row = _token_row(addr_in_tok + fx.Int64(token) * fx.Int64(fz_nbytes), fz_unit_i32)
        values = [buf_copy_load(source_row, lane + fx.Int32(c * 64), unit_elems=fz_unit_i32)
            for c in range_constexpr(row_blocks)]
        scales = load_at(r_sc, token * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4), fx.Int32, 4,
            mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32))
        token_row = rank * fx.Int32(fz_mtpr) + token
        destination_row = _token_row(peer_rows + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
        for c in range_constexpr(row_blocks):
            buf_copy_store(destination_row, lane + fx.Int32(c * 64), values[c], unit_elems=fz_unit_i32)
        if lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32):
            store_at(scales, AddrBuffer(peer_scales), token_row * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4))
        # The stamp follows the row's own peer stores.
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        if lane == fx.Int32(0):
            store_at(payload_epoch, AddrBuffer(peer_stamps), token_row)


ORDERED_CHUNK_ROWS = 8
ORDERED_FLUSH_ROWS = 16


ORDERED_SKEW_DEN = 7


# fmt: off
@flyc.jit
def emit_ordered_choice(*, fz_total_experts, fz_npes, fz_tile_m, addr_disp, parity, dispatch_blocks, min_tiles,
    big_tokens, tokens, presend_all=0, skew_den=0):
# fmt: on
    """One wave of the owner CTA, before the launch gate (sched_gate, early histogram): decide from the bucket counts
    whether this launch's dedup rows go by the ordered senders or by the presend and the payload tasks, and store
    the choice in PAIR_READY word 2 + parity (the launch's parity), which every CTA reads after the gate.

    Ordered when the rank holds at least big_tokens tokens, or some destination looks skewed from here as it does to
    its own plan: with every source sending what this one does, its largest expert would hold at least
    1/ORDERED_SKEW_DEN of its m-tiles (each expert's rows padded to whole tiles; skew_den: 1/skew_den) and at least
    min_tiles of them.
    presend_all: a rank with at most this many tokens that would be ordered stores 2 instead: its presend sends
    every row."""
    rdisp = AddrBuffer(addr_disp)
    lane = fx.thread_idx.x & fx.Int32(63)
    r_lh = AddrBuffer(load_at(rdisp, fx.Int32(int(DispatchSlot.LOCAL_HIST)), fx.Int64, 1))
    fz_epr = fz_total_experts // fz_npes
    if lane == fx.Int32(0):
        comm_ops.wait_i32_until_equals(
            load_at(rdisp, fx.Int32(int(DispatchSlot.GROUP_DONE)), fx.Int64, 1), fx.Int32(dispatch_blocks))
    comm_ops.fence_agent_acquire()

    def _tiles(count):
        return (count * fx.Int32(fz_npes) + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)

    ordered = _tokens_ordered(tokens, big_tokens)
    for d in range_constexpr(fz_npes):
        lane_max = fx.Int32(0)
        lane_tiles = fx.Int32(0)
        for j in range_constexpr((fz_epr + 63) // 64):
            local = lane + fx.Int32(j * 64)
            count = load_at(r_lh, fx.Int32(d * fz_epr) + (local < fx.Int32(fz_epr)).select(local, fx.Int32(0)),
                fx.Int32, 1)
            count = (local < fx.Int32(fz_epr)).select(count, fx.Int32(0))
            lane_max = (count > lane_max).select(count, lane_max)
            lane_tiles = lane_tiles + _tiles(count)
        top = _tiles(_wave_reduce_max_i32(lane_max, lane))
        tiles = fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(lane_tiles, lane), 63))
        skewed = (top * fx.Int32(skew_den or ORDERED_SKEW_DEN) >= tiles) & (top >= fx.Int32(min_tiles))
        ordered = skewed.select(fx.Int32(1), ordered)
    if const_expr(presend_all > 0):
        ordered = ((ordered != fx.Int32(0)) & (tokens <= fx.Int32(presend_all))).select(fx.Int32(2), ordered)
    if lane == fx.Int32(0):
        store_at(ordered, AddrBuffer(load_at(rdisp, fx.Int32(int(DispatchSlot.PAIR_READY)), fx.Int64, 1)),
            fx.Int32(2) + parity)


# fmt: off
@flyc.jit
def emit_ordered_counts(*, fz_total_experts, fz_npes, addr_disp, parity, expected):
# fmt: on
    """Owner CTA, after group_done (ordered rows): snapshot the bucket counts for the ordered row senders (the payload
    zeroes local_hist expert by expert), restart their claim words, then publish PAIR_READY (unused with bucket
    pairs) as the senders' start flag."""
    rdisp = AddrBuffer(addr_disp)
    tid = fx.thread_idx.x
    r_lh = AddrBuffer(load_at(rdisp, fx.Int32(int(DispatchSlot.LOCAL_HIST)), fx.Int64, 1))
    r_copy = AddrBuffer(load_at(rdisp, fx.Int32(int(DispatchSlot.PAIR_BASE)), fx.Int64, 1))
    r_claim = AddrBuffer(load_at(rdisp, fx.Int32(int(DispatchSlot.LOCAL_CURSOR)), fx.Int64, 1))
    for ge in range(tid, fx.Int32(fz_total_experts), fx.Int32(512)):
        store_at(load_at(r_lh, ge, fx.Int32, 1), r_copy, ge, _SC0_SC1_CACHE)
    for word in range(tid, fx.Int32(fz_total_experts + fz_npes), fx.Int32(512)):
        store_at(fx.Int32(0), r_claim, word, _SC0_SC1_CACHE)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        comm_ops.fence_agent_release()
        comm_ops.store_i32_system(load_at(rdisp, fx.Int32(int(DispatchSlot.PAIR_READY)), fx.Int64, 1), parity, expected)


# fmt: off
@flyc.jit
def emit_ordered_rows(
    *, num_waves, fz_k, fz_epr, fz_mtpr, rank, fz_npes, fz_total_experts, fz_nbytes, fz_n_i32, fz_scale_n_i32,
    fz_enable_scales, addr_disp, addr_in_tok, addr_in_sc, addr_in_idx, parity, expected, lds_pool_ptr, fz_unit_i32=4,
    par_claim=False,
):
# fmt: on
    """Dedup rows in the destinations' consumption order (ordered rows): every sender CTA claims, for each
    destination, the next ORDERED_CHUNK_ROWS bucket slots of that destination's lowest unfinished local expert, sends
    the token rows those slots own (the token's first route to the destination, _first_route_to: one sender per
    (token, destination)) and stamps their arrival. A destination's rows so arrive expert by expert and slot by slot
    from every source, and every link stays busy whatever the buckets' sizes.

    The claims are rank-local atomics on LOCAL_CURSOR (a chunk counter per global expert, then a lowest-unfinished
    expert hint per destination), the counts are emit_ordered_counts' snapshot in PAIR_BASE; both are published with
    PAIR_READY, which does not wait for the plan (a dedup row's place does not depend on it).
    """
    assert num_waves * 64 >= fz_npes * ORDERED_CHUNK_ROWS, "one thread per (destination, chunk slot)"
    assert fz_npes & (fz_npes - 1) == 0
    rdisp = AddrBuffer(addr_disp)

    def dp(i):
        return load_at(rdisp, fx.Int32(int(i)), fx.Int64, 1)

    p_rx = dp(DispatchSlot.P2P_TOKEN)
    p_sc = dp(DispatchSlot.P2P_SCALE)
    p_row_arrived = dp(DispatchSlot.P2P_ROW_ARRIVED)
    a_claim = dp(DispatchSlot.LOCAL_CURSOR)
    r_copy = AddrBuffer(dp(DispatchSlot.PAIR_BASE))
    r_pair = AddrBuffer(dp(DispatchSlot.PAIR_ORDER))
    row_blocks, row_tail = _row_block_split(fz_n_i32, fz_unit_i32)
    r_sc = AddrBuffer(addr_in_sc, fx.Int32(fz_mtpr * fz_scale_n_i32 * 4))
    payload_epoch = (expected // fx.Int32(fz_npes)) * fx.Int32(2) - parity
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    lds_words = fx.recast_iter(fx.Int32, lds_pool_ptr)
    send_cnt = lds_words + 4
    # Per-destination words: hint at 8, then claim / begin / end, one stride each (4 words at most 4 ranks).
    stride = max(fz_npes, 4)
    assert fz_npes <= 8
    w_claim, w_begin, w_end = 16, 16 + stride, 16 + 2 * stride
    send_slots = lds_words + (16 + 4 * stride)

    def _put(word, value):
        fx.ptr_store(Vec.from_elements([value], fx.Int32), lds_words + word)

    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(dp(DispatchSlot.PAIR_READY) + fx.Int64(parity) * fx.Int64(4), expected)
        comm_ops.fence_agent_acquire()
        for d in range_constexpr(fz_npes):
            _put(8 + d, fx.Int32(0))
        _put(4, fx.Int32(0))
    fx.barrier()
    comm_ops.fence_agent_acquire()

    active = fx.Int32(0) == fx.Int32(0)
    while active:
        if const_expr(par_claim):
            if tid < fx.Int32(fz_npes):
                hint_addr = a_claim + fx.Int64(fx.Int32(fz_total_experts) + tid) * fx.Int64(4)
                hint = fx.Int32(comm_ops.atomic_add_agent(hint_addr, fx.Int32(0)))
                own = fx.Int32(fx.ptr_load(lds_words + (fx.Int32(8) + tid), result_type=T.i32))
                expert = (hint > own).select(hint, own)
                claimed = fx.Int32(-1)
                begin = fx.Int32(0)
                end = fx.Int32(0)
                searching = expert < fx.Int32(fz_epr)
                while searching:
                    ge = tid * fx.Int32(fz_epr) + expert
                    count = load_at(r_copy, ge, fx.Int32, 1)
                    chunk = fx.Int32(0)
                    if count > fx.Int32(0):
                        chunk = fx.Int32(comm_ops.atomic_add_agent(a_claim + fx.Int64(ge) * fx.Int64(4), fx.Int32(1)))
                    first = chunk * fx.Int32(ORDERED_CHUNK_ROWS)
                    got = first < count
                    limit = first + fx.Int32(ORDERED_CHUNK_ROWS)
                    claimed = got.select(ge, claimed)
                    begin = got.select(first, begin)
                    end = got.select((count < limit).select(count, limit), end)
                    expert = got.select(expert, expert + fx.Int32(1))
                    searching = (expert < fx.Int32(fz_epr)) & (claimed < fx.Int32(0))
                fx.ptr_store(expert, lds_words + (fx.Int32(8) + tid))
                if expert > hint:
                    store_at(expert, AddrBuffer(hint_addr), fx.Int32(0), _SC0_SC1_CACHE)
                fx.ptr_store(claimed, lds_words + (fx.Int32(w_claim) + tid))
                fx.ptr_store(begin, lds_words + (fx.Int32(w_begin) + tid))
                fx.ptr_store(end, lds_words + (fx.Int32(w_end) + tid))
        elif tid == fx.Int32(0):
            for d in range_constexpr(fz_npes):
                hint_addr = a_claim + fx.Int64((fz_total_experts + d) * 4)
                hint = fx.Int32(comm_ops.atomic_add_agent(hint_addr, fx.Int32(0)))
                own = fx.Int32(fx.ptr_load(lds_words + (8 + d), result_type=T.i32))
                expert = (hint > own).select(hint, own)
                claimed = fx.Int32(-1)
                begin = fx.Int32(0)
                end = fx.Int32(0)
                searching = expert < fx.Int32(fz_epr)
                while searching:
                    ge = fx.Int32(d * fz_epr) + expert
                    count = load_at(r_copy, ge, fx.Int32, 1)
                    chunk = fx.Int32(0)
                    if count > fx.Int32(0):
                        chunk = fx.Int32(comm_ops.atomic_add_agent(a_claim + fx.Int64(ge) * fx.Int64(4), fx.Int32(1)))
                    first = chunk * fx.Int32(ORDERED_CHUNK_ROWS)
                    got = first < count
                    limit = first + fx.Int32(ORDERED_CHUNK_ROWS)
                    claimed = got.select(ge, claimed)
                    begin = got.select(first, begin)
                    end = got.select((count < limit).select(count, limit), end)
                    expert = got.select(expert, expert + fx.Int32(1))
                    searching = (expert < fx.Int32(fz_epr)) & (claimed < fx.Int32(0))
                _put(8 + d, expert)
                if expert > hint:
                    store_at(expert, AddrBuffer(hint_addr), fx.Int32(0), _SC0_SC1_CACHE)
                _put(w_claim + d, claimed)
                _put(w_begin + d, begin)
                _put(w_end + d, end)
        fx.barrier()
        destination = tid & fx.Int32(fz_npes - 1)
        claimed = fx.Int32(fx.ptr_load(lds_words + w_claim + destination, result_type=T.i32))
        slot = fx.Int32(fx.ptr_load(lds_words + w_begin + destination, result_type=T.i32)) + tid // fx.Int32(fz_npes)
        slot_end = fx.Int32(fx.ptr_load(lds_words + w_end + destination, result_type=T.i32))
        any_claim = fx.Int32(-1)
        for d in range_constexpr(fz_npes):
            other_claim = fx.Int32(fx.ptr_load(lds_words + (w_claim + d), result_type=T.i32))
            any_claim = (other_claim > any_claim).select(other_claim, any_claim)
        active = any_claim >= fx.Int32(0)
        if (tid < fx.Int32(fz_npes * ORDERED_CHUNK_ROWS)) & (claimed >= fx.Int32(0)) & (slot < slot_end):
            wk = load_at(r_pair, claimed * fx.Int32(fz_mtpr) + slot, fx.Int32, 1)
            source_token = wk // fx.Int32(fz_k)
            if _first_route_to(addr_in_idx, source_token, wk % fx.Int32(fz_k), claimed, fz_k=fz_k, fz_epr=fz_epr,
                    fz_total_experts=fz_total_experts):
                sent = fx.atomic_add(send_cnt, fx.Int32(1), syncscope="workgroup")
                fx.ptr_store(source_token | (destination << fx.Int32(24)), send_slots + sent)
        fx.barrier()
        listed = fx.Int32(fx.rocdl.readfirstlane(T.i32, send_cnt[0]))
        flush = (listed >= fx.Int32(ORDERED_FLUSH_ROWS)) | ~active
        num_sent = flush.select(listed, fx.Int32(0))
        for first in range(warp, num_sent, fx.Int32(2 * num_waves)):
            second = first + fx.Int32(num_waves)
            has_second = second < num_sent
            pair = [first, has_second.select(second, first)]
            entries = [fx.Int32(fx.rocdl.readfirstlane(T.i32, send_slots[i])) for i in pair]
            values = []
            for entry in entries:
                token = entry & fx.Int32(0xFFFFFF)
                source_row = _token_row(addr_in_tok + fx.Int64(token) * fx.Int64(fz_nbytes), fz_unit_i32)
                row_values = [buf_copy_load(source_row, lane + fx.Int32(c * 64), unit_elems=fz_unit_i32)
                    for c in range_constexpr(row_blocks)]
                if const_expr(row_tail):
                    row_values.append(_load_row_tail(source_row, lane, row_blocks, row_tail, fz_unit_i32))
                if const_expr(fz_enable_scales):
                    row_values.append(load_at(r_sc, token * fx.Int32(fz_scale_n_i32)
                        + lane * fx.Int32(4), fx.Int32, 4, mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32)))
                values.append(row_values)

            def _store_row(entry, row_values):
                to = entry >> fx.Int32(24)
                token_row = rank * fx.Int32(fz_mtpr) + (entry & fx.Int32(0xFFFFFF))
                destination_row = _token_row(ptr_buf_tensor(p_rx, fx.Int64)[to]
                    + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
                for c in range_constexpr(row_blocks):
                    buf_copy_store(destination_row, lane + fx.Int32(c * 64), row_values[c], unit_elems=fz_unit_i32)
                if const_expr(row_tail):  # noqa: SIM102
                    if lane < fx.Int32(row_tail):
                        buf_copy_store(destination_row, lane + fx.Int32(row_blocks * 64), row_values[row_blocks],
                            unit_elems=fz_unit_i32)
                if const_expr(fz_enable_scales):  # noqa: SIM102
                    if lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32):
                        store_at(row_values[-1], AddrBuffer(load_at(AddrBuffer(p_sc), to, fx.Int64, 1)),
                            token_row * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4))

            def _stamp_row(entry):
                to = entry >> fx.Int32(24)
                token_row = rank * fx.Int32(fz_mtpr) + (entry & fx.Int32(0xFFFFFF))
                store_at(payload_epoch, AddrBuffer(load_at(AddrBuffer(p_row_arrived), to, fx.Int64, 1)), token_row)

            _store_row(entries[0], values[0])
            if has_second:
                _store_row(entries[1], values[1])
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if lane == fx.Int32(0):
                _stamp_row(entries[0])
                if has_second:
                    _stamp_row(entries[1])
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        # Past the barrier: every wave has read the list's length (a reset next to the read loses the rows of a
        # wave that reads after it).
        if flush & (tid == fx.Int32(0)):
            _put(4, fx.Int32(0))


def _ret_merge_bits(
    addr_in_idx, source_token, topk_slot, expert, rank, rows, *, fz_k, fz_epr, fz_total_experts, routes=None
):
    """Bits 27..31 of a route's id (ret_merge): the other routes its row is merged with, the first `rows` top-k slots
    of its token routed to the same remote rank, slot j as bit j below this route's slot and bit j - 1 above it.
    0: the route's row is returned on its own. ``routes``: the token's experts, where already loaded."""
    assert fz_k <= 6
    destination = expert // fx.Int32(fz_epr)
    bits = fx.Int32(0)
    before = fx.Int32(0)
    mine = fx.Int32(0) != fx.Int32(0)
    for j in range_constexpr(fz_k):
        if const_expr(routes is None):
            other = load_at(AddrBuffer(addr_in_idx), source_token * fx.Int32(fz_k) + fx.Int32(j), fx.Int32, 1)
        else:
            other = routes[j]
        same = (other >= fx.Int32(0)) & (other < fx.Int32(fz_total_experts)) & (
            other // fx.Int32(fz_epr) == destination)
        member = same & (before < fx.Int32(rows))
        before = before + same.select(fx.Int32(1), fx.Int32(0))
        own = fx.Int32(j) == topk_slot
        mine = mine | (member & own)
        below = fx.Int32(1 << j) if j < 5 else fx.Int32(0)
        above = fx.Int32(1 << (j - 1)) if j > 0 else fx.Int32(0)
        bits = bits | (member & ~own).select((fx.Int32(j) < topk_slot).select(below, above), fx.Int32(0))
    return (mine & (destination != rank)).select(bits, fx.Int32(0)) << fx.Int32(27)


def _first_route_to(addr_in_idx, source_token, topk_slot, expert, *, fz_k, fz_epr, fz_total_experts):
    """Whether the route (source_token, topk_slot) to global expert `expert` is the token's route to the lowest
    expert of that destination rank: producers walk a destination's experts in ascending order, so that route's
    payload task runs first."""
    first = fx.Int32(1) == fx.Int32(1)
    destination = expert // fx.Int32(fz_epr)
    for j in range_constexpr(fz_k):
        other = load_at(AddrBuffer(addr_in_idx), source_token * fx.Int32(fz_k) + fx.Int32(j), fx.Int32, 1)
        same = (other >= fx.Int32(0)) & (other < fx.Int32(fz_total_experts)) & (
            other // fx.Int32(fz_epr) == destination)
        earlier = (other < expert) | ((other == expert) & (fx.Int32(j) < topk_slot))
        first = first & ~(same & earlier)
    return first


# fmt: off
@flyc.jit
def emit_decode_headers(*, num_waves, fz_npes, fz_epr, fz_k, fz_mtpr, rank, addr_disp, addr_in_wts,
    producer_slot, parity, expected, chunk, tile_m, route_ids, tokens_i32, ret_merge=0):
# fmt: on
    """One wave per (destination, expert) sends its headers. Activations left at the epoch gate."""
    disp = ptr_buf_tensor(addr_disp, fx.Int64)

    def ptr(slot):
        return disp[fx.Int32(int(slot))]

    dst = producer_slot % fx.Int32(fz_npes)
    lane = fx.thread_idx.x & fx.Int32(63)
    wave = fx.thread_idx.x >> fx.Int32(6)
    local = (producer_slot // fx.Int32(fz_npes)) * fx.Int32(num_waves) + wave
    expert = dst * fx.Int32(fz_epr) + local
    hist = AddrBuffer(ptr(DispatchSlot.LOCAL_HIST))
    pairs = AddrBuffer(ptr(DispatchSlot.PAIR_ORDER))
    weights = AddrBuffer(addr_in_wts)
    srcmap = AddrBuffer(ptr_buf_tensor(ptr(DispatchSlot.P2P_SRCMAP), fx.Int64)[dst])
    wts = AddrBuffer(ptr_buf_tensor(ptr(DispatchSlot.P2P_WEIGHT), fx.Int64)[dst])
    ready = ptr_buf_tensor(ptr(DispatchSlot.P2P_TILE_READY), fx.Int64)[dst]
    # The wave finds its expert's routes itself, 64 tokens a block, ahead of the destination's plan: a route's row
    # is its rank in token order. All loads of a round go out together.
    # Bounded by the rank's routes: a rank without rows passes null inputs and reads no memory.
    route_bytes = tokens_i32 * fx.Int32(fz_k * 4)
    ids = AddrBuffer(route_ids, route_bytes)
    route_weights = AddrBuffer(addr_in_wts, route_bytes)
    blocks = fz_mtpr // 64
    low = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
    words = []
    for b in range_constexpr(blocks):
        token_b = fx.Int32(b * 64) + lane
        has_b = token_b < tokens_i32
        first = has_b.select(token_b, fx.Int32(0)) * fx.Int32(fz_k)
        words.append((has_b, load_at(ids, first, fx.Int32, 4), load_at(ids, first + fx.Int32(4), fx.Int32, 2)))
    picks = []
    found = fx.Int32(0)
    for b in range_constexpr(blocks):
        has_b, w4, w2 = words[b]
        pick = fx.Int32(-1)
        for s in range_constexpr(fz_k):
            word = w4[s] if const_expr(s < 4) else w2[s - 4]
            pick = (has_b & (word == expert)).select(fx.Int32(s), pick)
        hit = pick >= fx.Int32(0)
        mask = fx.Int64(rocdl.ballot(T.i64, hit))
        place = found + fx.Int32(fx.Int64(fx.math.ctpop(mask & low)))
        found = found + fx.Int32(fx.Int64(fx.math.ctpop(mask)))
        found_at = hit.select((fx.Int32(b * 64) + lane) * fx.Int32(fz_k) + pick, fx.Int32(0))
        picks.append((hit, pick, place, load_at(route_weights, found_at, fx.Int32, 1)))
    if fx.thread_idx.x == fx.Int32(0):
        index = parity * fx.Int32(fz_npes) + dst
        comm_ops.wait_i32_until_equals(ptr(DispatchSlot.PLAN_READY) + fx.Int64(index) * fx.Int64(4), expected)
        comm_ops.fence_system_acquire()
    fx.barrier()
    if local < fx.Int32(fz_epr):
        count = load_at(hist, expert, fx.Int32, 1)
        base = ptr_buf_tensor(ptr(DispatchSlot.TASK_ROW_BASE), fx.Int32)[expert]
        if count > fx.Int32(0):
            # A token that names the expert twice has more routes than hits: keep the bucket's order then.
            use_pairs = fx.Int32(fx.rocdl.readfirstlane(T.i32, count)) != fx.Int32(
                fx.rocdl.readfirstlane(T.i32, found))
            if ~use_pairs:
                for b in range_constexpr(blocks):
                    hit, pick, place, weight = picks[b]
                    if hit:
                        source = (rank * fx.Int32(fz_mtpr) + fx.Int32(b * 64) + lane) | (pick << fx.Int32(24))
                        if const_expr(ret_merge):
                            _, w4, w2 = words[b]
                            source = source | _ret_merge_bits(None, None, pick, expert, rank, ret_merge, fz_k=fz_k,
                                fz_epr=fz_epr, fz_total_experts=fz_npes * fz_epr,
                                routes=[w4[s] if s < 4 else w2[s - 4] for s in range(fz_k)])
                        store_at(weight, wts, base + place)
                        store_at(source, srcmap, base + place)
            if use_pairs:
                for row in range(lane, count, fx.Int32(64)):
                    route = load_at(pairs, expert * fx.Int32(fz_mtpr) + row, fx.Int32, 1)
                    token = route // fx.Int32(fz_k)
                    slot = route - token * fx.Int32(fz_k)
                    source = (rank * fx.Int32(fz_mtpr) + token) | (slot << fx.Int32(24))
                    if const_expr(ret_merge):
                        source = source | _ret_merge_bits(route_ids, token, slot, expert, rank, ret_merge, fz_k=fz_k,
                            fz_epr=fz_epr, fz_total_experts=fz_npes * fz_epr)
                    store_at(load_at(weights, route, fx.Int32, 1), wts, base + row)
                    store_at(source, srcmap, base + row)

            # Same uncached peer stores as _publish_tile_range(no_chunk_release). Only this wave
            # writes the expert's headers, so a VMEM drain orders all its stores before publication.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            comm_ops.fence_release(fx.rocdl.SyncScope.WorkgroupOneAs)
            # One lane per intersected tile. The destination still counts *chunks* per tile:
            # if a chunk boundary falls strictly inside the intersection, contribute twice.
            tile = base // fx.Int32(tile_m) + lane
            lo = tile * fx.Int32(tile_m) - base
            hi = lo + fx.Int32(tile_m)
            if lo < count:
                first = (lo < fx.Int32(0)).select(fx.Int32(0), lo)
                last = (hi < count).select(hi, count) - fx.Int32(1)
                inc = last // fx.Int32(chunk) - first // fx.Int32(chunk) + fx.Int32(1)
                comm_ops.atomic_add_system(ready + fx.Int64(tile) * fx.Int64(4), inc)
            if lane == fx.Int32(0):
                store_at(fx.Int32(0), hist, expert)


# fmt: off
@flyc.jit
def emit_dispatch_payload(
    *, num_waves, fz_epr, fz_k, fz_mtpr, rank, fz_total_experts, fz_nbytes, fz_n_i32, fz_safe_end_i32,
    fz_scale_n_i32, fz_enable_scales, addr_disp, addr_in_tok, addr_in_wts, addr_in_sc, dispatch_blocks,
    producer_slot, parity, expected, producers_per_destination, chunks_per_destination, payload_chunk_rows,
    dedup=False, addr_in_idx=None, merge_release=False, skip_payload_ready=False, chunk_release=True,
    batch_rows=False, lds_pool_ptr=None, presend_experts=0, bucket_pairs=False, presend_limit=None,
    ret_merge=0,
    hoist_peer=False, fz_unit_i32=4, tile_rows=0, src_plan=None, wave_tasks=False,
):
# fmt: on
    """Produce independently publishable expert payloads from a compact plan.

    Each (expert, chunk of payload_chunk_rows source rows) is one task; a chunk publishes the destination tiles
    it completes, and the last chunk of an expert publishes the expert.

    dedup: a route writes only its header to its payload row; the token row and its scales go once per
    (token, destination), from the token's first route there, to row rank * mtpr + token of the destination's
    payload buffers. The chunk that sent a token row then stamps the destination's ROW_ARRIVED word of that row
    with the launch epoch; GEMM1 waits for the stamps of its tile's rows.

    chunk_release=False (merge_release): a chunk publishes its tiles without a system release (an L2 writeback).

    batch_rows (set with dedup): a chunk resolves its routes one per thread, lists the token rows it sends in LDS
    (lds_pool_ptr), then its waves copy them. The token-scale reads are bounded by the mtpr-row scale buffer: a row's
    scales take its first lanes, and the masked loads of the other lanes move past the buffer bound, which without it
    is 4 GiB, so they would read 2 GiB past the buffer and fault where nothing is mapped there. A lane copies
    fz_unit_i32 dwords per column block of the row (_token_row).

    presend_experts (batch_rows): emit_presend already sent the token rows whose lowest expert at the destination is
    below presend_experts (presend_limit, when given).

    wave_tasks: before the task loop, the producer's chunk-0 tasks whose expert holds at most 64 routes of this source
    run one a wave, a round of num_waves experts: their route headers, one drain, the tile publications in parallel,
    then the round's listed token rows and their stamps (GEMM1 waits for a tile's rows by their stamps); the loop then
    runs only when some task was left (those done read a zero count there).

    hoist_peer: the destination's rows per tile (set before its launch handshake) is read before the plan wait and its
    ready-order flag once after it, instead of after the wait and in every chunk publish (two XGMI reads off the
    first chunk's path).
    """
    assert merge_release or chunk_release
    assert dedup == batch_rows
    assert not presend_experts or batch_rows
    if const_expr(batch_rows):
        row_blocks, row_tail = _row_block_split(fz_n_i32, fz_unit_i32)
        assert payload_chunk_rows <= num_waves * 64
        assert not fz_enable_scales or fz_scale_n_i32 % 4 == 0
        r_sc = AddrBuffer(addr_in_sc, fx.Int32(fz_mtpr * fz_scale_n_i32 * 4))
        # The chunk's sent-row list in the (then idle) LDS pool: a count at word 4, the rows from word 16.
        lds_words = fx.recast_iter(fx.Int32, lds_pool_ptr)
        send_cnt = lds_words + 4
        send_slots = lds_words + 16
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
    if const_expr(dedup):
        p_row_arrived = dp(DispatchSlot.P2P_ROW_ARRIVED)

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
        if const_expr(skip_payload_ready):
            # Nothing reads payload_ready (GEMM1 waits on tile_ready / ROW_ARRIVED): only reset the histogram.
            store_at(fx.Int32(0), r_lh, ge)
            return
        comm_ops.fence_system_release()
        ready_remote = load_at(AddrBuffer(p_payload_ready), destination, fx.Int64, 1)
        ready_index = parity * fx.Int32(fz_epr) + local_expert
        comm_ops.atomic_add_system(ready_remote + fx.Int64(ready_index) * fx.Int64(4), fx.Int32(1))
        store_at(fx.Int32(0), r_lh, ge)

    def _finish_task(destination, local_expert, ge, num_chunks, needs_release=None):
        if const_expr(needs_release is None):
            comm_ops.fence_system_release()
        else:
            if needs_release:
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
    if const_expr(src_plan is not None):
        # (ALL_COUNTS address, count tag, tile rows): a wave holds the destination's experts one per lane, waits for
        # this launch's counts of every source, and derives what _plan_expert_slice sends: each expert's row base
        # for this source (LDS words from sp_base) and the destination's ready-order flag (LDS word 8).
        assert hoist_peer and batch_rows and tile_rows > 0 and dedup
        sp_all, sp_tag, sp_tile = src_plan
        sp_base = lds_words + 1024
        sp_chunks = (fz_epr + 63) // 64
        destination_ready_rows = fx.Int32(tile_rows)
        destination_ready_order = fx.Int32(0)
        # Every wave computes the same values (no cross-wave exchange); wave 0 stores them.
        sp_index = []
        for sp_c in range_constexpr(sp_chunks):
            sp_e = fx.Int32(sp_c * 64) + lane
            sp_safe = (sp_e < fx.Int32(fz_epr)).select(sp_e, fx.Int32(0))
            sp_index += [
                fx.Int32(sp_s * fz_total_experts) + producer_destination * fx.Int32(fz_epr) + sp_safe
                for sp_s in range_constexpr(num_destinations)
            ]
        sp_counts = _spin_tagged_counts(sp_all, sp_index, sp_tag)
        sp_carry = fx.Int32(0)
        sp_max = fx.Int32(0)
        for sp_c in range_constexpr(sp_chunks):
            sp_e = fx.Int32(sp_c * 64) + lane
            sp_valid = sp_e < fx.Int32(fz_epr)
            sp_total = fx.Int32(0)
            sp_before = fx.Int32(0)
            for sp_s in range_constexpr(num_destinations):
                sp_n = sp_valid.select(sp_counts[sp_c * num_destinations + sp_s], fx.Int32(0))
                sp_before = sp_before + (fx.Int32(sp_s) < rank).select(sp_n, fx.Int32(0))
                sp_total = sp_total + sp_n
            sp_tiles = (sp_total + fx.Int32(sp_tile - 1)) // fx.Int32(sp_tile)
            sp_padded = sp_tiles * fx.Int32(sp_tile)
            sp_incl = _wave_inclusive_scan_i32(sp_padded, lane)
            if sp_valid & (tid < fx.Int32(64)):
                fx.ptr_store(sp_carry + sp_incl - sp_padded + sp_before, sp_base + sp_e)
            sp_carry = sp_carry + fx.Int32(fx.rocdl.readlane(T.i32, sp_incl, 63))
            sp_cmax = _wave_reduce_max_i32(sp_tiles, lane)
            sp_max = (sp_cmax > sp_max).select(sp_cmax, sp_max)
        if tid == fx.Int32(0):
            fx.ptr_store((sp_max * fx.Int32(8 * sp_tile) >= sp_carry).select(fx.Int32(1), fx.Int32(0)),
                lds_words + 8)
        fx.barrier()
        if tid == fx.Int32(0):
            destination_ready_order = fx.Int32(fx.ptr_load(lds_words + 8, result_type=T.i32))
            if destination_ready_order != fx.Int32(0):
                # Completion-ordered tiles: the publications read the plan's expected counts.
                comm_ops.wait_i32_until_equals(a_plan_ready + fx.Int64(ready_index) * fx.Int64(4), expected)
                comm_ops.fence_system_acquire()
    elif const_expr(hoist_peer):
        destination_ready_rows = fx.Int32(0)
        destination_ready_order = fx.Int32(0)
        if const_expr(tile_rows > 0):
            # free_launch: the destination may still be in its previous launch; every rank runs this config.
            destination_ready_rows = fx.Int32(tile_rows)
        elif tid == fx.Int32(0):
            remote_ready_rows = load_at(AddrBuffer(p_payload_ready_rows), producer_destination, fx.Int64, 1)
            destination_ready_rows = load_at(AddrBuffer(remote_ready_rows), fx.Int32(0), fx.Int32, 1)
        if tid == fx.Int32(0):
            comm_ops.wait_i32_until_equals(a_plan_ready + fx.Int64(ready_index) * fx.Int64(4), expected)
            comm_ops.fence_system_acquire()
            # The destination stored its ready-order flag before publishing this plan.
            destination_ready_order = load_at(
                AddrBuffer(load_at(AddrBuffer(p_ready_tail), producer_destination, fx.Int64, 1)), fx.Int32(1),
                fx.Int32, 1)
    else:
        if tid == fx.Int32(0):
            comm_ops.wait_i32_until_equals(a_plan_ready + fx.Int64(ready_index) * fx.Int64(4), expected)
            comm_ops.fence_system_acquire()
        destination_ready_rows = fx.Int32(0)
        if tid == fx.Int32(0):
            remote_ready_rows = load_at(AddrBuffer(p_payload_ready_rows), producer_destination, fx.Int64, 1)
            destination_ready_rows = load_at(AddrBuffer(remote_ready_rows), fx.Int32(0), fx.Int32, 1)
    assert not ret_merge or (batch_rows and dedup)
    fx.barrier()
    if const_expr(wave_tasks):
        assert batch_rows and dedup and bucket_pairs and skip_payload_ready and hoist_peer and merge_release
        assert payload_chunk_rows >= 64 and num_waves * 64 + 16 <= 1024
        assert not row_tail, "wave_tasks copies whole 64-lane column blocks only: the token row has a partial block"
        # Thread 0 holds the destination's rows per tile and ready-order flag: every wave publishes here.
        if tid == fx.Int32(0):
            fx.ptr_store(fx.Int32(0), lds_words + 10)
            fx.ptr_store(destination_ready_order, lds_words + 11)
            fx.ptr_store(destination_ready_rows, lds_words + 12)
        fx.barrier()
        wt_order = fx.Int32(fx.ptr_load(lds_words + 11, result_type=T.i32))
        wt_tile_rows = fx.Int32(fx.ptr_load(lds_words + 12, result_type=T.i32))
        wt_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, warp))
        wt_tasks = (fx.Int32(fz_epr) - task0 + task_stride - fx.Int32(1)) // task_stride
        wt_destination = producer_destination
        wt_wts = AddrBuffer(load_at(AddrBuffer(p_wts), wt_destination, fx.Int64, 1))
        wt_srcmap = AddrBuffer(load_at(AddrBuffer(p_sm), wt_destination, fx.Int64, 1))
        wt_token = load_at(AddrBuffer(p_rx), wt_destination, fx.Int64, 1)
        if const_expr(fz_enable_scales):
            wt_scale = AddrBuffer(load_at(AddrBuffer(p_sc), wt_destination, fx.Int64, 1))
        wt_arrived = AddrBuffer(load_at(AddrBuffer(p_row_arrived), wt_destination, fx.Int64, 1))
        for wt_first in range(fx.Int32(0), wt_tasks, fx.Int32(num_waves)):
            wt_k = wt_first + wt_wave
            wt_valid = wt_k < wt_tasks
            # Chunk 0: no rotation, the task index is the local expert.
            wt_expert = task0 + wt_valid.select(wt_k, fx.Int32(0)) * task_stride
            wt_ge = wt_destination * fx.Int32(fz_epr) + wt_expert
            wt_count_lane = fx.Int32(0)
            wt_base_lane = fx.Int32(0)
            if lane == fx.Int32(0):
                wt_count_lane = load_at(r_lh, wt_ge, fx.Int32, 1)
                if const_expr(src_plan is not None):
                    wt_base_lane = fx.Int32(fx.ptr_load(sp_base + wt_expert, result_type=T.i32))
                else:
                    wt_base_lane = load_at(r_mb, wt_ge, fx.Int32, 1)
            wt_count = fx.Int32(fx.rocdl.readfirstlane(T.i32, wt_count_lane))
            wt_base = fx.Int32(fx.rocdl.readfirstlane(T.i32, wt_base_lane))
            wt_fit = wt_valid & (wt_count <= fx.Int32(64))
            if tid == fx.Int32(0):
                fx.ptr_store(fx.Int32(0), send_cnt + 0)
            if (lane == fx.Int32(0)) & wt_valid & (wt_count > fx.Int32(64)):
                # Left for the task loop (several chunks, or more routes than a wave has lanes).
                fx.atomic_add(lds_words + 10, fx.Int32(1), syncscope="workgroup")
            fx.barrier()
            if wt_fit & (lane < wt_count):
                wk = load_at(r_pair, wt_ge * fx.Int32(fz_mtpr) + lane, fx.Int32, 1)
                source_token = wk // fx.Int32(fz_k)
                topk_slot = wk % fx.Int32(fz_k)
                weight = load_at(r_wts, wk, fx.Float32, 1)
                send = _first_route_to(addr_in_idx, source_token, topk_slot, wt_ge, fz_k=fz_k, fz_epr=fz_epr,
                    fz_total_experts=fz_total_experts)
                if const_expr(presend_experts > 0):
                    send = send & (wt_expert >= (
                        fx.Int32(presend_experts) if presend_limit is None else presend_limit))
                source_encoding = (rank * fx.Int32(fz_mtpr) + source_token) | (topk_slot << fx.Int32(24))
                if const_expr(ret_merge):
                    source_encoding = source_encoding | _ret_merge_bits(addr_in_idx, source_token, topk_slot, wt_ge,
                        rank, ret_merge, fz_k=fz_k, fz_epr=fz_epr, fz_total_experts=fz_total_experts)
                weight_bits = fx.Vector.from_elements([weight], fx.Float32).bitcast(fx.Int32)[0]
                store_at(weight_bits, wt_wts, wt_base + lane)
                store_at(source_encoding, wt_srcmap, wt_base + lane)
                if send:
                    slot = fx.atomic_add(send_cnt, fx.Int32(1), syncscope="workgroup")
                    fx.ptr_store(source_token, send_slots + slot)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            wt_sent = fx.Int32(fx.rocdl.readfirstlane(T.i32, send_cnt[0]))
            # The round's route headers are in place (drained before the barrier above): each wave publishes its
            # expert's tiles now; the listed token rows follow under their own arrival stamps.
            if wt_fit & (lane == fx.Int32(0)):
                _publish_tile_range(
                    p_tile_ready,
                    p_tile_expected,
                    p_ready_queue,
                    p_ready_epoch,
                    p_ready_tail,
                    wt_destination,
                    wt_base,
                    fx.Int32(0),
                    wt_count,
                    wt_tile_rows,
                    payload_epoch,
                    system_release=chunk_release,
                    known_ready_order=wt_order,
                )
                # The single chunk's _finish_task: the expert's histogram word restarts for the next launch.
                store_at(fx.Int32(0), r_lh, wt_ge)
            for first in range(row0, wt_sent, fx.Int32(2 * num_waves)):
                second = first + fx.Int32(num_waves)
                has_second = second < wt_sent
                pair = [first, has_second.select(second, first)]
                tokens = [fx.Int32(fx.rocdl.readfirstlane(T.i32, send_slots[i])) for i in pair]
                values = []
                for token in tokens:
                    source_row = _token_row(addr_in_tok + fx.Int64(token) * fx.Int64(fz_nbytes), fz_unit_i32)
                    row_values = [buf_copy_load(source_row, lane + fx.Int32(c * 64), unit_elems=fz_unit_i32)
                        for c in range_constexpr(row_blocks)]
                    if const_expr(fz_enable_scales):
                        row_values.append(load_at(r_sc, token * fx.Int32(fz_scale_n_i32)
                            + lane * fx.Int32(4), fx.Int32, 4, mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32)))
                    values.append(row_values)

                def _wt_store_row(token, row_values):
                    token_row = rank * fx.Int32(fz_mtpr) + token
                    destination_row = _token_row(wt_token + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
                    for c in range_constexpr(row_blocks):
                        buf_copy_store(destination_row, lane + fx.Int32(c * 64), row_values[c], unit_elems=fz_unit_i32)
                    if const_expr(fz_enable_scales):  # noqa: SIM102
                        if lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32):
                            store_at(row_values[-1], wt_scale,
                                token_row * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4))

                _wt_store_row(tokens[0], values[0])
                if has_second:
                    _wt_store_row(tokens[1], values[1])
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            for i in range(tid, wt_sent, fx.Int32(num_waves * 64)):
                store_at(payload_epoch, wt_arrived, rank * fx.Int32(fz_mtpr) + send_slots[i])
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        # Nothing left and no later chunk rounds (whose experts are other producers' chunk-0 experts): the task loop
        # below does not run.
        task_limit = (
            (fx.Int32(fx.ptr_load(lds_words + 10, result_type=T.i32)) != fx.Int32(0))
            | (chunks_per_destination > fx.Int32(1))
        ).select(task_limit, fx.Int32(0))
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
            if const_expr(bucket_pairs):
                source_base_lane = ge * fx.Int32(fz_mtpr)
            else:
                source_base_lane = load_at(r_pair_base, ge, fx.Int32, 1)
            if const_expr(src_plan is not None):
                destination_base_lane = fx.Int32(fx.ptr_load(sp_base + local_expert, result_type=T.i32))
            else:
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
        if const_expr(batch_rows):
            # One thread per route resolves the route (header, first route to the destination) in parallel, so a
            # wave's row copy no longer waits for the route loads in turn; waves then copy the sent rows two at a
            # time with every load issued before the stores.
            if tid == fx.Int32(0):
                fx.ptr_store(fx.Int32(0), send_cnt + 0)
            fx.barrier()
            route_row = row_begin + tid
            if route_row < row_end:
                wk = load_at(r_pair, source_base + route_row, fx.Int32, 1)
                source_token = wk // fx.Int32(fz_k)
                topk_slot = wk % fx.Int32(fz_k)
                weight = load_at(r_wts, wk, fx.Float32, 1)
                send = _first_route_to(addr_in_idx, source_token, topk_slot, ge, fz_k=fz_k, fz_epr=fz_epr,
                    fz_total_experts=fz_total_experts)
                if const_expr(presend_experts > 0):
                    send = send & (local_expert >= (
                        fx.Int32(presend_experts) if presend_limit is None else presend_limit))
                source_encoding = (rank * fx.Int32(fz_mtpr) + source_token) | (topk_slot << fx.Int32(24))
                if const_expr(ret_merge):
                    source_encoding = source_encoding | _ret_merge_bits(addr_in_idx, source_token, topk_slot, ge,
                        rank, ret_merge, fz_k=fz_k, fz_epr=fz_epr, fz_total_experts=fz_total_experts)
                weight_bits = fx.Vector.from_elements([weight], fx.Float32).bitcast(fx.Int32)[0]
                store_at(weight_bits, wts_remote_rsrc, destination_base + route_row)
                store_at(source_encoding, srcmap_remote_rsrc, destination_base + route_row)
                if send:
                    slot = fx.atomic_add(send_cnt, fx.Int32(1), syncscope="workgroup")
                    fx.ptr_store(source_token, send_slots + slot)
            fx.barrier()
            num_sent = fx.Int32(fx.rocdl.readfirstlane(T.i32, send_cnt[0]))
            for first in range(row0, num_sent, fx.Int32(2 * num_waves)):
                second = first + fx.Int32(num_waves)
                has_second = second < num_sent
                pair = [first, has_second.select(second, first)]
                tokens = [fx.Int32(fx.rocdl.readfirstlane(T.i32, send_slots[i])) for i in pair]
                values = []
                for token in tokens:
                    source_row = _token_row(addr_in_tok + fx.Int64(token) * fx.Int64(fz_nbytes), fz_unit_i32)
                    row_values = [buf_copy_load(source_row, lane + fx.Int32(c * 64), unit_elems=fz_unit_i32)
                        for c in range_constexpr(row_blocks)]
                    if const_expr(row_tail):
                        row_values.append(_load_row_tail(source_row, lane, row_blocks, row_tail, fz_unit_i32))
                    if const_expr(fz_enable_scales):
                        row_values.append(load_at(r_sc, token * fx.Int32(fz_scale_n_i32)
                            + lane * fx.Int32(4), fx.Int32, 4, mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32)))
                    values.append(row_values)

                def _store_row(token, row_values):
                    token_row = rank * fx.Int32(fz_mtpr) + token
                    destination_row = _token_row(token_remote + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
                    for c in range_constexpr(row_blocks):
                        buf_copy_store(destination_row, lane + fx.Int32(c * 64), row_values[c], unit_elems=fz_unit_i32)
                    if const_expr(row_tail):  # noqa: SIM102
                        if lane < fx.Int32(row_tail):
                            buf_copy_store(destination_row, lane + fx.Int32(row_blocks * 64), row_values[row_blocks],
                                unit_elems=fz_unit_i32)
                    if const_expr(fz_enable_scales):  # noqa: SIM102
                        if lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32):
                            store_at(row_values[-1], scale_remote_rsrc,
                                token_row * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4))

                _store_row(tokens[0], values[0])
                if has_second:
                    _store_row(tokens[1], values[1])
        else:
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
                    source_encoding = (rank * fx.Int32(fz_mtpr) + source_token) | (topk_slot << fx.Int32(24))
                    weight_bits = fx.Vector.from_elements([weight], fx.Float32).bitcast(fx.Int32)[0]
                    store_at(weight_bits, wts_remote_rsrc, destination_row)
                    store_at(source_encoding, srcmap_remote_rsrc, destination_row)

                if lane == fx.Int32(0):
                    _copy_route_header()

                def _copy_row_data(data_row):
                    if const_expr(fz_enable_scales):
                        scale_lane = lane
                        if const_expr(fz_scale_n_i32 % 4 == 0):
                            scale_offset = scale_lane * fx.Int32(4)
                            if scale_offset < fx.Int32(fz_scale_n_i32):
                                scale = load_at(AddrBuffer(addr_in_sc), source_token * fx.Int32(fz_scale_n_i32) + scale_offset, fx.Int32, 4)
                                store_at(scale, scale_remote_rsrc, data_row * fx.Int32(fz_scale_n_i32) + scale_offset)
                        elif scale_lane < fx.Int32(fz_scale_n_i32):
                            scale = load_at(AddrBuffer(addr_in_sc), source_token * fx.Int32(fz_scale_n_i32) + scale_lane, fx.Int32, 1)
                            store_at(scale, scale_remote_rsrc, data_row * fx.Int32(fz_scale_n_i32) + scale_lane)
                    source_rsrc = AddrBuffer(addr_in_tok + fx.Int64(source_token) * fx.Int64(fz_nbytes))
                    destination_rsrc = AddrBuffer(token_remote + fx.Int64(data_row) * fx.Int64(fz_nbytes))
                    _copy_token_row(
                        source_rsrc,
                        destination_rsrc,
                        lane,
                        fz_safe_end_i32=fz_safe_end_i32,
                        fz_n_i32=fz_n_i32,
                    )

                _copy_row_data(destination_row)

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
                    system_release=chunk_release,
                    known_ready_order=destination_ready_order if hoist_peer else None,
                )
                if const_expr(merge_release):
                    # _publish_tile_range's release already ordered this chunk's stores before the chunk_done RMW.
                    _finish_task(destination, local_expert, ge, num_chunks, needs_release=row_end <= row_begin)
                else:
                    _finish_task(destination, local_expert, ge, num_chunks)
            fx.barrier()
            if const_expr(dedup):
                # Every wave drained its token-row stores before thread 0's publish fence: stamp the token rows
                # this chunk sent.
                row_arrived_rsrc = AddrBuffer(load_at(AddrBuffer(p_row_arrived), destination, fx.Int64, 1))
                for i in range(tid, num_sent, fx.Int32(num_waves * 64)):
                    token_row = rank * fx.Int32(fz_mtpr) + send_slots[i]
                    store_at(payload_epoch, row_arrived_rsrc, token_row)


_BUFFER_OFFSET_ABI_BYTES = 1 << 31


# fmt: off
def derive_gemm2_unit_constants(*, model_dim, topk, npes, max_tok, experts, BM, BN, BK, NW=4,
    a_dtype="fp8", recv_cap=None, comb_inp_nbytes=None, g2_bf16_lds=False, p2p_quant_type="none",
    meta_rows=None):
# fmt: on
    """Validate one GEMM2 single-unit geometry and derive its LDS layout and transport sizes."""
    if NW not in (4, 8):
        raise ValueError(f"GEMM2 wave count NW must be 4 or 8, got {NW}")
    if BN % NW != 0 or (BN // NW) % 16 != 0:
        raise ValueError(f"BN={BN} must split into NW={NW} waves of 16-column MFMA subblocks")
    if BM % NW != 0:
        raise ValueError(f"BM={BM} must be divisible by NW={NW} (A-load rows / scatter rows per wave)")
    if BN // 8 > 64:
        raise ValueError(f"BN={BN} exceeds one 64-lane scatter row (BN // 8 <= 64)")
    if p2p_quant_type == "fp8_blockwise_1x32" and g2_bf16_lds:
        raise ValueError("fp8_blockwise_1x32 requires f32 CShuffle input (g2_bf16_lds=False)")
    if (BN // NW) // 16 >= 2 and ((BN // NW) // 16) % 2 != 0:
        raise ValueError(f"per-wave subblock count must be even (BN={BN}, NW={NW})")
    is_f8 = a_dtype == "fp8"
    aStages = kStages + 1
    KH_TILE_A = BK // (1 if is_f8 else 2)
    compute_lds_bytes = _gemm2_lds_bytes(BM, BN, BK, a_dtype, aStages, g2_bf16_lds)
    meta_rows = BM if meta_rows is None else int(meta_rows)
    lds_packed_off = compute_lds_bytes
    lds_weight_off = lds_packed_off + meta_rows * 4
    lds_peer_off = lds_weight_off + meta_rows * 4
    lds_flag_off = lds_peer_off + npes * 8
    lds_bytes = lds_flag_off + 16
    _recv_cap = npes * max_tok if recv_cap is None else int(recv_cap)
    _row_nbytes = scatter_row_nbytes(model_dim, p2p_quant_type)
    _comb_inp_nbytes = max_tok * topk * _row_nbytes if comb_inp_nbytes is None else int(comb_inp_nbytes)
    # Closest to the ABI: EP8 Kimi-K3 (top-16) at MTPR 32768 (test_large_m_buffers_fit_32bit_offsets).
    if not 0 < _comb_inp_nbytes < _BUFFER_OFFSET_ABI_BYTES:
        raise ValueError("MegaMoEV2 GEMM2 P2P buffer exceeds the 32-bit buffer-resource ABI")
    return {
        "is_f8": is_f8, "aStages": aStages, "KH_TILE_A": KH_TILE_A,
        "compute_lds_bytes": compute_lds_bytes, "lds_packed_off": lds_packed_off,
        "lds_weight_off": lds_weight_off, "lds_peer_off": lds_peer_off, "lds_flag_off": lds_flag_off,
        "lds_bytes": lds_bytes, "recv_cap": _recv_cap, "comb_inp_nbytes": _comb_inp_nbytes,
        "row_nbytes": _row_nbytes, "log2_max_tok": max_tok.bit_length() - 1, "mask_max_tok": max_tok - 1,
        "N_OUT": model_dim, "NW": NW,
    }


class RetMerge(NamedTuple):
    """Byte offsets, from the rank-local scale staging buffer, of the return-merge arena (Gemm2Knobs.ret_merge):
    per (pair, n-block) arrival counters, per pair close counters, per (pair, n-block) 16-byte scale groups and
    `rows` BF16 rows a pair; a pair is (remote source rank, token)."""

    rows: int
    off_done: int
    off_closed: int
    off_pscale: int
    off_stage: int
    row_bytes: int
    pscale_bytes: int
    total: int

    @classmethod
    def at(cls, spec, *, npes, mtpr, model_dim, bn):
        off, rows = spec
        # Peers are indexed (source - rank - 1) mod npes: a power-of-two rank count keeps the mask.
        assert npes & (npes - 1) == 0 and mtpr & (mtpr - 1) == 0
        pairs, nb = npes * mtpr, model_dim // bn
        off_closed = off + pairs * nb * 4
        off_pscale = off_closed + pairs * 4
        off_stage = ceildiv(off_pscale + pairs * nb * 16, 4096) * 4096
        return cls(rows, off, off_closed, off_pscale, off_stage, 2 * model_dim, pairs * nb * 16,
            off_stage + (npes - 1) * mtpr * rows * 2 * model_dim)


def ret_merge_offset(model_dim, bn, num_valid_max):
    """Where the return-merge arena starts: past the staged scales of any GEMM2 block_m."""
    return ceildiv((num_valid_max + 256) * (model_dim // bn) * 16, 1 << 16) << 16


# fmt: off
def make_gemm2_unit_emitter(*, model_dim, topk, npes, max_tok, experts, BM, BN, BK, NW=4, SBM=None,
    a_dtype="fp8", use_nt=True, INTER_MAX=8192, has_pad=False, g2_bhoist=True, g2_ascale_pf=True,
    recv_cap=None, comb_inp_nbytes=None, g2_bf16_lds=False, p2p_quant_type="none", p2p_cache_mod=2,
    p2p_row_nbytes=None, scale_stage_nbytes=0, a_dma_uniform=False, scale_close_sync=False,
    epi_lean=False, g2_as_lds=False, g2_fold=0, route_i8=False, u128=None, meta_batch=False, ret_merge=0,
    unit_weights=False, short16=False, decode=False):
# fmt: on
    """Build the single-unit (m_block, n_block) GEMM2 + weighted P2P scatter body.

    The body has the fused kernel's readiness side effects: m-block close + one remote token arrival per valid
    routed row. Returns ``(_emit_gemm2_unit, consts)``.
    The caller provides the LDS base (``SharedAllocator().allocate(...).peek()``) sized
    by ``consts["lds_bytes"]`` and must separate consecutive units with a block barrier.
    ``scale_stage_nbytes > 0``: each unit stages its FP8 row scales rank-locally and the
    m-block's closing unit sends each row's scales as whole 128-byte lines.
    ``scale_close_sync``: every wave of the closing unit drained its scale stores before a row's arrival count
    goes up (the arrival counts gate the Combine, not only a later barrier).
    ``g2_fold`` (BM64 with g2_as_lds): a unit whose ``fold`` flag is set also computes, scatters,
    and (as the closer) publishes the first 16 rows of the next m-block, its expert's tail of at most 16 rows,
    whose own units are skipped.
    The body's ``claim_ahead`` is called before the unit's drain.
    ``u128 = (a_look, w_groups, trim)`` (with g2_fold == BM == 64, SBM 128): the unit is the whole m-tile of an even
    m-block, both of its m-blocks (``fold`` always set): gemm2_compute_u128 runs the 128 rows, the epilogue takes the
    second m-block as the folded rows, and the first m-block's closing unit publishes both.

    ``unit_weights``: rows leave unweighted (the Combine applies the route weights).
    """
    SBM = BM if SBM is None else int(SBM)
    FOLD = int(g2_fold)
    U128 = u128 is not None
    # Only the active rows shrink. Metadata indices, scale-stage pitch and close counters stay BM64.
    ROWS = 16 if short16 else BM
    scatter_lean = 3 if decode and p2p_quant_type == "none" else 0
    assert not short16 or (BM == 64 and not FOLD and g2_as_lds and a_dtype == "fp8" and not has_pad)
    assert FOLD in (0, 16, 64) and (not FOLD or (g2_as_lds and BM == 64))
    assert not FOLD or scale_stage_nbytes or (decode and p2p_quant_type == "none")
    assert U128 == (FOLD == 64) and (not U128 or (SBM == 2 * BM and a_dtype == "fp8" and not has_pad))
    c = derive_gemm2_unit_constants(model_dim=model_dim, topk=topk, npes=npes,
        max_tok=max_tok, experts=experts, BM=BM, BN=BN, BK=BK, NW=NW, a_dtype=a_dtype,
        recv_cap=recv_cap, comb_inp_nbytes=comb_inp_nbytes, g2_bf16_lds=g2_bf16_lds,
        p2p_quant_type=p2p_quant_type, meta_rows=BM + FOLD)
    is_f8, aStages, KH_TILE_A = c["is_f8"], c["aStages"], c["KH_TILE_A"]
    if U128:
        # Two A buffers of SBM rows, then the m-tile's A scales, inside the epilogue's C region.
        assert c["compute_lds_bytes"] >= 2 * SBM * KH_TILE_A + u128_a_scale_bytes(INTER_MAX, NW, SBM)
    elif g2_as_lds:
        # The A-scale copy sits past the A slots, inside the epilogue's C region (dead during the K-loop).
        as_rounds = a_scale_lds_rounds(INTER_MAX, NW)
        assert c["compute_lds_bytes"] >= aStages * (BM + FOLD) * KH_TILE_A + as_rounds * NW * 1024
        assert not FOLD or 3 * (INTER_MAX // 256) * 256 <= as_rounds * NW * 1024
    lds_packed_off, lds_weight_off = c["lds_packed_off"], c["lds_weight_off"]
    lds_peer_off, lds_flag_off = c["lds_peer_off"], c["lds_flag_off"]
    _recv_cap, _comb_inp_nbytes = c["recv_cap"], c["comb_inp_nbytes"]
    log2_max_tok, mask_max_tok = c["log2_max_tok"], c["mask_max_tok"]
    N_OUT = c["N_OUT"]
    p2p_cache_mod = int(p2p_cache_mod)
    scale_stage_nbytes = int(scale_stage_nbytes)
    num_n_blocks_c = N_OUT // BN
    mg = None
    if ret_merge:
        assert topk <= 6 and (scatter_lean == 3 or (scale_stage_nbytes and epi_lean and route_i8))
        assert scale_stage_nbytes <= int(ret_merge[0])
        mg = RetMerge.at(ret_merge, npes=npes, mtpr=max_tok, model_dim=N_OUT, bn=BN)

    def _mg_index(t, rank):
        pe = t >> fx.Int32(log2_max_tok)
        return (((pe - rank - fx.Int32(1)) & fx.Int32(npes - 1)) << fx.Int32(log2_max_tok)) | (
            t & fx.Int32(mask_max_tok))

    def _mg_pair(p):
        # (pair size, lowest slot) of a merged row's id.
        s = p.shrui(fx.Int32(24)) & fx.Int32(7)
        m5 = p.shrui(fx.Int32(27))
        ntot = fx.Int32(1)
        low = fx.Int32(5)
        for k in range_constexpr(4, -1, -1):
            bit = (m5 >> fx.Int32(k)) & fx.Int32(1)
            ntot = ntot + bit
            low = (bit != fx.Int32(0)).select(fx.Int32(k), low)
        # Bit k of the mask is slot k below the row's own slot, slot k + 1 from it on.
        return ntot, (low < s).select(low, s)
    if scale_stage_nbytes:
        assert p2p_quant_type == "fp8_blockwise_1x32"
        # Row scales: N_OUT // 32 bytes at N_OUT, sent as 16-byte groups up to the end of the row.
        scale_groups = (int(p2p_row_nbytes) - N_OUT) // 16
        assert num_n_blocks_c * (BN // 32) == 16 * num_n_blocks_c and num_n_blocks_c <= scale_groups <= 64
        assert (N_OUT + scale_groups * 16) % 128 == 0
        # The closing unit addresses the scale lines in 16-byte groups.
        assert N_OUT % 16 == 0 and int(p2p_row_nbytes) % 16 == 0

    def _meta(lds_base_i32):
        return ScatterMeta(lds_base_i32, lds_packed_off, lds_weight_off, lds_peer_off, lds_flag_off)

    @flyc.jit
    def _send_staged_scales(lds_base_i32, m_block_idx, lane, wave, addr_scale_stage, rows=BM, meta_row0=0,
                            addr_p2p_tok_ready=None, rank=None):
        # Runs on the m-block's closing unit after the close RMW: every n-block's staged scales are
        # drained (cache-17 stores before its close) and visible after an agent acquire (the folded tail's
        # call, meta_row0 > 0, comes after the m-block's own).
        if const_expr(meta_row0 == 0):
            comm_ops.fence_agent_acquire()
        meta = _meta(lds_base_i32).rows_from(meta_row0)
        # One 16-byte scale group per unit; masked lanes read past the stage's bound.
        stage_buf = ptr_buf_tensor(addr_scale_stage, fx.Int32, unit_elems=4, num_records_bytes=scale_stage_nbytes)
        lane_has_scales = lane < fx.Int32(num_n_blocks_c)
        groups = []
        mg_sends = []
        for row_iter in range_constexpr(rows // NW):
            row = wave + fx.Int32(row_iter * NW)
            group = (m_block_idx * fx.Int32(num_n_blocks_c) + lane) * fx.Int32(BM) + row
            group = lane_has_scales.select(group, fx.Int32(ceildiv(scale_stage_nbytes, 16)))
            groups.append(buf_copy_load(stage_buf, group, unit_elems=4))
        vec = int(epi_lean) >= 2 and mg is None
        if const_expr(vec):
            # Lane l decodes row (wave + l * NW) once: its peer base and first scale group (out of bounds when invalid).
            p_l = fx.ptr_load(meta.packed.at_byte((wave + (lane % fx.Int32(rows // NW)) * fx.Int32(NW)) * fx.Int32(4)))
            t_l = p_l & fx.Int32(0x00FFFFFF)
            s_l = p_l.shrui(fx.Int32(24))
            pe_l = t_l >> fx.Int32(log2_max_tok)
            valid_l = (t_l < fx.Int32(_recv_cap)) & (s_l < fx.Int32(topk)) & (pe_l < fx.Int32(npes))
            peer_lo_l, peer_hi_l = meta.peer_pair(valid_l.select(pe_l, fx.Int32(0)))
            group0_l = valid_l.select(
                ((t_l & fx.Int32(mask_max_tok)) * fx.Int32(topk) + s_l) * fx.Int32(p2p_row_nbytes // 16)
                + fx.Int32(N_OUT // 16),
                fx.Int32(ceildiv(_comb_inp_nbytes, 16)),
            )
            lane_group = (lane < fx.Int32(scale_groups)).select(lane, fx.Int32(ceildiv(_comb_inp_nbytes, 16)))
        for row_iter in range_constexpr(rows // NW if vec else 0):
            lo = fx.Uint32(fx.rocdl.readlane(T.i32, peer_lo_l, row_iter))
            hi = fx.Uint32(fx.rocdl.readlane(T.i32, peer_hi_l, row_iter))
            dst = ptr_buf_tensor(fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo)), fx.Int32, unit_elems=4,
                num_records_bytes=_comb_inp_nbytes)
            buf_copy_store(dst, fx.Int32(fx.rocdl.readlane(T.i32, group0_l, row_iter)) + lane_group,
                groups[row_iter], unit_elems=4, cache_modifier=p2p_cache_mod)
        for row_iter in range_constexpr(0 if vec else rows // NW):
            row = wave + fx.Int32(row_iter * NW)
            p = fx.Int32(fx.rocdl.readfirstlane(T.i32, meta.packed[row]))
            t = p & fx.Int32(0x00FFFFFF)
            s = p.shrui(fx.Int32(24))
            if const_expr(mg is not None):
                s = s & fx.Int32(7)
            dest_pe = t >> fx.Int32(log2_max_tok)
            dest_lid = t & fx.Int32(mask_max_tok)
            valid = (t < fx.Int32(_recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
            dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
            peer_base = fx.Int64(fx.rocdl.readfirstlane(T.i64, meta.peer[dest_pe_safe]))
            # 16-byte scale groups of the peer's rows (p2p_row_nbytes and N_OUT are multiples of 16).
            dst = ptr_buf_tensor(peer_base, fx.Int32, unit_elems=4, num_records_bytes=_comb_inp_nbytes)
            group = groups[row_iter]
            if const_expr(mg is not None):
                # A merged row: the pair's last m-block to close sends the pair's scales and its routes' arrival.
                mg_row = valid & (p.shrui(fx.Int32(27)) != fx.Int32(0))
                mg_ntot, mg_s0 = _mg_pair(p)
                mg_closed = addr_scale_stage + fx.Int64(mg.off_closed) + fx.Int64(_mg_index(t, rank)) * fx.Int64(4)
                mg_prev = fx.Int32(-1)
                if mg_row & (lane == fx.Int32(0)):
                    mg_prev = fx.Int32(comm_ops.atomic_add_agent(mg_closed, fx.Int32(1)))
                mg_send = mg_row & (fx.Int32(fx.rocdl.readfirstlane(T.i32, mg_prev)) == mg_ntot - fx.Int32(1))
                if mg_send & (lane == fx.Int32(0)):
                    comm_ops.atomic_add_agent(mg_closed, fx.Int32(0) - mg_ntot)
                mg_group = buf_copy_load(
                    ptr_buf_tensor(addr_scale_stage + fx.Int64(mg.off_pscale), fx.Int32, unit_elems=4,
                        num_records_bytes=mg.pscale_bytes),
                    (mg_send & lane_has_scales).select(_mg_index(t, rank) * fx.Int32(num_n_blocks_c) + lane,
                        fx.Int32(mg.pscale_bytes // 16)),
                    unit_elems=4, cache_modifier=p2p_cache_mod)
                valid = valid & ~mg_row
                buf_copy_store(dst, (mg_send & (lane < fx.Int32(scale_groups))).select(
                    (dest_lid * fx.Int32(topk) + mg_s0) * fx.Int32(p2p_row_nbytes // 16) + fx.Int32(N_OUT // 16) + lane,
                    fx.Int32(ceildiv(_comb_inp_nbytes, 16))), mg_group, unit_elems=4, cache_modifier=p2p_cache_mod)
                mg_sends.append((mg_send, dest_pe_safe, dest_lid, mg_ntot))
            # Lanes past the n-blocks send zeros so the row's scale lines are written whole.
            scale_group = (valid & (lane < fx.Int32(scale_groups))).select(
                (dest_lid * fx.Int32(topk) + s) * fx.Int32(p2p_row_nbytes // 16) + fx.Int32(N_OUT // 16) + lane,
                fx.Int32(ceildiv(_comb_inp_nbytes, 16)),
            )
            buf_copy_store(dst, scale_group, group, unit_elems=4, cache_modifier=p2p_cache_mod)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        for mg_i in range_constexpr(len(mg_sends)):
            mg_send, mg_pe, mg_lid, mg_ntot = mg_sends[mg_i]
            if mg_send & (lane == fx.Int32(0)):
                comm_ops.atomic_add_system(
                    ptr_buf_tensor(addr_p2p_tok_ready, fx.Int64)[mg_pe] + fx.Int64(mg_lid) * fx.Int64(4), mg_ntot)

    @flyc.jit
    def _publish_tok_ready(lds_base_i32, tx_i32, m_block_idx, num_n_blocks, addr_close_ctr, addr_p2p_tok_ready, lane, wave,
                           addr_scale_stage, fold=None, rows_rt=None, claim_ahead=None, next_prep=None, rank=None,
                           preload=None):
        # The caller's next claim goes out ahead of the drain: its RMW returns while the peer stores retire.
        if const_expr(claim_ahead is not None):
            claim_ahead()
        # The peer payload/scale stores are cache-19 write-through (system coherent), so each
        # wave only has to drain them and order them at workgroup scope before the barrier; an
        # agent-scope release here would write back the whole L2 once per (m, n) unit.
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        comm_ops.fence_release(fx.rocdl.SyncScope.WorkgroupOneAs)
        fx.barrier()
        pf_out = None
        close_addr = addr_close_ctr + fx.Int64(m_block_idx) * fx.Int64(4)
        if const_expr(preload is not None):
            # The close RMW goes out first, then (every wave's epilogue LDS reads completed before the barrier) the
            # next unit's loads: thread 0 waits for the RMW alone.
            pre_prev = fx.Int32(0)
            if tx_i32 == fx.Int32(0):
                pre_prev = fx.Int32(comm_ops.atomic_add_agent(close_addr, fx.Int32(1)))
            pf_out = preload()
        if tx_i32 == fx.Int32(0):
            prev = fx.Int32(comm_ops.atomic_add_agent(close_addr, fx.Int32(1))) if preload is None else pre_prev
            if prev == num_n_blocks - fx.Int32(1):
                # The closer self-clears so the close arena is reusable by the next launch.
                comm_ops.atomic_add_agent(close_addr, fx.Int32(0) - num_n_blocks)
            fx.ptr_store(prev, _meta(lds_base_i32).flag + 0)
            if const_expr(next_prep is not None):
                next_prep()
        fx.barrier()
        prev_b = _meta(lds_base_i32).flag[0]
        if prev_b == num_n_blocks - fx.Int32(1):
            if const_expr(scale_stage_nbytes > 0):
                _send_staged_scales(lds_base_i32, m_block_idx, lane, wave, addr_scale_stage,
                    rows=ROWS, addr_p2p_tok_ready=addr_p2p_tok_ready, rank=rank)
                if const_expr(FOLD):  # noqa: SIM102
                    # The folded tail's scales sit in the next m-block's staging groups.
                    if fold:
                        _send_staged_scales(lds_base_i32, m_block_idx + fx.Int32(1), lane, wave, addr_scale_stage,
                            rows=FOLD, meta_row0=BM, addr_p2p_tok_ready=addr_p2p_tok_ready, rank=rank)
                if const_expr(scale_close_sync):
                    fx.barrier()
            if tx_i32 < (fx.Int32(BM) if rows_rt is None else rows_rt):
                # The closer reads only its own LDS route rows; the close RMW already ordered it
                # after every n-block's drained stores, so no L2 invalidate is needed here.
                p = _meta(lds_base_i32).packed[tx_i32]
                t = p & fx.Int32(0x00FFFFFF)
                s = p >> fx.Int32(24)
                dest_pe = t >> fx.Int32(log2_max_tok)
                dest_lid = t & fx.Int32(mask_max_tok)
                valid = (t < fx.Int32(_recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
                if const_expr(mg is not None):
                    # A merged row's arrival goes with its pair's scales, or below without them.
                    mg_row = (t < fx.Int32(_recv_cap)) & (p.shrui(fx.Int32(27)) != fx.Int32(0))
                    valid = valid & (p.shrui(fx.Int32(27)) == fx.Int32(0))
                    if const_expr(not scale_stage_nbytes):  # noqa: SIM102
                        # BF16 rows: the pair's last m-block to close sends the arrival of all its routes.
                        if mg_row:
                            mg_ntot, _ = _mg_pair(p)
                            mg_closed = addr_scale_stage + fx.Int64(mg.off_closed) + fx.Int64(
                                _mg_index(t, rank)) * fx.Int64(4)
                            mg_prev = fx.Int32(comm_ops.atomic_add_agent(mg_closed, fx.Int32(1)))
                            if mg_prev == mg_ntot - fx.Int32(1):
                                comm_ops.atomic_add_agent(mg_closed, fx.Int32(0) - mg_ntot)
                                comm_ops.atomic_add_system(ptr_buf_tensor(addr_p2p_tok_ready, fx.Int64)[dest_pe]
                                    + fx.Int64(dest_lid) * fx.Int64(4), mg_ntot)
                if valid:
                    peer_ready = ptr_buf_tensor(addr_p2p_tok_ready, fx.Int64)[dest_pe]
                    comm_ops.atomic_add_system(
                        peer_ready + fx.Int64(dest_lid) * fx.Int64(4), fx.Int32(1)
                    )
        return pf_out

    # fmt: off
    @flyc.jit
    def _emit_gemm2_unit(lds_base_i32, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_stids,
        arg_sweights, arg_trb, arg_p2p_comb_inp, i32_max_m_blocks, i32_inter, i32_hidden, i32_kpad,
        i32_npad, unit_bx, m_block_idx, tx_i32, lane, wave, addr_close_ctr, addr_p2p_tok_ready, addr_scale_stage,
        fold=None, claim_ahead=None, ahead=None, ahead_pre=None, next_prep=None, rank=None, u128_pre=None, k_ready=None):
    # fmt: on
        k_bytes = fx.Int32(i32_inter) // fx.Int32(1 if is_f8 else 2)
        m_row = m_block_idx * fx.Int32(BM)
        rows_rt = fold.select(fx.Int32(BM + FOLD), fx.Int32(BM)) if const_expr(FOLD) else fx.Int32(ROWS)

        def _issue_a_preload(p_m_row, p_fold, p_rows):
            if const_expr(g2_as_lds):
                # Issued before the A preload: the K-loop's step-0 wait counts on it being the oldest copy.
                issue_a_scale_lds_dt(arg_ascale, lds_base_i32, aStages * (BM + FOLD) * KH_TILE_A, p_m_row, i32_inter,
                    wave, lane, INTER_MAX=INTER_MAX, NW=NW,
                    chunks=p_fold.select(fx.Int32(3), fx.Int32(2)) if const_expr(FOLD) else (1 if short16 else 2))
            # A preload first so its DMA overlaps the route/peer staging below.
            for slot in range_constexpr(kStages):
                issue_a_load_lds_dt(arg_aq, lds_base_i32, slot, slot, p_m_row, wave, lane,
                    is_f8, KH_TILE_A, k_bytes, BM=BM, NW=NW, slot_rows=BM + FOLD, short16=short16)
                if const_expr(FOLD):
                    issue_a_fold_rows_dt(arg_aq, lds_base_i32, slot, slot, p_m_row, wave, lane, KH_TILE_A, k_bytes,
                        p_rows, BM=BM, slot_rows=BM + FOLD)

        if const_expr(U128):
            # gemm2_compute_u128 issues its own A and A-scale copies.
            pass
        elif const_expr(ahead_pre is None):
            _issue_a_preload(m_row, fold, rows_rt)
        else:
            if ahead_pre == fx.Int32(0):
                _issue_a_preload(m_row, fold, rows_rt)
        rocdl.sched_barrier(0)
        # Unit-local descriptors: routing metadata, weights and the peer-base table.
        meta = _meta(lds_base_i32)
        tx_m = tx_i32
        if const_expr(meta_batch):
            # m_block_idx >= 0: the thread index, opaque per unit.
            tx_m = tx_i32 + (m_block_idx < fx.Int32(0)).select(m_block_idx, fx.Int32(0))
        if const_expr(u128_pre is not None):
            # The prefetched words past gemm2_compute_u128's: this thread's route row id and weight, its peer base.
            pf_r = u128_pf_words(BN, NW)
            pre_flag, pre_pf = u128_pre[1], u128_pre[2]
        if tx_m < fx.Int32(npes):
            if const_expr(u128_pre is not None):
                if pre_flag != fx.Int32(0):
                    pre_peer = (fx.Uint64(fx.Uint32(fx.Int32(pre_pf[pf_r + 3]))) << 32) | fx.Uint64(
                        fx.Uint32(fx.Int32(pre_pf[pf_r + 2])))
                    fx.ptr_store(fx.Int64(pre_peer), meta.peer + tx_m)
                else:
                    fx.ptr_store(ptr_buf_tensor(arg_p2p_comb_inp, fx.Int64)[tx_m], meta.peer + tx_m)
            else:
                fx.ptr_store(ptr_buf_tensor(arg_p2p_comb_inp, fx.Int64)[tx_m], meta.peer + tx_m)
        # Map each GEMM2 BM sub-tile to its GEMM1 SBM metadata row.
        sort_block_idx = m_row // fx.Int32(SBM)
        row_in_sort_block = m_row - sort_block_idx * fx.Int32(SBM)
        srcmap_row_base = ptr_buf_tensor(arg_trb, fx.Int32)[sort_block_idx] + row_in_sort_block
        if const_expr(u128_pre is not None):
            if tx_m < rows_rt:
                # Rows leave unweighted: the prefetched route weight is not used.
                if pre_flag != fx.Int32(0):
                    fx.ptr_store(fx.Int32(pre_pf[pf_r]), meta.packed + tx_m)
                    if const_expr(unit_weights):
                        fx.ptr_store(fx.Float32(1.0), meta.weight + tx_m)
                    else:
                        fx.ptr_store(fx.Int32(pre_pf[pf_r + 1]).bitcast(fx.Float32), meta.weight + tx_m)
                else:
                    sorted_pos = srcmap_row_base + tx_m
                    fx.ptr_store(ptr_buf_tensor(arg_stids, fx.Int32)[sorted_pos], meta.packed + tx_m)
                    if const_expr(unit_weights):
                        fx.ptr_store(fx.Float32(1.0), meta.weight + tx_m)
                    else:
                        fx.ptr_store(ptr_buf_tensor(arg_sweights, fx.Float32)[sorted_pos], meta.weight + tx_m)
        elif tx_m < rows_rt:
            sorted_pos = srcmap_row_base + tx_m
            if const_expr(meta_batch):
                row_id = ptr_buf_tensor(arg_stids, fx.Int32)[sorted_pos]
                if const_expr(unit_weights):
                    row_weight = fx.Float32(1.0)
                else:
                    row_weight = ptr_buf_tensor(arg_sweights, fx.Float32)[sorted_pos]
                fx.ptr_store(row_id, meta.packed + tx_m)
                fx.ptr_store(row_weight, meta.weight + tx_m)
            else:
                fx.ptr_store(ptr_buf_tensor(arg_stids, fx.Int32)[sorted_pos], meta.packed + tx_m)
                if const_expr(unit_weights):
                    fx.ptr_store(fx.Float32(1.0), meta.weight + tx_m)
                else:
                    fx.ptr_store(ptr_buf_tensor(arg_sweights, fx.Float32)[sorted_pos], meta.weight + tx_m)
        if const_expr(ahead is not None):
            ahead[0]()
        # The last K-step's activations fill the pool's first 32 KiB, the first row group's staging rows.
        early_groups = (1, 2, 3) if const_expr(decode and U128) else ()
        assert not early_groups or (U128 and BM == 64 and BN == 512 and SBM == 128 and (INTER_MAX // 256) % 2 == 1)

        def _stage_early(mi, half, accs):
            if const_expr(mi in early_groups):
                p2p_stage_group(lds_base_i32, accs, mi, half, wave, lane, BN=BN, NW=NW,
                    zero=(m_block_idx < fx.Int32(0)).select(m_block_idx, fx.Int32(0)))

        # fmt: off
        def _scatter(accs, rows, n_block, half=0, staged=()):
            # The epilogue of ``rows`` rows of the unit's m-block, or (half 1) of the next one: its route rows follow in
            # LDS, its scales go to its own groups.
            scale_stage = None
            if const_expr(scale_stage_nbytes > 0):
                m_block = m_block_idx + fx.Int32(half) if half else m_block_idx
                scale_stage = (AddrBuffer(addr_scale_stage, scale_stage_nbytes),
                    (m_block * fx.Int32(num_n_blocks_c) + n_block) * fx.Int32(BM))
            p2p_scatter_epilog(lds_base_i32, accs, n_block, wave, lane, N_OUT=N_OUT, BM=rows, BN=BN, npes=npes, topk=topk,
                log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=_recv_cap,
                comb_inp_nbytes=_comb_inp_nbytes, meta=meta.rows_from(half * BM) if half else meta,
                g2_bf16_lds=g2_bf16_lds, p2p_quant_type=p2p_quant_type, NW=NW, store_cm=p2p_cache_mod,
                elem_view_stores=True, lean=scatter_lean, row_nbytes=p2p_row_nbytes, scale_stage=scale_stage,
                epi_lean=epi_lean, route_i8=route_i8, merge=None if mg is None else (addr_scale_stage, mg, rank), staged=staged)

        if const_expr(U128):
            n_block_idx = unit_bx - m_block_idx * fx.Int32(num_n_blocks_c)

            def _real_groups():
                # The row groups up to the last real row, in 32-row steps (a padding row's id is past every token).
                n_real = fx.Int32(2)
                for g in range_constexpr(2, SBM // 16, 2):
                    real = (fx.Int32(meta.packed[fx.Int32(g * 16)]) & fx.Int32(0xFFFFFF)) < fx.Int32(_recv_cap)
                    n_real = fx.Int32(real.select(fx.Int32(g + 2), n_real))
                return fx.Int32(fx.rocdl.readfirstlane(T.i32, n_real))

            def _scatter_groups(accs, count):
                # The epilogue of each of the two m-blocks that has a real row.
                for half in range_constexpr(1 if count * 16 <= BM else 2):
                    _scatter(accs[half * BM // 16:(half + 1) * BM // 16], BM, n_block_idx, half)

            accm_vecs = gemm2_compute_u128(lds_base_i32, arg_bq, arg_bscale, arg_eids, arg_aq, arg_ascale,
                m_block_idx // fx.Int32(2), n_block_idx, lane, wave, ROWS=SBM, BN=BN, NW=NW, INTER=INTER_MAX,
                N_OUT=N_OUT, use_nt=use_nt, experts_per_rank=experts, as_lds_off=2 * SBM * KH_TILE_A,
                a_look=int(u128[0]), w_groups=int(u128[1]),
                pre=None if u128_pre is None else (u128_pre[1], u128_pre[2]), k_ready=k_ready,
                on_half=_stage_early if const_expr(decode) else None,
                trim=(u128[2], _real_groups, _scatter_groups) if u128[2] else None)
        else:
            accm_vecs, _m_row, n_block_idx, _n_out_rt = gemm2_compute_v2(lds_base_i32, arg_ascale, arg_bq,
                arg_bscale, arg_eids, arg_aq, i32_max_m_blocks, unit_bx, lane, wave, i32_inter, i32_hidden,
                i32_kpad, i32_npad, BM=BM, BN=BN, BK=BK, use_nt=use_nt, INTER_MAX=INTER_MAX, aStages=aStages,
                a_dtype=a_dtype, has_pad=has_pad, SBM=SBM, g2_bhoist=g2_bhoist, g2_ascale_pf=g2_ascale_pf,
                experts_per_rank=experts, NW=NW, early_b_load=True,
                a_dma_uniform=a_dma_uniform, a_scale_lds=g2_as_lds, fold_rows=FOLD, fold=fold, short16=short16)
        if const_expr(ahead is not None):
            ahead[2]()
        if const_expr(accm_vecs is not None):  # None: g2_u128_trim ran its epilogue
            _scatter(accm_vecs[:BM // 16], ROWS, n_block_idx, staged=early_groups)
            if const_expr(FOLD):  # noqa: SIM102
                if fold:
                    _scatter(accm_vecs[BM // 16:], FOLD, n_block_idx, half=1)
        # fmt: on
        if const_expr(ahead is not None):
            nd = fx.Int32(fx.rocdl.readfirstlane(T.i32, ahead[1]()))
            if nd >= fx.Int32(0):
                n_fold = (nd >> fx.Int32(30)) != fx.Int32(0)
                _issue_a_preload((nd & fx.Int32(0x3FFFFFFF)) * fx.Int32(BM), n_fold,
                    n_fold.select(fx.Int32(BM + FOLD), fx.Int32(BM)))
        u128_preload = None
        if const_expr(u128_pre is not None):

            def u128_preload():
                # The m-tile the close's claim took ahead (-1: none, or not ready); its n-block, raw expert id and
                # first srcmap row are in the flag words 1..3. Branch-free: without one the same loads go to m-tile 0,
                # expert 0, n-block 0 (the next unit issues its own copies after these, which land last). After a
                # CTA's last unit nothing reads them: the combine that follows does not use this LDS.
                nd = fx.Int32(fx.rocdl.readfirstlane(T.i32, u128_pre[0]()))
                nd_ok = nd >= fx.Int32(0)
                fl = _meta(lds_base_i32).flag
                n_nb = nd_ok.select(fx.Int32(fx.rocdl.readfirstlane(T.i32, fl[1])), fx.Int32(0))
                n_e = nd_ok.select(fx.Int32(fx.rocdl.readfirstlane(T.i32, fl[2])), fx.Int32(0))
                n_row0 = nd_ok.select(fx.Int32(fx.rocdl.readfirstlane(T.i32, fl[3])), fx.Int32(0))
                words = gemm2_u128_prefetch(lds_base_i32, arg_bq, arg_bscale, arg_aq, arg_ascale,
                    nd_ok.select(nd, fx.Int32(0)), n_nb, n_e, lane, wave, ROWS=SBM, BN=BN, NW=NW, INTER=INTER_MAX,
                    N_OUT=N_OUT, use_nt=use_nt, experts_per_rank=experts, as_lds_off=2 * SBM * KH_TILE_A)
                r_pos = n_row0 + (tx_i32 < fx.Int32(SBM)).select(tx_i32, fx.Int32(0))
                r_id = ptr_buf_tensor(arg_stids, fx.Int32)[r_pos]
                r_w = ptr_buf_tensor(arg_sweights, fx.Float32)[r_pos]
                r_peer = ptr_buf_tensor(arg_p2p_comb_inp, fx.Int64)[
                    (tx_i32 < fx.Int32(npes)).select(tx_i32, fx.Int32(0))]
                r_peer_u = fx.Uint64(r_peer)
                words = words + [r_id, r_w.bitcast(fx.Int32), fx.Int32(fx.Uint32(r_peer_u)),
                    fx.Int32(fx.Uint32(r_peer_u >> 32))]
                return Vec.from_elements(words, fx.Int32)

        num_n_blocks = fx.Int32(i32_hidden) // fx.Int32(BN)
        pf_ret = _publish_tok_ready(lds_base_i32, tx_i32, m_block_idx, num_n_blocks, addr_close_ctr, addr_p2p_tok_ready, lane, wave,
            addr_scale_stage, fold=fold, rows_rt=rows_rt, claim_ahead=None if ahead is not None else claim_ahead,
            next_prep=next_prep, rank=rank, preload=u128_preload)
        if const_expr(u128_pre is not None):
            return pf_ret

    return _emit_gemm2_unit, c



_SC0_CACHE = 1

# Word indices of the large-input kernel's thread-0-private LDS control words, past its A-scale bytes.
CTL_PUB = 0  # last finished G1 stripe (-1 = none), published at the next claim
CTL_READY_ORDER = 1  # the plan's ready-order choice
CTL_EPOCH = 2  # launch epoch the G1 row waits compare against
CTL_WORK = 4  # claimed G1 unit, broadcast to the waves
CTL_HAS_WORK = 5  # whether that claim found work
CTL_EARLY = 6  # g2_early: claim limit << 3 | the head this CTA claims from
CTL_TEAM_ROUND = 3
CTL_SCHED = 3
CTL_TEAM_LEAVE = 7
CTL_WORDS = 8
# shared_fused: the int32 words of the shared expert's rank-local sync area (the finished GEMM2 units, the all-done
# flag, the finished GEMM1 units, the flag "every GEMM1 unit is done and a GEMM2 unit may be left"; one GEMM1 and
# one GEMM2 claim head per XCD, a cache line each; from _SH_CNT one GEMM1 count, one GEMM2 count and one ready flag
# per m-tile), and the rows of its m-tiles (Gemm1Knobs.shared_fused picks).
_SH_DONE, _SH_ALL, _SH_DONE1, _SH_OPEN = 0, 1, 2, 3
_SH_HEAD1, _SH_HEAD2, _SH_CNT = 16, 16 + 8 * 16, 16 + 16 * 16
_SH_TILE_ROWS = (32, 64, 128)


def _sh_tile_done(mtpr):
    # shared_comb_tile: the first of the per-m-tile "shared rows complete" words, past the m-tile counts.
    return _SH_CNT + 3 * (ceildiv(mtpr, max(_SH_TILE_ROWS)) * max(_SH_TILE_ROWS) // min(_SH_TILE_ROWS))


# claim_under: no unit (or kind) claimed ahead.
_AHEAD_NONE = -(1 << 30)


# Chunks of n-major GEMM2 units keep consecutive m-blocks of one n-block together for W2 reuse while short
# enough to narrow the per-CTA drain tail; the kernel takes them only when the received rows warrant it.
# Keyed by (model_dim, inter_dim); other layouts take LARGE_M_G2_CHUNK_DEFAULT.
LARGE_M_G2_CHUNK = {(K26_MODEL_DIM, K26_INTER_DIM): 2}
LARGE_M_G2_CHUNK_DEFAULT = 3


# Gemm1Knobs.decode: the workgroups that send the rows, and room for a flag word per quantizing workgroup.
_DECODE_SENDERS = 64
_QUANT_FLAGS = 256


def quant_flags_offset(num_valid_max):
    """The quantizing workgroups' flag words (Gemm1Knobs.decode) sit past the per-slot GEMM1 counters and GEMM2 claim heads."""
    return (num_valid_max + 15) // 16 + 8 * 16


def _decode_quantizes(decode: bool, a_dtype: str, *, shared_add: bool) -> bool:
    """The decode kernel takes BF16 unless it can reuse the shared expert's MXFP8 input."""
    return decode and (a_dtype == "fp4" or not shared_add)


def large_m_kernel_specs(
    config, *, model_dim, inter_dim, topk, npes, mtpr, experts_per_rank, num_valid_max, post_norm=False,
    post_norm_zero_centered=False,
):
    """The GEMM2 and Combine specs of the large-input kernel (part of its compile key).

    A fused knob (Gemm1Knobs / Gemm2Knobs) enters a spec only when it differs from its default, so
    the EP8 DeepSeek-V4-Pro (all-knobs-off) specs and kernel names stay as they were. ``post_norm`` /
    ``post_norm_zero_centered``: the Combine's post-GEMM2 RMSNorm (LargeMRuntime post_gemm2_rmsnorm /
    post_gemm2_rms_zero_centered).
    """
    gemm1, gemm2 = config.gemm1, config.gemm2
    k1, k2 = config.gemm1_knobs, config.gemm2_knobs
    nw = int(gemm1.num_waves)
    if nw not in (4, 8):
        raise ValueError(f"fused path needs 4 or 8 GEMM1 waves, got {nw}")
    g2_bm = int(gemm2.block_m)
    g2_bn = int(gemm2.block_n) * (nw // 4)
    if model_dim % g2_bn:
        raise ValueError(f"model_dim={model_dim} is not divisible by the GEMM2 BN={g2_bn}")
    p2p_quant = config.p2p_quant
    # The combine rows: FP8 with one E8M0 scale per 32 values, or BF16 (p2p_quant "none", large_m_bf16_wire), which
    # take none of the FP8 rows' knobs.
    assert p2p_quant in ("fp8_blockwise_1x32", "none"), p2p_quant
    assert p2p_quant != "none" or not (k2.scale_stage or k2.epi_lean or k2.row_align), "BF16 rows: no FP8 knobs"
    g2_bhoist, g2_ascale_pf, _sp, _gn, _m01, _bf = _resolve_g2_knobs(
        gemm2.b_hoist, gemm2.ascale_prefetch, gemm2.spatial_partition, False, False
    )
    row_nbytes = scatter_row_nbytes(model_dim, p2p_quant)
    if k2.row_align:
        row_nbytes = ceildiv(row_nbytes, int(k2.row_align)) * int(k2.row_align)
    # fmt: off
    g2_spec = (
        ("model_dim", model_dim), ("topk", topk), ("npes", npes), ("max_tok", mtpr),
        ("experts", experts_per_rank), ("BM", g2_bm), ("BN", g2_bn), ("BK", int(gemm2.block_k)), ("NW", nw),
        ("SBM", int(gemm1.sort_block_m)), ("a_dtype", "fp8"), ("use_nt", bool(gemm2.use_nt)),
        ("INTER_MAX", inter_dim), ("has_pad", False), ("g2_bhoist", bool(g2_bhoist)),
        ("g2_ascale_pf", bool(g2_ascale_pf)), ("recv_cap", npes * mtpr),
        ("comb_inp_nbytes", mtpr * topk * row_nbytes), ("g2_bf16_lds", False),
        ("p2p_quant_type", p2p_quant), ("p2p_cache_mod", 19),
        ("max_g2_m_blocks", ceildiv(num_valid_max, g2_bm)), ("inter_dim", inter_dim),
    )
    if k2.xcd_chunk:
        g2_spec += (("g2_xcd_chunk", int(k2.xcd_chunk)),)
    if k2.m_group:
        assert k2.xcd_chunk
        g2_spec += (("g2_m_group", int(k2.m_group)),)
    if k2.m_group_base:
        assert k2.m_group and k2.unit128_gate
        g2_spec += (("g2_m_group_base", int(k2.m_group_base)),)
    if k2.early_k:
        assert k2.m_group
        g2_spec += (("g2_early", (int(k2.early_k), int(k2.early_p))),)
    if k2.early_p_mid:
        assert k2.early_k and k1.mid_tail_rows
        # Up to this many tokens a rank, an expert averages at most mid_tail_rows rows.
        g2_spec += (("g2_early_mid", (int(k2.early_p_mid), int(k1.mid_tail_rows) * experts_per_rank // topk)),)
    if k2.row_align:
        g2_spec += (("p2p_row_nbytes", row_nbytes),)
    if k1.short_tail_rows:
        g2_spec += (("g1_short_rows", int(k1.short_tail_rows)),)
    if k1.fold_tail:
        assert k1.short_tail_rows
        g2_spec += (("g1_fold_tail", int(k1.fold_tail)),)
    if k1.mid_tail_rows:
        assert k1.fold_tail and k1.short_tail_rows < k1.mid_tail_rows < gemm1.sort_block_m
        g2_spec += (("g1_mid_rows", int(k1.mid_tail_rows)),)
    if k2.scale_stage:
        g2_spec += (("g2_scale_stage", 1),)
    if k2.a_dma_uniform:
        g2_spec += (("g2_a_uni", 1),)
    if k2.skip_pad:
        assert k1.parallel_plan
        g2_spec += (("g2_skip_pad", 1),)
    # A folded unit closes both blocks. It stages scales only for quantized returns.
    can_fold = k2.scale_stage or (k1.decode and p2p_quant == "none")
    if k2.unit128:
        assert k2.skip_pad and k2.ascale_lds and can_fold and k2.m_group and not k2.a_ahead and not k2.xcd_n
        assert g2_bm == 64 and int(gemm1.sort_block_m) == 128 and nw == 8 and not gemm2.use_nt
        assert int(k2.unit128) in (1, 2) and (int(k2.unit128) == 1 or k2.fold_tail)
        assert not k2.unit128_gate or (int(k2.unit128) == 2 and k1.skew_gate and not k2.fast_next)
        if k2.unit128_trim:
            assert int(k2.unit128) == 1 and not k2.ret_merge and all(0 < g < 8 and g % 2 == 0 for g in k2.unit128_trim)
            g2_spec += (("g2_u128_trim", tuple(k2.unit128_trim)),)
        if k2.unit128_pre:
            assert int(k2.unit128) == 1 and not (k2.unit128_gate or k2.fast_next or k2.ret_merge)
            g2_spec += (("g2_u128_pre", 1),)
        g2_spec += (("g2_u128", (int(k2.unit128), int(k2.unit128_a_look), int(k2.unit128_w_groups),
            int(k2.unit128_gate))),)
    if k2.fold_tail and int(k2.unit128) != 1:
        assert k2.skip_pad and k2.ascale_lds and can_fold and k1.fold_tail == k2.fold_tail
        g2_spec += (("g2_fold", int(k2.fold_tail)),)
    if k2.nt_single and int(k2.unit128) != 1:
        assert k2.fold_tail and not gemm2.use_nt
        g2_spec += (("g2_nt_single", 1),)
    if k2.early_xcd:
        assert k2.early_k
        g2_spec += (("g2_early_xcd", 1),)
    if k2.xcd_n:
        assert k2.xcd_chunk and k2.m_group and k2.skip_pad
        g2_spec += (("g2_xcd_n", 1),)
    if k2.a_ahead:
        assert k2.skip_pad and k2.m_group and k2.ascale_lds
        g2_spec += (("g2_a_ahead", 2 if k2.a_ahead_claim_only else 1),)
    if k2.epi_lean:
        assert p2p_quant == "fp8_blockwise_1x32"
        g2_spec += (("epi_lean", 2 if k2.epi_vec else True),)
    if k2.route_i8:
        assert k2.epi_lean
        g2_spec += (("route_i8", True),)
    if k2.meta_batch:
        g2_spec += (("meta_batch", True),)
    if k2.ret_merge:
        assert k2.comb_tok_wait and k1.batch_rows and topk <= 6 and 2 <= int(k2.ret_merge) <= topk
        bf16_decode = k1.decode and p2p_quant == "none"
        assert bf16_decode or (k2.scale_stage and k2.epi_lean and k2.route_i8)
        # BF16 rows stage no scales: the arena starts the buffer.
        merge_off = 0 if bf16_decode else ret_merge_offset(model_dim, g2_bn, num_valid_max)
        g2_spec += (("ret_merge", (merge_off, int(k2.ret_merge))),)
    if k2.unit_fresh:
        g2_spec += (("g2_fresh", 1),)
    if k2.fast_next:
        assert k2.skip_pad and k2.m_group and not k2.a_ahead and not k2.unit128
        g2_spec += (("g2_fast_next", 1),)
    if k2.ascale_lds:
        assert k2.a_dma_uniform and g2_bm == 64 and g2_bn // nw == 64
        g2_spec += (("g2_as_lds", True),)

    if k1.parallel_plan:
        g2_spec += (("plan_par", 1),)
    if k1.lean_plan:
        assert k1.parallel_plan
        g2_spec += (("plan_lean", 1),)
    if k1.tag_counts:
        assert k1.lean_plan
        g2_spec += (("plan_tag", 1),)
    if k1.plan_spread:
        assert k1.parallel_plan
        g2_spec += (("plan_spread", 1),)
    if k1.wave_tasks:
        assert k1.batch_rows and k1.dedup_rows and k1.bucket_pairs and k1.skip_payload_ready and k1.peer_hoist
        assert k1.merge_release and nw == 8
        g2_spec += (("disp_wave_tasks", 1),)
    if k1.exact_chunks:
        assert gemm1.num_dispatch_cu > 32
        g2_spec += (("disp_exact_chunks", 1),)
    if k1.free_launch:
        assert k2.comb_tok_wait and k1.dedup_rows and k1.tag_counts and k1.early_clear and k1.peer_hoist
        g2_spec += (("disp_free_launch", 1),)
    if k1.early_counts:
        assert k1.tag_counts and k1.early_hist and k1.early_clear and k1.bucket_pairs and k1.lean_plan
        assert k1.free_launch, "rows leave before the launch gate"
        assert gemm1.num_dispatch_cu > 32
        g2_spec += (("plan_early_counts", 1),)
    if k1.early_presend:
        assert k1.early_counts and k1.skew_gate and k1.ordered_rows and k1.xcd_n and k1.presend_rows
        assert k1.presend_all_tokens and k2.comb_tok_wait
        g2_spec += (("disp_early_presend", 1),)
    if k1.presend_order:
        assert k1.batch_rows and k1.dedup_rows and k1.presend_experts and not k1.early_presend
        assert len(k1.presend_order) == 3 and 1 <= k1.presend_order[2] <= 8
        g2_spec += (("disp_presend_order", tuple(int(v) for v in k1.presend_order)),)
    if k1.decode:
        assert (npes, mtpr, model_dim, inter_dim, topk) == (8, 1024, 5120, 2304, 6) and experts_per_rank <= 64
        assert (gemm1.sort_block_m, gemm1.tile_n, gemm1.tile_k, nw, g2_bn, k1.epi_evec) == (128, 512, 256, 8, 512, 8)
        assert k1.presend_order and k1.fast_gate and k1.presend_all_tokens >= mtpr
        assert k1.skip_payload_ready and k1.no_chunk_release and k1.multi_tile_cached_w and k1.claim_batch
        assert k1.a_async_lds and k1.a_look and k1.w_early and not k1.claim_pre
        assert k1.short_tail_rows == 32 and k1.fold_tail == k2.fold_tail == 16
        assert k2.unit128_gate and k2.unit128_a_look and not (k2.unit128_w_groups or k2.unit128_pre)
        assert k2.xcd_chunk and k2.early_xcd and k2.early_k == 2 and k2.skip_pad and k2.nt_single
        assert not (k2.a_ahead or k2.fast_next or k2.xcd_n) and (p2p_quant == "none" or not k2.ret_merge)
        # The word of the per-slot counters where the quantizing workgroups' flags start (_allocate_fused_counters).
        g2_spec += (("decode", quant_flags_offset(num_valid_max)),)
        if k1.decode_short:
            assert k1.plan_spread and k1.ordered_claim and experts_per_rank == 49
            g2_spec += (("decode_short", 1),)
    if k1.source_plan:
        assert k1.early_counts and k1.parallel_plan and k1.peer_hoist and k1.batch_rows and k1.bucket_pairs
        assert not k1.ordered_rows or k1.presend_all_tokens >= mtpr, "the ordered senders' snapshot is not covered"
        g2_spec += (("disp_src_plan", 1),)
    if k1.bucket_pairs:
        assert k1.batch_rows and k1.lean_plan and k1.early_hist
        g2_spec += (("disp_bucket", 1),)
    if k1.hist_wave_groups:
        assert k1.early_hist and k1.bucket_pairs
        g2_spec += (("disp_hist_groups", 1),)
    if k1.fast_gate:
        assert k1.early_hist and k1.early_counts and k1.skew_gate and not k1.hist_wave_groups and not k1.source_plan
        assert k1.presend_all_tokens >= mtpr
        g2_spec += (("disp_fast_gate", 1),)
    if k1.early_hist:
        assert k1.bucket_pairs
        g2_spec += (("disp_early_hist", 1),)
    if k1.peer_hoist:
        g2_spec += (("disp_peer_hoist", 1),)
    if k1.early_clear:
        g2_spec += (("disp_early_clear", 1),)
    if k1.epi_evec != 2:
        g2_spec += (("g1_epi_vec", int(k1.epi_evec)),)
    if k1.dedup_rows:
        assert k1.batch_rows
        g2_spec += (("g1_dedup", 1),)
    if k1.merge_release:
        g2_spec += (("disp_merge_rel", 1),)
    if k1.skip_payload_ready:
        g2_spec += (("disp_no_ready", 1),)
    if k1.pair_k:
        g2_spec += (("g1_pair_k", 1),)
    if k1.a_look:
        g2_spec += (("g1_a_look", 1),)
    if k1.final_a_align:
        g2_spec += (("g1_fa_align", 1),)
    if k1.rows_batch:
        assert k1.dedup_rows
        g2_spec += (("g1_rows_batch", int(k1.rows_batch)),)
    if k1.claim_batch:
        assert k1.dedup_rows and k1.fold_tail and not k1.team
        g2_spec += (("g1_claim_batch", 1),)
    if k1.claim_pre:
        assert k1.claim_batch and k1.xcd_n
        g2_spec += (("g1_claim_pre", 1),)
    if k1.srcmap_uniform:
        assert k1.dedup_rows
        g2_spec += (("g1_srcmap_uni", 1),)
    if k1.w_early:
        assert k1.dedup_rows and k1.a_async_lds
        assert int(k1.w_early) in (1, 2) and (int(k1.w_early) == 1 or k1.ascale_wide)
        g2_spec += (("g1_w_early", int(k1.w_early)),)
    if k1.unit_fresh:
        g2_spec += (("g1_fresh", 1),)
    if k1.claim_under:
        assert k1.claim_batch and not k1.team and int(k1.claim_under) in (1, 2)
        g2_spec += (("g1_under", int(k1.claim_under)),)
    if k1.ascale_wide:
        assert k1.dedup_rows and k1.ascale_packed
        g2_spec += (("g1_as_wide", 1),)
    if k1.trim_groups:
        assert k1.claim_batch and not k1.pair_k and int(k1.mid_tail_rows) == 64
        assert int(gemm1.sort_block_m) == 128
        g2_spec += (("g1_trim", 1),)
    if k1.khalf_pipe:
        assert gemm1.pipe_weights and not k1.pair_k
        g2_spec += (("g1_khalf", 1),)
    if k1.xcd_n:
        assert not k1.team and k1.fold_tail and k2.early_k and k2.early_xcd
        g2_spec += (("g1_xcd_n", 1),)
    if k1.xcd_n2:
        assert k1.xcd_n
        g2_spec += (("g1_xcd_n2", 1),)
    if k1.team:
        assert k1.fold_tail and k1.dedup_rows and k2.early_k and k2.early_xcd
        g2_spec += (("g1_team", 1),)
    if k1.one_row_acquire:
        g2_spec += (("g1_one_acq", 1),)
    if k1.no_chunk_release:
        g2_spec += (("disp_no_rel", 1),)
    if k1.a_async_lds:
        g2_spec += (("g1_a_async", 1),)
    if k1.ascale_packed:
        g2_spec += (("g1_as_pack", 1),)
    if k1.epi_lean:
        assert k1.epi_evec == 8 or not k1.epi_lean & 1
        g2_spec += (("g1_epi_lean", int(k1.epi_lean)),)
    if k1.batch_rows:
        assert k1.dedup_rows
        g2_spec += (("disp_batch", 1),)
    if k1.presend_experts:
        assert k1.batch_rows
        g2_spec += (("disp_presend", int(k1.presend_experts)),)
    if k1.presend_rows:
        assert k1.presend_experts
        g2_spec += (("disp_presend_rows", int(k1.presend_rows)),)
    if k1.ordered_rows:
        assert k1.bucket_pairs and k1.early_hist and k1.dedup_rows and k1.presend_experts and k1.lean_plan
        assert k1.ordered_senders > 0
        g2_spec += (("disp_ordered", int(k1.ordered_senders)),)
        if k1.ordered_par_claim:
            g2_spec += (("disp_ordered_par", 1),)
    if k1.presend_all_tokens:
        assert k1.skew_gate and k1.ordered_rows and k1.xcd_n and k1.presend_rows
        g2_spec += (("disp_presend_all", int(k1.presend_all_tokens)),)
    if k1.ordered_rows and k1.ordered_claim and k1.xcd_n:
        assert k1.parallel_plan
        g2_spec += (("g1_ord_claim", 1),)
    if k1.skew_gate and k1.ordered_rows and k1.xcd_n:
        assert k1.skew_min_tiles > 0 and k1.big_tokens > 0 and k1.parallel_plan
        # On BF16 decode zero is a threshold too: the early CTAs move to GEMM2 after their first stripe.
        base_p = k2.early_p_base if k1.decode and p2p_quant == "none" else (k2.early_p_base or k2.early_p)
        g2_spec += (("sched_gate", (int(k1.skew_min_tiles), int(k1.big_tokens), int(base_p))
            + ((int(k1.skew_den),) if k1.skew_den else ())),)
        if k1.plan_tokens:
            g2_spec += (("gate_plan_tokens", int(k1.plan_tokens)),)
        if k1.order_tokens_sh:
            assert k1.order_tokens_max > 0
            g2_spec += (("gate_order_tokens", (int(k1.order_tokens_sh), int(k1.order_tokens_max))),)
    if k1.tail_cached_w:
        assert k1.multi_tile_cached_w and k1.claim_batch and k1.mid_tail_rows and gemm1.b_nt
        g2_spec += (("g1_tail_cw", 1),)
    if k1.multi_tile_cached_w:
        assert k1.fold_tail and k1.short_tail_rows and k1.xcd_n
        g2_spec += (("g1_multi_cw", 1),)
    if k1.payload_max_blocks:
        g2_spec += (("disp_pmb_max", int(k1.payload_max_blocks)),)
    if k1.payload_small_blocks:
        assert k1.payload_min_blocks and k1.payload_small_tokens
        g2_spec += (("disp_pmb_small", (int(k1.payload_small_blocks), int(k1.payload_small_tokens) * topk)),)
    c_spec = (
        ("blockwise", p2p_quant != "none"), ("topk", topk), ("model_dim", model_dim), ("npes", npes), ("max_tok", mtpr),
        ("combine_token_bytes", 2 * model_dim),
    )
    if k2.comb_tok_wait:
        c_spec += (("tok_wait", True),)
    if k2.route_i8:
        c_spec += (("route_i8", True),)
    if k2.comb_split > 1:
        c_spec += (("split", int(k2.comb_split)),)
    if post_norm:
        c_spec += (("post_norm", True),)
        if post_norm_zero_centered:
            c_spec += (("post_norm_zero_centered", True),)
    # fmt: on
    return g2_spec, c_spec


def _wave_uniform_i64(addr):
    # Hoist a wave-uniform 64-bit address into SGPRs so buffer resources avoid a waterfall.
    v = fx.Uint64(addr)
    lo = fx.rocdl.readfirstlane(T.i32, fx.Uint32(v))
    hi = fx.rocdl.readfirstlane(T.i32, fx.Uint32(v >> 32))
    return (fx.Uint64(hi) << 32) | fx.Uint64(lo)


def _f32_add(a, b):
    """``a + b`` as one unpacked v_add_f32, spelled in asm so the compiler cannot pack it: a v_pk_add_f32 of the two
    halves of one register pair reads a high dword into its low half (op_sel), which reads 0 in lanes 48-63 on gfx950
    while another wave of the SIMD runs MFMA (ROCm/aiter#7818). The same IEEE add: the same bits."""
    operands = [fx.Float32(v).ir_value() for v in (a, b)]
    return fx.Float32(llvm.inline_asm(T.f32, operands, "v_add_f32 $0, $1, $2", "=v,v,v"))


# fmt: off
@aot_factory("mega_moe_large_m")
@functools.cache
def compile_mega_moe_large_m(
    *, model_dim: int, inter_dim: int, experts_per_rank: int, fuse_npes: int, fuse_topk: int,
    fuse_cap: int, fuse_mtpr: int, fuse_scale_dim: int, gemm2_knobs: tuple, fused_combine: tuple,
    sort_block_m: int = 32,
    tile_n: int = 256, tile_k: int = 256, num_waves: int = 4, grid_mult: int = 8,
    pipe_weights: bool = True, mfma_amajor: bool = False, swizzle_a: bool = True,
    async_a_copy: bool = False, use_tile_resource: bool = True,
    waves_per_eu_hint: int = 2, num_cu: int = 256, num_dispatch_cu: int = 32, b_nt: int = -1,
    work_shards: int = 4, payload_chunk_rows: int = 384, swiglu_limit: float = 0.0, fused_g2_chunk: int = 1,
    payload_min_blocks: int = 0, a_dtype: str = "fp8", shared_add: bool = False,
    shared_ksplit: int = 0, shared_plan: tuple = (), act: str = "silu", situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0, w1_gate_up_separated: bool = False,
):
    # act: the GEMM1 epilogue's gated activation (gemm_util.gated_act_f32), SiLU, SwiGLU-OAI or SiTUv2 (Kimi-K3)
    # with compile-time situ_beta / situ_linear_beta (SiluQuantEpilogue), clamped at swiglu_limit.
    assert act in ("silu", "swigluoai", "situv2") and (act == "situv2" or (situ_beta, situ_linear_beta) == (1.0, 1.0))
    # gemm2_knobs / fused_combine are hashable (key, value) specs and part of the compile key.
    # shared_ksplit (LARGE_SHARED_KSPLITS, with shared_add; Gemm1Knobs.shared_fused): the kernel computes the shared expert of
    # this rank's rows itself, with shared_expert's tiles at GEMM1 K split shared_ksplit (a workgroup a unit),
    # into the combine output. shared_plan = Gemm1Knobs.shared_fused (the tile and who claims its units
    # where). Rank-local.
    # shared_add (shared_in): the combine output rows already hold the shared expert's BF16 rows, written
    # there by the dense launches ahead of the kernel on its stream; the reducers add the routed sum to them,
    # bf16(f32(bf16(sum)) + f32(shared)), bit for bit ``routed + shared`` on BF16 tensors.
    # a_dtype: the dispatched rows and GEMM1 A are FP8 or packed FP4 (MXFP4); the GEMM1 output is FP8 for both.
    arch = get_gfx_runtime()
    if arch != "gfx950":
        raise RuntimeError(f"MegaMoEV2 large-input kernel requires gfx950, got {arch}")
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

    assert a_dtype in ("fp8", "fp4")
    a_fp4 = a_dtype == "fp4"
    assert tile_k == 256, "MegaMoE v2 GEMM1 requires tile_k=256"
    A_K_STEP_BYTES = tile_k // (2 if a_fp4 else 1)
    K_ITERS = model_dim // tile_k
    TOTAL_THREADS = NUM_WAVES * 64
    WORK_SHARDS = int(work_shards)
    assert WORK_SHARDS in (1, 2, 4, 8)

    SH = int(shared_ksplit)
    assert SH in (0, *LARGE_SHARED_KSPLITS) and (not SH or (shared_add and act == "silu" and swiglu_limit > 0
        and NUM_WAVES == 8))
    (SH_BM, SH_G1_COLS, SH_G2_COLS, SH_FRONT, SH_FRONT_UNITS, SH_FRONT_GATE, SH_PROD, SH_PROD_UNITS, SH_PLAN,
        SH_PLAN_UNITS, SH_MID, SH_MID_UNITS, SH_LOOP) = (
        (int(v) for v in shared_plan[:13]) if SH else (64, 256, 512, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    # shared_fused_skew: the producer / plan-consumer counts of a launch with ordered sends.
    SH_SKEW = tuple(int(v) for v in shared_plan[13:]) if SH else ()
    # shared_comb_tile: one trailing element.
    SH_COMB_TILE = len(SH_SKEW) in (1, 3)
    SH_SKEW = SH_SKEW[:len(SH_SKEW) - 1] if SH_COMB_TILE else SH_SKEW
    assert len(SH_SKEW) in (0, 2)
    assert SH_MID in (0, 1, 2, 3, 4) and SH_LOOP in (0, 1)
    assert SH_BM in _SH_TILE_ROWS
    SH_N1, SH_N2 = inter_dim // SH_G1_COLS, model_dim // SH_G2_COLS
    assert not SH or (inter_dim % SH_G1_COLS == 0 and model_dim % SH_G2_COLS == 0)
    a_lds_size = sort_block_m * A_K_STEP_BYTES
    a_lds_i32 = a_lds_size // 4
    cs_tile_n = tile_n // 2
    cs_size = sort_block_m * cs_tile_n
    lds_pool_bytes = max(2 * a_lds_size, cs_size * 4)
    _g2 = dict(gemm2_knobs)
    # g1_fold_tail: an m-tile followed by its expert's tail tile of at most g1_fold_tail rows runs both as
    # one tile of sort_block_m + g1_fold_tail rows (contiguous); the tail tile's own units do nothing.
    G1_FOLD = int(_g2.get("g1_fold_tail", 0))
    # plan_par: every wave of the plan CTA plans a slice of the local experts (else warp 0 plans them all).
    PLAN_PAR = bool(_g2.get("plan_par", 0))
    # plan_lean: the plan CTA sizes the payload geometry next to the count exchange (else before it), only its
    # warp 0 fences around the parallel plan (else every wave), and each wave loads its slice's inputs up front.
    PLAN_LEAN = bool(_g2.get("plan_lean", 0))
    # plan_tag: with plan_lean, count words carry the launch tag; plan waves spin on them (no count_done round).
    PLAN_TAG = bool(_g2.get("plan_tag", 0))
    PLAN_SPREAD = bool(_g2.get("plan_spread", 0))
    # g1_multi_cw (g1_xcd_n): on the launches claimed by XCD and n-tile, a full GEMM1 tile of an expert with more than
    # one m-tile loads W1 cached, so the XCD's other tiles of that expert reread the stripe from L2; the other tiles
    # keep b_cache_modifier.
    G1_MULTI_CW = bool(_g2.get("g1_multi_cw", 0))
    # disp_bucket: the pair order is per-expert buckets of fz_mtpr routes, filled by the histogram RMWs.
    DISP_BUCKET = bool(_g2.get("disp_bucket", 0))
    # disp_early_hist (with disp_bucket): the producers count their routes and bump group_done before the launch gate.
    DISP_EARLY_HIST = bool(_g2.get("disp_early_hist", 0))
    DISP_HIST_GROUPS = bool(_g2.get("disp_hist_groups", 0))
    DISP_FAST_GATE = bool(_g2.get("disp_fast_gate", 0))
    # ret_merge: the first RET_MERGE routes of a token to one remote rank return as one row.
    RET_MERGE = int(_g2.get("ret_merge", (0, 0))[1])
    assert DISP_EARLY_HIST == DISP_BUCKET
    # disp_peer_hoist: the payload producers read the destination's rows per tile and ready-order flag once, early.
    DISP_PEER_HOIST = bool(_g2.get("disp_peer_hoist", 0))
    # disp_early_clear: the owner clears its rank-local counters between sending and awaiting the launch handshake.
    DISP_EARLY_CLEAR = bool(_g2.get("disp_early_clear", 0))
    # disp_wave_tasks: a payload producer runs its single-chunk tasks one a wave before the task loop.
    DISP_WAVE_TASKS = bool(_g2.get("disp_wave_tasks", 0))
    # disp_presend_order: (sender workgroups, rows at a time, expert classes).
    DISP_PRESEND_ORDER = tuple(_g2.get("disp_presend_order", ()))
    # The decode spec holds the word offset of the quantizing workgroups' flags.
    QUANT_FLAGS = int(_g2.get("decode", 0))
    DECODE = QUANT_FLAGS > 0
    DECODE_SHORT = bool(_g2.get("decode_short", 0))
    DECODE_QUANT = _decode_quantizes(DECODE, a_dtype, shared_add=shared_add)
    BF16_DECODE = DECODE and _g2["p2p_quant_type"] == "none"
    # The most tokens of a rank that takes early_p_base there: past them the later switch gained nothing.
    BF16_BASE_TOKENS = 640
    if DECODE:
        assert not SH or (SH_FRONT + _DECODE_SENDERS < launch_grid_x - dispatch_blocks and not SH_PROD
            and not SH_SKEW and SH_COMB_TILE)
        assert launch_grid_x == 256 and dispatch_blocks + _DECODE_SENDERS < launch_grid_x
        assert experts_per_rank <= (dispatch_blocks // fuse_npes) * NUM_WAVES
        assert fuse_mtpr * fuse_topk <= 63 * sort_block_m  # at most 64 tiles including an unaligned start
    # disp_exact_chunks: a destination's payload task rounds are the chunks its largest count needs (not at least 4).
    DISP_EXACT_CHUNKS = bool(_g2.get("disp_exact_chunks", 0))
    # disp_free_launch: no launch handshake (Gemm1Knobs.free_launch).
    DISP_FREE_LAUNCH = bool(_g2.get("disp_free_launch", 0))
    assert not DISP_FREE_LAUNCH or (PLAN_TAG and DISP_EARLY_CLEAR and DISP_PEER_HOIST)
    # plan_early_counts: the owner sends the tagged counts before the launch gate.
    PLAN_EARLY_COUNTS = bool(_g2.get("plan_early_counts", 0))
    # disp_src_plan: the producers plan their destination from the broadcast counts (Gemm1Knobs.source_plan).
    DISP_SRC_PLAN = bool(_g2.get("disp_src_plan", 0))
    assert not DISP_SRC_PLAN or (PLAN_EARLY_COUNTS and PLAN_PAR and DISP_PEER_HOIST)
    assert not PLAN_EARLY_COUNTS or DISP_FREE_LAUNCH
    assert not PLAN_EARLY_COUNTS or (PLAN_TAG and DISP_EARLY_HIST and DISP_EARLY_CLEAR)
    n_scale_bytes = (sort_block_m + (int(_g2["g1_short_rows"]) if G1_FOLD else 0)) * (model_dim // 32)
    assert n_scale_bytes % 4 == 0, "the LDS control words follow the A-scale bytes word-aligned"
    G2_NW = int(_g2["NW"])
    if G2_NW != NUM_WAVES:
        raise ValueError(f"GEMM2 NW={G2_NW} must equal the GEMM1 block wave count {NUM_WAVES}")
    G2_BM, G2_BN, G2_SBM = int(_g2["BM"]), int(_g2["BN"]), int(_g2["SBM"])
    if G2_SBM != sort_block_m or sort_block_m % G2_BM:
        raise ValueError(f"GEMM2 BM={G2_BM}/SBM={G2_SBM} must tile the GEMM1 sort_block_m={sort_block_m}")
    MAX_G2_M_BLOCKS = int(_g2["max_g2_m_blocks"])
    # g2_xcd_chunk > 0: one G2 claim head per XCD over the n-major unit order, dealt to the XCDs in
    # chunks of that many units, so the m-blocks sharing a W2 (expert, n-block) slab run together on one
    # XCD and its L2 fetches the slab once. An exhausted XCD steals from the others (decode:
    # the last grid's worth of units is on one common head instead).
    G2_XCD_CHUNK = int(_g2.get("g2_xcd_chunk", 0))
    G2_SHARDS = 8 if G2_XCD_CHUNK else WORK_SHARDS
    # g2_m_group > 0: the XCD claims walk groups of that many m-blocks, all n-blocks of a group before the next
    # group (n-major inside the group), so m-blocks close, and their tokens complete, throughout GEMM2.
    G2_M_GROUP = int(_g2.get("g2_m_group", 0))
    # g2_m_group_base (gated g2_u128): the group of a rank that walks m-blocks.
    G2_M_GROUP_BASE = int(_g2.get("g2_m_group_base", 0)) or G2_M_GROUP
    # g2_early = (K, P): one CTA in K leaves GEMM1 for GEMM2 after a tile claimed past P/16 of the GEMM1 work, so
    # the GEMM2 scatter starts on the XGMI links the finished dispatch left idle while GEMM1 still runs.
    G2_EARLY_K, G2_EARLY_P = _g2.get("g2_early", (0, 0))
    # g2_early_mid = (P, T): with at most T tokens on this rank the early CTAs leave after P/16 instead.
    G2_EARLY_P_MID, G2_EARLY_MID_TOK = _g2.get("g2_early_mid", (0, 0))
    # The spare GEMM1 claim head, set past any work at launch.
    G2_EARLY_SHARD = 7
    # g2_early_xcd: workgroup w runs on XCD w % 8; its in-XCD index w // 8 picks the early set (index % K == 0) and the
    # GEMM1 claim shard ((index // K) % WORK_SHARDS), so every XCD gets the same share of early CTAs and the early and
    # late sets each cover every shard.
    G2_EARLY_XCD = bool(_g2.get("g2_early_xcd", 0))
    assert not G2_EARLY_XCD or (G2_EARLY_K and launch_grid_x % (8 * G2_EARLY_K * WORK_SHARDS) == 0)
    assert not G2_EARLY_K or (G2_EARLY_K >= 2 and WORK_SHARDS <= G2_EARLY_SHARD)
    # G1 completion entries occupy [0, MAX_G2_M_BLOCKS) of the arena; G2 claim heads follow,
    # one 64-byte line per shard, so the two domains never alias.
    G2_HEAD_BYTE_OFF = MAX_G2_M_BLOCKS * 4
    _emit_kw = {
        k: v for k, v in _g2.items()
        if k not in ("max_g2_m_blocks", "inter_dim", "g2_xcd_chunk", "g1_short_rows", "g1_mid_rows", "g2_scale_stage",
            "g1_fold_tail", "plan_par", "g1_epi_vec", "g1_dedup", "g1_team", "g1_pair_k", "g1_a_look", "g1_fa_align", "g1_rows_batch", "g1_srcmap_uni", "g1_claim_batch",
            "g1_w_early", "g1_fresh", "g1_under", "g1_as_wide", "g1_trim", "g1_xcd_n", "disp_merge_rel",
            "disp_no_ready", "g1_one_acq", "disp_no_rel", "g1_a_async", "g1_as_pack", "g1_epi_lean", "g2_a_uni", "g2_skip_pad", "disp_batch",
            "plan_lean", "plan_tag", "plan_spread", "g1_multi_cw", "disp_bucket", "disp_presend", "disp_presend_rows", "disp_ordered", "disp_ordered_par", "disp_presend_all", "g1_ord_claim", "sched_gate", "gate_order_tokens", "gate_plan_tokens", "disp_pmb_small", "disp_pmb_max", "g2_m_group", "g2_m_group_base", "g2_early", "g2_early_xcd", "g2_nt_single", "g2_a_ahead", "g2_fast_next", "g2_fresh", "g2_xcd_n",
            "g2_early_mid", "disp_early_hist", "disp_hist_groups", "disp_fast_gate", "disp_peer_hoist",
            "disp_early_clear", "disp_free_launch", "plan_early_counts", "disp_src_plan", "disp_early_presend", "disp_exact_chunks", "disp_wave_tasks", "disp_presend_order", "g2_u128",
            "g1_khalf", "g1_xcd_n2", "g1_tail_cw", "g1_claim_pre", "g2_u128_pre", "g2_u128_trim", "decode", "decode_short")
    }
    # g1_short_rows > 0: a GEMM1 m-tile whose row g1_short_rows is padding (an expert's tail tile) runs a
    # g1_short_rows-row tile; padding sits at the end of an expert's rows, so so does every later row.
    G1_SHORT_ROWS = int(_g2.get("g1_short_rows", 0))
    # g1_mid_rows > 0 (with g1_fold_tail): a tail tile with more than g1_short_rows real rows whose row g1_mid_rows is
    # padding runs a g1_mid_rows-row tile.
    G1_MID_ROWS = int(_g2.get("g1_mid_rows", 0))
    # g1_epi_vec: output columns per lane in the GEMM1 epilogue's quantize/store pass (SiluQuantEpilogue evec).
    G1_EPI_VEC = int(_g2.get("g1_epi_vec", 2))
    # g1_dedup: one dispatch row per (token, destination) in the token-row region (emit_dispatch_payload dedup);
    # GEMM1 gathers its A rows and scales through the srcmap.
    G1_DEDUP = bool(_g2.get("g1_dedup", 0))
    DISP_PMB_MAX = int(_g2.get("disp_pmb_max", 0))
    G1_PAIR_K = bool(_g2.get("g1_pair_k", 0))
    # g1_khalf: the GEMM1 K-steps run K-half-major (Gemm1Knobs.khalf_pipe).
    G1_KHALF = bool(_g2.get("g1_khalf", 0))
    G1_A_LOOK = bool(_g2.get("g1_a_look", 0))
    G1_TILE_ZERO = 2 if _g2.get("g1_fa_align", 0) else True
    G1_ROWS_BATCH = int(_g2.get("g1_rows_batch", 0))
    G1_SRCMAP_UNI = bool(_g2.get("g1_srcmap_uni", 0))
    G1_CLAIM_BATCH = bool(_g2.get("g1_claim_batch", 0))
    # g1_claim_pre: thread 0's GEMM1 claim before the loop head's drain (Gemm1Knobs.claim_pre).
    G1_CLAIM_PRE = bool(_g2.get("g1_claim_pre", 0))
    # The claim_batch block after the control words: thread-0-private pointers (two dwords each), then claim_under's
    # two words and g1_claim_pre's claim taken before the loop head's drain. A word added to the block goes in
    # ctl_batch_words, whose overlap or overflow fails here.
    CTL_BATCH_WORDS = 16
    CTL_P_HEAD, CTL_P_EXPECTED, CTL_P_READY, CTL_P_SRCMAP, CTL_P_ORDER = (CTL_WORDS + 2 * i for i in range(5))
    # claim_under (requires claim_batch): the unit thread 0 claimed ahead and its kind (_AHEAD_NONE: none).
    G1_UNDER = int(_g2.get("g1_under", 0))
    CTL_AHEAD, CTL_AHEAD_MODE = CTL_WORDS + 10, CTL_WORDS + 11
    # g1_claim_pre's word: past claim_under's words when both are on.
    CTL_PRE_WORK = CTL_WORDS + (12 if G1_UNDER else 10)
    ctl_batch_words = (
        [w + d for w in (CTL_P_HEAD, CTL_P_EXPECTED, CTL_P_READY, CTL_P_SRCMAP, CTL_P_ORDER) for d in (0, 1)]
        + [CTL_PRE_WORK]
        + ([CTL_AHEAD, CTL_AHEAD_MODE] if G1_UNDER else [])
    )
    assert len(set(ctl_batch_words)) == len(ctl_batch_words)
    assert all(CTL_WORDS <= w < CTL_WORDS + CTL_BATCH_WORDS for w in ctl_batch_words)
    assert not G1_CLAIM_PRE or G1_CLAIM_BATCH
    assert not G1_UNDER or G1_CLAIM_BATCH
    ctl_words = CTL_WORDS + (CTL_BATCH_WORDS if G1_CLAIM_BATCH else 0)
    # shared_fused: the claimed shared unit, broadcast to the waves.
    CTL_SH = ctl_words
    ctl_words += 1 if SH else 0
    G1_W_EARLY = int(_g2.get("g1_w_early", 0))
    if DECODE:
        G1_W_EARLY = 1
    G1_AS_WIDE = bool(_g2.get("g1_as_wide", 0))
    G1_FRESH = bool(_g2.get("g1_fresh", 0))
    # g1_tail_cw: a short or mid tail tile after an m-tile of its expert runs a cached-W1 body (tile kinds 11, 12).
    G1_TAIL_CW = bool(_g2.get("g1_tail_cw", 0))
    # g1_trim: a full tile with 5, 6 or 7 of its 8 16-row groups holding rows runs a body whose K-steps skip the
    # others (tile kinds 7, 8, 9); a tile of at most 64 rows is a mid or short one.
    G1_TRIM = (5, 6, 7) if _g2.get("g1_trim", 0) else ()
    G1_XCDN = bool(_g2.get("g1_xcd_n", 0))
    # g1_xcd_n2 (with g1_xcd_n, 12 n-tiles): XCD y claims n-tile y of 16-m-tile groups and n-tile 8 + y // 2 of half
    # of them, so every W1 tile an XCD reads serves 8 or 16 of its m-tiles (g1_xcd_n: n-tiles 8..11 serve one).
    G1_XCDN2 = bool(_g2.get("g1_xcd_n2", 0))
    assert not G1_XCDN2 or (G1_XCDN and N_TILES == 12)
    XCDN_GROUP, XCDN_TASKS = (16, 24) if G1_XCDN2 else (8, N_TILES)
    if DECODE:
        assert G1_XCDN and N_TILES == 9
        # Short decode keeps groups of 8 m-tiles: one column per XCD, the ninth split eight ways.
        if not DECODE_SHORT:
            XCDN_GROUP, XCDN_TASKS = 16, 18
    assert not G1_XCDN or (8 <= N_TILES <= 15 and G1_FOLD and not bool(_g2.get("g1_team", 0)))
    G1_TEAM = bool(_g2.get("g1_team", 0))
    G1_TEAM_SIZE = 8
    assert not G1_TEAM or (launch_grid_x == 256 and G1_FOLD and G1_DEDUP and N_TILES < (1 << 15))
    # disp_merge_rel: a payload chunk's chunk_done RMW reuses its tile-ready release (one system release fewer).
    DISP_MERGE_REL = bool(_g2.get("disp_merge_rel", 0))
    # disp_no_ready: an expert's last payload chunk skips the unread payload_ready release + remote RMW.
    DISP_NO_READY = bool(_g2.get("disp_no_ready", 0))
    # g1_one_acq: with g1_dedup, wave 0 alone acquires after the tile's row stamps landed, then a barrier.
    G1_ONE_ACQ = bool(_g2.get("g1_one_acq", 0))
    # disp_no_rel: with disp_merge_rel, a payload chunk publishes its tiles after its drain without a system release.
    DISP_NO_REL = bool(_g2.get("disp_no_rel", 0))
    # g1_a_async: GEMM1 A copies to LDS are async LDS DMA (no false wait of the A reads on the next step's A copy).
    G1_A_ASYNC = bool(_g2.get("g1_a_async", 0))
    # g1_as_pack: GEMM1 A scales staged to LDS in K-loop order (one ds_read_b32 per row group and K-step).
    G1_AS_PACK = bool(_g2.get("g1_as_pack", 0))
    # g1_epi_lean: the GEMM1 epilogue's quantize/store pass without serial waits (SiluQuantEpilogue lean).
    G1_EPI_LEAN = int(_g2.get("g1_epi_lean", 0))
    # Bit 3: bit 2 in the kernels without the in-kernel shared expert only, and with decode in those too.
    G1_EPI_LEAN = (G1_EPI_LEAN & ~8) | (4 if G1_EPI_LEAN & 8 and (DECODE or not SH) else 0)
    # disp_batch: with g1_dedup, a payload chunk resolves its routes one per thread, then copies the sent rows.
    DISP_BATCH = bool(_g2.get("disp_batch", 0))
    # disp_presend: with disp_batch, the consumer CTAs send the first payload round's token rows before the plan.
    DISP_PRESEND = int(_g2.get("disp_presend", 0))
    # disp_presend_rows: the presend covers disp_presend_rows // tokens experts (between disp_presend and 64).
    DISP_PRESEND_ROWS = int(_g2.get("disp_presend_rows", 0))
    DISP_ORDERED = int(_g2.get("disp_ordered", 0))
    DISP_ORDERED_PAR = bool(_g2.get("disp_ordered_par", 0))
    # disp_presend_all (sched_gate): a rank with at most this many tokens whose rows would go by the ordered senders
    # sends every dedup row by the presend instead, before the plan (the payload tasks send route headers only).
    DISP_PRESEND_ALL = int(_g2.get("disp_presend_all", 0))
    G1_ORD_CLAIM = bool(_g2.get("g1_ord_claim", 0))
    SCHED_GATE = _g2.get("sched_gate")
    assert SCHED_GATE is None or (G1_XCDN and DISP_ORDERED and G2_EARLY_K and G2_EARLY_XCD)
    if SCHED_GATE is not None:
        GATE_MIN_TILES, GATE_BIG_TOKENS, GATE_EARLY_P = (int(v) for v in SCHED_GATE[:3])
        GATE_DEN = int(SCHED_GATE[3]) if len(SCHED_GATE) > 3 else 0
        # gate_order_tokens (the kernels with the in-kernel shared expert): the token range that takes the
        # ordered-send choice below big_tokens (the plan keeps big_tokens alone).
        # decode sends every rank's rows the same way: its choice says only whether the routing looks skewed.
        _got = tuple(_g2.get("gate_order_tokens", (0, 0))) if SH and not DECODE else (0, 0)
        GATE_ORDER_TOKENS = (int(_got[0]), int(_got[1]), GATE_BIG_TOKENS) if _got[0] else GATE_BIG_TOKENS
        # gate_plan_tokens: the plan's own threshold.
        GATE_PLAN_TOKENS = int(_g2.get("gate_plan_tokens", GATE_BIG_TOKENS))
    # disp_pmb_small: (blocks, routes): a rank with at most that many routes gives each destination at least blocks
    # payload producers instead of payload_min_blocks.
    # disp_early_presend (early_counts, the skew gate's presend-all choice): the consumers presend from the epoch gate.
    C_TOK_WAIT_SPEC = bool(dict(fused_combine).get("tok_wait", False))
    EARLY_PRESEND = bool(_g2.get("disp_early_presend", 0))
    assert not EARLY_PRESEND or (
        PLAN_EARLY_COUNTS and SCHED_GATE is not None and DISP_PRESEND_ROWS > 0 and DISP_PRESEND_ALL > 0 and C_TOK_WAIT_SPEC)
    DISP_PMB_SMALL = _g2.get("disp_pmb_small")
    DISP_PMB_SMALL = None if DISP_PMB_SMALL is None else (int(DISP_PMB_SMALL[0]), int(DISP_PMB_SMALL[1]))
    # g2_skip_pad: a GEMM2 unit whose m-block starts on a padding row (the empty half of an expert's padded tail
    # m-tile) is dropped at its claim, before waiting for its GEMM1 tile; the plan marks every real m-block start.
    G2_SKIP_PAD = bool(_g2.get("g2_skip_pad", 0))
    # g2_fold: a GEMM2 unit whose next m-block is its expert's tail of at most g2_fold rows also runs that tail's rows
    # (its units are dropped at their claim); the plan marks row g2_fold of every real m-block.
    G2_FOLD = int(_g2.get("g2_fold", 0))
    # g2_nt_single (with g2_fold): a GEMM2 unit whose m-block is its expert's only one streams W2 (second body).
    G2_NT_SINGLE = bool(_g2.get("g2_nt_single", 0))
    G2_XCDN = bool(_g2.get("g2_xcd_n", 0))
    assert not G2_XCDN or (G2_XCD_CHUNK > 0 and G2_M_GROUP > 0 and 8 <= model_dim // G2_BN <= 15)
    G2_A_AHEAD = bool(_g2.get("g2_a_ahead", 0))
    G2_A_AHEAD_CLAIM_ONLY = int(_g2.get("g2_a_ahead", 0)) == 2
    # With g2_skip_pad, one byte an m-block past the GEMM2 claim words holds its claim outcome, in the A-scale LDS
    # bytes GEMM2 leaves unused.
    G2_CLASS_BYTE = 32
    G2_FAST_NEXT = bool(_g2.get("g2_fast_next", 0))
    G2_FRESH = bool(_g2.get("g2_fresh", 0))
    # g2_scale_stage: GEMM2 row scales go through a rank-local staging buffer (16 bytes per row and n-block,
    # g2_scale_stage) and leave once per row from the m-block's closing unit.
    if _g2.get("g2_scale_stage", 0):
        _emit_kw["scale_stage_nbytes"] = MAX_G2_M_BLOCKS * (int(_g2["model_dim"]) // int(_g2["BN"])) * int(_g2["BM"]) * 16
    # g2_a_uni: every GEMM2 K-step issues its A copy (no waitcnt-merge wait on the copy two steps ahead).
    if _g2.get("g2_a_uni", 0):
        _emit_kw["a_dma_uniform"] = True
    if dict(fused_combine).get("tok_wait") and _g2.get("g2_scale_stage", 0):
        _emit_kw["scale_close_sync"] = True
    if dict(fused_combine).get("post_norm"):
        _emit_kw["unit_weights"] = True
    # g2_u128 = (mode, a_look, w_groups): the claims walk m-tiles (a claimed "m" is an m-tile, G2_CM m-blocks), and
    # a unit of gemm2_compute_u128 is a whole m-tile (both of its m-blocks) x one n-block. Mode 1: every m-tile is
    # such a unit. Mode 2 (G2_U128_MIX): only the m-tiles whose second m-block holds more than g2_fold rows; the
    # others run their first m-block with the 64-row bodies (which fold a second m-block of at most g2_fold rows).
    G2_U128 = _g2.get("g2_u128")
    G2_U128_MIX = bool(G2_U128) and int(G2_U128[0]) == 2
    # Mode 2 gated: only a rank whose plan took the skewed schedule (sched_gate) walks m-tiles; the others walk
    # m-blocks as without g2_u128 (no 128-row unit, G2_CM 1).
    G2_U128_GATE = G2_U128_MIX and bool(G2_U128[3])
    assert not G2_U128_GATE or (SCHED_GATE is not None and G2_NT_SINGLE and not G2_FAST_NEXT)
    G2_CM = 2 if G2_U128 else 1
    # g2_u128_pre: a unit's close issues the next unit's prologue loads (Gemm2Knobs.unit128_pre).
    G2_U128_PRE = bool(_g2.get("g2_u128_pre", 0))
    assert not G2_U128_PRE or (G2_U128 and not G2_U128_MIX and not G2_A_AHEAD and not G2_FAST_NEXT
        and G2_SKIP_PAD and not SH_LOOP)
    assert not G2_U128 or (G2_SBM == 2 * G2_BM and not G2_A_AHEAD and not G2_XCDN and G2_M_GROUP > 0
        and G2_SKIP_PAD and (G2_FOLD == 16 if G2_U128_MIX else not G2_FOLD and not G2_NT_SINGLE))
    _emit_gemm2_unit_u = None
    _u128_kw = {}
    _emit_kw["decode"] = DECODE
    if G2_U128:
        _u128_kw = {**_emit_kw, "g2_fold": G2_BM, "u128": (int(G2_U128[1]), int(G2_U128[2]), tuple(_g2.get("g2_u128_trim", ())))}
    if G2_U128 and not G2_U128_MIX:
        _emit_kw = _u128_kw
    _emit_gemm2_unit, _g2c = make_gemm2_unit_emitter(**_emit_kw)
    if G2_NT_SINGLE:
        _emit_gemm2_unit_nt, _g2c_nt = make_gemm2_unit_emitter(**{**_emit_kw, "use_nt": True})
        assert _g2c_nt["lds_bytes"] == _g2c["lds_bytes"]
    if DECODE:
        _emit_gemm2_unit_16, _g2c_16 = make_gemm2_unit_emitter(
            **{**_emit_kw, "g2_fold": 0, "use_nt": True, "short16": True})
        assert _g2c_16["lds_bytes"] <= _g2c["lds_bytes"]
    G2_LDS_BYTES = _g2c["lds_bytes"]
    if G2_U128_MIX:
        _emit_gemm2_unit_u, _g2c_u = make_gemm2_unit_emitter(**_u128_kw)
        G2_LDS_BYTES = max(G2_LDS_BYTES, _g2c_u["lds_bytes"])
    # GEMM1 and GEMM2 phase lifetimes never overlap inside a CTA: the pool is their max.
    lds_pool_bytes = max(lds_pool_bytes, G2_LDS_BYTES)
    if SH:
        lds_pool_bytes = max(lds_pool_bytes, shared_lds_bytes(
            model_dim=model_dim, inter_dim=inter_dim, bm=SH_BM, g1_cols=SH_G1_COLS, nw=NUM_WAVES))
    # A_scale holds the GEMM1 tile's A scales, then the CTL_* words; GEMM2 keeps its claim scratch words and (with
    # g2_skip_pad) its class bytes in the A-scale bytes, which only GEMM1 tiles use.
    # g1_as_pool: when that does not fit the LDS (hidden 7168 with g1_fold_tail), the GEMM1 A scales go to the pool
    # past the GEMM1 A double buffer, all a GEMM1 K-loop uses of it: the tile's C-shuffle overwrites them only after
    # the barrier ending its K-loop, and the next tile stages them after the barrier ending the C-shuffle.
    # g2_skip_pad class bytes: one a claimed "m", an m-tile with ungated g2_u128 (a gated rank may walk m-blocks).
    G2_CLASS_N = ceildiv(MAX_G2_M_BLOCKS, G2_CM) if G2_U128 and not G2_U128_GATE else MAX_G2_M_BLOCKS
    # G2_U128 mode 1 only classes a tile as skipped or not: where the bytes do not fit, a bit a tile, a byte holding
    # the next 8 tiles of one thread.
    G2_CLASS_BITS = bool(G2_U128 and not G2_U128_MIX and G2_CLASS_BYTE + G2_CLASS_N > n_scale_bytes)
    if G2_CLASS_BITS:
        G2_CLASS_N = ceildiv(G2_CLASS_N, 8 * TOTAL_THREADS) * TOTAL_THREADS
    # A folded tile's A scales (sort_block_m + g1_fold_tail rows) fit the g1_short_rows extra rows.
    assert not G1_FOLD or G1_FOLD <= G1_SHORT_ROWS
    G1_AS_ROWS = sort_block_m + (G1_SHORT_ROWS if G1_FOLD else 0)
    G1_AS_OFF = 2 * G1_AS_ROWS * A_K_STEP_BYTES
    lds_max = get_lds_capacity_bytes(arch)
    G1_AS_POOL = lds_pool_bytes + n_scale_bytes + ctl_words * 4 > lds_max
    if G1_AS_POOL:
        lds_pool_bytes = max(lds_pool_bytes, G1_AS_OFF + n_scale_bytes)
        ctl_byte_off = ceildiv(G2_CLASS_BYTE + (G2_CLASS_N if G2_SKIP_PAD else 0), 4) * 4
    else:
        ctl_byte_off = n_scale_bytes
        assert not G2_SKIP_PAD or G2_CLASS_BYTE + G2_CLASS_N <= n_scale_bytes
    a_scale_bytes = ctl_byte_off + ctl_words * 4
    if lds_pool_bytes + a_scale_bytes > lds_max:
        raise ValueError(f"large-input kernel LDS: pool {lds_pool_bytes} + A-scale {a_scale_bytes} B > {lds_max} B")
    G1_OUT_CACHE = 17
    if BF16_DECODE:
        # _bf16_decode_tile and the claim sharding below depend on this plan.
        assert PLAN_PAR and PLAN_SPREAD and PLAN_TAG and PLAN_LEAN and not DISP_SRC_PLAN
        assert G1_TRIM and G1_MID_ROWS == 64 and G1_MULTI_CW and int(b_nt) > 0
        assert G2_U128_GATE and G1_CLAIM_BATCH and WORK_SHARDS == 4 and G2_EARLY_K == 2
        assert dispatch_blocks >= fuse_npes * ceildiv(experts_per_rank, NUM_WAVES)
    # Every GEMM2/Combine spec field is part of the JIT identity.
    G2_KEY = hashlib.sha1(
        repr((tuple(gemm2_knobs), fused_combine)).encode(), usedforsecurity=False
    ).hexdigest()[:10]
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
    # blockwise: the rows are FP8 with an E8M0 scale per 32 values; else BF16.
    C_BLOCKWISE = bool(_c["blockwise"])
    C_TOPK, C_MTPR = int(_c["topk"]), int(_c["max_tok"])
    C_OUT_BYTES = int(_c["combine_token_bytes"])
    if int(_c["model_dim"]) != model_dim or model_dim % 256:
        raise ValueError("fused Combine model_dim must match GEMM1 and tile by 256")
    # 4 values a lane step: one i32 of FP8 (two of BF16).
    C_N_I32 = model_dim // 4
    C_LOAD_CACHE = 19
    C_STORE_CACHE = 2
    # Reduce unroll: 4 i32 sub-steps per lane step when the row tiles by 256 i32.
    C_U = 4 if C_N_I32 % 256 == 0 else (2 if C_N_I32 % 128 == 0 else 1)
    C_MAIN_END = (C_N_I32 // (64 * C_U)) * (64 * C_U)
    # split: `split` waves share a Combine token, each reducing its own 1/split of the row's columns, and a Combine
    # block is NUM_WAVES // split tokens. A token's reduce is one wave's serial chain of loads, so the tokens that
    # complete last (the launch ends with them) finish split times sooner.
    C_SPLIT = int(_c.get("split", 1))
    assert C_SPLIT in (1, 2, 4) and NUM_WAVES % C_SPLIT == 0
    C_TOK_PER_BLOCK = NUM_WAVES // C_SPLIT
    # i32 columns one wave reduces.
    C_SPAN = C_N_I32 // C_SPLIT
    if C_SPLIT > 1:
        assert C_N_I32 % (64 * C_SPLIT) == 0
        # The largest unroll that tiles the wave's span (640 i32: 5 sub-steps, two lane steps).
        C_U = next(u for u in (5, 4, 2, 1) if (C_SPAN // 64) % u == 0)
        C_MAIN_END = C_SPAN
    # tok_wait: the owner clears the per-token arrival counts before the launch gate; a Combine wave waits until
    # its token's count reaches its valid top-k slots (one per GEMM2 row closed) instead of the generation barrier.
    C_TOK_WAIT = bool(_c.get("tok_wait", False))
    # route_i8: the rows hold offset int8 (u8 = q + 128) instead of E4M3.
    C_ROUTE_I8 = bool(_c.get("route_i8", False))
    assert C_BLOCKWISE or not C_ROUTE_I8
    # post_norm: out = sum_k w_k * rms_norm(g * y_k) (+ the shared expert's row under shared_add); GEMM2 rows y_k
    # arrive unweighted (FP8 or BF16), each route on its own row: every wave of a split token takes the RMS of the
    # whole row.
    C_NORM = bool(_c.get("post_norm", False))
    C_NORM_ZERO_CENTERED = bool(_c.get("post_norm_zero_centered", False))
    assert not (C_NORM and RET_MERGE)

    fz_npes, fz_epr, fz_k = int(fuse_npes), int(experts_per_rank), int(fuse_topk)
    fz_cap, fz_mtpr = int(fuse_cap), int(fuse_mtpr)
    # source_plan: the most rows a rank can hold (every route of every rank, each expert padded to a tile).
    SP_MAX_ROWS = fz_npes * fz_mtpr * fz_k + fz_epr * int(sort_block_m)
    assert not DISP_SRC_PLAN or SP_MAX_ROWS <= (1 << 16), "source_plan clears every tile counter a launch"
    SP_CLEAR_ROWS = min(SP_MAX_ROWS, fz_cap * fz_epr)
    if fz_npes * fz_mtpr > 1 << 24:
        raise ValueError("MegaMoE v2 source-token encoding exceeds 24 bits")
    if fz_k > 1 << 8:
        raise ValueError("MegaMoE v2 top-k slot encoding exceeds 8 bits")
    fz_tile_m = int(sort_block_m)
    assert fz_cap % fz_tile_m == 0, f"fuse_cap({fz_cap}) % tile_m({fz_tile_m}) != 0"
    fz_total_experts = fz_npes * fz_epr
    # Small batches stream B; large batches cache it across M tiles.
    b_cache_modifier = int(b_nt) if int(b_nt) >= 0 else (3 if fz_mtpr <= 512 else 0)
    # A token row: model_dim FP8 bytes or model_dim / 2 packed FP4 bytes. The batched row copies move it in
    # 64-lane column blocks of 1024 values: one dwordx4 a lane (FP8) or one dwordx2 (FP4).
    fz_nbytes = model_dim // (2 if a_fp4 else 1)
    fz_n_i32 = fz_nbytes // 4
    fz_unit_i32 = 2 if a_fp4 else 4
    fz_scale_bytes = int(fuse_scale_dim)
    fz_scale_n_i32 = (fz_scale_bytes + 3) // 4 if fz_scale_bytes > 0 else 0
    fz_enable_scales = fz_scale_bytes > 0
    fz_safe_end_i32 = (fz_n_i32 // 512) * 512
    _validate_dispatch_capacity(
        fz_mtpr, fz_npes, fz_epr, fz_k, fz_tile_m, fz_nbytes, inter_dim, use_tile_resource
    )

    @fx.struct
    class SharedStorage:
        pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
        A_scale: fx.Array[fx.Int8, a_scale_bytes, 16]

    swiglu_suffix = "" if swiglu_limit <= 0 else f"_sl{str(float(swiglu_limit)).replace('.', 'p')}"
    kernel_name = (
        f"megamoe_large_t{sort_block_m}x{tile_n}x{tile_k}"
        f"_w{NUM_WAVES}_gm{grid_mult}"
        f"_dcu{dispatch_blocks}_pw{int(pipe_weights)}ma{int(mfma_amajor)}sw{int(swizzle_a)}"
        f"aa{int(async_a_copy)}"
        f"_tr{int(use_tile_resource)}wpe{waves_per_eu_hint}_bnt{b_cache_modifier}_ws{WORK_SHARDS}"
        f"_pc{payload_chunk_rows}"
        f"{f'_pmb{payload_min_blocks}' if payload_min_blocks else ''}"
        f"{swiglu_suffix}"
        f"{'' if act in ('silu', 'situv2') else f'_{act}'}"
        f"{situv2_name_suffix(situ_beta, situ_linear_beta) if act == 'situv2' else ''}"
        f"_g2bm{G2_BM}bn{G2_BN}nw{G2_NW}c{G2_CHUNK}_{G2_KEY}_combu{C_U}"
        f"{'_afp4' if a_fp4 else ''}"
        f"{'_sha' if shared_add else ''}"
        f"{f'_shk{SH}_' + 'x'.join(str(int(v)) for v in shared_plan) if SH else ''}"
    )

    def _g2_decode(unit, total_m):
        # Chunked (n-major) G2 unit -> (m_block, n_block).
        dn = unit // total_m
        return unit - dn * total_m, dn

    def _g2_is_tail(f_sm, trb_rsrc, e_rsrc, m):
        # BM64 m-block m (SBM 128) is its expert's tail of at most G2_FOLD rows: its row G2_FOLD is padding and it
        # follows an m-block of the same expert (the second half of its m-tile, or the first half of a folded m-tile).
        t = m // fx.Int32(2)
        row = trb_rsrc[t] + (m - t * fx.Int32(2)) * fx.Int32(64)
        pad = (load_at(f_sm, row + fx.Int32(G2_FOLD), fx.Int32, 1) & fx.Int32(0xFFFFFF)) >= fx.Int32(fz_npes * fz_mtpr)
        prev_t = (t > fx.Int32(0)).select(t - fx.Int32(1), t)
        same = (e_rsrc[t] == e_rsrc[prev_t]) & (t > fx.Int32(0))
        return pad & (((m & fx.Int32(1)) == fx.Int32(1)) | same)

    def _g2_group_decode(unit, total_m, tile_order=None, mix=None, group=G2_M_GROUP):
        # mix (gated g2_u128, with tile_order): whether this rank's claims walk m-tiles.
        if const_expr(tile_order is not None and mix is not None):
            if const_expr(G2_M_GROUP_BASE != G2_M_GROUP):
                group = mix.select(fx.Int32(G2_M_GROUP), fx.Int32(G2_M_GROUP_BASE))
            pm, pn = _g2_group_decode(unit, total_m, group=group)
            pt = load_at(AddrBuffer(tile_order), mix.select(pm, pm >> fx.Int32(1)), fx.Int32, 1)
            return mix.select(pt, pt * fx.Int32(2) + (pm & fx.Int32(1))), pn
        if const_expr(tile_order is not None and G2_U128):
            pm, pn = _g2_group_decode(unit, total_m)
            return load_at(AddrBuffer(tile_order), pm, fx.Int32, 1), pn
        if const_expr(tile_order is not None):
            assert G2_SBM == 2 * G2_BM
            pm, pn = _g2_group_decode(unit, total_m)
            pt = load_at(AddrBuffer(tile_order), pm >> fx.Int32(1), fx.Int32, 1)
            return pt * fx.Int32(2) + (pm & fx.Int32(1)), pn
        if const_expr(G2_XCDN):
            xm = unit // fx.Int32(model_dim // G2_BN)
            return xm, unit - xm * fx.Int32(model_dim // G2_BN)
        # m-group G2 unit -> (m_block, n_block); the last group may hold fewer m-blocks.
        group = fx.Int32(group)
        g_units = group * fx.Int32(model_dim // G2_BN)
        g = unit // g_units
        r = unit - g * g_units
        m0 = g * group
        rem = total_m - m0
        gm = (rem < group).select(rem, group)
        dn = r // gm
        return m0 + (r - dn * gm), dn

    def _c_decode(c_word, c_sc_raw, c_lane, c_valid_k):
        # Every lane must run it (ds_bpermute).
        sc_b = fx.Int32(ds_bpermute(T.i32, (c_lane & fx.Int32(~7)) * fx.Int32(4), c_sc_raw))
        sc_b = c_valid_k.select(sc_b, fx.Int32(0))
        c_word = c_valid_k.select(fx.Int32(c_word), fx.Int32(0))
        c_sc = (sc_b << fx.Int32(23)).bitcast(fx.Float32)
        if const_expr(C_ROUTE_I8):
            c_off = fx.Float32(128.0) * c_sc
            return Vec.from_elements(
                [((c_word >> fx.Int32(8 * b)) & fx.Int32(0xFF)).to(fx.Float32) * c_sc - c_off
                 for b in range_constexpr(4)], fx.Float32)
        c_lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=c_word, word_sel=False)
        c_hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=c_word, word_sel=True)
        return c_lo.shuffle(c_hi, [0, 1, 2, 3]) * c_sc

    def _c_gain(c_gain_rsrc, c_ec):
        g = Vec(buffer_load(c_gain_rsrc, c_ec * fx.Int32(2), vec_width=2, dtype=T.i32)).bitcast(fx.BFloat16)
        g = g.to(fx.Float32)
        if const_expr(C_NORM_ZERO_CENTERED):
            g = g + Vec.filled(4, 1.0, fx.Float32)
        return g

    def _c_bf16(c_word, c_valid_k):
        # The 4 BF16 values of a lane step (two i32). An invalid (-1) slot's row is never written this launch: zero
        # its words.
        c_w = Vec(c_word)
        c_w = Vec.from_elements(
            [c_valid_k.select(fx.Int32(c_w[e]), fx.Int32(0)) for e in range_constexpr(2)], fx.Int32)
        return c_w.bitcast(fx.BFloat16).to(fx.Float32)

    def _c_norm_coefs(c_tok, c_lane, c_rsrcs, c_srsrcs, c_valid, c_gain_rsrc, c_wts_addr, c_eps):
        # Each route's coefficient over its whole row (row-base resources, whatever part of it the wave combines);
        # 0 for an invalid slot, whose weight may be NaN.
        sumsq = [fx.Float32(0.0) for _ in range(C_TOPK)]
        for j in range_constexpr(C_N_I32 // 64):
            c_ec = c_lane + fx.Int32(j * 64)
            words = []
            sc_raw = []
            for c_k in range_constexpr(C_TOPK):
                if const_expr(not C_BLOCKWISE):
                    words.append(buffer_load(c_rsrcs[c_k], c_ec * fx.Int32(2), vec_width=2, dtype=T.i32,
                        cache_modifier=C_LOAD_CACHE))
                    continue
                words.append(buffer_load(c_rsrcs[c_k], c_ec, vec_width=1, dtype=T.i32, cache_modifier=C_LOAD_CACHE))
                sc_b = buffer_load(c_srsrcs[c_k], c_ec // fx.Int32(8), vec_width=1, dtype=T.i8,
                    mask=(c_lane & fx.Int32(7)) == fx.Int32(0), cache_modifier=C_LOAD_CACHE)
                sc_raw.append(fx.Uint8(sc_b).to(fx.Uint32).bitcast(fx.Int32))
            g = _c_gain(c_gain_rsrc, c_ec)
            for c_k in range_constexpr(C_TOPK):
                if const_expr(C_BLOCKWISE):
                    z = _c_decode(words[c_k], sc_raw[c_k], c_lane, c_valid[c_k]) * g
                else:
                    z = _c_bf16(words[c_k], c_valid[c_k]) * g
                zz = z * z
                # The row's sum of squares adds lanes of one register pair: unpacked adds (_f32_add), same order.
                sumsq[c_k] = _f32_add(sumsq[c_k], _f32_add(_f32_add(zz[0], zz[1]), _f32_add(zz[2], zz[3])))
        coefs = []
        for c_k in range_constexpr(C_TOPK):
            s = sumsq[c_k]
            for sh in range_constexpr(6):
                s = s + s.shuffle_xor(32 >> sh, 64)
            w = load_at(AddrBuffer(c_wts_addr), c_tok * fx.Int32(C_TOPK) + fx.Int32(c_k), fx.Float32, 1)
            coef = w * fmath.rsqrt(s * fx.Float32(1.0 / model_dim) + c_eps)
            coefs.append(c_valid[c_k].select(coef, fx.Float32(0.0)))
        return coefs

    def _c_accum_fp8(c_ec, U, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid, c_coefs=None, c_gain_rsrc=None):
        vals = [[] for _ in range(U)]
        sc_raw = [[] for _ in range(U)]
        for c_k in range_constexpr(C_TOPK):
            if const_expr(DECODE):
                # Each of the five substeps needs eight scales. Load the contiguous 40 bytes
                # in one instruction per route, then broadcast from the corresponding eight lanes.
                assert U == 5 and not C_NORM
                scale0 = (c_ec - c_lane) // fx.Int32(8)
                sc_b = buffer_load(c_srsrcs[c_k], scale0 + c_lane, vec_width=1, dtype=T.i8,
                    mask=c_lane < fx.Int32(8 * U), cache_modifier=C_LOAD_CACHE)
            for u in range_constexpr(U):
                kw = {"soffset_bytes": u * 256} if u > 0 else {}
                vals[u].append(
                    buffer_load(c_rsrcs[c_k], c_ec, vec_width=1, dtype=T.i32, cache_modifier=C_LOAD_CACHE, **kw)
                )
                if const_expr(not DECODE):
                    sc_b = buffer_load(c_srsrcs[c_k], (c_ec + fx.Int32(u * 64)) // fx.Int32(8), vec_width=1,
                        dtype=T.i8, mask=(c_lane & fx.Int32(7)) == fx.Int32(0), cache_modifier=C_LOAD_CACHE)
                sc_raw[u].append(fx.Uint8(sc_b).to(fx.Uint32).bitcast(fx.Int32))
        c_shared = _c_shared_rows(c_ec, U, c_out_rsrc)
        for u in range_constexpr(U):
            c_acc = Vec.filled(4, 0.0, fx.Float32)
            if const_expr(C_NORM):
                for c_k in range_constexpr(C_TOPK):
                    c_acc = c_acc + _c_decode(vals[u][c_k], sc_raw[u][c_k], c_lane, c_valid[c_k]) * c_coefs[c_k]
                _c_store(c_ec, u, c_acc * _c_gain(c_gain_rsrc, c_ec + fx.Int32(u * 64)), c_shared, c_out_rsrc)
                continue
            if const_expr(C_ROUTE_I8):
                c_sc_sum = fx.Float32(0.0)
            for c_k in range_constexpr(C_TOPK):
                src_lane = c_lane // fx.Int32(8) + fx.Int32(8 * u) if DECODE else c_lane & fx.Int32(~7)
                sc_b = fx.Int32(ds_bpermute(T.i32, src_lane * fx.Int32(4), sc_raw[u][c_k]))
                # An invalid (-1) slot's row is never written this launch: zero its values and scale.
                sc_b = c_valid[c_k].select(sc_b, fx.Int32(0))
                c_word = c_valid[c_k].select(fx.Int32(vals[u][c_k]), fx.Int32(0))
                c_sc = (sc_b << fx.Int32(23)).bitcast(fx.Float32)
                if const_expr(C_ROUTE_I8):
                    # sum (u8 - 128) * sc: the bytes go through v_cvt_f32_ubyte{0..3}, the offset once per lane.
                    c_q = Vec.from_elements(
                        [((c_word >> fx.Int32(8 * b)) & fx.Int32(0xFF)).to(fx.Float32)
                         for b in range_constexpr(4)], fx.Float32)
                    c_acc = c_acc + c_q * c_sc
                    c_sc_sum = c_sc_sum + c_sc
                else:
                    c_lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=c_word, word_sel=False)
                    c_hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=c_word, word_sel=True)
                    c_acc = c_acc + c_lo.shuffle(c_hi, [0, 1, 2, 3]) * c_sc
            if const_expr(C_ROUTE_I8):
                # The offset as one scalar product per unit, subtracted value by value: each unit's offset then
                # sits in the low dword of its own register, which the packed subtract broadcasts (op_sel_hi). The
                # vector product packed two units' offsets into one register pair and read the second one's high
                # dword into the low half (op_sel), the v_pk_*_f32 pattern that reads 0 in lanes 48-63 on gfx950
                # while another wave of the SIMD runs MFMA (ROCm/aiter#7818). Same operations, same bits.
                c_off = fx.Float32(128.0) * c_sc_sum
                c_acc = Vec.from_elements([fx.Float32(c_acc[e]) - c_off for e in range_constexpr(4)], fx.Float32)
            _c_store(c_ec, u, c_acc, c_shared, c_out_rsrc)

    def _c_shared_rows(c_ec, U, c_out_rsrc):
        c_shared = []
        if const_expr(SH):
            # The shared rows with the route loads (one batch); written through by this rank's workgroups (another
            # XCD's, possibly).
            for u in range_constexpr(U):
                c_shared.append(buffer_load(c_out_rsrc, c_ec * fx.Int32(2), vec_width=2, dtype=T.i32,
                    cache_modifier=_SC0_SC1_CACHE, **({"soffset_bytes": u * 512} if u > 0 else {})))
        return c_shared

    def _c_store(c_ec, u, c_acc, c_shared, c_out_rsrc):
        skw = {"soffset_bytes": u * 512} if u > 0 else {}
        c_res = c_acc.to(fx.BFloat16)
        if const_expr(shared_add):
            c_mine = c_shared[u] if SH else buffer_load(
                c_out_rsrc, c_ec * fx.Int32(2), vec_width=2, dtype=T.i32, **skw)
            c_res = (c_res.to(fx.Float32) + Vec(c_mine).bitcast(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
        buffer_store(c_res.bitcast(fx.Int32), c_out_rsrc, c_ec * fx.Int32(2),
            cache_modifier=C_STORE_CACHE, **skw)

    def _c_accum_bf16(c_ec, U, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid, c_coefs=None, c_gain_rsrc=None):
        # BF16 rows: the 4 values of a lane step are two i32, the output's columns.
        vals = [[buffer_load(c_rsrcs[c_k], c_ec * fx.Int32(2), vec_width=2, dtype=T.i32, cache_modifier=C_LOAD_CACHE,
            **({"soffset_bytes": u * 512} if u > 0 else {})) for c_k in range_constexpr(C_TOPK)]
            for u in range_constexpr(U)]
        c_shared = _c_shared_rows(c_ec, U, c_out_rsrc)
        for u in range_constexpr(U):
            c_acc = Vec.filled(4, 0.0, fx.Float32)
            if const_expr(C_NORM):
                for c_k in range_constexpr(C_TOPK):
                    c_acc = c_acc + _c_bf16(vals[u][c_k], c_valid[c_k]) * c_coefs[c_k]
                _c_store(c_ec, u, c_acc * _c_gain(c_gain_rsrc, c_ec + fx.Int32(u * 64)), c_shared, c_out_rsrc)
                continue
            for c_k in range_constexpr(C_TOPK):
                c_acc = c_acc + _c_bf16(vals[u][c_k], c_valid[c_k])
            _c_store(c_ec, u, c_acc, c_shared, c_out_rsrc)

    _c_accum_step = _c_accum_fp8 if C_BLOCKWISE else _c_accum_bf16
    @flyc.jit
    def gemm1_body(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
        sorted_token_ids: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, out_scale: fx.Tensor,
        tokens: fx.Int32, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
        addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_in_sc: fx.Int64, addr_parity: fx.Int64,
        addr_expected: fx.Int64, addr_mtile_ctr: fx.Int64,
        g2_aq: fx.Int64, g2_ascale: fx.Int64, g2_bq: fx.Int64, g2_bscale: fx.Int64, g2_eids: fx.Int64,
        g2_cumsum: fx.Int64, g2_max_expert_tiles: fx.Int64, g2_stids: fx.Int64, g2_sweights: fx.Int64,
        g2_trb: fx.Int64, g2_p2p_comb_inp: fx.Int64, g2_close_ctr: fx.Int64, g2_p2p_tok_ready: fx.Int64,
        c_comb_inp: fx.Int64, c_comb_out: fx.Int64, c_tok_ready: fx.Int64, c_comb_ctr: fx.Int64,
        g2_scale_stage: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, i32_rank: fx.Int32, sh_args,
        c_norm_gain: fx.Int64, c_norm_eps: fx.Float32,
    ):
        # The kernel body; sh_args: shared_ksplit's nine addresses (x's MXFP8 pair, gate_up and its scales, down and
        # its scales, the sync words, the activation and its scales) and the rows it computes (the first ones of the
        # call; the dense launches wrote the others), None without it.
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_buf = lds.pool
        a_scale_lds = lds.A_scale
        # Thread-0-private control words past the A-scale bytes (CTL_* word indices).
        ctl = fx.recast_iter(fx.Int32, a_scale_lds.ptr) + ctl_byte_off // 4
        # The GEMM1 tiles' A scales (g1_as_pool: in the pool past the GEMM1 A double buffer).
        g1_as_lds = (
            _LdsF32View(fx.recast_iter(fx.Int8, lds.pool.ptr) + G1_AS_OFF) if const_expr(G1_AS_POOL) else a_scale_lds
        )
        c_tile = _LdsF32View(fx.recast_iter(fx.Float32, lds.pool.ptr))
        disp_rsrc = ptr_buf_tensor(addr_disp, fx.Int64)
        parity_rsrc = ptr_buf_tensor(addr_parity, fx.Int32)
        expected_rsrc = ptr_buf_tensor(addr_expected, fx.Int32)

        def _disp_ptr(slot):
            return disp_rsrc[fx.Int32(int(slot))]

        a_entry_count = _disp_ptr(DispatchSlot.ENTRY_COUNT)
        a_epoch_gate = _disp_ptr(DispatchSlot.EPOCH_GATE)
        a_work_head = _disp_ptr(DispatchSlot.WORK_HEAD)
        a_work_tail = _disp_ptr(DispatchSlot.WORK_TAIL)
        a_group_done = _disp_ptr(DispatchSlot.GROUP_DONE)
        a_pair_ready = _disp_ptr(DispatchSlot.PAIR_READY)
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
        if const_expr(G1_TEAM):
            ticket = (fx.block_idx.x >> fx.Int32(6)) * fx.Int32(64) + (fx.block_idx.x & fx.Int32(7)) * fx.Int32(8) + (
                (fx.block_idx.x >> fx.Int32(3)) & fx.Int32(7))
        gate_addr = a_epoch_gate + fx.Int64(grid_epoch_slot * 4)
        # source_plan: this rank's tile counters and srcmap marks are clear (its histogram broadcast may leave).
        gate_s_addr = a_epoch_gate + fx.Int64((2 * len(GRID_MULT_VALUES) + grid_epoch_slot) * 4)
        # early_counts: the epoch gate (this launch's parity and expected words are published).
        gate_a_addr = a_epoch_gate + fx.Int64((len(GRID_MULT_VALUES) + grid_epoch_slot) * 4)
        gate_epoch = fx.Int32(generation + fx.Int64(1))
        owner = ticket == fx.Int32(0)
        producer = (ticket > fx.Int32(0)) & (ticket <= fx.Int32(dispatch_blocks))
        producer_slot = ticket - fx.Int32(1)

        if const_expr(DECODE_QUANT):
            # Publish the routed rows before taking shared GEMM1 work so senders can start immediately.
            # The group count uses the BF16 input width, not the packed FP4 row size.
            quant_workers = launch_grid_x - _DECODE_SENDERS - 1 - dispatch_blocks
            assert 0 < quant_workers <= _QUANT_FLAGS
            quant_flags = addr_mtile_ctr + fx.Int64(QUANT_FLAGS * 4)
            quant_tok = load_at(AddrBuffer(addr_disp), fx.Int32(int(DispatchSlot.QUANT_ROWS)), fx.Int64, 1)
            quant_worker = ticket - fx.Int32(dispatch_blocks + 1)
            if (quant_worker >= fx.Int32(0)) & (quant_worker < fx.Int32(quant_workers)):
                emit_quant_rows(num_waves=NUM_WAVES, addr_bf16=addr_in_tok, addr_out=quant_tok, addr_scale=addr_in_sc,
                    groups_per_row=model_dim // 32, max_rows=fz_mtpr, rows=i32_cur_tok, worker=quant_worker,
                    workers=quant_workers, fp4=a_fp4)
                if tid == fx.Int32(0):
                    comm_ops.store_i32_global_system_monotonic(
                        quant_flags + fx.Int64(quant_worker) * fx.Int64(4), gate_epoch)

        if const_expr(SH):
            sh_x, sh_xs, sh_gu, sh_gus, sh_dn, sh_dns, sh_sync, sh_act, sh_act_scale = (
                fx.Int64(comm_ops.wave_uniform_i64(a)) for a in sh_args[:9])
            sh_rows = sh_args[9]
            sh_g1 = make_shared_gemm1(model_dim=model_dim, inter_dim=inter_dim, ksplit=SH,
                swiglu_limit=swiglu_limit, bm=SH_BM, g1_cols=SH_G1_COLS, out_cm=_SC0_SC1_CACHE, nw=NUM_WAVES)
            sh_g2 = make_shared_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=SH_BM, g2_cols=SH_G2_COLS,
                nw=NUM_WAVES)
            sh_lds_base = fx.Int32(fx.ptrtoint(lds.pool.ptr))
            sh_lds_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)
            sh_lds_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
            sh_word = ctl + CTL_SH
            sh_tiles = (sh_rows + fx.Int32(SH_BM - 1)) // fx.Int32(SH_BM)
            sh_g2_units = sh_tiles * fx.Int32(SH_N2)
            sh_out = fx.Int64(comm_ops.wave_uniform_i64(c_comb_out))

            def _sh_word(i):
                return sh_sync + fx.Int64(i) * fx.Int64(4)

            def _sh_claim(head, n_units):
                # Thread 0: a unit m_tile * n_units + n_tile from the claim heads at ``head``, or -1. XCD y's head
                # walks the n-tiles y, y + 8, ..., each over every m-tile, so the units that read one slice of the
                # weight run on one XCD (its L2 fetches the slice once); an XCD out of units takes another's.
                # The heads are read first (one batch of loads): an exhausted head costs no RMW.
                sh_own = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                sh_ys = [(sh_own + fx.Int32(sh_i)) & fx.Int32(7) for sh_i in range_constexpr(8)]
                sh_seen = [fx.Int32(comm_ops.load_i32_acquire(_sh_word(fx.Int32(head) + sh_y * fx.Int32(16))))
                    for sh_y in sh_ys]
                sh_got = fx.Int32(-1)
                for sh_i in range_constexpr(8):
                    sh_y = sh_ys[sh_i]
                    sh_n = (fx.Int32(n_units + 7) - sh_y) // fx.Int32(8)
                    if (sh_got < fx.Int32(0)) & (sh_seen[sh_i] < sh_n * sh_tiles):
                        sh_t = fx.Int32(comm_ops.atomic_add_agent(_sh_word(fx.Int32(head) + sh_y * fx.Int32(16)),
                            fx.Int32(1)))
                        sh_s = sh_t // sh_tiles
                        if sh_s < sh_n:
                            sh_got = (sh_t - sh_s * sh_tiles) * fx.Int32(n_units) + sh_y + sh_s * fx.Int32(8)
                return sh_got

            def _sh_claims(limit, g2_too, until=None, g1_too=True):
                # Shared units from the rank's claim heads, at most ``limit`` (0: until none is left): the GEMM1
                # units (g1_too), then the GEMM2 units, each waiting for its m-tile's GEMM1 units (g2_too True), or
                # only once every GEMM1 unit is done, so without a wait (g2_too "open"). The activation and the BF16
                # rows go past L2 (their readers may run on another XCD). ``until`` = (address, value): no further
                # claim once that word holds the value.
                sh_word_view = fx.make_view(sh_word, fx.make_layout(1, 1))
                sh_left = fx.Int32(limit)
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    if tid == fx.Int32(0):
                        sh_w = fx.Int32(-1)
                        sh_go = fx.Int32(1) == fx.Int32(1)
                        if const_expr(until is not None):
                            sh_go = fx.Int32(comm_ops.load_i32_acquire(until[0])) != until[1]
                            if const_expr(DISP_FAST_GATE):
                                sh_go = (fx.Int32(comm_ops.load_i32_acquire(until[0])) & fx.Int32(
                                    _GATE_EPOCH_MASK)) != (until[1] & fx.Int32(_GATE_EPOCH_MASK))
                        if sh_go:
                            if const_expr(g1_too):
                                sh_w = _sh_claim(_SH_HEAD1, SH_N1)
                            if const_expr(g2_too):  # noqa: SIM102
                                if sh_w < fx.Int32(0):
                                    sh_g2_go = fx.Int32(1) == fx.Int32(1)
                                    if const_expr(g2_too == "open"):
                                        sh_g2_go = fx.Int32(comm_ops.load_i32_acquire(_sh_word(_SH_OPEN))) == (
                                            fx.Int32(1))
                                    if sh_g2_go:
                                        sh_c = _sh_claim(_SH_HEAD2, SH_N2)
                                        if sh_c >= fx.Int32(0):
                                            sh_w = sh_c | fx.Int32(1 << 30)
                                        else:
                                            if const_expr(g2_too == "open"):
                                                # None is left: the other workgroups stop asking.
                                                comm_ops.store_i32_global_agent_release(
                                                    _sh_word(_SH_OPEN), fx.Int32(0))
                        fx.ptr_store(Vec.from_elements([sh_w], fx.Int32), sh_word)
                    fx.barrier()
                    sh_u = fx.Int32(rocdl.readfirstlane(T.i32, Vec(sh_word_view.load())[0]))
                    if (sh_u >= fx.Int32(0)) & (sh_u < fx.Int32(1 << 30)):
                        sh_m1 = sh_u // fx.Int32(SH_N1)
                        sh_g1(lds_base=sh_lds_base, lds_i8=sh_lds_i8, lds_f32=sh_lds_f32, x=sh_x, xs=sh_xs, w=sh_gu,
                            sw=sh_gus, q=sh_act, qs=sh_act_scale, m_tile=sh_m1, n_tile=sh_u - sh_m1 * fx.Int32(SH_N1),
                            rows=sh_rows)
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        fx.barrier()
                        if tid == fx.Int32(0):
                            sh_cnt = _sh_word(fx.Int32(_SH_CNT) + sh_m1 * fx.Int32(3))
                            if fx.Int32(comm_ops.atomic_add_agent(sh_cnt, fx.Int32(1))) == fx.Int32(SH_N1 - 1):
                                comm_ops.store_i32_global_agent_release(sh_cnt + fx.Int64(8), fx.Int32(1))
                                comm_ops.atomic_add_agent(sh_cnt, fx.Int32(-SH_N1))
                            if const_expr(SH_LOOP):  # noqa: SIM102
                                if fx.Int32(comm_ops.atomic_add_agent(_sh_word(_SH_DONE1), fx.Int32(1))) == (
                                        sh_tiles * fx.Int32(SH_N1) - fx.Int32(1)):
                                    comm_ops.store_i32_global_agent_release(_sh_word(_SH_OPEN), fx.Int32(1))
                                    comm_ops.atomic_add_agent(
                                        _sh_word(_SH_DONE1), fx.Int32(0) - sh_tiles * fx.Int32(SH_N1))
                    if const_expr(g2_too):  # noqa: SIM102
                        if sh_u >= fx.Int32(1 << 30):
                            sh_v = sh_u & fx.Int32(0x3FFFFFFF)
                            sh_m2 = sh_v // fx.Int32(SH_N2)
                            sh_cnt2 = _sh_word(fx.Int32(_SH_CNT + 1) + sh_m2 * fx.Int32(3))
                            if tid == fx.Int32(0):
                                comm_ops.wait_i32_until_equals(sh_cnt2 + fx.Int64(4), fx.Int32(1))
                            fx.barrier()
                            comm_ops.invalidate_l1()
                            sh_g2(lds_base=sh_lds_base, lds_i8=sh_lds_i8, q=sh_act, qs=sh_act_scale, w=sh_dn, sw=sh_dns,
                                out=sh_out, m_tile=sh_m2, n_tile=sh_v - sh_m2 * fx.Int32(SH_N2), rows=sh_rows,
                                out_cm=_SC0_SC1_CACHE)
                            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                            fx.barrier()
                            if tid == fx.Int32(0):
                                # The m-tile's last GEMM2 unit rewinds its ready flag, the rank's last sets all-done.
                                if fx.Int32(comm_ops.atomic_add_agent(sh_cnt2, fx.Int32(1))) == fx.Int32(SH_N2 - 1):
                                    comm_ops.store_i32_global_agent_release(sh_cnt2 + fx.Int64(4), fx.Int32(0))
                                    if const_expr(SH_COMB_TILE):
                                        comm_ops.store_i32_global_agent_release(
                                            _sh_word(fx.Int32(_sh_tile_done(fz_mtpr)) + sh_m2), fx.Int32(1))
                                    comm_ops.atomic_add_agent(sh_cnt2, fx.Int32(-SH_N2))
                                if fx.Int32(comm_ops.atomic_add_agent(_sh_word(_SH_DONE), fx.Int32(1))) == (
                                        sh_g2_units - fx.Int32(1)):
                                    comm_ops.store_i32_global_agent_release(_sh_word(_SH_ALL), fx.Int32(1))
                                    comm_ops.atomic_add_agent(_sh_word(_SH_DONE), fx.Int32(0) - sh_g2_units)
                    fx.barrier()
                    sh_active = sh_u >= fx.Int32(0)
                    if const_expr(limit > 0):
                        sh_left = sh_left - fx.Int32(1)
                        sh_active = sh_active & (sh_left > fx.Int32(0))

            if const_expr(SH_FRONT > 0):  # noqa: SIM102
                # The first consumers, which only wait for the launch gate here.
                if (ticket > fx.Int32(dispatch_blocks)) & (ticket <= fx.Int32(dispatch_blocks + SH_FRONT)):
                    _sh_claims(SH_FRONT_UNITS, False, (gate_addr, gate_epoch) if SH_FRONT_GATE else None)

        def _wait_quant():
            if tid < fx.Int32(quant_workers):
                comm_ops.wait_i32_until_equals(quant_flags + fx.Int64(tid) * fx.Int64(4), gate_epoch)
            fx.barrier()

        gate_choice_word = fx.recast_iter(fx.Int32, lds.pool.ptr) + 5

        def _wait_gate():
            if const_expr(DISP_FAST_GATE):
                gw = _spin_gate_word(gate_addr, gate_epoch & fx.Int32(_GATE_EPOCH_MASK))
                fx.ptr_store((gw >> fx.Int32(28)) & fx.Int32(3), gate_choice_word)
            else:
                comm_ops.wait_i32_until_equals(gate_addr, gate_epoch)

        def _early_counts(ec_parity, ec_expected, ec_lds=None):
            emit_early_counts(num_waves=NUM_WAVES, lds_pool_ptr=lds.pool.ptr, gate=(gate_addr, gate_epoch),
                fz_npes=fz_npes, fz_epr=fz_epr, fz_total_experts=fz_total_experts, rank=i32_rank,
                addr_disp=addr_disp, parity=ec_parity, expected=ec_expected,
                dispatch_blocks=dispatch_blocks, payload_chunk_rows=payload_chunk_rows,
                payload_min_blocks=payload_min_blocks, payload_small=DISP_PMB_SMALL,
                exact_chunks=DISP_EXACT_CHUNKS,
                choice=None if SCHED_GATE is None else (
                    fz_tile_m, GATE_MIN_TILES, GATE_ORDER_TOKENS, i32_cur_tok, DISP_PRESEND_ALL),
                skew_den=0 if SCHED_GATE is None else GATE_DEN,
                broadcast=(gate_s_addr, gate_epoch) if DISP_SRC_PLAN else None,
                payload_max_blocks=DISP_PMB_MAX, count_parity=DISP_FREE_LAUNCH,
                lds_hist=ec_lds, geo=None if ec_lds is None else (gate_s_addr, gate_epoch))

        if const_expr(DISP_FAST_GATE):
            # The last producer slot holds no routes: it counts them all in LDS and, from the owner's epoch gate on,
            # sends the counts, makes the choice and publishes the launch gate.
            assert PLAN_EARLY_COUNTS and fz_mtpr * fz_k <= (dispatch_blocks - 1) * TOTAL_THREADS
            if producer_slot == fx.Int32(dispatch_blocks - 1):
                cw_hist = fx.recast_iter(fx.Int32, lds.pool.ptr) + 128
                emit_lds_counts(num_waves=NUM_WAVES, fz_k=fz_k, fz_total_experts=fz_total_experts,
                    i32_cur_tok=i32_cur_tok, addr_in_idx=addr_in_idx, max_routes=fz_mtpr * fz_k, lds_hist=cw_hist)
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(gate_a_addr, gate_epoch)
                    comm_ops.fence_agent_acquire()
                fx.barrier()
                cw_parity = buf_copy_load(parity_rsrc, fx.Int32(0), cache_modifier=_SC0_CACHE)
                cw_expected = buf_copy_load(expected_rsrc, cw_parity, cache_modifier=_SC0_CACHE)
                _early_counts(cw_parity, cw_expected, cw_hist)

        # fast_gate: the counts' workgroup is not one of the histogram's producers.
        hist_producer = producer & (producer_slot < fx.Int32(dispatch_blocks - 1)) if DISP_FAST_GATE else producer
        if const_expr(DISP_EARLY_HIST):  # noqa: SIM102
            # Rank-local only: overlaps the owner's launch handshake.
            if hist_producer:
                emit_dispatch_hist(
                    num_waves=NUM_WAVES, fz_k=fz_k, fz_total_experts=fz_total_experts, addr_disp=addr_disp,
                    i32_cur_tok=i32_cur_tok, addr_in_idx=addr_in_idx, dispatch_blocks=dispatch_blocks,
                    last_word=(fx.recast_iter(fx.Int32, lds.pool.ptr) + 3) if PLAN_EARLY_COUNTS else None,
                    wave_groups=DISP_HIST_GROUPS, max_routes=fz_mtpr * fz_k,
                    counting_blocks=dispatch_blocks - 1 if DISP_FAST_GATE else 0,
                    producer_slot=producer_slot, bucket_cap=fz_mtpr,
                )

        if const_expr(PLAN_EARLY_COUNTS):  # noqa: SIM102
            # The last producer to count (emit_dispatch_hist) waits for the owner's epoch gate only, then sends the
            # rank's counts, sizes the payload geometry, makes the choice and publishes the pair order and the launch
            # gate while the owner clears.
            if hist_producer:
                fx.barrier()
                if fx.Int32(fx.ptr_load(fx.recast_iter(fx.Int32, lds.pool.ptr) + 3, result_type=T.i32)) != fx.Int32(0):
                    if tid == fx.Int32(0):
                        comm_ops.wait_i32_until_equals(gate_a_addr, gate_epoch)
                        comm_ops.fence_agent_acquire()
                    fx.barrier()
                    early_parity = buf_copy_load(parity_rsrc, fx.Int32(0), cache_modifier=_SC0_CACHE)
                    early_expected = buf_copy_load(expected_rsrc, early_parity, cache_modifier=_SC0_CACHE)
                    if const_expr(DISP_FAST_GATE):
                        # The counts' workgroup published the launch gate: only the pair order is left.
                        if tid == fx.Int32(0):
                            comm_ops.wait_i32_until_equals(gate_s_addr, gate_epoch)
                            buf_copy_store(ptr_buf_tensor(a_group_done, fx.Int32), fx.Int32(0), fx.Int32(0),
                                cache_modifier=_SC0_SC1_CACHE)
                            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                            comm_ops.store_i32_global_system_monotonic(
                                _disp_ptr(DispatchSlot.PAIR_ORDER_READY) + fx.Int64(early_parity) * fx.Int64(4),
                                early_expected)
                    else:
                        _early_counts(early_parity, early_expected)

        if const_expr(DECODE):
            # A (source, token) payload slot is independent of the receiver's expert plan.
            # Once the owner cleared tok_ready, overlap all its sends with the count exchange.
            def _send_epoch():
                if const_expr(DECODE_QUANT):
                    _wait_quant()
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(gate_a_addr, gate_epoch)
                    comm_ops.fence_agent_acquire()
                fx.barrier()
                ep_parity = buf_copy_load(parity_rsrc, fx.Int32(0), cache_modifier=_SC0_CACHE)
                return ep_parity, buf_copy_load(expected_rsrc, ep_parity, cache_modifier=_SC0_CACHE)

            assert fz_enable_scales
            first_sender = launch_grid_x - _DECODE_SENDERS
            if (ticket >= fx.Int32(first_sender)) & (i32_cur_tok > fx.Int32(0)):
                # fmt: off
                emit_presend_links(num_waves=NUM_WAVES, fz_k=fz_k, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                    fz_npes=fz_npes, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32, fz_scale_n_i32=fz_scale_n_i32,
                    addr_disp=addr_disp, addr_in_tok=quant_tok if DECODE_QUANT else addr_in_tok, addr_in_sc=addr_in_sc,
                    addr_in_idx=addr_in_idx,
                    i32_cur_tok=i32_cur_tok, worker=ticket - fx.Int32(first_sender), senders=_DECODE_SENDERS,
                    epoch_gate=_send_epoch, lds_pool_ptr=lds.pool.ptr, fz_unit_i32=fz_unit_i32, bf16_decode=BF16_DECODE)
                # fmt: on
        elif const_expr(EARLY_PRESEND):
            # A rank of at most DISP_PRESEND_ALL tokens never takes the ordered senders (emit_ordered_choice), so the
            # rows of its first presend experts go by the presend whatever the choice: the consumers send them from
            # the epoch gate (tok_ready is clear, the stamps' epoch is known), and the rest after the launch gate when
            # the choice is 2.
            if ticket > fx.Int32(dispatch_blocks):
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(gate_a_addr, gate_epoch)
                    comm_ops.fence_agent_acquire()
                fx.barrier()
                if i32_cur_tok <= fx.Int32(DISP_PRESEND_ALL):
                    ep_parity = buf_copy_load(parity_rsrc, fx.Int32(0), cache_modifier=_SC0_CACHE)
                    ep_expected = buf_copy_load(expected_rsrc, ep_parity, cache_modifier=_SC0_CACHE)
                    ep_limit = fx.Int32(DISP_PRESEND_ROWS) // (i32_cur_tok > fx.Int32(0)).select(i32_cur_tok, fx.Int32(1))
                    ep_limit = (ep_limit < fx.Int32(DISP_PRESEND)).select(fx.Int32(DISP_PRESEND), ep_limit)
                    ep_limit = (ep_limit > fx.Int32(64)).select(fx.Int32(64), ep_limit)
                    # fmt: off
                    emit_presend(num_waves=NUM_WAVES, fz_k=fz_k, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                        fz_npes=fz_npes, fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                        fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales, addr_disp=addr_disp,
                        addr_in_tok=addr_in_tok, addr_in_sc=addr_in_sc, addr_in_idx=addr_in_idx, i32_cur_tok=i32_cur_tok,
                        worker=ticket - fx.Int32(dispatch_blocks + 1),
                        workers=fx.Int32(launch_grid_x - 1 - dispatch_blocks),
                        payload_epoch=(ep_expected // fx.Int32(fz_npes)) * fx.Int32(2) - ep_parity,
                        presend_experts=DISP_PRESEND, presend_limit=ep_limit, fz_unit_i32=fz_unit_i32)
                    # fmt: on

        if const_expr(SH_PROD > 0):
            # The first producers past their histogram (not the one that sends the counts): they wait for the launch
            # gate and then for their destinations' plans.
            assert not DISP_FAST_GATE or SH_PROD <= dispatch_blocks - 1
            sh_prod = fx.Int32(SH_PROD)
            if const_expr(SH_SKEW):
                assert DISP_FAST_GATE and SH_SKEW[0] <= SH_PROD
                if producer & (producer_slot < fx.Int32(SH_PROD)):
                    if tid == fx.Int32(0):
                        _wait_gate()
                    fx.barrier()
                    sh_prod = (fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(fx.ptr_load(
                        gate_choice_word, result_type=T.i32)))) == fx.Int32(2)).select(fx.Int32(SH_SKEW[0]), sh_prod)
            if producer & (producer_slot < sh_prod):
                sh_sender = fx.Int32(0)
                if const_expr(PLAN_EARLY_COUNTS):
                    sh_sender = fx.Int32(
                        fx.ptr_load(fx.recast_iter(fx.Int32, lds.pool.ptr) + 3, result_type=T.i32))
                if sh_sender == fx.Int32(0):
                    _sh_claims(SH_PROD_UNITS, True)

        if owner:
            next_parity_lane = fx.Int32(0)
            launch_epoch_lane = fx.Int32(0)
            if tid == fx.Int32(0):
                old_parity = parity_rsrc[fx.Int32(0)]
                next_parity_lane = old_parity ^ fx.Int32(1)
                previous_expected = expected_rsrc[next_parity_lane]
                next_expected = previous_expected + fx.Int32(fz_npes)
                buf_copy_store(expected_rsrc, next_parity_lane, next_expected,
                    cache_modifier=_SC0_SC1_CACHE if DISP_FAST_GATE else 0)
                launch_epoch_lane = (
                    (next_expected // fx.Int32(fz_npes)) * fx.Int32(2) - next_parity_lane
                )
            next_parity = fx.Int32(fx.rocdl.readfirstlane(T.i32, next_parity_lane))
            launch_epoch = fx.Int32(fx.rocdl.readfirstlane(T.i32, launch_epoch_lane))
            if const_expr(PLAN_EARLY_COUNTS):
                if const_expr(C_TOK_WAIT):
                    # Before the epoch gate: this rank's rows leave from it on, and no peer closes a GEMM2 row
                    # of this launch before it holds one.
                    ep_tok_ready = ptr_buf_tensor(c_tok_ready, fx.Int32)
                    for _ti in range_constexpr(ceildiv(C_MTPR, TOTAL_THREADS)):
                        ep_clr = tid + fx.Int32(_ti * TOTAL_THREADS)
                        if ep_clr < c_cur_tok:
                            buf_copy_store(ep_tok_ready, ep_clr, fx.Int32(0),
                                cache_modifier=_SC0_SC1_CACHE if DISP_FAST_GATE else 0)
                # Epoch gate: the parity and expected words, for the CTAs that send the counts and the first rows
                # before the launch gate.
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    if const_expr(DISP_FAST_GATE):
                        # The clears and the expected word went past L2; so do the parity and the gate.
                        buf_copy_store(parity_rsrc, fx.Int32(0), next_parity, cache_modifier=_SC0_SC1_CACHE)
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        comm_ops.store_i32_global_system_monotonic(gate_a_addr, gate_epoch)
                    else:
                        if const_expr(C_TOK_WAIT):
                            comm_ops.fence_system_release()
                        comm_ops.fence_agent_release()
                        buf_copy_store(parity_rsrc, fx.Int32(0), next_parity)
                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                        comm_ops.fence_agent_release()
                        comm_ops.store_i32_system(gate_a_addr, fx.Int32(0), gate_epoch)
                if const_expr(DISP_SRC_PLAN):
                    # A source may publish into this rank's tiles and write its route headers as soon as it holds
                    # this launch's counts of every source, this rank's included: the tile counters and the GEMM2
                    # block marks (srcmap rows 0 and G2_FOLD of every m-block read as real until the plan pads
                    # them) are cleared and written back before this rank's broadcast leaves (the sender waits for the
                    # clear word below; the epoch gate does not wait for the clears). Every peer RMW and header of
                    # the previous launch landed before this rank left it.
                    # Stateless: every row a launch of this capacity can hold (each route once, each expert padded
                    # to a tile), whatever the previous launches' configs left there.
                    sp_tr = ptr_buf_tensor(_disp_ptr(DispatchSlot.TILE_READY), fx.Int32)
                    for sp_t in range(tid, fx.Int32(ceildiv(SP_CLEAR_ROWS, 32)), fx.Int32(TOTAL_THREADS)):
                        buf_copy_store(sp_tr, sp_t, fx.Int32(0))
                    if const_expr(G2_SKIP_PAD):
                        sp_sm = ptr_buf_tensor(_disp_ptr(DispatchSlot.SRCMAP), fx.Int32)
                        for sp_b in range(tid, fx.Int32(SP_CLEAR_ROWS // G2_BM), fx.Int32(TOTAL_THREADS)):
                            buf_copy_store(sp_sm, sp_b * fx.Int32(G2_BM), fx.Int32(0))
                            if const_expr(G2_FOLD > 0):
                                buf_copy_store(sp_sm, sp_b * fx.Int32(G2_BM) + fx.Int32(G2_FOLD), fx.Int32(0))
                if const_expr(DISP_SRC_PLAN):
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if tid == fx.Int32(0):
                        comm_ops.fence_system_release()
                        comm_ops.store_i32_system(gate_s_addr, fx.Int32(0), gate_epoch)
            if const_expr(C_TOK_WAIT and not PLAN_EARLY_COUNTS):
                # Before this rank's launch-ready store: no peer closes a GEMM2 row of this launch until then.
                tok_ready_rsrc = ptr_buf_tensor(c_tok_ready, fx.Int32)
                for _ti in range_constexpr(ceildiv(C_MTPR, TOTAL_THREADS)):
                    clr_tok = tid + fx.Int32(_ti * TOTAL_THREADS)
                    if clr_tok < c_cur_tok:
                        buf_copy_store(tok_ready_rsrc, clr_tok, fx.Int32(0))
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if const_expr(not PLAN_EARLY_COUNTS):  # noqa: SIM102
                # (early_counts: no peer reads the launch word, and the plan's release covers the clears below.)
                if tid == fx.Int32(0):
                    comm_ops.store_i32_system(a_payload_ready_rows, fx.Int32(0), fx.Int32(fz_tile_m))
                    comm_ops.fence_system_release()
            fx.barrier()
            # Called by the threads tid < fz_npes, one per peer.
            def _send_launch_ready(peer):
                comm_ops.fence_system_release()
                remote_launch_ready = ptr_buf_tensor(p_launch_ready, fx.Int64)[peer]
                comm_ops.store_i32_system(remote_launch_ready, i32_rank, launch_epoch)

            def _wait_launch_ready(peer):
                # Equality, not >=, so the 32-bit epoch may wrap: no peer can be a launch of this slot
                # ahead, since finishing this one needs this rank's dispatch.
                comm_ops.wait_i32_until_equals(a_launch_ready + fx.Int64(peer) * fx.Int64(4), launch_epoch)
                comm_ops.fence_system_acquire()

            def _peer():
                return (tid + i32_rank) % fx.Int32(fz_npes)

            def _clear_local():
                if tid == fx.Int32(0):
                    work_head_rsrc = ptr_buf_tensor(a_work_head, fx.Int32)
                    for shard in range_constexpr(8):
                        buf_copy_store(work_head_rsrc, fx.Int32(shard * 16),
                            fx.Int32(1 << 28 if G2_EARLY_K and shard == G2_EARLY_SHARD and not G1_XCDN else 0))
                    buf_copy_store(ptr_buf_tensor(a_work_tail, fx.Int32), fx.Int32(0), fx.Int32(0))
                    if const_expr(not DISP_EARLY_HIST):
                        buf_copy_store(ptr_buf_tensor(a_group_done, fx.Int32), fx.Int32(0), fx.Int32(0))
                if const_expr(G1_TEAM or G1_XCDN) and tid < fx.Int32(8 * 16):
                    buf_copy_store(ptr_buf_tensor(a_work_head, fx.Int32), tid, fx.Int32(0))
                # Rank-local G1 completion entries and G2 claim heads restart every launch; they are
                # cleared before the gate so no CTA of this launch can observe stale values.
                ctr_rsrc = ptr_buf_tensor(addr_mtile_ctr, fx.Int32)
                if tid == fx.Int32(0):
                    for shard in range_constexpr(G2_SHARDS):
                        buf_copy_store(ctr_rsrc, fx.Int32(G2_HEAD_BYTE_OFF // 4 + shard * 16), fx.Int32(0))
                    if const_expr(G2_XCDN or DECODE):
                        buf_copy_store(ctr_rsrc, fx.Int32(G2_HEAD_BYTE_OFF // 4 + 1), fx.Int32(0))
                for _ci in range_constexpr(ceildiv(MAX_G2_M_BLOCKS, TOTAL_THREADS)):
                    clr = tid + fx.Int32(_ci * TOTAL_THREADS)
                    if clr < fx.Int32(MAX_G2_M_BLOCKS):
                        buf_copy_store(ctr_rsrc, clr, fx.Int32(0))
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                # Combine generation lifecycle: bump the layer-local generation,
                # rewind its claim head, and clear the local G2-finished CTA count.
                comb_ctr_rsrc = ptr_buf_tensor(c_comb_ctr, fx.Int32)
                c_gen_prev = buf_copy_load(comb_ctr_rsrc, fx.Int32(1), cache_modifier=_SC0_CACHE)
                fx.barrier()
                c_gen_new = c_gen_prev + fx.Int32(1)
                if tid == fx.Int32(0):
                    buf_copy_store(comb_ctr_rsrc, fx.Int32(1), c_gen_new)
                    buf_copy_store(comb_ctr_rsrc, fx.Int32(0), fx.Int32(0))
                    buf_copy_store(comb_ctr_rsrc, fx.Int32(2), fx.Int32(0))

            if const_expr(DISP_EARLY_CLEAR):
                # The cleared words are rank-local (no peer writes them), so they are cleared while the
                # launch-ready stores travel and the peers' arrive.
                if const_expr(not DISP_FREE_LAUNCH):  # noqa: SIM102
                    if tid < fx.Int32(fz_npes):
                        _send_launch_ready(_peer())
                _clear_local()
                if const_expr(not DISP_FREE_LAUNCH):  # noqa: SIM102
                    if tid < fx.Int32(fz_npes):
                        _wait_launch_ready(_peer())
            else:
                if tid < fx.Int32(fz_npes):
                    peer = _peer()
                    _send_launch_ready(peer)
                    _wait_launch_ready(peer)
                _clear_local()
            if const_expr(SCHED_GATE is not None):
                assert DISP_EARLY_HIST
            if const_expr(SCHED_GATE is not None and not PLAN_EARLY_COUNTS):  # noqa: SIM102
                if (tid >> fx.Int32(6)) == fx.Int32(1):
                    emit_ordered_choice(fz_total_experts=fz_total_experts, fz_npes=fz_npes, fz_tile_m=fz_tile_m,
                        addr_disp=addr_disp,
                        parity=parity_rsrc[fx.Int32(0)] ^ fx.Int32(1),
                        dispatch_blocks=dispatch_blocks, min_tiles=GATE_MIN_TILES, big_tokens=GATE_ORDER_TOKENS,
                        tokens=i32_cur_tok, presend_all=DISP_PRESEND_ALL, skew_den=GATE_DEN)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if const_expr(not PLAN_EARLY_COUNTS):
                comm_ops.fence_system_release()
            fx.barrier()
            if tid == fx.Int32(0):
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                comm_ops.fence_agent_release()
                if const_expr(not PLAN_EARLY_COUNTS):
                    buf_copy_store(parity_rsrc, fx.Int32(0), next_parity)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                comm_ops.fence_agent_release()
                if const_expr(PLAN_EARLY_COUNTS):
                    # The counts' sender publishes the launch gate (with its choice, which the plan reads).
                    _wait_gate()
                    comm_ops.fence_agent_acquire()
                else:
                    comm_ops.store_i32_system(gate_addr, fx.Int32(0), gate_epoch)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
        else:
            if tid == fx.Int32(0):
                _wait_gate()
                comm_ops.fence_agent_acquire()
            fx.barrier()

        payload_parity = buf_copy_load(parity_rsrc, fx.Int32(0), cache_modifier=_SC0_CACHE)
        payload_expected = buf_copy_load(expected_rsrc, payload_parity, cache_modifier=_SC0_CACHE)
        gate_choice = None
        if const_expr(DISP_FAST_GATE):
            gate_choice = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(
                fx.ptr_load(gate_choice_word, result_type=T.i32))))

        def _pair_choice():
            if const_expr(gate_choice is not None):
                return gate_choice
            return ptr_buf_tensor(a_pair_ready, fx.Int32)[fx.Int32(2) + payload_parity]

        if owner:
            emit_dispatch_plan(
                num_waves=NUM_WAVES, fz_npes=fz_npes, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                fz_tile_m=fz_tile_m, fz_total_experts=fz_total_experts, addr_disp=addr_disp, parity=payload_parity,
                expected=payload_expected, dispatch_blocks=dispatch_blocks, payload_chunk_rows=payload_chunk_rows,
                payload_min_blocks=payload_min_blocks, payload_small=DISP_PMB_SMALL, parallel_plan=PLAN_PAR,
                payload_max_blocks=DISP_PMB_MAX,
                g2_skip_bm=G2_BM if G2_SKIP_PAD else 0, g2_fold_mark=G2_FOLD, lean_plan=PLAN_LEAN, tag_counts=PLAN_TAG,
                bucket_pairs=DISP_BUCKET, ordered_rows=DISP_ORDERED, ordered_claim=G1_ORD_CLAIM,
                sched_gate=None if SCHED_GATE is None else (
                    GATE_MIN_TILES, GATE_PLAN_TOKENS * fz_k, G2_EARLY_SHARD * 16, GATE_DEN),
                early_counts=PLAN_EARLY_COUNTS, src_plan=DISP_SRC_PLAN, count_parity=DISP_FREE_LAUNCH,
                keep_group_done=bool(DISP_FAST_GATE),
                exact_chunks=DISP_EXACT_CHUNKS,
                plan_spread=PLAN_SPREAD, wave_headers=DECODE, tiny_last=DECODE_SHORT,
                bf16_decode=BF16_DECODE,
            )

        presend_limit = None
        if const_expr(DISP_PRESEND_ROWS > 0):
            presend_limit = fx.Int32(DISP_PRESEND_ROWS) // (i32_cur_tok > fx.Int32(0)).select(i32_cur_tok, fx.Int32(1))
            presend_limit = (presend_limit < fx.Int32(DISP_PRESEND)).select(fx.Int32(DISP_PRESEND), presend_limit)
            presend_limit = (presend_limit > fx.Int32(64)).select(fx.Int32(64), presend_limit)
        presend_first = presend_limit
        if const_expr(DISP_PRESEND_ALL > 0):
            # Choice 2 (emit_ordered_choice): this rank's presend sends every row.
            presend_limit = (_pair_choice() == fx.Int32(2)).select(
                fx.Int32(fz_epr), presend_limit)
        def _ordered_rows():
            # fmt: off
            emit_ordered_rows(num_waves=NUM_WAVES, fz_k=fz_k, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                fz_npes=fz_npes, fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales, addr_disp=addr_disp,
                addr_in_tok=addr_in_tok, addr_in_sc=addr_in_sc, addr_in_idx=addr_in_idx, parity=payload_parity,
                expected=payload_expected, lds_pool_ptr=lds.pool.ptr, fz_unit_i32=fz_unit_i32,
                par_claim=DISP_ORDERED_PAR)
            # fmt: on

        def _presend_ordered():
            # The senders are the last consumer CTAs (the shared expert's plan-wait claims go to the first ones).
            po_senders, po_batch, po_classes = DISP_PRESEND_ORDER
            po_first = launch_grid_x - 1 - dispatch_blocks - po_senders
            assert po_first >= 0
            po_worker = ticket - fx.Int32(dispatch_blocks + 1)
            if po_worker >= fx.Int32(po_first):
                # fmt: off
                emit_presend_ordered(
                    num_waves=NUM_WAVES, fz_k=fz_k, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                    fz_npes=fz_npes, fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                    fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales, addr_disp=addr_disp,
                    addr_in_tok=addr_in_tok, addr_in_sc=addr_in_sc, addr_in_idx=addr_in_idx,
                    i32_cur_tok=i32_cur_tok, worker=po_worker - fx.Int32(po_first), senders=po_senders,
                    payload_epoch=(payload_expected // fx.Int32(fz_npes)) * fx.Int32(2) - payload_parity,
                    presend_experts=DISP_PRESEND, presend_limit=presend_limit, lds_pool_ptr=lds.pool.ptr,
                    batch=po_batch, classes=po_classes, fz_unit_i32=fz_unit_i32)
                # fmt: on

        def _presend(first=None):
            if const_expr(DISP_PRESEND_ORDER):
                # Only a launch whose presend sends every row (the skew gate's choice 2): the others' rows are
                # shared with the payload tasks, which the senders alone would hold up.
                assert DISP_PRESEND_ALL > 0 and first is None
                if _pair_choice() == fx.Int32(2):
                    _presend_ordered()
                else:
                    _presend_base(first)
            else:
                _presend_base(first)

        def _presend_base(first=None):
            # fmt: off
            emit_presend(presend_from=first,
                num_waves=NUM_WAVES, fz_k=fz_k, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                fz_npes=fz_npes, fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales, addr_disp=addr_disp,
                addr_in_tok=addr_in_tok, addr_in_sc=addr_in_sc, addr_in_idx=addr_in_idx, i32_cur_tok=i32_cur_tok,
                worker=ticket - fx.Int32(dispatch_blocks + 1), workers=fx.Int32(launch_grid_x - 1 - dispatch_blocks),
                payload_epoch=(payload_expected // fx.Int32(fz_npes)) * fx.Int32(2) - payload_parity,
                presend_experts=DISP_PRESEND, presend_limit=presend_limit, fz_unit_i32=fz_unit_i32)
            # fmt: on

        def _rows_ordered():
            return _pair_choice() == fx.Int32(1)

        def _rows_before_plan():
            # Ordered senders or a presend of every row: the payload tasks send route headers only.
            return _pair_choice() != fx.Int32(0)

        payload_limit = fx.Int32(DISP_PRESEND) if presend_limit is None else presend_limit

        if const_expr(DECODE):
            payload_limit = fx.Int32(fz_epr)
        elif const_expr(DISP_ORDERED):
            assert DISP_BUCKET and DISP_BATCH and G1_DEDUP and DISP_PRESEND > 0
            assert DISP_ORDERED < launch_grid_x
            if const_expr(SCHED_GATE is not None):
                if ticket > fx.Int32(dispatch_blocks):
                    if _rows_ordered():
                        if ticket >= fx.Int32(launch_grid_x - DISP_ORDERED):
                            _ordered_rows()
                    else:
                        if const_expr(EARLY_PRESEND):
                            if i32_cur_tok <= fx.Int32(DISP_PRESEND_ALL):
                                # The first experts' rows left at the epoch gate.
                                if _pair_choice() == fx.Int32(2):
                                    _presend(presend_first)
                            else:
                                _presend()
                        else:
                            _presend()
            else:
                presend_limit = fx.Int32(fz_epr)
                if ticket >= fx.Int32(max(launch_grid_x - DISP_ORDERED, dispatch_blocks + 1)):
                    _ordered_rows()
        elif const_expr(DISP_PRESEND > 0):  # noqa: SIM102
            if ticket > fx.Int32(dispatch_blocks):
                _presend()

        if producer:
            emit_dispatch_group(
                num_waves=NUM_WAVES, fz_k=fz_k, fz_total_experts=fz_total_experts, addr_disp=addr_disp,
                i32_cur_tok=i32_cur_tok, addr_in_idx=addr_in_idx, dispatch_blocks=dispatch_blocks,
                producer_slot=producer_slot, parity=payload_parity, expected=payload_expected,
                bucket_cap=fz_mtpr if DISP_BUCKET else 0,
            )
            if const_expr(SCHED_GATE is not None):
                payload_limit = _rows_before_plan().select(fx.Int32(fz_epr), payload_limit)
            producers_per_destination = fx.Int32(dispatch_blocks // fz_npes)
            chunks_per_destination = fx.Int32(ceildiv(fz_mtpr, payload_chunk_rows))
            payload_active = fx.Int32(0) == fx.Int32(0)
            if const_expr(dispatch_blocks > 32):
                producer_destination = producer_slot % fx.Int32(fz_npes)
                producer_round = producer_slot // fx.Int32(fz_npes)
                producers_per_destination = ptr_buf_tensor(a_payload_blocks_per_destination, fx.Int32)[
                    producer_destination]
                chunks_per_destination = ptr_buf_tensor(a_payload_chunks_per_destination, fx.Int32)[
                    producer_destination]
                payload_active = producer_round < producers_per_destination
            if const_expr(DECODE):
                if producer_slot // fx.Int32(fz_npes) < fx.Int32(ceildiv(fz_epr, NUM_WAVES)):
                    emit_decode_headers(num_waves=NUM_WAVES, fz_npes=fz_npes, fz_epr=fz_epr,
                        fz_k=fz_k, fz_mtpr=fz_mtpr, rank=i32_rank, addr_disp=addr_disp,
                        addr_in_wts=addr_in_wts, producer_slot=producer_slot, parity=payload_parity,
                        expected=payload_expected, chunk=payload_chunk_rows, tile_m=fz_tile_m,
                        route_ids=addr_in_idx, tokens_i32=i32_cur_tok, ret_merge=RET_MERGE)
            elif payload_active:
                emit_dispatch_payload(
                    num_waves=NUM_WAVES, fz_epr=fz_epr, fz_k=fz_k, fz_mtpr=fz_mtpr, rank=i32_rank,
                    fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                    fz_safe_end_i32=fz_safe_end_i32, fz_scale_n_i32=fz_scale_n_i32,
                    fz_enable_scales=fz_enable_scales, addr_disp=addr_disp, addr_in_tok=addr_in_tok,
                    addr_in_wts=addr_in_wts, addr_in_sc=addr_in_sc, dispatch_blocks=dispatch_blocks,
                    producer_slot=producer_slot, parity=payload_parity, expected=payload_expected,
                    producers_per_destination=producers_per_destination, payload_chunk_rows=payload_chunk_rows,
                    chunks_per_destination=chunks_per_destination, dedup=G1_DEDUP, addr_in_idx=addr_in_idx,
                    merge_release=DISP_MERGE_REL, skip_payload_ready=DISP_NO_READY, chunk_release=not DISP_NO_REL,
                    batch_rows=DISP_BATCH, lds_pool_ptr=lds.pool.ptr,
                    presend_experts=DISP_PRESEND, bucket_pairs=DISP_BUCKET, presend_limit=presend_limit if SCHED_GATE is None else payload_limit,
                    tile_rows=fz_tile_m if DISP_FREE_LAUNCH or DISP_SRC_PLAN else 0, wave_tasks=DISP_WAVE_TASKS,
                    src_plan=(_disp_ptr(DispatchSlot.ALL_COUNTS)
                        + fx.Int64(payload_parity) * fx.Int64(fz_npes * fz_total_experts * 4),
                        _count_tag(payload_expected, payload_parity, fz_npes),
                        fz_tile_m) if DISP_SRC_PLAN else None,
                    ret_merge=RET_MERGE,
                    hoist_peer=DISP_PEER_HOIST, fz_unit_i32=fz_unit_i32,
                )
            if const_expr(DISP_ORDERED > launch_grid_x - 1 - dispatch_blocks):  # noqa: SIM102
                if ticket >= fx.Int32(launch_grid_x - DISP_ORDERED):
                    if const_expr(SCHED_GATE is not None):
                        if _rows_ordered():
                            _ordered_rows()
                    else:
                        _ordered_rows()
        addr_tile_ready = _disp_ptr(DispatchSlot.TILE_READY)
        addr_tile_expected = _disp_ptr(DispatchSlot.TILE_EXPECTED)
        wave_id = fx.thread_idx.x // 64

        w_rsrc = ptr_buf_tensor(fx.get_iter(w), fx.Int32, unit_elems=4)
        sx_rsrc = ptr_buf_tensor(fx.get_iter(scale_x), fx.Int32, unit_elems=4)
        sw_rsrc = ptr_buf_tensor(fx.get_iter(scale_w), fx.Int32)
        trb_rsrc = ptr_buf_tensor(fx.get_iter(sorted_token_ids), fx.Int32)
        expert_rsrc = ptr_buf_tensor(fx.get_iter(expert_ids), fx.Int32)
        nv_rsrc = ptr_buf_tensor(fx.get_iter(num_valid_ids), fx.Int32)
        scale_cols = (inter_dim // 32 + 7) // 8 * 8
        os_nbytes = tokens * fx.Int32(scale_cols) + fx.Int32(8192)
        if const_expr(use_tile_resource):
            out_rsrc = None
        else:
            out_nbytes = tokens * fx.Int32(inter_dim)
            out_rsrc = ptr_buf_tensor(fx.get_iter(out), fx.Int16, num_records_bytes=out_nbytes)
        os_rsrc = ptr_buf_tensor(fx.get_iter(out_scale), fx.Int8, num_records_bytes=os_nbytes)
        os_pairs = ptr_buf_tensor(fx.get_iter(out_scale), fx.Int16, num_records_bytes=os_nbytes) if const_expr(DECODE) else None

        if const_expr(G1_TEAM):
            t_team = (fx.block_idx.x & fx.Int32(7)) * fx.Int32(4) + (fx.block_idx.x >> fx.Int32(6))
            t_member = (fx.block_idx.x >> fx.Int32(3)) & fx.Int32(7)
            t_arr = a_work_head + fx.Int64(fx.Int32(16) + t_team) * fx.Int64(4)
            t_start = a_work_head + fx.Int64(fx.Int32(48) + t_team) * fx.Int64(4)
            t_pub = a_work_head + fx.Int64(fx.Int32(80) + t_team) * fx.Int64(4)
            t_round_ptr = ctl + CTL_TEAM_ROUND
            t_leave_ptr = ctl + CTL_TEAM_LEAVE

            def _team_spin_ge(addr, target):
                cur = fx.Int32(comm_ops.atomic_add_agent(addr, fx.Int32(0)))
                while cur < target:
                    cur = fx.Int32(comm_ops.atomic_add_agent(addr, fx.Int32(0)))
                return cur

            def _team_start():
                t_rnd = fx.Int32(fx.ptr_load(t_round_ptr, result_type=T.i32))
                comm_ops.atomic_add_agent(t_start, fx.Int32(1))
                _team_spin_ge(t_start, t_rnd * fx.Int32(G1_TEAM_SIZE))

        g1_row_map = None
        if const_expr(G1_DEDUP):
            row_arrived = _disp_ptr(DispatchSlot.ROW_ARRIVED)

            def _wait_rows(srcs):
                # The launch epoch sits in a thread-0-private LDS word written before the GEMM1 loop.
                epoch = ctl[CTL_EPOCH]
                if const_expr(G1_ROWS_BATCH == 2):
                    # Branch-free: a padding row reads the stamp of slot 0 and takes the epoch instead.
                    stamp_addrs = []
                    first_stamps = []
                    for src in srcs:
                        slot = src & fx.Int32(0xFFFFFF)
                        real = slot < fx.Int32(fz_npes * fz_mtpr)
                        stamp_addr = row_arrived + fx.Int64(real.select(slot, fx.Int32(0))) * fx.Int64(4)
                        stamp = fx.Int32(comm_ops.load_i32_acquire(stamp_addr))
                        stamp_addrs.append(stamp_addr)
                        first_stamps.append(real.select(stamp, fx.Int32(epoch)))
                    for stamp_addr, stamp in zip(stamp_addrs, first_stamps):
                        comm_ops.spin_from_until_eq_i32(stamp_addr, epoch, stamp)
                elif const_expr(G1_ROWS_BATCH):
                    first_stamps = []
                    for src in srcs:
                        slot = src & fx.Int32(0xFFFFFF)
                        stamp = fx.Int32(epoch)
                        if slot < fx.Int32(fz_npes * fz_mtpr):
                            stamp = fx.Int32(comm_ops.load_i32_acquire(row_arrived + fx.Int64(slot) * fx.Int64(4)))
                        first_stamps.append(stamp)
                    for src, stamp in zip(srcs, first_stamps):
                        slot = src & fx.Int32(0xFFFFFF)
                        if slot < fx.Int32(fz_npes * fz_mtpr):
                            comm_ops.spin_from_until_eq_i32(row_arrived + fx.Int64(slot) * fx.Int64(4), epoch, stamp)
                else:
                    for src in srcs:
                        slot = src & fx.Int32(0xFFFFFF)
                        if slot < fx.Int32(fz_npes * fz_mtpr):
                            comm_ops.wait_i32_until_equals(row_arrived + fx.Int64(slot) * fx.Int64(4), epoch)
                if const_expr(G1_TEAM):  # noqa: SIM102
                    if tid == fx.Int32(0):
                        _team_start()
                fx.barrier()
                if const_expr(G1_ONE_ACQ):
                    # The barrier ordered every wave's stamp spin first; one cache invalidate serves the CU.
                    if tid < fx.Int32(64):
                        comm_ops.fence_system_acquire()
                    fx.barrier()
                else:
                    comm_ops.fence_system_acquire()

            g1_row_map = {
                "srcmap": ptr_buf_tensor(
                    _wave_uniform_i64(_disp_ptr(DispatchSlot.SRCMAP)) if G1_SRCMAP_UNI
                    else _disp_ptr(DispatchSlot.SRCMAP), fx.Int32),
                "x_token": 0,
                "x_bytes": fz_npes * fz_mtpr * fz_nbytes, "scale_token": 0, "rows": fz_npes * fz_mtpr,
                "wait": _wait_rows,
            }
        # claim_under: thread 0's hooks in a tile (filled below, ahead of the tile loop).
        g1_under = [None, None]
        g1_runners = build_fused_gemm1(
            x_tensor=x, w_rsrc=w_rsrc,
            sw_rsrc=sw_rsrc, sx_rsrc=sx_rsrc, out_rsrc=out_rsrc, os_rsrc=os_rsrc,
            trb_rsrc=trb_rsrc, tib_rsrc=trb_rsrc, expert_rsrc=expert_rsrc, out_tensor=out,
            a_buf=a_buf, a_scale_lds=g1_as_lds, c_tile=c_tile,
            model_dim=model_dim, inter_dim=inter_dim, sort_block_m=sort_block_m,
            tile_n=tile_n, num_waves=NUM_WAVES, n_per_wave=n_per_wave, wave_id=wave_id,
            m_repeat=M_REPEAT, num_acc_n=NUM_ACC_N, a_k_step_bytes=A_K_STEP_BYTES,
            total_threads=TOTAL_THREADS, k_iters=K_ITERS, a_lds_i32=a_lds_i32,
            n_tiles=N_TILES, experts_per_rank=fz_epr, b_cache_modifier=b_cache_modifier,
            swizzle_a=swizzle_a, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor,
            async_a_copy=async_a_copy, use_tile_resource=use_tile_resource, indirect_input=False,
            evec=G1_EPI_VEC, swiglu_limit=swiglu_limit, out_cache_modifier=G1_OUT_CACHE, tile_zero=G1_TILE_ZERO,
            act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
            fused_v8=True, epi_lean=G1_EPI_LEAN, short_rows=G1_SHORT_ROWS, fold_rows=G1_FOLD, row_map=g1_row_map,
            a_async_lds=G1_A_ASYNC, ascale_packed=G1_AS_PACK, a_dtype=a_dtype, pair_k=G1_PAIR_K,
            a_look=G1_A_LOOK, w_early=G1_W_EARLY, ascale_wide=G1_AS_WIDE, fresh=G1_FRESH, under=g1_under,
            khalf=G1_KHALF, tile16=DECODE,
            w1_gate_up_separated=w1_gate_up_separated,
        )
        _do_scheduled_tile = g1_runners[1]
        _do_trim_tile = {}
        if const_expr(G1_TRIM):
            for g1_tg in G1_TRIM:
                _do_trim_tile[g1_tg] = build_fused_gemm1(
                    x_tensor=x, w_rsrc=w_rsrc,
                    sw_rsrc=sw_rsrc, sx_rsrc=sx_rsrc, out_rsrc=out_rsrc, os_rsrc=os_rsrc,
                    trb_rsrc=trb_rsrc, tib_rsrc=trb_rsrc, expert_rsrc=expert_rsrc, out_tensor=out,
                    a_buf=a_buf, a_scale_lds=g1_as_lds, c_tile=c_tile,
                    model_dim=model_dim, inter_dim=inter_dim, sort_block_m=sort_block_m,
                    tile_n=tile_n, num_waves=NUM_WAVES, n_per_wave=n_per_wave, wave_id=wave_id,
                    m_repeat=M_REPEAT, num_acc_n=NUM_ACC_N, a_k_step_bytes=A_K_STEP_BYTES,
                    total_threads=TOTAL_THREADS, k_iters=K_ITERS, a_lds_i32=a_lds_i32,
                    n_tiles=N_TILES, experts_per_rank=fz_epr, b_cache_modifier=b_cache_modifier,
                    swizzle_a=swizzle_a, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor,
                    async_a_copy=async_a_copy, use_tile_resource=use_tile_resource, indirect_input=False,
                    evec=G1_EPI_VEC, swiglu_limit=swiglu_limit, out_cache_modifier=G1_OUT_CACHE, tile_zero=G1_TILE_ZERO,
                    act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
                    fused_v8=True, epi_lean=G1_EPI_LEAN, short_rows=G1_SHORT_ROWS, fold_rows=G1_FOLD, row_map=g1_row_map,
                    a_async_lds=G1_A_ASYNC, ascale_packed=G1_AS_PACK, a_dtype=a_dtype, pair_k=G1_PAIR_K,
                    a_look=G1_A_LOOK, w_early=G1_W_EARLY, ascale_wide=G1_AS_WIDE, fresh=G1_FRESH, under=g1_under,
                    m_groups=g1_tg, khalf=G1_KHALF, trim_output=BF16_DECODE,
                    w1_gate_up_separated=w1_gate_up_separated,
                )[1]
        _do_short_tile = g1_runners[2] if G1_SHORT_ROWS else None
        _do_fold_tile = g1_runners[3] if G1_FOLD else None
        _do_tile16 = g1_runners[4] if DECODE else None
        _do_scheduled_tile_c = None
        if const_expr(G1_MULTI_CW and b_cache_modifier != 0):
            assert G1_FOLD and G1_XCDN and (SCHED_GATE is None or G2_EARLY_K > 0)
            # Only the full-tile runner is used with cached weights. Short and folded
            # passes keep their byte stores and the barrier between head and tail.
            g1_runners_c = build_fused_gemm1(
                x_tensor=x, w_rsrc=w_rsrc,
                sw_rsrc=sw_rsrc, sx_rsrc=sx_rsrc, out_rsrc=out_rsrc, os_rsrc=os_rsrc,
                trb_rsrc=trb_rsrc, tib_rsrc=trb_rsrc, expert_rsrc=expert_rsrc, out_tensor=out,
                a_buf=a_buf, a_scale_lds=g1_as_lds, c_tile=c_tile,
                model_dim=model_dim, inter_dim=inter_dim, sort_block_m=sort_block_m,
                tile_n=tile_n, num_waves=NUM_WAVES, n_per_wave=n_per_wave, wave_id=wave_id,
                m_repeat=M_REPEAT, num_acc_n=NUM_ACC_N, a_k_step_bytes=A_K_STEP_BYTES,
                total_threads=TOTAL_THREADS, k_iters=K_ITERS, a_lds_i32=a_lds_i32,
                n_tiles=N_TILES, experts_per_rank=fz_epr, b_cache_modifier=0,
                swizzle_a=swizzle_a, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor,
                async_a_copy=async_a_copy, use_tile_resource=use_tile_resource, indirect_input=False,
                evec=G1_EPI_VEC, swiglu_limit=swiglu_limit, out_cache_modifier=G1_OUT_CACHE, tile_zero=G1_TILE_ZERO,
                act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
                fused_v8=True, epi_lean=G1_EPI_LEAN, row_map=g1_row_map, published_scale_pairs=os_pairs,
                a_async_lds=G1_A_ASYNC, ascale_packed=G1_AS_PACK, a_dtype=a_dtype, pair_k=G1_PAIR_K,
                a_look=G1_A_LOOK, w_early=G1_W_EARLY, ascale_wide=G1_AS_WIDE, fresh=G1_FRESH, under=g1_under,
                khalf=G1_KHALF, decode=DECODE,
                w1_gate_up_separated=w1_gate_up_separated,
            )
            _do_scheduled_tile_c = g1_runners_c[1]
        def _tail_runner(rows, w_cm):
            return build_fused_gemm1(
                x_tensor=x, w_rsrc=w_rsrc,
                sw_rsrc=sw_rsrc, sx_rsrc=sx_rsrc, out_rsrc=out_rsrc, os_rsrc=os_rsrc,
                trb_rsrc=trb_rsrc, tib_rsrc=trb_rsrc, expert_rsrc=expert_rsrc, out_tensor=out,
                a_buf=a_buf, a_scale_lds=g1_as_lds, c_tile=c_tile,
                model_dim=model_dim, inter_dim=inter_dim, sort_block_m=sort_block_m,
                tile_n=tile_n, num_waves=NUM_WAVES, n_per_wave=n_per_wave, wave_id=wave_id,
                m_repeat=M_REPEAT, num_acc_n=NUM_ACC_N, a_k_step_bytes=A_K_STEP_BYTES,
                total_threads=TOTAL_THREADS, k_iters=K_ITERS, a_lds_i32=a_lds_i32,
                n_tiles=N_TILES, experts_per_rank=fz_epr, b_cache_modifier=w_cm,
                swizzle_a=swizzle_a, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor,
                async_a_copy=async_a_copy, use_tile_resource=use_tile_resource, indirect_input=False,
                evec=G1_EPI_VEC, swiglu_limit=swiglu_limit, out_cache_modifier=G1_OUT_CACHE, tile_zero=G1_TILE_ZERO,
                act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
                fused_v8=True, epi_lean=G1_EPI_LEAN, short_rows=rows, row_map=g1_row_map,
                a_async_lds=G1_A_ASYNC, ascale_packed=G1_AS_PACK, a_dtype=a_dtype, pair_k=G1_PAIR_K,
                w_early=G1_W_EARLY, ascale_wide=G1_AS_WIDE, fresh=G1_FRESH, under=g1_under,
                khalf=G1_KHALF,
                w1_gate_up_separated=w1_gate_up_separated,
            )[2]

        _do_mid_tile = None
        if const_expr(G1_MID_ROWS > 0):
            _do_mid_tile = _tail_runner(G1_MID_ROWS, b_cache_modifier)
        _do_tail_tile_c = {}
        if const_expr(G1_TAIL_CW):
            for tc_rows, tc_mode in ((G1_SHORT_ROWS, 11), (G1_MID_ROWS, 12)):
                _do_tail_tile_c[tc_mode] = _tail_runner(tc_rows, 0)

        if const_expr(SH_PLAN > 0):
            sh_plan = fx.Int32(SH_PLAN)
            if const_expr(SH_SKEW):
                assert SH_SKEW[1] <= SH_PLAN
                sh_plan = (gate_choice == fx.Int32(2)).select(fx.Int32(SH_SKEW[1]), sh_plan)
            if (ticket > fx.Int32(dispatch_blocks)) & (ticket <= fx.Int32(dispatch_blocks) + sh_plan):
                _sh_claims(SH_PLAN_UNITS, True)

        if tid == fx.Int32(0):
            local_plan_ready = _disp_ptr(DispatchSlot.PLAN_READY)
            ready_index = payload_parity * fx.Int32(fz_npes) + i32_rank
            comm_ops.wait_i32_until_equals(
                local_plan_ready + fx.Int64(ready_index) * fx.Int64(4), payload_expected)
            comm_ops.fence_agent_acquire()
        fx.barrier()

        num_valid = nv_rsrc[fx.Int32(0)]
        num_m_tiles = ceildiv(num_valid, fx.Int32(sort_block_m))
        total_work = num_m_tiles * fx.Int32(N_TILES)

        def _wait_tile_payload(flat):
            tile_index = flat // fx.Int32(N_TILES)
            expected_tiles = ptr_buf_tensor(addr_tile_expected, fx.Int32)[tile_index]
            comm_ops.wait_i32_until_equals(
                addr_tile_ready + fx.Int64(tile_index) * fx.Int64(4), expected_tiles
            )

        # Control CTAs join the work pool after dispatch.
        consumer_active = fx.Int32(1) == fx.Int32(1)
        work_shard = ticket & fx.Int32(WORK_SHARDS - 1)
        if const_expr(G2_EARLY_XCD):
            xcd_index = fx.block_idx.x >> fx.Int32(3)
            if const_expr(BF16_DECODE):
                # One claim counter per adjacent XCD pair. Its 64 workgroups
                # include both early and late workers on each XCD.
                work_shard = (fx.block_idx.x >> fx.Int32(1)) & fx.Int32(WORK_SHARDS - 1)
            else:
                work_shard = (xcd_index // fx.Int32(G2_EARLY_K)) & fx.Int32(WORK_SHARDS - 1)
        # Thread-0-private LDS word holding the last G1 stripe this CTA finished (-1 = none).
        # Its completion is published at the next claim so no atomic sits in the GEMM1 tail.
        pub_slot = ctl + CTL_PUB
        # The plan's ready-order choice and the launch epoch sit in thread-0-private LDS words next to
        # pub_slot, not in registers that would stay live across the GEMM1 tiles.
        ready_slot_ptr = ctl + CTL_READY_ORDER
        epoch_slot_ptr = ctl + CTL_EPOCH
        # Thread 0 broadcasts the claimed G1 unit, then whether it has work, through two LDS words of
        # their own: one reused word could be rewritten before a slower wave read it, and the tile
        # buffers are written by the first waves to start the tile.
        work_word = ctl + CTL_WORK
        has_work_word = ctl + CTL_HAS_WORK
        # Thread-0-private (g2_early): claim limit << 3 | the head this CTA claims from; at the limit the head
        # becomes the spare one (no limit: total_work).
        early_word = ctl + CTL_EARLY
        if const_expr(G1_TEAM):
            g1_total_runs = ceildiv(num_m_tiles, fx.Int32(G1_TEAM_SIZE)) * fx.Int32(N_TILES)

        def _sched_new():
            return ptr_buf_tensor(_disp_ptr(DispatchSlot.MAX_EXPERT_TILES), fx.Int32)[fx.Int32(1)]

        def _ctl_store_ptr(word, addr):
            v = fx.Uint64(addr)
            fx.ptr_store(fx.Int32(fx.Uint32(v)), ctl + word)
            fx.ptr_store(fx.Int32(fx.Uint32(v >> 32)), ctl + (word + 1))

        def _ctl_ptr(word):
            # Thread 0: a pointer it stored before the GEMM1 loop, in SGPRs.
            lo = fx.rocdl.readfirstlane(T.i32, fx.Uint32(fx.Int32(fx.ptr_load(ctl + word, result_type=T.i32))))
            hi = fx.rocdl.readfirstlane(T.i32, fx.Uint32(fx.Int32(fx.ptr_load(ctl + (word + 1), result_type=T.i32))))
            return fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))

        def _g1_head():
            return _ctl_ptr(CTL_P_HEAD) if G1_CLAIM_BATCH else a_work_head

        if tid == fx.Int32(0):
            fx.ptr_store(fx.Int32(-1), pub_slot)
            if const_expr(G1_UNDER):
                fx.ptr_store(fx.Int32(_AHEAD_NONE), ctl + CTL_AHEAD)
                fx.ptr_store(fx.Int32(_AHEAD_NONE), ctl + CTL_AHEAD_MODE)
            if const_expr(G1_CLAIM_BATCH):
                _ctl_store_ptr(CTL_P_HEAD, a_work_head)
                _ctl_store_ptr(CTL_P_EXPECTED, addr_tile_expected)
                _ctl_store_ptr(CTL_P_READY, addr_tile_ready)
                _ctl_store_ptr(CTL_P_SRCMAP, _disp_ptr(DispatchSlot.SRCMAP))
                _ctl_store_ptr(CTL_P_ORDER, _disp_ptr(DispatchSlot.TILE_ORDER))
            if const_expr(G1_TEAM):
                fx.ptr_store(fx.Int32(0), t_round_ptr)
                fx.ptr_store(fx.Int32(0), t_leave_ptr)
            if const_expr(G1_XCDN):
                fx.ptr_store(fx.Int32(0), ctl + CTL_TEAM_LEAVE)
            if const_expr(G2_EARLY_K > 0):
                if const_expr(G1_TEAM):
                    early_cta = ((xcd_index >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                elif const_expr(G2_EARLY_XCD):
                    early_cta = (xcd_index % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                else:
                    early_cta = ((ticket // fx.Int32(8)) % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                early_p = fx.Int32(G2_EARLY_P)
                if const_expr(SCHED_GATE is not None):
                    fx.ptr_store(_sched_new(), ctl + CTL_SCHED)
                    early_p = (_sched_new() != fx.Int32(0)).select(early_p, fx.Int32(GATE_EARLY_P))
                    if const_expr(BF16_DECODE):
                        skewed = _sched_new() != fx.Int32(0)
                        # With 17 early CTAs per XCD a two-XCD shard has
                        # 64 + 2 * 30 = 124 stripes in three rounds. At 50
                        # tiles the first shard gets 14 tiles (126 stripes).
                        # Keep more CTAs on GEMM1 around this boundary.
                        light = (~skewed) & (num_m_tiles < fx.Int32(50))
                        dense = (~skewed) & (num_m_tiles >= fx.Int32(50)) & (num_m_tiles <= fx.Int32(56))
                        hot = skewed & (num_m_tiles >= fx.Int32(fz_epr))
                        early_cta = early_cta | (light & (xcd_index == fx.Int32(1)))
                        early_cta = early_cta & (~dense | (xcd_index < fx.Int32(24)))
                        early_cta = early_cta & (~hot | (xcd_index < fx.Int32(26)))
                        early_p = dense.select(fx.Int32(1), early_p)
                        early_p = hot.select(fx.Int32(0), early_p)
                        # A rank with few tokens and about one tile an expert: early_p_base. Its GEMM1 is short, and
                        # an early switch only delays the rows its peers wait for.
                        small = (~skewed) & (num_m_tiles <= fx.Int32(fz_epr + 1)) & (
                            i32_cur_tok <= fx.Int32(BF16_BASE_TOKENS))
                        early_p = (skewed | dense | small).select(early_p, fx.Int32(0))
                        early_p = small.select(fx.Int32(GATE_EARLY_P), early_p)
                if const_expr(G2_EARLY_P_MID):
                    early_p = (i32_cur_tok <= fx.Int32(G2_EARLY_MID_TOK)).select(fx.Int32(G2_EARLY_P_MID), early_p)
                early_thr = early_cta.select(total_work * early_p // fx.Int32(16), total_work)
                if const_expr(G1_XCDN):
                    x_tasks = (num_m_tiles // fx.Int32(XCDN_GROUP)) * fx.Int32(XCDN_TASKS)
                    if const_expr(SCHED_GATE is not None):
                        fx.ptr_store((_sched_new() != fx.Int32(0)).select(
                            early_cta.select(x_tasks * early_p // fx.Int32(16), x_tasks),
                            (early_thr << fx.Int32(3)) | work_shard), early_word)
                    else:
                        fx.ptr_store(early_cta.select(x_tasks * early_p // fx.Int32(16), x_tasks), early_word)
                elif const_expr(G1_TEAM):
                    fx.ptr_store(early_cta.select(g1_total_runs * early_p // fx.Int32(16), g1_total_runs), early_word)
                else:
                    fx.ptr_store((early_thr << fx.Int32(3)) | work_shard, early_word)
            if const_expr(G1_ORD_CLAIM):
                comm_ops.fence_system_acquire()
            ready_order = ptr_buf_tensor(_disp_ptr(DispatchSlot.READY_TILE_TAIL), fx.Int32)[fx.Int32(1)]
            fx.ptr_store(ready_order, ready_slot_ptr)
            fx.ptr_store(
                (payload_expected // fx.Int32(fz_npes)) * fx.Int32(2) - payload_parity,
                epoch_slot_ptr,
            )
        def _claim_xcd_n():
            # Decode gives each head 32 CTAs, 16 of which stay through the last full group.
            # They can go straight to the shared partial group instead of probing seven more heads.
            x_own = (fx.block_idx.x if DECODE else fx.Int32(comm_ops.hw_xcc_id())) & fx.Int32(7)
            x_full = (num_m_tiles // fx.Int32(XCDN_GROUP)) * fx.Int32(XCDN_TASKS)
            x_head = _g1_head()
            work = fx.Int32(-1)
            if fx.Int32(fx.ptr_load(ctl + CTL_TEAM_LEAVE, result_type=T.i32)) == fx.Int32(0):
                for x_i in range_constexpr(1 if DECODE else 8):
                    if work < fx.Int32(0):
                        x_y = (x_own + fx.Int32(x_i)) & fx.Int32(7)
                        x_t = fx.Int32(comm_ops.atomic_add_agent(
                            x_head + fx.Int64(x_y) * fx.Int64(64), fx.Int32(1)))
                        if x_t < x_full:
                            x_q = x_t // fx.Int32(XCDN_TASKS)
                            x_r = x_t - x_q * fx.Int32(XCDN_TASKS)
                            if const_expr(DECODE and not DECODE_SHORT):
                                # Split the 16x9 rectangle into three 16x3 column bands. Each XCD
                                # claims 18 consecutive units, reusing both A rows and W1 stripes.
                                idx = x_y * fx.Int32(XCDN_TASKS) + x_r
                                row = idx // fx.Int32(3)
                                x_m = x_q * fx.Int32(XCDN_GROUP) + row % fx.Int32(XCDN_GROUP)
                                x_n = (row // fx.Int32(XCDN_GROUP)) * fx.Int32(3) + idx % fx.Int32(3)
                            elif const_expr(G1_XCDN2):
                                # n-tile x_y for the group's 16 m-tiles, then n-tile 8 + x_y / 2 for its half of them.
                                x_m = x_q * fx.Int32(XCDN_GROUP) + (x_r < fx.Int32(XCDN_GROUP)).select(
                                    x_r, (x_y & fx.Int32(1)) * fx.Int32(XCDN_GROUP // 2) + x_r - fx.Int32(XCDN_GROUP))
                                x_n = (x_r < fx.Int32(XCDN_GROUP)).select(x_y, fx.Int32(8) + (x_y >> fx.Int32(1)))
                            else:
                                x_m = x_q * fx.Int32(8) + (x_r < fx.Int32(8)).select(x_r, x_y)
                                x_n = (x_r < fx.Int32(8)).select(x_y, x_r)
                            work = x_m * fx.Int32(N_TILES) + x_n
                            if const_expr(x_i == 0):  # noqa: SIM102
                                if x_t >= fx.Int32(fx.ptr_load(early_word, result_type=T.i32)):
                                    fx.ptr_store(fx.Int32(1), ctl + CTL_TEAM_LEAVE)
                if work < fx.Int32(0):
                    x_tt = fx.Int32(comm_ops.atomic_add_agent(x_head + fx.Int64(4), fx.Int32(1)))
                    x_w = (num_m_tiles // fx.Int32(XCDN_GROUP)) * fx.Int32(XCDN_GROUP * N_TILES) + x_tt
                    if x_w < total_work:
                        work = x_w
            return work

        def _claim_base():
            work = fx.Int32(0)
            if fx.Int32(fx.ptr_load(ready_slot_ptr, result_type=T.i32)) == fx.Int32(0):
                if const_expr(G2_EARLY_K > 0):
                    # Past its limit the CTA claims from the spare head the owner set past any work, so its
                    # next claim finds no GEMM1 work and it moves on to GEMM2.
                    early_shard = fx.ptr_load(early_word) & fx.Int32(7)
                    local_work = fx.Int32(
                        comm_ops.atomic_add_agent(
                            a_work_head + fx.Int64(early_shard) * fx.Int64(64),
                            fx.Int32(1),
                        )
                    )
                    if const_expr(BF16_DECODE):
                        # Keep the nine W1 stripes of two neighboring m-tiles
                        # on the same pair so they can reuse their input rows.
                        chunk = fx.Int32(2 * N_TILES)
                        group = local_work // chunk
                        work = (group * fx.Int32(WORK_SHARDS) + early_shard) * chunk + (local_work - group * chunk)
                    else:
                        work = early_shard + local_work * fx.Int32(WORK_SHARDS)
                    if work >= fx.ptr_load(early_word) >> fx.Int32(3):
                        fx.ptr_store(fx.Int32(G2_EARLY_SHARD), early_word)
                else:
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
            return work

        def _g1_decode_mode(work, mode, wait):
            # The class is ready at plan publication. The srcmap and weights
            # are still gated by every header, including a folded tail's.
            if mode != fx.Int32(0):
                ready = _ctl_ptr(CTL_P_READY)
                expected = ptr_buf_tensor(_ctl_ptr(CTL_P_EXPECTED), fx.Int32)
                m = work // fx.Int32(N_TILES)
                nxt = (m + fx.Int32(1) < num_m_tiles).select(m + fx.Int32(1), m)
                addr = ready + fx.Int64(m) * fx.Int64(4)
                addr_next = ready + fx.Int64(nxt) * fx.Int64(4)
                desc = expected[m]
                n = desc & fx.Int32(65535)
                n_next = expected[nxt] & fx.Int32(65535)
                seen = fx.Int32(comm_ops.load_i32_acquire(addr))
                seen_next = fx.Int32(comm_ops.load_i32_acquire(addr_next))
                mode = (desc >> fx.Int32(16)) & fx.Int32(15)
                fold = mode == fx.Int32(3)
                if const_expr(wait):
                    comm_ops.spin_from_until_eq_i32(addr, n, seen)
                    if fold:
                        comm_ops.spin_from_until_eq_i32(addr_next, n_next, seen_next)
                    comm_ops.fence_system_acquire()
                else:
                    comm_ops.fence_system_acquire()
                    mode = ((seen == n) & (~fold | (seen_next == n_next))).select(mode, fx.Int32(_AHEAD_NONE))
            return mode

        def _g1_mode_batched(work, g1_mode, wait=True):
            if const_expr(BF16_DECODE):
                return _g1_decode_mode(work, g1_mode, wait)
            # Thread 0 (claim_batch): the kind of the claimed tile, with its reads in two batches. Not ``wait``
            # (claim_under 2): _AHEAD_NONE if a counter the kind depends on is not there yet.
            if g1_mode != fx.Int32(0):
                n_rows = fx.Int32(fz_npes * fz_mtpr)
                p_rdy = _ctl_ptr(CTL_P_READY)
                exp_rsrc = ptr_buf_tensor(_ctl_ptr(CTL_P_EXPECTED), fx.Int32)
                f_m = work // fx.Int32(N_TILES)
                f_next = f_m + fx.Int32(1)
                f_has_next = f_next < num_m_tiles
                f_nx = f_has_next.select(f_next, f_m)
                f_has_prev = f_m > fx.Int32(0)
                a_rdy_m = p_rdy + fx.Int64(f_m) * fx.Int64(4)
                a_rdy_n = p_rdy + fx.Int64(f_nx) * fx.Int64(4)
                # Batch 1: the plan wrote the row bases, experts and expected counts before any GEMM1 claim.
                exp_m = exp_rsrc[f_m]
                exp_n = exp_rsrc[f_nx]
                rdy_m = fx.Int32(comm_ops.load_i32_acquire(a_rdy_m))
                rdy_n = fx.Int32(comm_ops.load_i32_acquire(a_rdy_n))
                f_trb = trb_rsrc[f_m]
                f_e = expert_rsrc[f_m]
                f_next_e = expert_rsrc[f_nx]
                f_prev_e = expert_rsrc[f_has_prev.select(f_m - fx.Int32(1), f_m)]
                if const_expr(wait):
                    comm_ops.spin_from_until_eq_i32(a_rdy_m, exp_m, rdy_m)
                comm_ops.fence_system_acquire()
                # Batch 2: the srcmap words. The tail's word is final only once its payload landed: the read is
                # good if the tail's counter was already there in batch 1 (before the acquire), else it is redone.
                src_rsrc = ptr_buf_tensor(_ctl_ptr(CTL_P_SRCMAP), fx.Int32)
                same_next = f_has_next & (f_next_e == f_e)
                f_src = src_rsrc[f_trb + fx.Int32(G1_SHORT_ROWS)]
                f_tsrc = src_rsrc[f_trb + same_next.select(fx.Int32(sort_block_m + G1_FOLD), fx.Int32(G1_SHORT_ROWS))]
                if const_expr(G1_MID_ROWS > 0):
                    f_msrc = src_rsrc[f_trb + fx.Int32(G1_MID_ROWS)]
                if const_expr(G1_FOLD < G1_SHORT_ROWS):
                    f_fsrc = src_rsrc[f_trb + fx.Int32(G1_FOLD)]
                if const_expr(G1_TRIM):
                    f_groups = fx.Int32(G1_TRIM[0])
                    for f_g in range_constexpr(G1_TRIM[0], sort_block_m // 16):
                        f_gsrc = src_rsrc[f_trb + fx.Int32(16 * f_g)]
                        f_groups = f_groups + ((f_gsrc & fx.Int32(0xFFFFFF)) < n_rows).select(fx.Int32(1), fx.Int32(0))
                if (f_src & fx.Int32(0xFFFFFF)) < n_rows:
                    if same_next:
                        if const_expr(wait):  # noqa: SIM102
                            if rdy_n != exp_n:
                                comm_ops.wait_i32_until_equals(a_rdy_n, exp_n)
                                comm_ops.fence_system_acquire()
                                f_tsrc = src_rsrc[f_trb + fx.Int32(sort_block_m + G1_FOLD)]
                        if (f_tsrc & fx.Int32(0xFFFFFF)) >= n_rows:
                            g1_mode = fx.Int32(3)
                    if const_expr(_do_scheduled_tile_c is not None):
                        c_full = g1_mode == fx.Int32(1)
                        if const_expr(SCHED_GATE is not None):
                            c_full = c_full & (
                                fx.Int32(fx.ptr_load(ctl + CTL_SCHED, result_type=T.i32)) != fx.Int32(0))
                        if c_full & (same_next | (f_has_prev & (f_prev_e == f_e))):
                            g1_mode = fx.Int32(6)
                    if const_expr(G1_MID_ROWS > 0):  # noqa: SIM102
                        if (~same_next) & ((f_msrc & fx.Int32(0xFFFFFF)) >= n_rows):
                            g1_mode = fx.Int32(5)
                            if const_expr(G1_TAIL_CW):
                                g1_mode = (f_has_prev & (f_prev_e == f_e)).select(fx.Int32(12), g1_mode)
                    if const_expr(G1_TRIM):  # noqa: SIM102
                        if (g1_mode == fx.Int32(1)) & (f_groups < fx.Int32(sort_block_m // 16)):
                            g1_mode = f_groups + fx.Int32(2)
                else:
                    f_short = fx.Int32(2)
                    if const_expr(G1_TAIL_CW):
                        f_short = (f_has_prev & (f_prev_e == f_e)).select(fx.Int32(11), f_short)
                    if const_expr(G1_FOLD < G1_SHORT_ROWS):
                        f_has_prev = f_has_prev & ((f_fsrc & fx.Int32(0xFFFFFF)) >= n_rows)
                    g1_mode = (f_has_prev & (f_prev_e == f_e)).select(fx.Int32(4), f_short)
                    if const_expr(DECODE):
                        # A tail already folded by the preceding unit must stay mode 4.
                        tiny = (g1_mode == fx.Int32(2)) & ((f_fsrc & fx.Int32(0xFFFFFF)) >= n_rows)
                        g1_mode = tiny.select(fx.Int32(10), g1_mode)
                if const_expr(not wait):
                    g1_mode = ((rdy_m == exp_m) & ((~same_next) | (rdy_n == exp_n))).select(
                        g1_mode, fx.Int32(_AHEAD_NONE))
            return g1_mode

        def _g1_claim_work():
            # Thread 0: the next unit of this CTA's claim order.
            work = fx.Int32(0)
            if const_expr(G1_XCDN and SCHED_GATE is not None):
                if fx.Int32(fx.ptr_load(ctl + CTL_SCHED, result_type=T.i32)) != fx.Int32(0):
                    work = _claim_xcd_n()
                else:
                    work = _claim_base()
            elif const_expr(G1_XCDN):
                work = _claim_xcd_n()
            elif const_expr(G1_TEAM):
                t_g = fx.Int32(fx.ptr_load(t_round_ptr, result_type=T.i32))
                t_prev = fx.Int32(comm_ops.atomic_add_agent(t_arr, fx.Int32(1)))
                t_word = fx.Int32(0)
                if t_prev == t_g * fx.Int32(G1_TEAM_SIZE):
                    t_run = fx.Int32(-1)
                    t_last = fx.Int32(0)
                    if fx.Int32(fx.ptr_load(t_leave_ptr, result_type=T.i32)) == fx.Int32(0):
                        t_claim = fx.Int32(comm_ops.atomic_add_agent(a_work_head, fx.Int32(1)))
                        if t_claim < g1_total_runs:
                            t_run = t_claim
                        if t_claim >= fx.Int32(fx.ptr_load(early_word, result_type=T.i32)):
                            t_last = fx.Int32(1)
                    t_word = ((t_g + fx.Int32(1)) << fx.Int32(16)) | (t_last << fx.Int32(15)) | (t_run + fx.Int32(1))
                    t_old = fx.Int32(comm_ops.atomic_add_agent(t_pub, fx.Int32(0)))
                    comm_ops.atomic_add_agent(t_pub, t_word - t_old)
                else:
                    t_word = _team_spin_ge(t_pub, (t_g + fx.Int32(1)) << fx.Int32(16))
                t_run = (t_word & fx.Int32(0x7FFF)) - fx.Int32(1)
                fx.ptr_store((t_word >> fx.Int32(15)) & fx.Int32(1), t_leave_ptr)
                fx.ptr_store(t_g + fx.Int32(1), t_round_ptr)
                work = fx.Int32(-1)
                if t_run >= fx.Int32(0):
                    t_grp = t_run // fx.Int32(N_TILES)
                    t_m = t_grp * fx.Int32(G1_TEAM_SIZE) + t_member
                    work = (t_m < num_m_tiles).select(
                        t_m * fx.Int32(N_TILES) + (t_run - t_grp * fx.Int32(N_TILES)), fx.Int32(-2))
            else:
                work = _claim_base()
            if const_expr(G1_ORD_CLAIM):
                o_has = work >= fx.Int32(0)
                if const_expr(SCHED_GATE is not None):
                    o_has = o_has & (work < total_work)
                if o_has:
                    o_m = work // fx.Int32(N_TILES)
                    if const_expr(G1_CLAIM_BATCH):
                        o_tile = ptr_buf_tensor(_ctl_ptr(CTL_P_ORDER), fx.Int32)[o_m]
                    else:
                        o_tile = load_at(AddrBuffer(_disp_ptr(DispatchSlot.TILE_ORDER)), o_m, fx.Int32, 1)
                    work = work + (o_tile - o_m) * fx.Int32(N_TILES)
            return work

        def _g1_under_claim():
            # claim_under, thread 0, before a tile's last K-step barrier. Not with the plan's ready order (its
            # claim waits for a tile).
            if tid == fx.Int32(0):
                uc_go = fx.Int32(fx.ptr_load(ready_slot_ptr, result_type=T.i32)) == fx.Int32(0)
                if const_expr(G1_XCDN and SCHED_GATE is not None):
                    uc_go = uc_go | (fx.Int32(fx.ptr_load(ctl + CTL_SCHED, result_type=T.i32)) != fx.Int32(0))
                elif const_expr(G1_XCDN):
                    uc_go = fx.Int32(0) == fx.Int32(0)
                if uc_go:
                    fx.ptr_store(_g1_claim_work(), ctl + CTL_AHEAD)

        def _g1_under_mode():
            # claim_under 2, thread 0, before the epilogue's LDS barrier (once a tile).
            if tid == fx.Int32(0):
                um_work = fx.Int32(fx.ptr_load(ctl + CTL_AHEAD, result_type=T.i32))
                um_mode = fx.Int32(fx.ptr_load(ctl + CTL_AHEAD_MODE, result_type=T.i32))
                if (um_work != fx.Int32(_AHEAD_NONE)) & (um_mode == fx.Int32(_AHEAD_NONE)):
                    um_new = ((um_work >= fx.Int32(0)) & (um_work < total_work)).select(fx.Int32(1), fx.Int32(0))
                    fx.ptr_store(_g1_mode_batched(um_work, um_new, wait=False), ctl + CTL_AHEAD_MODE)

        if const_expr(G1_UNDER):
            g1_under[0] = _g1_under_claim
            if const_expr(G1_UNDER > 1):
                g1_under[1] = _g1_under_mode

        while consumer_active:
            if const_expr(G1_CLAIM_PRE):
                # The tile's stores are still in flight: the claim's round trips overlap their drain below.
                assert G1_XCDN and G1_CLAIM_BATCH and G1_FOLD and not G1_TEAM
                if tid == fx.Int32(0):
                    if const_expr(G1_UNDER):
                        # The unit claim_under took during the last tile, else a claim here.
                        pre_work = fx.Int32(fx.ptr_load(ctl + CTL_AHEAD, result_type=T.i32))
                        if pre_work == fx.Int32(_AHEAD_NONE):
                            pre_work = _g1_claim_work()
                        fx.ptr_store(fx.Int32(_AHEAD_NONE), ctl + CTL_AHEAD)
                        fx.ptr_store(pre_work, ctl + CTL_PRE_WORK)
                    else:
                        fx.ptr_store(_g1_claim_work(), ctl + CTL_PRE_WORK)
            # G1 stripe publication: every wave drains its cache-17 stores of the previous stripe,
            # one block barrier, then thread 0 issues ONE system-scope increment for that stripe.
            # Kept at the loop head: a drain/barrier in the GEMM1 tail regresses its codegen.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            if tid == fx.Int32(0):
                done_work = fx.Int32(fx.ptr_load(pub_slot, result_type=T.i32))
                if const_expr(G1_FOLD):
                    # Bit 30: a folded stripe, which also completes the next m-tile's stripe.
                    if done_work >= fx.Int32(0):
                        done_ctr = addr_mtile_ctr + fx.Int64(
                            (done_work & fx.Int32(0x3FFFFFFF)) // fx.Int32(N_TILES)) * fx.Int64(4)
                        done_inc = fx.Int32(1)
                        if const_expr(DECODE):
                            # A bit an n-tile (each is added once a launch).
                            done_inc = fx.Int32(1) << ((done_work & fx.Int32(0x3FFFFFFF)) % fx.Int32(N_TILES))
                        comm_ops.atomic_add_system(done_ctr, done_inc)
                        if done_work >= fx.Int32(1 << 30):
                            comm_ops.atomic_add_system(done_ctr + fx.Int64(4), done_inc)
                else:
                    if done_work >= fx.Int32(0):
                        comm_ops.atomic_add_system(
                            addr_mtile_ctr + fx.Int64(done_work // fx.Int32(N_TILES)) * fx.Int64(4),
                            fx.Int32(1),
                        )
                if const_expr(G1_CLAIM_PRE):
                    # Claimed before the drain; the waves read work_word only after the barriers below.
                    work = fx.Int32(fx.ptr_load(ctl + CTL_PRE_WORK, result_type=T.i32))
                elif const_expr(G1_UNDER):
                    work = fx.Int32(fx.ptr_load(ctl + CTL_AHEAD, result_type=T.i32))
                    if work == fx.Int32(_AHEAD_NONE):
                        work = _g1_claim_work()
                    fx.ptr_store(fx.Int32(_AHEAD_NONE), ctl + CTL_AHEAD)
                else:
                    work = _g1_claim_work()
                fx.ptr_store(work, work_word)
            if const_expr(not G1_CLAIM_BATCH):
                fx.barrier()
            # claim_batch: only thread 0's read is the new unit here; every wave rereads after the kind's barrier.
            work = fx.Int32(fx.ptr_load(work_word, result_type=T.i32))
            if const_expr(G1_FOLD):
                # Thread 0 picks the stripe's tile: 1 full, 2 short (an expert's only tile), 3 full + the
                # following short tail of its expert, 4 nothing (that tail, run by mode 3), 5 mid (an expert's last tile
                # with more than g1_short_rows and at most g1_mid_rows rows), 0 no work.
                if tid == fx.Int32(0):
                    g1_mode = ((work >= fx.Int32(0)) & (work < total_work)).select(fx.Int32(1), fx.Int32(0))
                    if const_expr(G1_UNDER > 1):
                        um_ahead = fx.Int32(fx.ptr_load(ctl + CTL_AHEAD_MODE, result_type=T.i32))
                        if um_ahead != fx.Int32(_AHEAD_NONE):
                            g1_mode = um_ahead
                        else:
                            g1_mode = _g1_mode_batched(work, g1_mode)
                        fx.ptr_store(fx.Int32(_AHEAD_NONE), ctl + CTL_AHEAD_MODE)
                    elif const_expr(G1_CLAIM_BATCH):
                        g1_mode = _g1_mode_batched(work, g1_mode)
                    if const_expr(not G1_CLAIM_BATCH):  # noqa: SIM102
                        if g1_mode != fx.Int32(0):
                            _wait_tile_payload(work)
                            comm_ops.fence_system_acquire()
                            f_m = work // fx.Int32(N_TILES)
                            f_trb = trb_rsrc[f_m]
                            f_e = expert_rsrc[f_m]
                            f_srcmap = AddrBuffer(_disp_ptr(DispatchSlot.SRCMAP))
                            f_src = load_at(f_srcmap, f_trb + fx.Int32(G1_SHORT_ROWS), fx.Int32, 1)
                            if (f_src & fx.Int32(0xFFFFFF)) < fx.Int32(fz_npes * fz_mtpr):
                                f_next = f_m + fx.Int32(1)
                                f_has_next = f_next < num_m_tiles
                                f_next_e = expert_rsrc[f_has_next.select(f_next, f_m)]
                                if f_has_next & (f_next_e == f_e):
                                    # The tail's srcmap rows are final only once its payload landed.
                                    _wait_tile_payload(f_next * fx.Int32(N_TILES))
                                    comm_ops.fence_system_acquire()
                                    f_tsrc = load_at(
                                        f_srcmap, f_trb + fx.Int32(sort_block_m + G1_FOLD), fx.Int32, 1
                                    )
                                    if (f_tsrc & fx.Int32(0xFFFFFF)) >= fx.Int32(fz_npes * fz_mtpr):
                                        g1_mode = fx.Int32(3)
                                if const_expr(_do_scheduled_tile_c is not None):
                                    c_full = g1_mode == fx.Int32(1)
                                    if const_expr(SCHED_GATE is not None):
                                        # Only the claims by XCD and n-tile keep an expert's stripe in one XCD.
                                        c_full = c_full & (
                                            fx.Int32(fx.ptr_load(ctl + CTL_SCHED, result_type=T.i32)) != fx.Int32(0))
                                    if c_full:
                                        c_has_prev = f_m > fx.Int32(0)
                                        c_prev_e = expert_rsrc[c_has_prev.select(f_m - fx.Int32(1), f_m)]
                                        if (f_has_next & (f_next_e == f_e)) | (c_has_prev & (c_prev_e == f_e)):
                                            g1_mode = fx.Int32(6)
                                if const_expr(G1_MID_ROWS > 0):  # noqa: SIM102
                                    # No later tile of its expert: this is the expert's last tile.
                                    if ~(f_has_next & (f_next_e == f_e)):
                                        f_msrc = load_at(f_srcmap, f_trb + fx.Int32(G1_MID_ROWS), fx.Int32, 1)
                                        if (f_msrc & fx.Int32(0xFFFFFF)) >= fx.Int32(fz_npes * fz_mtpr):
                                            g1_mode = fx.Int32(5)
                            else:
                                f_has_prev = f_m > fx.Int32(0)
                                f_prev_e = expert_rsrc[f_has_prev.select(f_m - fx.Int32(1), f_m)]
                                if const_expr(G1_FOLD < G1_SHORT_ROWS):
                                    f_fsrc = load_at(f_srcmap, f_trb + fx.Int32(G1_FOLD), fx.Int32, 1)
                                    f_has_prev = f_has_prev & ((f_fsrc & fx.Int32(0xFFFFFF)) >= fx.Int32(fz_npes * fz_mtpr))
                                g1_mode = (f_has_prev & (f_prev_e == f_e)).select(fx.Int32(4), fx.Int32(2))
                    if const_expr(G1_TEAM):
                        g1_mode = (work == fx.Int32(-2)).select(fx.Int32(4), g1_mode)
                        if g1_mode == fx.Int32(4):
                            _team_start()
                    fx.ptr_store(g1_mode, has_work_word)
                fx.barrier()
                g1_mode = fx.ptr_load(has_work_word)
                if const_expr(G1_CLAIM_BATCH):
                    work = fx.Int32(fx.ptr_load(work_word, result_type=T.i32))
                if g1_mode != fx.Int32(0):
                    # With G1_DEDUP the tile acquires once its rows landed (g1_row_map wait); thread 0 acquired
                    # the tile's srcmap above.
                    if const_expr(not G1_DEDUP):
                        comm_ops.fence_system_acquire()
                    if g1_mode == fx.Int32(1):
                        _do_scheduled_tile(work)
                    if g1_mode == fx.Int32(3):
                        _do_fold_tile(work)
                    if const_expr(_do_scheduled_tile_c is not None):  # noqa: SIM102
                        if g1_mode == fx.Int32(6):
                            _do_scheduled_tile_c(work)
                    if const_expr(G1_TRIM):
                        for g1_tg in G1_TRIM:
                            if g1_mode == fx.Int32(g1_tg + 2):
                                _do_trim_tile[g1_tg](work)
                    if g1_mode == fx.Int32(2):
                        _do_short_tile(work)
                    if const_expr(G1_TAIL_CW):
                        for tc_mode in (11, 12):
                            if g1_mode == fx.Int32(tc_mode):
                                _do_tail_tile_c[tc_mode](work)
                    if const_expr(DECODE):  # noqa: SIM102
                        if g1_mode == fx.Int32(10):
                            _do_tile16(work)
                    if const_expr(G1_MID_ROWS > 0):  # noqa: SIM102
                        if g1_mode == fx.Int32(5):
                            _do_mid_tile(work)
                    if tid == fx.Int32(0):
                        g1_pub = (g1_mode == fx.Int32(3)).select(work | fx.Int32(1 << 30), work)
                        fx.ptr_store((g1_mode == fx.Int32(4)).select(fx.Int32(-1), g1_pub), pub_slot)
                consumer_active = g1_mode != fx.Int32(0)
            else:
                if tid == fx.Int32(0):
                    has_work = (work < total_work).select(fx.Int32(1), fx.Int32(0))
                    if has_work != fx.Int32(0):
                        _wait_tile_payload(work)
                    fx.ptr_store(has_work, has_work_word)
                fx.barrier()
                has_work = fx.ptr_load(has_work_word)
            # Both words are rewritten only after the next loop-head barrier, once every wave read them.
            if const_expr(not G1_FOLD):
                if has_work != fx.Int32(0):
                    comm_ops.fence_system_acquire()
                    if const_expr(G1_SHORT_ROWS > 0):
                        short_trb = trb_rsrc[work // fx.Int32(N_TILES)]
                        short_src = load_at(
                            AddrBuffer(_disp_ptr(DispatchSlot.SRCMAP)), short_trb + fx.Int32(G1_SHORT_ROWS), fx.Int32, 1
                        )
                        if (short_src & fx.Int32(0xFFFFFF)) < fx.Int32(fz_npes * fz_mtpr):
                            _do_scheduled_tile(work)
                        else:
                            _do_short_tile(work)
                    else:
                        _do_scheduled_tile(work)
                    # Record the finished stripe; it is published at the next loop head.
                    if tid == fx.Int32(0):
                        fx.ptr_store(work, pub_slot)
                consumer_active = has_work != fx.Int32(0)

        if const_expr(SH_MID > 0):
            # Between this workgroup's routed GEMM1 and GEMM2 claims (2: not the ones that left GEMM1 early).
            if const_expr(SH_MID == 2 and G2_EARLY_K > 0 and G2_EARLY_XCD):
                if ((fx.block_idx.x >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) != fx.Int32(0):
                    _sh_claims(SH_MID_UNITS, "open" if SH_LOOP else True)
            elif const_expr(SH_MID == 3):
                # 3: as 2, on a rank whose plan kept the base schedule. decode: and whose own routes look even (else
                # every rank waits for a hot one's rows, which these units would hold up), from a fourth shared m-tile.
                assert SCHED_GATE is not None and G2_EARLY_K > 0 and G2_EARLY_XCD
                sh_even = fx.Int32(0) == fx.Int32(0)
                if const_expr(DECODE):
                    sh_even = (gate_choice != fx.Int32(2)) & (sh_tiles > fx.Int32(3))
                if sh_even & (((fx.block_idx.x >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) != fx.Int32(0)) & (fx.Int32(
                        fx.rocdl.readfirstlane(T.i32, fx.Int32(fx.ptr_load(
                            ctl + CTL_SCHED, result_type=T.i32)))) == fx.Int32(0)):
                    _sh_claims(SH_MID_UNITS, "open" if SH_LOOP else True)
            elif const_expr(SH_MID == 4):
                # 4: as 2, on a launch of at most order_tokens_max tokens. The first consumers took every shared
                # GEMM1 unit of such a launch, so this copy holds GEMM2 units only.
                assert isinstance(GATE_ORDER_TOKENS, tuple) and G2_EARLY_K > 0 and G2_EARLY_XCD and not SH_LOOP
                assert not SH_FRONT_GATE and -(-GATE_ORDER_TOKENS[1] // SH_BM) * SH_N1 <= SH_FRONT * SH_FRONT_UNITS
                if (((fx.block_idx.x >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) != fx.Int32(0)) & (
                        i32_cur_tok <= fx.Int32(GATE_ORDER_TOKENS[1])):
                    _sh_claims(SH_MID_UNITS, True, g1_too=False)
            else:
                _sh_claims(SH_MID_UNITS, "open" if SH_LOOP else True)

        # G2 drain: once this CTA finds the G1 queue exhausted it claims GEMM2 units.
        # Each unit is one (m_block, n_block) of the GEMM2 unit emitter and waits only on the
        # completion entry of the GEMM1 m-tile that produced its rows.
        tid_lane = tid % fx.Int32(64)
        tid_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        g2_lds_base = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        g2_num_n_blocks = model_dim // G2_BN
        # Rows of a claimed "m": an m-tile's on a rank that walks m-tiles, else an m-block's.
        g2_m_rows = fx.Int32(G2_BM * G2_CM)
        g2_mix = fx.Int32(G2_CM) == fx.Int32(2)
        if const_expr(G2_U128_GATE):
            g2_mix = fx.Int32(fx.rocdl.readfirstlane(
                T.i32, fx.Int32(fx.ptr_load(ctl + CTL_SCHED, result_type=T.i32)))) != fx.Int32(0)
            g2_m_rows = g2_mix.select(fx.Int32(G2_BM * 2), fx.Int32(G2_BM))
        g2_total = ceildiv(num_valid, g2_m_rows) * fx.Int32(g2_num_n_blocks)
        g2_scratch = fx.recast_iter(fx.Int32, a_scale_lds.ptr)
        g2_scratch_view = fx.make_view(g2_scratch, fx.make_layout(1, 1))
        g2_shard = ticket & fx.Int32(G2_SHARDS - 1)
        g2_head = addr_mtile_ctr + fx.Int64(G2_HEAD_BYTE_OFF) + fx.Int64(g2_shard) * fx.Int64(64)
        g2_total_m = ceildiv(num_valid, g2_m_rows)

        # Chunked claims pay off once the m-blocks of an expert repeat its W2 slab often: many rows on this
        # rank, or one expert with many rows (skewed routing, longer chunks). Otherwise m-major units start
        # GEMM2 earliest.
        g2_chunked = fx.Int32(0)
        g2_chunk_len = fx.Int32(G2_CHUNK)
        if const_expr(G2_CHUNK > 1):
            # Thread-0-private chunk cursor [cur, end) in LDS words 1..2 of the scratch line.
            g2_cur_slot = g2_scratch + 1
            g2_end_slot = g2_scratch + 2
            if tid == fx.Int32(0):
                fx.ptr_store(fx.Int32(0), g2_cur_slot)
                fx.ptr_store(fx.Int32(0), g2_end_slot)
            max_expert_rows = ptr_buf_tensor(_disp_ptr(DispatchSlot.MAX_EXPERT_TILES), fx.Int32)[
                fx.Int32(0)] * fx.Int32(sort_block_m)
            g2_skewed = max_expert_rows >= fx.Int32(G2_CHUNK_MIN_EXPERT_ROWS)
            g2_chunked = ((num_valid >= fx.Int32(G2_CHUNK_MIN_ROWS)) | g2_skewed).select(
                fx.Int32(1), fx.Int32(0)
            )
            g2_chunk_len = g2_skewed.select(fx.Int32(G2_SKEWED_CHUNK), fx.Int32(G2_CHUNK))
        # Thread-0-private claim-ahead words: the claim a unit's publish took for the next unit (has -1: none taken).
        g2_ahead_unit = g2_scratch + 3
        g2_ahead_has = g2_scratch + 4
        g2_pnext = g2_scratch + 5
        g2_pcur = g2_scratch + 6
        if tid == fx.Int32(0):
            fx.ptr_store(fx.Int32(-1), g2_ahead_has)
            fx.ptr_store(fx.Int32(-1), g2_pnext)
            fx.ptr_store(fx.Int32(-1), g2_pcur)

        g2_tile_order = _disp_ptr(DispatchSlot.TILE_ORDER) if G1_ORD_CLAIM else None
        # fast_next: 1 once thread 0 left the next unit's claim word in the scratch line during a unit's close.
        g2_fast_word = g2_scratch + 7

        def _g2_claim():
            # Thread 0: the next unit of this CTA's claim order and whether it exists.
            g2_unit = fx.Int32(0)
            g2_has = fx.Int32(0)
            if const_expr(G2_XCDN):
                g2x_nb = fx.Int32(g2_num_n_blocks)
                g2x_full = (g2_total_m // fx.Int32(8)) * g2x_nb
                g2x_own = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                for g2_i in range_constexpr(8):
                    if g2_has == fx.Int32(0):
                        g2x_y = (g2x_own + fx.Int32(g2_i)) & fx.Int32(7)
                        g2x_t = fx.Int32(comm_ops.atomic_add_agent(
                            addr_mtile_ctr + fx.Int64(G2_HEAD_BYTE_OFF) + fx.Int64(g2x_y) * fx.Int64(64),
                            fx.Int32(1)))
                        if g2x_t < g2x_full:
                            g2x_q = g2x_t // g2x_nb
                            g2x_r = g2x_t - g2x_q * g2x_nb
                            g2x_m = g2x_q * fx.Int32(8) + (g2x_r < fx.Int32(8)).select(g2x_r, g2x_y)
                            g2_unit = g2x_m * g2x_nb + (g2x_r < fx.Int32(8)).select(g2x_y, g2x_r)
                            g2_has = fx.Int32(1)
                if g2_has == fx.Int32(0):
                    g2x_tt = fx.Int32(comm_ops.atomic_add_agent(
                        addr_mtile_ctr + fx.Int64(G2_HEAD_BYTE_OFF + 4), fx.Int32(1)))
                    g2x_u = (g2_total_m // fx.Int32(8)) * fx.Int32(8) * g2x_nb + g2x_tt
                    if g2x_u < g2_total:
                        g2_unit = g2x_u
                        g2_has = fx.Int32(1)
            elif const_expr(G2_XCD_CHUNK > 0):
                # With a shared suffix, every prefix head must have claimants even without stealing.
                # Block b maps to XCD b % 8 on the measured grid and guarantees 32 CTAs per head.
                g2_xcd = (fx.block_idx.x if DECODE else fx.Int32(comm_ops.hw_xcc_id())) & fx.Int32(7)
                for g2_i in range_constexpr(1 if DECODE else 8):
                    if g2_has == fx.Int32(0):
                        g2_sh = (g2_xcd + fx.Int32(g2_i)) & fx.Int32(7)
                        g2_j = fx.Int32(comm_ops.atomic_add_agent(
                            addr_mtile_ctr + fx.Int64(G2_HEAD_BYTE_OFF) + fx.Int64(g2_sh) * fx.Int64(64),
                            fx.Int32(1)))
                        g2_q = g2_j // fx.Int32(G2_XCD_CHUNK)
                        g2_u = (g2_q * fx.Int32(8) + g2_sh) * fx.Int32(G2_XCD_CHUNK) + (
                            g2_j - g2_q * fx.Int32(G2_XCD_CHUNK))
                        if const_expr(DECODE):
                            # Each shard enumerates an increasing subsequence. Past the cut only
                            # the common counter (word 1 of head 0) allocates work, including a
                            # partial last chunk. No CTA has to probe seven spent heads to finish.
                            cut = (g2_total > fx.Int32(launch_grid_x)).select(
                                g2_total - fx.Int32(launch_grid_x), fx.Int32(0))
                            if g2_u >= cut:
                                g2_u = cut + fx.Int32(comm_ops.atomic_add_agent(
                                    addr_mtile_ctr + fx.Int64(G2_HEAD_BYTE_OFF + 4), fx.Int32(1)))
                        if g2_u < g2_total:
                            g2_unit = g2_u
                            g2_has = fx.Int32(1)
            else:
                if g2_chunked != fx.Int32(0):
                    # Continue the claimed chunk; claim the next contiguous chunk only when it is spent.
                    g2_cur0 = fx.ptr_load(g2_cur_slot)
                    g2_end0 = fx.ptr_load(g2_end_slot)
                    if g2_cur0 >= g2_end0:
                        g2_local = fx.Int32(comm_ops.atomic_add_agent(g2_head, fx.Int32(1)))
                        g2_cbase = (g2_shard + g2_local * fx.Int32(G2_SHARDS)) * g2_chunk_len
                        g2_cend = g2_cbase + g2_chunk_len
                        # The last chunk is clamped to the dependent extent.
                        g2_cend = (g2_cend < g2_total).select(g2_cend, g2_total)
                        fx.ptr_store(g2_cbase, g2_cur_slot)
                        fx.ptr_store(g2_cend, g2_end_slot)
                    g2_unit = fx.ptr_load(g2_cur_slot)
                    g2_uend = fx.ptr_load(g2_end_slot)
                    g2_has = (g2_unit < g2_uend).select(fx.Int32(1), fx.Int32(0))
                    fx.ptr_store(g2_unit + fx.Int32(1), g2_cur_slot)
                else:
                    g2_local = fx.Int32(comm_ops.atomic_add_agent(g2_head, fx.Int32(1)))
                    g2_unit = g2_shard + g2_local * fx.Int32(G2_SHARDS)
                    g2_has = (g2_unit < g2_total).select(fx.Int32(1), fx.Int32(0))
            return g2_unit, g2_has

        def _g2_claim_ahead():
            if tid == fx.Int32(0):
                g2_next = _g2_claim()
                fx.ptr_store(g2_next[0], g2_ahead_unit)
                fx.ptr_store(g2_next[1], g2_ahead_has)

        def _g2_ahead_issue():
            if tid == fx.Int32(0):
                g2_next = _g2_claim()
                fx.ptr_store(g2_next[0], g2_ahead_unit)
                fx.ptr_store(g2_next[1], g2_ahead_has)
                g2_desc = fx.Int32(-1)
                if const_expr(not G2_A_AHEAD_CLAIM_ONLY) and g2_next[1] != fx.Int32(0):
                    g2_am = _g2_group_decode(g2_next[0], g2_total_m, g2_tile_order)[0]
                    g2_acls = _g2_class_load(g2_am)
                    if (g2_acls & fx.Int32(1)) == fx.Int32(0):
                        g2_actr = fx.Int32(comm_ops.load_i32_acquire(
                            addr_mtile_ctr + fx.Int64(g2_am * fx.Int32(G2_BM) // fx.Int32(G2_SBM)) * fx.Int64(4)))
                        if g2_actr > fx.Int32(N_TILES - 1):
                            g2_desc = g2_am | ((g2_acls & fx.Int32(2)) << fx.Int32(29))
                fx.ptr_store(g2_desc, g2_pnext)

        def _g2_ahead_desc():
            return fx.ptr_load(g2_pnext)

        def _g2_pre_claim_ahead():
            # Thread 0 (g2_u128_pre), at a unit's close: the next claim, and the m-tile whose first loads the close
            # issues (-1: none, skipped, or its GEMM1 not complete yet), with its n-block, raw expert id and first
            # srcmap row in the route rows' flag words 1..3.
            if tid == fx.Int32(0):
                g2_next = _g2_claim()
                fx.ptr_store(g2_next[0], g2_ahead_unit)
                fx.ptr_store(g2_next[1], g2_ahead_has)
                g2_desc = fx.Int32(-1)
                if g2_next[1] != fx.Int32(0):
                    g2_amn = _g2_group_decode(g2_next[0], g2_total_m, g2_tile_order)
                    g2_am = g2_amn[0]
                    g2_acls = _g2_class_load(g2_am)
                    if (g2_acls & fx.Int32(1)) == fx.Int32(0):
                        g2_ae = ptr_buf_tensor(g2_eids, fx.Int32)[g2_am]
                        g2_arow = ptr_buf_tensor(g2_trb, fx.Int32)[g2_am]
                        g2_actr = fx.Int32(comm_ops.load_i32_acquire(addr_mtile_ctr + fx.Int64(g2_am) * fx.Int64(4)))
                        if g2_actr > fx.Int32(N_TILES - 1):
                            comm_ops.fence_agent_acquire()
                            g2_desc = g2_am
                            g2_pf_flag = ScatterMeta(g2_lds_base, _g2c["lds_packed_off"], _g2c["lds_weight_off"],
                                _g2c["lds_peer_off"], _g2c["lds_flag_off"]).flag
                            fx.ptr_store(g2_amn[1], g2_pf_flag + 1)
                            fx.ptr_store(g2_ae, g2_pf_flag + 2)
                            fx.ptr_store(g2_arow, g2_pf_flag + 3)
                fx.ptr_store(g2_desc, g2_pnext)

        def _g2_ahead_acquire():
            if tid == fx.Int32(0):  # noqa: SIM102
                if fx.Int32(fx.ptr_load(g2_pnext, result_type=T.i32)) >= fx.Int32(0):
                    comm_ops.fence_agent_acquire()

        def _g2_next_prep():
            # Thread 0, after a unit's close RMW: the claim its publish took ahead becomes the next unit's word
            # when that unit needs no wait (its GEMM1 m-tile is complete, or it is skipped / the end).
            n_unit = fx.ptr_load(g2_ahead_unit)
            n_has = fx.ptr_load(g2_ahead_has)
            n_m = _g2_group_decode(n_unit, g2_total_m, g2_tile_order)[0]
            n_cls = fx.Int32(0)
            if n_has != fx.Int32(0):
                n_cls = _g2_class_load(n_m)
                if (n_cls & fx.Int32(1)) != fx.Int32(0):
                    n_has = fx.Int32(2)
            n_go = n_has == fx.Int32(1)
            n_bits = ((n_cls & fx.Int32(2)) << fx.Int32(29)) | ((n_cls & fx.Int32(4)) << fx.Int32(27))
            n_word = n_go.select(n_unit | n_bits, (n_has == fx.Int32(2)).select(fx.Int32(-2), fx.Int32(-1)))
            n_ok = fx.Int32(1)
            if n_go:
                n_ctr = fx.Int32(comm_ops.load_i32_acquire(
                    addr_mtile_ctr + fx.Int64(n_m * fx.Int32(G2_BM * G2_CM) // fx.Int32(G2_SBM)) * fx.Int64(4)))
                if n_ctr > fx.Int32(N_TILES - 1):
                    comm_ops.fence_agent_acquire()
                else:
                    n_ok = fx.Int32(0)
            if n_ok != fx.Int32(0):
                fx.ptr_store(Vec.from_elements([n_word], fx.Int32), g2_scratch)
                fx.ptr_store(fx.Int32(-1), g2_ahead_has)
            fx.ptr_store(n_ok, g2_fast_word)

        if const_expr(G2_SKIP_PAD):
            # Each m-block's claim outcome depends on plan-final srcmap rows only (row 0 and row G2_FOLD of every real
            # m-block are marked real): one pass over the m-blocks here leaves each claim an LDS byte, bit 0 skipped,
            # bit 1 folding its expert's tail, bit 2 its expert's only m-block. The loop head's barrier orders it.
            g2_class = fx.recast_iter(fx.Int8, a_scale_lds.ptr) + G2_CLASS_BYTE

            def _g2_class_slot(c_m):
                # G2_CLASS_BITS: tile c_m's byte and bit.
                c_round = c_m // fx.Int32(TOTAL_THREADS)
                c_byte = (c_round // fx.Int32(8)) * fx.Int32(TOTAL_THREADS) + c_m % fx.Int32(TOTAL_THREADS)
                return c_byte, c_round & fx.Int32(7)

            def _g2_class_load(c_m):
                if const_expr(G2_CLASS_BITS):
                    c_byte, c_bit = _g2_class_slot(c_m)
                    return (fx.ptr_load(g2_class + c_byte).to(fx.Int32) >> c_bit) & fx.Int32(1)
                return fx.ptr_load(g2_class + c_m).to(fx.Int32)

            g2_sm = AddrBuffer(_disp_ptr(DispatchSlot.SRCMAP))

            def _g2_class_mix(g2_cm, pc_cls, pc_pad_row):
                # g2_cm is an m-tile. Bit 3: its second m-block holds more than G2_FOLD rows (a 128-row unit);
                # bit 1: at most G2_FOLD rows (folded by the first m-block's unit); neither: none. Bit 2: the
                # m-tile is its expert's only one and not a 128-row unit. An m-tile GEMM1 folded into the
                # previous one (at most G2_FOLD rows) runs its first m-block by itself.
                if pc_cls == fx.Int32(0):
                    pc_h = load_at(g2_sm, pc_pad_row + fx.Int32(G2_BM), fx.Int32, 1)
                    if (pc_h & fx.Int32(0xFFFFFF)) < fx.Int32(fz_npes * fz_mtpr):
                        pc_hf = load_at(g2_sm, pc_pad_row + fx.Int32(G2_BM + G2_FOLD), fx.Int32, 1)
                        pc_cls = ((pc_hf & fx.Int32(0xFFFFFF)) < fx.Int32(fz_npes * fz_mtpr)).select(
                            fx.Int32(8), fx.Int32(2))
                    if const_expr(G2_NT_SINGLE):
                        pc_prev = (g2_cm > fx.Int32(0)).select(g2_cm - fx.Int32(1), g2_cm)
                        # Not a 128-row unit: the m-tile is its expert's last, so its only one if also the first.
                        pc_only = (g2_cm == fx.Int32(0)) | (expert_rsrc[g2_cm] != expert_rsrc[pc_prev])
                        if pc_only & (pc_cls != fx.Int32(8)):
                            pc_cls = pc_cls | fx.Int32(4)
                return pc_cls

            def _g2_class_fold(g2_cm, pc_cls):
                if pc_cls == fx.Int32(0):
                    # m-block m is a tail iff its row G2_FOLD is padding and it follows an m-block of its expert
                    # (the second half of its m-tile, or the first half of an m-tile GEMM1 folded).
                    if _g2_is_tail(g2_sm, trb_rsrc, expert_rsrc, g2_cm):
                        pc_cls = fx.Int32(1)
                    else:
                        pc_next = g2_cm + fx.Int32(1)
                        pc_shared = fx.Int32(0)
                        if pc_next < g2_total_m:
                            pc_row0 = load_at(g2_sm, trb_rsrc[pc_next // fx.Int32(2)]
                                + (pc_next & fx.Int32(1)) * fx.Int32(G2_BM), fx.Int32, 1)
                            if (pc_row0 & fx.Int32(0xFFFFFF)) < fx.Int32(fz_npes * fz_mtpr):
                                if _g2_is_tail(g2_sm, trb_rsrc, expert_rsrc, pc_next):
                                    pc_cls = fx.Int32(2)
                                else:
                                    pc_shared = fx.Int32(1)
                        if const_expr(G2_NT_SINGLE):
                            # The expert's only m-block: the first of its m-tile, after another expert's
                            # m-tile, and followed by padding or its folded tail.
                            pc_t = g2_cm // fx.Int32(2)
                            pc_prev = (pc_t > fx.Int32(0)).select(pc_t - fx.Int32(1), pc_t)
                            pc_first = ((g2_cm & fx.Int32(1)) == fx.Int32(0)) & (
                                (pc_t == fx.Int32(0))
                                | (expert_rsrc[pc_t]
                                   != expert_rsrc[pc_prev]))
                            if pc_first & (pc_shared == fx.Int32(0)):
                                pc_cls = pc_cls | fx.Int32(4)
                return pc_cls

            for g2_cm in range(tid, g2_total_m, fx.Int32(TOTAL_THREADS)):
                if const_expr(BF16_DECODE):
                    # One load of the same descriptor as GEMM1, with no header probes.
                    tile = g2_mix.select(g2_cm, g2_cm >> fx.Int32(1))
                    half = g2_mix.select(fx.Int32(0), g2_cm & fx.Int32(1))
                    desc = ptr_buf_tensor(addr_tile_expected, fx.Int32)[tile]
                    pc_cls = (desc >> (fx.Int32(20) + half * fx.Int32(5))) & fx.Int32(31)
                else:
                    pc_pad_tile = g2_cm * g2_m_rows // fx.Int32(G2_SBM)
                    pc_pad_row = trb_rsrc[pc_pad_tile] + (g2_cm * g2_m_rows - pc_pad_tile * fx.Int32(G2_SBM))
                    pc_pad_src = load_at(g2_sm, pc_pad_row, fx.Int32, 1)
                    pc_cls = ((pc_pad_src & fx.Int32(0xFFFFFF)) >= fx.Int32(fz_npes * fz_mtpr)).select(fx.Int32(1), fx.Int32(0))
                    if const_expr(G2_U128_GATE):
                        if g2_mix:
                            pc_cls = _g2_class_mix(g2_cm, pc_cls, pc_pad_row)
                        else:
                            pc_cls = _g2_class_fold(g2_cm, pc_cls)
                    elif const_expr(G2_U128_MIX):
                        pc_cls = _g2_class_mix(g2_cm, pc_cls, pc_pad_row)
                    elif const_expr(G2_FOLD):
                        pc_cls = _g2_class_fold(g2_cm, pc_cls)
                    if const_expr(DECODE):
                        # The plan marks row 16 even when its header has not arrived. Never
                        # shorten a skipped, folding or 128-row unit (bits 0, 1 and 3).
                        row16 = load_at(g2_sm, pc_pad_row + fx.Int32(16), fx.Int32, 1)
                        tiny = ((pc_cls & fx.Int32(11)) == fx.Int32(0)) & (
                            (row16 & fx.Int32(0xFFFFFF)) >= fx.Int32(fz_npes * fz_mtpr))
                        pc_cls = tiny.select(fx.Int32(16), pc_cls)
                if const_expr(G2_CLASS_BITS):
                    pc_byte, pc_bit = _g2_class_slot(g2_cm)
                    pc_old = fx.Int32((pc_bit == fx.Int32(0)).select(fx.Int32(0), fx.ptr_load(g2_class + pc_byte).to(fx.Int32)))
                    fx.ptr_store(fx.Int32(pc_old | (fx.Int32(pc_cls) << pc_bit)).to(fx.Int8), g2_class + pc_byte)
                else:
                    fx.ptr_store(pc_cls.to(fx.Int8), g2_class + g2_cm)

        # decode: the claimed m-tile's GEMM1 word as the head saw it.
        g2_kword = g2_scratch + 1

        def _g1_done(tile, need):
            # The m-tile's word once it holds every bit of ``need``.
            word_addr = addr_mtile_ctr + fx.Int64(tile) * fx.Int64(4)
            word = fx.Int32(comm_ops.load_i32_acquire(word_addr))
            while (word & need) != need:
                word = fx.Int32(comm_ops.load_i32_acquire(word_addr))
            return word

        def _g2_head():
            # The claim loop's head: thread 0 resolves the unit between two barriers.
            fx.barrier()
            if tid == fx.Int32(0):
                g2_unit = fx.ptr_load(g2_ahead_unit)
                g2_has = fx.ptr_load(g2_ahead_has)
                if g2_has < fx.Int32(0):
                    g2_now = _g2_claim()
                    g2_unit = g2_now[0]
                    g2_has = g2_now[1]
                fx.ptr_store(fx.Int32(-1), g2_ahead_has)
                if const_expr(G2_FAST_NEXT):
                    fx.ptr_store(fx.Int32(0), g2_fast_word)
                if const_expr(G2_A_AHEAD or G2_U128_PRE):
                    fx.ptr_store(fx.ptr_load(g2_pnext), g2_pcur)
                    fx.ptr_store(fx.Int32(-1), g2_pnext)
                if const_expr(G2_M_GROUP > 0):
                    g2_wait_m = _g2_group_decode(g2_unit, g2_total_m, g2_tile_order, g2_mix if G2_U128_GATE else None)[0]
                elif const_expr(G2_XCD_CHUNK > 0):
                    g2_wait_m = g2_unit - (g2_unit // g2_total_m) * g2_total_m
                else:
                    g2_wait_m = g2_unit // fx.Int32(g2_num_n_blocks)
                    if g2_chunked != fx.Int32(0):
                        g2_wait_m = _g2_decode(g2_unit, g2_total_m)[0]
                if const_expr(G2_SKIP_PAD):
                    # 2: claimed but skipped. All of an m-block's units skip, so none touches its close counter.
                    g2_cls = fx.Int32(0)
                    if g2_has != fx.Int32(0):
                        g2_cls = _g2_class_load(g2_wait_m)
                        if (g2_cls & fx.Int32(1)) != fx.Int32(0):
                            g2_has = fx.Int32(2)
                    g2_go = g2_has == fx.Int32(1)
                    g2_bits = ((g2_cls & fx.Int32(2)) << fx.Int32(29)) | ((g2_cls & fx.Int32(4)) << fx.Int32(27))
                    if const_expr(G2_U128_MIX):
                        g2_bits = g2_bits | ((g2_cls & fx.Int32(8)) << fx.Int32(25))
                    if const_expr(DECODE):
                        g2_bits = g2_bits | ((g2_cls & fx.Int32(16)) << fx.Int32(23))
                    g2_claimed = g2_go.select(
                        g2_unit | g2_bits,
                        (g2_has == fx.Int32(2)).select(fx.Int32(-2), fx.Int32(-1)))
                else:
                    g2_go = g2_has != fx.Int32(0)
                if const_expr(G2_U128_PRE):
                    # The m-tile the last close found complete (and prefetched): no wait.
                    g2_go_wait = g2_go & (fx.Int32(fx.ptr_load(g2_pcur, result_type=T.i32)) != g2_wait_m)
                else:
                    g2_go_wait = g2_go
                if g2_go_wait:
                    g1_tile = g2_wait_m * g2_m_rows // fx.Int32(G2_SBM)
                    if const_expr(DECODE):
                        g1_need = ((g2_cls & fx.Int32(8)) != fx.Int32(0)).select(fx.Int32(1), fx.Int32((1 << N_TILES) - 1))
                        fx.ptr_store(_g1_done(g1_tile, g1_need), g2_kword)
                    else:
                        comm_ops.wait_i32_until_greater_than(
                            addr_mtile_ctr + fx.Int64(g1_tile) * fx.Int64(4), fx.Int32(N_TILES - 1)
                        )
                    comm_ops.fence_agent_acquire()
                fx.ptr_store(
                    Vec.from_elements([g2_claimed if G2_SKIP_PAD else (g2_has != fx.Int32(0)).select(g2_unit, fx.Int32(-1))],
                        fx.Int32),
                    g2_scratch,
                )
            fx.barrier()

        g2_active = fx.Int32(1) == fx.Int32(1)
        g2_fast = fx.Int32(0)
        assert not SH_LOOP or not (G2_A_AHEAD or G2_FAST_NEXT), "the shared units use the pool between GEMM2 units"
        # g2_u128_pre: the words the last close prefetched for the next unit (the GEMM2 prefetch, route row, peer
        # base); unused otherwise.
        g2_pf = fx.Int32(0)
        if const_expr(G2_U128_PRE):
            g2_pf = Vec.from_elements([fx.Int32(0)] * (u128_pf_words(G2_BN, G2_NW) + 4), fx.Int32)
        while g2_active:
            if const_expr(SH_LOOP):
                # A shared GEMM2 unit between two routed ones, once every shared GEMM1 unit is done (no wait).
                _sh_claims(1, "open", g1_too=False)
            if const_expr(G2_FAST_NEXT):
                if g2_fast == fx.Int32(0):
                    _g2_head()
            else:
                _g2_head()
            g2_unit_b = Vec(g2_scratch_view.load())[0]
            g2_fold_b = fx.Int32(0) != fx.Int32(0)
            g2_true_b = None
            if const_expr(G2_U128):
                g2_true_b = fx.Int32(0) == fx.Int32(0)
            if const_expr(G2_U128 and not G2_U128_MIX):
                g2_fold_b = g2_true_b
            g2_nt_b = None
            g2_u_b = None
            if const_expr(DECODE):
                # Bit 27: a 16-row unit with BM64 addressing.
                g2_tiny_b = fx.Int32(fx.rocdl.readfirstlane(
                    T.i32, (g2_unit_b >> fx.Int32(27)) & fx.Int32(1))) != fx.Int32(0)
                g2_unit_b = (g2_unit_b >= fx.Int32(0)).select(g2_unit_b & fx.Int32(~(1 << 27)), g2_unit_b)
            if const_expr(G2_U128_MIX):
                # Bit 28: a 128-row unit.
                g2_u_b = fx.Int32(fx.rocdl.readfirstlane(T.i32, (g2_unit_b >> fx.Int32(28)) & fx.Int32(1))) != fx.Int32(0)
                g2_unit_b = (g2_unit_b >= fx.Int32(0)).select(g2_unit_b & fx.Int32(~(1 << 28)), g2_unit_b)
            if const_expr(G2_FOLD):
                g2_fold_b = fx.Int32(fx.rocdl.readfirstlane(T.i32, g2_unit_b >> fx.Int32(30))) != fx.Int32(0)
                if const_expr(G2_NT_SINGLE):
                    g2_nt_b = fx.Int32(fx.rocdl.readfirstlane(
                        T.i32, (g2_unit_b >> fx.Int32(29)) & fx.Int32(1))) != fx.Int32(0)
                    g2_unit_b = (g2_unit_b >= fx.Int32(0)).select(g2_unit_b & fx.Int32(0x1FFFFFFF), g2_unit_b)
                else:
                    g2_unit_b = (g2_unit_b >= fx.Int32(0)).select(g2_unit_b & fx.Int32(0x3FFFFFFF), g2_unit_b)
            if g2_unit_b >= fx.Int32(0):
                g2_m_b = fx.Int32(0)
                g2_n_b = fx.Int32(0)
                if const_expr(G2_M_GROUP > 0):
                    g2_m_b, g2_n_b = _g2_group_decode(g2_unit_b, g2_total_m, g2_tile_order, g2_mix if G2_U128_GATE else None)
                elif const_expr(G2_XCD_CHUNK > 0):
                    g2_m_b, g2_n_b = _g2_decode(g2_unit_b, g2_total_m)
                else:
                    if g2_chunked != fx.Int32(0):
                        g2_m_b, g2_n_b = _g2_decode(g2_unit_b, g2_total_m)
                    else:
                        g2_m_b = g2_unit_b // fx.Int32(g2_num_n_blocks)
                        g2_n_b = g2_unit_b - g2_m_b * fx.Int32(g2_num_n_blocks)
                if const_expr(G2_U128_GATE):
                    g2_m_b = g2_mix.select(g2_m_b * fx.Int32(2), g2_m_b)
                elif const_expr(G2_CM > 1):
                    # The claimed m-tile's first m-block.
                    g2_m_b = g2_m_b * fx.Int32(G2_CM)
                g2_ahead_kw = {}
                if const_expr(G2_A_AHEAD):
                    g2_want = g2_fold_b.select(g2_m_b | fx.Int32(1 << 30), g2_m_b) if const_expr(G2_FOLD) else g2_m_b
                    g2_pre_b = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(g2_pcur)))
                    g2_ahead_kw = {
                        "ahead": (_g2_ahead_issue, _g2_ahead_desc, _g2_ahead_acquire),
                        "ahead_pre": (g2_pre_b == g2_want).select(fx.Int32(1), fx.Int32(0)),
                    }

                if const_expr(G2_U128_PRE):
                    # g2_m_b is the claimed m-tile's first m-block; the close before stored that m-tile if it issued
                    # its copies.
                    g2_pre_t = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(g2_pcur)))
                    g2_ahead_kw = {"u128_pre": (_g2_ahead_desc, (g2_pre_t * fx.Int32(2) == g2_m_b).select(
                        fx.Int32(1), fx.Int32(0)), g2_pf)}

                def _k_wait(done, k):
                    # The claimed 128-row m-tile's GEMM1 word with bit k set.
                    bit = fx.Int32(1) << k
                    if (done & bit) == fx.Int32(0):
                        done = fx.Int32(rocdl.readfirstlane(T.i32, _g1_done(g2_m_b // fx.Int32(2), bit)))
                        comm_ops.fence_agent_acquire()
                    return done

                def _k_ready():
                    return _k_wait, fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fx.ptr_load(g2_kword, result_type=T.i32))))

                def _g2_body(emit, g2_fold_v, k_ready=None):
                    g2_tid, g2_lane = tid, tid_lane
                    # decode reserves nothing during a close: _g2_head sees the -1 sentinel and claims once the
                    # workgroup published its previous block's rows.
                    claim = None if DECODE else _g2_claim_ahead
                    if const_expr(G2_FRESH):
                        # g2_m_b >= 0, so this adds 0, but the ids are opaque per unit.
                        g2_zero = (g2_m_b < fx.Int32(0)).select(g2_m_b, fx.Int32(0))
                        g2_tid, g2_lane = tid + g2_zero, tid_lane + g2_zero
                    # fmt: off
                    return emit(g2_lds_base, g2_aq, g2_ascale, g2_bq, g2_bscale, g2_eids, g2_stids,
                        g2_sweights, g2_trb, g2_p2p_comb_inp, fx.Int32(MAX_G2_M_BLOCKS), fx.Int32(inter_dim),
                        fx.Int32(model_dim), fx.Int32(0), fx.Int32(0),
                        g2_m_b * fx.Int32(g2_num_n_blocks) + g2_n_b, g2_m_b, g2_tid, g2_lane, tid_wave,
                        g2_close_ctr, g2_p2p_tok_ready, g2_scale_stage, fold=g2_fold_v,
                        claim_ahead=_g2_pre_claim_ahead if G2_U128_PRE else claim,
                        next_prep=_g2_next_prep if G2_FAST_NEXT else None, rank=i32_rank, k_ready=k_ready,
                        **g2_ahead_kw)
                    # fmt: on

                if const_expr(G2_U128_PRE):
                    g2_pf = _g2_body(_emit_gemm2_unit, g2_fold_b)
                elif const_expr(G2_U128_MIX):
                    if g2_u_b:
                        _g2_body(_emit_gemm2_unit_u, g2_true_b, _k_ready() if const_expr(DECODE) else None)
                    elif const_expr(DECODE) and g2_tiny_b:
                        _g2_body(_emit_gemm2_unit_16, g2_fold_b)
                    else:
                        if const_expr(G2_NT_SINGLE):
                            if g2_nt_b:
                                _g2_body(_emit_gemm2_unit_nt, g2_fold_b)
                            else:
                                _g2_body(_emit_gemm2_unit, g2_fold_b)
                        else:
                            _g2_body(_emit_gemm2_unit, g2_fold_b)
                elif const_expr(G2_NT_SINGLE):
                    if g2_nt_b:
                        _g2_body(_emit_gemm2_unit_nt, g2_fold_b)
                    else:
                        _g2_body(_emit_gemm2_unit, g2_fold_b)
                else:
                    _g2_body(_emit_gemm2_unit, g2_fold_b)
            if const_expr(G2_FAST_NEXT):
                # Thread 0 wrote it before the last barrier every wave passed (the head's or a unit's close).
                g2_fast = (g2_unit_b >= fx.Int32(0)).select(
                    fx.Int32(fx.ptr_load(g2_fast_word, result_type=T.i32)), fx.Int32(0))
            if const_expr(G2_SKIP_PAD):
                g2_active = g2_unit_b != fx.Int32(-1)
            else:
                g2_active = g2_unit_b >= fx.Int32(0)

        # Close G2 globally before opening Combine. Per-token readiness
        # is route-sensitive; a layer generation barrier is both
        # cheaper to reason about and guarantees every remote row is
        # visible before any rank starts decoding Combine input.
        c_lane = tid % fx.Int32(64)
        c_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        if const_expr(SH):
            # What the claims above left, then every shared row before this workgroup's combine reads any.
            _sh_claims(0, True, (_sh_word(_SH_ALL), fx.Int32(1)))
            if const_expr(not SH_COMB_TILE):
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(_sh_word(_SH_ALL), fx.Int32(1))
                fx.barrier()
            else:
                # Only a launch with ordered sends (a skewed rank) combines ahead of its last shared unit.
                # (decode: every launch's rows leave ahead of the plan.)
                assert gate_choice is not None and C_TOK_WAIT
                if const_expr(not DECODE):
                    if (tid == fx.Int32(0)) & (gate_choice != fx.Int32(2)):
                        comm_ops.wait_i32_until_equals(_sh_word(_SH_ALL), fx.Int32(1))
                    fx.barrier()
        if const_expr(not C_TOK_WAIT):
            c_gen = buf_copy_load(ptr_buf_tensor(c_comb_ctr, fx.Int32), fx.Int32(1), cache_modifier=_SC0_CACHE)
            fx.barrier()
            if tid == fx.Int32(0):
                cta_prev = fx.Int32(
                    comm_ops.atomic_add_agent(
                        c_comb_ctr + fx.Int64(2 * 4), fx.Int32(1)
                    )
                )
                if cta_prev == fx.Int32(launch_grid_x - 1):
                    comm_ops.fence_system_release()
                    ready_table = ptr_buf_tensor(g2_p2p_tok_ready, fx.Int64)
                    for peer in range_constexpr(fz_npes):
                        peer_ready = ready_table[fx.Int32(peer)]
                        comm_ops.store_i32_system(
                            peer_ready,
                            fx.Int32(C_MTPR) + i32_rank,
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
        # top-k GEMM2 rows, reduce in FP32, and store BF16 output.
        c_blocks = (c_cur_tok + fx.Int32(C_TOK_PER_BLOCK - 1)) // fx.Int32(C_TOK_PER_BLOCK)
        # With split: the first i32 column of this wave's part of its token's row.
        c_col0 = fx.Int32(0)
        if const_expr(C_SPLIT > 1):
            c_col0 = (c_wave % fx.Int32(C_SPLIT)) * fx.Int32(C_SPAN)
        c_active = fx.Int32(1) == fx.Int32(1)
        while c_active:
            fx.barrier()
            if tid == fx.Int32(0):
                c_claim = fx.Int32(comm_ops.atomic_add_agent(c_comb_ctr, fx.Int32(1)))
                fx.ptr_store(Vec.from_elements([c_claim], fx.Int32), g2_scratch)
            fx.barrier()
            c_claim_b = Vec(g2_scratch_view.load())[0]
            c_tok = c_claim_b * fx.Int32(NUM_WAVES) + c_wave
            if const_expr(C_SPLIT > 1):
                c_tok = c_claim_b * fx.Int32(C_TOK_PER_BLOCK) + c_wave // fx.Int32(C_SPLIT)
            if (c_claim_b < c_blocks) & (c_tok < c_cur_tok):
                c_row0 = c_comb_inp + fx.Int64(c_tok * fx.Int32(C_TOPK)) * fx.Int64(c_row_nbytes)
                c_rsrcs = []
                c_srsrcs = []
                c_valid = []
                c_eids = []
                for c_k in range_constexpr(C_TOPK):
                    c_base_k = _wave_uniform_i64(c_row0 + fx.Int64(c_k) * fx.Int64(c_row_nbytes))
                    c_rsrcs.append(create_buffer_resource_from_addr(c_base_k))
                    # Bounded: a masked buffer_load's offset 0x7FFFFFFF would read past the heap.
                    c_srsrcs.append(create_buffer_resource_from_addr(
                        c_base_k + fx.Int64(model_dim), num_records_bytes=model_dim // 32))
                    c_eid = load_at(AddrBuffer(addr_in_idx), c_tok * fx.Int32(C_TOPK) + fx.Int32(c_k), fx.Int32, 1)
                    c_eids.append(c_eid)
                    c_valid.append((c_eid >= fx.Int32(0)) & (c_eid < fx.Int32(fz_total_experts)))
                c_out_rsrc = create_buffer_resource_from_addr(
                    _wave_uniform_i64(c_comb_out + fx.Int64(c_tok) * fx.Int64(C_OUT_BYTES))
                )
                if const_expr(C_TOK_WAIT):
                    c_nvalid = fx.Int32(0)
                    for c_k in range_constexpr(C_TOPK):
                        c_nvalid = c_nvalid + c_valid[c_k].select(fx.Int32(1), fx.Int32(0))
                    if c_lane == fx.Int32(0):
                        comm_ops.wait_i32_until_equals(c_tok_ready + fx.Int64(c_tok) * fx.Int64(4), c_nvalid)
                        if const_expr(SH and SH_COMB_TILE):  # noqa: SIM102
                            if c_tok < sh_rows:
                                comm_ops.wait_i32_until_equals(
                                    _sh_word(fx.Int32(_sh_tile_done(fz_mtpr)) + c_tok // fx.Int32(SH_BM)), fx.Int32(1))
                if const_expr(RET_MERGE > 0):
                    # The first RET_MERGE routes of a token to one remote rank came back as one row, in the lowest of
                    # their slots.
                    c_dest = [c_eids[c_k] // fx.Int32(fz_epr) for c_k in range_constexpr(C_TOPK)]
                    c_first = []
                    for c_k in range_constexpr(C_TOPK):
                        c_before = fx.Int32(0)
                        for c_j in range_constexpr(c_k):
                            c_before = c_before + (c_valid[c_j] & (c_dest[c_j] == c_dest[c_k])).select(
                                fx.Int32(1), fx.Int32(0))
                        c_first.append(c_valid[c_k] & ~((c_before > fx.Int32(0)) & (c_before < fx.Int32(RET_MERGE))
                            & (c_dest[c_k] != i32_rank)))
                    c_valid = c_first
                # post_norm: each route's coefficient and the gain rows, past _c_accum_step's other arguments.
                c_norm = ()
                if const_expr(C_NORM):
                    c_gain_rsrc = create_buffer_resource_from_addr(c_norm_gain)
                    c_norm = (
                        _c_norm_coefs(c_tok, c_lane, c_rsrcs, c_srsrcs, c_valid, c_gain_rsrc, addr_in_wts, c_norm_eps),
                        c_gain_rsrc,
                    )
                # U-way unrolled reducer: each lane step issues U*topk independent i32
                # loads (U sub-steps 64 i32 apart via soffset) before any decode, so the
                # wave keeps U*topk VMEM requests in flight. Scales are loaded once per
                # 8-lane group (8 lanes x 4 FP8 = one 32-element block) and broadcast.
                if const_expr(C_SPLIT > 1):
                    for c_ec in range(c_col0 + c_lane, c_col0 + fx.Int32(C_SPAN), 64 * C_U):
                        _c_accum_step(c_ec, C_U, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid, *c_norm)
                else:
                    for c_ec in range(c_lane, fx.Int32(C_MAIN_END), 64 * C_U):
                        _c_accum_step(c_ec, C_U, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid, *c_norm)
                    if const_expr(C_MAIN_END < C_N_I32):
                        for c_ec in range(c_lane + fx.Int32(C_MAIN_END), fx.Int32(C_N_I32), 64):
                            _c_accum_step(c_ec, 1, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_valid, *c_norm)
            if const_expr(SH):  # noqa: SIM102
                # Every workgroup ends on one claim past the blocks: the one that draws the last of them (every
                # other workgroup made its last shared claim and combined) rewinds the shared heads and flags for
                # the next launch. Plain stores and one release: the kernel ends on this workgroup, and a release
                # store each (an L2 write-back and a wait) cost the launch 6 us.
                if (tid == fx.Int32(0)) & (c_claim_b == c_blocks + fx.Int32(launch_grid_x - 1)):
                    for sh_h in range_constexpr(8):
                        comm_ops.store_i32_global(_sh_word(_SH_HEAD1 + sh_h * 16), fx.Int32(0))
                        comm_ops.store_i32_global(_sh_word(_SH_HEAD2 + sh_h * 16), fx.Int32(0))
                    comm_ops.store_i32_global(_sh_word(_SH_ALL), fx.Int32(0))
                    comm_ops.store_i32_global(_sh_word(_SH_OPEN), fx.Int32(0))
                    if const_expr(SH_COMB_TILE):
                        for sh_h in range_constexpr(ceildiv(fz_mtpr, SH_BM)):
                            comm_ops.store_i32_global(_sh_word(_sh_tile_done(fz_mtpr) + sh_h), fx.Int32(0))
                    comm_ops.fence_agent_release()
            c_active = c_claim_b < c_blocks

    value_attrs = {
        "rocdl.waves_per_eu": waves_per_eu_hint,
        "rocdl.flat_work_group_size": f"{TOTAL_THREADS},{TOTAL_THREADS}",
    }
    if SH:
        value_attrs["llvm.passthrough"] = [["amdgpu-agpr-alloc", "0"]]

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_sh(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            sorted_token_ids: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, out_scale: fx.Tensor,
            tokens: fx.Int32, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_in_sc: fx.Int64, addr_parity: fx.Int64,
            addr_expected: fx.Int64, addr_mtile_ctr: fx.Int64,
            g2_aq: fx.Int64, g2_ascale: fx.Int64, g2_bq: fx.Int64, g2_bscale: fx.Int64, g2_eids: fx.Int64,
            g2_cumsum: fx.Int64, g2_max_expert_tiles: fx.Int64, g2_stids: fx.Int64, g2_sweights: fx.Int64,
            g2_trb: fx.Int64, g2_p2p_comb_inp: fx.Int64, g2_close_ctr: fx.Int64, g2_p2p_tok_ready: fx.Int64,
            c_comb_inp: fx.Int64, c_comb_out: fx.Int64, c_tok_ready: fx.Int64, c_comb_ctr: fx.Int64,
            g2_scale_stage: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, i32_rank: fx.Int32,
            addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64, addr_sh_gus: fx.Int64,
            addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64, addr_sh_sync: fx.Int64, addr_sh_act: fx.Int64,
            addr_sh_act_scale: fx.Int64, sh_rows: fx.Int32,
            # Last, so the other arguments keep their offsets in kernels without the norm.
            c_norm_gain: fx.Int64, c_norm_eps: fx.Float32,
        ):
            gemm1_body(
                out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale, tokens,
                addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc, addr_parity, addr_expected,
                addr_mtile_ctr, g2_aq, g2_ascale, g2_bq, g2_bscale, g2_eids, g2_cumsum, g2_max_expert_tiles,
                g2_stids, g2_sweights, g2_trb, g2_p2p_comb_inp, g2_close_ctr, g2_p2p_tok_ready,
                c_comb_inp, c_comb_out, c_tok_ready, c_comb_ctr, g2_scale_stage, c_cur_tok, c_row_nbytes, i32_rank,
                (addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus, addr_sh_dn, addr_sh_dns, addr_sh_sync, addr_sh_act,
                addr_sh_act_scale, sh_rows), c_norm_gain, c_norm_eps,
            )

        @flyc.jit
        def launch_sh(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            sorted_token_ids: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, out_scale: fx.Tensor,
            tokens: fx.Int32, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_in_sc: fx.Int64, addr_parity: fx.Int64,
            addr_expected: fx.Int64, addr_mtile_ctr: fx.Int64,
            g2_aq: fx.Int64, g2_ascale: fx.Int64, g2_bq: fx.Int64, g2_bscale: fx.Int64, g2_eids: fx.Int64,
            g2_cumsum: fx.Int64, g2_max_expert_tiles: fx.Int64, g2_stids: fx.Int64, g2_sweights: fx.Int64,
            g2_trb: fx.Int64, g2_p2p_comb_inp: fx.Int64, g2_close_ctr: fx.Int64, g2_p2p_tok_ready: fx.Int64,
            c_comb_inp: fx.Int64, c_comb_out: fx.Int64, c_tok_ready: fx.Int64, c_comb_ctr: fx.Int64,
            g2_scale_stage: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, i32_rank: fx.Int32,
            addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64, addr_sh_gus: fx.Int64,
            addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64, addr_sh_sync: fx.Int64, addr_sh_act: fx.Int64,
            addr_sh_act_scale: fx.Int64, sh_rows: fx.Int32, c_norm_gain: fx.Int64, c_norm_eps: fx.Float32,
            stream: fx.Stream,
        ):
            kernel_sh(
                out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale, tokens,
                addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc, addr_parity, addr_expected,
                addr_mtile_ctr, g2_aq, g2_ascale, g2_bq, g2_bscale, g2_eids, g2_cumsum, g2_max_expert_tiles,
                g2_stids, g2_sweights, g2_trb, g2_p2p_comb_inp, g2_close_ctr, g2_p2p_tok_ready,
                c_comb_inp, c_comb_out, c_tok_ready, c_comb_ctr, g2_scale_stage, c_cur_tok, c_row_nbytes, i32_rank,
                addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus, addr_sh_dn, addr_sh_dns, addr_sh_sync, addr_sh_act,
                addr_sh_act_scale, sh_rows, c_norm_gain, c_norm_eps, value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_sh

    @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
    def kernel(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
        sorted_token_ids: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, out_scale: fx.Tensor,
        tokens: fx.Int32, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
        addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_in_sc: fx.Int64, addr_parity: fx.Int64,
        addr_expected: fx.Int64, addr_mtile_ctr: fx.Int64,
        g2_aq: fx.Int64, g2_ascale: fx.Int64, g2_bq: fx.Int64, g2_bscale: fx.Int64, g2_eids: fx.Int64,
        g2_cumsum: fx.Int64, g2_max_expert_tiles: fx.Int64, g2_stids: fx.Int64, g2_sweights: fx.Int64,
        g2_trb: fx.Int64, g2_p2p_comb_inp: fx.Int64, g2_close_ctr: fx.Int64, g2_p2p_tok_ready: fx.Int64,
        c_comb_inp: fx.Int64, c_comb_out: fx.Int64, c_tok_ready: fx.Int64, c_comb_ctr: fx.Int64,
        g2_scale_stage: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, i32_rank: fx.Int32,
        # Last, so the other arguments keep their offsets in kernels without the norm.
        c_norm_gain: fx.Int64, c_norm_eps: fx.Float32,
    ):
        gemm1_body(
            out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale, tokens,
            addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc, addr_parity, addr_expected,
            addr_mtile_ctr, g2_aq, g2_ascale, g2_bq, g2_bscale, g2_eids, g2_cumsum, g2_max_expert_tiles,
            g2_stids, g2_sweights, g2_trb, g2_p2p_comb_inp, g2_close_ctr, g2_p2p_tok_ready,
            c_comb_inp, c_comb_out, c_tok_ready, c_comb_ctr, g2_scale_stage, c_cur_tok, c_row_nbytes, i32_rank, None,
            c_norm_gain, c_norm_eps,
        )

    @flyc.jit
    def launch(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
        sorted_token_ids: fx.Tensor, expert_ids: fx.Tensor, num_valid_ids: fx.Tensor, out_scale: fx.Tensor,
        tokens: fx.Int32, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
        addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_in_sc: fx.Int64, addr_parity: fx.Int64,
        addr_expected: fx.Int64, addr_mtile_ctr: fx.Int64,
        g2_aq: fx.Int64, g2_ascale: fx.Int64, g2_bq: fx.Int64, g2_bscale: fx.Int64, g2_eids: fx.Int64,
        g2_cumsum: fx.Int64, g2_max_expert_tiles: fx.Int64, g2_stids: fx.Int64, g2_sweights: fx.Int64,
        g2_trb: fx.Int64, g2_p2p_comb_inp: fx.Int64, g2_close_ctr: fx.Int64, g2_p2p_tok_ready: fx.Int64,
        c_comb_inp: fx.Int64, c_comb_out: fx.Int64, c_tok_ready: fx.Int64, c_comb_ctr: fx.Int64,
        g2_scale_stage: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, i32_rank: fx.Int32,
        c_norm_gain: fx.Int64, c_norm_eps: fx.Float32, stream: fx.Stream,
    ):
        kernel(
            out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale, tokens,
            addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc, addr_parity, addr_expected,
            addr_mtile_ctr, g2_aq, g2_ascale, g2_bq, g2_bscale, g2_eids, g2_cumsum, g2_max_expert_tiles,
            g2_stids, g2_sweights, g2_trb, g2_p2p_comb_inp, g2_close_ctr, g2_p2p_tok_ready,
            c_comb_inp, c_comb_out, c_tok_ready, c_comb_ctr, g2_scale_stage, c_cur_tok, c_row_nbytes, i32_rank,
            c_norm_gain, c_norm_eps, value_attrs=value_attrs,
        ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

    return launch


def bind_mega_moe_large_m(*, model_dim, inter_dim, experts_per_rank, fuse_npes,
    fuse_topk, fuse_cap, fuse_mtpr, fuse_scale_dim, num_cu, gemm2_knobs, fused_args, fused_combine,
    fused_combine_args, sort_block_m=32, tile_n=256, tile_k=256, num_waves=4, grid_mult=4, pipe_weights=True,
    mfma_amajor=False, swizzle_a=True, async_a_copy=False, num_dispatch_cu=32,
    use_tile_resource=True, waves_per_eu_hint=2, b_nt=-1, work_shards=4, payload_chunk_rows=384,
    swiglu_limit=0.0, fused_g2_chunk=1, payload_min_blocks=0, a_dtype="fp8", shared_add=False, shared_ksplit=0,
    shared_plan=(), act="silu", situ_beta=1.0, situ_linear_beta=1.0, w1_gate_up_separated=False):
    """The persistent kernel's launcher and its GEMM2/Combine launch arguments.

    Returns ``(launch, fused, combine_cur_tok, combine_row_nbytes, norm)``: ``fused`` are the i64 addresses
    that follow ``addr_expected``, the two Combine i32 and the rank follow them, and ``norm`` (the post-norm
    weight address and epsilon) comes last, so other kernels' arguments keep their offsets. ``launch`` is
    compile_mega_moe_large_m's ``lazy`` handle: pass it to ``_run_compiled`` or ``_preload_compiled`` only.
    """
    if len(fused_args) != 14:
        raise ValueError("fused GEMM2 needs (mtile_ctr, 13 GEMM2 runtime addresses)")
    mtile_ctr, g2_args = fused_args[0], tuple(fused_args[1:])
    c_args = tuple(fused_combine_args)
    if len(c_args) != 9:
        raise ValueError("fused Combine needs 9 runtime args")
    launch = compile_mega_moe_large_m.lazy(
        model_dim=model_dim, inter_dim=inter_dim, experts_per_rank=experts_per_rank,
        fuse_npes=fuse_npes, fuse_topk=fuse_topk, fuse_cap=fuse_cap, fuse_mtpr=fuse_mtpr,
        fuse_scale_dim=fuse_scale_dim, gemm2_knobs=tuple(gemm2_knobs), fused_combine=tuple(fused_combine),
        sort_block_m=sort_block_m, tile_n=tile_n, tile_k=tile_k, num_waves=num_waves,
        grid_mult=grid_mult, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor, swizzle_a=swizzle_a,
        async_a_copy=async_a_copy, use_tile_resource=use_tile_resource,
        waves_per_eu_hint=waves_per_eu_hint, num_cu=num_cu, num_dispatch_cu=num_dispatch_cu,
        b_nt=b_nt, work_shards=int(work_shards), payload_chunk_rows=payload_chunk_rows,
        swiglu_limit=swiglu_limit, fused_g2_chunk=int(fused_g2_chunk), payload_min_blocks=int(payload_min_blocks),
        a_dtype=a_dtype, w1_gate_up_separated=bool(w1_gate_up_separated),
        **({"shared_add": True} if shared_add else {}),
        **({"shared_ksplit": int(shared_ksplit), "shared_plan": tuple(shared_plan)} if shared_ksplit else {}),
        # (Passed for every act but SiLU: the SiLU kernels keep their cache keys.)
        **({"act": act, "situ_beta": float(situ_beta), "situ_linear_beta": float(situ_linear_beta)}
           if act != "silu" else {}),
    )
    fused = (fx.Int64(int(mtile_ctr)), *[fx.Int64(int(v)) for v in g2_args], *[fx.Int64(int(v)) for v in c_args[:5]])
    norm = (fx.Int64(int(c_args[5])), fx.Float32(float(c_args[6])))
    return launch, fused, int(c_args[7]), fx.Int32(int(c_args[8])), norm


def run_mega_moe_large_m(out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale,
    tokens, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc,
    addr_parity, addr_expected, stream, *, rank, preload=False, sh_args=(), **config):
    """Compile (cached) and launch the persistent kernel; ``config`` is bind_mega_moe_large_m's (``sh_args``: the
    shared_ksplit kernel's nine addresses and its row count)."""
    launch, fused, c_cur_tok, c_row_nbytes, norm = bind_mega_moe_large_m(**config)
    # preload: compile and load without dispatching (AOT bundles).
    (_preload_compiled if preload else _run_compiled)(
        launch, out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale,
        tokens, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc,
        addr_parity, addr_expected, *fused, fx.Int32(c_cur_tok), c_row_nbytes, fx.Int32(rank), *sh_args, *norm,
        stream,
    )
# fmt: on


# Bound launches kept per runtime: every (config, layer slot, weights) a model cycles through.
_LAUNCH_CACHE_MAX = 1024
# Index of the combine output address in a bound launch's args after the inputs (_bind_fused_launch's tail: parity,
# expected, the m-tile counter, 13 GEMM2 addresses, the combine input, the combine output, ...).
_TAIL_COMB_OUT = 2 + 1 + 13 + 1


class LargeMRuntime:
    """GEMM1 -> GEMM2 -> combine persistent pipeline."""

    # Group-major dispatch layout of the fused kernel: compact, 128-row units; the payload rows are route-major, or
    # one per source token under dedup_rows (indexed_payload).
    GM_UNIT_SIZE = 128
    GM_COMPACT = True

    @classmethod
    def indexed_payload(
        cls,
        *,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        max_tok_per_rank,
        a_dtype="fp8",
    ):
        """Whether the dispatch stores one payload row per (source rank, token): dedup_rows sends a token's row to a
        destination once, at row rank * mtpr + token, so the route-major rows are never written.
        """
        # The large-input config is the same for every token count.
        return select_fused_config(
            1,
            max_tok_per_rank,
            world_size=world_size,
            experts_per_rank=experts // world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            topk=topk,
            quant=fused_quant(a_dtype),
        ).gemm1_knobs.dedup_rows

    @classmethod
    def payload_capacity(
        cls,
        *,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        max_tok_per_rank,
        a_dtype="fp8",
    ):
        """group_major_capacity() of this runtime's dispatch (rows of the ``a_dtype`` GEMM1 A), for a shared
        payload arena."""
        return group_major_capacity(
            world_size=world_size,
            hidden_dim=model_dim,
            max_tok_per_rank=max_tok_per_rank,
            experts_per_rank=experts // world_size,
            topk=topk,
            data_type=_dispatch_dtype(a_dtype),
            unit_size=cls.GM_UNIT_SIZE,
            scale_dim=model_dim // 32,
            compact=cls.GM_COMPACT,
            indexed_payload=cls.indexed_payload(
                world_size=world_size,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=experts,
                topk=topk,
                max_tok_per_rank=max_tok_per_rank,
                a_dtype=a_dtype,
            ),
        )

    @classmethod
    def ends_all_ranks(
        cls,
        *,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        max_tok_per_rank,
        a_dtype="fp8",
    ):
        """Whether every launch ends only once every rank finished its GEMM2 (the combine's generation barrier).

        With comb_tok_wait a rank's combine waits only for its own tokens' rows, so it can leave, and start its next
        call's dispatch into its peers, while a peer still reads its payload: such a runtime cannot share payload
        storage with another route.
        """
        # The large-input config is the same for every token count.
        return not select_fused_config(
            1,
            max_tok_per_rank,
            world_size=world_size,
            experts_per_rank=experts // world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            topk=topk,
            quant=fused_quant(a_dtype),
        ).gemm2_knobs.comb_tok_wait

    # fmt: off
    def __init__(self, *, rank: int, world_size: int, model_dim: int, inter_dim: int, experts: int, topk: int,
        quant: str, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
        max_tok_per_rank: int, swiglu_limit: float = 0.0,
        state_slots: int = 1, payload_arena=None, g1_output_arena=None, combine_input=None,
        device: int | None = None, act: str = "silu", situ_beta: float = 1.0,
        situ_linear_beta: float = 1.0, combine_wire: str = "auto", post_gemm2_rmsnorm: bool = False,
        post_gemm2_rms_zero_centered: bool = False, w1_gate_up_separated: bool = False):
    # fmt: on
        """``payload_arena`` / ``g1_output_arena`` / ``combine_input``: storage shared by the routes of one
        MegaMoEV2 (see GroupMajorPayloadArena, gemm1_output_buffers and FlyDSLDispatchCombineIntraNodeOp); None
        allocates. The GEMM1 output is FP8 for both quants.

        ``post_gemm2_rmsnorm`` / ``post_gemm2_rms_zero_centered``: MegaMoEV2's post-GEMM2 RMSNorm, whose
        (weight, eps) each forward() passes as ``post_norm``; GEMM2 rows travel unweighted.

        ``w1_gate_up_separated``: ``w1`` holds each expert's gate rows then its up rows (see BWeightLoader._stripe)."""
        if quant not in FUSED_QUANTS:
            raise ValueError(f"LargeMRuntime supports quant in {FUSED_QUANTS}")
        if experts % world_size != 0:
            raise ValueError(f"experts={experts} must be divisible by world_size={world_size}")
        if max_tok_per_rank <= 0 or max_tok_per_rank & (max_tok_per_rank - 1):
            raise ValueError(f"max_tok_per_rank={max_tok_per_rank} must be a power of two")
        violation = fused_limit_violation(
            arch=get_gfx_runtime(), world_size=world_size, model_dim=model_dim, inter_dim=inter_dim,
            experts=experts, topk=topk, quant=quant, swiglu_limit=float(swiglu_limit), act=act,
            mtpr=max_tok_per_rank,
        )
        if violation is not None:
            raise ValueError(f"the large-input kernel cannot serve this layout: {violation}")
        if not large_m_layout_mtpr(max_tok_per_rank, world_size=world_size, experts_per_rank=experts // world_size,
            model_dim=model_dim, inter_dim=inter_dim):
            raise ValueError(
                f"max_tok_per_rank={max_tok_per_rank}: the large-input kernel takes the LARGE_M_MTPRS capacities "
                "past the layout's small-input ones (mega_moe_config.large_m_layout_mtpr)"
            )
        # The GEMM1 epilogue's activation and SiTUv2's compile-time constants (bind_mega_moe_large_m passes them on
        # for every act but SiLU).
        self._act_kw = {"act": act, "situ_beta": float(situ_beta), "situ_linear_beta": float(situ_linear_beta)}
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.model_dim = int(model_dim)
        self.inter_dim = int(inter_dim)
        self.experts = int(experts)
        self.epr = int(experts // world_size)
        self.topk = int(topk)
        self.mtpr = int(max_tok_per_rank)
        self.dev = torch.device("cuda", rank if device is None else device)
        # The launches' grid: on a part with fewer CUs than a whole gfx950 the configs' counts of workgroups fit it
        # (large_m_cu_fit).
        self._g1_num_cu = torch.cuda.get_device_properties(self.dev).multi_processor_count
        # post_gemm2_rmsnorm: every config returns each route on its own row (large_m_post_norm).
        self.post_gemm2_rmsnorm = bool(post_gemm2_rmsnorm)
        self.post_gemm2_rms_zero_centered = bool(post_gemm2_rms_zero_centered)
        # combine_wire: MegaMoEV2's. "bf16": every config sends BF16 combine rows (large_m_bf16_wire), whatever its
        # tune says; "fp8": the opt-in FP8 rows of select_fused_config (LARGE_M_FP8_OPT_IN).
        self._combine_wire = combine_wire
        self._a_dtype = "fp4" if quant == "a4w4" else "fp8"
        # Packed FP4 rows hold two values a byte; the quant kernel writes them as uint8.
        self._a_row_bytes = self.model_dim // 2 if self._a_dtype == "fp4" else self.model_dim
        self._quant_dtype = torch.uint8 if self._a_dtype == "fp4" else torch.float8_e4m3fn
        # The received rows of the dispatch built below (_build_fused).
        self._g1_nvm = self.payload_capacity(
            world_size=self.world_size, model_dim=self.model_dim, inter_dim=self.inter_dim, experts=self.experts,
            topk=self.topk, max_tok_per_rank=self.mtpr, a_dtype=self._a_dtype,
        )[0]
        # A call launches the config of its EP-wide max_tokens; the buffers below are
        # sized by the capacity's, so every bucket keeps its runtime-level knobs.
        self._bf16_decode_config = None
        runtime_knobs = large_m_runtime_knobs(self._select_config(self.mtpr))
        self._bucket_configs = tuple(
            dict.fromkeys(self._select_config(b) for b in large_m_buckets(self.mtpr))
        )
        # The normal 512 bucket also serves longer calls. Preload the short schedule separately so
        # they keep their original kernel and a graph can capture either path without a cache miss.
        self._short_decode_config = None
        floor = self._bucket_configs[0]
        if (floor.gemm1_knobs.decode and self._a_dtype == "fp4" and self.epr == 49
                and not (post_gemm2_rmsnorm or w1_gate_up_separated) and self._combine_wire == "auto"):
            self._short_decode_config = v41_flash_ep8_short_decode(floor)
            self._bucket_configs += (self._short_decode_config,)
        if self._combine_wire == "bf16" and len(self._bucket_configs) == 1 and self._bucket_configs[0].gemm1_knobs.decode:
            # Both decode buckets use this immutable configuration for the life of the runtime.
            self._bf16_decode_config = self._bucket_configs[0]
        if any(large_m_runtime_knobs(c) != runtime_knobs for c in self._bucket_configs):
            raise ValueError("the large-input configs of a capacity must agree on large_m_runtime_knobs")
        # The combine input (mtpr x topk return rows) is one buffer resource: its byte offsets are 32-bit.
        p2p_quant, row_align = runtime_knobs[0], int(runtime_knobs[4])
        row_nbytes = scatter_row_nbytes(self.model_dim, p2p_quant)
        if row_align:
            row_nbytes = ceildiv(row_nbytes, row_align) * row_align
        if self.mtpr * self.topk * row_nbytes >= _BUFFER_OFFSET_ABI_BYTES:
            raise ValueError(
                f"max_tok_per_rank={self.mtpr}: the large-input combine rows ({self.mtpr} x top-{self.topk} x "
                f"{row_nbytes} B) exceed the 32-bit buffer-resource ABI"
            )
        self.state_slots = int(state_slots)
        if self.state_slots <= 0:
            raise ValueError("state_slots must be positive")
        self.swiglu_limit = float(swiglu_limit)
        self.w1_gate_up_separated = bool(w1_gate_up_separated)
        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        self.act = act
        # shared_in's workspace and kernel variants: none until prepare_shared_in().
        self._shared_ready = False
        self.max_recv = self.world_size * self.mtpr
        self._g1_scale_dim = self.model_dim // 32
        # fmt: off
        self.comb_cfg = FlyDSLDispatchCombineConfig(rank=self.rank, world_size=self.world_size,
            hidden_dim=self.model_dim, max_num_inp_token_per_rank=self.mtpr, num_experts_per_rank=self.epr,
            num_experts_per_token=self.topk, combine_dtype=torch.bfloat16,
            dispatch_dtype=_dispatch_dtype(self._a_dtype), scale_dim=self._g1_scale_dim, scale_type_size=1,
            enable_std_moe=False, enable_group_major=True, gm_unit_size=self.GM_UNIT_SIZE,
            gm_compact=self.GM_COMPACT,
            gm_indexed_payload=self.indexed_payload(world_size=self.world_size, model_dim=self.model_dim,
                inter_dim=self.inter_dim, experts=self.experts, topk=self.topk, max_tok_per_rank=self.mtpr,
                a_dtype=self._a_dtype),
            max_total_recv_tokens=self.world_size, device=self.dev.index)
        # fmt: on
        self.comb_op = FlyDSLDispatchCombineIntraNodeOp(
            self.comb_cfg, gm_payload_arena=payload_arena, combine_input=combine_input
        )
        self._g1_output_arena = g1_output_arena
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        # Contiguous copies of strided weights live as long as the runtime: a graph captured with
        # them keeps their pointers even after another bind_weights() call.
        self._construction_weights = contiguous_weights((w1, w1_scale, w2, w2_scale))
        w1, w1_scale, w2, w2_scale = self._construction_weights
        self._weight_spec = weight_spec(self._construction_weights)
        # (MegaMoEConfig, layer slot, W1 / W1 scale / W2 / W2 scale pointers) -> bound persistent-kernel
        # launch (_bind_fused_launch). MegaMoEV2 rebinds weights by assigning the weight attributes, not
        # through bind_weights(), so the key carries the pointers the cached launch captured.
        self._launch_cache = {}
        # shared_fused's workspace (prepare_shared_in).
        self._sh_workspace = None
        self._active_layer_slot = 0
        self.w2 = w2
        self.w2_scale = w2_scale
        # The quantized input rows (packed FP4 rows as bytes, as per_1x32_mx_quant writes them) and E8M0 scales.
        self._quant_x, self._quant_scale = (
            torch.empty((self.mtpr, self._a_row_bytes), dtype=self._quant_dtype, device=self.dev),
            torch.empty((self.mtpr, self._g1_scale_dim), dtype=torch.uint8, device=self.dev),
        )
        self._build_fused(w1, w1_scale)
        self._build_gemm2_invariants()
        self._allocate_fused_counters()
        self.select_layer_state(0)

    def _build_fused(self, w1, w1_scale):
        self.sort_block_m = 32
        self.w1 = w1.contiguous().view(torch.uint8)
        self.w1_scale = w1_scale.contiguous().view(torch.uint8)
        op = self.comb_op._gm
        assert op is not None, "combine op was built without enable_group_major"
        self._g1_op = op
        # Payload capacity follows the largest SBM; metadata covers the smallest candidate.
        metadata_blocks = ceildiv(op.num_valid_max, self.sort_block_m)
        if metadata_blocks > op.max_blocks:
            op.max_blocks = metadata_blocks
            op.sorted_expert_ids = torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev)
            op.tile_row_base = torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev)
        assert self._g1_nvm == op.num_valid_max
        self._g1_cap = op.ll_cap
        self._g1_epoch_parity_arena = torch.zeros(
            self.state_slots, 1, dtype=torch.int32, device=self.dev
        )
        self._g1_epoch_expected_arena = torch.zeros(
            self.state_slots, 2, dtype=torch.int32, device=self.dev
        )
        # The pair order is rank-local, and a launch reads only the entries its own routes wrote, so the layer
        # slots share one copy.
        pair_order = self._allocate_pair_order()
        self._g1_dispatch_workspaces = [
            self._allocate_dispatch_workspace(op, metadata_blocks, pair_order)
            for _ in range(self.state_slots)
        ]
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        for workspace in self._g1_dispatch_workspaces:
            self._wire_dispatch_workspace(op, workspace)
        self._g1_disps = [
            self._build_v2_disp_table(workspace)
            for workspace in self._g1_dispatch_workspaces
        ]
        self._g1_dispatch_workspace = self._g1_dispatch_workspaces[0]
        self._g1_disp = self._g1_disps[0]
        self._g1_epoch_parity = self._g1_epoch_parity_arena[0]
        self._g1_epoch_expected = self._g1_epoch_expected_arena[0]
        self._g1_mega = run_mega_moe_large_m

        v = op._ll_views()
        # The kernel reads the FP4 rows as bytes.
        self._g1_rx = v["rx_em"].view(torch.uint8) if self._a_dtype == "fp4" else v["rx_em"]
        self._g1_scale_i32 = v["scale_em_i32"]

        self._g1_out, self._g1_osd = gemm1_output_buffers(
            self._g1_nvm, self.inter_dim, self.dev, arena=self._g1_output_arena
        )

    def _allocate_pair_order(self):
        # Per-expert buckets of mtpr routes for bucket_pairs, else mtpr * topk routes.
        routes = self.mtpr * self.topk
        if self._select_config(self.mtpr).gemm1_knobs.bucket_pairs:
            routes = max(routes, self.world_size * self.epr * self.mtpr)
        if routes * 4 >= _BUFFER_OFFSET_ABI_BYTES:
            raise ValueError("the large-input pair order exceeds the 32-bit buffer-resource ABI")
        return torch.empty(routes, dtype=torch.int32, device=self.dev)

    def _allocate_dispatch_workspace(self, op, metadata_blocks, pair_order):
        total_experts = self.world_size * self.epr
        knobs = self._select_config(self.mtpr).gemm1_knobs
        workspace = {
            "local_hist": torch.zeros(total_experts, dtype=torch.int32, device=self.dev),
            "local_cursor": torch.zeros(total_experts + self.world_size, dtype=torch.int32, device=self.dev),
            "pair_order": pair_order,
            "pair_base": torch.empty(total_experts, dtype=torch.int32, device=self.dev),
            "pair_ready": torch.zeros(4, dtype=torch.int32, device=self.dev),
            "entry_count": torch.zeros(10, dtype=torch.int64, device=self.dev),
            # Per grid size: the launch gate, the epoch gate (early_counts) and the clear word (source_plan).
            "epoch_gate": torch.zeros(30, dtype=torch.int32, device=self.dev),
            "pair_order_ready": torch.zeros(2, dtype=torch.int32, device=self.dev),
            "work_head": torch.zeros(8 * 16, dtype=torch.int32, device=self.dev),
            "work_tail": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "expert_tile_end": torch.empty(self.epr, dtype=torch.int32, device=self.dev),
            "max_expert_tiles": torch.zeros(2, dtype=torch.int32, device=self.dev),
            "payload_chunk_done": torch.zeros(total_experts, dtype=torch.int32, device=self.dev),
            "tile_expected": torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev),
            "tile_order": torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev),
            "active_payload_blocks": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "payload_blocks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            "payload_chunks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            "group_done": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
        }
        # Two launch-parity halves (Gemm1Knobs.free_launch; the other launches use the first).
        workspace["bigcnt"] = _zeroed_sym((2 * self.world_size * self.epr,), torch.int32)
        workspace["count_done"] = _zeroed_sym((2 * self.world_size,), torch.int32)
        # Every source's whole tagged histogram (Gemm1Knobs.source_plan), row = source rank, by launch parity.
        workspace["allcnt"] = _zeroed_sym((2 * self.world_size * total_experts,), torch.int32)
        workspace["my_base"] = _zeroed_sym((total_experts,), torch.int32)
        workspace["plan_ready"] = _zeroed_sym((2 * self.world_size,), torch.int32)
        workspace["payload_ready"] = _zeroed_sym((2 * self.epr,), torch.int32)
        workspace["launch_ready"] = _zeroed_sym((self.world_size,), torch.int32)
        workspace["tile_ready"] = _zeroed_sym((metadata_blocks,), torch.int32)
        workspace["tile_expected_shared"] = _zeroed_sym((metadata_blocks,), torch.int32)
        workspace["ready_tile_queue"] = _zeroed_sym((metadata_blocks,), torch.int32)
        workspace["ready_tile_epoch"] = _zeroed_sym((metadata_blocks,), torch.int32)
        workspace["ready_tile_tail"] = _zeroed_sym((2,), torch.int32)
        workspace["payload_ready_rows"] = _zeroed_sym((1,), torch.int32)
        if knobs.dedup_rows:
            # Per (source rank, token) row arrival stamps.
            workspace["row_arrived"] = _zeroed_sym((self.world_size * self.mtpr,), torch.int32)
        return workspace

    def _wire_dispatch_workspace(self, op, workspace):
        """Build peer pointer tables after every rank allocated every slot."""
        workspace["p2p_bigcnt"] = op._p2p_table(workspace["bigcnt"])
        workspace["p2p_count_done"] = op._p2p_table(workspace["count_done"])
        workspace["p2p_allcnt"] = op._p2p_table(workspace["allcnt"])
        workspace["p2p_my_base"] = op._p2p_table(workspace["my_base"])
        workspace["p2p_plan_ready"] = op._p2p_table(workspace["plan_ready"])
        workspace["p2p_payload_ready"] = op._p2p_table(workspace["payload_ready"])
        workspace["p2p_launch_ready"] = op._p2p_table(workspace["launch_ready"])
        workspace["p2p_tile_ready"] = op._p2p_table(workspace["tile_ready"])
        workspace["p2p_tile_expected"] = op._p2p_table(workspace["tile_expected_shared"])
        for name in ("ready_tile_queue", "ready_tile_epoch", "ready_tile_tail"):
            workspace[f"p2p_{name}"] = op._p2p_table(workspace[name])
        workspace["p2p_payload_ready_rows"] = op._p2p_table(workspace["payload_ready_rows"])
        if "row_arrived" in workspace:
            workspace["p2p_row_arrived"] = op._p2p_table(workspace["row_arrived"])

    def _build_v2_disp_table(self, workspace):
        op = self._g1_op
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
        table[DispatchSlot.TILE_ORDER] = workspace["tile_order"].data_ptr()
        table[DispatchSlot.QUANT_ROWS] = self._quant_x.data_ptr()
        table[DispatchSlot.ALL_COUNTS] = workspace["allcnt"].data_ptr()
        table[DispatchSlot.P2P_ALL_COUNTS] = workspace["p2p_allcnt"].data_ptr()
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
        if "row_arrived" in workspace:
            table[DispatchSlot.ROW_ARRIVED] = workspace["row_arrived"].data_ptr()
            table[DispatchSlot.P2P_ROW_ARRIVED] = workspace["p2p_row_arrived"].data_ptr()
        table[DispatchSlot.PAYLOAD_BLOCKS_PER_DESTINATION] = workspace[
            "payload_blocks_per_destination"
        ].data_ptr()
        table[DispatchSlot.PAYLOAD_CHUNKS_PER_DESTINATION] = workspace[
            "payload_chunks_per_destination"
        ].data_ptr()
        return torch.tensor(table, dtype=torch.int64, device=self.dev)

    def select_layer_state(self, layer_slot: int) -> None:
        """Select one independent protocol generation without clearing it."""
        slot = int(layer_slot)
        if not 0 <= slot < self.state_slots:
            raise ValueError(
                f"layer_slot={slot} outside [0, {self.state_slots})"
            )
        self._active_layer_slot = slot
        self._g1_dispatch_workspace = self._g1_dispatch_workspaces[slot]
        self._g1_disp = self._g1_disps[slot]
        self._g1_epoch_parity = self._g1_epoch_parity_arena[slot]
        self._g1_epoch_expected = self._g1_epoch_expected_arena[slot]
        self._fused_mtile_ctr = self._fused_mtile_ctr_arena[slot]
        self._fused_comb_mtile_ctr = self._fused_comb_mtile_ctr_arena[slot]
        self._fused_comb_ctr = self._fused_comb_ctr_arena[slot]
        self._tok_ready = self._tok_ready_arena[slot]
        self._p2p_tok_ready = self._p2p_tok_ready_by_slot[slot]

    def bind_weights(self, w1, w1_scale, w2, w2_scale) -> None:
        """Bind layer weights; launch arguments capture these exact pointers."""
        check_bindable((w1, w1_scale, w2, w2_scale), self._weight_spec)
        # Cached launches captured the previous weight pointers.
        self._launch_cache.clear()
        w1_bytes, w1_scale_bytes = w1.view(torch.uint8), w1_scale.view(torch.uint8)
        self.w1 = w1_bytes
        self.w1_scale = w1_scale_bytes
        self.w2 = w2
        self.w2_scale = w2_scale

    def bind_layer(self, layer_slot: int, w1, w1_scale, w2, w2_scale) -> None:
        """Bind one layer's protocol slot and weight pointers; a refused slot or weight binding
        changes neither."""
        if not 0 <= int(layer_slot) < self.state_slots:
            raise ValueError(f"layer_slot={layer_slot} outside [0, {self.state_slots})")
        self.bind_weights(w1, w1_scale, w2, w2_scale)
        self.select_layer_state(layer_slot)

    def _config_for(self, tokens: int) -> MegaMoEConfig:
        if self._bf16_decode_config is not None and LARGE_M_MIN_TOKENS <= tokens <= self.mtpr:
            return self._bf16_decode_config
        config = select_fused_config(
            tokens, self.mtpr, world_size=self.world_size, experts_per_rank=self.epr,
            model_dim=self.model_dim, inter_dim=self.inter_dim, topk=self.topk, quant=fused_quant(self._a_dtype),
            combine_wire=self._combine_wire,
        )
        # Fit the grid first: only a full GPU can keep the decode schedule on the BF16 wire.
        if self._g1_num_cu != GFX950_CUS:
            config = large_m_cu_fit(
                config, num_cu=self._g1_num_cu, world_size=self.world_size, inter_dim=self.inter_dim, mtpr=self.mtpr
            )
        if self._combine_wire == "bf16":
            config = large_m_bf16_wire(config, experts_per_rank=self.epr)
            if not config.gemm1_knobs.decode:
                config = large_m_bf16_fit_skip_pad(
                    config, model_dim=self.model_dim, num_valid_max=self._g1_nvm
                )
        if self.post_gemm2_rmsnorm:
            config = large_m_post_norm(config)
        return config

    def _select_config(self, tokens: int) -> MegaMoEConfig:
        config = self._config_for(tokens)
        self._active_config = config
        return config

    def launch_config(self, max_tokens: int) -> MegaMoEConfig:
        """Config of a call whose largest EP rank has ``max_tokens`` rows. Launch geometry, tile_m and producer
        counts are part of the cross-rank wire protocol, so every rank selects the config of the call's EP-wide
        max_tokens. Outside the short decode window, use at least LARGE_M_MIN_TOKENS."""
        max_tokens = int(max_tokens)
        if self._short_decode_config is not None and 256 < max_tokens <= 408:
            return self._short_decode_config
        return self._config_for(max(max_tokens, LARGE_M_MIN_TOKENS))

    def _run_fused(self, x, wts, scales, topk_ids, stream, config: MegaMoEConfig, *, preload=False,
        comb_out=None, shared=None, post_norm=None):
        """``comb_out``: the BF16 rows of the call's own output, holding the shared expert's rows, to which the
        shared_add kernel's combine adds the routed sum (None: the routed kernel, into the combine buffer).
        ``shared`` (with comb_out): (GEMM1 K split, SharedExpertInput or None for a preload, the first rows the
        kernel computes) of a call whose kernel computes those rows itself (Gemm1Knobs.shared_fused).
        ``post_norm``: the post-GEMM2 RMSNorm's (bf16 weight, eps)."""
        sh_kw, sh_args, sh_split = {}, (), 0
        if shared is not None:
            sh_split, sh_in, sh_rows = shared
            k1 = config.gemm1_knobs
            plan = k1.decode_shared if k1.decode else (*k1.shared_fused, *k1.shared_fused_skew)
            sh_kw = {"shared_ksplit": sh_split, "shared_plan": (*plan, *((1,) if k1.shared_comb_tile else ()))}
            sh_tensors = () if sh_in is None else (
                sh_in.x_fp8, sh_in.x_scale, sh_in.gate_up, sh_in.gate_up_scale, sh_in.down, sh_in.down_scale,
                *self._sh_workspace)
            sh_args = (*(tuple(fx.Int64(t.data_ptr()) for t in sh_tensors) or (fx.Int64(0),) * 9), fx.Int32(sh_rows))
        if stream is None:
            stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        elif hasattr(stream, "cuda_stream"):
            stream = fx.Stream(stream.cuda_stream)
        cur_tok = int(x.shape[0])
        if cur_tok > self.mtpr:
            raise ValueError(f"run_tokens={cur_tok} > max_tok_per_rank={self.mtpr}")
        if _decode_quantizes(config.gemm1_knobs.decode, self._a_dtype, shared_add=comb_out is not None):
            x_dtypes, x_cols = (torch.bfloat16,), self.model_dim
        else:
            x_dtypes = (torch.float4_e2m1fn_x2, torch.uint8) if self._a_dtype == "fp4" else (torch.float8_e4m3fn,)
            x_cols = self._a_row_bytes
        if x.dtype not in x_dtypes or not x.is_contiguous():
            raise ValueError(f"x must be contiguous {' or '.join(str(t) for t in x_dtypes)}")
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
        if tuple(scales.shape) != (cur_tok, self._g1_scale_dim):
            # The kernel reads a full row of scales per token.
            raise ValueError(f"scales must have shape ({cur_tok}, {self._g1_scale_dim})")
        norm_args = (0, 0.0)
        if self.post_gemm2_rmsnorm and not preload:
            # Checked by MegaMoEV2._post_norm before the first launch.
            weight, eps = post_norm
            norm_args = (weight.data_ptr(), float(eps))
        if not preload and self._g1_mega is run_mega_moe_large_m:
            # Launch fast path: the launcher and every argument but the inputs and the token count are fixed
            # for a (config, layer slot, weight pointers). Weights may have been reassigned since the last call
            # (see MegaMoEV2's weight attributes), so the pointers are part of the key.
            key = (
                # Avoid hashing the full knob set on every launch of the fixed decode config.
                None if config is self._bf16_decode_config else config,
                self._active_layer_slot, self.w1.data_ptr(), self.w1_scale.data_ptr(),
                self.w2.data_ptr(), self.w2_scale.data_ptr(), comb_out is not None, sh_split, norm_args,
            )
            bound = self._launch_cache.get(key)
            if bound is None:
                if len(self._launch_cache) >= _LAUNCH_CACHE_MAX:
                    # Cached launches hold their W1 tensors; drop the old bindings.
                    self._launch_cache.clear()
                bound = self._launch_cache[key] = self._bind_fused_launch(
                    config, shared_add=comb_out is not None, norm_args=norm_args, **sh_kw)
            launch, head, tail, c_row_nbytes, norm, tile_m = bound
            if comb_out is not None:
                tail = (*tail[:_TAIL_COMB_OUT], fx.Int64(comb_out.data_ptr()), *tail[_TAIL_COMB_OUT + 1:])
            _run_compiled(
                launch, *head, fx.Int32(cur_tok), fx.Int64(x.data_ptr()), fx.Int64(topk_ids.data_ptr()),
                fx.Int64(wts.data_ptr()), fx.Int64(scales.data_ptr()), *tail, fx.Int32(cur_tok), c_row_nbytes,
                fx.Int32(self.rank), *sh_args, *norm, stream,
            )
            self._g1_active_tile_m = tile_m
            return
        op = self._g1_op
        gemm1, fused_kw = self._fused_all_kwargs(cur_tok, config, norm_args)
        if comb_out is not None:
            c_args = list(fused_kw["fused_combine_args"])
            c_args[1] = comb_out.data_ptr()
            fused_kw.update(shared_add=True, fused_combine_args=tuple(c_args), **sh_kw)
            if sh_split:
                fused_kw["sh_args"] = sh_args
        # fmt: off
        self._g1_mega(
            self._g1_out, self._g1_rx, self.w1, self._g1_scale_i32, self.w1_scale,
            op.tile_row_base, op.sorted_expert_ids, op.num_valid, self._g1_osd, fx.Int32(self._g1_nvm),
            fx.Int64(self._g1_disp.data_ptr()), fx.Int32(cur_tok), fx.Int64(x.data_ptr()),
            fx.Int64(topk_ids.data_ptr()), fx.Int64(wts.data_ptr()), fx.Int64(scales.data_ptr()),
            fx.Int64(self._g1_epoch_parity.data_ptr()), fx.Int64(self._g1_epoch_expected.data_ptr()),
            stream, model_dim=self.model_dim, inter_dim=self.inter_dim, rank=self.rank,
            experts_per_rank=self.epr, fuse_npes=self.world_size, fuse_topk=self.topk,
            fuse_cap=self._g1_cap, fuse_mtpr=self.mtpr, fuse_scale_dim=self._g1_scale_dim, num_cu=self._g1_num_cu,
            sort_block_m=gemm1.sort_block_m, tile_n=gemm1.tile_n, tile_k=gemm1.tile_k,
            num_waves=gemm1.num_waves, grid_mult=gemm1.grid_mult, pipe_weights=gemm1.pipe_weights,
            mfma_amajor=gemm1.mfma_amajor, swizzle_a=gemm1.swizzle_a,
            async_a_copy=gemm1.async_a_copy, num_dispatch_cu=gemm1.num_dispatch_cu,
            use_tile_resource=gemm1.use_tile_resource,
            waves_per_eu_hint=gemm1.waves_per_eu_hint, b_nt=gemm1.b_nt,
            work_shards=gemm1.work_shards, payload_chunk_rows=gemm1.payload_chunk_rows,
            payload_min_blocks=config.gemm1_knobs.payload_min_blocks,
            swiglu_limit=self.swiglu_limit, a_dtype=self._a_dtype, preload=preload, **fused_kw)
        # fmt: on
        self._g1_active_tile_m = gemm1.sort_block_m

    def _bind_fused_launch(self, config, shared_add=False, norm_args=(0, 0.0), **sh_kw):
        """(launch, leading args, args after the inputs, combine row stride, norm args, tile_m) of the active
        slot, weights and post-GEMM2 RMSNorm (weight address, eps); the same arguments the _g1_mega call passes."""
        gemm1, fused_kw = self._fused_all_kwargs(0, config, norm_args)
        if shared_add:
            fused_kw.update(shared_add=True, **sh_kw)
        # fmt: off
        launch, fused, _, c_row_nbytes, norm = bind_mega_moe_large_m(
            model_dim=self.model_dim, inter_dim=self.inter_dim,
            experts_per_rank=self.epr, fuse_npes=self.world_size, fuse_topk=self.topk,
            fuse_cap=self._g1_cap, fuse_mtpr=self.mtpr, fuse_scale_dim=self._g1_scale_dim, num_cu=self._g1_num_cu,
            sort_block_m=gemm1.sort_block_m, tile_n=gemm1.tile_n, tile_k=gemm1.tile_k,
            num_waves=gemm1.num_waves, grid_mult=gemm1.grid_mult, pipe_weights=gemm1.pipe_weights,
            mfma_amajor=gemm1.mfma_amajor, swizzle_a=gemm1.swizzle_a,
            async_a_copy=gemm1.async_a_copy, num_dispatch_cu=gemm1.num_dispatch_cu,
            use_tile_resource=gemm1.use_tile_resource,
            waves_per_eu_hint=gemm1.waves_per_eu_hint, b_nt=gemm1.b_nt,
            work_shards=gemm1.work_shards, payload_chunk_rows=gemm1.payload_chunk_rows,
            payload_min_blocks=config.gemm1_knobs.payload_min_blocks,
            swiglu_limit=self.swiglu_limit, a_dtype=self._a_dtype, **fused_kw)
        # fmt: on
        op = self._g1_op
        head = (
            self._g1_out, self._g1_rx, self.w1, self._g1_scale_i32, self.w1_scale,
            op.tile_row_base, op.sorted_expert_ids, op.num_valid, self._g1_osd, fx.Int32(self._g1_nvm),
            fx.Int64(self._g1_disp.data_ptr()),
        )
        tail = (fx.Int64(self._g1_epoch_parity.data_ptr()), fx.Int64(self._g1_epoch_expected.data_ptr()), *fused)
        return launch, head, tail, c_row_nbytes, norm, gemm1.sort_block_m

    def quantize(self, x_bf16):
        if x_bf16.shape[0] == 0:
            # A zero-token rank still joins the persistent protocol, but HIP
            # rejects a zero-grid quant kernel launch.
            return (
                torch.empty((0, self._a_row_bytes), dtype=_dispatch_dtype(self._a_dtype), device=self.dev),
                torch.empty((0, self._g1_scale_dim), dtype=torch.uint8, device=self.dev),
            )
        return per_1x32_mx_quant(x_bf16, quant_mode=self._a_dtype)

    def _run_joint(self, x, scales, wts, topk_ids, run_tokens, stream, slice_output, max_tokens, shared=None,
        post_norm=None):
        if not 0 <= run_tokens <= self.mtpr:
            raise ValueError(f"run_tokens={run_tokens} outside [0, {self.mtpr}]")
        if not run_tokens <= max_tokens <= self.mtpr:
            raise ValueError(f"max_tokens={max_tokens} must be in [{run_tokens}, {self.mtpr}]")
        config = self.launch_config(max_tokens)
        self._active_config = config
        out = comb_out = None
        if shared is not None:
            # The call's own output (slice_output=False: the capacity's rows, those past this rank's undefined),
            # whose rows hold the shared expert's before the combine adds the routed sum: this call's kernel
            # computes the first sh_rows of them (shared_fused), the dense launches ahead of it the others.
            out = torch.empty((run_tokens if slice_output else self.mtpr, self.model_dim), dtype=torch.bfloat16,
                device=self.dev)
            comb_out = out[:run_tokens]
            sh_split = self._shared_fused_split(config, run_tokens)
            sh_rows = self._shared_kernel_rows(config, run_tokens, sh_split) if sh_split else 0
            if sh_rows < run_tokens:
                with torch.cuda.stream(torch_stream(stream)):
                    self._shared_dense(shared, run_tokens, sh_rows, comb_out)
            shared = (sh_split, shared, sh_rows) if sh_split else None
        self._run_fused(
            x, wts, scales, topk_ids, stream, config, comb_out=comb_out, shared=shared, post_norm=post_norm
        )
        if out is not None:
            return out
        out_tok = self.comb_op.combine_output(self.mtpr)
        return out_tok[:run_tokens] if slice_output else out_tok

    def _allocate_fused_counters(self):
        """Rank-local and symmetric counters used only by the fused single-kernel path."""
        nvm = int(self._g1_nvm)
        # Finest GEMM2 BM is 16: sizes below cover every selectable GEMM2/GEMM1 tile pairing.
        self._fused_max_blocks = (nvm + 15) // 16
        # Counters take system-scope atomics, so they live on the (fine-grained) symmetric heap.
        # [0, max_g2_m_blocks): G1 m-tile completion entries; then 8 x 64-byte G2 claim heads.
        self._fused_mtile_ctr_arena = _zeroed_sym(
            (self.state_slots, self._fused_max_blocks + 8 * 16 + _QUANT_FLAGS), torch.int32
        )
        # Per-G2-m-block n-block close counters (self-clearing by the closing block).
        self._fused_comb_mtile_ctr_arena = _zeroed_sym(
            (self.state_slots, self._fused_max_blocks + 16), torch.int32
        )
        # Rank-local FP8 row scales of the GEMM2 m-blocks (Gemm2Knobs.scale_stage) and the return-merge arena
        # (ret_merge), rewritten by every launch before it reads them: one buffer serves every state slot.
        self._fused_scale_stage = None
        k2 = self._select_config(self.mtpr).gemm2_knobs
        if k2.scale_stage or k2.ret_merge:
            specs = [
                dict(large_m_kernel_specs(
                    config, model_dim=self.model_dim, inter_dim=self.inter_dim, topk=self.topk,
                    npes=self.world_size, mtpr=self.mtpr, experts_per_rank=self.epr, num_valid_max=nvm,
                )[0])
                for config in self._bucket_configs
            ]
            nbytes = 0
            if k2.scale_stage:
                nbytes = max(
                    spec["max_g2_m_blocks"] * (self.model_dim // spec["BN"]) * spec["BM"] * 16 for spec in specs
                )
            if nbytes >= _BUFFER_OFFSET_ABI_BYTES:
                raise ValueError("the GEMM2 scale staging buffer exceeds the 32-bit buffer-resource ABI")
            merge = [RetMerge.at(spec["ret_merge"], npes=self.world_size, mtpr=self.mtpr,
                model_dim=self.model_dim, bn=spec["BN"]) for spec in specs if spec.get("ret_merge")]
            if merge:
                # The staged scales, then the return-merge arena (its counters start at zero and end every launch there).
                assert all(m == merge[0] for m in merge) and nbytes <= merge[0].off_done
                self._fused_scale_stage = torch.empty(merge[0].total, dtype=torch.uint8, device=self.dev)
                self._fused_scale_stage[merge[0].off_done : merge[0].off_stage].zero_()
            else:
                self._fused_scale_stage = torch.empty(nbytes, dtype=torch.uint8, device=self.dev)
        self._fused_comb_ctr_arena = _zeroed_sym(
            (self.state_slots, 4), torch.int32
        )
        self._tok_ready_arena = _zeroed_sym(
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

    def _fused_all_kwargs(self, cur_tok: int, config: MegaMoEConfig, norm_args=(0, 0.0)):
        """The gemm1 config plus the GEMM2/Combine specs (hashable) and runtime args."""
        gemm1 = config.gemm1
        inv = self._g2_inv
        if int(self.comb_cfg.combine_token_bytes) != 2 * self.model_dim:
            raise ValueError("the fused combine writes BF16 output rows")
        g2_spec, c_spec = large_m_kernel_specs(
            config, model_dim=self.model_dim, inter_dim=self.inter_dim, topk=self.topk,
            npes=self.world_size, mtpr=self.mtpr, experts_per_rank=self.epr, num_valid_max=int(self._g1_nvm),
            post_norm=self.post_gemm2_rmsnorm, post_norm_zero_centered=self.post_gemm2_rms_zero_centered,
        )
        if dict(g2_spec)["max_g2_m_blocks"] > self._fused_max_blocks:
            raise ValueError("fused counter arena is smaller than the GEMM2 m-block count")
        op = self._g1_op
        comb_op = self.comb_op
        g2_args = (
            self._g1_out.data_ptr(), self._g1_osd.data_ptr(), self.w2.data_ptr(), self.w2_scale.data_ptr(),
            op.sorted_expert_ids.data_ptr(), op.num_valid.data_ptr(),
            self._g1_dispatch_workspace["max_expert_tiles"].data_ptr(), op.srcmap_em.data_ptr(),
            op.wts_em.data_ptr(), op.tile_row_base.data_ptr(), comb_op._p2p_comb_inp.data_ptr(),
            self._fused_comb_mtile_ctr.data_ptr(), self._p2p_tok_ready.data_ptr(),
        )
        assert len(g2_args) == 13
        row_nbytes = int(dict(g2_spec)["comb_inp_nbytes"]) // (int(inv["max_tok"]) * int(inv["topk"]))
        scale_stage = 0
        if config.gemm2_knobs.scale_stage or config.gemm2_knobs.ret_merge:
            scale_stage = self._fused_scale_stage.data_ptr()
        c_args = (
            comb_op.shmem_comb_inp_tok.data_ptr(), comb_op.shmem_comb_out_tok.data_ptr(),
            self._tok_ready.data_ptr(), self._fused_comb_ctr.data_ptr(), scale_stage, int(norm_args[0]),
            float(norm_args[1]), int(cur_tok), row_nbytes,
        )
        kw = {
            "gemm2_knobs": g2_spec,
            "fused_args": (self._fused_mtile_ctr.data_ptr(), *g2_args),
            "fused_combine": c_spec,
            "fused_combine_args": c_args,
            "fused_g2_chunk": LARGE_M_G2_CHUNK.get((self.model_dim, self.inter_dim), LARGE_M_G2_CHUNK_DEFAULT),
            **self._act_kw,
            "w1_gate_up_separated": self.w1_gate_up_separated,
        }
        return gemm1, kw

    def _shared_limits(self) -> dict:
        """shared_in_limit_violation's arguments of this runtime's kernel (the large-input one)."""
        return {"model_dim": self.model_dim, "inter_dim": self.inter_dim, "act": self.act,
            "swiglu_limit": self.swiglu_limit, "large_input": True}

    def shared_in_violation(self) -> str | None:
        """The limit of the in-kernel shared expert this runtime breaks (shared_in_limit_violation), None if none."""
        return shared_in_limit_violation(**self._shared_limits())

    def prepare_shared_in(self) -> None:
        """Make this runtime serve forward(shared_in=), once: allocate the workspace of the shared_fused configs'
        kernels (rank-local: the sync words and the shared expert's activation, in m-tiles of up to 128 rows) and have
        preload_aot_bundle() load the shared_in kernels too. A forward with shared_in calls it; inside a graph capture
        it cannot allocate (RuntimeError). ValueError past shared_in_limit_violation's limits."""
        if self._shared_ready:
            return
        violation = self.shared_in_violation()
        if violation is not None:
            raise ValueError(f"shared_in: {violation}")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("shared_in is first used inside a graph capture: call prepare_shared_in() before it")
        if any(c.gemm1_knobs.shared_fused for c in self._bucket_configs):
            sh_rows = ceildiv(self.mtpr, max(_SH_TILE_ROWS)) * max(_SH_TILE_ROWS)
            self._sh_workspace = (
                torch.zeros(_sh_tile_done(self.mtpr) + sh_rows // min(_SH_TILE_ROWS), dtype=torch.int32,
                    device=self.dev),
                torch.zeros(sh_rows * self.inter_dim, dtype=torch.uint8, device=self.dev),
                torch.zeros(sh_rows * self.inter_dim // 32, dtype=torch.uint8, device=self.dev),
            )
            # The launches may run on another stream than the one that zeroed the workspace.
            torch.cuda.synchronize()
        self._shared_ready = True

    def preload_aot_bundle(self):
        """Load the quant and persistent kernels without GPU dispatch (after prepare_shared_in(): also the shared_in
        calls' kernels)."""
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        # Two rows: a unit dimension would record a stride signature real inputs never match.
        rows = 2
        x_bf16 = torch.empty((rows, self.model_dim), dtype=torch.bfloat16, device=self.dev)
        x_q = torch.empty((rows, self._a_row_bytes), dtype=self._quant_dtype, device=self.dev)
        scales = torch.empty((rows, self._g1_scale_dim), dtype=torch.uint8, device=self.dev)
        quant_blocks = (rows * self._g1_scale_dim + 63) // 64
        _preload_compiled(
            _get_quant_launcher(self.model_dim, self._a_dtype), x_bf16, x_q, scales, rows, quant_blocks, stream
        )
        wts = torch.empty((rows, self.topk), dtype=torch.float32, device=self.dev)
        topk_ids = torch.empty((rows, self.topk), dtype=torch.int32, device=self.dev)
        shared = self._shared_ready
        if shared:
            # The MXFP8 quant of the shared expert's SiLU-mul rows (shared_in's dense launches).
            mid = torch.empty((rows, self.inter_dim), dtype=torch.bfloat16, device=self.dev)
            mid_q = torch.empty((rows, self.inter_dim), dtype=torch.float8_e4m3fn, device=self.dev)
            mid_scales = torch.empty((rows, self.inter_dim // 32), dtype=torch.uint8, device=self.dev)
            _preload_compiled(
                _get_quant_launcher(self.inter_dim, "fp8"), mid, mid_q, mid_scales, rows,
                (rows * self.inter_dim // 32 + 63) // 64, stream,
            )
        for config in self._bucket_configs:
            decode = config.gemm1_knobs.decode
            x_in = x_bf16 if decode else x_q
            self._run_fused(x_in, wts, scales, topk_ids, stream, config, preload=True)
            if shared:
                # The shared_in calls' kernel (shared_add), and with shared_fused its variants of each K split.
                x_sh = x_bf16 if _decode_quantizes(decode, self._a_dtype, shared_add=True) else x_q
                self._run_fused(x_sh, wts, scales, topk_ids, stream, config, preload=True, comb_out=x_bf16)
                if config.gemm1_knobs.shared_fused:
                    for sh_split in shared_ksplits(self.model_dim, LARGE_SHARED_KSPLITS):
                        self._run_fused(x_sh, wts, scales, topk_ids, stream, config, preload=True,
                            comb_out=x_bf16, shared=(sh_split, None, 0))

    def forward(self, x_bf16, wts, topk_ids, *, max_tokens, stream=None, slice_output=True, shared_in=None,
        post_norm=None):
        """``max_tokens``: the call's row count on its largest EP rank, identical on every rank; it selects the
        launch config. ``post_norm``: the post-GEMM2 RMSNorm's (bf16 weight, eps).

        ``shared_in``: a weights.SharedExpertInput (ValueError past its limits, shared_in_limit_violation). The
        output is then a new tensor of this rank's rows (slice_output=False: of the capacity's), ``routed +
        shared``: with Gemm1Knobs.shared_fused the persistent kernel computes the shared expert's rows itself
        (_shared_fused_split, _shared_kernel_rows), the dense launches ahead of it on the launch stream the
        others, and its combine adds the routed sum (the normalized one under ``post_norm``). With an FP8 route
        the kernel reads ``shared_in``'s MXFP8 rows of x (the same bits as its own quant) instead of quantizing x
        again; an FP4 route quantizes x. A rank without rows has none to add."""
        run_tokens = check_forward_inputs(
            x_bf16, wts, topk_ids, max_rows=self.mtpr, model_dim=self.model_dim, topk=self.topk, device=self.dev
        )
        if shared_in is not None:
            violation = shared_in.violation(run_tokens, **self._shared_limits(), device=self.dev)
            if violation is not None:
                raise ValueError(f"shared_in: {violation}")
            self.prepare_shared_in()
        # Empty ranks still join the routed launch, without a shared expert or a zero-grid quant launch.
        shared = shared_in if run_tokens else None
        if shared is not None and self._a_dtype == "fp8":
            x = shared.x_fp8.view(torch.float8_e4m3fn).view(run_tokens, self.model_dim)
            scales = shared.x_scale.view(torch.uint8).view(run_tokens, self._g1_scale_dim)
        else:
            # Both quantizers write to the same runtime buffers. Only the standalone one needs a launch here.
            scales = self._quant_scale[:run_tokens]
            if self.launch_config(max_tokens).gemm1_knobs.decode:
                x = x_bf16
            else:
                x = self._quant_x[:run_tokens]
                if run_tokens:
                    with torch.cuda.stream(torch_stream(stream)):
                        per_1x32_mx_quant(x_bf16, quant_mode=self._a_dtype, out=(x, scales))
        return self._run_joint(x, scales, wts, topk_ids, run_tokens, stream, slice_output, max_tokens,
            shared=shared, post_norm=post_norm)

    def _shared_fused_split(self, config, tokens: int) -> int:
        """The GEMM1 K split (LARGE_SHARED_KSPLITS, dense_gate_up_ksplit) with which ``config``'s kernel computes the
        shared expert of a ``tokens``-row call (Gemm1Knobs.shared_fused); 0: the config runs the dense launches."""
        if not config.gemm1_knobs.shared_fused:
            return 0
        return dense_gate_up_ksplit(tokens, self.model_dim, self.inter_dim, LARGE_SHARED_KSPLITS)

    def _shared_kernel_rows(self, config, tokens: int, split: int) -> int:
        """The first rows of a ``tokens``-row shared_in call whose shared expert the kernel computes (whole m-tiles,
        Gemm1Knobs.shared_kernel_16ths of the call); the dense launches compute the others, in the same
        summation order (else the kernel takes every row)."""
        part = int(config.gemm1_knobs.shared_kernel_16ths)
        tile = int(config.gemm1_knobs.shared_fused[0])
        rows = (tokens * part // 16) // tile * tile
        if part >= 16 or rows <= 0:
            return tokens
        if dense_gate_up_ksplit(tokens - rows, self.model_dim, self.inter_dim, LARGE_SHARED_KSPLITS) != split:
            return tokens
        return rows

    def _shared_dense(self, shared, rows, start, out):
        """The shared expert's dense launches, the model's own: group-32 MXFP8 gate_up GEMM on (16, 16)-
        preshuffled weights, clamped SiLU-mul, MXFP8 quant, down GEMM; the BF16 rows from ``start`` of the call's
        ``rows`` into those rows of ``out``."""
        from aiter import silu_and_mul
        from aiter.ops.gemm_op_a8w8 import (
            gemm_a8w8_blockscale,
            gemm_a8w8_blockscale_bpreshuffle,
        )

        f8, e8 = torch.float8_e4m3fn, dtypes.fp8_e8m0
        x_q = shared.x_fp8.view(f8).view(rows, self.model_dim)[start:]
        x_scale = shared.x_scale.view(e8).view(rows, self.model_dim // 32)[start:]
        rows -= start
        gate_up = gemm_a8w8_blockscale(
            x_q, shared.gate_up.view(f8).view(2 * self.inter_dim, self.model_dim), x_scale,
            shared.gate_up_scale.view(e8).view(2 * self.inter_dim // 32, self.model_dim // 32),
            dtype=torch.bfloat16, isBpreshuffled=True)
        mid = torch.empty((rows, self.inter_dim), dtype=torch.bfloat16, device=self.dev)
        silu_and_mul(mid, gate_up, self.swiglu_limit)
        mid_q, mid_scale = per_1x32_mx_quant(mid, quant_mode="fp8")
        gemm_a8w8_blockscale_bpreshuffle(
            mid_q, shared.down.view(f8).view(self.model_dim, self.inter_dim), mid_scale.view(e8),
            shared.down_scale.view(e8).view(self.model_dim // 32, self.inter_dim // 32),
            dtype=torch.bfloat16, out=out[start:])

    __call__ = forward

    def _build_gemm2_invariants(self):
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
