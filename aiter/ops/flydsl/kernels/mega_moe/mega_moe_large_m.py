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

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.shmem as ms
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8, ds_bpermute
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.aot_launch import aot_factory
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
from ..mxfp4_gemm_common import kStages, lds_typed_ptr
from ..tensor_shim import (
    _preload_compiled,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
    torch_stream,
)
from .dispatch import _increment_i32, _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .gemm1 import _LdsF32View, build_fused_gemm1
from .gemm2 import (
    _resolve_g2_knobs,
    a_scale_lds_rounds,
    gemm2_compute_v2,
    issue_a_fold_rows_dt,
    issue_a_load_lds_dt,
    issue_a_scale_lds_dt,
)
from .mega_moe_config import (
    FUSED_QUANTS,
    LARGE_M_MIN_TOKENS,
    LARGE_M_MTPRS,
    MegaMoEConfig,
    fused_layout_supported,
    fused_quant,
    large_m_buckets,
    large_m_runtime_knobs,
    select_fused_config,
)
from .mega_moe_fused_gemm import (
    AddrBuffer,
    load_at,
    store_at,
)
from .mega_moe_stage1 import (
    _dispatch_dtype,
    _validate_dispatch_capacity,
    stage1_output_buffers,
)
from .mega_moe_stage2 import (
    _SC0_SC1_CACHE,
    Stage2Meta,
    _stage2_lds_bytes,
    p2p_scatter_epilog,
    pre_reduce_send,
    stage2_p2p_row_nbytes,
)

__all__ = ["LargeMRuntime"]
from .quant import _get_launcher as _get_quant_launcher
from .quant import per_1x32_mx_quant
from .weights import (
    check_bindable,
    check_forward_inputs,
    contiguous_weights,
    weight_spec,
)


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
    # ret_sdma: this rank's SDMA-return table (RetSlot i64 words); 0 without the knob.
    RET = 51
    # ordered_claim: the m-tile GEMM1 claims at each claim position (the plan's arrival order within an expert).
    TILE_ORDER = 52
    # g2_pre: the rank-local BF16 rows of pre-reduced routes ((npes - 1) * mtpr * topk rows of model_dim) and one
    # arrival word per (peer, token) of them (count | top-k slot mask << 8, reset by the token's last route).
    PRE_STAGE = 53
    PRE_PAIR_CTR = 54


DISPATCH_TABLE_SIZE = max(DispatchSlot) + 1


class RetSlot(IntEnum):
    """i64 words of the SDMA-return table (FusedStage2Knobs.ret_sdma), all rank-local values."""

    DEVCOMM = 0  # MORI CCO device communicator
    PEER_BASES = 1  # i64[npes]: every rank's arena base as mapped here
    STAGE = 2  # this rank's staging rows (sorted position major)
    RECV = 3  # this rank's receive regions, one of REGION bytes per sender
    OFF_RECV = 4  # arena offset of the receive regions
    REGION = 5  # bytes of one sender's receive region
    SCRATCH = 6  # this rank's scratch lines (64 B per rank, then the dummy puts' source)
    OFF_SCRATCH = 7  # arena offset of the scratch lines
    CONS = 8  # i32[npes]: per-sender signal count at this launch's start (advanced in place)
    DESC = 9  # i32 descriptor / state words (ret_desc_layout)
    INV = 10  # i32[mtpr * topk]: route -> histogram slot in its (source, expert) rows
    OPFX = 11  # i32[experts]: this rank's routes to the earlier experts of the same destination rank


RET_TABLE_SIZE = max(RetSlot) + 1
# The SDMA queue the return puts use (of RET_QUEUES per peer).
RET_QUEUES, RET_Q = 2, 1


def ret_desc_layout(npes, epr):
    """Word offsets of the ret_sdma descriptor buffer: per (local expert, source) [base row, rows, destination
    row, -]; per local expert the m-blocks that close and the count closed so far; the poster's claim word, the
    next expert to send and the count of CTAs that finished the Combine (each on its own 64-byte line)."""
    put = 0
    nclose = put + epr * npes * 4
    cnt = nclose + epr
    claim = (cnt + epr + 15) // 16 * 16
    return {"put": put, "nclose": nclose, "cnt": cnt, "claim": claim, "next": claim + 16, "cdone": claim + 32,
        "nchunk": claim + 48,
        # ret_debug: the m-blocks closed so far, and that count at the post of each of a peer's first 512 puts.
        # "early" (ret_debug bit 1) is set by the host from the first captured launch on.
        "closed": claim + 64, "early": claim + 72, "prof": claim + 80, "prof_n": 512, "words": claim + 80 + npes * 512}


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
):
    local_hist = AddrBuffer(addr_local_hist)
    chunk_counts = AddrBuffer(addr_chunk_counts)
    block_counts = AddrBuffer(addr_block_counts)
    active_payload_blocks = fx.Int32(0)
    max_blocks = fx.Int32(dispatch_blocks // fz_npes)
    if const_expr(payload_max_blocks > 0):
        # A hot expert's chunks then leave in order, a few at a time, so its first m-tiles are complete early
        # (one producer per chunk sends them all at once: the first tile is ready when the last one is).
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
            chunks = (chunks > fx.Int32(4)).select(chunks, fx.Int32(4))
            store_at(chunks, chunk_counts, fx.Int32(destination))
            active_blocks = chunks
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
    ret=None,
    a_tile_order=None,
):
    """emit_dispatch_plan's per-expert plan for wave `wave`'s slice of the local experts.

    a_tile_order (ordered_claim): also writes the m-tile of every claim position. An expert's sorted rows are its
    sources' buckets one after the other while the ordered row senders of every source walk their buckets together,
    so the expert's tiles complete round-robin over the sources: an expert of at least 8 tiles is claimed in that
    order (tile a of each source's run of tiles in turn), a smaller one in index order.

    ret = (descriptor address, GEMM2 BM, GEMM2 fold rows) (ret_sdma): also writes each expert's return puts
    (sorted base row, rows and dense destination row per source) and the count of its m-blocks that close.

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
        tag_index += [
            fx.Int32(source * fz_epr) + slice_safe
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
            load_at(AddrBuffer(p_mb), fx.Int32(source), fx.Int64, 1)
            for source in range(fz_npes)
        ]
    row_carry = fx.Int32(0)
    row_total = fx.Int32(0)
    max_expert_tiles = fx.Int32(0)
    # ret: rows of each source in the experts before this wave's slice.
    ret_carry = [fx.Int32(0) for _ in range(fz_npes)] if ret is not None else None
    for expert_chunk in range_constexpr((fz_epr + 63) // 64):
        local_expert = fx.Int32(expert_chunk * 64) + lane
        valid_expert = local_expert < fx.Int32(fz_epr)
        chunk_counts, total_count = _expert_counts(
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
        if const_expr(ret is not None):
            for source in range_constexpr(fz_npes):
                before_source = (local_expert < slice_begin).select(chunk_counts[source], fx.Int32(0))
                ret_carry[source] = ret_carry[source] + fx.Int32(
                    fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(before_source, lane), 63)
                )
        row_total = row_total + fx.Int32(
            fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(padded_rows, lane), 63)
        )
        chunk_max = _wave_reduce_max_i32(num_tiles, lane)
        max_expert_tiles = (chunk_max > max_expert_tiles).select(
            chunk_max, max_expert_tiles
        )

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
    if const_expr(ret is not None):
        ret_layout = ret_desc_layout(fz_npes, fz_epr)
        # dst(e, s): the source's rows in this rank's earlier experts (invalid lanes count 0 rows).
        ret_dst = [
            ret_carry[source] + _wave_inclusive_scan_i32(source_counts[source], lane) - source_counts[source]
            for source in range(fz_npes)
        ]
    for source in range_constexpr(fz_npes):
        if valid_expert:
            if const_expr(hoist_loads):
                remote_my_base = remote_bases[source]
            else:
                remote_my_base = load_at(
                    AddrBuffer(p_mb), fx.Int32(source), fx.Int64, 1
                )
            store_at(local_row_base + sender_prefix, AddrBuffer(remote_my_base), ge)
            if const_expr(ret is not None):
                ret_word = fx.Int32(ret_layout["put"]) + (local_expert * fx.Int32(fz_npes) + fx.Int32(source)) * fx.Int32(4)
                store_at(local_row_base + sender_prefix, AddrBuffer(ret[0]), ret_word)
                store_at(source_counts[source], AddrBuffer(ret[0]), ret_word + fx.Int32(1))
                store_at(ret_dst[source], AddrBuffer(ret[0]), ret_word + fx.Int32(2))
                # Word 3: what turns a sorted row of this run into its dense row of the source's staging region.
                store_at(ret_dst[source] - (local_row_base + sender_prefix), AddrBuffer(ret[0]), ret_word + fx.Int32(3))
        sender_prefix = sender_prefix + source_counts[source]

    if valid_expert:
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
                # Run s holds the tiles whose first row is of source s (run 0 also the expert's first tile).
                run_starts = [fx.Int32(0)]
                run_prefix = fx.Int32(0)
                for source in range_constexpr(fz_npes - 1):
                    run_prefix = run_prefix + source_counts[source]
                    run_start = (run_prefix + fx.Int32(fz_tile_m - 1)) // tile_m
                    run_starts.append((run_start < num_tiles).select(run_start, num_tiles))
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
                    position = position + ((run_tiles > depth) & (fx.Int32(source) < run_index)).select(
                        fx.Int32(1), fx.Int32(0))
                position = (num_tiles >= fx.Int32(8)).select(position, tile)
                store_at(tile_index, AddrBuffer(a_tile_order), base_tile + position)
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
        if const_expr(ret is not None):
            # The m-blocks of the expert that close: those with a real first row (g2_skip_pad), less a tail of at
            # most ret[2] rows behind another m-block, which its predecessor runs (g2_fold).
            ret_blocks = (total_count + fx.Int32(ret[1] - 1)) // fx.Int32(ret[1])
            if const_expr(ret[2] > 0):
                ret_tail = total_count - (ret_blocks - fx.Int32(1)) * fx.Int32(ret[1])
                ret_blocks = ((ret_blocks > fx.Int32(1)) & (ret_tail <= fx.Int32(ret[2]))).select(
                    ret_blocks - fx.Int32(1), ret_blocks)
            store_at(ret_blocks, AddrBuffer(ret[0]), fx.Int32(ret_layout["nclose"]) + local_expert)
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
        store_at(fx.Int32(0), AddrBuffer(a_ready_tail), fx.Int32(0))
        store_at(ready_order, AddrBuffer(a_ready_tail), fx.Int32(1))


# fmt: off
@flyc.jit
def emit_dispatch_plan(
    *, num_waves, fz_npes, fz_epr, fz_mtpr, rank, fz_tile_m, fz_total_experts, addr_disp, parity, expected,
    dispatch_blocks, payload_chunk_rows, payload_min_blocks=0, parallel_plan=False, g2_skip_bm=0, g2_fold_mark=0,
    lean_plan=False, tag_counts=False, bucket_pairs=False, payload_small=None, ret=None, payload_max_blocks=0,
    ordered_rows=False, ordered_claim=False,
):
# fmt: on
    """Build a destination-owned compact plan in one producer-only CTA.

    ret = (descriptor address, opfx address, GEMM2 BM, GEMM2 fold rows) (ret_sdma, parallel plan): the plan also
    writes the return-put descriptors (_plan_expert_slice) and this rank's per-destination route prefix (opfx).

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
    if const_expr(ordered_rows):
        assert bucket_pairs
        emit_ordered_counts(fz_total_experts=fz_total_experts, fz_npes=fz_npes, addr_disp=addr_disp, parity=parity,
            expected=expected)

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
                payload_small=payload_small, payload_max_blocks=payload_max_blocks,
            )
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        comm_ops.fence_agent_release()

    # Transpose the source histogram into each destination's count matrix.
    assert not tag_counts or fz_mtpr < (1 << 16), "a tagged count word holds 16-bit counts"
    for ge in range(gtid, fz_total_experts, gnt):
        destination = ge // fx.Int32(fz_epr)
        local_expert = ge - destination * fx.Int32(fz_epr)
        remote_row = load_at(AddrBuffer(p_bc), destination, fx.Int64, 1) + fx.Int64(rank * fx.Int32(fz_epr * 4))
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
                payload_small=payload_small, payload_max_blocks=payload_max_blocks,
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
        if const_expr(ret is not None):
            # opfx[ge]: this rank's routes to the experts before ge on ge's rank, i.e. the row of ge's first route
            # in the region that rank's return puts fill. Read from the histogram before the pair order is
            # published (the payload zeroes it afterwards); written through, the Combine loads bypass the caches.
            for destination in range_constexpr(fz_npes):
                opfx_carry = fx.Int32(0)
                for expert_chunk in range_constexpr((fz_epr + 63) // 64):
                    opfx_expert = fx.Int32(expert_chunk * 64) + lane
                    opfx_valid = opfx_expert < fx.Int32(fz_epr)
                    opfx_ge = fx.Int32(destination * fz_epr) + opfx_valid.select(opfx_expert, fx.Int32(0))
                    opfx_count = opfx_valid.select(load_at(r_lh, opfx_ge, fx.Int32, 1), fx.Int32(0))
                    opfx_scan = _wave_inclusive_scan_i32(opfx_count, lane)
                    if opfx_valid:
                        store_at(opfx_carry + opfx_scan - opfx_count, AddrBuffer(ret[1]), opfx_ge, _SC0_SC1_CACHE)
                    opfx_carry = opfx_carry + fx.Int32(fx.rocdl.readlane(T.i32, opfx_scan, 63))
                if lane == fx.Int32(0):
                    # This rank's routes to the destination, past the per-expert prefixes (the launch's put count).
                    store_at(opfx_carry, AddrBuffer(ret[1]), fx.Int32(fz_total_experts + destination), _SC0_SC1_CACHE)
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        comm_ops.fence_agent_release()
        if lane == fx.Int32(0):
            # bucket_pairs: the pair order was complete at group_done (each producer wrote its bucket entries
            # through before its RMW, emit_dispatch_hist), so the producers only wait for the geometry above.
            comm_ops.store_i32_system(a_pair_order_ready if bucket_pairs else a_pair_ready, parity, expected)


    assert ret is None or parallel_plan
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
            "fz_tile_m": fz_tile_m, "payload_chunk_rows": payload_chunk_rows, "g2_skip_bm": g2_skip_bm,
            "g2_fold_mark": g2_fold_mark, "hoist_loads": lean_plan,
            "count_tag": _count_tag(expected, parity, fz_npes) if tag_counts else None,
            "ret": None if ret is None else (ret[0], ret[2], ret[3]),
            "a_tile_order": dp(DispatchSlot.TILE_ORDER) if ordered_claim else None}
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
    producer_slot, bucket_cap, addr_inv=None):
# fmt: on
    """The payload producers' bucket-pair histogram and group_done RMW, run before the launch gate.

    addr_inv (ret_sdma): also records each route's histogram slot, its position in its (source, expert) rows.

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
    for route in range(group_tid, i32_cur_tok * fx.Int32(fz_k), group_threads):
        expert = load_at(r_idx, route, fx.Int32, 1)
        if (expert >= fx.Int32(0)) & (expert < fx.Int32(fz_total_experts)):
            slot = fx.Int32(comm_ops.atomic_add_agent(a_local_hist + fx.Int64(expert) * fx.Int64(4), fx.Int32(1)))
            # Written through: no L2 writeback (release) before group_done.
            store_at(route, r_pair, expert * fx.Int32(bucket_cap) + slot, _SC0_SC1_CACHE)
            if const_expr(addr_inv is not None):
                # Written through as well: the Combine reads it past the caches.
                store_at(slot, AddrBuffer(addr_inv), route, _SC0_SC1_CACHE)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if fx.thread_idx.x == fx.Int32(0):
        comm_ops.atomic_add_agent(load_at(rdisp, fx.Int32(int(DispatchSlot.GROUP_DONE)), fx.Int64, 1), fx.Int32(1))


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
    presend_experts, presend_limit=None, fz_unit_i32=4,
):
# fmt: on
    """Dedup rows, before the plan: send every token row whose lowest expert at a destination is one of that
    destination's first presend_experts local experts (the first payload round), then stamp its arrival.
    presend_limit: a runtime expert count used in place of presend_experts.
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
    row_blocks = fz_n_i32 // (64 * fz_unit_i32)
    assert row_blocks * 64 * fz_unit_i32 == fz_n_i32, "a token row must tile by 64-lane column blocks"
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
        if lowest < (fx.Int32(presend_experts) if presend_limit is None else presend_limit):
            source_row = _token_row(addr_in_tok + fx.Int64(token) * fx.Int64(fz_nbytes), fz_unit_i32)
            row_values = [buf_copy_load(source_row, lane + fx.Int32(c * 64), unit_elems=fz_unit_i32)
                for c in range_constexpr(row_blocks)]
            if const_expr(fz_enable_scales):
                row_values.append(load_at(r_sc, token * fx.Int32(fz_scale_n_i32)
                    + lane * fx.Int32(4), fx.Int32, 4, mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32)))
            token_row = rank * fx.Int32(fz_mtpr) + token
            destination_row = _token_row(ptr_buf_tensor(p_rx, fx.Int64)[destination]
                + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
            for c in range_constexpr(row_blocks):
                buf_copy_store(destination_row, lane + fx.Int32(c * 64), row_values[c], unit_elems=fz_unit_i32)
            if const_expr(fz_enable_scales):  # noqa: SIM102
                if lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32):
                    store_at(row_values[-1], AddrBuffer(load_at(AddrBuffer(p_sc), destination, fx.Int64, 1)),
                        token_row * fx.Int32(fz_scale_n_i32) + lane * fx.Int32(4))
            # The row's peer stores (uncached symmetric heap) completed before the stamp is issued.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if lane == fx.Int32(0):
                store_at(payload_epoch, AddrBuffer(load_at(AddrBuffer(p_row_arrived), destination, fx.Int64, 1)),
                    token_row)


# Bucket slots of one ordered-row claim (per destination); a sender CTA resolves one claim per destination at once.
# The slots in flight (senders x claim) bound how far a destination's rows arrive out of order: 4, 8 and 16 measured
# the same with 63 senders, 128 lost the order (every chunk of a hot expert in flight at once).
ORDERED_CHUNK_ROWS = 8
# A sender CTA copies its listed rows once it has this many (two per wave) or nothing is left to claim.
ORDERED_FLUSH_ROWS = 16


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
    row_blocks = fz_n_i32 // (64 * fz_unit_i32)
    assert row_blocks * 64 * fz_unit_i32 == fz_n_i32, "a token row must tile by 64-lane column blocks"
    r_sc = AddrBuffer(addr_in_sc, fx.Int32(fz_mtpr * fz_scale_n_i32 * 4))
    payload_epoch = (expected // fx.Int32(fz_npes)) * fx.Int32(2) - parity
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    # LDS words (the pool is idle here): 4 the sent-row count, 8.. each destination's expert cursor, 16.. / 20.. /
    # 24.. each destination's claimed expert (-1: none), first slot and end slot, 32.. the sent rows.
    lds_words = fx.recast_iter(fx.Int32, lds_pool_ptr)
    send_cnt = lds_words + 4
    send_slots = lds_words + 32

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
        if tid == fx.Int32(0):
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
                    # A hint only: a late lower store makes a sender retry spent experts.
                    store_at(expert, AddrBuffer(hint_addr), fx.Int32(0), _SC0_SC1_CACHE)
                _put(16 + d, claimed)
                _put(20 + d, begin)
                _put(24 + d, end)
        fx.barrier()
        destination = tid & fx.Int32(fz_npes - 1)
        claimed = fx.Int32(fx.ptr_load(lds_words + 16 + destination, result_type=T.i32))
        slot = fx.Int32(fx.ptr_load(lds_words + 20 + destination, result_type=T.i32)) + tid // fx.Int32(fz_npes)
        slot_end = fx.Int32(fx.ptr_load(lds_words + 24 + destination, result_type=T.i32))
        any_claim = fx.Int32(-1)
        for d in range_constexpr(fz_npes):
            other_claim = fx.Int32(fx.ptr_load(lds_words + (16 + d), result_type=T.i32))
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
        # Rows collect over the claim rounds until every wave has a pair to copy (few slots of a late expert own a row).
        listed = fx.Int32(fx.rocdl.readfirstlane(T.i32, send_cnt[0]))
        flush = (listed >= fx.Int32(ORDERED_FLUSH_ROWS)) | ~active
        num_sent = flush.select(listed, fx.Int32(0))
        if flush & (tid == fx.Int32(0)):
            _put(4, fx.Int32(0))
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
            # The rows' peer stores (uncached symmetric heap) completed before the stamps are issued.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            if lane == fx.Int32(0):
                _stamp_row(entries[0])
                if has_second:
                    _stamp_row(entries[1])
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()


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


def _pre_pair_info(addr_in_idx, source_token, topk_slot, expert, *, fz_k, fz_epr, fz_total_experts):
    """(_first_route_to, info) of a route: info = the token's route count to the expert's rank | the lowest top-k
    slot among them << 4, the low weight bits of p2p_scatter_epilog's pre_stage."""
    first = fx.Int32(1) == fx.Int32(1)
    count = fx.Int32(0)
    low_slot = fx.Int32(fz_k)
    destination = expert // fx.Int32(fz_epr)
    for j in range_constexpr(fz_k):
        other = load_at(AddrBuffer(addr_in_idx), source_token * fx.Int32(fz_k) + fx.Int32(j), fx.Int32, 1)
        same = (other >= fx.Int32(0)) & (other < fx.Int32(fz_total_experts)) & (
            other // fx.Int32(fz_epr) == destination)
        earlier = (other < expert) | ((other == expert) & (fx.Int32(j) < topk_slot))
        first = first & ~(same & earlier)
        count = count + same.select(fx.Int32(1), fx.Int32(0))
        low_slot = (same & (low_slot == fx.Int32(fz_k))).select(fx.Int32(j), low_slot)
    return first, count | (low_slot << fx.Int32(4))


# fmt: off
@flyc.jit
def emit_dispatch_payload(
    *, num_waves, fz_epr, fz_k, fz_mtpr, rank, fz_total_experts, fz_nbytes, fz_n_i32, fz_safe_end_i32,
    fz_scale_n_i32, fz_enable_scales, addr_disp, addr_in_tok, addr_in_wts, addr_in_sc, dispatch_blocks,
    producer_slot, parity, expected, producers_per_destination, chunks_per_destination, payload_chunk_rows,
    dedup=False, addr_in_idx=None, merge_release=False, skip_payload_ready=False, chunk_release=True,
    batch_rows=False, lds_pool_ptr=None, presend_experts=0, bucket_pairs=False, presend_limit=None,
    hoist_peer=False, fz_unit_i32=4, pre_info=False,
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

    hoist_peer: the destination's rows per tile (set before its launch handshake) is read before the plan wait and its
    ready-order flag once after it, instead of after the wait and in every chunk publish (two XGMI reads off the
    first chunk's path).

    pre_info (batch_rows): a route's weight carries _pre_pair_info's info in its low 8 bits.
    """
    assert merge_release or chunk_release
    assert not pre_info or (batch_rows and fz_k <= 8)
    assert dedup == batch_rows
    assert not presend_experts or batch_rows
    if const_expr(batch_rows):
        row_blocks = fz_n_i32 // (64 * fz_unit_i32)
        assert payload_chunk_rows <= num_waves * 64 and row_blocks * 64 * fz_unit_i32 == fz_n_i32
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
    if const_expr(hoist_peer):
        destination_ready_rows = fx.Int32(0)
        destination_ready_order = fx.Int32(0)
        if tid == fx.Int32(0):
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
            if const_expr(bucket_pairs):
                source_base_lane = ge * fx.Int32(fz_mtpr)
            else:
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
                if const_expr(pre_info):
                    send, pair_info = _pre_pair_info(addr_in_idx, source_token, topk_slot, ge, fz_k=fz_k,
                        fz_epr=fz_epr, fz_total_experts=fz_total_experts)
                else:
                    send = _first_route_to(addr_in_idx, source_token, topk_slot, ge, fz_k=fz_k, fz_epr=fz_epr,
                        fz_total_experts=fz_total_experts)
                if const_expr(presend_experts > 0):
                    send = send & (local_expert >= (
                        fx.Int32(presend_experts) if presend_limit is None else presend_limit))
                source_encoding = (rank * fx.Int32(fz_mtpr) + source_token) | (topk_slot << fx.Int32(24))
                weight_bits = fx.Vector.from_elements([weight], fx.Float32).bitcast(fx.Int32)[0]
                if const_expr(pre_info):
                    weight_bits = (fx.Int32(weight_bits) & fx.Int32(~0xFF)) | pair_info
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
                    if const_expr(fz_enable_scales):
                        row_values.append(load_at(r_sc, token * fx.Int32(fz_scale_n_i32)
                            + lane * fx.Int32(4), fx.Int32, 4, mask=lane * fx.Int32(4) < fx.Int32(fz_scale_n_i32)))
                    values.append(row_values)

                def _store_row(token, row_values):
                    token_row = rank * fx.Int32(fz_mtpr) + token
                    destination_row = _token_row(token_remote + fx.Int64(token_row) * fx.Int64(fz_nbytes), fz_unit_i32)
                    for c in range_constexpr(row_blocks):
                        buf_copy_store(destination_row, lane + fx.Int32(c * 64), row_values[c], unit_elems=fz_unit_i32)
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
# The staged pre-reduced rows are other CUs' written-through stores: their loads go past this CU's caches.
_PRE_LOAD_CACHE = 19


# fmt: off
def derive_stage2_emit_constants(*, model_dim, topk, npes, max_tok, experts, BM, BN, BK, NW=4,
    a_dtype="fp8", recv_cap=None, comb_inp_nbytes=None, g2_bf16_lds=False, p2p_quant_type="none",
    publish=False, meta_rows=None, pre_list=False):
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
    if p2p_quant_type == "fp8_blockwise_1x32" and g2_bf16_lds:
        raise ValueError("fp8_blockwise_1x32 requires f32 CShuffle input (g2_bf16_lds=False)")
    if (BN // NW) // 16 >= 2 and ((BN // NW) // 16) % 2 != 0:
        raise ValueError(f"per-wave subblock count must be even (BN={BN}, NW={NW})")
    is_f8 = a_dtype == "fp8"
    aStages = kStages + 1
    KH_TILE_A = BK // (1 if is_f8 else 2)
    compute_lds_bytes = _stage2_lds_bytes(BM, BN, BK, a_dtype, aStages, g2_bf16_lds)
    meta_rows = BM if meta_rows is None else int(meta_rows)
    lds_packed_off = compute_lds_bytes
    lds_weight_off = lds_packed_off + meta_rows * 4
    lds_peer_off = lds_weight_off + meta_rows * 4
    lds_flag_off = lds_peer_off + npes * 8
    lds_bytes = lds_flag_off + (16 if publish else 0)
    # pre_list: the closer's pre-reduced row count (16 bytes), then one 16-byte entry per tile row.
    lds_pre_off = lds_bytes
    if pre_list:
        lds_bytes += 16 + meta_rows * 16
    _recv_cap = npes * max_tok if recv_cap is None else int(recv_cap)
    _row_nbytes = stage2_p2p_row_nbytes(model_dim, p2p_quant_type)
    _comb_inp_nbytes = max_tok * topk * _row_nbytes if comb_inp_nbytes is None else int(comb_inp_nbytes)
    if not 0 < _comb_inp_nbytes < _BUFFER_OFFSET_ABI_BYTES:
        raise ValueError("MegaMoE v2 stage2 P2P buffer exceeds the 32-bit buffer-resource ABI")
    return {
        "is_f8": is_f8, "aStages": aStages, "KH_TILE_A": KH_TILE_A,
        "compute_lds_bytes": compute_lds_bytes, "lds_packed_off": lds_packed_off,
        "lds_weight_off": lds_weight_off, "lds_peer_off": lds_peer_off, "lds_flag_off": lds_flag_off,
        "lds_bytes": lds_bytes, "lds_pre_off": lds_pre_off, "recv_cap": _recv_cap,
        "comb_inp_nbytes": _comb_inp_nbytes,
        "row_nbytes": _row_nbytes, "log2_max_tok": max_tok.bit_length() - 1, "mask_max_tok": max_tok - 1,
        "N_OUT": model_dim, "NW": NW,
    }


# fmt: off
def make_stage2_body_emitter(*, model_dim, topk, npes, max_tok, experts, BM, BN, BK, NW=4, SBM=None,
    a_dtype="fp8", use_nt=True, INTER_MAX=8192, has_pad=False, g2_bhoist=True, g2_ascale_pf=True,
    recv_cap=None, comb_inp_nbytes=None, g2_bf16_lds=False, p2p_quant_type="none", p2p_cache_mod=2,
    publish=False, p2p_row_nbytes=None, scale_stage_nbytes=0, a_dma_uniform=False, scale_close_sync=False,
    epi_lean=False, g2_as_lds=False, g2_fold=0, route_i8=False, ret_sdma=False, g2_pre=False):
# fmt: on
    """Build the single-unit (m_block, n_block) GEMM2 + weighted P2P scatter body.

    The same emitter serves the standalone Stage2 kernel (``publish=False``: no readiness
    side effects) and the persistent kernel (``publish=True``: m-block close + one remote
    token arrival per valid routed row).  Returns ``(_emit_stage2_body, consts)``.
    The caller provides the LDS base (``SharedAllocator().allocate(...).peek()``) sized
    by ``consts["lds_bytes"]`` and must separate consecutive units with a block barrier.
    ``scale_stage_nbytes > 0`` (publish only): each unit stages its FP8 row scales rank-locally and the
    m-block's closing unit sends each row's scales as whole 128-byte lines.
    ``scale_close_sync``: every wave of the closing unit drained its scale stores before a row's arrival count
    goes up (the arrival counts gate the Combine, not only a later barrier).
    ``g2_fold`` (16; BM64 with g2_as_lds and scale staging): a unit whose ``fold`` flag is set also computes, scatters,
    stages and (as the closer) publishes the first 16 rows of the next m-block, its expert's tail of at most 16 rows,
    whose own units are skipped.
    The body's ``claim_ahead`` (publish only) is called before the unit's drain.
    ``ret_sdma`` (publish, scale staging, scale_close_sync): the body's ``ret = (rank, stage, on_close)`` sends the
    rows and row scales of other ranks' tokens to ``stage()`` (i64 address of a rank-local buffer of p2p_row_nbytes
    rows) at their sorted position instead of to the peers, counts only this rank's rows into tok_ready, and the
    m-block's closing unit calls ``on_close(m_block)`` on thread 0 once every wave drained its stores.
    ``g2_pre`` (publish, scale staging, epi_lean): combine pre-reduction. The body's ``pre = (rank, stage, pair_ctr)``:
    a route to another rank whose token has more routes there (its weight's low bits, _pre_pair_info) stages its
    BF16 row (p2p_scatter_epilog's pre_stage) and no scales; the m-block's closer counts each such row into its
    (peer, token) word of ``pair_ctr`` and, for the token's last row, sends the token's sum (pre_reduce_send) to its
    lowest slot there before the rows' arrivals go up. The Combine reads, of a token's rows on another rank, only
    the lowest slot's.
    """
    SBM = BM if SBM is None else int(SBM)
    FOLD = int(g2_fold)
    assert FOLD in (0, 16) and (not FOLD or (g2_as_lds and BM == 64 and scale_stage_nbytes))
    c = derive_stage2_emit_constants(model_dim=model_dim, topk=topk, npes=npes,
        max_tok=max_tok, experts=experts, BM=BM, BN=BN, BK=BK, NW=NW, a_dtype=a_dtype,
        recv_cap=recv_cap, comb_inp_nbytes=comb_inp_nbytes, g2_bf16_lds=g2_bf16_lds,
        p2p_quant_type=p2p_quant_type, publish=publish, meta_rows=BM + FOLD, pre_list=g2_pre)
    is_f8, aStages, KH_TILE_A = c["is_f8"], c["aStages"], c["KH_TILE_A"]
    if g2_as_lds:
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
    if scale_stage_nbytes:
        assert publish and p2p_quant_type == "fp8_blockwise_1x32"
        # Row scales: N_OUT // 32 bytes at N_OUT, sent as 16-byte groups up to the end of the row.
        scale_groups = (int(p2p_row_nbytes) - N_OUT) // 16
        assert num_n_blocks_c * (BN // 32) == 16 * num_n_blocks_c and num_n_blocks_c <= scale_groups <= 64
        assert (N_OUT + scale_groups * 16) % 128 == 0
        # The closing unit addresses the scale lines in 16-byte groups.
        assert N_OUT % 16 == 0 and int(p2p_row_nbytes) % 16 == 0
    assert not ret_sdma or (publish and scale_stage_nbytes and scale_close_sync and p2p_row_nbytes)
    assert not g2_pre or (publish and scale_stage_nbytes and epi_lean and not ret_sdma and topk <= 8)
    lds_pre_off = c["lds_pre_off"]

    def _meta(lds_base_i32):
        return Stage2Meta(lds_base_i32, lds_packed_off, lds_weight_off, lds_peer_off, lds_flag_off)

    @flyc.jit
    def _send_staged_scales(lds_base_i32, m_block_idx, lane, wave, addr_scale_stage, rows=BM, meta_row0=0, ret=None,
                            pre=None):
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
        for row_iter in range_constexpr(rows // NW):
            row = wave + fx.Int32(row_iter * NW)
            group = (m_block_idx * fx.Int32(num_n_blocks_c) + lane) * fx.Int32(BM) + row
            group = lane_has_scales.select(group, fx.Int32(ceildiv(scale_stage_nbytes, 16)))
            groups.append(buf_copy_load(stage_buf, group, unit_elems=4))
        for row_iter in range_constexpr(rows // NW):
            row = wave + fx.Int32(row_iter * NW)
            p = fx.Int32(fx.rocdl.readfirstlane(T.i32, meta.packed[row]))
            t = p & fx.Int32(0x00FFFFFF)
            s = p.shrui(fx.Int32(24))
            dest_pe = t >> fx.Int32(log2_max_tok)
            dest_lid = t & fx.Int32(mask_max_tok)
            valid = (t < fx.Int32(_recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
            if const_expr(pre is not None):
                # A pre-reduced row's scales go with its token's sum.
                w_bits = fx.Int32(fx.rocdl.readfirstlane(T.i32, meta.weight[row].bitcast(fx.Int32)))
                valid = valid & ~((dest_pe != pre[0]) & ((w_bits & fx.Int32(0xF)) > fx.Int32(1)))
            dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
            peer_base = fx.Int64(fx.rocdl.readfirstlane(T.i64, meta.peer[dest_pe_safe]))
            # 16-byte scale groups of the peer's rows (p2p_row_nbytes and N_OUT are multiples of 16).
            dst = ptr_buf_tensor(peer_base, fx.Int32, unit_elems=4, num_records_bytes=_comb_inp_nbytes)
            # Lanes past the n-blocks send zeros so the row's scale lines are written whole.
            dest_slot = dest_lid * fx.Int32(topk) + s
            if const_expr(ret is not None):
                # Another rank's row: its staged row (the unit's peer entries point at the unit's staging rows).
                dest_slot = (dest_pe == ret[0]).select(dest_slot, row + fx.Int32(meta_row0))
            scale_group = (valid & (lane < fx.Int32(scale_groups))).select(
                dest_slot * fx.Int32(p2p_row_nbytes // 16) + fx.Int32(N_OUT // 16) + lane,
                fx.Int32(ceildiv(_comb_inp_nbytes, 16)),
            )
            buf_copy_store(dst, scale_group, groups[row_iter], unit_elems=4, cache_modifier=p2p_cache_mod)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)

    @flyc.jit
    def _pre_reduce(lds_base_i32, tx_i32, lane, wave, rows, pre):
        # Every n-block's rows of this m-block are drained (written through) before its close RMW, and a token's
        # other rows before their own closers' pair_ctr RMWs: the RMW that completes a token's count sees them all.
        pre_rank, pre_stage, pre_ctr = pre
        meta = _meta(lds_base_i32)
        pre_cnt = lds_typed_ptr(lds_base_i32 + fx.Int32(lds_pre_off), T.i32)
        if tx_i32 == fx.Int32(0):
            fx.ptr_store(fx.Int32(0), pre_cnt)
        fx.barrier()
        if tx_i32 < rows:
            p = meta.packed[tx_i32]
            w_bits = meta.weight[tx_i32].bitcast(fx.Int32)
            t = p & fx.Int32(0x00FFFFFF)
            s = p >> fx.Int32(24)
            dest_pe = t >> fx.Int32(log2_max_tok)
            dest_lid = t & fx.Int32(mask_max_tok)
            valid = (t < fx.Int32(_recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
            npair = w_bits & fx.Int32(0xF)
            if valid & (dest_pe != pre_rank) & (npair > fx.Int32(1)):
                pair = (dest_pe - (dest_pe > pre_rank).select(fx.Int32(1), fx.Int32(0))) * fx.Int32(max_tok) + dest_lid
                ctr = pre_ctr + fx.Int64(pair) * fx.Int64(4)
                inc = fx.Int32(1) + (fx.Int32(1) << (s + fx.Int32(8)))
                old = fx.Int32(comm_ops.atomic_add_agent(ctr, inc))
                if (old & fx.Int32(0xFF)) + fx.Int32(1) == npair:
                    # The token's last row: every route counted, so the word is reset for the next launch.
                    comm_ops.atomic_add_agent(ctr, fx.Int32(0) - (old + inc))
                    slot = fx.Int32(fx.atomic_add(pre_cnt, fx.Int32(1), syncscope="workgroup"))
                    mask = ((old >> fx.Int32(8)) & fx.Int32(0xFF)) | (fx.Int32(1) << s)
                    low_slot = (w_bits >> fx.Int32(4)) & fx.Int32(0xF)
                    fx.ptr_store(
                        Vec.from_elements([pair * fx.Int32(topk), mask | (low_slot << fx.Int32(8))
                            | (dest_pe << fx.Int32(16)), dest_lid, fx.Int32(0)], fx.Int32),
                        lds_typed_ptr(lds_base_i32, T.i32, align=16,
                            byte_offset=fx.Int32(lds_pre_off + 16) + slot * fx.Int32(16)))
        fx.barrier()
        num_entries = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(pre_cnt)))
        pre_reduce_send(lds_base_i32, lds_pre_off + 16, num_entries, wave, lane, NW=NW, N_OUT=N_OUT, topk=topk,
            row_nbytes=int(p2p_row_nbytes), scale_groups=scale_groups, stage=pre_stage, meta=meta,
            route_i8=route_i8, store_cm=p2p_cache_mod, load_cm=_PRE_LOAD_CACHE)
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()

    @flyc.jit
    def _publish_tok_ready(lds_base_i32, tx_i32, m_block_idx, num_n_blocks, addr_close_ctr, addr_p2p_tok_ready, lane, wave,
                           addr_scale_stage, fold=None, rows_rt=None, claim_ahead=None, ret=None, pre=None):
        # The caller's next claim goes out ahead of the drain: its RMW returns while the peer stores retire.
        if const_expr(claim_ahead is not None):
            claim_ahead()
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
            fx.ptr_store(prev, _meta(lds_base_i32).flag + 0)
        fx.barrier()
        prev_b = _meta(lds_base_i32).flag[0]
        if prev_b == num_n_blocks - fx.Int32(1):
            if const_expr(scale_stage_nbytes > 0):
                _send_staged_scales(lds_base_i32, m_block_idx, lane, wave, addr_scale_stage, ret=ret, pre=pre)
                if const_expr(FOLD):  # noqa: SIM102
                    # The folded tail's scales sit in the next m-block's staging groups.
                    if fold:
                        _send_staged_scales(lds_base_i32, m_block_idx + fx.Int32(1), lane, wave, addr_scale_stage,
                            rows=FOLD, meta_row0=BM, ret=ret, pre=pre)
                if const_expr(scale_close_sync):
                    fx.barrier()
                if const_expr(ret is not None):  # noqa: SIM102
                    # Every unit's row stores were drained before its close RMW and every wave's scale stores
                    # before the barrier above (all written through): the m-block's staged rows are complete.
                    if tx_i32 == fx.Int32(0):
                        ret[2](m_block_idx)
            if const_expr(pre is not None):
                _pre_reduce(lds_base_i32, tx_i32, lane, wave, fx.Int32(BM) if rows_rt is None else rows_rt, pre)
            if tx_i32 < (fx.Int32(BM) if rows_rt is None else rows_rt):
                # The closer reads only its own LDS route rows; the close RMW already ordered it
                # after every n-block's drained stores, so no L2 invalidate is needed here.
                p = _meta(lds_base_i32).packed[tx_i32]
                t = p & fx.Int32(0x00FFFFFF)
                s = p >> fx.Int32(24)
                dest_pe = t >> fx.Int32(log2_max_tok)
                dest_lid = t & fx.Int32(mask_max_tok)
                valid = (t < fx.Int32(_recv_cap)) & (s < fx.Int32(topk)) & (dest_pe < fx.Int32(npes))
                if const_expr(ret is not None):
                    # tok_ready counts a token's rows from its own rank only; its Combine waits for the other
                    # ranks' rows on their put counts.
                    valid = valid & (dest_pe == ret[0])
                if valid:
                    peer_ready = ptr_buf_tensor(addr_p2p_tok_ready, fx.Int64)[dest_pe]
                    comm_ops.atomic_add_system(
                        peer_ready + fx.Int64(dest_lid) * fx.Int64(4), fx.Int32(1)
                    )

    # fmt: off
    @flyc.jit
    def _emit_stage2_body(lds_base_i32, arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_stids,
        arg_sweights, arg_trb, arg_p2p_comb_inp, i32_max_m_blocks, i32_inter, i32_hidden, i32_kpad,
        i32_npad, unit_bx, m_block_idx, tx_i32, lane, wave, addr_close_ctr, addr_p2p_tok_ready, addr_scale_stage,
        fold=None, claim_ahead=None, ahead=None, ahead_pre=None, ret=None, pre=None):
    # fmt: on
        # ``ahead`` = (issue, next_desc): ``issue()`` (thread 0) claims the successor before the K-loop;
        # ``next_desc()`` is its wave-uniform m-block | fold << 30 (-1: none to preload) once the epilogue's barriers
        # ordered it. ``ahead_pre`` != 0: the predecessor already issued this unit's A copies.
        k_bytes = fx.Int32(i32_inter) // fx.Int32(1 if is_f8 else 2)
        m_row = m_block_idx * fx.Int32(BM)
        rows_rt = fold.select(fx.Int32(BM + FOLD), fx.Int32(BM)) if const_expr(FOLD) else fx.Int32(BM)

        def _issue_a_preload(p_m_row, p_fold, p_rows):
            if const_expr(g2_as_lds):
                # Issued before the A preload: the K-loop's step-0 wait counts on it being the oldest copy.
                issue_a_scale_lds_dt(arg_ascale, lds_base_i32, aStages * (BM + FOLD) * KH_TILE_A, p_m_row, i32_inter,
                    wave, lane, INTER_MAX=INTER_MAX, NW=NW,
                    chunks=p_fold.select(fx.Int32(3), fx.Int32(2)) if const_expr(FOLD) else 2)
            # A preload first so its DMA overlaps the route/peer staging below.
            for slot in range_constexpr(kStages):
                issue_a_load_lds_dt(arg_aq, lds_base_i32, slot, slot, p_m_row, wave, lane,
                    is_f8, KH_TILE_A, k_bytes, BM=BM, NW=NW, slot_rows=BM + FOLD)
                if const_expr(FOLD):
                    issue_a_fold_rows_dt(arg_aq, lds_base_i32, slot, slot, p_m_row, wave, lane, KH_TILE_A, k_bytes,
                        p_rows, BM=BM, slot_rows=BM + FOLD)

        if const_expr(ahead_pre is None):
            _issue_a_preload(m_row, fold, rows_rt)
        else:
            if ahead_pre == fx.Int32(0):
                _issue_a_preload(m_row, fold, rows_rt)
        rocdl.sched_barrier(0)
        # Unit-local descriptors: routing metadata, weights and the peer-base table.
        meta = _meta(lds_base_i32)
        if const_expr(ret is None):  # noqa: SIM102
            if tx_i32 < fx.Int32(npes):
                fx.ptr_store(ptr_buf_tensor(arg_p2p_comb_inp, fx.Int64)[tx_i32], meta.peer + tx_i32)
        # Map each Stage2 BM sub-tile to its Stage1 SBM metadata row.
        sort_block_idx = m_row // fx.Int32(SBM)
        row_in_sort_block = m_row - sort_block_idx * fx.Int32(SBM)
        srcmap_row_base = ptr_buf_tensor(arg_trb, fx.Int32)[sort_block_idx] + row_in_sort_block
        if const_expr(ret is not None):  # noqa: SIM102
            if tx_i32 < fx.Int32(npes):
                # Other ranks' entries: this unit's rows of the staging buffer (row = sorted position), so the
                # epilogue's row index there is the row within the unit.
                peer_entry = (tx_i32 == ret[0]).select(
                    ptr_buf_tensor(arg_p2p_comb_inp, fx.Int64)[tx_i32],
                    fx.Int64(ret[1](tx_i32, srcmap_row_base, m_block_idx)))
                fx.ptr_store(peer_entry, meta.peer + tx_i32)
        if tx_i32 < rows_rt:
            sorted_pos = srcmap_row_base + tx_i32
            fx.ptr_store(ptr_buf_tensor(arg_stids, fx.Int32)[sorted_pos], meta.packed + tx_i32)
            fx.ptr_store(ptr_buf_tensor(arg_sweights, fx.Float32)[sorted_pos], meta.weight + tx_i32)
        if const_expr(ahead is not None):
            # Thread 0's successor claim and readiness loads retire under the first K-step's own load waits.
            ahead[0]()
        # fmt: off
        accm_vecs, _m_row, n_block_idx, _n_out_rt = gemm2_compute_v2(lds_base_i32, arg_ascale, arg_bq,
            arg_bscale, arg_eids, arg_aq, i32_max_m_blocks, unit_bx, lane, wave, i32_inter, i32_hidden,
            i32_kpad, i32_npad, BM=BM, BN=BN, BK=BK, use_nt=use_nt, INTER_MAX=INTER_MAX, aStages=aStages,
            a_dtype=a_dtype, has_pad=has_pad, SBM=SBM, g2_bhoist=g2_bhoist, g2_ascale_pf=g2_ascale_pf,
            experts_per_rank=experts, NW=NW, early_b_load=True,
            a_dma_uniform=a_dma_uniform, a_scale_lds=g2_as_lds, fold_rows=FOLD, fold=fold)
        if const_expr(ahead is not None):
            ahead[2]()
        fold_accs = accm_vecs[BM // 16:]
        accm_vecs = accm_vecs[:BM // 16]
        scale_stage = None
        if const_expr(scale_stage_nbytes > 0):
            scale_stage = (
                AddrBuffer(addr_scale_stage, scale_stage_nbytes),
                (m_block_idx * fx.Int32(num_n_blocks_c) + n_block_idx) * fx.Int32(BM),
            )
        p2p_scatter_epilog(lds_base_i32, accm_vecs, n_block_idx, wave, lane, N_OUT=N_OUT,
            BM=BM, BN=BN, npes=npes, topk=topk,
            log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=_recv_cap,
            comb_inp_nbytes=_comb_inp_nbytes, meta=meta, g2_bf16_lds=g2_bf16_lds,
            p2p_quant_type=p2p_quant_type, NW=NW, store_cm=p2p_cache_mod, elem_view_stores=True,
            row_nbytes=p2p_row_nbytes, scale_stage=scale_stage, epi_lean=epi_lean, route_i8=route_i8,
            stage_rows=None if ret is None else (ret[0], 0),
            pre_stage=None if pre is None else (pre[0], pre[1], max_tok))
        if const_expr(FOLD):  # noqa: SIM102
            if fold:
                # The tail's rows: their route rows follow in LDS, their scales go to the next m-block's groups.
                p2p_scatter_epilog(lds_base_i32, fold_accs, n_block_idx, wave, lane, N_OUT=N_OUT,
                    BM=FOLD, BN=BN, npes=npes, topk=topk,
                    log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=_recv_cap,
                    comb_inp_nbytes=_comb_inp_nbytes, meta=meta.rows_from(BM), g2_bf16_lds=g2_bf16_lds,
                    p2p_quant_type=p2p_quant_type, NW=NW, store_cm=p2p_cache_mod, elem_view_stores=True,
                    row_nbytes=p2p_row_nbytes, scale_stage=(scale_stage[0], ((m_block_idx + fx.Int32(1)) * fx.Int32(num_n_blocks_c)
                        + n_block_idx) * fx.Int32(BM)), epi_lean=epi_lean, route_i8=route_i8,
                    stage_rows=None if ret is None else (ret[0], BM),
                    pre_stage=None if pre is None else (pre[0], pre[1], max_tok))
        # fmt: on
        if const_expr(ahead is not None):
            # The epilogue read its last LDS value: the A slots and A-scale bytes (inside its C region) are free.
            nd = fx.Int32(fx.rocdl.readfirstlane(T.i32, ahead[1]()))
            if nd >= fx.Int32(0):
                n_fold = (nd >> fx.Int32(30)) != fx.Int32(0)
                _issue_a_preload((nd & fx.Int32(0x3FFFFFFF)) * fx.Int32(BM), n_fold,
                    n_fold.select(fx.Int32(BM + FOLD), fx.Int32(BM)))
        if const_expr(publish):
            num_n_blocks = fx.Int32(i32_hidden) // fx.Int32(BN)
            _publish_tok_ready(lds_base_i32, tx_i32, m_block_idx, num_n_blocks, addr_close_ctr, addr_p2p_tok_ready, lane, wave,
                addr_scale_stage, fold=fold, rows_rt=rows_rt, claim_ahead=None if ahead is not None else claim_ahead,
                ret=ret, pre=pre)

    return _emit_stage2_body, c



_SC0_CACHE = 1

# Word indices of the large-input kernel's thread-0-private LDS control words, past its A-scale bytes.
CTL_PUB = 0  # last finished G1 stripe (-1 = none), published at the next claim
CTL_READY_ORDER = 1  # the plan's ready-order choice
CTL_EPOCH = 2  # launch epoch the G1 row waits compare against
CTL_WORK = 4  # claimed G1 unit, broadcast to the waves
CTL_HAS_WORK = 5  # whether that claim found work
CTL_EARLY = 6  # g2_early: claim limit << 3 | the head this CTA claims from
CTL_TEAM_ROUND = 3  # g1_team: GEMM1 rounds this CTA's team has claimed
CTL_TEAM_LEAVE = 7  # g1_team (team leader): the team leaves GEMM1 at its next claim
CTL_WORDS = 8


# Chunks of 3 n-major GEMM2 units keep consecutive m-blocks of one n-block together for W2 reuse while short
# enough to narrow the per-CTA drain tail; the kernel takes them only when the received rows warrant it.
LARGE_M_G2_CHUNK = 3


def large_m_kernel_specs(
    config, *, model_dim, inter_dim, topk, npes, mtpr, experts_per_rank, num_valid_max
):
    """The fused Stage2 and Combine specs of the large-input kernel (part of its compile key).

    A fused knob (FusedStage1Knobs / FusedStage2Knobs) enters a spec only when it differs from its default, so
    the EP8 DeepSeek-V4-Pro (all-knobs-off) specs and kernel names stay as they were.
    """
    s1, stage2 = config.stage1, config.stage2
    k1, k2 = config.fused_stage1, config.fused_stage2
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
    row_nbytes = stage2_p2p_row_nbytes(model_dim, "fp8_blockwise_1x32")
    if k2.row_align:
        row_nbytes = ceildiv(row_nbytes, int(k2.row_align)) * int(k2.row_align)
    # fmt: off
    s2_spec = (
        ("model_dim", model_dim), ("topk", topk), ("npes", npes), ("max_tok", mtpr),
        ("experts", experts_per_rank), ("BM", s2_bm), ("BN", s2_bn), ("BK", int(stage2.block_k)), ("NW", nw),
        ("SBM", int(s1.sort_block_m)), ("a_dtype", "fp8"), ("use_nt", bool(stage2.use_nt)),
        ("INTER_MAX", inter_dim), ("has_pad", False), ("g2_bhoist", bool(g2_bhoist)),
        ("g2_ascale_pf", bool(g2_ascale_pf)), ("recv_cap", npes * mtpr),
        ("comb_inp_nbytes", mtpr * topk * row_nbytes), ("g2_bf16_lds", False),
        # ret_sdma: the staged rows are written through without the streaming hint (sc0 | sc1), as an SDMA put reads
        # them from memory once the stores are drained.
        ("p2p_quant_type", p2p_quant), ("p2p_cache_mod", 17 if k2.ret_sdma else 19),
        ("max_g2_m_blocks", ceildiv(num_valid_max, s2_bm)), ("inter_dim", inter_dim),
    )
    if k2.xcd_chunk:
        s2_spec += (("g2_xcd_chunk", int(k2.xcd_chunk)),)
    if k2.m_group:
        assert k2.xcd_chunk
        s2_spec += (("g2_m_group", int(k2.m_group)),)
    if k2.early_k:
        assert k2.m_group
        s2_spec += (("g2_early", (int(k2.early_k), int(k2.early_p))),)
    if k2.early_p_mid:
        assert k2.early_k and k1.mid_tail_rows
        # Up to this many tokens a rank, an expert averages at most mid_tail_rows rows.
        s2_spec += (("g2_early_mid", (int(k2.early_p_mid), int(k1.mid_tail_rows) * experts_per_rank // topk)),)
    if k2.row_align:
        s2_spec += (("p2p_row_nbytes", row_nbytes),)
    if k1.short_tail_rows:
        s2_spec += (("g1_short_rows", int(k1.short_tail_rows)),)
    if k1.fold_tail:
        assert k1.short_tail_rows
        s2_spec += (("g1_fold_tail", int(k1.fold_tail)),)
    if k1.mid_tail_rows:
        assert k1.fold_tail and k1.short_tail_rows < k1.mid_tail_rows < s1.sort_block_m
        s2_spec += (("g1_mid_rows", int(k1.mid_tail_rows)),)
    if k2.scale_stage:
        s2_spec += (("g2_scale_stage", 1),)
    if k2.a_dma_uniform:
        s2_spec += (("g2_a_uni", 1),)
    if k2.skip_pad:
        assert k1.parallel_plan
        s2_spec += (("g2_skip_pad", 1),)
    if k2.fold_tail:
        assert k2.skip_pad and k2.ascale_lds and k2.scale_stage and k1.fold_tail == k2.fold_tail
        s2_spec += (("g2_fold", int(k2.fold_tail)),)
    if k2.nt_single:
        assert k2.fold_tail and not stage2.use_nt
        s2_spec += (("g2_nt_single", 1),)
    if k2.early_xcd:
        assert k2.early_k
        s2_spec += (("g2_early_xcd", 1),)
    if k2.xcd_n:
        assert k2.xcd_chunk and k2.m_group and k2.skip_pad
        s2_spec += (("g2_xcd_n", 1),)
    if k2.a_ahead:
        assert k2.skip_pad and k2.m_group and k2.ascale_lds
        s2_spec += (("g2_a_ahead", 2 if k2.a_ahead_claim_only else 1),)
    if k2.ret_sdma:
        assert k2.skip_pad and k2.scale_stage and k2.comb_tok_wait and k2.row_align and k1.parallel_plan
        assert k1.bucket_pairs and k1.early_hist
        assert int(k2.ret_chunk_rows) > 0
        s2_spec += (("g2_ret_sdma", int(k2.ret_chunk_rows)),)
        if k2.ret_debug:
            s2_spec += (("g2_ret_dbg", int(k2.ret_debug)),)
    if k2.epi_lean:
        assert p2p_quant == "fp8_blockwise_1x32"
        s2_spec += (("epi_lean", True),)
    if k2.route_i8:
        assert k2.epi_lean
        s2_spec += (("route_i8", True),)
    if k2.pre_reduce:
        assert k1.batch_rows and k2.epi_lean and k2.scale_stage and not k2.ret_sdma
        s2_spec += (("g2_pre", True),)
    if k2.ascale_lds:
        assert k2.a_dma_uniform and s2_bm == 64 and s2_bn // nw == 64
        s2_spec += (("g2_as_lds", True),)

    if k1.parallel_plan:
        s2_spec += (("plan_par", 1),)
    if k1.lean_plan:
        assert k1.parallel_plan
        s2_spec += (("plan_lean", 1),)
    if k1.tag_counts:
        assert k1.lean_plan
        s2_spec += (("plan_tag", 1),)
    if k1.bucket_pairs:
        assert k1.batch_rows and k1.lean_plan and k1.early_hist
        s2_spec += (("disp_bucket", 1),)
    if k1.early_hist:
        assert k1.bucket_pairs
        s2_spec += (("disp_early_hist", 1),)
    if k1.peer_hoist:
        s2_spec += (("disp_peer_hoist", 1),)
    if k1.early_clear:
        s2_spec += (("disp_early_clear", 1),)
    if k1.epi_evec != 2:
        s2_spec += (("g1_epi_vec", int(k1.epi_evec)),)
    if k1.dedup_rows:
        assert k1.batch_rows
        s2_spec += (("g1_dedup", 1),)
    if k1.merge_release:
        s2_spec += (("disp_merge_rel", 1),)
    if k1.skip_payload_ready:
        s2_spec += (("disp_no_ready", 1),)
    if k1.pair_k:
        s2_spec += (("g1_pair_k", 1),)
    if k1.xcd_n:
        assert not k1.team and k1.fold_tail and k2.early_k and k2.early_xcd
        s2_spec += (("g1_xcd_n", 1),)
    if k1.team:
        assert k1.fold_tail and k1.dedup_rows and k2.early_k and k2.early_xcd
        s2_spec += (("g1_team", 1),)
    if k1.one_row_acquire:
        s2_spec += (("g1_one_acq", 1),)
    if k1.no_chunk_release:
        s2_spec += (("disp_no_rel", 1),)
    if k1.a_async_lds:
        s2_spec += (("g1_a_async", 1),)
    if k1.ascale_packed:
        s2_spec += (("g1_as_pack", 1),)
    if k1.epi_lean:
        assert k1.epi_evec == 8 or not k1.epi_lean & 1
        s2_spec += (("g1_epi_lean", int(k1.epi_lean)),)
    if k1.batch_rows:
        assert k1.dedup_rows
        s2_spec += (("disp_batch", 1),)
    if k1.presend_experts:
        assert k1.batch_rows
        s2_spec += (("disp_presend", int(k1.presend_experts)),)
    if k1.presend_rows:
        assert k1.presend_experts
        s2_spec += (("disp_presend_rows", int(k1.presend_rows)),)
    if k1.ordered_rows:
        assert k1.bucket_pairs and k1.early_hist and k1.dedup_rows and k1.presend_experts and k1.lean_plan
        assert k1.ordered_senders > 0
        s2_spec += (("disp_ordered", int(k1.ordered_senders)),)
    if k1.ordered_rows and k1.ordered_claim and k1.xcd_n:
        assert k1.parallel_plan
        s2_spec += (("g1_ord_claim", 1),)
    if k1.payload_max_blocks:
        s2_spec += (("disp_pmb_max", int(k1.payload_max_blocks)),)
    if k1.payload_small_blocks:
        assert k1.payload_min_blocks and k1.payload_small_tokens
        s2_spec += (("disp_pmb_small", (int(k1.payload_small_blocks), int(k1.payload_small_tokens) * topk)),)
    c_spec = (
        ("blockwise", True), ("topk", topk), ("model_dim", model_dim), ("npes", npes), ("max_tok", mtpr),
        ("combine_token_bytes", 2 * model_dim),
    )
    if k2.comb_tok_wait:
        c_spec += (("tok_wait", True),)
    if k2.route_i8:
        c_spec += (("route_i8", True),)
    # fmt: on
    return s2_spec, c_spec


def _wave_uniform_i64(addr):
    # Hoist a wave-uniform 64-bit address into SGPRs so buffer resources avoid a waterfall.
    v = fx.Uint64(addr)
    lo = fx.rocdl.readfirstlane(T.i32, fx.Uint32(v))
    hi = fx.rocdl.readfirstlane(T.i32, fx.Uint32(v >> 32))
    return (fx.Uint64(hi) << 32) | fx.Uint64(lo)


# fmt: off
@aot_factory("mega_moe_large_m_stage1")
@functools.cache
def compile_mega_moe_stage1(
    *, model_dim: int, inter_dim: int, experts_per_rank: int, fuse_npes: int, fuse_topk: int,
    fuse_cap: int, fuse_mtpr: int, fuse_scale_dim: int, fused_stage2: tuple, fused_combine: tuple,
    sort_block_m: int = 32,
    tile_n: int = 256, tile_k: int = 256, num_waves: int = 4, grid_mult: int = 8,
    pipe_weights: bool = True, mfma_amajor: bool = False, swizzle_a: bool = True,
    async_a_copy: bool = False, use_tile_resource: bool = True,
    waves_per_eu_hint: int = 2, num_cu: int = 256, num_dispatch_cu: int = 32, b_nt: int = -1,
    work_shards: int = 4, payload_chunk_rows: int = 384, swiglu_limit: float = 0.0, fused_g2_chunk: int = 1,
    payload_min_blocks: int = 0, a_dtype: str = "fp8",
):
    # fused_stage2 / fused_combine are hashable (key, value) specs and part of the compile key.
    # a_dtype: the dispatched rows and GEMM1 A are FP8 or packed FP4 (MXFP4); the GEMM1 output is FP8 for both.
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

    assert a_dtype in ("fp8", "fp4")
    a_fp4 = a_dtype == "fp4"
    assert tile_k == 256, "MegaMoE v2 GEMM1 requires tile_k=256"
    A_K_STEP_BYTES = tile_k // (2 if a_fp4 else 1)
    K_ITERS = model_dim // tile_k
    TOTAL_THREADS = NUM_WAVES * 64
    WORK_SHARDS = int(work_shards)
    assert WORK_SHARDS in (1, 2, 4, 8)

    a_lds_size = sort_block_m * A_K_STEP_BYTES
    a_lds_i32 = a_lds_size // 4
    cs_tile_n = tile_n // 2
    cs_size = sort_block_m * cs_tile_n
    lds_pool_bytes = max(2 * a_lds_size, cs_size * 4)
    _s2 = dict(fused_stage2)
    # g1_fold_tail: an m-tile followed by its expert's tail tile of at most g1_fold_tail rows runs both as
    # one tile of sort_block_m + g1_fold_tail rows (contiguous); the tail tile's own units do nothing.
    G1_FOLD = int(_s2.get("g1_fold_tail", 0))
    # plan_par: every wave of the plan CTA plans a slice of the local experts (else warp 0 plans them all).
    PLAN_PAR = bool(_s2.get("plan_par", 0))
    # plan_lean: the plan CTA sizes the payload geometry next to the count exchange (else before it), only its
    # warp 0 fences around the parallel plan (else every wave), and each wave loads its slice's inputs up front.
    PLAN_LEAN = bool(_s2.get("plan_lean", 0))
    # plan_tag: with plan_lean, count words carry the launch tag; plan waves spin on them (no count_done round).
    PLAN_TAG = bool(_s2.get("plan_tag", 0))
    # disp_bucket: the pair order is per-expert buckets of fz_mtpr routes, filled by the histogram RMWs.
    DISP_BUCKET = bool(_s2.get("disp_bucket", 0))
    # disp_early_hist (with disp_bucket): the producers count their routes and bump group_done before the launch gate.
    DISP_EARLY_HIST = bool(_s2.get("disp_early_hist", 0))
    assert DISP_EARLY_HIST == DISP_BUCKET
    # disp_peer_hoist: the payload producers read the destination's rows per tile and ready-order flag once, early.
    DISP_PEER_HOIST = bool(_s2.get("disp_peer_hoist", 0))
    # disp_early_clear: the owner clears its rank-local counters between sending and awaiting the launch handshake.
    DISP_EARLY_CLEAR = bool(_s2.get("disp_early_clear", 0))
    n_scale_bytes = (sort_block_m + (int(_s2["g1_short_rows"]) if G1_FOLD else 0)) * (model_dim // 32)
    assert n_scale_bytes % 4 == 0, "the LDS control words follow the A-scale bytes word-aligned"
    S2_NW = int(_s2["NW"])
    if S2_NW != NUM_WAVES:
        raise ValueError(f"persistent Stage2 NW={S2_NW} must equal the Stage1 block wave count {NUM_WAVES}")
    S2_BM, S2_BN, S2_SBM = int(_s2["BM"]), int(_s2["BN"]), int(_s2["SBM"])
    if S2_SBM != sort_block_m or sort_block_m % S2_BM:
        raise ValueError(f"Stage2 BM={S2_BM}/SBM={S2_SBM} must tile Stage1 sort_block_m={sort_block_m}")
    MAX_G2_M_BLOCKS = int(_s2["max_g2_m_blocks"])
    # g2_xcd_chunk > 0: one G2 claim head per XCD over the n-major unit order, dealt to the XCDs in
    # chunks of that many units, so the m-blocks sharing a W2 (expert, n-block) slab run together on one
    # XCD and its L2 fetches the slab once. An exhausted XCD steals from the others.
    G2_XCD_CHUNK = int(_s2.get("g2_xcd_chunk", 0))
    G2_SHARDS = 8 if G2_XCD_CHUNK else WORK_SHARDS
    # g2_m_group > 0: the XCD claims walk groups of that many m-blocks, all n-blocks of a group before the next
    # group (n-major inside the group), so m-blocks close, and their tokens complete, throughout GEMM2.
    G2_M_GROUP = int(_s2.get("g2_m_group", 0))
    # g2_early = (K, P): one CTA in K leaves GEMM1 for GEMM2 after a tile claimed past P/16 of the GEMM1 work, so
    # the GEMM2 scatter starts on the XGMI links the finished dispatch left idle while GEMM1 still runs.
    G2_EARLY_K, G2_EARLY_P = _s2.get("g2_early", (0, 0))
    # g2_early_mid = (P, T): with at most T tokens on this rank the early CTAs leave after P/16 instead.
    G2_EARLY_P_MID, G2_EARLY_MID_TOK = _s2.get("g2_early_mid", (0, 0))
    # The spare GEMM1 claim head, set past any work at launch.
    G2_EARLY_SHARD = 7
    # g2_early_xcd: workgroup w runs on XCD w % 8; its in-XCD index w // 8 picks the early set (index % K == 0) and the
    # GEMM1 claim shard ((index // K) % WORK_SHARDS), so every XCD gets the same share of early CTAs and the early and
    # late sets each cover every shard.
    G2_EARLY_XCD = bool(_s2.get("g2_early_xcd", 0))
    assert not G2_EARLY_XCD or (G2_EARLY_K and launch_grid_x % (8 * G2_EARLY_K * WORK_SHARDS) == 0)
    assert not G2_EARLY_K or (G2_EARLY_K >= 2 and WORK_SHARDS <= G2_EARLY_SHARD)
    # G1 completion entries occupy [0, MAX_G2_M_BLOCKS) of the arena; G2 claim heads follow,
    # one 64-byte line per shard, so the two domains never alias.
    G2_HEAD_BYTE_OFF = MAX_G2_M_BLOCKS * 4
    _emit_kw = {
        k: v for k, v in _s2.items()
        if k not in ("max_g2_m_blocks", "inter_dim", "g2_xcd_chunk", "g1_short_rows", "g1_mid_rows", "g2_scale_stage",
            "g1_fold_tail", "plan_par", "g1_epi_vec", "g1_dedup", "g1_team", "g1_pair_k", "g1_xcd_n", "disp_merge_rel",
            "disp_no_ready", "g1_one_acq", "disp_no_rel", "g1_a_async", "g1_as_pack", "g1_epi_lean", "g2_a_uni", "g2_skip_pad", "disp_batch",
            "plan_lean", "plan_tag", "disp_bucket", "disp_presend", "disp_presend_rows", "disp_ordered", "g1_ord_claim", "disp_pmb_small", "disp_pmb_max", "g2_m_group", "g2_early", "g2_early_xcd", "g2_nt_single", "g2_a_ahead", "g2_xcd_n",
            "g2_ret_sdma", "g2_ret_dbg",
            "g2_early_mid", "disp_early_hist", "disp_peer_hoist",
            "disp_early_clear")
    }
    # g1_short_rows > 0: a GEMM1 m-tile whose row g1_short_rows is padding (an expert's tail tile) runs a
    # g1_short_rows-row tile; padding sits at the end of an expert's rows, so so does every later row.
    G1_SHORT_ROWS = int(_s2.get("g1_short_rows", 0))
    # g1_mid_rows > 0 (with g1_fold_tail): a tail tile with more than g1_short_rows real rows whose row g1_mid_rows is
    # padding runs a g1_mid_rows-row tile.
    G1_MID_ROWS = int(_s2.get("g1_mid_rows", 0))
    # g1_epi_vec: output columns per lane in the GEMM1 epilogue's quantize/store pass (SiluQuantEpilogue evec).
    G1_EPI_VEC = int(_s2.get("g1_epi_vec", 2))
    # g1_dedup: one dispatch row per (token, destination) in the token-row region (emit_dispatch_payload dedup);
    # GEMM1 gathers its A rows and scales through the srcmap.
    G1_DEDUP = bool(_s2.get("g1_dedup", 0))
    # g1_team: the 8 workgroups w with the same XCD (w % 8) and in-XCD index // 8 form a team. A team claims one run
    # (8 consecutive m-tiles x one n-tile) per round; member j runs the run's j-th m-tile, and all members start
    # their K-loops together, so the W1 stripe the m-tiles of one expert share is read from DRAM once and reaches
    # the other members from the XCD's L2 (the weights are otherwise re-read for every m-tile: DRAM-read bound).
    # g1_pair_k: the GEMM1 K-loop runs two K-steps per iteration with ping-pong B registers, so the prefetched B
    # tile is not copied into loop-carried registers (the copy drains every B load at each step's start).
    DISP_PMB_MAX = int(_s2.get("disp_pmb_max", 0))
    G1_PAIR_K = bool(_s2.get("g1_pair_k", 0))
    # g1_xcd_n: GEMM1 claims by XCD and n-tile (DeepGEMM's locality domains): XCD y owns n-tile y and walks the
    # m-tiles in order from its own atomic head, so an expert's W1 stripe stays in that XCD's L2 across all of the
    # expert's m-tiles (a hot expert's hundreds of m-tiles included) and every m-tile is spread over all XCDs. The
    # n-tiles past 8 of m-tile 8 q + y go to XCD y as well (task r >= 8 of its group q); a workgroup whose own head
    # is spent steals from the next XCDs' heads, then from the tail head (the m-tiles past the last group of 8).
    G1_XCDN = bool(_s2.get("g1_xcd_n", 0))
    assert not G1_XCDN or (8 <= N_TILES <= 15 and G1_FOLD and not bool(_s2.get("g1_team", 0)))
    G1_TEAM = bool(_s2.get("g1_team", 0))
    G1_TEAM_SIZE = 8
    assert not G1_TEAM or (launch_grid_x == 256 and G1_FOLD and G1_DEDUP and N_TILES < (1 << 15))
    # disp_merge_rel: a payload chunk's chunk_done RMW reuses its tile-ready release (one system release fewer).
    DISP_MERGE_REL = bool(_s2.get("disp_merge_rel", 0))
    # disp_no_ready: an expert's last payload chunk skips the unread payload_ready release + remote RMW.
    DISP_NO_READY = bool(_s2.get("disp_no_ready", 0))
    # g1_one_acq: with g1_dedup, wave 0 alone acquires after the tile's row stamps landed, then a barrier.
    G1_ONE_ACQ = bool(_s2.get("g1_one_acq", 0))
    # disp_no_rel: with disp_merge_rel, a payload chunk publishes its tiles after its drain without a system release.
    DISP_NO_REL = bool(_s2.get("disp_no_rel", 0))
    # g1_a_async: GEMM1 A copies to LDS are async LDS DMA (no false wait of the A reads on the next step's A copy).
    G1_A_ASYNC = bool(_s2.get("g1_a_async", 0))
    # g1_as_pack: GEMM1 A scales staged to LDS in K-loop order (one ds_read_b32 per row group and K-step).
    G1_AS_PACK = bool(_s2.get("g1_as_pack", 0))
    # g1_epi_lean: the GEMM1 epilogue's quantize/store pass without serial waits (SiluQuantEpilogue lean).
    G1_EPI_LEAN = int(_s2.get("g1_epi_lean", 0))
    # disp_batch: with g1_dedup, a payload chunk resolves its routes one per thread, then copies the sent rows.
    DISP_BATCH = bool(_s2.get("disp_batch", 0))
    # disp_presend: with disp_batch, the consumer CTAs send the first payload round's token rows before the plan.
    DISP_PRESEND = int(_s2.get("disp_presend", 0))
    # disp_presend_rows: the presend covers disp_presend_rows // tokens experts (between disp_presend and 64).
    DISP_PRESEND_ROWS = int(_s2.get("disp_presend_rows", 0))
    # disp_ordered (sender CTAs): every dedup row goes through emit_ordered_rows, run by the CTAs with the last
    # disp_ordered tickets (consumer CTAs first, then producer CTAs once their payload is done); the payload tasks send
    # only the route headers.
    DISP_ORDERED = int(_s2.get("disp_ordered", 0))
    # g1_ord_claim: with g1_xcd_n and disp_ordered, claim position p runs m-tile TILE_ORDER[p] (_plan_expert_slice).
    G1_ORD_CLAIM = bool(_s2.get("g1_ord_claim", 0))
    # disp_pmb_small: (blocks, routes): a rank with at most that many routes gives each destination at least blocks
    # payload producers instead of payload_min_blocks.
    DISP_PMB_SMALL = _s2.get("disp_pmb_small")
    DISP_PMB_SMALL = None if DISP_PMB_SMALL is None else (int(DISP_PMB_SMALL[0]), int(DISP_PMB_SMALL[1]))
    # g2_skip_pad: a GEMM2 unit whose m-block starts on a padding row (the empty half of an expert's padded tail
    # m-tile) is dropped at its claim, before waiting for its GEMM1 tile; the plan marks every real m-block start.
    G2_SKIP_PAD = bool(_s2.get("g2_skip_pad", 0))
    # g2_fold: a GEMM2 unit whose next m-block is its expert's tail of at most g2_fold rows also runs that tail's rows
    # (its units are dropped at their claim); the plan marks row g2_fold of every real m-block.
    G2_FOLD = int(_s2.get("g2_fold", 0))
    # g2_nt_single (with g2_fold): a GEMM2 unit whose m-block is its expert's only one streams W2 (second body).
    G2_NT_SINGLE = bool(_s2.get("g2_nt_single", 0))
    # g2_a_ahead: a GEMM2 unit claims its successor before its K-loop and, once its epilogue's stores are issued
    # (the epilogue's C region is dead again), issues the successor's A / A-scale LDS copies, so they land under
    # the unit's peer-store drain and close instead of ahead of the successor's first K-step.
    # g2_xcd_n: GEMM2 claims by XCD and n-block, as g1_xcd_n does for GEMM1: XCD y owns n-block y and walks the
    # m-blocks in order (the n-blocks past 8 of m-block 8 q + y are its own too), steals from the next XCDs' heads
    # once its own is spent, then takes the m-blocks past the last group of 8 from the tail head. A unit is
    # m-block * n-blocks + n-block.
    G2_XCDN = bool(_s2.get("g2_xcd_n", 0))
    assert not G2_XCDN or (G2_XCD_CHUNK > 0 and G2_M_GROUP > 0 and 8 <= model_dim // S2_BN <= 15)
    G2_A_AHEAD = bool(_s2.get("g2_a_ahead", 0))
    # Debug variant (g2_a_ahead 2): the successor is claimed early but never preloaded.
    G2_A_AHEAD_CLAIM_ONLY = int(_s2.get("g2_a_ahead", 0)) == 2
    # g2_ret_sdma: GEMM2 stores the rows of other ranks' tokens into a rank-local staging buffer at their sorted
    # position; when the m-blocks of an expert are closed, one SDMA put per source rank carries its rows (contiguous
    # per source) to that rank's receive region for this sender. A put is issued for every (expert, peer), in
    # expert order, one poster at a time, so a source's Combine knows a route's rows landed from its sender's put
    # count: local expert e of rank d is there once d's count passed this launch's base by e + 1.
    RET_SDMA = bool(_s2.get("g2_ret_sdma", 0))
    # g2_pre: combine pre-reduction (make_stage2_body_emitter's g2_pre).
    G2_PRE = bool(_s2.get("g2_pre", False))
    # Rows per return put (the spec value): put i of a sender covers rows [i * RET_CH, (i + 1) * RET_CH) of the
    # source's dense rows.
    RET_CH = int(_s2.get("g2_ret_sdma", 0))
    # g2_ret_dbg (measurement only): bit 0 records the closed m-block count at every put's post; bit 1 posts every
    # put when the first workgroup reaches GEMM2, once the host set the early word (timing only, wrong outputs).
    RET_DBG = int(_s2.get("g2_ret_dbg", 0))
    # With g2_skip_pad, one byte an m-block past the GEMM2 claim words holds its claim outcome, in the A-scale LDS
    # bytes GEMM2 leaves unused.
    G2_CLASS_BYTE = 32
    assert not G2_SKIP_PAD or G2_CLASS_BYTE + MAX_G2_M_BLOCKS <= n_scale_bytes
    # g2_scale_stage: GEMM2 row scales go through a rank-local staging buffer (16 bytes per row and n-block,
    # s2_scale_stage) and leave once per row from the m-block's closing unit.
    if _s2.get("g2_scale_stage", 0):
        _emit_kw["scale_stage_nbytes"] = MAX_G2_M_BLOCKS * (int(_s2["model_dim"]) // int(_s2["BN"])) * int(_s2["BM"]) * 16
    # g2_a_uni: every GEMM2 K-step issues its A copy (no waitcnt-merge wait on the copy two steps ahead).
    if _s2.get("g2_a_uni", 0):
        _emit_kw["a_dma_uniform"] = True
    if dict(fused_combine).get("tok_wait") and _s2.get("g2_scale_stage", 0):
        _emit_kw["scale_close_sync"] = True
    if RET_SDMA:
        assert G2_SKIP_PAD and PLAN_PAR and DISP_EARLY_HIST and dict(fused_combine).get("tok_wait")
        _emit_kw["ret_sdma"] = True
        RET_L = ret_desc_layout(int(fuse_npes), int(experts_per_rank))
        RET_ROW_NBYTES = int(_s2["p2p_row_nbytes"])
        # MORI CCO device functions (linked bitcode): a remote-signalled put on raw addresses (dst is the peer's
        # address as mapped here) and the address of this rank's put counter for (sender, queue).
        from flydsl.compiler.extern_link import link_extern
        from flydsl.expr.extern import ffi

        from aiter.ops.communication import sdma_bitcode

        _ret_bc = sdma_bitcode()
        ret_put = link_extern(
            ffi("cco_sdma_put_ptr_rsig__thread", ["uint64", "int32", "uint64", "uint64", "uint64", "int32"], "int32"),
            bitcode_path=_ret_bc,
        )
        ret_sig = link_extern(ffi("cco_sdma_signal_slot", ["uint64", "int32", "int32"], "uint64"), bitcode_path=_ret_bc)
    _emit_stage2_body, _s2c = make_stage2_body_emitter(**_emit_kw, publish=True)
    if G2_NT_SINGLE:
        _emit_stage2_body_nt, _s2c_nt = make_stage2_body_emitter(**{**_emit_kw, "use_nt": True}, publish=True)
        assert _s2c_nt["lds_bytes"] == _s2c["lds_bytes"]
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
    # tok_wait: the owner clears the per-token arrival counts before the launch gate; a Combine wave waits until
    # its token's count reaches its valid top-k slots (one per GEMM2 row closed) instead of the generation barrier.
    C_TOK_WAIT = bool(_c.get("tok_wait", False))
    # route_i8: the rows hold offset int8 (u8 = q + 128) instead of E4M3.
    C_ROUTE_I8 = bool(_c.get("route_i8", False))

    fz_npes, fz_epr, fz_k = int(fuse_npes), int(experts_per_rank), int(fuse_topk)
    fz_cap, fz_mtpr = int(fuse_cap), int(fuse_mtpr)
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
        A_scale: fx.Array[fx.Int8, n_scale_bytes + CTL_WORDS * 4, 16]

    swiglu_suffix = "" if swiglu_limit <= 0 else f"_sl{str(float(swiglu_limit)).replace('.', 'p')}"
    kernel_name = (
        f"megamoe_large_stage1_t{sort_block_m}x{tile_n}x{tile_k}"
        f"_w{NUM_WAVES}_gm{grid_mult}"
        f"_dcu{dispatch_blocks}_pw{int(pipe_weights)}ma{int(mfma_amajor)}sw{int(swizzle_a)}"
        f"aa{int(async_a_copy)}"
        f"_tr{int(use_tile_resource)}wpe{waves_per_eu_hint}_bnt{b_cache_modifier}_ws{WORK_SHARDS}"
        f"_pc{payload_chunk_rows}"
        f"{f'_pmb{payload_min_blocks}' if payload_min_blocks else ''}"
        f"{swiglu_suffix}"
        f"_s2bm{S2_BM}bn{S2_BN}nw{S2_NW}c{G2_CHUNK}_{S2_KEY}_combu{C_U}"
        f"{'_afp4' if a_fp4 else ''}"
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

    def _g2_group_decode(unit, total_m, tile_order=None):
        if const_expr(tile_order is not None):
            # g1_ord_claim: GEMM2 walks the m-blocks in GEMM1's claim order (the m-tile of m-block m's position).
            assert S2_SBM == 2 * S2_BM
            pm, pn = _g2_group_decode(unit, total_m)
            pt = load_at(AddrBuffer(tile_order), pm >> fx.Int32(1), fx.Int32, 1)
            return pt * fx.Int32(2) + (pm & fx.Int32(1)), pn
        if const_expr(G2_XCDN):
            xm = unit // fx.Int32(model_dim // S2_BN)
            return xm, unit - xm * fx.Int32(model_dim // S2_BN)
        # m-group G2 unit -> (m_block, n_block); the last group may hold fewer m-blocks.
        g_units = fx.Int32(G2_M_GROUP * (model_dim // S2_BN))
        g = unit // g_units
        r = unit - g * g_units
        m0 = g * fx.Int32(G2_M_GROUP)
        rem = total_m - m0
        gm = (rem < fx.Int32(G2_M_GROUP)).select(rem, fx.Int32(G2_M_GROUP))
        dn = r // gm
        return m0 + (r - dn * gm), dn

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
            if const_expr(C_ROUTE_I8):
                c_sc_sum = fx.Float32(0.0)
            for c_k in range_constexpr(C_TOPK):
                sc_b = fx.Int32(ds_bpermute(T.i32, (c_lane & fx.Int32(~7)) * fx.Int32(4), sc_raw[u][c_k]))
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
        s2_scale_stage: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, i32_rank: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_buf = lds.pool
        a_scale_lds = lds.A_scale
        # Thread-0-private control words past the A-scale bytes (CTL_* word indices).
        ctl = fx.recast_iter(fx.Int32, a_scale_lds.ptr) + n_scale_bytes // 4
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
        a_payload_blocks_per_destination = _disp_ptr(DispatchSlot.PAYLOAD_BLOCKS_PER_DESTINATION)
        a_payload_chunks_per_destination = _disp_ptr(DispatchSlot.PAYLOAD_CHUNKS_PER_DESTINATION)
        a_launch_ready = _disp_ptr(DispatchSlot.LAUNCH_READY)
        p_launch_ready = _disp_ptr(DispatchSlot.P2P_LAUNCH_READY)
        a_payload_ready_rows = _disp_ptr(DispatchSlot.PAYLOAD_READY_ROWS)

        def _ret_word(slot):
            # A word of the SDMA-return table, loaded where it is used (none stays live across the GEMMs).
            return ptr_buf_tensor(_disp_ptr(DispatchSlot.RET), fx.Int64)[fx.Int32(int(slot))]

        def _ret_state(word):
            # Address of a descriptor / state word (ret_desc_layout offsets; `word` may be traced).
            return _ret_word(RetSlot.DESC) + fx.Int64(fx.Int32(word)) * fx.Int64(4)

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
            # Roles by workgroup id, not by arrival: a GEMM1 team (same XCD w % 8, same w // 64) holds consecutive
            # tickets, so the owner, the payload producers and the presend consumers fill whole teams and no team
            # waits for one late member.
            ticket = (fx.block_idx.x >> fx.Int32(6)) * fx.Int32(64) + (fx.block_idx.x & fx.Int32(7)) * fx.Int32(8) + (
                (fx.block_idx.x >> fx.Int32(3)) & fx.Int32(7))
        gate_addr = a_epoch_gate + fx.Int64(grid_epoch_slot * 4)
        gate_epoch = fx.Int32(generation + fx.Int64(1))
        owner = ticket == fx.Int32(0)
        producer = (ticket > fx.Int32(0)) & (ticket <= fx.Int32(dispatch_blocks))
        producer_slot = ticket - fx.Int32(1)

        if const_expr(DISP_EARLY_HIST):  # noqa: SIM102
            # Rank-local only: overlaps the owner's launch handshake.
            if producer:
                emit_dispatch_hist(
                    num_waves=NUM_WAVES, fz_k=fz_k, fz_total_experts=fz_total_experts, addr_disp=addr_disp,
                    i32_cur_tok=i32_cur_tok, addr_in_idx=addr_in_idx, dispatch_blocks=dispatch_blocks,
                    producer_slot=producer_slot, bucket_cap=fz_mtpr,
                    addr_inv=_ret_word(RetSlot.INV) if RET_SDMA else None,
                )

        if owner:
            next_parity_lane = fx.Int32(0)
            launch_epoch_lane = fx.Int32(0)
            if tid == fx.Int32(0):
                old_parity = parity_rsrc[fx.Int32(0)]
                next_parity_lane = old_parity ^ fx.Int32(1)
                previous_expected = expected_rsrc[next_parity_lane]
                next_expected = previous_expected + fx.Int32(fz_npes)
                buf_copy_store(expected_rsrc, next_parity_lane, next_expected)
                launch_epoch_lane = (
                    (next_expected // fx.Int32(fz_npes)) * fx.Int32(2) - next_parity_lane
                )
            next_parity = fx.Int32(fx.rocdl.readfirstlane(T.i32, next_parity_lane))
            launch_epoch = fx.Int32(fx.rocdl.readfirstlane(T.i32, launch_epoch_lane))
            if const_expr(C_TOK_WAIT):
                # Before this rank's launch-ready store: no peer closes a GEMM2 row of this launch until then.
                tok_ready_rsrc = ptr_buf_tensor(c_tok_ready, fx.Int32)
                for _ti in range_constexpr(ceildiv(C_MTPR, TOTAL_THREADS)):
                    clr_tok = tid + fx.Int32(_ti * TOTAL_THREADS)
                    if clr_tok < c_cur_tok:
                        buf_copy_store(tok_ready_rsrc, clr_tok, fx.Int32(0))
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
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
                if const_expr(G1_TEAM or G1_XCDN):
                    # The run head (word 0) and every team's arrival / start / publish words restart at zero.
                    if tid < fx.Int32(8 * 16):
                        buf_copy_store(ptr_buf_tensor(a_work_head, fx.Int32), tid, fx.Int32(0))
                    if const_expr(not DISP_EARLY_HIST):
                        buf_copy_store(ptr_buf_tensor(a_group_done, fx.Int32), fx.Int32(0), fx.Int32(0))
                # Rank-local G1 completion entries and G2 claim heads restart every launch; they are
                # cleared before the gate so no CTA of this launch can observe stale values.
                ctr_rsrc = ptr_buf_tensor(addr_mtile_ctr, fx.Int32)
                if tid == fx.Int32(0):
                    for shard in range_constexpr(G2_SHARDS):
                        buf_copy_store(ctr_rsrc, fx.Int32(G2_HEAD_BYTE_OFF // 4 + shard * 16), fx.Int32(0))
                    if const_expr(G2_XCDN):
                        # The tail head (word 1 of head 0's line).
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
                if const_expr(RET_SDMA):
                    # The return state restarts every launch (a CUDA graph replays the kernel): no expert has a
                    # closed m-block, none is sent, no poster, no CTA finished the Combine.
                    ret_desc_rsrc = ptr_buf_tensor(_ret_word(RetSlot.DESC), fx.Int32)
                    if tid < fx.Int32(fz_epr):
                        buf_copy_store(ret_desc_rsrc, fx.Int32(RET_L["cnt"]) + tid, fx.Int32(0))
                    if tid == fx.Int32(0):
                        for ret_w in ("claim", "next", "cdone"):
                            buf_copy_store(ret_desc_rsrc, fx.Int32(RET_L[ret_w]), fx.Int32(0))
                    if tid < fx.Int32(fz_npes):
                        buf_copy_store(ret_desc_rsrc, fx.Int32(RET_L["nchunk"]) + tid, fx.Int32(0))
                    if const_expr(RET_DBG & 1):  # noqa: SIM102
                        if tid == fx.Int32(0):
                            buf_copy_store(ret_desc_rsrc, fx.Int32(RET_L["closed"]), fx.Int32(0))

            if const_expr(DISP_EARLY_CLEAR):
                # The cleared words are rank-local (no peer writes them), so they are cleared while the
                # launch-ready stores travel and the peers' arrive.
                if tid < fx.Int32(fz_npes):
                    _send_launch_ready(_peer())
                _clear_local()
                if tid < fx.Int32(fz_npes):
                    _wait_launch_ready(_peer())
            else:
                if tid < fx.Int32(fz_npes):
                    peer = _peer()
                    _send_launch_ready(peer)
                    _wait_launch_ready(peer)
                _clear_local()
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            comm_ops.fence_system_release()
            fx.barrier()
            if tid == fx.Int32(0):
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                comm_ops.fence_agent_release()
                buf_copy_store(parity_rsrc, fx.Int32(0), next_parity)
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

        payload_parity = buf_copy_load(parity_rsrc, fx.Int32(0), cache_modifier=_SC0_CACHE)
        payload_expected = buf_copy_load(expected_rsrc, payload_parity, cache_modifier=_SC0_CACHE)

        if owner:
            emit_dispatch_plan(
                num_waves=NUM_WAVES, fz_npes=fz_npes, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                fz_tile_m=fz_tile_m, fz_total_experts=fz_total_experts, addr_disp=addr_disp, parity=payload_parity,
                expected=payload_expected, dispatch_blocks=dispatch_blocks, payload_chunk_rows=payload_chunk_rows,
                payload_min_blocks=payload_min_blocks, payload_small=DISP_PMB_SMALL, parallel_plan=PLAN_PAR,
                payload_max_blocks=DISP_PMB_MAX,
                g2_skip_bm=S2_BM if G2_SKIP_PAD else 0, g2_fold_mark=G2_FOLD, lean_plan=PLAN_LEAN, tag_counts=PLAN_TAG,
                bucket_pairs=DISP_BUCKET, ordered_rows=DISP_ORDERED, ordered_claim=G1_ORD_CLAIM,
                ret=(_ret_word(RetSlot.DESC), _ret_word(RetSlot.OPFX), S2_BM, G2_FOLD) if RET_SDMA else None,
            )

        presend_limit = None
        if const_expr(DISP_PRESEND_ROWS > 0):
            presend_limit = fx.Int32(DISP_PRESEND_ROWS) // (i32_cur_tok > fx.Int32(0)).select(i32_cur_tok, fx.Int32(1))
            presend_limit = (presend_limit < fx.Int32(DISP_PRESEND)).select(fx.Int32(DISP_PRESEND), presend_limit)
            presend_limit = (presend_limit > fx.Int32(64)).select(fx.Int32(64), presend_limit)
        def _ordered_rows():
            # fmt: off
            emit_ordered_rows(num_waves=NUM_WAVES, fz_k=fz_k, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                fz_npes=fz_npes, fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales, addr_disp=addr_disp,
                addr_in_tok=addr_in_tok, addr_in_sc=addr_in_sc, addr_in_idx=addr_in_idx, parity=payload_parity,
                expected=payload_expected, lds_pool_ptr=lds.pool.ptr, fz_unit_i32=fz_unit_i32)
            # fmt: on

        if const_expr(DISP_ORDERED):
            assert DISP_BUCKET and DISP_BATCH and G1_DEDUP and DISP_PRESEND > 0
            # No expert's rows ride with the payload tasks.
            presend_limit = fx.Int32(fz_epr)
            assert DISP_ORDERED < launch_grid_x
            if ticket >= fx.Int32(max(launch_grid_x - DISP_ORDERED, dispatch_blocks + 1)):
                _ordered_rows()
        elif const_expr(DISP_PRESEND > 0):  # noqa: SIM102
            if ticket > fx.Int32(dispatch_blocks):
                # fmt: off
                emit_presend(num_waves=NUM_WAVES, fz_k=fz_k, fz_epr=fz_epr, fz_mtpr=fz_mtpr, rank=i32_rank,
                    fz_npes=fz_npes, fz_total_experts=fz_total_experts, fz_nbytes=fz_nbytes, fz_n_i32=fz_n_i32,
                    fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales, addr_disp=addr_disp,
                    addr_in_tok=addr_in_tok, addr_in_sc=addr_in_sc, addr_in_idx=addr_in_idx, i32_cur_tok=i32_cur_tok,
                    worker=ticket - fx.Int32(dispatch_blocks + 1), workers=fx.Int32(launch_grid_x - 1 - dispatch_blocks),
                    payload_epoch=(payload_expected // fx.Int32(fz_npes)) * fx.Int32(2) - payload_parity,
                    presend_experts=DISP_PRESEND, presend_limit=presend_limit, fz_unit_i32=fz_unit_i32)
                # fmt: on

        if producer:
            emit_dispatch_group(
                num_waves=NUM_WAVES, fz_k=fz_k, fz_total_experts=fz_total_experts, addr_disp=addr_disp,
                i32_cur_tok=i32_cur_tok, addr_in_idx=addr_in_idx, dispatch_blocks=dispatch_blocks,
                producer_slot=producer_slot, parity=payload_parity, expected=payload_expected,
                bucket_cap=fz_mtpr if DISP_BUCKET else 0,
            )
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
            if payload_active:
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
                    presend_experts=DISP_PRESEND, bucket_pairs=DISP_BUCKET, presend_limit=presend_limit,
                    hoist_peer=DISP_PEER_HOIST, fz_unit_i32=fz_unit_i32, pre_info=G2_PRE,
                )
            if const_expr(DISP_ORDERED > launch_grid_x - 1 - dispatch_blocks):  # noqa: SIM102
                if ticket >= fx.Int32(launch_grid_x - DISP_ORDERED):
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

        if const_expr(G1_TEAM):
            # Workgroup w runs on XCD w % 8; its in-XCD index w // 8 picks the team (index // 8) and the member.
            t_team = (fx.block_idx.x & fx.Int32(7)) * fx.Int32(4) + (fx.block_idx.x >> fx.Int32(6))
            t_member = (fx.block_idx.x >> fx.Int32(3)) & fx.Int32(7)
            t_arr = a_work_head + fx.Int64(fx.Int32(16) + t_team) * fx.Int64(4)
            t_start = a_work_head + fx.Int64(fx.Int32(48) + t_team) * fx.Int64(4)
            t_pub = a_work_head + fx.Int64(fx.Int32(80) + t_team) * fx.Int64(4)
            t_round_ptr = ctl + CTL_TEAM_ROUND
            t_leave_ptr = ctl + CTL_TEAM_LEAVE

            def _team_spin_ge(addr, target):
                # A zero RMW reads the word coherently at agent scope.
                cur = fx.Int32(comm_ops.atomic_add_agent(addr, fx.Int32(0)))
                while cur < target:
                    cur = fx.Int32(comm_ops.atomic_add_agent(addr, fx.Int32(0)))
                return cur

            def _team_start():
                # Thread 0: this member is ready for its K-loop (or has no tile this round); every member of the
                # round's team passes together.
                t_rnd = fx.Int32(fx.ptr_load(t_round_ptr, result_type=T.i32))
                comm_ops.atomic_add_agent(t_start, fx.Int32(1))
                _team_spin_ge(t_start, t_rnd * fx.Int32(G1_TEAM_SIZE))

        g1_row_map = None
        if const_expr(G1_DEDUP):
            row_arrived = _disp_ptr(DispatchSlot.ROW_ARRIVED)

            def _wait_rows(srcs):
                # The launch epoch sits in a thread-0-private LDS word written before the GEMM1 loop.
                epoch = ctl[CTL_EPOCH]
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
                "srcmap": ptr_buf_tensor(_disp_ptr(DispatchSlot.SRCMAP), fx.Int32), "x_token": 0,
                "x_bytes": fz_npes * fz_mtpr * fz_nbytes, "scale_token": 0, "rows": fz_npes * fz_mtpr,
                "wait": _wait_rows,
            }
        g1_runners = build_fused_gemm1(
            x_tensor=x, w_rsrc=w_rsrc,
            sw_rsrc=sw_rsrc, sx_rsrc=sx_rsrc, out_rsrc=out_rsrc, os_rsrc=os_rsrc,
            trb_rsrc=trb_rsrc, tib_rsrc=trb_rsrc, expert_rsrc=expert_rsrc, out_tensor=out,
            a_buf=a_buf, a_scale_lds=a_scale_lds, c_tile=c_tile,
            model_dim=model_dim, inter_dim=inter_dim, sort_block_m=sort_block_m,
            tile_n=tile_n, num_waves=NUM_WAVES, n_per_wave=n_per_wave, wave_id=wave_id,
            m_repeat=M_REPEAT, num_acc_n=NUM_ACC_N, a_k_step_bytes=A_K_STEP_BYTES,
            total_threads=TOTAL_THREADS, k_iters=K_ITERS, a_lds_i32=a_lds_i32,
            n_tiles=N_TILES, experts_per_rank=fz_epr, b_cache_modifier=b_cache_modifier,
            swizzle_a=swizzle_a, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor,
            async_a_copy=async_a_copy, use_tile_resource=use_tile_resource, indirect_input=False,
            evec=G1_EPI_VEC, swiglu_limit=swiglu_limit, out_cache_modifier=G1_OUT_CACHE, tile_zero=True,
            fused_v8=True, epi_lean=G1_EPI_LEAN, short_rows=G1_SHORT_ROWS, fold_rows=G1_FOLD, row_map=g1_row_map,
            a_async_lds=G1_A_ASYNC, ascale_packed=G1_AS_PACK, a_dtype=a_dtype, pair_k=G1_PAIR_K,
        )
        _do_scheduled_tile = g1_runners[1]
        _do_short_tile = g1_runners[2] if G1_SHORT_ROWS else None
        _do_fold_tile = g1_runners[3] if G1_FOLD else None
        _do_mid_tile = None
        if const_expr(G1_MID_ROWS > 0):
            _do_mid_tile = build_fused_gemm1(
                x_tensor=x, w_rsrc=w_rsrc,
                sw_rsrc=sw_rsrc, sx_rsrc=sx_rsrc, out_rsrc=out_rsrc, os_rsrc=os_rsrc,
                trb_rsrc=trb_rsrc, tib_rsrc=trb_rsrc, expert_rsrc=expert_rsrc, out_tensor=out,
                a_buf=a_buf, a_scale_lds=a_scale_lds, c_tile=c_tile,
                model_dim=model_dim, inter_dim=inter_dim, sort_block_m=sort_block_m,
                tile_n=tile_n, num_waves=NUM_WAVES, n_per_wave=n_per_wave, wave_id=wave_id,
                m_repeat=M_REPEAT, num_acc_n=NUM_ACC_N, a_k_step_bytes=A_K_STEP_BYTES,
                total_threads=TOTAL_THREADS, k_iters=K_ITERS, a_lds_i32=a_lds_i32,
                n_tiles=N_TILES, experts_per_rank=fz_epr, b_cache_modifier=b_cache_modifier,
                swizzle_a=swizzle_a, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor,
                async_a_copy=async_a_copy, use_tile_resource=use_tile_resource, indirect_input=False,
                evec=G1_EPI_VEC, swiglu_limit=swiglu_limit, out_cache_modifier=G1_OUT_CACHE, tile_zero=True,
                fused_v8=True, epi_lean=G1_EPI_LEAN, short_rows=G1_MID_ROWS, row_map=g1_row_map,
                a_async_lds=G1_A_ASYNC, ascale_packed=G1_AS_PACK, a_dtype=a_dtype, pair_k=G1_PAIR_K,
            )[2]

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
        if tid == fx.Int32(0):
            fx.ptr_store(fx.Int32(-1), pub_slot)
            if const_expr(G1_TEAM):
                fx.ptr_store(fx.Int32(0), t_round_ptr)
                fx.ptr_store(fx.Int32(0), t_leave_ptr)
            if const_expr(G1_XCDN):
                fx.ptr_store(fx.Int32(0), ctl + CTL_TEAM_LEAVE)
            if const_expr(G2_EARLY_K > 0):
                if const_expr(G1_TEAM):
                    # Whole teams leave early: every XCD keeps the same number of early workgroups.
                    early_cta = ((xcd_index >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                elif const_expr(G2_EARLY_XCD):
                    early_cta = (xcd_index % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                else:
                    early_cta = ((ticket // fx.Int32(8)) % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
                early_p = fx.Int32(G2_EARLY_P)
                if const_expr(G2_EARLY_P_MID):
                    early_p = (i32_cur_tok <= fx.Int32(G2_EARLY_MID_TOK)).select(fx.Int32(G2_EARLY_P_MID), early_p)
                early_thr = early_cta.select(total_work * early_p // fx.Int32(16), total_work)
                if const_expr(G1_XCDN):
                    # The early workgroup's limit, in tasks of its own XCD head.
                    x_tasks = (num_m_tiles // fx.Int32(8)) * fx.Int32(N_TILES)
                    fx.ptr_store(early_cta.select(x_tasks * early_p // fx.Int32(16), x_tasks), early_word)
                elif const_expr(G1_TEAM):
                    # The team leader's limit, in runs.
                    fx.ptr_store(early_cta.select(g1_total_runs * early_p // fx.Int32(16), g1_total_runs), early_word)
                else:
                    fx.ptr_store((early_thr << fx.Int32(3)) | work_shard, early_word)
            if const_expr(G1_ORD_CLAIM):
                # The plan published its tile order with a system release.
                comm_ops.fence_system_acquire()
            ready_order = ptr_buf_tensor(_disp_ptr(DispatchSlot.READY_TILE_TAIL), fx.Int32)[fx.Int32(1)]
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
                if const_expr(G1_FOLD):
                    # Bit 30: a folded stripe, which also completes the next m-tile's stripe.
                    if done_work >= fx.Int32(0):
                        done_ctr = addr_mtile_ctr + fx.Int64(
                            (done_work & fx.Int32(0x3FFFFFFF)) // fx.Int32(N_TILES)) * fx.Int64(4)
                        comm_ops.atomic_add_system(done_ctr, fx.Int32(1))
                        if done_work >= fx.Int32(1 << 30):
                            comm_ops.atomic_add_system(done_ctr + fx.Int64(4), fx.Int32(1))
                else:
                    if done_work >= fx.Int32(0):
                        comm_ops.atomic_add_system(
                            addr_mtile_ctr + fx.Int64(done_work // fx.Int32(N_TILES)) * fx.Int64(4),
                            fx.Int32(1),
                        )
                work = fx.Int32(0)
                if const_expr(G1_XCDN):
                    x_own = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                    x_full = (num_m_tiles // fx.Int32(8)) * fx.Int32(N_TILES)
                    work = fx.Int32(-1)
                    if fx.Int32(fx.ptr_load(ctl + CTL_TEAM_LEAVE, result_type=T.i32)) == fx.Int32(0):
                        for x_i in range_constexpr(8):
                            if work < fx.Int32(0):
                                x_y = (x_own + fx.Int32(x_i)) & fx.Int32(7)
                                x_t = fx.Int32(comm_ops.atomic_add_agent(
                                    a_work_head + fx.Int64(x_y) * fx.Int64(64), fx.Int32(1)))
                                if x_t < x_full:
                                    x_q = x_t // fx.Int32(N_TILES)
                                    x_r = x_t - x_q * fx.Int32(N_TILES)
                                    x_m = x_q * fx.Int32(8) + (x_r < fx.Int32(8)).select(x_r, x_y)
                                    x_n = (x_r < fx.Int32(8)).select(x_y, x_r)
                                    # (Following the plan's ready queue here was slower with a hot expert: 8.86 vs
                                    # 6.89 ms.)
                                    work = x_m * fx.Int32(N_TILES) + x_n
                                    if const_expr(x_i == 0):  # noqa: SIM102
                                        if x_t >= fx.Int32(fx.ptr_load(early_word, result_type=T.i32)):
                                            # An early workgroup: this is its last GEMM1 unit.
                                            fx.ptr_store(fx.Int32(1), ctl + CTL_TEAM_LEAVE)
                        if work < fx.Int32(0):
                            # The m-tiles past the last full group of 8, n-tile innermost (head word 1).
                            x_tt = fx.Int32(comm_ops.atomic_add_agent(a_work_head + fx.Int64(4), fx.Int32(1)))
                            x_w = (num_m_tiles // fx.Int32(8)) * fx.Int32(8 * N_TILES) + x_tt
                            if x_w < total_work:
                                work = x_w
                elif const_expr(G1_TEAM):
                    # Round g: the first member to arrive claims the team's run and publishes
                    # (g + 1) << 16 | last << 15 | run + 1 (run + 1 == 0: the team leaves GEMM1; last: it leaves at
                    # its next round). All 8 members passed the previous round's start together, so the arrival
                    # count of round g starts at 8 g.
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
                        # The publish word only grows within a launch: an atomic add of the difference stores it.
                        t_old = fx.Int32(comm_ops.atomic_add_agent(t_pub, fx.Int32(0)))
                        comm_ops.atomic_add_agent(t_pub, t_word - t_old)
                    else:
                        t_word = _team_spin_ge(t_pub, (t_g + fx.Int32(1)) << fx.Int32(16))
                    t_run = (t_word & fx.Int32(0x7FFF)) - fx.Int32(1)
                    fx.ptr_store((t_word >> fx.Int32(15)) & fx.Int32(1), t_leave_ptr)
                    fx.ptr_store(t_g + fx.Int32(1), t_round_ptr)
                    # -1: the team leaves; -2: this member has no m-tile in the run (the last, short group).
                    work = fx.Int32(-1)
                    if t_run >= fx.Int32(0):
                        t_grp = t_run // fx.Int32(N_TILES)
                        t_m = t_grp * fx.Int32(G1_TEAM_SIZE) + t_member
                        work = (t_m < num_m_tiles).select(
                            t_m * fx.Int32(N_TILES) + (t_run - t_grp * fx.Int32(N_TILES)), fx.Int32(-2))
                elif fx.Int32(fx.ptr_load(ready_slot_ptr, result_type=T.i32)) == fx.Int32(0):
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
                if const_expr(G1_ORD_CLAIM):  # noqa: SIM102
                    if work >= fx.Int32(0):
                        o_m = work // fx.Int32(N_TILES)
                        o_tile = load_at(AddrBuffer(_disp_ptr(DispatchSlot.TILE_ORDER)), o_m, fx.Int32, 1)
                        work = work + (o_tile - o_m) * fx.Int32(N_TILES)
                fx.ptr_store(work, work_word)
            fx.barrier()
            work = fx.Int32(fx.ptr_load(work_word, result_type=T.i32))
            if const_expr(G1_FOLD):
                # Thread 0 picks the stripe's tile: 1 full, 2 short (an expert's only tile), 3 full + the
                # following short tail of its expert, 4 nothing (that tail, run by mode 3), 5 mid (an expert's last tile
                # with more than g1_short_rows and at most g1_mid_rows rows), 0 no work.
                if tid == fx.Int32(0):
                    g1_mode = ((work >= fx.Int32(0)) & (work < total_work)).select(fx.Int32(1), fx.Int32(0))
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
                            # No tile this round: the member still counts toward its team's start.
                            _team_start()
                    fx.ptr_store(g1_mode, has_work_word)
                fx.barrier()
                g1_mode = fx.ptr_load(has_work_word)
                if g1_mode != fx.Int32(0):
                    # With G1_DEDUP the tile acquires once its rows landed (g1_row_map wait); thread 0 acquired
                    # the tile's srcmap above.
                    if const_expr(not G1_DEDUP):
                        comm_ops.fence_system_acquire()
                    if g1_mode == fx.Int32(1):
                        _do_scheduled_tile(work)
                    if g1_mode == fx.Int32(3):
                        _do_fold_tile(work)
                    if g1_mode == fx.Int32(2):
                        _do_short_tile(work)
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
        # g2_a_ahead: thread 0's descriptor of the successor whose A copies the current unit issues (word 5), and
        # of the unit the loop head just broadcast (word 6): m-block | fold << 30, -1 none.
        g2_pnext = g2_scratch + 5
        g2_pcur = g2_scratch + 6
        if tid == fx.Int32(0):
            fx.ptr_store(fx.Int32(-1), g2_ahead_has)
            fx.ptr_store(fx.Int32(-1), g2_pnext)
            fx.ptr_store(fx.Int32(-1), g2_pcur)

        g2_tile_order = _disp_ptr(DispatchSlot.TILE_ORDER) if G1_ORD_CLAIM else None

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
                g2_xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
                for g2_i in range_constexpr(8):
                    if g2_has == fx.Int32(0):
                        g2_sh = (g2_xcd + fx.Int32(g2_i)) & fx.Int32(7)
                        g2_j = fx.Int32(comm_ops.atomic_add_agent(
                            addr_mtile_ctr + fx.Int64(G2_HEAD_BYTE_OFF) + fx.Int64(g2_sh) * fx.Int64(64),
                            fx.Int32(1)))
                        g2_q = g2_j // fx.Int32(G2_XCD_CHUNK)
                        g2_u = (g2_q * fx.Int32(8) + g2_sh) * fx.Int32(G2_XCD_CHUNK) + (
                            g2_j - g2_q * fx.Int32(G2_XCD_CHUNK))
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
            # Thread 0, before the unit's K-loop: claim the successor; it is preloaded when it runs (not skipped)
            # and its GEMM1 m-tile is already complete (no spin here: an unfinished one is preloaded by itself).
            if tid == fx.Int32(0):
                g2_next = _g2_claim()
                fx.ptr_store(g2_next[0], g2_ahead_unit)
                fx.ptr_store(g2_next[1], g2_ahead_has)
                g2_desc = fx.Int32(-1)
                if const_expr(not G2_A_AHEAD_CLAIM_ONLY) and g2_next[1] != fx.Int32(0):
                    g2_am = _g2_group_decode(g2_next[0], g2_total_m, g2_tile_order)[0]
                    g2_acls = fx.ptr_load(g2_class + g2_am).to(fx.Int32)
                    if (g2_acls & fx.Int32(1)) == fx.Int32(0):
                        g2_actr = fx.Int32(comm_ops.load_i32_acquire(
                            addr_mtile_ctr + fx.Int64(g2_am * fx.Int32(S2_BM) // fx.Int32(S2_SBM)) * fx.Int64(4)))
                        if g2_actr > fx.Int32(N_TILES - 1):
                            g2_desc = g2_am | ((g2_acls & fx.Int32(2)) << fx.Int32(29))
                fx.ptr_store(g2_desc, g2_pnext)

        def _g2_ahead_desc():
            return fx.ptr_load(g2_pnext)

        def _g2_ahead_acquire():
            # Thread 0, after the unit's K-loop (none of its loads is in flight any more) and ahead of the
            # epilogue's barriers: the acquire for the successor's A rows and scales. Issued with the early claim
            # instead, a load of this unit still in flight (its A-scale rows share a cache line with the
            # successor's first row) could return after the invalidate and re-cache that line stale; seen as rare
            # wrong rows when GEMM2 follows GEMM1 closely (skewed routing).
            if tid == fx.Int32(0):
                if fx.Int32(fx.ptr_load(g2_pnext, result_type=T.i32)) >= fx.Int32(0):
                    comm_ops.fence_agent_acquire()

        if const_expr(G2_SKIP_PAD):
            # Each m-block's claim outcome depends on plan-final srcmap rows only (row 0 and row G2_FOLD of every real
            # m-block are marked real): one pass over the m-blocks here leaves each claim an LDS byte, bit 0 skipped,
            # bit 1 folding its expert's tail, bit 2 its expert's only m-block. The loop head's barrier orders it.
            g2_class = fx.recast_iter(fx.Int8, a_scale_lds.ptr) + G2_CLASS_BYTE
            g2_sm = AddrBuffer(_disp_ptr(DispatchSlot.SRCMAP))
            for g2_cm in range(tid, g2_total_m, fx.Int32(TOTAL_THREADS)):
                pc_pad_tile = g2_cm * fx.Int32(S2_BM) // fx.Int32(S2_SBM)
                pc_pad_row = trb_rsrc[pc_pad_tile] + (g2_cm * fx.Int32(S2_BM) - pc_pad_tile * fx.Int32(S2_SBM))
                pc_pad_src = load_at(g2_sm, pc_pad_row, fx.Int32, 1)
                pc_cls = ((pc_pad_src & fx.Int32(0xFFFFFF)) >= fx.Int32(fz_npes * fz_mtpr)).select(fx.Int32(1), fx.Int32(0))
                if const_expr(G2_FOLD):  # noqa: SIM102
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
                                    + (pc_next & fx.Int32(1)) * fx.Int32(S2_BM), fx.Int32, 1)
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
                fx.ptr_store(pc_cls.to(fx.Int8), g2_class + g2_cm)

        if const_expr(RET_SDMA):
            assert fz_epr <= TOTAL_THREADS

            def _ret_expert_done(e):
                # Thread 0: 1 when local expert e exists and every m-block of it that closes has closed (an expert
                # without rows is done from the start). A zero RMW reads the count coherently at agent scope.
                e_ok = e < fx.Int32(fz_epr)
                e_safe = e_ok.select(e, fx.Int32(0))
                closed = fx.Int32(comm_ops.atomic_add_agent(_ret_state(fx.Int32(RET_L["cnt"]) + e_safe), fx.Int32(0)))
                closing = ptr_buf_tensor(_ret_word(RetSlot.DESC), fx.Int32)[fx.Int32(RET_L["nclose"]) + e_safe]
                if const_expr(RET_DBG & 2):
                    early = fx.Int32(comm_ops.load_i32_global_system(_ret_state(RET_L["early"])))
                    return (e_ok & ((closed == closing) | (early != fx.Int32(0)))).select(fx.Int32(1), fx.Int32(0))
                return (e_ok & (closed == closing)).select(fx.Int32(1), fx.Int32(0))

            def _ret_post(e_next):
                # Thread 0, holding the claim; the experts below e_next are done. A source's rows are staged dense
                # in its receive order (expert major), so its rows below the first row of expert e_next are final
                # (all of them once every expert is done): post the puts of RET_CH rows they fill, in order, and
                # the partial last one once every expert is done.
                ret_desc = ptr_buf_tensor(_ret_word(RetSlot.DESC), fx.Int32)
                ret_peers = ptr_buf_tensor(_ret_word(RetSlot.PEER_BASES), fx.Int64)
                ret_dc = _ret_word(RetSlot.DEVCOMM)
                ret_stage = _ret_word(RetSlot.STAGE)
                ret_reg = _ret_word(RetSlot.REGION)
                ret_region = _ret_word(RetSlot.OFF_RECV) + fx.Int64(i32_rank) * ret_reg
                ret_all = e_next >= fx.Int32(fz_epr)
                ret_ew = ret_all.select(fx.Int32(fz_epr - 1), e_next)
                for ret_s in range_constexpr(fz_npes):
                    if i32_rank != fx.Int32(ret_s):
                        ret_w0 = fx.Int32(RET_L["put"]) + (ret_ew * fx.Int32(fz_npes) + fx.Int32(ret_s)) * fx.Int32(4)
                        ret_mark = ret_desc[ret_w0 + fx.Int32(2)] + ret_all.select(ret_desc[ret_w0 + fx.Int32(1)], fx.Int32(0))
                        ret_nc = _ret_state(RET_L["nchunk"] + ret_s)
                        ret_i0 = fx.Int32(comm_ops.atomic_add_agent(ret_nc, fx.Int32(0)))
                        ret_i = ret_i0
                        ret_peer = ret_peers[fx.Int32(ret_s)]
                        ret_go = (((ret_i + fx.Int32(1)) * fx.Int32(RET_CH) <= ret_mark)
                            | (ret_all & (ret_i * fx.Int32(RET_CH) < ret_mark))).select(fx.Int32(1), fx.Int32(0))
                        while ret_go != fx.Int32(0):
                            ret_left = ret_mark - ret_i * fx.Int32(RET_CH)
                            ret_rows = (ret_left < fx.Int32(RET_CH)).select(ret_left, fx.Int32(RET_CH))
                            ret_off = fx.Int64(ret_i * fx.Int32(RET_CH)) * fx.Int64(RET_ROW_NBYTES)
                            ret_put(
                                ret_dc, fx.Int32(ret_s),
                                ret_peer + ret_region + ret_off,
                                ret_stage + fx.Int64(ret_s) * ret_reg + ret_off,
                                fx.Int64(ret_rows) * fx.Int64(RET_ROW_NBYTES),
                                # The queue's parity picks the SDMA engine: spread the peers over both.
                                (i32_rank + fx.Int32(ret_s)) & fx.Int32(1),
                            )
                            if const_expr(RET_DBG & 1):  # noqa: SIM102
                                if ret_i < fx.Int32(RET_L["prof_n"]):
                                    comm_ops.store_i32_system(_ret_word(RetSlot.DESC),
                                        fx.Int32(RET_L["prof"] + ret_s * RET_L["prof_n"]) + ret_i,
                                        fx.Int32(comm_ops.atomic_add_agent(_ret_state(RET_L["closed"]), fx.Int32(0))))
                            ret_i = ret_i + fx.Int32(1)
                            ret_go = (((ret_i + fx.Int32(1)) * fx.Int32(RET_CH) <= ret_mark)
                                | (ret_all & (ret_i * fx.Int32(RET_CH) < ret_mark))).select(fx.Int32(1), fx.Int32(0))
                        comm_ops.atomic_add_agent(ret_nc, ret_i - ret_i0)

            def _ret_advance():
                # Thread 0: move the done-expert prefix and post the puts it completes, one poster at a time (MORI
                # loses the remote signals of concurrent puts on one queue). The claim word counts the callers
                # since it was free: the first posts; the others leave, and the poster looks again for as long as
                # one arrived while it held the claim, so no completion is lost.
                ret_claim = _ret_state(RET_L["claim"])
                ret_next = _ret_state(RET_L["next"])
                ret_mine = fx.Int32(0)
                if fx.Int32(comm_ops.atomic_add_agent(ret_claim, fx.Int32(1))) == fx.Int32(0):
                    ret_mine = fx.Int32(1)
                while ret_mine > fx.Int32(0):
                    ret_e = fx.Int32(comm_ops.atomic_add_agent(ret_next, fx.Int32(0)))
                    ret_ok = _ret_expert_done(ret_e)
                    while ret_ok != fx.Int32(0):
                        ret_e = ret_e + fx.Int32(1)
                        comm_ops.atomic_add_agent(ret_next, fx.Int32(1))
                        ret_ok = _ret_expert_done(ret_e)
                    _ret_post(ret_e)
                    ret_prev = fx.Int32(comm_ops.atomic_add_agent(ret_claim, fx.Int32(0) - ret_mine))
                    ret_mine = ret_prev - ret_mine

            def _ret_stage_rows(tx, row_base, m_block):
                # Threads tx < npes: where the unit's rows of source rank tx start in that source's dense staging
                # region (row 0 of the unit; a run that starts inside the unit gives a row below its first, so
                # the row is biased by 128 before it is widened and the bias taken off the address).
                ret_el = expert_rsrc[m_block * fx.Int32(S2_BM) // fx.Int32(S2_SBM)] - i32_rank * fx.Int32(fz_epr)
                ret_delta = ptr_buf_tensor(_ret_word(RetSlot.DESC), fx.Int32)[
                    fx.Int32(RET_L["put"]) + (ret_el * fx.Int32(fz_npes) + tx) * fx.Int32(4) + fx.Int32(3)]
                return (_ret_word(RetSlot.STAGE) + fx.Int64(tx) * _ret_word(RetSlot.REGION)
                    + fx.Int64(row_base + ret_delta + fx.Int32(128)) * fx.Int64(RET_ROW_NBYTES)
                    - fx.Int64(128 * RET_ROW_NBYTES))

            def _ret_on_close(m_block):
                # Thread 0 of an m-block's closing unit, its staged rows and scales drained: count it for its
                # expert, then send what became sendable.
                ret_tile = m_block * fx.Int32(S2_BM) // fx.Int32(S2_SBM)
                ret_el = expert_rsrc[ret_tile] - i32_rank * fx.Int32(fz_epr)
                comm_ops.atomic_add_agent(_ret_state(fx.Int32(RET_L["cnt"]) + ret_el), fx.Int32(1))
                if const_expr(RET_DBG & 1):
                    comm_ops.atomic_add_agent(_ret_state(RET_L["closed"]), fx.Int32(1))
                _ret_advance()

            if const_expr(RET_DBG & 2):  # noqa: SIM102
                if tid == fx.Int32(0):
                    _ret_advance()

        g2_active = fx.Int32(1) == fx.Int32(1)
        while g2_active:
            fx.barrier()
            if tid == fx.Int32(0):
                g2_unit = fx.ptr_load(g2_ahead_unit)
                g2_has = fx.ptr_load(g2_ahead_has)
                if g2_has < fx.Int32(0):
                    g2_now = _g2_claim()
                    g2_unit = g2_now[0]
                    g2_has = g2_now[1]
                fx.ptr_store(fx.Int32(-1), g2_ahead_has)
                if const_expr(G2_A_AHEAD):
                    fx.ptr_store(fx.ptr_load(g2_pnext), g2_pcur)
                    fx.ptr_store(fx.Int32(-1), g2_pnext)
                if const_expr(G2_M_GROUP > 0):
                    g2_wait_m = _g2_group_decode(g2_unit, g2_total_m, g2_tile_order)[0]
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
                        g2_cls = fx.ptr_load(g2_class + g2_wait_m).to(fx.Int32)
                        if (g2_cls & fx.Int32(1)) != fx.Int32(0):
                            g2_has = fx.Int32(2)
                    g2_go = g2_has == fx.Int32(1)
                    g2_claimed = g2_go.select(
                        g2_unit | ((g2_cls & fx.Int32(2)) << fx.Int32(29)) | ((g2_cls & fx.Int32(4)) << fx.Int32(27)),
                        (g2_has == fx.Int32(2)).select(fx.Int32(-2), fx.Int32(-1)))
                else:
                    g2_go = g2_has != fx.Int32(0)
                if g2_go:
                    g1_tile = g2_wait_m * fx.Int32(S2_BM) // fx.Int32(S2_SBM)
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
            g2_unit_b = Vec(g2_scratch_view.load())[0]
            # A value (not None) so the fold-less kernels can carry it through the unit's dynamic branch.
            g2_fold_b = fx.Int32(0) != fx.Int32(0)
            g2_nt_b = None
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
                    g2_m_b, g2_n_b = _g2_group_decode(g2_unit_b, g2_total_m, g2_tile_order)
                elif const_expr(G2_XCD_CHUNK > 0):
                    g2_m_b, g2_n_b = _g2_decode(g2_unit_b, g2_total_m)
                else:
                    if g2_chunked != fx.Int32(0):
                        g2_m_b, g2_n_b = _g2_decode(g2_unit_b, g2_total_m)
                    else:
                        g2_m_b = g2_unit_b // fx.Int32(g2_num_n_blocks)
                        g2_n_b = g2_unit_b - g2_m_b * fx.Int32(g2_num_n_blocks)
                g2_ahead_kw = {}
                if const_expr(G2_A_AHEAD):
                    # Whether the predecessor issued this unit's A copies (thread 0 copied its descriptor at the head).
                    g2_want = g2_fold_b.select(g2_m_b | fx.Int32(1 << 30), g2_m_b) if const_expr(G2_FOLD) else g2_m_b
                    g2_pre_b = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(g2_pcur)))
                    g2_ahead_kw = {
                        "ahead": (_g2_ahead_issue, _g2_ahead_desc, _g2_ahead_acquire),
                        "ahead_pre": (g2_pre_b == g2_want).select(fx.Int32(1), fx.Int32(0)),
                    }
                if const_expr(RET_SDMA):
                    g2_ahead_kw = {**g2_ahead_kw,
                        "ret": (i32_rank, _ret_stage_rows, _ret_on_close)}
                if const_expr(G2_PRE):
                    g2_ahead_kw = {**g2_ahead_kw, "pre": (i32_rank, _disp_ptr(DispatchSlot.PRE_STAGE),
                        _disp_ptr(DispatchSlot.PRE_PAIR_CTR))}

                def _g2_body(emit):
                    # fmt: off
                    emit(s2_lds_base, s2_aq, s2_ascale, s2_bq, s2_bscale, s2_eids, s2_stids,
                        s2_sweights, s2_trb, s2_p2p_comb_inp, fx.Int32(MAX_G2_M_BLOCKS), fx.Int32(inter_dim),
                        fx.Int32(model_dim), fx.Int32(0), fx.Int32(0),
                        g2_m_b * fx.Int32(g2_num_n_blocks) + g2_n_b, g2_m_b, tid, s2_lane, s2_wave,
                        s2_close_ctr, s2_p2p_tok_ready, s2_scale_stage, fold=g2_fold_b, claim_ahead=_g2_claim_ahead,
                        **g2_ahead_kw)
                    # fmt: on

                if const_expr(G2_NT_SINGLE):
                    if g2_nt_b:
                        _g2_body(_emit_stage2_body_nt)
                    else:
                        _g2_body(_emit_stage2_body)
                else:
                    _g2_body(_emit_stage2_body)
            if const_expr(G2_SKIP_PAD):
                g2_active = g2_unit_b != fx.Int32(-1)
            else:
                g2_active = g2_unit_b >= fx.Int32(0)

        if const_expr(RET_SDMA):  # noqa: SIM102
            # A rank without a closing m-block (no rows) still owes its peers every expert's puts.
            if tid == fx.Int32(0):
                _ret_advance()

        # Close G2 globally before opening Combine. Per-token readiness
        # is route-sensitive; a layer generation barrier is both
        # cheaper to reason about and guarantees every remote row is
        # visible before any rank starts decoding Combine input.
        c_lane = tid % fx.Int32(64)
        c_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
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
                    ready_table = ptr_buf_tensor(s2_p2p_tok_ready, fx.Int64)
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
        # top-k Stage2 rows, reduce in FP32, and store BF16 output.
        c_blocks = (c_cur_tok + fx.Int32(NUM_WAVES - 1)) // fx.Int32(NUM_WAVES)
        if const_expr(RET_SDMA):
            # Per rank d: the address of this rank's count of puts landed from d and its value at the launch's start
            # (this rank's own entry is never waited on: it reads a peer's).
            c_recv = _ret_word(RetSlot.RECV)
            c_region = _ret_word(RetSlot.REGION)
            c_inv = _ret_word(RetSlot.INV)
            c_opfx = _ret_word(RetSlot.OPFX)
            c_sig = []
            c_sig_base = []
            for c_d in range_constexpr(fz_npes):
                c_peer = (i32_rank == fx.Int32(c_d)).select(fx.Int32((c_d + 1) % fz_npes), fx.Int32(c_d))
                c_sig.append(fx.Int64(ret_sig(_ret_word(RetSlot.DEVCOMM), c_peer, (c_peer + i32_rank) & fx.Int32(1))))
                c_sig_base.append(fx.Int32(comm_ops.load_i32_global_system(
                    _ret_word(RetSlot.CONS) + fx.Int64(c_peer) * fx.Int64(4))))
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
                c_bases = []
                c_valid = []
                c_remote = []
                c_eids = []
                c_poss = []
                for c_k in range_constexpr(C_TOPK):
                    c_addr_k = c_row0 + fx.Int64(c_k) * fx.Int64(c_row_nbytes)
                    if const_expr(RET_SDMA):
                        # A route to another rank d: row opfx[expert] + inv[route] of d's receive region (d's puts
                        # are dense in this rank's routes to d, expert major, a route at its histogram slot).
                        c_eid = load_at(AddrBuffer(addr_in_idx), c_tok * fx.Int32(C_TOPK) + fx.Int32(c_k), fx.Int32, 1)
                        c_dst = c_eid // fx.Int32(fz_epr)
                        c_rem = (c_eid >= fx.Int32(0)) & (c_eid < fx.Int32(fz_total_experts)) & (c_dst != i32_rank)
                        c_pos = load_at(AddrBuffer(c_opfx), c_rem.select(c_eid, fx.Int32(0)), fx.Int32, 1,
                            C_LOAD_CACHE) + load_at(AddrBuffer(c_inv), c_tok * fx.Int32(C_TOPK) + fx.Int32(c_k),
                            fx.Int32, 1, C_LOAD_CACHE)
                        c_addr_k = c_rem.select(
                            c_recv + fx.Int64(c_dst) * c_region + fx.Int64(c_pos) * fx.Int64(c_row_nbytes), c_addr_k)
                        c_remote.append(c_rem)
                        c_eids.append(c_eid)
                        c_poss.append(c_pos)
                    c_base_k = _wave_uniform_i64(c_addr_k)
                    c_bases.append(c_base_k)
                    c_rsrcs.append(create_buffer_resource_from_addr(c_base_k))
                    if const_expr(RET_SDMA):
                        # Bounded: the masked scale loads (offset 0x7FFFFFFF) must not reach memory, which past a
                        # receive region need not be mapped.
                        c_srsrcs.append(create_buffer_resource_from_addr(c_base_k + fx.Int64(model_dim),
                            num_records_bytes=RET_ROW_NBYTES - model_dim))
                    else:
                        c_srsrcs.append(create_buffer_resource_from_addr(c_base_k + fx.Int64(model_dim)))
                    if const_expr(not RET_SDMA):
                        c_eid = load_at(AddrBuffer(addr_in_idx), c_tok * fx.Int32(C_TOPK) + fx.Int32(c_k), fx.Int32, 1)
                        c_eids.append(c_eid)
                    c_valid.append((c_eid >= fx.Int32(0)) & (c_eid < fx.Int32(fz_total_experts)))
                c_use = c_valid
                if const_expr(G2_PRE):
                    # Of a token's rows on another rank only the lowest slot's is read: it holds their sum.
                    c_use = []
                    for c_k in range_constexpr(C_TOPK):
                        c_dst = c_eids[c_k] // fx.Int32(fz_epr)
                        c_low = fx.Int32(1) == fx.Int32(1)
                        for c_j in range_constexpr(c_k):
                            c_low = c_low & ~(c_valid[c_j] & (c_eids[c_j] // fx.Int32(fz_epr) == c_dst))
                        c_use.append(c_valid[c_k] & ((c_dst == i32_rank) | c_low))
                        # An unread row gets a zero bound: its loads return zeros without a memory access.
                        c_bound = c_use[c_k].select(fx.Int64(0xFFFFFFFF), fx.Int64(0))
                        c_rsrcs[c_k] = create_buffer_resource_from_addr(c_bases[c_k], num_records_bytes=c_bound)
                        c_srsrcs[c_k] = create_buffer_resource_from_addr(c_bases[c_k] + fx.Int64(model_dim),
                            num_records_bytes=c_bound)
                c_out_rsrc = create_buffer_resource_from_addr(
                    _wave_uniform_i64(c_comb_out + fx.Int64(c_tok) * fx.Int64(C_OUT_BYTES))
                )
                if const_expr(C_TOK_WAIT):
                    c_nvalid = fx.Int32(0)
                    for c_k in range_constexpr(C_TOPK):
                        c_counted = c_valid[c_k]
                        if const_expr(RET_SDMA):
                            # tok_ready counts the rows from this rank's own experts only.
                            c_counted = c_counted & (c_eids[c_k] // fx.Int32(fz_epr) == i32_rank)
                        c_nvalid = c_nvalid + c_counted.select(fx.Int32(1), fx.Int32(0))
                    if c_lane == fx.Int32(0):
                        comm_ops.wait_i32_until_equals(c_tok_ready + fx.Int64(c_tok) * fx.Int64(4), c_nvalid)
                    if const_expr(RET_SDMA):
                        for c_d in range_constexpr(fz_npes):
                            # Rank c_d's puts this token needs: up to the one that holds its last row there (put i
                            # carries rows [i * RET_CH, (i + 1) * RET_CH) of that rank's region); 0 for own experts.
                            c_need = fx.Int32(0)
                            for c_k in range_constexpr(C_TOPK):
                                c_el1 = c_poss[c_k] // fx.Int32(RET_CH) + fx.Int32(1)
                                c_here = c_remote[c_k] & (c_eids[c_k] // fx.Int32(fz_epr) == fx.Int32(c_d))
                                c_need = (c_here & (c_el1 > c_need)).select(c_el1, c_need)
                            if c_lane == fx.Int32(0):
                                # Serial-number compare: the count is the low word of a counter that is never reset.
                                c_target = c_sig_base[c_d] + c_need
                                c_landed = fx.Int32(comm_ops.load_i32_global_system(c_sig[c_d]))
                                while (c_landed - c_target) < fx.Int32(0):
                                    c_landed = fx.Int32(comm_ops.load_i32_global_system(c_sig[c_d]))
                # U-way unrolled reducer: each lane step issues U*topk independent i32
                # loads (U sub-steps 64 i32 apart via soffset) before any decode, so the
                # wave keeps U*topk VMEM requests in flight. Scales are loaded once per
                # 8-lane group (8 lanes x 4 FP8 = one 32-element block) and broadcast.
                for c_ec in range(c_lane, fx.Int32(C_MAIN_END), 64 * C_U):
                    _c_accum_step(c_ec, C_U, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_use)
                if const_expr(C_MAIN_END < C_N_I32):
                    for c_ec in range(c_lane + fx.Int32(C_MAIN_END), fx.Int32(C_N_I32), 64):
                        _c_accum_step(c_ec, 1, c_lane, c_rsrcs, c_srsrcs, c_out_rsrc, c_use)
            c_active = c_claim_b < c_blocks

        if const_expr(RET_SDMA):  # noqa: SIM102
            # The last CTA out of the Combine (every wait of the launch is over) moves the put-count bases past
            # this launch's fz_epr puts per sender, in place: the next launch (or graph replay) starts from them.
            if tid == fx.Int32(0):
                if fx.Int32(comm_ops.atomic_add_agent(_ret_state(RET_L["cdone"]), fx.Int32(1))) == fx.Int32(
                        launch_grid_x - 1):
                    for c_d in range_constexpr(fz_npes):
                        c_cons = _ret_word(RetSlot.CONS)
                        comm_ops.store_i32_system(c_cons, fx.Int32(c_d), fx.Int32(
                            comm_ops.load_i32_global_system(c_cons + fx.Int64(c_d * 4))) + (fx.Int32(
                            comm_ops.load_i32_global_system(_ret_word(RetSlot.OPFX) + fx.Int64(
                                (fz_total_experts + c_d) * 4))) + fx.Int32(RET_CH - 1)) // fx.Int32(RET_CH))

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
        s2_scale_stage: fx.Int64, c_cur_tok: fx.Int32, c_row_nbytes: fx.Int32, i32_rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale, tokens,
            addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc, addr_parity, addr_expected,
            addr_mtile_ctr, s2_aq, s2_ascale, s2_bq, s2_bscale, s2_eids, s2_cumsum, s2_max_expert_tiles,
            s2_stids, s2_sweights, s2_trb, s2_p2p_comb_inp, s2_close_ctr, s2_p2p_tok_ready,
            c_comb_inp, c_comb_out, c_tok_ready, c_comb_ctr, s2_scale_stage, c_cur_tok, c_row_nbytes, i32_rank,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu_hint,
                "rocdl.flat_work_group_size": f"{TOTAL_THREADS},{TOTAL_THREADS}",
            },
        ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

    return launch


def bind_mega_moe_stage1(*, model_dim, inter_dim, experts_per_rank, fuse_npes,
    fuse_topk, fuse_cap, fuse_mtpr, fuse_scale_dim, num_cu, fused_stage2, fused_args, fused_combine,
    fused_combine_args, sort_block_m=32, tile_n=256, tile_k=256, num_waves=4, grid_mult=4, pipe_weights=True,
    mfma_amajor=False, swizzle_a=True, async_a_copy=False, num_dispatch_cu=32,
    use_tile_resource=True, waves_per_eu_hint=2, b_nt=-1, work_shards=4, payload_chunk_rows=384,
    swiglu_limit=0.0, fused_g2_chunk=1, payload_min_blocks=0, a_dtype="fp8"):
    """The persistent kernel's launcher and its fused Stage2/Combine launch arguments.

    Returns ``(launch, fused, combine_cur_tok, combine_row_nbytes)``: ``fused`` are the i64 addresses that
    follow ``addr_expected``; the two Combine i32 follow them. ``launch`` is compile_mega_moe_stage1's
    ``lazy`` handle: pass it to ``_run_compiled`` or ``_preload_compiled`` only.
    """
    if len(fused_args) != 14:
        raise ValueError("fused Stage2 needs (mtile_ctr, 13 Stage2 runtime addresses)")
    mtile_ctr, s2_args = fused_args[0], tuple(fused_args[1:])
    c_args = tuple(fused_combine_args)
    if len(c_args) != 7:
        raise ValueError("fused Combine needs 7 runtime args")
    launch = compile_mega_moe_stage1.lazy(
        model_dim=model_dim, inter_dim=inter_dim, experts_per_rank=experts_per_rank,
        fuse_npes=fuse_npes, fuse_topk=fuse_topk, fuse_cap=fuse_cap, fuse_mtpr=fuse_mtpr,
        fuse_scale_dim=fuse_scale_dim, fused_stage2=tuple(fused_stage2), fused_combine=tuple(fused_combine),
        sort_block_m=sort_block_m, tile_n=tile_n, tile_k=tile_k, num_waves=num_waves,
        grid_mult=grid_mult, pipe_weights=pipe_weights, mfma_amajor=mfma_amajor, swizzle_a=swizzle_a,
        async_a_copy=async_a_copy, use_tile_resource=use_tile_resource,
        waves_per_eu_hint=waves_per_eu_hint, num_cu=num_cu, num_dispatch_cu=num_dispatch_cu,
        b_nt=b_nt, work_shards=int(work_shards), payload_chunk_rows=payload_chunk_rows,
        swiglu_limit=swiglu_limit, fused_g2_chunk=int(fused_g2_chunk), payload_min_blocks=int(payload_min_blocks),
        a_dtype=a_dtype,
    )
    fused = (fx.Int64(int(mtile_ctr)), *[fx.Int64(int(v)) for v in s2_args], *[fx.Int64(int(v)) for v in c_args[:5]])
    return launch, fused, int(c_args[5]), fx.Int32(int(c_args[6]))


def run_mega_moe_stage1(out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale,
    tokens, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc,
    addr_parity, addr_expected, stream, *, rank, preload=False, **config):
    """Compile (cached) and launch the persistent kernel; ``config`` is bind_mega_moe_stage1's."""
    launch, fused, c_cur_tok, c_row_nbytes = bind_mega_moe_stage1(**config)
    # preload: compile and load without dispatching (AOT bundles).
    (_preload_compiled if preload else _run_compiled)(
        launch, out, x, w, scale_x, scale_w, sorted_token_ids, expert_ids, num_valid_ids, out_scale,
        tokens, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts, addr_in_sc,
        addr_parity, addr_expected, *fused, fx.Int32(c_cur_tok), c_row_nbytes, fx.Int32(rank), stream,
    )
# fmt: on


# Bound launches kept per runtime: every (config, layer slot, weights) a model cycles through.
_LAUNCH_CACHE_MAX = 1024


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
            quant=fused_quant(a_dtype),
        ).fused_stage1.dedup_rows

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
            quant=fused_quant(a_dtype),
        ).fused_stage2.comb_tok_wait

    # fmt: off
    def __init__(self, *, rank: int, world_size: int, model_dim: int, inter_dim: int, experts: int, topk: int,
        quant: str, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
        max_tok_per_rank: int, mega_scheme: str = "fixedslot", swiglu_limit: float = 0.0,
        state_slots: int = 1, payload_arena=None, s1_output_arena=None, combine_input=None,
        quant_buffers=None):
    # fmt: on
        """``payload_arena`` / ``s1_output_arena`` / ``combine_input`` / ``quant_buffers``:
        storage shared by the routes of one MegaMoEV2 (see GroupMajorPayloadArena,
        stage1_output_buffers and FlyDSLDispatchCombineIntraNodeOp; the quant buffers are
        the FP8 (a8w4) or packed FP4 (a4w4) rows and E8M0 scales of max_tok_per_rank
        inputs); None allocates. The GEMM1 output is FP8 for both quants."""
        if quant not in FUSED_QUANTS:
            raise ValueError(f"LargeMRuntime supports quant in {FUSED_QUANTS}")
        if experts % world_size != 0:
            raise ValueError(f"experts={experts} must be divisible by world_size={world_size}")
        if max_tok_per_rank <= 0 or max_tok_per_rank & (max_tok_per_rank - 1):
            raise ValueError(f"max_tok_per_rank={max_tok_per_rank} must be a power of two")
        if not fused_layout_supported(
            arch=get_gfx_runtime(), world_size=world_size, model_dim=model_dim, inter_dim=inter_dim,
            experts=experts, topk=topk, quant=quant, swiglu_limit=float(swiglu_limit),
        ) or max_tok_per_rank not in LARGE_M_MTPRS:
            raise ValueError(
                "the large-input path requires a fused layout on gfx950 (EP8 DeepSeek-V4-Pro or EP4 / EP2 / EP8 "
                f"DeepSeek-V4.1-Flash, swiglu_limit=10) and a max_tok_per_rank in {LARGE_M_MTPRS}"
            )
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.model_dim = int(model_dim)
        self.inter_dim = int(inter_dim)
        self.experts = int(experts)
        self.epr = int(experts // world_size)
        self.topk = int(topk)
        self.mtpr = int(max_tok_per_rank)
        self._a_dtype = "fp4" if quant == "a4w4" else "fp8"
        # Packed FP4 rows hold two values a byte; the quant kernel writes them as uint8.
        self._a_row_bytes = self.model_dim // 2 if self._a_dtype == "fp4" else self.model_dim
        self._quant_dtype = torch.uint8 if self._a_dtype == "fp4" else torch.float8_e4m3fn
        # A call launches the config of its EP-wide max_tokens (the capacity's without it); the buffers below are
        # sized by the capacity's, so every bucket keeps its runtime-level knobs.
        runtime_knobs = large_m_runtime_knobs(self._select_config(self.mtpr))
        self._bucket_configs = tuple(
            dict.fromkeys(self._select_config(b) for b in large_m_buckets(self.mtpr))
        )
        if any(large_m_runtime_knobs(c) != runtime_knobs for c in self._bucket_configs):
            raise ValueError("the large-input configs of a capacity must agree on large_m_runtime_knobs")
        self.state_slots = int(state_slots)
        if self.state_slots <= 0:
            raise ValueError("state_slots must be positive")
        self.swiglu_limit = float(swiglu_limit)
        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        self.dev = torch.device("cuda", rank)
        self.max_recv = self.world_size * self.mtpr
        self._s1_scale_dim = self.model_dim // 32
        # fmt: off
        self.comb_cfg = FlyDSLDispatchCombineConfig(rank=self.rank, world_size=self.world_size,
            hidden_dim=self.model_dim, max_num_inp_token_per_rank=self.mtpr, num_experts_per_rank=self.epr,
            num_experts_per_token=self.topk, combine_dtype=torch.bfloat16,
            dispatch_dtype=_dispatch_dtype(self._a_dtype), scale_dim=self._s1_scale_dim, scale_type_size=1,
            enable_std_moe=False, enable_group_major=True, gm_unit_size=self.GM_UNIT_SIZE,
            gm_scheme=mega_scheme, gm_compact=self.GM_COMPACT,
            gm_indexed_payload=self.indexed_payload(world_size=self.world_size, model_dim=self.model_dim,
                inter_dim=self.inter_dim, experts=self.experts, max_tok_per_rank=self.mtpr, a_dtype=self._a_dtype),
            max_total_recv_tokens=self.world_size)
        # fmt: on
        self.comb_op = FlyDSLDispatchCombineIntraNodeOp(
            self.comb_cfg, gm_payload_arena=payload_arena, combine_input=combine_input
        )
        self._s1_output_arena = s1_output_arena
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
        self._active_layer_slot = 0
        self.w2 = w2
        self.w2_scale = w2_scale
        self._build_fused_stage1(w1, w1_scale)
        if quant_buffers is None:
            quant_buffers = (
                torch.empty((self.mtpr, self._a_row_bytes), dtype=self._quant_dtype, device=self.dev),
                torch.empty((self.mtpr, self._s1_scale_dim), dtype=torch.uint8, device=self.dev),
            )
        self._quant_x, self._quant_scale = quant_buffers
        # per_1x32_mx_quant writes FP4 rows as bytes.
        self._quant_x = self._quant_x.view(self._quant_dtype)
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
        metadata_blocks = ceildiv(op.num_valid_max, self.sort_block_m)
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
        # The pair order is rank-local, and a launch reads only the entries its own routes wrote, so the layer
        # slots share one copy.
        pair_order = self._allocate_pair_order()
        self._allocate_ret_sdma()
        self._allocate_pre_reduce()
        self._s1_dispatch_workspaces = [
            self._allocate_dispatch_workspace(op, metadata_blocks, pair_order)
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
        # The kernel reads the FP4 rows as bytes.
        self._s1_rx = v["rx_em"].view(torch.uint8) if self._a_dtype == "fp4" else v["rx_em"]
        self._s1_scale_i32 = v["scale_em_i32"]

        self._s1_out, self._s1_osd = stage1_output_buffers(
            self._s1_nvm, self.inter_dim, self.dev, arena=self._s1_output_arena
        )
    def _ret_profile(self):
        """ret_debug bit 0: after this runtime's third eager launch, print per peer the share of the closing
        m-blocks that had closed when 1 put and 25 / 50 / 75 / 100 % of its puts had been posted."""
        self._ret_prof_calls = getattr(self, "_ret_prof_calls", 0) + 1
        if self._ret_prof_calls != 3 or torch.cuda.is_current_stream_capturing():
            return
        torch.cuda.synchronize()
        lay = ret_desc_layout(self.world_size, self.epr)
        desc = self._ret_desc.tolist()
        total = max(sum(desc[lay["nclose"]:lay["nclose"] + self.epr]), 1)
        out = []
        for peer in range(self.world_size):
            n = desc[lay["nchunk"] + peer]
            if peer == self.rank or n == 0:
                continue
            prof = desc[lay["prof"] + peer * lay["prof_n"]:][:min(n, lay["prof_n"])]
            pick = [prof[0]] + [prof[min(len(prof) - 1, max(0, -(-len(prof) * q // 100) - 1))] for q in (25, 50, 75, 100)]
            out.append(f"peer{peer} puts={n} closed@first/25/50/75/100%=" + "/".join(f"{v / total:.2f}" for v in pick))
        print(f"[RETPROF rank{self.rank}] closing_mblocks={total} " + " ; ".join(out), flush=True)

    def _allocate_ret_sdma(self):
        """FusedStage2Knobs.ret_sdma: the MORI SDMA queues, the same-layout hipIpc arena that holds the staged GEMM2
        rows and the per-sender receive regions (SDMA copies between raw addresses of that arena, so they stay out
        of the mori symmetric heap), and the rank-local tables the kernel reads through DispatchSlot.RET. One set
        serves every layer slot: each launch rewrites what it reads."""
        self._ret_sdma = None
        self._ret_table = None
        k2 = self._select_config(self.mtpr).fused_stage2
        if not k2.ret_sdma:
            return
        from aiter.ops.communication import SdmaComm, compile_signal_read

        row_nbytes = stage2_p2p_row_nbytes(self.model_dim, "fp8_blockwise_1x32")
        if k2.row_align:
            row_nbytes = ceildiv(row_nbytes, int(k2.row_align)) * int(k2.row_align)
        # A sender's rows for this rank are at most this rank's routes; a unit's stores stay inside the staging
        # rows of its m-block (plus a folded tail), all below num_valid_max.
        region = self.mtpr * self.topk * row_nbytes
        stage_rows = int(self._s1_nvm) + 256
        sd = SdmaComm(group=None, num_queues=RET_QUEUES, device=self.dev)
        sd.reserve("ret_stage", self.world_size * region + 256 * row_nbytes)
        sd.reserve("ret_recv", self.world_size * region)
        sd.reserve("ret_scratch", (self.world_size + 1) * 64)
        sd.commit()
        self._ret_sdma = sd
        layout = ret_desc_layout(self.world_size, self.epr)
        # Put counts received so far per sender (the counters are never reset): the first launch's bases.
        counts = torch.zeros((self.world_size, RET_QUEUES), dtype=torch.int32, device=self.dev)
        compile_signal_read(self.world_size, RET_QUEUES)(
            sd.dev_comm.ptr, counts.data_ptr(), torch.cuda.current_stream().cuda_stream
        )
        torch.cuda.synchronize()
        # Sender s posts to this rank on queue (s + rank) & 1.
        ret_q = (torch.arange(self.world_size, device=self.dev) + int(self.rank)) & 1
        self._ret_cons = counts.gather(1, ret_q[:, None].long())[:, 0].contiguous()
        self._ret_desc = torch.zeros(layout["words"], dtype=torch.int32, device=self.dev)
        self._ret_inv = torch.zeros(self.mtpr * self.topk, dtype=torch.int32, device=self.dev)
        self._ret_opfx = torch.zeros(self.world_size * self.epr + self.world_size, dtype=torch.int32, device=self.dev)
        table = [0] * RET_TABLE_SIZE
        table[RetSlot.DEVCOMM] = int(sd.dev_comm.ptr)
        table[RetSlot.PEER_BASES] = sd.bases.data_ptr()
        table[RetSlot.STAGE] = sd.base + sd.offset("ret_stage")
        table[RetSlot.RECV] = sd.base + sd.offset("ret_recv")
        table[RetSlot.OFF_RECV] = sd.offset("ret_recv")
        table[RetSlot.REGION] = region
        table[RetSlot.SCRATCH] = sd.base + sd.offset("ret_scratch")
        table[RetSlot.OFF_SCRATCH] = sd.offset("ret_scratch")
        table[RetSlot.CONS] = self._ret_cons.data_ptr()
        table[RetSlot.DESC] = self._ret_desc.data_ptr()
        table[RetSlot.INV] = self._ret_inv.data_ptr()
        table[RetSlot.OPFX] = self._ret_opfx.data_ptr()
        self._ret_table = torch.tensor(table, dtype=torch.int64, device=self.dev)
        torch.cuda.synchronize()
        ms.shmem_barrier_all()

    def _allocate_pair_order(self):
        # Per-expert buckets of mtpr routes for bucket_pairs, else mtpr * topk routes.
        routes = self.mtpr * self.topk
        if self._select_config(self.mtpr).fused_stage1.bucket_pairs:
            routes = max(routes, self.world_size * self.epr * self.mtpr)
        if routes * 4 >= _BUFFER_OFFSET_ABI_BYTES:
            raise ValueError("the large-input pair order exceeds the 32-bit buffer-resource ABI")
        return torch.empty(routes, dtype=torch.int32, device=self.dev)

    def _allocate_pre_reduce(self):
        # Written and consumed within a launch (the arrival words reset by each token's last route), so the layer
        # slots share one set, as they share the pair order.
        self._pre_stage = self._pre_ctr = None
        if not self._select_config(self.mtpr).fused_stage2.pre_reduce:
            return
        pairs = (self.world_size - 1) * self.mtpr
        self._pre_stage = torch.empty(pairs * self.topk, self.model_dim, dtype=torch.bfloat16, device=self.dev)
        self._pre_ctr = torch.zeros(pairs, dtype=torch.int32, device=self.dev)

    def _allocate_dispatch_workspace(self, op, metadata_blocks, pair_order):
        total_experts = self.world_size * self.epr
        knobs = self._select_config(self.mtpr).fused_stage1
        workspace = {
            "local_hist": torch.zeros(total_experts, dtype=torch.int32, device=self.dev),
            "local_cursor": torch.zeros(total_experts + self.world_size, dtype=torch.int32, device=self.dev),
            "pair_order": pair_order,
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
            "tile_order": torch.zeros(metadata_blocks, dtype=torch.int32, device=self.dev),
            "active_payload_blocks": torch.zeros(1, dtype=torch.int32, device=self.dev),
            "payload_blocks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            "payload_chunks_per_destination": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
            "group_done": torch.zeros(self.world_size, dtype=torch.int32, device=self.dev),
        }
        workspace["bigcnt"] = _zeroed_sym((self.world_size * self.epr,), torch.int32)
        workspace["count_done"] = _zeroed_sym((2 * self.world_size,), torch.int32)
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
        table[DispatchSlot.TILE_ORDER] = workspace["tile_order"].data_ptr()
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
        if self._ret_table is not None:
            table[DispatchSlot.RET] = self._ret_table.data_ptr()
        if self._pre_stage is not None:
            table[DispatchSlot.PRE_STAGE] = self._pre_stage.data_ptr()
            table[DispatchSlot.PRE_PAIR_CTR] = self._pre_ctr.data_ptr()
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
        # Cached launches captured the previous weight pointers.
        self._launch_cache.clear()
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
        config = select_fused_config(
            tokens, self.mtpr, world_size=self.world_size, experts_per_rank=self.epr,
            model_dim=self.model_dim, inter_dim=self.inter_dim, quant=fused_quant(self._a_dtype),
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
        x_dtypes = (torch.float4_e2m1fn_x2, torch.uint8) if self._a_dtype == "fp4" else (torch.float8_e4m3fn,)
        if x.dtype not in x_dtypes or not x.is_contiguous():
            raise ValueError(f"x must be contiguous {' or '.join(str(t) for t in x_dtypes)}")
        if tuple(x.shape) != (cur_tok, self._a_row_bytes):
            raise ValueError(f"x must have shape ({cur_tok}, {self._a_row_bytes})")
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
        if not preload and self._s1_mega is run_mega_moe_stage1:
            # Launch fast path: the launcher and every argument but the inputs and the token count are fixed
            # for a (config, layer slot, weight pointers). Weights may have been reassigned since the last call
            # (see MegaMoEV2's weight attributes), so the pointers are part of the key.
            key = (
                config, self._active_layer_slot, self._s1_w1.data_ptr(), self._s1_w1_scale.data_ptr(),
                self.w2.data_ptr(), self.w2_scale.data_ptr(),
            )
            bound = self._launch_cache.get(key)
            if bound is None:
                if len(self._launch_cache) >= _LAUNCH_CACHE_MAX:
                    # Cached launches hold their W1 tensors; drop the old bindings.
                    self._launch_cache.clear()
                bound = self._launch_cache[key] = self._bind_fused_launch(config)
            launch, head, tail, c_row_nbytes, tile_m = bound
            if config.fused_stage2.ret_debug & 2 and not getattr(self, "_ret_early", False):  # noqa: SIM102
                if torch.cuda.is_current_stream_capturing():
                    # Measurement only: from the first captured launch on, every put is posted when GEMM2 starts.
                    self._ret_early = True
                    early = ret_desc_layout(self.world_size, self.epr)["early"]
                    self._ret_desc[early : early + 1].fill_(1)
            _run_compiled(
                launch, *head, fx.Int32(cur_tok), fx.Int64(x.data_ptr()), fx.Int64(topk_ids.data_ptr()),
                fx.Int64(wts.data_ptr()), fx.Int64(scales.data_ptr()), *tail, fx.Int32(cur_tok), c_row_nbytes,
                fx.Int32(self.rank), stream,
            )
            self._s1_active_tile_m = tile_m
            if config.fused_stage2.ret_debug & 1:
                self._ret_profile()
            return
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
            payload_min_blocks=config.fused_stage1.payload_min_blocks,
            swiglu_limit=self.swiglu_limit, a_dtype=self._a_dtype, preload=preload, **fused_kw)
        # fmt: on
        self._s1_active_tile_m = s1.sort_block_m

    def _bind_fused_launch(self, config):
        """(launch, leading args, args after the inputs, combine row stride, tile_m) of the active slot and
        weights; the same arguments the _s1_mega call below passes."""
        s1, fused_kw = self._fused_all_kwargs(0, config)
        # fmt: off
        launch, fused, _, c_row_nbytes = bind_mega_moe_stage1(
            model_dim=self.model_dim, inter_dim=self.inter_dim,
            experts_per_rank=self.epr, fuse_npes=self.world_size, fuse_topk=self.topk,
            fuse_cap=self._s1_cap, fuse_mtpr=self.mtpr, fuse_scale_dim=self._s1_scale_dim, num_cu=self._s1_num_cu,
            sort_block_m=s1.sort_block_m, tile_n=s1.tile_n, tile_k=s1.tile_k,
            num_waves=s1.num_waves, grid_mult=s1.grid_mult, pipe_weights=s1.pipe_weights,
            mfma_amajor=s1.mfma_amajor, swizzle_a=s1.swizzle_a,
            async_a_copy=s1.async_a_copy, num_dispatch_cu=s1.num_dispatch_cu,
            use_tile_resource=s1.use_tile_resource,
            waves_per_eu_hint=s1.waves_per_eu_hint, b_nt=s1.b_nt,
            work_shards=s1.work_shards, payload_chunk_rows=s1.payload_chunk_rows,
            payload_min_blocks=config.fused_stage1.payload_min_blocks,
            swiglu_limit=self.swiglu_limit, a_dtype=self._a_dtype, **fused_kw)
        # fmt: on
        op = self._s1_op
        head = (
            self._s1_out, self._s1_rx, self._s1_w1, self._s1_scale_i32, self._s1_w1_scale,
            op.tile_row_base, op.sorted_expert_ids, op.num_valid, self._s1_osd, fx.Int32(self._s1_nvm),
            fx.Int64(self._s1_disp.data_ptr()),
        )
        tail = (fx.Int64(self._s1_epoch_parity.data_ptr()), fx.Int64(self._s1_epoch_expected.data_ptr()), *fused)
        return launch, head, tail, c_row_nbytes, s1.sort_block_m

    def quantize(self, x_bf16):
        if x_bf16.shape[0] == 0:
            # A zero-token rank still joins the persistent protocol, but HIP
            # rejects a zero-grid quant kernel launch.
            return (
                torch.empty((0, self._a_row_bytes), dtype=_dispatch_dtype(self._a_dtype), device=self.dev),
                torch.empty((0, self._s1_scale_dim), dtype=torch.uint8, device=self.dev),
            )
        return per_1x32_mx_quant(x_bf16, quant_mode=self._a_dtype)

    def _run_joint(self, x, scales, wts, topk_ids, run_tokens, stream, slice_output, max_tokens):
        if not 0 <= run_tokens <= self.mtpr:
            raise ValueError(f"run_tokens={run_tokens} outside [0, {self.mtpr}]")
        if max_tokens is None:
            max_tokens = self.mtpr
        elif not run_tokens <= max_tokens <= self.mtpr:
            raise ValueError(f"max_tokens={max_tokens} must be in [{run_tokens}, {self.mtpr}]")
        # Launch geometry, tile_m and producer counts are part of the cross-rank wire protocol, so every rank
        # selects the config of the call's EP-wide max_tokens, at least LARGE_M_MIN_TOKENS (the MTPR config
        # without it).
        config = self._select_config(max(int(max_tokens), LARGE_M_MIN_TOKENS))
        self._run_fused_stage1(x, wts, scales, topk_ids, stream, config)
        out_tok = self.comb_op.combine_output(self.mtpr)
        return out_tok[:run_tokens] if slice_output else out_tok

    def _allocate_fused_counters(self):
        """Rank-local and symmetric counters used only by the fused single-kernel path."""
        nvm = int(self._s1_nvm)
        # Finest Stage2 BM is 16: sizes below cover every selectable Stage2/Stage1 tile pairing.
        self._fused_max_blocks = (nvm + 15) // 16
        # Counters take system-scope atomics, so they live on the (fine-grained) symmetric heap.
        # [0, max_g2_m_blocks): G1 m-tile completion entries; then 8 x 64-byte G2 claim heads.
        self._fused_mtile_ctr_arena = _zeroed_sym(
            (self.state_slots, self._fused_max_blocks + 8 * 16), torch.int32
        )
        # Per-G2-m-block n-block close counters (self-clearing by the closing block).
        self._fused_comb_mtile_ctr_arena = _zeroed_sym(
            (self.state_slots, self._fused_max_blocks + 16), torch.int32
        )
        # Rank-local FP8 row scales of the GEMM2 m-blocks (FusedStage2Knobs.scale_stage), rewritten by every
        # launch before it reads them: one buffer serves every state slot.
        self._fused_scale_stage = None
        if self._select_config(self.mtpr).fused_stage2.scale_stage:
            specs = [
                dict(large_m_kernel_specs(
                    config, model_dim=self.model_dim, inter_dim=self.inter_dim, topk=self.topk,
                    npes=self.world_size, mtpr=self.mtpr, experts_per_rank=self.epr, num_valid_max=nvm,
                )[0])
                for config in self._bucket_configs
            ]
            nbytes = max(spec["max_g2_m_blocks"] * (self.model_dim // spec["BN"]) * spec["BM"] * 16 for spec in specs)
            if nbytes >= _BUFFER_OFFSET_ABI_BYTES:
                raise ValueError("the GEMM2 scale staging buffer exceeds the 32-bit buffer-resource ABI")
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

    def _fused_all_kwargs(self, cur_tok: int, config: MegaMoEConfig):
        """Stage1 config plus the fused Stage2/Combine specs (hashable) and runtime args."""
        s1 = config.stage1
        inv = self._g2_inv
        if int(self.comb_cfg.combine_token_bytes) != 2 * self.model_dim:
            raise ValueError("the fused combine writes BF16 output rows")
        s2_spec, c_spec = large_m_kernel_specs(
            config, model_dim=self.model_dim, inter_dim=self.inter_dim, topk=self.topk,
            npes=self.world_size, mtpr=self.mtpr, experts_per_rank=self.epr, num_valid_max=int(self._s1_nvm),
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
        row_nbytes = int(dict(s2_spec)["comb_inp_nbytes"]) // (int(inv["max_tok"]) * int(inv["topk"]))
        scale_stage = 0
        if config.fused_stage2.scale_stage:
            scale_stage = self._fused_scale_stage.data_ptr()
        c_args = (
            comb_op.shmem_comb_inp_tok.data_ptr(), comb_op.shmem_comb_out_tok.data_ptr(),
            self._tok_ready.data_ptr(), self._fused_comb_ctr.data_ptr(), scale_stage, int(cur_tok),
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
        x_q = torch.empty((rows, self._a_row_bytes), dtype=self._quant_dtype, device=self.dev)
        scales = torch.empty((rows, self._s1_scale_dim), dtype=torch.uint8, device=self.dev)
        quant_blocks = (rows * self._s1_scale_dim + 63) // 64
        _preload_compiled(
            _get_quant_launcher(self.model_dim, self._a_dtype), x_bf16, x_q, scales, rows, quant_blocks, stream
        )
        wts = torch.empty((rows, self.topk), dtype=torch.float32, device=self.dev)
        topk_ids = torch.empty((rows, self.topk), dtype=torch.int32, device=self.dev)
        for config in self._bucket_configs:
            self._run_fused_stage1(x_q, wts, scales, topk_ids, stream, config, preload=True)

    def forward(self, x_bf16, wts, topk_ids, *, stream=None, slice_output=True, max_tokens=None):
        """``max_tokens``: the call's row count on its largest EP rank, identical on every rank; it selects the
        launch config (None: the capacity's)."""
        run_tokens = check_forward_inputs(
            x_bf16, wts, topk_ids, max_rows=self.mtpr, model_dim=self.model_dim, topk=self.topk, device=self.dev
        )
        # The quant kernel runs on the launch stream, ahead of the persistent kernel
        # that reads its output, into the runtime's own buffers (no allocation).
        x_q = self._quant_x[:run_tokens]
        scales = self._quant_scale[:run_tokens]
        if run_tokens:
            with torch.cuda.stream(torch_stream(stream)):
                per_1x32_mx_quant(x_bf16, quant_mode=self._a_dtype, out=(x_q, scales))
        return self._run_joint(x_q, scales, wts, topk_ids, run_tokens, stream, slice_output, max_tokens)

    def forward_prequant(self, x_q, scales, wts, topk_ids, *, stream=None, slice_output=True, max_tokens=None):
        run_tokens = int(x_q.shape[0])
        if run_tokens > self.mtpr:
            raise ValueError(f"run_tokens={run_tokens} > max_tok_per_rank={self.mtpr}")
        return self._run_joint(x_q, scales, wts, topk_ids, run_tokens, stream, slice_output, max_tokens)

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
