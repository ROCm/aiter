# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: SIM102
"""MegaMoEV2 small-input path: quant, dispatch, GEMM1, GEMM2 and combine fused into one kernel.

Dispatch publishes each route into its expert's fixed slot on the destination rank; the row itself goes once
per token and destination into a token-row region. The runtime serves up to 512
tokens per rank (1024 for the SMALL_M_LAYOUT_MAX_MTPR layouts) and owns its protocol state and combine output; inside MegaMoEV2 its payload,
GEMM1-output and combine-input storage are views of the instance's shared arenas.
"""

import functools
from dataclasses import replace
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.shmem as ms
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import cvt_pk_f32_fp8
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

from .. import communication_ops_utils as comm_ops
from ..flydsl_dispatch_combine_intranode_op import (
    FlyDSLDispatchCombineConfig,
    FlyDSLDispatchCombineIntraNodeOp,
    GroupMajorPayloadArena,
    _zeroed_sym,
    group_major_capacity,
)
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import lds_typed_ptr
from ..quant_utils import emit_mx_e8m0_scale
from ..tensor_shim import (
    _preload_compiled,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .combine_norm import (
    add_residual_and_sq,
    inv_rms_from_total_sq,
    store_normed_chunk,
    wave_inv_rms,
    wave_uniform_row_addr,
)
from .dispatch import _wave_inclusive_scan_i32, _wave_reduce_max_i32
from .gemm_ring import (
    gemm1_ring_lds_bytes,
    gemm2_ring_lds_bytes,
    make_ring_gemm1,
    make_ring_gemm2,
)
from .gemm_util import situv2_name_suffix
from .mega_moe_config import (
    FUSED_QUANTS,
    FUSED_TOKEN_BUCKETS,
    SMALL_M_MAX_MTPR,
    MegaMoEConfig,
    fused_layout_supported,
    fused_quant,
    nearest_token_bucket,
    select_fused_config,
    small_m_cu_supported,
    small_m_max_mtpr,
)
from .mega_moe_fused_gemm import AddrBuffer, load_at, store_at
from .mega_moe_stage1 import (
    _dispatch_dtype,
    stage1_output_buffers,
)
from .mega_moe_stage2 import (
    _SC0_SC1_CACHE,
    Stage2Meta,
    p2p_scatter_epilog,
)
from .quant import pack_mx_fp4_words
from .v41_shared_expert import (
    SHARED_KSPLITS,
    dense_gate_up_ksplit,
    make_v41_shared_gemm1,
    make_v41_shared_gemm2,
    v41_shared_in_layout,
    v41_shared_lds_bytes,
    v41_shared_tile,
    v41_shared_units,
    v41_shared_variants,
)
from .weights import (
    check_bindable,
    check_forward_inputs,
    check_post_combine_norm_inputs,
    contiguous_weights,
    weight_spec,
)

__all__ = ["SmallMRuntime"]


class DispatchSlot(IntEnum):
    P2P_TOKEN = 0
    P2P_SCALE = 1
    P2P_WEIGHT = 2
    P2P_SRCMAP = 3
    P2P_RUNNING = 4
    P2P_COUNT_DONE = 5
    RUNNING = 9
    COUNT_DONE = 10
    LAUNCH_EPOCH = 12  # i32 epoch of the last launch, at index entry_slot
    WORK_HEAD = 13
    GROUP_DONE = 14
    # GEMM2 and combine.
    G2_AQ = 16
    G2_ASCALE = 17
    G2_BQ = 18
    G2_BSCALE = 19
    G2_STIDS = 21
    G2_SWEIGHTS = 22
    G2_P2P_COMB_INP = 24
    G2_CNT = 25
    G2_READY = 26
    FC_CNT = 28
    FC_XDB = 29
    FC_P2P_XDB = 30
    FC_INP = 31
    FC_OUT = 32
    FC_TRECV = 33
    PLAN_NV = 34  # i64 (launch_epoch << 32 | row-count bits | num_valid): plan flag that carries num_valid
    FC_XDB_OFF = 35  # byte offset of this rank's word in every peer's FC_XDB (rank * 8)
    # Byte offsets of the token-row regions (one row per source rank and token) from the payload rows
    # and from their scales; the same on every rank (symmetric heap).
    TOKEN_ROWS = 36
    TOKEN_SCALES = 37
    # Byte offset (the same on every rank) from FC_INP to the per-token GEMM2 completion counters: two
    # parity halves of mtpr i32 (tok_done).
    TOK_DONE_OFF = 38
    # V4.1-Flash shared_in (v41_shared kernels only; rank-local): the sync words (claim head, per m-tile GEMM1 counts
    # and ready epochs, _SH_*), and the shared expert's MXFP8 activation and its scales.
    SH_SYNC = 39
    SH_ACT = 40
    SH_ACT_SCALE = 41
    # local_counts: this rank's per-expert send counters (one i32 per global expert, and a spare word; the experts
    # with routes past _LOCAL_COUNT_ROUTE_ADDS are counted in the high half of the producer count, GROUP_DONE).
    SEND_CNT = 42


DISPATCH_TABLE_SIZE = max(DispatchSlot) + 1
# Words of the SH_SYNC area (int32): the GEMM1 and GEMM2 unit claim heads, then one GEMM1 count and one ready epoch
# per 32-row m-tile.
_SH_HEAD = 0
_SH_HEAD2 = 1
# GEMM1 units stay on the producer-free CUs' CTAs while those CTAs take them all in this many turns each.
_SH_FREE_ROUNDS = 2
_SH_CNT = 16
_SH_READY = _SH_CNT + SMALL_M_MAX_MTPR // 32
_SH_SYNC_WORDS = _SH_READY + SMALL_M_MAX_MTPR // 32


def _quantize_row_mx(row_rsrc, lane, chunks, fz_scale_n_i32, fp4=False, tail_lanes=0):
    """Quantize one bf16 row per wave to MXFP8 (MXFP4 with ``fp4``) in the fixed-slot payload layout.

    Chunk c of lane l holds elements [c*1024 + l*16, +16) as one i32x4 of FP8 (i32x2 of FP4), so a 32-element
    scale group is a lane pair. Lane w < fz_scale_n_i32 returns packed scale word w (groups 4w..4w+3), matching the
    [token, n/32] u8 scales. Matches quant.per_1x32_mx_quant for finite inputs.

    ``tail_lanes`` (a multiple of 8; 0: none): the row ends in one more, partial chunk, whose values only its first
    tail_lanes lanes hold (Kimi-K3's 3584 = 3 x 1024 + 512); the other lanes load the chunk's last valid lane, and
    the caller stores none of their values.
    """
    assert (
        fz_scale_n_i32 * 4 == chunks * 32 + tail_lanes // 2
    ), "1x32 scales must cover the row"
    assert tail_lanes % 8 == 0 and 0 <= tail_lanes < 64
    mx_dtype = MxDtypeInt.FP4_E2M1 if fp4 else MxDtypeInt.FP8_E4M3
    raw = [
        load_at(row_rsrc, lane * fx.Int32(8) + fx.Int32(c * 512 + h * 4), fx.Int32, 4)
        for c in range(chunks)
        for h in range(2)
    ]
    if tail_lanes:
        tail_lane = (lane < fx.Int32(tail_lanes)).select(lane, fx.Int32(tail_lanes - 1))
        raw += [
            load_at(
                row_rsrc,
                tail_lane * fx.Int32(8) + fx.Int32(chunks * 512 + h * 4),
                fx.Int32,
                4,
            )
            for h in range(2)
        ]
    row_values = []
    e8m0_chunks = []
    for c in range_constexpr(len(raw) // 2):
        values = [
            fx.Vector(raw[2 * c + h]).bitcast(fx.BFloat16).to(fx.Float32)
            for h in range(2)
        ]
        act = [values[h][e] for h in range(2) for e in range(8)]
        local_max = fx.Float32(1e-10)
        for v in act:
            local_max = local_max.maximumf(v.maximumf(fx.Float32(0.0) - v))
        group_max = local_max.maximumf(local_max.shuffle_xor(fx.Int32(1), fx.Int32(64)))
        e8m0 = fx.Int32(
            emit_mx_e8m0_scale(
                group_max, mode=MxScaleRoundModeInt.RoundUp, dtype=mx_dtype
            )
        )
        if const_expr(fp4):
            words = pack_mx_fp4_words(act, e8m0)
        else:
            words = []
            quant_scale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            scaled = [v * quant_scale for v in act]
            for word in range_constexpr(4):
                base = word * 4
                packed = fx.rocdl.cvt_pk_fp8_f32(
                    T.i32, scaled[base], scaled[base + 1], fx.Int32(0), 0
                )
                packed = fx.rocdl.cvt_pk_fp8_f32(
                    T.i32, scaled[base + 2], scaled[base + 3], packed, 1
                )
                words.append(packed)
        row_values.append(fx.Vector.from_elements(words, fx.Int32))
        e8m0_chunks.append(e8m0)
    # Scale word w = groups 4w..4w+3 = chunk w//8, pair lanes 8*(w%8) + 2k.
    word_chunk = lane >> fx.Int32(3)
    scale = fx.Int32(0)
    for c in range_constexpr(len(e8m0_chunks)):
        word = fx.Int32(0)
        for k in range_constexpr(4):
            source_lane = (lane & fx.Int32(7)) * fx.Int32(8) + fx.Int32(2 * k)
            byte = fx.Int32(
                fx.rocdl.ds_bpermute(T.i32, source_lane * fx.Int32(4), e8m0_chunks[c])
            )
            word = word | (byte << fx.Int32(8 * k))
        scale = (word_chunk == fx.Int32(c)).select(word, scale)
    return row_values, scale


def _dispatch_tables(addr_disp, uniform):
    """The dispatch table pointers the producers use, and the table loader (SGPRs when ``uniform``)."""
    disp = ptr_buf_tensor(addr_disp, fx.Int64)

    def dp(i):
        v = disp[fx.Int32(int(i))]
        return fx.Int64(comm_ops.wave_uniform_i64(v)) if const_expr(uniform) else v

    tables = {
        "rx": dp(DispatchSlot.P2P_TOKEN),
        "sc": dp(DispatchSlot.P2P_SCALE),
        "wts": dp(DispatchSlot.P2P_WEIGHT),
        "sm": dp(DispatchSlot.P2P_SRCMAP),
        "running": dp(DispatchSlot.P2P_RUNNING),
        "source_done": dp(DispatchSlot.P2P_COUNT_DONE),
        "producer_done": dp(DispatchSlot.GROUP_DONE),
    }
    return tables, dp


def _readlane_i64(v, lane):
    """The i64 ``v`` of lane ``lane``, wave-uniform."""
    # Raw v_readlane: FlyDSL has no lane-read API with a scalar result (fx.gpu.shuffle_idx is a ds_bpermute into a
    # VGPR, which would put every remote pointer the producer sends through back in VGPRs).
    lo = fx.Uint32(fx.rocdl.readlane(T.i32, fx.Uint32(fx.Uint64(v)), lane))
    hi = fx.Uint32(fx.rocdl.readlane(T.i32, fx.Uint32(fx.Uint64(v) >> 32), lane))
    return fx.Int64((fx.Uint64(hi) << 32) | fx.Uint64(lo))


# A launch of at most this many tokens a rank spreads each token over every wave of its producer CTA
# (_spread_token): the waves send to the destinations of their own top-k slots, so a token's rows leave from all of
# them instead of one wave.
_SPREAD_MAX_TOKENS = 4


def _spread_token(i32_cur_tok, dispatch_blocks):
    """Whether the producers spread each token over their waves (few tokens: one a producer CTA)."""
    return i32_cur_tok <= fx.Int32(min(_SPREAD_MAX_TOKENS, dispatch_blocks))


def prefetch_direct_fixed_slot_token(
    *,
    fz_k,
    fz_epr,
    fz_total_experts,
    fz_dim,
    fz_scale_n_i32,
    addr_disp,
    addr_in_tok,
    addr_in_idx,
    addr_in_wts,
    i32_cur_tok,
    dispatch_blocks,
    producer_slot,
    token_offset=0,
    uniform=False,
    fz_fp4=False,
):
    """Load what the token of this wave needs ahead of the payload loop, its row quantized once to MXFP8, or MXFP4
    with fz_fp4 (1x32 E8M0 scales, bit-identical to quant.per_1x32_mx_quant).

    The wave's token is producer_slot + dispatch_blocks * warp + token_offset (one wave a CTA first), or with few
    tokens (_spread_token) producer_slot + token_offset on every wave of the CTA; lane j < fz_k holds the token's
    route j: its expert, the destination's remote pointers and its weight. ``send``: the lane is the token's first
    route to its destination, which sends the row to the destination's token-row region.
    Straight-line (no device branches) so it can run ahead of the payload loop; the token is clamped so waves
    without one read valid memory. ``uniform``: the table and remote pointers move to SGPRs, so their buffer stores
    need no waterfall loop.
    """
    assert fz_k <= 64, "one lane a route"
    tables, dp = _dispatch_tables(addr_disp, uniform)
    in_idx = ptr_buf_tensor(addr_in_idx, fx.Int32)
    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    spread = _spread_token(i32_cur_tok, dispatch_blocks)
    token = spread.select(
        producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp
    ) + fx.Int32(token_offset)
    source_token = (token < i32_cur_tok).select(token, fx.Int32(0))
    route = source_token * fx.Int32(fz_k) + (lane < fx.Int32(fz_k)).select(
        lane, fx.Int32(0)
    )
    global_expert = in_idx[route]
    valid_expert = (
        (lane < fx.Int32(fz_k))
        & (global_expert >= fx.Int32(0))
        & (global_expert < fx.Int32(fz_total_experts))
    )
    destination = valid_expert.select(global_expert, fx.Int32(0)) // fx.Int32(fz_epr)
    remote = {
        name: ptr_buf_tensor(tables[name], fx.Int64)[destination]
        for name in ("rx", "sc", "wts", "sm", "running")
    }
    send = valid_expert
    lane_destination = valid_expert.select(destination, fx.Int32(-1))
    for j in range_constexpr(fz_k - 1):
        # Raw v_readlane (scalar result), as _readlane_i64.
        dj = fx.Int32(fx.rocdl.readlane(T.i32, lane_destination, j))
        send = send & ~((fx.Int32(j) < lane) & (dj == destination))
    # Rows are whole 1024-value wave chunks, or end in a half one (_quantize_row_mx tail_lanes).
    assert fz_dim % 512 == 0, "rows must be whole 512-value half-wave chunks"
    row_values, scale = _quantize_row_mx(
        AddrBuffer(addr_in_tok + fx.Int64(source_token) * fx.Int64(2 * fz_dim)),
        lane,
        fz_dim // 1024,
        fz_scale_n_i32,
        fz_fp4,
        tail_lanes=fz_dim % 1024 // 16,
    )
    return {
        "tables": tables,
        "global_expert": global_expert,
        "valid_expert": valid_expert,
        "send": send.select(fx.Int32(1), fx.Int32(0)),
        "remote": remote,
        "row_values": row_values,
        "scale": scale,
        "weight": load_at(AddrBuffer(addr_in_wts), route, fx.Float32, 1),
        "token_rows": dp(DispatchSlot.TOKEN_ROWS),
        "token_scales": dp(DispatchSlot.TOKEN_SCALES),
    }


# fmt: off
@flyc.jit
def _send_token_rows(rpf, source_token, lane, spread, warp_u, *, num_waves, fz_k, fz_mtpr, rank, fz_nbytes,
    fz_scale_n_i32, fz_enable_scales, row_tail=0):
    """Store a prefetched token's row (and scales) once to each of its destinations. ``row_tail``: lanes of the
    row's partial last chunk (_quantize_row_mx tail_lanes; 0: whole chunks)."""
    row_tail_chunks = int(row_tail > 0)
    # The token row goes once to each destination, into its token-row region; its place does not depend
    # on the expert offsets, so it is sent before the counter atomics and overlaps their round trip.
    token_row = fx.Int64(rank * fx.Int32(fz_mtpr) + source_token)
    # A lane's payload words per 1024-value chunk (FP8: 4, FP4: 2).
    lane_i32 = len(rpf["row_values"][0])
    for j in range_constexpr(fz_k):
        # Raw v_readlane (scalar result, a uniform branch), as _readlane_i64.
        send_j = fx.Int32(fx.rocdl.readlane(T.i32, rpf["send"], j)) != fx.Int32(0)
        if send_j & (~spread | (warp_u == fx.Int32(j % num_waves))):
            destination_row = ptr_buf_tensor(
                _readlane_i64(rpf["remote"]["rx"], j) + rpf["token_rows"] + token_row * fx.Int64(fz_nbytes),
                fx.Int32, unit_elems=lane_i32)
            for i in range_constexpr(len(rpf["row_values"]) - row_tail_chunks):
                buf_copy_store(destination_row, lane + fx.Int32(i * 64), rpf["row_values"][i], fx.Int32,
                    unit_elems=lane_i32)
            if const_expr(row_tail_chunks):
                # The row's partial last chunk: its first row_tail lanes.
                if lane < fx.Int32(row_tail):
                    buf_copy_store(destination_row, lane + fx.Int32((len(rpf["row_values"]) - 1) * 64),
                        rpf["row_values"][-1], fx.Int32, unit_elems=lane_i32)
            if const_expr(fz_enable_scales):
                if lane < fx.Int32(fz_scale_n_i32):
                    ptr_buf_tensor(_readlane_i64(rpf["remote"]["sc"], j) + rpf["token_scales"]
                        + token_row * fx.Int64(fz_scale_n_i32 * 4), fx.Int32)[lane] = rpf["scale"]
# fmt: on


# fmt: off
@flyc.jit
def emit_direct_fixed_slot_payload(
    *, num_waves, fz_npes, fz_epr, fz_k, fz_cap, fz_mtpr, rank, fz_nbytes, fz_scale_n_i32, fz_enable_scales,
    i32_cur_tok, dispatch_blocks, producer_slot, parity, expected, prefetched, route_rounds, prefetch_args,
    direct_done=0, running_half=None, send_cnt=None, done_word=None, cnt_first=False, row_tail=0,
):
# fmt: on
    """Allocate and publish routes directly into destination fixed slots: each token's row once to every
    destination of its routes, into the token-row region there.

    ``running_half``: the destinations' expert counters are two halves of fz_epr; the routes count into this one,
    and their srcmap and weight go to the same half of the destinations' two halves of fz_epr * fz_cap slots.

    ``send_cnt`` (the address of this rank's per-expert send counters): a route takes its place among this rank's
    routes to its expert from a local counter, and its slot is fz_mtpr * rank + that place inside the expert's
    fz_cap = fz_npes * fz_mtpr slots. The destinations' counters are then one per expert and source rank
    (running_half: two halves of fz_epr * fz_npes): a route whose place is below _LOCAL_COUNT_ROUTE_ADDS adds one
    to its counter (without waiting for the result), and the last producer adds the rest of every expert's
    count, or with direct_done each route adds one, before the source flag. ``done_word``: an LDS word free while the producers run.
    The first route of an expert past them adds _LOCAL_COUNT_MARK to the rank's producer count.
    ``cnt_first`` (send_cnt): a token's routes count and publish before its rows are sent, so the local counter's
    result does not wait behind the remote row stores.

    ``row_tail``: lanes of the token row's partial last chunk (_quantize_row_mx tail_lanes; 0: whole chunks).
    """
    # prefetch_direct_fixed_slot_token loaded this wave's first len(prefetched) tokens ahead of the loop.
    p_source_done = prefetched[0]["tables"]["source_done"]
    a_producer_done = prefetched[0]["tables"]["producer_done"]

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)

    # A wave owns tokens (see prefetch_direct_fixed_slot_token) in route_rounds rounds; each round is a loop of at
    # most one trip, and rounds past the prefetched ones load their token in the loop.
    # Few tokens (_spread_token): every wave of the producer takes its token and sends, counts and publishes
    # the routes of its own top-k slots (slot j: wave j % num_waves).
    spread = _spread_token(i32_cur_tok, dispatch_blocks)
    warp_u = fx.Int32(fx.rocdl.readfirstlane(T.i32, warp))
    own_lane = ~spread | ((lane % fx.Int32(num_waves)) == warp)
    local_counts = send_cnt is not None
    assert not local_counts or (running_half is not None and fz_cap == fz_npes * fz_mtpr)
    half_counts = fz_epr * (fz_npes if local_counts else 1)
    # send_cnt with direct_done: the few producers of such a launch count each route at its destination.
    route_counts = fx.Int32(0) == fx.Int32(1)
    if const_expr(local_counts and direct_done):
        active_producers = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
        route_counts = active_producers <= fx.Int32(direct_done)
    for rr in range_constexpr(route_rounds):
        token = spread.select(producer_slot, producer_slot + fx.Int32(dispatch_blocks) * warp) + fx.Int32(
            rr * dispatch_blocks * num_waves)
        for source_token in range(token, i32_cur_tok, fx.Int32(fz_mtpr)):
            if const_expr(rr < len(prefetched)):
                rpf = prefetched[rr]
            else:
                rpf = prefetch_direct_fixed_slot_token(**prefetch_args, token_offset=rr * dispatch_blocks * num_waves)
            # cnt_first: the routes' counts and slots go ahead of the token's rows.
            if const_expr(not cnt_first):
                _send_token_rows(rpf, source_token, lane, spread, warp_u, num_waves=num_waves, fz_k=fz_k, fz_mtpr=fz_mtpr,
                    rank=rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales,
                    row_tail=row_tail)
            # Lane j counts and publishes route j.
            valid_expert = rpf["valid_expert"]
            safe_expert = valid_expert.select(rpf["global_expert"], fx.Int32(0))
            destination = safe_expert // fx.Int32(fz_epr)
            local_expert = safe_expert - destination * fx.Int32(fz_epr)
            running_slot = local_expert
            if const_expr(local_counts):
                running_slot = local_expert * fx.Int32(fz_npes) + rank
            if const_expr(running_half is not None):
                running_slot = running_slot + running_half * fx.Int32(half_counts)
            expert_offset = fx.Int32(0)
            if const_expr(local_counts):
                if valid_expert & own_lane:
                    expert_offset = fx.Int32(
                        comm_ops.atomic_add_agent(send_cnt + fx.Int64(safe_expert) * fx.Int64(4), fx.Int32(1)))
                    if route_counts | (expert_offset < fx.Int32(_LOCAL_COUNT_ROUTE_ADDS)):
                        comm_ops.atomic_add_system(
                            rpf["remote"]["running"] + fx.Int64(running_slot) * fx.Int64(4), fx.Int32(1))
                    if expert_offset == fx.Int32(_LOCAL_COUNT_ROUTE_ADDS):
                        # The first route past them marks the rank (the high half of its producer count): its
                        # last producer has counts to add.
                        comm_ops.atomic_add_agent(a_producer_done, fx.Int32(_LOCAL_COUNT_MARK))
            else:
                if valid_expert & own_lane:
                    expert_offset = fx.Int32(
                        comm_ops.atomic_add_system(
                            rpf["remote"]["running"] + fx.Int64(running_slot) * fx.Int64(4), fx.Int32(1)
                        )
                    )
            meta_row = local_expert * fx.Int32(fz_cap) + expert_offset
            slot_cap = fz_cap
            if const_expr(local_counts):
                meta_row = meta_row + rank * fx.Int32(fz_mtpr)
                slot_cap = fz_mtpr
            if const_expr(running_half is not None):
                meta_row = meta_row + running_half * fx.Int32(fz_epr * fz_cap)
            if valid_expert & own_lane & (expert_offset < fx.Int32(slot_cap)):
                weight_bits = fx.Vector.from_elements([rpf["weight"]], fx.Float32).bitcast(fx.Int32)[0]
                source_encoding = (rank * fx.Int32(fz_mtpr) + source_token) | (lane << fx.Int32(24))
                comm_ops.store_i32_global(rpf["remote"]["wts"] + fx.Int64(meta_row) * fx.Int64(4), weight_bits)
                comm_ops.store_i32_global(rpf["remote"]["sm"] + fx.Int64(meta_row) * fx.Int64(4), source_encoding)
            if const_expr(cnt_first):
                _send_token_rows(rpf, source_token, lane, spread, warp_u, num_waves=num_waves, fz_k=fz_k, fz_mtpr=fz_mtpr,
                    rank=rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32, fz_enable_scales=fz_enable_scales,
                    row_tail=row_tail)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    # direct_done: producers 0..active-1 carry every route; when there are few of them, each adds its share of
    # the source flag (active - 1 ones and a remainder, all positive, summing to _DIRECT_DONE_INC) to every
    # destination right after its drain.
    publish_last = warp == fx.Int32(0)
    if const_expr(direct_done):
        # A token on each producer's wave 0 first.
        active = (i32_cur_tok < fx.Int32(dispatch_blocks)).select(i32_cur_tok, fx.Int32(dispatch_blocks))
        active = (active > fx.Int32(1)).select(active, fx.Int32(1))
        direct = active <= fx.Int32(direct_done)
        if direct:
            if warp == fx.Int32(0):
                if producer_slot < active:
                    if lane < fx.Int32(fz_npes):
                        comm_ops.fence_system_release()
                        share = (producer_slot == fx.Int32(0)).select(
                            fx.Int32(_DIRECT_DONE_INC + 1) - active, fx.Int32(1))
                        remote_done = ptr_buf_tensor(p_source_done, fx.Int64)[lane]
                        done_index = parity * fx.Int32(fz_npes) + rank
                        comm_ops.atomic_add_system(remote_done + fx.Int64(done_index) * fx.Int64(4), share)
        publish_last = publish_last & ~direct
    # The last producer publishes; one lane per destination, so the remote release stores overlap.
    if const_expr(local_counts):
        # Every wave of the last producer takes part: wave 0 shares its place among the producers through LDS.
        # The place comes with the marks of the producers before it (each drained its routes before its place).
        place = fx.Int32(-1)
        if publish_last & (lane == fx.Int32(0)):
            comm_ops.fence_system_release()
            place = fx.Int32(comm_ops.atomic_add_agent(a_producer_done, fx.Int32(1)))
        if tid == fx.Int32(0):
            fx.ptr_store(place, done_word)
        fx.barrier()
        place = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(done_word).ir_value()))
        last = (place & fx.Int32(_LOCAL_COUNT_MARK - 1)) == fx.Int32(dispatch_blocks - 1)
        rest = place >> fx.Int32(16)
        if last & (rest != fx.Int32(0)):
            # Every producer's routes are counted (their atomics returned before its place): the rest of this
            # rank's count of each expert goes to its destination. The counts are read past the caches, as the
            # counters are zeroed.
            experts = fz_npes * fz_epr
            p_running = prefetched[0]["tables"]["running"]
            threads = num_waves * 64
            for i in range_constexpr((experts + threads - 1) // threads):
                expert = tid + fx.Int32(i * threads)
                in_range = expert < fx.Int32(experts)
                safe = in_range.select(expert, fx.Int32(0))
                count = buf_copy_load(ptr_buf_tensor(send_cnt, fx.Int32), safe, cache_modifier=_SC0_SC1_CACHE)
                # The routes counted their first _LOCAL_COUNT_ROUTE_ADDS themselves.
                count = count - fx.Int32(_LOCAL_COUNT_ROUTE_ADDS)
                destination = safe // fx.Int32(fz_epr)
                slot = (safe - destination * fx.Int32(fz_epr)) * fx.Int32(fz_npes) + rank
                slot = slot + running_half * fx.Int32(half_counts)
                if in_range & (count > fx.Int32(0)):
                    remote_running = ptr_buf_tensor(p_running, fx.Int64)[destination]
                    comm_ops.atomic_add_system(remote_running + fx.Int64(slot) * fx.Int64(4), count)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if last & (tid < fx.Int32(fz_npes)):
            remote_done = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
            done_index = parity * fx.Int32(fz_npes) + rank
            comm_ops.store_i32_system(remote_done, done_index, expected)
    else:
        if publish_last:
            done_lane = fx.Int32(0)
            if lane == fx.Int32(0):
                comm_ops.fence_system_release()
                done_lane = fx.Int32(comm_ops.atomic_add_agent(a_producer_done, fx.Int32(1)))
            done = fx.Int32(fx.rocdl.readlane(T.i32, done_lane, 0))
            if done == fx.Int32(dispatch_blocks - 1):
                comm_ops.fence_agent_acquire()
                if lane < fx.Int32(fz_npes):
                    remote_done = load_at(AddrBuffer(p_source_done), lane, fx.Int64, 1)
                    done_index = parity * fx.Int32(fz_npes) + rank
                    comm_ops.store_i32_system(remote_done, done_index, expected)

# local_counts: the routes of a rank to an expert that add to the destination's counter themselves; the last
# producer adds the count of the routes past them (only an expert most of the rank's tokens pick has any).
_LOCAL_COUNT_ROUTE_ADDS = 16
# The step of the marks such routes leave in the rank's producer count.
_LOCAL_COUNT_MARK = 1 << 16


# Per-launch step of the expected source-flag value on a runtime whose buckets use direct_done (npes otherwise).
# direct_done reaches it with up to this many positive adds, so the flag equals the expected value only once all
# of them landed. Every bucket of such a runtime uses direct_done, as the ranks of a launch may run different
# buckets.
_DIRECT_DONE_INC = 64


def _plan_counts(a_running, lane, fz_epr, fz_cap, fz_tile_m, count_cm=0, sources=0, fz_mtpr=0):
    """Per-expert counts (one expert per lane and 64-expert chunk) and their tile scans; the scans carry across
    chunks. ``sources``: the counters are one per expert and source rank (at most fz_mtpr each), and each chunk
    also returns the counts of the sources before each source."""
    num_chunks = (fz_epr + 63) // 64
    chunks = []
    overflow_count = None
    for chunk in range_constexpr(num_chunks):
        last_lane = min(63, fz_epr - chunk * 64 - 1)
        expert = lane + fx.Int32(chunk * 64) if const_expr(chunk > 0) else lane
        valid_expert = lane < fx.Int32(last_lane + 1)
        safe_expert = valid_expert.select(expert, fx.Int32(0))
        before = []
        if const_expr(sources):
            if const_expr(sources % 4 == 0):
                # Four sources a load.
                quads = [
                    fx.Vector(load_at(AddrBuffer(a_running), safe_expert * fx.Int32(sources) + fx.Int32(q * 4),
                        fx.Int32, 4, count_cm))
                    for q in range_constexpr(sources // 4)
                ]
                parts = [quads[src // 4][src % 4] for src in range_constexpr(sources)]
            else:
                parts = [
                    buf_copy_load(ptr_buf_tensor(a_running, fx.Int32),
                        safe_expert * fx.Int32(sources) + fx.Int32(src), cache_modifier=count_cm)
                    for src in range_constexpr(sources)
                ]
            count = fx.Int32(0)
            for part in parts:
                before.append(count)
                count = count + (part < fx.Int32(fz_mtpr)).select(part, fx.Int32(fz_mtpr))
        else:
            count = buf_copy_load(ptr_buf_tensor(a_running, fx.Int32), safe_expert, cache_modifier=count_cm)
        count = valid_expert.select(count, fx.Int32(0))
        overflow_flag = (count > fx.Int32(fz_cap)).select(fx.Int32(1), fx.Int32(0))
        overflow_prefix = _wave_inclusive_scan_i32(overflow_flag, lane)
        chunk_overflow = fx.Int32(fx.rocdl.readlane(T.i32, overflow_prefix, last_lane))
        overflow_count = chunk_overflow if overflow_count is None else overflow_count + chunk_overflow
        if const_expr(chunk == num_chunks - 1):
            no_overflow = overflow_count == fx.Int32(0)
        safe_count = (count <= fx.Int32(fz_cap)).select(count, fx.Int32(0))
        num_expert_tiles = (safe_count + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
        inclusive_tiles = _wave_inclusive_scan_i32(num_expert_tiles, lane)
        metadata_base = inclusive_tiles - num_expert_tiles
        chunk_tiles = fx.Int32(fx.rocdl.readlane(T.i32, inclusive_tiles, last_lane))
        chunk_rows = fx.Int32(fx.rocdl.readlane(T.i32, _wave_inclusive_scan_i32(safe_count, lane), last_lane))
        chunk_max = _wave_reduce_max_i32(safe_count, lane)
        if const_expr(chunk == 0):
            total_tiles, routed_rows, max_count = chunk_tiles, chunk_rows, chunk_max
        else:
            metadata_base = metadata_base + total_tiles
            total_tiles = total_tiles + chunk_tiles
            routed_rows = routed_rows + chunk_rows
            max_count = (chunk_max > max_count).select(chunk_max, max_count)
        chunks.append((valid_expert, safe_expert, safe_count, num_expert_tiles, metadata_base, before))
    return chunks, total_tiles, routed_rows, max_count, overflow_count, no_overflow


def _plan_flag(no_overflow, total_tiles, hot_expert, routed_rows, fz_tile_m, fz_k, stream_w=False):
    """Low 32 bits of the plan word: num_valid, plus the row-count bits of _PLAN_CACHED_W_BIT /
    _PLAN_FP8_ROWS_BIT (``stream_w``: the routed rows never pick the cached-weight bodies, only a hot expert does)."""
    nv_flag = no_overflow.select(total_tiles * fx.Int32(fz_tile_m), fx.Int32(0))
    cached_w = hot_expert if stream_w else hot_expert | (routed_rows >= fx.Int32(_CACHED_W_MIN_ROWS))
    nv_flag = nv_flag | cached_w.select(fx.Int32(1 << _PLAN_CACHED_W_BIT), fx.Int32(0))
    return nv_flag | (hot_expert | (routed_rows >= fx.Int32(_fp8_rows_min_rows(fz_k)))).select(
        fx.Int32(1 << _PLAN_FP8_ROWS_BIT), fx.Int32(0)
    )


def _interleaved_rows(count, num_tiles):
    """Interleaved m-tiles of an expert with ``count`` rows in ``num_tiles`` m-tiles: m-tile t holds slots t,
    t + num_tiles, ... below count, i.e. q + (t < r) rows for ``(q, r)`` returned here."""
    q = count // (num_tiles > fx.Int32(0)).select(num_tiles, fx.Int32(1))
    return q, count - q * num_tiles


@flyc.jit
def emit_direct_fixed_slot_finalize(
    *, fz_npes, fz_epr, fz_cap, fz_tile_m, fz_k, addr_disp, parity, expected, plan_nv, uniform=False,
    running_half=None, stream_w=False, local_counts=False, fz_mtpr=0,
):
    """Publish this rank's plan flag as soon as every source published to it.

    ``plan_nv = (addr, epoch)``: the flag is one i64 ``epoch << 32 | _plan_flag`` store; the consumers build the plan
    itself in their own LDS. ``running_half``: the expert counters are two halves of fz_epr; this launch's routes
    counted into this one.
    """
    assert 0 < fz_epr <= 256, "direct fixed-slot finalize requires 1..256 experts per rank"
    disp = ptr_buf_tensor(addr_disp, fx.Int64)

    def dp(i):
        v = disp[fx.Int32(int(i))]
        if const_expr(uniform):
            v = fx.Int64(comm_ops.wave_uniform_i64(v))
        return v

    a_running = dp(DispatchSlot.RUNNING)
    if const_expr(running_half is not None):
        a_running = a_running + fx.Int64(running_half) * fx.Int64(fz_epr * (fz_npes if local_counts else 1) * 4)
    a_source_done = dp(DispatchSlot.COUNT_DONE)

    tid = fx.thread_idx.x
    lane = tid & fx.Int32(63)
    warp = tid >> fx.Int32(6)
    if warp == fx.Int32(0):
        for source in range(lane, fz_npes, 64):
            done_index = parity * fx.Int32(fz_npes) + source
            comm_ops.wait_i32_until_equals(a_source_done + fx.Int64(done_index) * fx.Int64(4), expected)
        comm_ops.fence_system_acquire()
        _chunks, total_tiles, routed_rows, max_count, _overflow, no_overflow = _plan_counts(
            a_running, lane, fz_epr, fz_cap, fz_tile_m, sources=fz_npes if local_counts else 0, fz_mtpr=fz_mtpr)
        hot_expert = max_count >= fx.Int32(_HOT_EXPERT_MIN_ROWS)
        if lane == fx.Int32(0):
            nv_flag = _plan_flag(no_overflow, total_tiles, hot_expert, routed_rows, fz_tile_m, fz_k, stream_w)
            comm_ops.store_i64_global_system(
                plan_nv[0], (fx.Int64(plan_nv[1]) << fx.Int64(32)) | fx.Int64(nv_flag))
    fx.barrier()


def _fc_store_row(acc, out_rsrc, index, shared):
    """Store one lane's 8 summed F32 values of a token row as BF16 at i32 ``index`` of ``out_rsrc``. ``shared``
    (None without shared_add): the row's shared-expert BF16 values; the BF16-rounded sum is added to them and
    rounded again, the two roundings of ``routed + shared`` on BF16 tensors."""
    res = acc.to(fx.BFloat16)
    if const_expr(shared is not None):
        res = (res.to(fx.Float32) + fx.Vector(shared).bitcast(fx.BFloat16).to(fx.Float32)).to(fx.BFloat16)
    store_at(res.bitcast(fx.Int32).ir_value(), out_rsrc, index, 2)


def make_fused_combine_tail(*, lds_fc_off, reducers, npes, topk, total_experts, experts_per_rank, N_OUT,
    flag_is_value=False, l1_acquire=False, row_format=False, reset_running=0, reset_tok=0, tok_done=False,
    n_blocks=1, bf16_head_tokens=0, fp8_flat=False, shared_add=False, hot_reducers=0, flag_first=False,
    post_combine_norm=False, post_combine_zero_centered=False, post_combine_add_residual=False,
    post_combine_quant_fp8=False):
    """Combine after this WG's P2P scatter: grid ticket, cross-device flag, reduce by the last WGs.

    ``flag_is_value``: ``arg_flag`` is this launch's flag itself (identical on every rank) instead of the address
    of a counter the last WG advances.
    ``l1_acquire``: the reducers acquire the peers' rows by dropping only the CU's L1. Valid when the combine input
    lives in the uncached shmem heap (never held in L2) and the local rows were released by the last WG.
    ``reset_running``: the last WG zeroes the first reset_running expert counts at ``arg_running`` before it
    publishes (every CTA read them before its ticket; the peers' next producers add to them only after the flag,
    or, when tok_done reducers skip it, to the other half of the runtime's double-buffered counters).
    ``row_format``: each rank sent its rows as BF16 or FP8 (1x32 E8M0 scales after the values, BF16 row stride),
    as ``i32_fp8_rows`` says; the choice travels as the low bit of the published flag.
    ``reset_tok``: the last WG zeroes that many per-token counters at ``arg_inp + arg_tok_reset`` (the previous
    launch's tok_done half: every add to it landed before that launch's reduce).
    ``tok_done``: a reducer takes a token once its counter at ``arg_inp + arg_tok_off`` reaches its valid routes x
    ``n_blocks`` (every sender then counted BF16 rows), or once every peer's flag is in.
    ``bf16_head_tokens`` (row_format): every sender sent the rows of the tokens below it as BF16 (see
    p2p_scatter_epilog); their reducers leave the rows poisoned (_ROW_POISON words).
    ``fp8_flat`` (row_format): a token with FP8 rows loads every route's row in both formats at once and selects
    by its sender's format, instead of one branch and load a route.
    ``retire(tx_i32)``: run by the last WG after it publishes (every CTA has taken its ticket).
    ``hot_reducers`` (row_format): the reducer count of a rank that sends FP8 rows.
    ``flag_first`` (double-buffered counters only): the last WG publishes before it zeroes the expert counts; the
    peers' next producers add to the other half, and this half is next used two launches on.
    ``shared_add`` (not with tok_done): ``arg_out`` already holds this rank's shared-expert rows, written by its CTAs
    before their tickets; a reducer loads them with the routes' rows and adds the routed sum (see _fc_store_row).

    Matches ep_combine_intranode(skip_stage1=True, bf16): out[t] = bf16(sum_k f32(inp[t * topk + k])), where an
    invalid (-1) slot ``k`` of ``idx`` contributes zero.
    """
    row_i32 = N_OUT * 2 // 4
    chunks = row_i32 // 256
    assert row_i32 % 256 == 0
    assert flag_is_value or not row_format
    assert not bf16_head_tokens or row_format
    assert not (shared_add and tok_done), "shared_add needs the reducers to wait for every flag"
    assert not hot_reducers or (row_format and not tok_done)
    assert post_combine_norm or not (
        post_combine_zero_centered or post_combine_add_residual or post_combine_quant_fp8
    )

    # fmt: off
    @flyc.jit
    def fused_combine_tail(tx_i32: fx.Int32, lane: fx.Int32, wave: fx.Int32, arg_cnt: fx.Int64, arg_flag: fx.Int64,
        arg_xdb: fx.Int64, arg_p2p_xdb: fx.Int64, arg_inp: fx.Int64, arg_out: fx.Int64, arg_trecv: fx.Int64,
        arg_idx: fx.Int64, i32_cur_tok: fx.Int32, i32_grid: fx.Int32, i32_fp8_rows: fx.Int32, arg_running: fx.Int64,
        arg_tok_off: fx.Int64, arg_tok_reset: fx.Int64, arg_xdb_off: fx.Int64, retire=None, pc_args=None):
    # fmt: on
        pc_gain, pc_eps, pc_res_in, pc_res_out, pc_out_fp8, pc_out_scale = (
            pc_args
            if pc_args is not None
            else (fx.Int64(0), fx.Float32(0.0), fx.Int64(0), fx.Int64(0), fx.Int64(0), fx.Int64(0))
        )
        ticket_ptr = lds_typed_ptr(fx.Int32(lds_fc_off), T.i32, align=4)
        flag_ptr = lds_typed_ptr(fx.Int32(lds_fc_off + 8), T.i64, align=8)

        def fmt_ptr(peer):
            # One word per peer: its format bit, already shifted to the peer's position.
            return lds_typed_ptr(fx.Int32(lds_fc_off + 16) + peer * fx.Int32(4), T.i32, align=4)

        last = i32_grid - fx.Int32(1)
        # Every wave waits for its own P2P stores before the WG takes its ticket.
        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        fx.barrier()
        if tx_i32 == fx.Int32(0):
            if const_expr(flag_is_value):
                flag_lane = arg_flag
                if const_expr(row_format):
                    flag_lane = (arg_flag << fx.Int64(1)) | fx.Int64(i32_fp8_rows)
            else:
                flag_lane = fx.Int64(comm_ops.load_i64_global(arg_flag))
            # The P2P rows target the uncached shmem heap, so store completion makes them visible to peers
            # (a per-WG system release would write back L2 thousands of times). The publisher releases below.
            ticket_lane = fx.Int32(comm_ops.atomic_add_agent(arg_cnt, fx.Int32(1)))
            fx.ptr_store(ticket_lane, ticket_ptr)
            fx.ptr_store(flag_lane, flag_ptr)
        fx.barrier()
        ticket = rocdl.readfirstlane(T.i32, fx.ptr_load(ticket_ptr).ir_value())
        flag = fx.ptr_load(flag_ptr)

        def reset_counts():
            if const_expr(reset_running > 256):
                for i in range_constexpr((reset_running + 255) // 256):
                    if tx_i32 + fx.Int32(i * 256) < fx.Int32(reset_running):
                        buf_copy_store(ptr_buf_tensor(arg_running, fx.Int32), tx_i32 + fx.Int32(i * 256),
                            fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
            else:
                if tx_i32 < fx.Int32(reset_running):
                    buf_copy_store(ptr_buf_tensor(arg_running, fx.Int32), tx_i32, fx.Int32(0),
                        cache_modifier=_SC0_SC1_CACHE)

        if fx.Int32(ticket) == last:
            if const_expr(reset_running > 0 and not flag_first):
                reset_counts()
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
            if tx_i32 < fx.Int32(npes):
                # Every other WG's stores completed before its ticket; acquire them, then publish to peer tx.
                comm_ops.fence_system_acquire()
                comm_ops.fence_system_release()
                remote = load_at(AddrBuffer(arg_p2p_xdb), tx_i32, fx.Int64, 1)
                comm_ops.store_i64_global_system(fx.Int64(remote) + arg_xdb_off, flag)
            fx.barrier()
            if tx_i32 == fx.Int32(0):
                if const_expr(not flag_is_value):
                    comm_ops.store_i64_global(arg_flag, flag + fx.Int64(1))
                store_at(fx.Int32(0), AddrBuffer(arg_cnt), fx.Int32(0))
                store_at(fx.Int32(0), AddrBuffer(arg_trecv), fx.Int32(0))
            if const_expr(reset_running > 0 and flag_first):
                reset_counts()
            if const_expr(reset_tok > 0):
                tok_reset = ptr_buf_tensor(arg_inp + arg_tok_reset, fx.Int32)
                for i in range_constexpr((reset_tok + 255) // 256):
                    if tx_i32 + fx.Int32(i * 256) < fx.Int32(reset_tok):
                        buf_copy_store(tok_reset, tx_i32 + fx.Int32(i * 256), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if const_expr(retire is not None):
                retire(tx_i32)
        nred = (i32_grid < fx.Int32(reducers)).select(i32_grid, fx.Int32(reducers))
        if const_expr(hot_reducers):
            nred_hot = (i32_grid < fx.Int32(hot_reducers)).select(i32_grid, fx.Int32(hot_reducers))
            nred = (i32_fp8_rows != fx.Int32(0)).select(nred_hot, nred)
        first = i32_grid - nred
        if fx.Int32(ticket) >= first:
            # tok_done: each reducer wave waits for its own token below instead.
            if const_expr(not tok_done):
                if tx_i32 < fx.Int32(npes):
                    if const_expr(row_format):
                        # This launch's flag with either format bit (flag << 1 | fp8).
                        seen = fx.Int64(comm_ops.spin_until_shifted_eq_i64(
                            arg_xdb + fx.Int64(tx_i32) * fx.Int64(8), arg_flag, shift=1))
                        fx.ptr_store(fx.Int32(seen & fx.Int64(1)) << tx_i32, fmt_ptr(tx_i32))
                    else:
                        comm_ops.wait_i64_until_equals(arg_xdb + fx.Int64(tx_i32) * fx.Int64(8), flag)
                    if const_expr(l1_acquire):
                        comm_ops.invalidate_l1()
                    else:
                        comm_ops.fence_system_acquire()
            fx.barrier()
            fp8_peers = fx.Int32(0)
            if const_expr(row_format and not tok_done):
                for peer in range_constexpr(npes):
                    fp8_peers = fp8_peers | fx.Int32(fx.ptr_load(fmt_ptr(fx.Int32(peer)), result_type=T.i32))
            inp_rsrc = AddrBuffer(arg_inp)
            idx_rsrc = AddrBuffer(arg_idx)
            out_rsrc = AddrBuffer(arg_out)

            def _wait_tok_format(tok, eids, default_fp8_peers):
                fp8_tok = default_fp8_peers
                if const_expr(tok_done):
                    nvalid = fx.Int32(0)
                    for k in range_constexpr(topk):
                        nvalid = nvalid + ((eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))).select(
                            fx.Int32(1), fx.Int32(0))
                    target = nvalid * fx.Int32(n_blocks)
                    cnt_addr = arg_inp + arg_tok_off + fx.Int64(tok) * fx.Int64(4)

                    def flag_bits():
                        # Bit npes: every peer's flag is in; bits 0..npes-1: their format bits.
                        bits = fx.Int32(1 << npes)
                        for peer in range_constexpr(npes):
                            seen = fx.Int64(comm_ops.load_i64_acquire(arg_xdb + fx.Int64(peer * 8)))
                            bits = bits & ((seen >> fx.Int64(1)) == arg_flag).select(fx.Int32(-1), fx.Int32(0))
                            bits = bits | (fx.Int32(seen & fx.Int64(1)) << fx.Int32(peer))
                        return bits

                    cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                    fbits = flag_bits()
                    while (cnt != target) & ((fbits >> fx.Int32(npes)) == fx.Int32(0)):
                        cnt = fx.Int32(comm_ops.load_i32_acquire(cnt_addr))
                        fbits = flag_bits()
                    fp8_tok = (cnt == target).select(fx.Int32(0), fbits & fx.Int32((1 << npes) - 1))
                    comm_ops.invalidate_l1()
                if const_expr(bf16_head_tokens):
                    # The first tokens' rows are BF16 from every sender.
                    fp8_tok = (tok < fx.Int32(bf16_head_tokens)).select(fx.Int32(0), fp8_tok)
                return fp8_tok

            def _reduce_chunk(tok, col, src, eids, fp8_tok):
                acc = Vec.filled(8, 0.0, fx.Float32)
                if fp8_tok == fx.Int32(0):
                    vals = [load_at(inp_rsrc, src + fx.Int32(k * row_i32), fx.Int32, 4, 2) for k in range_constexpr(topk)]
                    for k in range_constexpr(topk):
                        valid = (eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))
                        words = fx.Vector(vals[k])
                        words = fx.Vector.from_elements(
                            [valid.select(words[w], fx.Int32(0)) for w in range_constexpr(4)], fx.Int32
                        )
                        acc = acc + words.bitcast(fx.BFloat16).to(fx.Float32)
                    if const_expr(bf16_head_tokens):
                        if tok < fx.Int32(bf16_head_tokens):
                            for k in range_constexpr(topk):
                                store_at(Vec.filled(4, _ROW_POISON, fx.Int32), inp_rsrc,
                                    src + fx.Int32(k * row_i32))
                else:
                    # Some peer sent FP8 rows: the lane's 8 values are 2 i32 of its FP8 row (byte col * 2) plus the
                    # scale byte of their 32-value block.
                    sc_byte = col // fx.Int32(16)
                    flat = []
                    if const_expr(fp8_flat):
                        for k in range_constexpr(topk):
                            row_k = src - col + fx.Int32(k * row_i32)
                            flat.append((
                                load_at(inp_rsrc, row_k + col, fx.Int32, 4, 2),
                                load_at(inp_rsrc, row_k + col // fx.Int32(2), fx.Int32, 2, 2),
                                load_at(inp_rsrc, row_k + fx.Int32(N_OUT // 4) + sc_byte // fx.Int32(4), fx.Int32, 1, 2),
                            ))
                    for k in range_constexpr(topk):
                        valid = (eids[k] >= fx.Int32(0)) & (eids[k] < fx.Int32(total_experts))
                        peer = valid.select(eids[k], fx.Int32(0)) // fx.Int32(experts_per_rank)
                        row_k = src - col + fx.Int32(k * row_i32)
                        contrib = Vec.filled(8, 0.0, fx.Float32)
                        if const_expr(fp8_flat):
                            flat_bf, flat_fp8, flat_sc = flat[k]
                            flat_scale = ((
                                (flat_sc >> ((sc_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
                            ) << fx.Int32(23)).bitcast(fx.Float32)
                            flat_quads = [
                                cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=fx.Vector(flat_fp8)[w], word_sel=False).shuffle(
                                    cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=fx.Vector(flat_fp8)[w], word_sel=True),
                                    [0, 1, 2, 3]) * flat_scale
                                for w in range_constexpr(2)
                            ]
                            from_fp8 = flat_quads[0].shuffle(flat_quads[1], [0, 1, 2, 3, 4, 5, 6, 7])
                            from_bf16 = fx.Vector(flat_bf).bitcast(fx.BFloat16).to(fx.Float32)
                            flat_fp8_row = ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0)
                            contrib = fx.Vector.from_elements([
                                valid.select(flat_fp8_row.select(from_fp8[i], from_bf16[i]), fx.Float32(0.0))
                                for i in range_constexpr(8)], fx.Float32)
                        if const_expr(not fp8_flat):
                            if valid:
                                if ((fp8_tok >> peer) & fx.Int32(1)) != fx.Int32(0):
                                    words = fx.Vector(load_at(inp_rsrc, row_k + col // fx.Int32(2), fx.Int32, 2, 2))
                                    sc_word = load_at(inp_rsrc, row_k + fx.Int32(N_OUT // 4) + sc_byte // fx.Int32(4),
                                        fx.Int32, 1, 2)
                                    e8m0 = (sc_word >> ((sc_byte & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(0xFF)
                                    scale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
                                    quads = []
                                    for w in range_constexpr(2):
                                        lo = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=False)
                                        hi = cvt_pk_f32_fp8(res=T.vec(2, T.f32), src=words[w], word_sel=True)
                                        quads.append(lo.shuffle(hi, [0, 1, 2, 3]) * scale)
                                    contrib = quads[0].shuffle(quads[1], [0, 1, 2, 3, 4, 5, 6, 7])
                                else:
                                    words = fx.Vector(load_at(inp_rsrc, row_k + col, fx.Int32, 4, 2))
                                    contrib = words.bitcast(fx.BFloat16).to(fx.Float32)
                        acc = acc + contrib
                return acc

            worker = (fx.Int32(ticket) - first) * fx.Int32(4) + wave
            if const_expr(post_combine_norm):
                has_res_out = pc_res_out != fx.Int64(0)
                pc_gain_u = fx.Int64(comm_ops.wave_uniform_i64(pc_gain))
                if const_expr(chunks % 2 == 0):
                    lds_sq = lds_typed_ptr(fx.Int32(0), T.f32, align=4)
                    chunks_per_wave = chunks // 2
                    half = fx.Int32(rocdl.readfirstlane(T.i32, (wave & fx.Int32(1)).ir_value()))
                    for pair_base in range(
                        (fx.Int32(ticket) - first) * fx.Int32(2), i32_cur_tok, nred * fx.Int32(2)
                    ):
                        tok = pair_base + (wave >> fx.Int32(1))
                        tok_active = tok < i32_cur_tok
                        h_pack = Vec.filled(chunks_per_wave * 4, 0, fx.Int32)
                        my_sq = fx.Float32(0.0)
                        if tok_active:
                            eids = [
                                load_at(idx_rsrc, tok * fx.Int32(topk) + fx.Int32(k), fx.Int32, 1)
                                for k in range_constexpr(topk)
                            ]
                            fp8_tok = _wait_tok_format(tok, eids, fp8_peers)
                            out_row = wave_uniform_row_addr(arg_out, tok, N_OUT * 2)
                            res_in_row = (
                                wave_uniform_row_addr(pc_res_in, tok, N_OUT * 2)
                                if const_expr(post_combine_add_residual)
                                else fx.Int64(0)
                            )
                            res_out_row = (
                                wave_uniform_row_addr(pc_res_out, tok, N_OUT * 2)
                                if const_expr(post_combine_add_residual)
                                else fx.Int64(0)
                            )
                            h_words = []
                            sq_sum = fx.Float32(0.0)
                            for slot_c in range_constexpr(chunks_per_wave):
                                c = fx.Int32(slot_c * 2) + half
                                col = c * fx.Int32(256) + lane * fx.Int32(4)
                                src = tok * fx.Int32(topk * row_i32) + col
                                shared = (
                                    load_at(
                                        out_rsrc,
                                        tok * fx.Int32(row_i32) + col,
                                        fx.Int32,
                                        4,
                                        _SC0_SC1_CACHE,
                                    )
                                    if const_expr(shared_add)
                                    else None
                                )
                                acc = _reduce_chunk(tok, col, src, eids, fp8_tok)
                                if const_expr(shared is not None):
                                    acc = acc + fx.Vector(shared).bitcast(fx.BFloat16).to(fx.Float32)
                                h_i32, sq_sum = add_residual_and_sq(
                                    acc,
                                    col,
                                    sq_sum,
                                    res_in_row,
                                    res_out_row,
                                    has_res_out,
                                    vec_words=4,
                                    add_residual=post_combine_add_residual,
                                )
                                for w in range_constexpr(4):
                                    h_words.append(fx.Int32(h_i32[w]))
                            h_pack = Vec.from_elements(h_words, fx.Int32)
                            my_sq = fx.Float32(fx.coop.warp_sum(fx.Float32(sq_sum)))
                            if lane == fx.Int32(0):
                                fx.ptr_store(my_sq, lds_sq + wave)
                        fx.barrier()
                        if tok_active:
                            other_sq = fx.Float32(fx.ptr_load(lds_sq + (wave ^ fx.Int32(1))))
                            inv_rms = inv_rms_from_total_sq(my_sq + other_sq, N_OUT, pc_eps)
                            out_row = wave_uniform_row_addr(arg_out, tok, N_OUT * 2)
                            out_fp8_row = (
                                wave_uniform_row_addr(pc_out_fp8, tok, N_OUT)
                                if const_expr(post_combine_quant_fp8)
                                else fx.Int64(0)
                            )
                            out_scale_row = (
                                wave_uniform_row_addr(pc_out_scale, tok, N_OUT // 32)
                                if const_expr(post_combine_quant_fp8)
                                else fx.Int64(0)
                            )
                            gains = [
                                load_at(
                                    AddrBuffer(pc_gain_u),
                                    (fx.Int32(slot_c * 2) + half) * fx.Int32(256) + lane * fx.Int32(4),
                                    fx.Int32,
                                    4,
                                    cache_modifier=0,
                                )
                                for slot_c in range_constexpr(chunks_per_wave)
                            ]
                            for slot_c in range_constexpr(chunks_per_wave):
                                col = (fx.Int32(slot_c * 2) + half) * fx.Int32(256) + lane * fx.Int32(4)
                                h_slot = Vec.from_elements(
                                    [fx.Int32(h_pack[slot_c * 4 + w]) for w in range_constexpr(4)],
                                    fx.Int32,
                                )
                                store_normed_chunk(
                                    h_slot,
                                    inv_rms,
                                    col,
                                    lane,
                                    pc_gain_u,
                                    out_row,
                                    out_fp8_row,
                                    out_scale_row,
                                    vec_words=4,
                                    zero_centered=post_combine_zero_centered,
                                    quant_fp8=post_combine_quant_fp8,
                                    out_store_cm=2,
                                    gain_words=gains[slot_c],
                                )
                else:
                    for tok in range(worker, i32_cur_tok, nred * fx.Int32(4)):
                        eids = [
                            load_at(idx_rsrc, tok * fx.Int32(topk) + fx.Int32(k), fx.Int32, 1)
                            for k in range_constexpr(topk)
                        ]
                        fp8_tok = _wait_tok_format(tok, eids, fp8_peers)
                        out_row = wave_uniform_row_addr(arg_out, tok, N_OUT * 2)
                        res_in_row = (
                            wave_uniform_row_addr(pc_res_in, tok, N_OUT * 2)
                            if const_expr(post_combine_add_residual)
                            else fx.Int64(0)
                        )
                        res_out_row = (
                            wave_uniform_row_addr(pc_res_out, tok, N_OUT * 2)
                            if const_expr(post_combine_add_residual)
                            else fx.Int64(0)
                        )
                        out_fp8_row = (
                            wave_uniform_row_addr(pc_out_fp8, tok, N_OUT)
                            if const_expr(post_combine_quant_fp8)
                            else fx.Int64(0)
                        )
                        out_scale_row = (
                            wave_uniform_row_addr(pc_out_scale, tok, N_OUT // 32)
                            if const_expr(post_combine_quant_fp8)
                            else fx.Int64(0)
                        )
                        h_chunks = []
                        sq_sum = fx.Float32(0.0)
                        for c in range_constexpr(chunks):
                            col = fx.Int32(c * 256) + lane * fx.Int32(4)
                            src = tok * fx.Int32(topk * row_i32) + col
                            shared = (
                                load_at(out_rsrc, tok * fx.Int32(row_i32) + col, fx.Int32, 4, _SC0_SC1_CACHE)
                                if const_expr(shared_add)
                                else None
                            )
                            acc = _reduce_chunk(tok, col, src, eids, fp8_tok)
                            if const_expr(shared is not None):
                                acc = acc + fx.Vector(shared).bitcast(fx.BFloat16).to(fx.Float32)
                            h_c, sq_sum = add_residual_and_sq(
                                acc,
                                col,
                                sq_sum,
                                res_in_row,
                                res_out_row,
                                has_res_out,
                                vec_words=4,
                                add_residual=post_combine_add_residual,
                            )
                            h_chunks.append(h_c)
                        inv_rms = wave_inv_rms(sq_sum, N_OUT, pc_eps)
                        gains = [
                            load_at(
                                AddrBuffer(pc_gain_u),
                                fx.Int32(c * 256) + lane * fx.Int32(4),
                                fx.Int32,
                                4,
                                cache_modifier=0,
                            )
                            for c in range_constexpr(chunks)
                        ]
                        for c in range_constexpr(chunks):
                            col = fx.Int32(c * 256) + lane * fx.Int32(4)
                            store_normed_chunk(
                                h_chunks[c],
                                inv_rms,
                                col,
                                lane,
                                pc_gain_u,
                                out_row,
                                out_fp8_row,
                                out_scale_row,
                                vec_words=4,
                                zero_centered=post_combine_zero_centered,
                                quant_fp8=post_combine_quant_fp8,
                                out_store_cm=2,
                                gain_words=gains[c],
                            )
            else:
                items = i32_cur_tok * fx.Int32(chunks)
                for item in range(worker, items, nred * fx.Int32(4)):
                    tok = item // fx.Int32(chunks)
                    col = (item - tok * fx.Int32(chunks)) * fx.Int32(256) + lane * fx.Int32(4)
                    src = tok * fx.Int32(topk * row_i32) + col
                    # The id and row loads issue together; the row of an invalid (-1) slot is never written this
                    # launch, so it is zeroed after the load instead of gating the load on the id.
                    eids = [load_at(idx_rsrc, tok * fx.Int32(topk) + fx.Int32(k), fx.Int32, 1) for k in range_constexpr(topk)]
                    # Written through by this rank's CTAs before their tickets (another XCD's, possibly): read past the
                    # caches.
                    shared = load_at(out_rsrc, tok * fx.Int32(row_i32) + col, fx.Int32, 4, _SC0_SC1_CACHE) if const_expr(
                        shared_add) else None
                    fp8_tok = _wait_tok_format(tok, eids, fp8_peers)
                    acc = _reduce_chunk(tok, col, src, eids, fp8_tok)
                    _fc_store_row(acc, out_rsrc, tok * fx.Int32(row_i32) + col, shared)

    return fused_combine_tail


def g2_lds_layout(*, BM, npes, compute_bytes):
    """Absolute LDS offsets of the GEMM2 tile past its ``compute_bytes`` compute slab (packed srcmap, weights, peer
    table, fc scratch)."""
    packed = compute_bytes
    weight = packed + BM * 4
    peer = weight + BM * 4
    fc = peer + npes * 8
    # fc: ticket (4 B), flag (8 B at +8), one format word per peer (at +16).
    return {"packed": packed, "weight": weight, "peer": peer, "fc": fc, "bytes": fc + 16 + npes * 4}


def _use_direct_fixed_slot(npes, experts_per_rank, max_tokens_per_rank, cap, tile_m):
    if tile_m <= 0 or max_tokens_per_rank <= 0:
        return False
    required_cap = ((npes * max_tokens_per_rank + tile_m - 1) // tile_m) * tile_m
    # 384 + R (0 <= R <= 64) experts over EP8 / EP4 / EP2, plus the EP8 / 16-expert draft layout, the
    # EP4 / 32-expert MiniMax-M3.1 layout, the EP8 / 32-expert DeepSeek-R1 / V3 layout and the EP8 / 112-expert
    # Kimi-K3 layout.
    family = npes in (8, 4, 2) and 0 <= npes * experts_per_rank - 384 <= 64
    return (family or (npes, experts_per_rank) in ((8, 16), (4, 32), (8, 32), (8, 112))) and cap == required_cap


# fmt: off
@aot_factory("mega_moe_small_m_stage1")
@functools.cache
def compile_mega_moe_stage1(
    *, model_dim: int, inter_dim: int, experts_per_rank: int, fuse_npes: int, fuse_topk: int,
    fuse_cap: int, fuse_mtpr: int, fuse_scale_dim: int, fused: tuple, sort_block_m: int = 64,
    tile_n: int = 256, num_waves: int = 4, grid_mult: int = 2, waves_per_eu_hint: int = 2, num_cu: int = 256,
    bf16_rows_always: bool = False, en_order: int = 0,
    num_dispatch_cu: int = 32, b_nt: int = 3, swiglu_limit: float = 0.0,
    g2_early: tuple = (0, 0), head_uniform: bool = False, g2_epi_lean: int = 0, direct_done: int = 0,
    tok_done: bool = False, tok_counters: bool = False, bf16_head_tokens: int = 0, stream_w: bool = False,
    a_dtype: str = "fp8", act: str = "silu", v41_shared: int = 0, v41_shared_tile: tuple = (32, 128, 256),
    n_major: int = 0, comb_fp8_flat: bool = False,
    local_counts: bool = False, g1_pair: bool = False, g2_wide_fp8: bool = False,
    n_major_halves: bool = False, comb_hot_reducers: int = 0, sh_prod_xcd: bool = False, g2_steal: bool = False,
    comb_flag_first: bool = False, g2_spread: bool = False, prod_cnt_first: bool = False, epi_tight: int = 0, g1_pair_first: bool = False,
    sh_slice_w: int = 0, g1_cache_follow: bool = False,
    situ_beta: float = 1.0, situ_linear_beta: float = 1.0,
    post_combine_norm: bool = False, post_combine_zero_centered: bool = False,
    post_combine_add_residual: bool = False, post_combine_quant_fp8: bool = False,
):
    # act "situv2" (Kimi-K3): SiTUv2 with compile-time situ_beta / situ_linear_beta (passed only then, so the
    # kernels of the other activations keep their cache keys).
    situ = (float(situ_beta), float(situ_linear_beta))
    assert act == "situv2" or situ == (1.0, 1.0)
    arch = get_gfx_runtime()
    if arch != "gfx950":
        raise RuntimeError(f"MegaMoE stage1 requires gfx950, got {arch}")
    NUM_WAVES = int(num_waves)
    assert NUM_WAVES > 1, "planner needs one communication wave and at least one grouping wave"
    assert 1 <= waves_per_eu_hint <= 4
    # The ring GEMM cores: 32- or 64-row m-tiles, each wave 64 GEMM1 columns (32 intermediate) and 64 GEMM2 columns.
    # A 64-row m-tile of at most 32 rows runs the half-height bodies.
    assert sort_block_m in (32, 64) and tile_n == 64 * NUM_WAVES
    half_rows = sort_block_m // 2 if sort_block_m == 64 else 0
    assert (2 * inter_dim) % tile_n == 0, "2*inter_dim must tile evenly by tile_n"
    N_TILES = (2 * inter_dim) // tile_n
    GRID_MULT_VALUES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    assert grid_mult in GRID_MULT_VALUES, "grid_mult out of range"
    dispatch_blocks = int(num_dispatch_cu)
    assert 0 < dispatch_blocks < num_cu * grid_mult - 1, "num_dispatch_cu must leave consumers"
    assert dispatch_blocks % fuse_npes == 0, "num_dispatch_cu must be divisible by fuse_npes"
    planner_blocks = 1
    # Keep the fused grid on an exact CU multiple instead of appending control/producer CTAs as a tail.
    grid_x = num_cu * grid_mult - planner_blocks - dispatch_blocks
    assert grid_x > 0, "consumer grid must remain positive"
    launch_grid_x = planner_blocks + dispatch_blocks + grid_x
    assert launch_grid_x <= num_cu * 33 + 1

    assert a_dtype in ("fp8", "fp4")
    a_fp4 = a_dtype == "fp4"
    TOTAL_THREADS = NUM_WAVES * 64
    # v41_shared (0: none): the kernel also computes the V4.1-Flash shared expert of this rank's rows (shared_in,
    # v41_shared_expert's tiles, GEMM1 K split v41_shared) into its combine output, and the combine adds the routed
    # sum to it. v41_shared_tile: (m-tile rows, activation columns of a GEMM1 unit, hidden columns of a GEMM2
    # unit). Rank-local: the cross-rank protocol is the one without it. The GEMM1 units run from the kernel's entry
    # (they need no dispatch) on the CTAs of the CUs without a producer, the GEMM2 units after the routed work,
    # before the CTA's combine ticket; each kind is claimed from its own counter of the rank.
    assert v41_shared == 0 or v41_shared in SHARED_KSPLITS
    if v41_shared:
        assert swiglu_limit > 0 and not tok_done and NUM_WAVES == 4, "v41_shared: clamped SwiGLU, no tok_done"
        assert v41_shared_in_layout(fuse_npes, experts_per_rank, model_dim, inter_dim), "v41_shared: V4.1 layouts"
    # g1_pair 2: the pair unit only in the kernel with the shared expert.
    g1_pair = bool(v41_shared) if g1_pair == 2 else bool(g1_pair)
    sh_bm, sh_g1_cols, sh_g2_cols = (int(v) for v in v41_shared_tile)
    # 128-row m-tiles: the GEMM1 ring one weight step ahead over three stages, which fits the CTA's LDS.
    sh_ring = (1, 3, 2, 4) if sh_bm == 128 else None
    sh_n1, sh_n2 = v41_shared_units(model_dim, inter_dim, sh_g1_cols, sh_g2_cols)
    # sh_prod_xcd (v41_shared): the producers are the first-half workgroups of XCDs 1 .. sh_prod_xcds (workgroup b
    # runs on XCD b % 8, CU b // 8 of it), so the other XCDs' CUs, where the shared GEMM1 units run, hold none.
    SH_PROD_XCD = bool(sh_prod_xcd)
    sh_prod_xcds = int(num_dispatch_cu) // (num_cu // 8) if SH_PROD_XCD else 0
    assert not SH_PROD_XCD or (v41_shared and grid_mult == 2 and num_cu % 8 == 0 and 0 < sh_prod_xcds < 8
        and sh_prod_xcds * (num_cu // 8) == int(num_dispatch_cu))

    fz_npes, fz_epr, fz_k = int(fuse_npes), int(experts_per_rank), int(fuse_topk)
    fz_cap, fz_mtpr = int(fuse_cap), int(fuse_mtpr)
    if fz_npes * fz_mtpr > 1 << 24:
        raise ValueError("MegaMoE v2 source-token encoding exceeds 24 bits")
    if fz_k > 1 << 8:
        raise ValueError("MegaMoE v2 top-k slot encoding exceeds 8 bits")
    fz_tile_m = int(sort_block_m)
    assert fz_cap % fz_tile_m == 0, f"fuse_cap({fz_cap}) % tile_m({fz_tile_m}) != 0"
    if not _use_direct_fixed_slot(fz_npes, fz_epr, fz_mtpr, fz_cap, fz_tile_m):
        raise ValueError(
            "small-input stage1 needs an EP8 / EP4 / EP2 fixed-slot layout of 384 + R experts, the EP8 / 16-expert, "
            "the EP4 / 32-expert, the EP8 / 32-expert or the EP8 / 112-expert one"
        )
    fz_total_experts = fz_npes * fz_epr
    # local_counts: see emit_direct_fixed_slot_payload's send_cnt. An expert's slots are then grouped by source rank.
    LOCAL_COUNTS = bool(local_counts)
    assert not LOCAL_COUNTS or (tok_counters and fz_cap == fz_npes * fz_mtpr)
    # prod_cnt_first (FusedStage1Knobs): see emit_direct_fixed_slot_payload's cnt_first.
    PROD_CNT_FIRST = bool(prod_cnt_first) and LOCAL_COUNTS
    # epi_tight (FusedStage1Knobs): bits 0-1 the GEMM1 epilogue (bit 0 with the clamped SiLU only; bit 4: with the
    # in-kernel shared expert only), bit 3 the FP8 row scatter.
    G1_TIGHT = int(epi_tight) & 3 if swiglu_limit > 0 and act == "silu" else int(epi_tight) & 2
    G1_TIGHT = 0 if epi_tight & 16 and not v41_shared else G1_TIGHT
    half_counts = fz_epr * (fz_npes if LOCAL_COUNTS else 1)
    # Producers load their token (experts, remote pointers, row, scales, weights) ahead of the payload loop and
    # quantize the bf16 input row to MXFP8 (MXFP4 for a_dtype fp4) once; a producer wave sends pre_rounds tokens
    # (one per round) so that the mtpr tokens fit.
    pre_rounds = ceildiv(fz_mtpr, dispatch_blocks * NUM_WAVES)
    assert 0 <= direct_done <= _DIRECT_DONE_INC
    # Per-launch step of the expected source-flag value (see _DIRECT_DONE_INC); every bucket of a runtime and every
    # rank use the same direct_done setting, so they agree on it.
    done_step = _DIRECT_DONE_INC if direct_done else fz_npes
    assert not tok_done or tok_counters, "tok_done needs the runtime's per-token counters"
    # A tok_done rank leaves without the peers' flags, so its next launch's producers can add to a peer's expert
    # counters before that peer's combine zeroes them. A runtime with tok_done buckets (tok_counters) keeps two halves
    # of the counters by launch parity: launch N counts into half N & 1 and its last WG zeroes that half; the next
    # one a peer can add to it is launch N + 2, which needs this rank's launch N + 1 sources, so launch N is over.
    # The routes' srcmap and weight slots follow the same halves: the offsets restart at 0 in every launch, so a
    # rank's launch N + 1 routes would otherwise overwrite the slots of launch N routes a peer's GEMM1 / GEMM2 still
    # reads (that peer's sources are not done with launch N). The token rows, indexed by source token, are
    # single-buffered: a run-ahead launch would overwrite them as it did the srcmap.
    b_cache_modifier = int(b_nt)
    fz_nbytes = model_dim // (2 if a_fp4 else 1)
    fz_scale_bytes = int(fuse_scale_dim)
    fz_scale_n_i32 = (fz_scale_bytes + 3) // 4 if fz_scale_bytes > 0 else 0
    if fz_scale_n_i32 > 64:
        raise ValueError("direct fixed-slot dispatch supports at most 64 packed scale columns")
    fz_enable_scales = fz_scale_bytes > 0

    # fused = (BN, BK, recv_cap, fc_reducers): after its GEMM1 tiles every CTA runs GEMM2 + P2P scatter tiles
    # of its XCD's m-tiles (each gated on that m-tile's GEMM1 completion) and then the fused combine tail.
    # Each XCD drains a contiguous slice of the m-major work space.
    g2_bn, _g2_bk, g2_recv_cap, fused_reducers = fused
    assert fused_reducers > 0, "the fused combine needs reducers"
    assert model_dim % g2_bn == 0 and NUM_WAVES == 4 and fz_npes <= 47 and g2_bn == 256
    g2_n_blocks = model_dim // g2_bn
    # The P2P row stores go to the uncached shmem heap; non-temporal stores there are slower (store_cm=0).
    # GEMM2 masks the padding rows of each tile itself, so the plan leaves their srcmap unwritten.
    # An expert's slots go round-robin over its m-tiles (slots arrive grouped by source rank, so contiguous m-tiles
    # would send each GEMM2 tile's rows to one or two ranks). GEMM1 and GEMM2 reach every slot through the srcmap
    # and the m-tile's rows from the CTA's local plan.
    assert fz_cap // fz_tile_m < 1 << 15, "the rows word keeps the m-tile count in its high half"
    # GEMM1 units and GEMM2 tiles run the gemm_ring cores: their weights pf 128-K steps ahead and their activation
    # rows through an nbuf-stage LDS DMA ring; each wave owns the m-tile's rows x 32 intermediate (GEMM1) or 64 hidden
    # (GEMM2) columns. At V4-Pro's model dim the GEMM2 weights go one step ahead (two spill).
    ring_pf1, ring_nb1, ring_pf2, ring_nb2 = 2, 4, (2 if model_dim <= 5120 else 1), 6
    # The FP8 pair unit's ring (twice the rows, twice the bytes a row) fits the pool with 3 stages, weights 1 step ahead.
    ring_pfp, ring_nbp = (ring_pf1, ring_nb1) if a_fp4 else (1, 3)
    g1_a_bytes = gemm1_ring_lds_bytes(a_fp4=a_fp4, model_dim=model_dim, bm=sort_block_m, nw=NUM_WAVES, nbuf=ring_nb1)
    if g1_pair:
        g1_a_bytes = max(g1_a_bytes, gemm1_ring_lds_bytes(a_fp4=a_fp4, model_dim=model_dim, bm=2 * sort_block_m,
            nw=NUM_WAVES, nbuf=ring_nbp))
    g2_lay = g2_lds_layout(BM=sort_block_m, npes=int(fuse_npes), compute_bytes=max(sort_block_m * (g2_bn + 4) * 4,
        gemm2_ring_lds_bytes(inter_dim=inter_dim, bm=sort_block_m, nw=NUM_WAVES, nbuf=ring_nb2)))
    # The combine's last WG zeroes the expert counters one per thread.
    assert LOCAL_COUNTS or fz_epr <= TOTAL_THREADS, "the combine resets at most one expert counter per thread"
    # The combine input is in the uncached shmem heap: the reducers only need to drop their L1.
    fused_combine_tail = make_fused_combine_tail(lds_fc_off=g2_lay["fc"], reducers=fused_reducers,
        npes=int(fuse_npes), topk=int(fuse_topk), total_experts=fz_total_experts,
        experts_per_rank=fz_epr, N_OUT=model_dim, flag_is_value=True, l1_acquire=True, row_format=True,
        reset_running=half_counts, reset_tok=fz_mtpr if tok_counters else 0, tok_done=tok_done,
        n_blocks=g2_n_blocks, bf16_head_tokens=bf16_head_tokens, fp8_flat=comb_fp8_flat,
        shared_add=bool(v41_shared), hot_reducers=int(comb_hot_reducers),
        flag_first=bool(comb_flag_first) and tok_counters,
        post_combine_norm=bool(post_combine_norm),
        post_combine_zero_centered=bool(post_combine_zero_centered),
        post_combine_add_residual=bool(post_combine_add_residual),
        post_combine_quant_fp8=bool(post_combine_quant_fp8))
    # The GEMM2 scratch words (the claim result, the plan word) are written while GEMM1 runs: past its A buffers.
    g2_scratch_off = max(g2_lay["bytes"], g1_a_bytes)
    # g2_steal: one more scratch word (at +16), the stolen unit: (XCD offset << 16 | unit in that XCD's slice), so a
    # rank's GEMM2 units (g2_n_blocks a sorted m-tile; an expert's rows pad to whole m-tiles) stay below 2^16.
    G2_STEAL = bool(g2_steal)
    max_m_tiles = (fz_npes * fz_mtpr * min(fz_k, fz_epr) + sort_block_m - 1) // sort_block_m + fz_epr
    assert not G2_STEAL or max_m_tiles * g2_n_blocks < 1 << 16
    lds_pool_bytes = max(g1_a_bytes, (g2_scratch_off + (20 if G2_STEAL else 16) + 15) // 16 * 16)
    # The shared units run before and after the routed work, in the pool.
    if v41_shared:
        lds_pool_bytes = max(lds_pool_bytes, v41_shared_lds_bytes(model_dim=model_dim, inter_dim=inter_dim,
            bm=sh_bm, g1_cols=sh_g1_cols, ring=sh_ring))
    # The combine reducers spin until every CTA has taken its ticket, so no CTA may still be waiting for a
    # slot: the whole grid must be co-resident (2 CTAs per CU: <= 256 VGPRs and half the 160 KiB LDS, the
    # SharedStorage below).
    plan_chunks = (fz_epr + 63) // 64
    plan_src_words = plan_chunks * 64 * fz_npes if LOCAL_COUNTS else 4
    lds_bytes = lds_pool_bytes + 16 + 2 * plan_chunks * 64 * 4 + (plan_src_words * 4 if LOCAL_COUNTS else 0)
    assert grid_mult <= 2 and 2 * lds_bytes <= 160 * 1024, (grid_mult, lds_bytes)
    assert grid_mult == 1 or waves_per_eu_hint >= 2, "two CTAs a CU need two waves a SIMD"
    # Every launch ends in a cross-rank exchange, so a rank can only enter launch N+1 after every peer has
    # entered launch N (its plan waits for all sources) and finished launch N-1. All cross-rank buffers a launch
    # writes before its own plan are parity double-buffered, so there is no launch handshake:
    #  - the roles go by block id, and no CTA waits at entry: the previous launch's last WG (the combine's last
    #    ticket, when every CTA is past its reads of them) zeroed the counters and left its epoch, parity and
    #    expected words, which every CTA reads past L2 and advances itself (stream order puts that launch's stores
    #    before this launch's loads);
    #  - every CTA waits for the sources and builds the plan in its own LDS; the plan CTA's flag is one i64
    #    (launch_epoch << 32 | num_valid).
    # Launches of every grid size share one epoch word: the plan, G2-ready and combine flags compare epochs, and
    # per-grid-size epochs would let a flag left by a launch of the other grid size pass (or block) the wait.
    entry_slot = len(GRID_MULT_VALUES)

    # g2_early = (K, P): one CTA in K (by in-XCD workgroup index) leaves GEMM1 for GEMM2 after a unit claimed past
    # P/16 of its XCD's GEMM1 slice, so the GEMM2 scatter uses the XGMI links the finished dispatch left idle while
    # GEMM1 still runs. GEMM2 units then take their own claim word (word 3 of the XCD's line) instead of following
    # the GEMM1 units on the GEMM1 counter.
    G2_EARLY_K, G2_EARLY_P = (int(v) for v in g2_early)
    # n_major: a rank with a hot expert (_HOT_EXPERT_MIN_ROWS rows, so several m-tiles) claims the
    # whole m-tiles of each XCD slice column by column, so the units of one weight stripe run together and read
    # it from the XCD's L2 (1: GEMM1; 2: GEMM2 too).
    N_MAJOR = int(n_major)
    assert N_MAJOR in (0, 1, 2)
    N_MAJOR_HALVES = bool(n_major_halves)
    assert not N_MAJOR_HALVES or N_MAJOR
    # g1_pair (with n_major): such a rank claims two GEMM1 units at a time, and two that are the same column of
    # consecutive m-tiles of one expert run as one unit of twice the rows, which loads the weight stripe once.
    G1_PAIR = bool(g1_pair)
    # g1_pair_first (the kernel with the shared expert): such a rank's CTAs claim their first units two at a time
    # too, from its own counter word.
    G1_PAIR_FIRST = bool(g1_pair_first) and G1_PAIR and bool(v41_shared)
    # sh_slice_w (sh_prod_xcd): on a rank without a hot expert the XCDs whose CTAs run the shared GEMM1 units
    # take sh_slice_w / 64 of a producer XCD's slice of the routed units.
    SH_SLICE_W = int(sh_slice_w) if SH_PROD_XCD else 0
    assert 0 <= SH_SLICE_W <= 64
    # g2_steal finds another XCD's GEMM2 slice by the equal split, which sh_slice_w's weighted slices break.
    assert not (G2_STEAL and SH_SLICE_W), "g2_steal needs equal XCD slices (sh_slice_w 0)"
    assert not G1_PAIR or (N_MAJOR and G2_EARLY_K > 0 and sort_block_m == 64)
    assert G2_EARLY_K == 0 or (G2_EARLY_K >= 2 and 0 < G2_EARLY_P < 16)
    # en_order (FusedStage1Knobs.en_order): bit 1 runs the GEMM1 units, bit 2 the GEMM2 units, of the run of one
    # expert's m-tiles that lies wholly inside an XCD's slice in (expert, n)-major order, so the m-tiles of the run
    # read each weight tile at about the same time (same L2) instead of a row of n-tiles apart; bit 4 reads the
    # weights of such grouped units through the cache. A reordering of the units: every tile computes as before.
    # bf16_rows_always (FusedStage1Knobs.bf16_rows_always): every rank sends BF16 GEMM2 rows.
    assert 0 <= en_order < 8, "en_order takes bits 1, 2 and 4"

    @fx.struct
    class SharedStorage:
        pool: fx.Array[fx.Int8, lds_pool_bytes, 16]
        # Work-unit broadcast word, kept out of the pool: a fast wave's next ring copy must not race the slower
        # waves' read of the unit it starts.
        work_word: fx.Array[fx.Int8, 16, 16]
        # Per expert slot (64-expert chunks): its inclusive tile count and its row count.
        plan_incl: fx.Array[fx.Int32, plan_chunks * 64, 16]
        plan_count: fx.Array[fx.Int32, plan_chunks * 64, 16]
        # local_counts: per expert slot and source rank, the expert's rows from the ranks before it.
        plan_src: fx.Array[fx.Int32, plan_src_words, 16]

    swiglu_suffix = "" if swiglu_limit <= 0 else f"_sl{str(float(swiglu_limit)).replace('.', 'p')}"
    kernel_name = (
        f"megamoe_small_stage1_w{NUM_WAVES}_gm{grid_mult}_dcu{dispatch_blocks}_wpe{waves_per_eu_hint}"
        f"_bnt{b_cache_modifier}{swiglu_suffix}{'' if act in ('silu', 'situv2') else '_' + act}"
        f"{situv2_name_suffix(*situ) if act == 'situv2' else ''}"
        f"_fused{'_'.join(str(v) for v in fused)}"
        f"{f'_g2l{g2_epi_lean}' if g2_epi_lean else ''}"
        f"{'_hu' if head_uniform else ''}{f'_dn{direct_done}' if direct_done else ''}"
        f"{'_td' if tok_done else ''}"
        f"{'_b16ra' if bf16_rows_always else ''}{f'_en{en_order}' if en_order else ''}"
        f"{f'_ek{G2_EARLY_K}p{G2_EARLY_P}' if G2_EARLY_K else ''}"
        f"{'_stw' if stream_w else ''}"
        f"{f'_nm{n_major}' if n_major else ''}{'_cff' if comb_fp8_flat else ''}{'_lc' if local_counts else ''}{'_gp' if g1_pair else ''}{'_gpf' if g1_pair_first else ''}{f'_sw{sh_slice_w}' if sh_slice_w else ''}{'_gcf' if g1_cache_follow else ''}{'_wf8' if g2_wide_fp8 else ''}{'_nh' if n_major_halves else ''}"
        f"{f'_hr{comb_hot_reducers}' if comb_hot_reducers else ''}{'_gst' if g2_steal else ''}"
        f"{'_afp4' if a_fp4 else ''}"
        f"{'_px' if sh_prod_xcd else ''}{'_ff' if comb_flag_first else ''}{'_gs' if g2_spread else ''}"
        f"{'_pc' if PROD_CNT_FIRST else ''}{f'_et{epi_tight}' if epi_tight else ''}"
        f"{f'_v41sh{v41_shared}m{sh_bm}n{sh_g1_cols}x{sh_g2_cols}' if v41_shared else ''}"
        f"{'_pcn' if post_combine_norm else ''}{'_pczc' if post_combine_zero_centered else ''}"
        f"{'_pca' if post_combine_add_residual else ''}{'_pcq' if post_combine_quant_fp8 else ''}"
    )

    @flyc.jit
    def stage1_body(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32, sh_args,
        pc_args=None,
    ):
        # The kernel body; sh_args: v41_shared's six addresses (x, its scales, gate_up and its scales, down and
        # its scales), None without it.
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        disp_t = ptr_buf_tensor(addr_disp, fx.Int64)
        parity_t = ptr_buf_tensor(addr_parity, fx.Int32)
        expected_t = ptr_buf_tensor(addr_expected, fx.Int32)

        def _disp_ptr(slot):
            v = disp_t[fx.Int32(int(slot))]
            if const_expr(head_uniform):
                v = fx.Int64(comm_ops.wave_uniform_i64(v))
            return v

        def _sgpr_ptr(slot):
            # A pointer the consumer loops hold across the GEMMs: in SGPRs, as a VGPR pair it spills the K loops.
            return fx.Int64(comm_ops.wave_uniform_i64(_disp_ptr(slot)))

        a_work_head = _sgpr_ptr(DispatchSlot.WORK_HEAD)
        token_offsets = (_disp_ptr(DispatchSlot.TOKEN_ROWS), _disp_ptr(DispatchSlot.TOKEN_SCALES))

        # Roles by block id. The previous launch's last WG left the entry state (_retire): its epoch, parity and
        # expected source value, read past L2 here, and zeroed work and producer counters.
        cta = fx.Int32(fx.block_idx.x)
        old_epoch = buf_copy_load(ptr_buf_tensor(_disp_ptr(DispatchSlot.LAUNCH_EPOCH), fx.Int32), fx.Int32(entry_slot),
            cache_modifier=_SC0_SC1_CACHE)
        launch_epoch = fx.Int32(rocdl.readfirstlane(T.i32, old_epoch)) + fx.Int32(1)

        def _next_epoch():
            # This launch's parity and expected source value: the previous launch's, advanced.
            old_parity = buf_copy_load(parity_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
            old_expected0 = buf_copy_load(expected_t, fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
            old_expected1 = buf_copy_load(expected_t, fx.Int32(1), cache_modifier=_SC0_SC1_CACHE)
            parity = old_parity ^ fx.Int32(1)
            return parity, (parity == fx.Int32(0)).select(old_expected0, old_expected1) + fx.Int32(done_step)

        payload_parity, payload_expected = _next_epoch()
        owner = cta == fx.Int32(0)
        producer = (cta > fx.Int32(0)) & (cta <= fx.Int32(dispatch_blocks))
        producer_slot = cta - fx.Int32(1)
        if const_expr(SH_PROD_XCD):
            prod_xcd = cta & fx.Int32(7)
            producer = (cta < fx.Int32(num_cu)) & (prod_xcd >= fx.Int32(1)) & (prod_xcd <= fx.Int32(sh_prod_xcds))
            producer_slot = (cta >> fx.Int32(3)) * fx.Int32(sh_prod_xcds) + prod_xcd - fx.Int32(1)
        # tok_counters: this launch's half of the expert counters (every rank's launch has the same entry epoch).
        running_half = launch_epoch & fx.Int32(1) if const_expr(tok_counters) else None
        # tok_counters: byte offset of this launch's half of the srcmap and weight slots.
        meta_half = fx.Int64(running_half) * fx.Int64(fz_epr * fz_cap * 4) if const_expr(tok_counters) else None

        def _slot_meta_ptr(slot):
            v = _disp_ptr(slot)
            return v + meta_half if const_expr(tok_counters) else v

        def _retire(tx):
            # The last WG of the launch (every CTA read the entry state and took its last work, G2 and producer
            # counts before its combine ticket) leaves the next launch its entry state; the kernel boundary
            # orders these stores before that launch's entry loads. The parity and expected words are reloaded
            # (still this launch's entry values) rather than held through the launch.
            if tx < fx.Int32(8):
                # The XCD's work counter and its counts of its own GEMM1 units in the m-tiles cut at its slice ends.
                work_head_t = ptr_buf_tensor(_disp_ptr(DispatchSlot.WORK_HEAD), fx.Int32)
                for word in range_constexpr(5 if G1_PAIR_FIRST else 4 if G2_EARLY_K > 0 else 3):
                    buf_copy_store(work_head_t, tx * fx.Int32(16) + fx.Int32(word), fx.Int32(0),
                        cache_modifier=_SC0_SC1_CACHE)
            if const_expr(LOCAL_COUNTS):
                send_t = ptr_buf_tensor(_disp_ptr(DispatchSlot.SEND_CNT), fx.Int32)
                # The counters and the word past them (routes past _LOCAL_COUNT_ROUTE_ADDS).
                for i in range_constexpr(ceildiv(fz_total_experts + 1, TOTAL_THREADS)):
                    if tx + fx.Int32(i * TOTAL_THREADS) < fx.Int32(fz_total_experts + 1):
                        buf_copy_store(send_t, tx + fx.Int32(i * TOTAL_THREADS), fx.Int32(0),
                            cache_modifier=_SC0_SC1_CACHE)
            if tx == fx.Int32(0):
                parity, expected = _next_epoch()
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.GROUP_DONE), fx.Int32), fx.Int32(0),
                    fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(expected_t, parity, expected, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(parity_t, fx.Int32(0), parity, cache_modifier=_SC0_SC1_CACHE)
                buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.LAUNCH_EPOCH), fx.Int32), fx.Int32(entry_slot),
                    launch_epoch, cache_modifier=_SC0_SC1_CACHE)
                if const_expr(v41_shared):
                    # Every CTA made its last shared claims before its ticket.
                    for head in range_constexpr(_SH_HEAD, _SH_HEAD2 + 1):
                        buf_copy_store(ptr_buf_tensor(_disp_ptr(DispatchSlot.SH_SYNC), fx.Int32), fx.Int32(head),
                            fx.Int32(0), cache_modifier=_SC0_SC1_CACHE)

        if producer:
            prefetch_args = dict(  # noqa: C408
                fz_k=fz_k, fz_epr=fz_epr, fz_total_experts=fz_total_experts, fz_dim=model_dim,
                fz_scale_n_i32=fz_scale_n_i32, addr_disp=addr_disp, addr_in_tok=addr_in_tok,
                addr_in_idx=addr_in_idx, addr_in_wts=addr_in_wts, i32_cur_tok=i32_cur_tok,
                dispatch_blocks=dispatch_blocks, producer_slot=producer_slot, uniform=head_uniform, fz_fp4=a_fp4,
            )
            # Only the first round loads ahead; the payload loop loads the later rounds itself.
            prefetched = [prefetch_direct_fixed_slot_token(**prefetch_args)]
            emit_direct_fixed_slot_payload(
                num_waves=NUM_WAVES, fz_npes=fz_npes, fz_epr=fz_epr, fz_k=fz_k, fz_cap=fz_cap,
                fz_mtpr=fz_mtpr, rank=i32_rank, fz_nbytes=fz_nbytes, fz_scale_n_i32=fz_scale_n_i32,
                fz_enable_scales=fz_enable_scales, i32_cur_tok=i32_cur_tok, dispatch_blocks=dispatch_blocks,
                producer_slot=producer_slot, parity=payload_parity, expected=payload_expected,
                prefetched=prefetched, route_rounds=pre_rounds, prefetch_args=prefetch_args,
                direct_done=direct_done, running_half=running_half,
                send_cnt=_disp_ptr(DispatchSlot.SEND_CNT) if LOCAL_COUNTS else None,
                done_word=lds_typed_ptr(fx.Int32(g2_scratch_off + 12), T.i32, align=4) if LOCAL_COUNTS else None,
                cnt_first=PROD_CNT_FIRST, row_tail=model_dim % 1024 // 16,
            )
        if owner:
            emit_direct_fixed_slot_finalize(
                fz_npes=fz_npes, fz_epr=fz_epr, fz_cap=fz_cap, fz_tile_m=fz_tile_m, fz_k=fz_k, addr_disp=addr_disp,
                parity=payload_parity, expected=payload_expected,
                plan_nv=(_disp_ptr(DispatchSlot.PLAN_NV), launch_epoch), uniform=head_uniform,
                running_half=running_half, stream_w=stream_w, local_counts=LOCAL_COUNTS, fz_mtpr=fz_mtpr,
            )
        # The rows sit in the token-row region (row source rank * mtpr + token) and GEMM1 maps its tile rows through
        # the srcmap; the region offsets are read past the plan. A constant bound keeps the A buffer resource scalar.
        x_bytes = fx.Int32(_TOKEN_REGION_END)
        # i32 LDS bases of the plan tables; plan_ptr addresses their entries.
        incl_base = fx.Int32(fx.ptrtoint(lds.plan_incl.ptr))
        count_base = fx.Int32(fx.ptrtoint(lds.plan_count.ptr))
        src_base = fx.Int32(fx.ptrtoint(lds.plan_src.ptr))

        def plan_ptr(base, i):
            return lds_typed_ptr(base + i * fx.Int32(4), T.i32, align=4)

        def expert_ballot(base, index):
            # The number of experts whose inclusive count (the LDS table at base) is <= index: one lane an
            # expert slot, a ballot per 64 slots. Raw ballot / readfirstlane: FlyDSL has no wave vote API.
            lane = tid & fx.Int32(63)
            if const_expr(G1_PAIR and not a_fp4):
                # index >= 0, so this adds 0: the table addresses are computed per lookup, not held across the
                # FP8 pair unit (which has no register for them).
                lane = lane + (index < fx.Int32(0)).select(index, fx.Int32(0))
            expert = fx.Int32(0)
            for chunk in range_constexpr(plan_chunks):
                incl = fx.ptr_load(plan_ptr(base, fx.Int32(chunk * 64) + lane))
                mask = rocdl.ballot(T.i64, incl <= index)
                expert = expert + fx.Int32(fx.Int64(fx.math.ctpop(mask)))
            return fx.Int32(rocdl.readfirstlane(T.i32, expert))

        def plan_lookup(m_tile):
            # The tile's expert = the experts whose inclusive tile count is <= m_tile; the finalize's interleaved
            # m-tile: its first slot, rows and slot stride.
            expert = expert_ballot(incl_base, m_tile)
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
            tile = m_tile - incl_e + tiles_e
            rows_q, rows_r = _interleaved_rows(count_e, tiles_e)
            rows = rows_q + (tile < rows_r).select(fx.Int32(1), fx.Int32(0))
            slot_of = None
            before = []
            if const_expr(LOCAL_COUNTS):
                before = [
                    fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                        plan_ptr(src_base, expert * fx.Int32(fz_npes) + fx.Int32(src)))))
                    for src in range_constexpr(1, fz_npes)
                ]

            def place_slot(place):
                # The slot of the expert's row ``place``; local_counts: inside its source rank's group.
                slot = expert * fx.Int32(fz_cap) + place
                if const_expr(LOCAL_COUNTS):
                    place = (place < count_e).select(place, count_e - fx.Int32(1))
                    source = fx.Int32(0)
                    first = fx.Int32(0)
                    for bound in before:
                        past = place >= bound
                        source = source + past.select(fx.Int32(1), fx.Int32(0))
                        first = past.select(bound, first)
                    slot = expert * fx.Int32(fz_cap) + source * fx.Int32(fz_mtpr) + place - first
                return slot

            if const_expr(LOCAL_COUNTS):

                def slot_of(row):
                    return place_slot(tile + row * tiles_e)

            pair = None
            if const_expr(G1_PAIR):
                # Rows fz_tile_m.. of a pair unit are the next m-tile's.

                def pair_slot(row):
                    return place_slot(tile + (row >> fx.Int32(6)) + (row & fx.Int32(63)) * tiles_e)

                def pair_ok(row):
                    sub_rows = rows_q + ((tile + (row >> fx.Int32(6))) < rows_r).select(fx.Int32(1), fx.Int32(0))
                    return ((row & fx.Int32(63)) < sub_rows) & (row < fx.Int32(2 * fz_tile_m))

                pair = (pair_slot, pair_ok, m_tile + fx.Int32(1) < incl_e)
            return expert, expert * fx.Int32(fz_cap) + tile, rows, tiles_e, slot_of, pair

        def expert_span(m_tile):
            # [first m-tile, end m-tile) of the expert holding m_tile (the plan_lookup ballot).
            expert = expert_ballot(incl_base, m_tile)
            incl_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(incl_base, expert))))
            count_e = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(plan_ptr(count_base, expert))))
            tiles_e = (count_e + fx.Int32(fz_tile_m - 1)) // fx.Int32(fz_tile_m)
            return incl_e - tiles_e, incl_e

        def en_remap(w, lo_flat, hi_flat, n_per_m):
            # en_order: (expert, n)-major order inside the run of one expert's m-tiles that lies wholly in the
            # slice [lo_flat, hi_flat) of the m-major unit space (n_per_m units an m-tile). A bijection on the
            # run's units: the slice owns the same units and the m-tiles its ends cut keep their place.
            # Returns (unit, m-tiles in the run or 1 outside one).
            m = w // fx.Int32(n_per_m)
            e_lo, e_hi = expert_span(m)
            full_lo = (lo_flat + fx.Int32(n_per_m - 1)) // fx.Int32(n_per_m)
            full_hi = hi_flat // fx.Int32(n_per_m)
            a = (e_lo > full_lo).select(e_lo, full_lo)
            b = (e_hi < full_hi).select(e_hi, full_hi)
            g = b - a
            inside = (m >= a) & (m < b) & (g >= fx.Int32(2))
            gs = inside.select(g, fx.Int32(1))
            ab = inside.select(a, m)
            p = w - ab * fx.Int32(n_per_m)
            n2 = p // gs
            m2 = ab + p - n2 * gs
            return inside.select(m2 * fx.Int32(n_per_m) + n2, w), gs

        def _g1_cm(w_cm):
            # g1_cache_follow: the output through the cache, the weight scales by the body's weight policy.
            return {"q_cm": 0, "sw_cm": 3 if w_cm else 0} if g1_cache_follow else {}

        ring_g1 = {cm: make_ring_gemm1(a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=sort_block_m, pf=ring_pf1, nbuf=ring_nb1, w_cm=cm, swiglu_limit=swiglu_limit,
            act=act, tight=G1_TIGHT, situ=situ, **_g1_cm(cm))
            for cm in {b_cache_modifier, 0}}
        # An m-tile of at most half the rows is its expert's only one: its half-height bodies stream the weights.
        ring_g1_half = make_ring_gemm1(a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=half_rows, pf=ring_pf1, nbuf=ring_nb1, w_cm=b_cache_modifier,
            swiglu_limit=swiglu_limit, act=act, tile_rows=sort_block_m, tight=G1_TIGHT, situ=situ,
            **_g1_cm(b_cache_modifier)) if half_rows else None
        ring_g1_pair = make_ring_gemm1(a_fp4=a_fp4, model_dim=model_dim, inter_dim=inter_dim, tile_n=tile_n,
            nw=NUM_WAVES, bm=2 * sort_block_m, pf=ring_pfp, nbuf=ring_nbp, w_cm=0, swiglu_limit=swiglu_limit,
            act=act, tile_rows=sort_block_m, tight=G1_TIGHT, situ=situ, **_g1_cm(0)) if G1_PAIR else None
        ring_g2_start, ring_g2_run = make_ring_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=sort_block_m,
            bn=g2_bn, nw=NUM_WAVES, pf=ring_pf2, nbuf=ring_nb2)
        ring_g2_run_half = make_ring_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=half_rows, bn=g2_bn,
            nw=NUM_WAVES, pf=ring_pf2, nbuf=ring_nb2, tile_rows=sort_block_m)[1] if half_rows else None
        ring_srcmap = ptr_buf_tensor(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(DispatchSlot.G2_STIDS))),
            fx.Int32)
        lds_i8 = fx.recast_iter(fx.Int8, lds.pool.ptr)

        a_g2_cnt = _sgpr_ptr(DispatchSlot.G2_CNT)
        a_g2_ready = _sgpr_ptr(DispatchSlot.G2_READY)
        g2_lane = tid % fx.Int32(64)
        g2_wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.pool.ptr))
        g2_scratch = lds_typed_ptr(fx.Int32(g2_scratch_off), T.i32, align=4)

        first_local = fx.Int32(0)
        nv_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 4), T.i32, align=4)

        if const_expr(v41_shared):
            # The shared expert of this rank's rows. A GEMM1 unit's activation goes past L2 (its GEMM2 units may run
            # on another XCD); the m-tile's last GEMM1 unit raises its ready epoch and rewinds its count. A GEMM2
            # unit waits for that epoch and writes its BF16 rows into the combine output, past L2, before the CTA's
            # combine ticket (the reducers add the routed sum after every flag, this rank's last).
            sh_g1 = make_v41_shared_gemm1(model_dim=model_dim, inter_dim=inter_dim, ksplit=v41_shared,
                swiglu_limit=swiglu_limit, bm=sh_bm, g1_cols=sh_g1_cols, out_cm=_SC0_SC1_CACHE,
                **({"pf": sh_ring[0], "nbuf": sh_ring[1]} if sh_ring else {}))
            sh_g2 = make_v41_shared_gemm2(model_dim=model_dim, inter_dim=inter_dim, bm=sh_bm, g2_cols=sh_g2_cols,
                **({"pf": sh_ring[2], "nbuf": sh_ring[3]} if sh_ring else {}))
            lds_f32 = fx.recast_iter(fx.Float32, lds.pool.ptr)
            sh_tiles = (i32_cur_tok + fx.Int32(sh_bm - 1)) // fx.Int32(sh_bm)
            sh_g1_units = sh_tiles * fx.Int32(sh_n1)
            sh_g2_units = sh_tiles * fx.Int32(sh_n2)
            sh_word = fx.recast_iter(fx.Int32, lds.work_word.ptr)
            sh_word_view = fx.make_view(sh_word, fx.make_layout(1, 1))

            def _sh_claim(head):
                if tid == fx.Int32(0):
                    sh_claim = fx.Int32(comm_ops.atomic_add_agent(
                        _sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(head * 4), fx.Int32(1)))
                    fx.ptr_store(Vec.from_elements([sh_claim], fx.Int32), sh_word)
                fx.barrier()
                return fx.Int32(rocdl.readfirstlane(T.i32, Vec(sh_word_view.load())[0]))

            def _sh_g1_unit(sh_u):
                sh_x, sh_xs, sh_gu, sh_gus = (fx.Int64(comm_ops.wave_uniform_i64(a)) for a in sh_args[:4])
                sh_sync = _sgpr_ptr(DispatchSlot.SH_SYNC)
                sh_m1 = sh_u // fx.Int32(sh_n1)
                sh_g1(lds_base=lds_base_i32, lds_i8=lds_i8, lds_f32=lds_f32, x=sh_x, xs=sh_xs, w=sh_gu, sw=sh_gus,
                    q=_sgpr_ptr(DispatchSlot.SH_ACT), qs=_sgpr_ptr(DispatchSlot.SH_ACT_SCALE), m_tile=sh_m1,
                    n_tile=sh_u - sh_m1 * fx.Int32(sh_n1), rows=i32_cur_tok)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
                if tid == fx.Int32(0):
                    sh_cnt = sh_sync + fx.Int64(_SH_CNT * 4) + fx.Int64(sh_m1) * fx.Int64(4)
                    if fx.Int32(comm_ops.atomic_add_agent(sh_cnt, fx.Int32(1))) == fx.Int32(sh_n1 - 1):
                        comm_ops.store_i32_global_agent_release(
                            sh_sync + fx.Int64(_SH_READY * 4) + fx.Int64(sh_m1) * fx.Int64(4), launch_epoch)
                        comm_ops.atomic_add_agent(sh_cnt, fx.Int32(-sh_n1))

            def _sh_g2_unit(sh_v):
                sh_dn, sh_dns = (fx.Int64(comm_ops.wave_uniform_i64(a)) for a in sh_args[4:])
                sh_m2 = sh_v // fx.Int32(sh_n2)
                if tid == fx.Int32(0):
                    comm_ops.wait_i32_until_equals(_sgpr_ptr(DispatchSlot.SH_SYNC) + fx.Int64(_SH_READY * 4)
                        + fx.Int64(sh_m2) * fx.Int64(4), launch_epoch)
                fx.barrier()
                # The activation went past L2 before the epoch: only this CU's L1 can be stale.
                comm_ops.invalidate_l1()
                sh_g2(lds_base=lds_base_i32, lds_i8=lds_i8, q=_sgpr_ptr(DispatchSlot.SH_ACT),
                    qs=_sgpr_ptr(DispatchSlot.SH_ACT_SCALE), w=sh_dn, sw=sh_dns, out=_sgpr_ptr(DispatchSlot.FC_OUT),
                    m_tile=sh_m2, n_tile=sh_v - sh_m2 * fx.Int32(sh_n2), rows=i32_cur_tok, out_cm=_SC0_SC1_CACHE)
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)

            def _sh_gemm1():
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_u = _sh_claim(_SH_HEAD)
                    if sh_u < sh_g1_units:
                        _sh_g1_unit(sh_u)
                    fx.barrier()
                    sh_active = sh_u < sh_g1_units

            def _sh_gemm2():
                sh_active = fx.Int32(1) == fx.Int32(1)
                while sh_active:
                    sh_v = _sh_claim(_SH_HEAD2)
                    if sh_v < sh_g2_units:
                        _sh_g2_unit(sh_v)
                    fx.barrier()
                    sh_active = sh_v < sh_g2_units

            # Workgroups b and b + grid / 2 share a CU. A GEMM1 unit on a producer's CU slows its sends, and the
            # source flag waits for the slowest producer: the units go to the CTAs of the CUs without a producer,
            # or to every CTA when those would need more than _SH_FREE_ROUNDS turns each.
            sh_half = launch_grid_x // 2
            sh_free_ctas = 2 * (sh_half - planner_blocks - dispatch_blocks) if grid_mult == 2 else 0
            if const_expr(sh_free_ctas > 0):
                sh_mate = (cta < fx.Int32(sh_half)).select(cta + fx.Int32(sh_half), cta - fx.Int32(sh_half))
                sh_free = (cta > fx.Int32(dispatch_blocks)) & (sh_mate > fx.Int32(dispatch_blocks))
                if const_expr(SH_PROD_XCD):
                    sh_lo = (cta < fx.Int32(sh_half)).select(cta, sh_mate)
                    sh_xcd = sh_lo & fx.Int32(7)
                    sh_free = ((sh_xcd == fx.Int32(0)) | (sh_xcd > fx.Int32(sh_prod_xcds))) & (sh_lo != fx.Int32(0))
                if sh_free | (sh_g1_units > fx.Int32(_SH_FREE_ROUNDS * sh_free_ctas)):
                    _sh_gemm1()
            else:
                _sh_gemm1()

        def _local_plan():
            # Wave 0: wait for every source as the plan CTA does, then build this CTA's plan table in LDS. The
            # counts are final once the sources are done; they are read past L2 (the last WG of the launch
            # that used them before zeroed them). Returns the plan word's low half.
            lane = tid & fx.Int32(63)
            a_done = _disp_ptr(DispatchSlot.COUNT_DONE)
            for source in range(lane, fz_npes, 64):
                done_index = payload_parity * fx.Int32(fz_npes) + source
                comm_ops.wait_i32_until_equals(a_done + fx.Int64(done_index) * fx.Int64(4), payload_expected)
            comm_ops.invalidate_l1()
            a_running = _disp_ptr(DispatchSlot.RUNNING)
            if const_expr(tok_counters):
                a_running = a_running + fx.Int64(running_half) * fx.Int64(half_counts * 4)
            chunks, total_tiles, routed_rows, max_count, _overflow, no_overflow = _plan_counts(
                a_running, lane, fz_epr, fz_cap, fz_tile_m, count_cm=_SC0_SC1_CACHE,
                sources=fz_npes if LOCAL_COUNTS else 0, fz_mtpr=fz_mtpr)
            hot_expert = max_count >= fx.Int32(_HOT_EXPERT_MIN_ROWS)
            plan_low = _plan_flag(no_overflow, total_tiles, hot_expert, routed_rows, fz_tile_m, fz_k, stream_w)
            if const_expr(N_MAJOR):
                plan_low = plan_low | hot_expert.select(fx.Int32(1 << _PLAN_SKEW_BIT), fx.Int32(0))
            for chunk in range_constexpr(plan_chunks):
                _valid, _expert, safe_count, num_expert_tiles, metadata_base, before = chunks[chunk]
                slot = fx.Int32(chunk * 64) + lane
                fx.ptr_store(metadata_base + num_expert_tiles, plan_ptr(incl_base, slot))
                fx.ptr_store(safe_count, plan_ptr(count_base, slot))
                if const_expr(LOCAL_COUNTS):
                    for src in range_constexpr(1, fz_npes):
                        fx.ptr_store(before[src], plan_ptr(src_base, slot * fx.Int32(fz_npes) + fx.Int32(src)))
            return plan_low
        if tid == fx.Int32(0):
            xcd = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
            # The previous launch left the counters zeroed: the first work fetch overlaps the plan wait.
            first_local = fx.Int32(
                comm_ops.atomic_add_agent(a_work_head + fx.Int64(xcd) * fx.Int64(64), fx.Int32(1)))
        if tid < fx.Int32(64):
            plan_low_local = _local_plan()
            if tid == fx.Int32(0):
                fx.ptr_store(plan_low_local, nv_ptr)
        fx.barrier()
        plan_low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(nv_ptr).ir_value()))
        num_valid = plan_low & fx.Int32((1 << (_PLAN_SKEW_BIT if N_MAJOR else _PLAN_CACHED_W_BIT)) - 1)
        # n_major: the rank has a hot expert (its CTAs' own plan bit); every other rank runs the m-tile order.
        skew = (plan_low >> fx.Int32(_PLAN_SKEW_BIT)) & fx.Int32(1) if N_MAJOR else fx.Int32(0)
        x_token = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(token_offsets[0])))
        scale_token = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(token_offsets[1] // fx.Int64(16))))
        cached_w = (plan_low >> fx.Int32(_PLAN_CACHED_W_BIT)) & fx.Int32(1)
        num_m_tiles = ceildiv(num_valid, fx.Int32(sort_block_m))
        # The GEMM1 unit space: N_TILES units per m-tile.
        total_work = num_m_tiles * fx.Int32(N_TILES)

        # Control CTAs join the work pool after dispatch.
        consumer_active = fx.Int32(1) == fx.Int32(1)
        work_scratch = fx.recast_iter(fx.Int32, lds.work_word.ptr)
        work_scratch_view = fx.make_view(work_scratch, fx.make_layout(1, 1))
        work_shard = fx.Int32(comm_ops.hw_xcc_id()) & fx.Int32(7)
        # Equal slices of the unit space, so an m-tile count that is not a multiple of 8 does not leave one XCD a
        # whole m-tile behind. GEMM2 of an m-tile reads its GEMM1 output from the L2 of the XCD that wrote it,
        # except in the m-tiles cut by a slice end (see _count_tile). Slice ends fall on groups of 4 n-tiles,
        # whose output scales fill whole 256-byte blocks: no cache line of GEMM1 output is written by two XCDs.
        # (2 n-tiles of tile_n 256 cover the same 256 output columns when N_TILES is not a multiple of 4.)
        cut_tiles = 4 if const_expr(N_TILES % 4 == 0) else 2
        assert N_TILES % cut_tiles == 0 and tile_n * cut_tiles >= 512
        pos_lo = ((work_shard * total_work) // fx.Int32(8)) & fx.Int32(-cut_tiles)
        pos_hi = ((work_shard + fx.Int32(1)) * total_work) // fx.Int32(8) & fx.Int32(-cut_tiles)
        if const_expr(SH_SLICE_W):
            slice_total = SH_SLICE_W * (8 - sh_prod_xcds) + 64 * sh_prod_xcds

            def _slice_cum(x):
                prod = x - fx.Int32(1)
                prod = (prod > fx.Int32(0)).select(prod, fx.Int32(0))
                prod = (prod < fx.Int32(sh_prod_xcds)).select(prod, fx.Int32(sh_prod_xcds))
                return (x - prod) * fx.Int32(SH_SLICE_W) + prod * fx.Int32(64)

            w_lo = ((_slice_cum(work_shard) * total_work) // fx.Int32(slice_total)) & fx.Int32(-cut_tiles)
            w_hi = ((_slice_cum(work_shard + fx.Int32(1)) * total_work) // fx.Int32(slice_total)) & fx.Int32(
                -cut_tiles)
            pos_lo = (skew != fx.Int32(0)).select(pos_lo, w_lo)
            pos_hi = (skew != fx.Int32(0)).select(pos_hi, w_hi)
        shard_base, shard_end = pos_lo, pos_hi
        shard_work = shard_end - shard_base

        # The m-tiles at this XCD slice's ends that the slice cuts (-1: the end is on an m-tile boundary).
        cut_lo = (shard_base % fx.Int32(N_TILES) != fx.Int32(0)).select(
            shard_base // fx.Int32(N_TILES), fx.Int32(-1))
        cut_hi = (shard_end % fx.Int32(N_TILES) != fx.Int32(0)).select(
            shard_end // fx.Int32(N_TILES), fx.Int32(-1))

        def _cut_own(m):
            return (m == cut_lo) | (m == cut_hi)

        def _n_major_unit(unit, base, end, nt):
            # The unit at position ``unit - base`` of the n-major order of [base, end) (nt units an m-tile): its
            # whole m-tiles column by column, then the units of the m-tiles its ends cut.
            m0 = (base + fx.Int32(nt - 1)) // fx.Int32(nt)
            m1 = end // fx.Int32(nt)
            full = m1 - m0
            has_full = full > fx.Int32(0)
            safe_full = has_full.select(full, fx.Int32(1))
            pos = unit - base
            if const_expr(N_MAJOR_HALVES):
                # Two halves of the whole m-tiles, one after the other: the first is complete (GEMM2 can start on
                # it) while the second still runs.
                first = (full + fx.Int32(1)) >> fx.Int32(1)
                second_pos = pos - first * fx.Int32(nt)
                in_second = second_pos >= fx.Int32(0)
                tiles = in_second.select(full - first, first)
                tiles = (tiles > fx.Int32(0)).select(tiles, fx.Int32(1))
                half_pos = in_second.select(second_pos, pos)
                col = half_pos // tiles
                in_full = (m0 + in_second.select(first, fx.Int32(0)) + half_pos - col * tiles) * fx.Int32(nt) + col
            else:
                col = pos // safe_full
                in_full = m0 * fx.Int32(nt) + (pos - col * safe_full) * fx.Int32(nt) + col
            rest = pos - full * fx.Int32(nt)
            head = m0 * fx.Int32(nt) - base
            in_rest = (rest < head).select(base + rest, m1 * fx.Int32(nt) + rest - head)
            return has_full.select((rest < fx.Int32(0)).select(in_full, in_rest), unit)

        # The pending unit's m-tile.
        pend_m = fx.Int32(-1)
        g1_fetch = fx.Int32(0)
        g1_leave = fx.Int32(0)
        early_thr = shard_work
        if const_expr(G2_EARLY_K > 0):
            early_cta = ((fx.block_idx.x >> fx.Int32(3)) % fx.Int32(G2_EARLY_K)) == fx.Int32(0)
            early_thr = early_cta.select(shard_work * fx.Int32(G2_EARLY_P) // fx.Int32(16), shard_work)
            if const_expr(N_MAJOR):
                # No m-tile is complete before the slice's last column: every CTA stays in GEMM1.
                early_thr = (skew != fx.Int32(0)).select(shard_work, early_thr)

        def _count_tile(m):
            # Count a finished tile of m-tile m (its stores completed before the loop-end barrier); the last of
            # the m-tile's N_TILES tiles raises its GEMM2 ready epoch. A cut m-tile runs on two XCDs: each counts
            # its part once, by its last own unit, after writing its L2 back for the other XCD's GEMM2 tiles.
            inc = fx.Int32(1)
            if _cut_own(m):
                side = (m == cut_lo).select(fx.Int32(4), fx.Int32(8))
                own_hi = (shard_end < (m + fx.Int32(1)) * fx.Int32(N_TILES)).select(
                    shard_end, (m + fx.Int32(1)) * fx.Int32(N_TILES))
                own_lo = (shard_base > m * fx.Int32(N_TILES)).select(shard_base, m * fx.Int32(N_TILES))
                old_own = fx.Int32(comm_ops.atomic_add_agent(
                    a_work_head + fx.Int64(work_shard) * fx.Int64(64) + fx.Int64(side), fx.Int32(1)))
                inc = (old_own + fx.Int32(1) == own_hi - own_lo).select(own_hi - own_lo, fx.Int32(0))
                if inc != fx.Int32(0):
                    comm_ops.fence_agent_release()
            if inc != fx.Int32(0):
                cnt_addr = a_g2_cnt + fx.Int64(m) * fx.Int64(4)
                old_cnt = fx.Int32(comm_ops.atomic_add_agent(cnt_addr, inc))
                if old_cnt + inc == fx.Int32(N_TILES):
                    # One writer per m-tile and launch; GEMM2 waits for equality, so the epoch may wrap
                    # (a max would stick at 0xffffffff).
                    epoch = launch_epoch
                    if const_expr(G1_PAIR and not a_fp4):
                        # m * (m + 1) is even: adds 0, so the epoch is formed at the store instead of held in a register.
                        epoch = launch_epoch + ((m * (m + fx.Int32(1))) & fx.Int32(1))
                    comm_ops.store_i32_global_agent_release(a_g2_ready + fx.Int64(m) * fx.Int64(4), epoch)
                    # All counts of this launch are in: rewind to 0 for the next launch.
                    comm_ops.atomic_add_agent(cnt_addr, fx.Int32(-N_TILES))

        def _run_tile(work, mate=None, use_cached=None):
            # A GEMM1 unit of one m-tile: the half-height body (at most half the rows), else the streamed or
            # (cached_w; en_order bit 4: use_cached) the cached-weight body. ``mate`` (g1_pair): the CTA also holds
            # the next m-tile's unit of this column; when both are one expert's, one pair unit runs them (returns 1).
            if const_expr(use_cached is None):
                use_cached = cached_w
            m_tile = fx.Int32(rocdl.readfirstlane(T.i32, work // fx.Int32(N_TILES)))
            n_tile = fx.Int32(rocdl.readfirstlane(T.i32, work)) - m_tile * fx.Int32(N_TILES)
            expert, tile_row_base, rows, row_stride, slot_of, pair = plan_lookup(m_tile)

            def run(body, slot_of=slot_of, row_ok=None):
                body(lds_base=lds_base_i32, lds_i8=lds_i8, x=x, sx=scale_x, w=w, sw=scale_w, q=out,
                    qs=out_scale, srcmap=ring_srcmap, x_token=x_token, scale_token=scale_token, x_bytes=x_bytes,
                    expert=expert, m_tile=m_tile, n_tile=n_tile, tile_row_base=tile_row_base, rows=rows,
                    row_stride=row_stride, slot_of=slot_of, row_ok=row_ok)

            def run_full():
                if const_expr(b_cache_modifier != 0):
                    if use_cached != fx.Int32(0):
                        run(ring_g1[0])
                    else:
                        run(ring_g1[b_cache_modifier])
                else:
                    run(ring_g1[0])

            def run_single():
                if const_expr(half_rows):
                    if rows <= fx.Int32(half_rows):
                        run(ring_g1_half)
                    else:
                        run_full()
                else:
                    run_full()

            paired = fx.Int32(0)
            if const_expr(G1_PAIR):
                paired = (mate & pair[2]).select(fx.Int32(1), fx.Int32(0))
                if paired != fx.Int32(0):
                    run(ring_g1_pair, slot_of=pair[0], row_ok=pair[1])
                else:
                    run_single()
            else:
                run_single()
            return paired

        # g1_pair: the second unit of a claim that did not run as a pair, and a pair's second m-tile to count.
        carry = fx.Int32(-1)
        pend_m2 = fx.Int32(-1)
        work2_ptr = lds_typed_ptr(fx.Int32(g2_scratch_off + 8), T.i32, align=4)
        while consumer_active:
            if tid == fx.Int32(0):
                local_work = first_local
                g1_refetch = g1_fetch != fx.Int32(0)
                g1_head = a_work_head + fx.Int64(work_shard) * fx.Int64(64)
                if const_expr(G1_PAIR_FIRST):
                    g1_refetch = g1_refetch | (skew != fx.Int32(0))
                    g1_head = g1_head + fx.Int64((skew != fx.Int32(0)).select(fx.Int32(16), fx.Int32(0)))
                if g1_refetch:
                    if const_expr(G2_EARLY_K > 0):
                        local_work = shard_work
                        claim = g1_leave == fx.Int32(0)
                        claim_units = fx.Int32(1)
                        if const_expr(G1_PAIR):
                            claim = claim & (carry < fx.Int32(0))
                            claim_units = (skew != fx.Int32(0)).select(fx.Int32(2), fx.Int32(1))
                        if claim:
                            local_work = fx.Int32(comm_ops.atomic_add_agent(g1_head, claim_units))
                    else:
                        local_work = fx.Int32(
                            comm_ops.atomic_add_agent(
                                a_work_head + fx.Int64(work_shard) * fx.Int64(64), fx.Int32(1)
                            )
                        )
                # Count the previous tile of this CTA (its stores completed before the loop-end barrier)
                # next to the work fetch, so the two atomics share one round trip.
                if pend_m >= fx.Int32(0):
                    _count_tile(pend_m)
                if const_expr(G1_PAIR):
                    if pend_m2 >= fx.Int32(0):
                        _count_tile(pend_m2)
                unit = shard_base + local_work
                if const_expr(N_MAJOR):
                    # Only a rank with a hot expert pays for the reordering.
                    if skew != fx.Int32(0):
                        unit = _n_major_unit(unit, shard_base, shard_end, N_TILES)
                work = (local_work < shard_work).select(unit, total_work)
                if const_expr(G1_PAIR):
                    # The claim's second unit (a 2-unit claim past the first fetch), or the carried one alone.
                    second = fx.Int32(-1)
                    pair_fetch = g1_fetch != fx.Int32(0)
                    if const_expr(G1_PAIR_FIRST):
                        pair_fetch = pair_fetch | (skew != fx.Int32(0))
                    if (skew != fx.Int32(0)) & pair_fetch & (carry < fx.Int32(0)) & (
                            local_work + fx.Int32(1) < shard_work):
                        second = _n_major_unit(
                            shard_base + local_work + fx.Int32(1), shard_base, shard_end, N_TILES)
                    work = (carry >= fx.Int32(0)).select(carry, work)
                    fx.ptr_store(second, work2_ptr)
                # The shard's GEMM2 units follow its GEMM1 units on the same counter: the fetch that ends
                # GEMM1 is this CTA's first GEMM2 unit.
                fx.ptr_store(local_work - shard_work, g2_scratch)
                fx.ptr_store(Vec.from_elements([work], fx.Int32), work_scratch)
            fx.barrier()
            work = Vec(work_scratch_view.load())[0]
            has_work = (work < total_work).select(fx.Int32(1), fx.Int32(0))
            g1_cached = None
            if const_expr(en_order & 1):
                # (A CTA without work looks up a unit of its slice and keeps its own.)
                work_r, g1_grp = en_remap((has_work != fx.Int32(0)).select(work, shard_base), shard_base,
                    shard_end, N_TILES)
                en_work = has_work != fx.Int32(0)
                if const_expr(N_MAJOR):
                    # A rank with a hot expert keeps its n_major order.
                    en_work = en_work & (skew == fx.Int32(0))
                work = en_work.select(work_r, work)
                if const_expr(en_order & 4):
                    g1_cached = cached_w | (g1_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
            # Same-XCD handoff: store completion puts the tile in the shared L2; the next work fetch
            # counts it and the last of the m-tile's N_TILES CTAs raises its ready epoch.
            if const_expr(G1_PAIR):
                paired = fx.Int32(0)
                work2 = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(work2_ptr).ir_value()))
                if has_work != fx.Int32(0):
                    paired = _run_tile(work, work2 == work + fx.Int32(N_TILES), g1_cached)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                pend_m2 = (paired != fx.Int32(0)).select(work // fx.Int32(N_TILES) + fx.Int32(1), fx.Int32(-1))
                carry = ((has_work != fx.Int32(0)) & (paired == fx.Int32(0))).select(work2, fx.Int32(-1))
            else:
                if has_work != fx.Int32(0):
                    _run_tile(work, use_cached=g1_cached)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
            pend_m = (has_work != fx.Int32(0)).select(work // fx.Int32(N_TILES), fx.Int32(-1))
            consumer_active = has_work != fx.Int32(0)
            g1_fetch = fx.Int32(1)
            if const_expr(G2_EARLY_K > 0):
                g1_leave = ((has_work != fx.Int32(0)) & (work - shard_base >= early_thr)).select(
                    fx.Int32(1), fx.Int32(0))

        if tid < fx.Int32(fz_npes):
            g2_peer_base = ptr_buf_tensor(_disp_ptr(DispatchSlot.G2_P2P_COMB_INP), fx.Int64)[tid]
            fx.ptr_store(g2_peer_base, lds_typed_ptr(fx.Int32(g2_lay["peer"]) + tid * fx.Int32(8), T.i64, align=8))
        # The XCD's slice of the GEMM2 unit space, at the same place in the m-tiles as its GEMM1 slice: an m-tile
        # that GEMM1 did not cut keeps its GEMM2 on the XCD whose L2 holds its GEMM1 output (an independent
        # equal split could move the first units of such an m-tile to the previous XCD when the GEMM1 slice end
        # was rounded down to an m-tile boundary).
        g2_base = (pos_lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
        g2_units = (pos_hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES) - g2_base
        g2_head = a_work_head + fx.Int64(work_shard) * fx.Int64(64)
        g2_active = fx.Int32(1) == fx.Int32(1)
        g2_fetch = fx.Int32(0)
        g2_claim_base = shard_work
        if const_expr(G2_EARLY_K > 0):
            g2_head = g2_head + fx.Int64(12)
            g2_fetch = fx.Int32(1)
            g2_claim_base = fx.Int32(0)
        # A rank that receives many rows sends its GEMM2 rows as FP8: they halve the traffic it would otherwise
        # spend most of its GEMM2 sending; the other ranks keep BF16 rows.
        fp8_rows = (plan_low >> fx.Int32(_PLAN_FP8_ROWS_BIT)) & fx.Int32(1)
        if const_expr(tok_done or bf16_rows_always):
            # bf16_rows_always: every rank returns BF16 rows (the layout's staged route's return).
            fp8_rows = fx.Int32(0)
        tok_off = tok_reset = fx.Int64(0)
        if const_expr(tok_counters):
            # tok_done counters: this launch's half and the previous launch's (by the parity of the shared epoch).
            tok_base = _disp_ptr(DispatchSlot.TOK_DONE_OFF)
            tok_par = fx.Int64(launch_epoch & fx.Int32(1))
            tok_off = tok_base + tok_par * fx.Int64(fz_mtpr * 4)
            tok_reset = tok_base + (fx.Int64(1) - tok_par) * fx.Int64(fz_mtpr * 4)
        # The other GEMM2 pointers in SGPRs, loaded past GEMM1: held through its K loop, they spill it.
        g2_ring_args = (*(_sgpr_ptr(slot) for slot in (DispatchSlot.G2_AQ, DispatchSlot.G2_ASCALE, DispatchSlot.G2_BQ,
            DispatchSlot.G2_BSCALE)), *(fx.Int64(comm_ops.wave_uniform_i64(_slot_meta_ptr(slot))) for slot in (
            DispatchSlot.G2_STIDS, DispatchSlot.G2_SWEIGHTS)), a_g2_ready)

        def _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, w_cm, half=False):
            aq_u, ascale_u = g2_ring_args[:2]
            acc = (ring_g2_run_half if const_expr(half) else ring_g2_run)(ctx, w_ring, lds_base=lds_base_i32,
                lds_i8=lds_i8, m_tile=g2_m, aq=aq_u, ascale=ascale_u, w_cm=w_cm)
            if const_expr(half):
                acc = acc + [[fx.full(4, 0.0, fx.Float32) for _ in acc[0]] for _ in acc]
            if tid < fx.Int32(sort_block_m):
                packed = (tid < rows).select(packed, fx.Int32(fz_npes * fz_mtpr))
                fx.ptr_store(packed, lds_typed_ptr(fx.Int32(g2_lay["packed"]) + tid * fx.Int32(4), T.i32, align=4))
                fx.ptr_store(weight, lds_typed_ptr(fx.Int32(g2_lay["weight"]) + tid * fx.Int32(4), T.f32, align=4))
            # fmt: off
            p2p_scatter_epilog(lds_base_i32, acc, g2_n, g2_wave, g2_lane, N_OUT=model_dim, BM=sort_block_m,
                BN=g2_bn, npes=fz_npes, topk=fz_k, log2_max_tok=fz_mtpr.bit_length() - 1,
                mask_max_tok=fz_mtpr - 1, recv_cap=int(g2_recv_cap),
                comb_inp_nbytes=fz_mtpr * fz_k * model_dim * 2,
                meta=Stage2Meta(lds_base_i32, g2_lay["packed"], g2_lay["weight"], g2_lay["peer"]),
                p2p_quant_type="dynamic", store_cm=0, fp8_store_cm=2, fp8_rows=fp8_rows, elem_view_stores=True,
                lean=g2_epi_lean, tok_off=tok_off if const_expr(tok_done) else None,
                bf16_head_tokens=bf16_head_tokens, wide_bf16=not g2_epi_lean and not tok_done, acc_t=True,
                wide_fp8=g2_wide_fp8, wide_spread=bool(g2_spread), wide_tight=bool(epi_tight & 8))
            # fmt: on

        def _run_g2(g2_m, g2_n, g2_cw=None, stolen=None):
            if const_expr(g2_cw is None):
                g2_cw = cached_w
            g2_m = fx.Int32(rocdl.readfirstlane(T.i32, g2_m))
            g2_n = fx.Int32(rocdl.readfirstlane(T.i32, g2_n))
            expert, tile_row_base, rows, row_stride, slot_of, _pair = plan_lookup(g2_m)
            # The m-tile's GEMM1 output is complete at its ready epoch. Thread 0's first read of it goes ahead of
            # the first weight steps (streamed in both bodies), which do not depend on it: a plain load past the
            # caches whose value differs per lane (the other lanes read out of bounds), so neither a volatile /
            # atomic access nor a scalar copy waits for it at once. The rows' route ids and weights are loaded
            # ahead too and reach LDS after the K loop.
            _aq, _ascale, bq_u, bscale_u, stids_u, sweights_u, ready_u = g2_ring_args
            got = buf_copy_load(ptr_buf_tensor(ready_u, fx.Int32, num_records_bytes=1 << 30),
                (tid == fx.Int32(0)).select(g2_m, fx.Int32(1 << 28)), cache_modifier=_SC0_SC1_CACHE)
            pos = tile_row_base + (tid & fx.Int32(sort_block_m - 1)) * row_stride
            if const_expr(LOCAL_COUNTS):
                pos = slot_of(tid & fx.Int32(sort_block_m - 1))
            packed = ptr_buf_tensor(stids_u, fx.Int32)[pos]
            weight = ptr_buf_tensor(sweights_u, fx.Float32)[pos]
            ctx, w_ring = ring_g2_start(expert=expert, n_block=g2_n,
                unit_zero=(g2_m < fx.Int32(0)).select(g2_m, fx.Int32(0)), w=bq_u, sw=bscale_u, w_cm=2)
            # The wait's first compare (and so the wait for the first read) stays below the weight loads.
            rocdl.sched_barrier(0)
            if (tid == fx.Int32(0)) & (got != launch_epoch):
                comm_ops.spin_from_until_eq_i32(a_g2_ready + fx.Int64(g2_m) * fx.Int64(4), launch_epoch, got)
            if const_expr(stolen is not None):
                # Another XCD wrote the m-tile's GEMM1 output (its ready store released it past that XCD's L2):
                # this XCD's L2 may hold stale lines of it.
                if (tid == fx.Int32(0)) & (stolen != fx.Int32(0)):
                    comm_ops.fence_agent_acquire()
            fx.barrier()
            # As in GEMM1, a rank that receives many rows reads W2 through the cache.
            def run_full():
                if g2_cw != fx.Int32(0):
                    _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, 0)
                else:
                    _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, 2)

            if const_expr(half_rows):
                if rows <= fx.Int32(half_rows):
                    _g2_tail(g2_m, g2_n, ctx, w_ring, rows, packed, weight, 2, half=True)
                else:
                    run_full()
            else:
                run_full()

        # GEMM2 waits for the plan CTA's flag (its first unit drops the L1 after its ready wait).
        if tid == fx.Int32(0):
            comm_ops.spin_until_shifted_eq_i64(_disp_ptr(DispatchSlot.PLAN_NV), launch_epoch, shift=32)
        def _g2_slice(shard):
            # (first unit, units, claim word, claim base) of XCD ``shard``'s GEMM2 slice (see g2_base above).
            lo = ((shard * total_work) // fx.Int32(8)) & fx.Int32(-cut_tiles)
            hi = ((shard + fx.Int32(1)) * total_work) // fx.Int32(8) & fx.Int32(-cut_tiles)
            base = (lo * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES)
            head = a_work_head + fx.Int64(shard) * fx.Int64(64)
            claim_base = hi - lo
            if const_expr(G2_EARLY_K > 0):
                head = head + fx.Int64(12)
                claim_base = fx.Int32(0)
            return base, (hi * fx.Int32(g2_n_blocks)) // fx.Int32(N_TILES) - base, head, claim_base

        steal_word = lds_typed_ptr(fx.Int32(g2_scratch_off + 16), T.i32, align=4) if G2_STEAL else None

        def _steal():
            # Thread 0: claim the next GEMM2 unit of the first other XCD (in XCD order from this one) whose GEMM1
            # units are all claimed and whose GEMM2 slice has units left; (k << 16 | unit in its slice) for XCD
            # work_shard + k, or -1. The counter reads go out together; one fetch-add claims.
            cands = []
            for k in range_constexpr(1, 8):
                _base, units, head, claim_base = _g2_slice((work_shard + fx.Int32(k)) & fx.Int32(7))
                cands.append((units, head, claim_base,
                    fx.Int32(comm_ops.load_i32_global_agent(head)) - claim_base))
            res = fx.Int32(-1)
            for k in range_constexpr(1, 8):
                units, head, claim_base, seen = cands[k - 1]
                if (res < fx.Int32(0)) & (seen >= fx.Int32(0)) & (seen < units):
                    got = fx.Int32(comm_ops.atomic_add_agent(head, fx.Int32(1))) - claim_base
                    res = (got < units).select(fx.Int32(k << 16) | got, fx.Int32(-1))
            return res

        while g2_active:
            fx.barrier()
            if tid == fx.Int32(0):
                if g2_fetch != fx.Int32(0):
                    fx.ptr_store(fx.Int32(comm_ops.atomic_add_agent(g2_head, fx.Int32(1))) - g2_claim_base,
                        g2_scratch)
                # GEMM1 wrote the unit's m-tile through this XCD's L2 (a cut m-tile: the other XCD wrote it back
                # to memory): only the CU's L1 can be stale, and no load of this CU reaches the m-tile before its
                # ready epoch, so the L1 is dropped here, before the unit's loads.
                comm_ops.invalidate_l1()
                if const_expr(G2_STEAL):
                    stolen_unit = fx.Int32(-1)
                    if fx.ptr_load(g2_scratch) >= g2_units:
                        stolen_unit = _steal()
                    fx.ptr_store(stolen_unit, steal_word)
            fx.barrier()
            g2_local = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(g2_scratch).ir_value()))
            u_base, u_units, u_local, u_stolen = g2_base, g2_units, g2_local, None
            if const_expr(G2_STEAL):
                s_word = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.ptr_load(steal_word).ir_value()))
                u_stolen = (s_word >= fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                v_base, v_units, _head, _cb = _g2_slice((work_shard + (s_word >> fx.Int32(16))) & fx.Int32(7))
                u_base = (u_stolen != fx.Int32(0)).select(v_base, g2_base)
                u_units = (u_stolen != fx.Int32(0)).select(v_units, g2_units)
                u_local = (u_stolen != fx.Int32(0)).select(s_word & fx.Int32(0xFFFF), g2_local)
            if u_local < u_units:
                g2_u = u_base + u_local
                g2_cw = None
                g2_pos = g2_u
                if const_expr(N_MAJOR > 1):
                    if skew != fx.Int32(0):
                        g2_u = _n_major_unit(g2_pos, u_base, u_base + u_units, g2_n_blocks)
                if const_expr(en_order & 2):
                    g2_en, g2_grp = en_remap(g2_pos, u_base, u_base + u_units, g2_n_blocks)
                    if const_expr(N_MAJOR > 1):
                        # A rank with a hot expert keeps its n_major order.
                        g2_u = (skew != fx.Int32(0)).select(g2_u, g2_en)
                    else:
                        g2_u = g2_en
                    if const_expr(en_order & 4):
                        g2_cw = cached_w | (g2_grp >= fx.Int32(2)).select(fx.Int32(1), fx.Int32(0))
                g2_m = g2_u // fx.Int32(g2_n_blocks)
                _run_g2(g2_m, g2_u - g2_m * fx.Int32(g2_n_blocks), g2_cw, u_stolen)
            g2_active = u_local < u_units
            g2_fetch = fx.Int32(1)

        def reset_running_addr():
            a_running = _disp_ptr(DispatchSlot.RUNNING)
            if const_expr(tok_counters):
                # The combine's last WG zeroes this launch's half of the expert counters.
                a_running = a_running + fx.Int64(running_half) * fx.Int64(half_counts * 4)
            return a_running

        if const_expr(v41_shared):
            # The shared GEMM2 units, once the CTA's routed work is over (its last waves may still read LDS).
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            _sh_gemm2()

        # The launch epoch is the same on every rank; the high bit keeps it apart from the combine op's own flag
        # values in the shared xdb slots.
        fc_flag = fx.Int64(launch_epoch) + fx.Int64(1 << 40)
        fused_combine_tail(tid, g2_lane, g2_wave, _disp_ptr(DispatchSlot.FC_CNT), fc_flag,
            _disp_ptr(DispatchSlot.FC_XDB), _disp_ptr(DispatchSlot.FC_P2P_XDB), _disp_ptr(DispatchSlot.FC_INP),
            _disp_ptr(DispatchSlot.FC_OUT), _disp_ptr(DispatchSlot.FC_TRECV), addr_in_idx, i32_cur_tok,
            fx.Int32(launch_grid_x), fp8_rows, reset_running_addr(), tok_off, tok_reset,
            _disp_ptr(DispatchSlot.FC_XDB_OFF), retire=_retire, pc_args=pc_args)

    value_attrs = {
        "rocdl.waves_per_eu": waves_per_eu_hint,
        "rocdl.flat_work_group_size": f"{TOTAL_THREADS},{TOTAL_THREADS}",
        # No AGPRs: with them the registers split 128 / 128 and the ring K loops spill their VGPRs or copy
        # operands between the halves.
        "llvm.passthrough": [["amdgpu-agpr-alloc", "0"]],
    }
    if v41_shared and post_combine_norm:

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_sh_pc(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64,
            pc_gain: fx.Int64, pc_eps: fx.Float32, pc_res_in: fx.Int64, pc_res_out: fx.Int64,
            pc_out_fp8: fx.Int64, pc_out_scale: fx.Int64,
        ):
            stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank,
                (addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus, addr_sh_dn, addr_sh_dns),
                (pc_gain, pc_eps, pc_res_in, pc_res_out, pc_out_fp8, pc_out_scale))

        @flyc.jit
        def launch_sh_pc(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64,
            pc_gain: fx.Int64, pc_eps: fx.Float32, pc_res_in: fx.Int64, pc_res_out: fx.Int64,
            pc_out_fp8: fx.Int64, pc_out_scale: fx.Int64, stream: fx.Stream,
        ):
            kernel_sh_pc(
                out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus,
                addr_sh_dn, addr_sh_dns, pc_gain, pc_eps, pc_res_in, pc_res_out, pc_out_fp8, pc_out_scale,
                value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_sh_pc

    if v41_shared:

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_sh(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64,
        ):
            stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank,
                (addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus, addr_sh_dn, addr_sh_dns))

        @flyc.jit
        def launch_sh(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, addr_sh_x: fx.Int64, addr_sh_xs: fx.Int64, addr_sh_gu: fx.Int64,
            addr_sh_gus: fx.Int64, addr_sh_dn: fx.Int64, addr_sh_dns: fx.Int64, stream: fx.Stream,
        ):
            kernel_sh(
                out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, addr_sh_x, addr_sh_xs, addr_sh_gu, addr_sh_gus,
                addr_sh_dn, addr_sh_dns, value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_sh

    if post_combine_norm:

        @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
        def kernel_pc(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, pc_gain: fx.Int64, pc_eps: fx.Float32, pc_res_in: fx.Int64,
            pc_res_out: fx.Int64, pc_out_fp8: fx.Int64, pc_out_scale: fx.Int64,
        ):
            stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, None,
                (pc_gain, pc_eps, pc_res_in, pc_res_out, pc_out_fp8, pc_out_scale))

        @flyc.jit
        def launch_pc(
            out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor,
            out_scale: fx.Tensor, addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64,
            addr_in_idx: fx.Int64, addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64,
            i32_rank: fx.Int32, pc_gain: fx.Int64, pc_eps: fx.Float32, pc_res_in: fx.Int64,
            pc_res_out: fx.Int64, pc_out_fp8: fx.Int64, pc_out_scale: fx.Int64, stream: fx.Stream,
        ):
            kernel_pc(
                out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
                addr_in_wts, addr_parity, addr_expected, i32_rank, pc_gain, pc_eps, pc_res_in, pc_res_out,
                pc_out_fp8, pc_out_scale, value_attrs=value_attrs,
            ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

        return launch_pc

    @flyc.kernel(name=kernel_name, known_block_size=[TOTAL_THREADS, 1, 1])
    def kernel(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32,
    ):
        stage1_body(out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx,
            addr_in_wts, addr_parity, addr_expected, i32_rank, None)

    @flyc.jit
    def launch(
        out: fx.Tensor, x: fx.Tensor, w: fx.Tensor, scale_x: fx.Tensor, scale_w: fx.Tensor, out_scale: fx.Tensor,
        addr_disp: fx.Int64, i32_cur_tok: fx.Int32, addr_in_tok: fx.Int64, addr_in_idx: fx.Int64,
        addr_in_wts: fx.Int64, addr_parity: fx.Int64, addr_expected: fx.Int64, i32_rank: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            out, x, w, scale_x, scale_w, out_scale, addr_disp, i32_cur_tok, addr_in_tok, addr_in_idx, addr_in_wts,
            addr_parity, addr_expected, i32_rank, value_attrs=value_attrs,
        ).launch(grid=(launch_grid_x, 1, 1), block=(TOTAL_THREADS, 1, 1), stream=stream)

    return launch
# fmt: on


# Combine reducer CTAs of the single kernel.
_COMBINE_REDUCERS = 256
# Routed rows a rank receives (before tile padding) from which the streaming GEMM1 / GEMM2 bodies give way to
# cached-weight ones, whose experts then span enough m-tiles to reuse their weights. Measured: cached loads
# cost uniform routing at 384 tokens (2304 rows) and gain from 448 (2688).
_CACHED_W_MIN_ROWS = 2560


# Routed rows a rank receives from which its GEMM2 sends FP8 rows (1x32 E8M0 scales, the numerics of the main
# path) to the combine instead of BF16: 512 rows above uniform routing at 512 tokens.
def _fp8_rows_min_rows(topk: int) -> int:
    return 512 * (int(topk) + 1)


# Rows of a rank's largest expert from which the rank also takes both of the above: its rows sit in a few experts
# (skewed routing), far above the 64-row average of uniform routing at 512 tokens.
_HOT_EXPERT_MIN_ROWS = 256
# Bits of the plan word's low half that carry the two decisions above (num_valid < 2^29).
_PLAN_CACHED_W_BIT = 29
# n_major: bit of a CTA's own plan word that says the rank has a hot expert (_HOT_EXPERT_MIN_ROWS).
_PLAN_SKEW_BIT = 28
_PLAN_FP8_ROWS_BIT = 30
# The word the combine leaves in the rows of the bf16_head_tokens tokens (FusedStage1Knobs) once it summed them.
_ROW_POISON = -1
# Byte offset (from the payload / scale buffer base) that the token-row regions end below.
_TOKEN_REGION_END = (1 << 31) - (1 << 16)


def _kernel_knobs(config: MegaMoEConfig) -> dict:
    """compile_mega_moe_stage1's fused-kernel knobs of a config."""
    k1, k2 = config.fused_stage1, config.fused_stage2
    # fmt: off
    return dict(
        g2_early=(k2.early_k, k2.early_p if k2.early_k else 0), head_uniform=k1.head_uniform,
        g2_epi_lean=k1.g2_epi_lean, direct_done=k1.direct_done, tok_done=k1.tok_done, tok_counters=k1.tok_counters,
        bf16_head_tokens=k1.bf16_head_tokens, stream_w=k1.stream_w, n_major=k1.n_major,
        comb_fp8_flat=k2.comb_fp8_flat, local_counts=k1.local_counts, g1_pair=k1.g1_pair,
        g2_wide_fp8=k2.wide_fp8, n_major_halves=k1.n_major_halves, comb_hot_reducers=k2.comb_hot_reducers,
        **({"comb_flag_first": True} if k2.comb_flag_first else {}),
        **({"g2_spread": True} if k2.g2_spread else {}),
        **({"prod_cnt_first": True} if k1.prod_cnt_first else {}),
        **({"g1_pair_first": True} if k1.g1_pair_first else {}),
        **({"sh_slice_w": k1.sh_slice_w} if k1.sh_slice_w else {}),
        **({"g1_cache_follow": True} if k1.g1_cache_follow else {}),
        **({"epi_tight": k1.epi_tight} if k1.epi_tight else {}),
        # (Passed only when set: the other configs keep their kernels' cache keys.)
        **({"g2_steal": True} if k1.g2_steal else {}),
        **({"bf16_rows_always": True} if k1.bf16_rows_always else {}),
        **({"en_order": k1.en_order} if k1.en_order else {}),
    )
    # fmt: on


class SmallMRuntime:
    """Small-input single-kernel MegaMoE (MTPR <= 512; 1024 for the SMALL_M_LAYOUT_MAX_MTPR layouts) with one
    in-flight launch per instance.

    Owns its protocol state and combine output; the payload, GEMM1-output and combine-input
    storage may be passed in as shared arenas. Weights are bound by pointer so one instance
    serves every layer.
    """

    # Group-major dispatch layout of the fused kernel: fixed slots of 64 rows (the kernel's m-tile).
    GM_UNIT_SIZE = 64
    GM_COMPACT = False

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
        """group_major_capacity() of this runtime's dispatch, for a shared payload arena.

        The token-row regions (one row and its scales per source rank and token) live in the arena too, right
        past the fixed slots.
        """
        nvm, rows, row_bytes, scale_n_i32 = group_major_capacity(
            world_size=world_size,
            hidden_dim=model_dim,
            max_tok_per_rank=max_tok_per_rank,
            experts_per_rank=experts // world_size,
            topk=topk,
            data_type=_dispatch_dtype(a_dtype),
            unit_size=cls.GM_UNIT_SIZE,
            scale_dim=model_dim // 32,
            compact=cls.GM_COMPACT,
        )
        return nvm, rows + world_size * max_tok_per_rank, row_bytes, scale_n_i32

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
        """Whether every launch ends only once every peer's grid finished (its combine waits for every peer's flag).

        A tok_done bucket's combine takes each token once its own rows are counted, so a rank can leave, and start
        its next call's dispatch into its peers, while a peer still reads its payload: such a runtime cannot share
        payload storage with another route.
        """
        return not any(
            select_fused_config(
                bucket,
                max_tok_per_rank,
                world_size=world_size,
                experts_per_rank=experts // world_size,
                model_dim=model_dim,
                inter_dim=inter_dim,
                quant=fused_quant(a_dtype),
            ).fused_stage1.tok_done
            for bucket in FUSED_TOKEN_BUCKETS
            if bucket <= max_tok_per_rank
        )

    # fmt: off
    def __init__(self, *, rank: int, world_size: int, model_dim: int, inter_dim: int, experts: int, topk: int,
        quant: str, w1: torch.Tensor, w1_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor,
        max_tok_per_rank: int, swiglu_limit: float = 0.0, act: str = "silu", payload_arena=None,
        s1_output_arena=None, combine_input=None, bf16_wire: bool = False,
        device: int | None = None, situ_beta: float = 1.0, situ_linear_beta: float = 1.0,
        post_combine_rmsnorm: bool = False, post_combine_rms_zero_centered: bool = False,
        post_combine_add_residual: bool = False, post_combine_quant_fp8: bool = False,
        post_combine_buffers=None):
    # fmt: on
        """``bf16_wire``: every token bucket sends BF16 combine rows, whatever its tuned config says.

        ``payload_arena`` / ``s1_output_arena`` / ``combine_input``: storage shared by
        the routes of one MegaMoEV2 (see GroupMajorPayloadArena, stage1_output_buffers and
        FlyDSLDispatchCombineIntraNodeOp); None allocates."""
        self.post_combine_rmsnorm = bool(post_combine_rmsnorm)
        self.post_combine_rms_zero_centered = bool(post_combine_rms_zero_centered)
        self.post_combine_add_residual = bool(post_combine_add_residual)
        self.post_combine_quant_fp8 = bool(post_combine_quant_fp8)
        if not self.post_combine_rmsnorm and (
            self.post_combine_rms_zero_centered
            or self.post_combine_add_residual
            or self.post_combine_quant_fp8
        ):
            raise ValueError(
                "post_combine_rms_zero_centered, post_combine_add_residual and post_combine_quant_fp8 "
                "require post_combine_rmsnorm=True"
            )
        if self.post_combine_rmsnorm and model_dim % 512 != 0:
            raise ValueError(f"post_combine_rmsnorm requires model_dim divisible by 512, got {model_dim}")
        if quant not in FUSED_QUANTS:
            raise ValueError(f"SmallMRuntime supports quant in {FUSED_QUANTS}")
        if experts % world_size != 0:
            raise ValueError(f"experts={experts} must be divisible by world_size={world_size}")
        if max_tok_per_rank <= 0 or max_tok_per_rank & (max_tok_per_rank - 1):
            raise ValueError(f"max_tok_per_rank={max_tok_per_rank} must be a power of two")
        max_mtpr = small_m_max_mtpr(int(world_size), int(experts) // int(world_size), int(model_dim), int(inter_dim))
        if max_tok_per_rank > max_mtpr:
            raise ValueError(f"max_tok_per_rank={max_tok_per_rank} > {max_mtpr}")
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.model_dim = int(model_dim)
        self.inter_dim = int(inter_dim)
        self.experts = int(experts)
        self.epr = int(experts // world_size)
        self.topk = int(topk)
        self.mtpr = int(max_tok_per_rank)
        self.swiglu_limit = float(swiglu_limit)
        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        self.act = act
        # SiTUv2's compile-time constants (act "situv2" only).
        self._situ_kw = (
            {"situ_beta": float(situ_beta), "situ_linear_beta": float(situ_linear_beta)} if act == "situv2" else {}
        )
        self._a_dtype = "fp4" if quant == "a4w4" else "fp8"
        self.dev = torch.device("cuda", rank if device is None else device)
        # Built directly, the runtime checks the layout MegaMoEV2 gates it to (the kernel splits its
        # work over 8 XCDs and bakes in the FUSED_LAYOUTS shapes), instead of failing at compile.
        if not (
            fused_layout_supported(
                arch=get_gfx_runtime(), world_size=self.world_size, model_dim=self.model_dim,
                inter_dim=self.inter_dim, experts=self.experts, topk=self.topk, quant=quant,
                swiglu_limit=self.swiglu_limit, act=self.act,
            )
            and small_m_cu_supported(torch.cuda.get_device_properties(self.dev).multi_processor_count)
        ):
            raise ValueError("SmallMRuntime supports the fused layouts on 8-XCD gfx950 only")
        # The config of every token bucket. The ranks of a launch may pick different buckets, so the knobs that
        # change what ranks or launches exchange are the same for every bucket (one protocol per runtime).
        self._configs = {
            bucket: select_fused_config(
                bucket, self.mtpr, world_size=self.world_size, experts_per_rank=self.epr,
                model_dim=self.model_dim, inter_dim=self.inter_dim, quant=quant,
            )
            for bucket in FUSED_TOKEN_BUCKETS
            if bucket <= self.mtpr
        }
        if bf16_wire:
            self._configs = {
                bucket: replace(config, fused_stage1=replace(config.fused_stage1, bf16_rows_always=True))
                for bucket, config in self._configs.items()
            }
        protocols = {
            (bool(k.direct_done), k.tok_counters, k.bf16_head_tokens, k.local_counts)
            for k in (config.fused_stage1 for config in self._configs.values())
        }
        assert len(protocols) == 1, f"buckets disagree on the launch protocol: {protocols}"
        # A tok_done reducer waits for valid routes x its own GEMM2 n-blocks on a token's counter, which the
        # senders' GEMM2 scatter waves count up one per n-block: every tok_done bucket splits model_dim alike.
        tok_done_block_n = {config.stage2.block_n for config in self._configs.values() if config.fused_stage1.tok_done}
        assert len(tok_done_block_n) <= 1, f"tok_done buckets disagree on the GEMM2 block_n: {tok_done_block_n}"
        self._protocol = self._configs[1].fused_stage1
        # shared_in (V4.1-Flash main-model layouts only): the kernel variants that compute the shared expert too.
        self._v41_shared = self.swiglu_limit > 0 and v41_shared_in_layout(
            self.world_size, self.epr, self.model_dim, self.inter_dim
        )
        # The SH_SYNC area holds one GEMM1 count and ready word per 32-row m-tile of SMALL_M_MAX_MTPR rows.
        assert not self._v41_shared or self.mtpr <= SMALL_M_MAX_MTPR, "shared_in: SH_SYNC sized for SMALL_M_MAX_MTPR"
        # The combine reducers run at the end of the kernel on a fully resident grid, so they are not bounded by
        # one XCD's residency.
        self._reducers = _COMBINE_REDUCERS
        self.max_recv = self.world_size * self.mtpr
        self._s1_scale_dim = self.model_dim // 32
        # A 0-row rank passes this 1-row stand-in (invalid expert ids): the kernel reads row 0 of its inputs
        # before checking the token count.
        self._idle_inputs = (
            torch.zeros((1, self.model_dim), dtype=torch.bfloat16, device=self.dev),
            torch.zeros((1, self.topk), dtype=torch.float32, device=self.dev),
            torch.full((1, self.topk), self.experts, dtype=torch.int32, device=self.dev),
        )
        # fmt: off
        self.comb_cfg = FlyDSLDispatchCombineConfig(rank=self.rank, world_size=self.world_size,
            hidden_dim=self.model_dim, max_num_inp_token_per_rank=self.mtpr, num_experts_per_rank=self.epr,
            num_experts_per_token=self.topk, combine_dtype=torch.bfloat16,
            dispatch_dtype=_dispatch_dtype(self._a_dtype), scale_dim=self._s1_scale_dim, scale_type_size=1,
            enable_std_moe=False, enable_group_major=True, gm_unit_size=self.GM_UNIT_SIZE,
            gm_scheme="fixedslot", gm_compact=self.GM_COMPACT, max_total_recv_tokens=self.world_size,
            device=self.dev.index)
        # fmt: on
        if payload_arena is None:
            # The token-row regions live past the fixed slots of the payload arena (payload_capacity).
            payload_arena = GroupMajorPayloadArena([
                self.payload_capacity(world_size=self.world_size, model_dim=self.model_dim,
                    inter_dim=self.inter_dim, experts=self.experts, topk=self.topk, max_tok_per_rank=self.mtpr,
                    a_dtype=self._a_dtype)
            ])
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
        self.w2 = w2
        self.w2_scale = w2_scale
        self._post_combine_fp8 = None
        self._post_combine_scale = None
        if self.post_combine_quant_fp8:
            if post_combine_buffers is None:
                self._post_combine_fp8 = torch.empty(
                    (self.mtpr, self.model_dim), dtype=torch.float8_e4m3fn, device=self.dev
                )
                self._post_combine_scale = torch.empty(
                    (self.mtpr, self.model_dim // 32), dtype=torch.uint8, device=self.dev
                )
            else:
                self._post_combine_fp8, self._post_combine_scale = post_combine_buffers
        self._build(w1, w1_scale)

    def _build(self, w1, w1_scale):
        self.sort_block_m = 64
        self._s1_w1 = w1.contiguous().view(torch.uint8)
        self._s1_w1_scale = w1_scale.contiguous().view(torch.uint8)
        op = self.comb_op._gm
        assert op is not None, "combine op was built without enable_group_major"
        self._s1_op = op
        # One GEMM2 count and ready word an m-tile. The 32-row m-tiles of the small buckets (at most one per 32
        # routed rows and one more per expert) fit them too.
        metadata_blocks = (op.num_valid_max + self.sort_block_m - 1) // self.sort_block_m
        assert ceildiv(self.world_size * self.mtpr * self.topk, 32) + self.epr <= metadata_blocks
        self._s1_nvm = op.num_valid_max
        self._s1_cap = op.ll_cap
        self._s1_epoch_parity = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self._s1_epoch_expected = torch.zeros(2, dtype=torch.int32, device=self.dev)
        self._s1_num_cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self._allocate_dispatch_workspace(op, metadata_blocks)

        v = op._ll_views()
        # The kernel reads the FP4 rows as bytes.
        self._s1_rx = v["rx_em"].view(torch.uint8) if self._a_dtype == "fp4" else v["rx_em"]
        self._s1_scale_i32 = v["scale_em_i32"]
        # Dispatch sends one row per (source rank, token) and destination to the token-row regions past the fixed
        # slots of the payload arena (payload_capacity); GEMM1 reads them through u32 buffer offsets from the
        # payload / scale bases, the same on every rank.
        arena = op.payload_arena
        token_rows = self.world_size * self.mtpr
        rows_off = op.rx_em.numel() * op.rx_em.element_size()
        scales_off = op.scale_em.numel() * op.scale_em.element_size()
        rows_end = rows_off + token_rows * op.row_bytes
        scales_end = scales_off + token_rows * op.scale_n_i32 * 4
        assert arena is not None and rows_end <= arena.rx_bytes and scales_end <= arena.scale_i32 * 4
        assert rows_off % 16 == 0 and scales_off % 16 == 0
        assert max(rows_end, scales_end) <= _TOKEN_REGION_END, "token rows past the u32 buffer offsets"
        self._s1_token_offsets = (rows_off, scales_off)

        self._s1_out, self._s1_osd = stage1_output_buffers(
            self._s1_nvm, self.inter_dim, self.dev, arena=self._s1_output_arena
        )
        self._s1_disp_by_w2 = {}
        self._build_disp_table()
        # The launcher of every config, so a forward skips compile_mega_moe_stage1's cache lookup.
        self._launchers = {}
        for config in self._configs.values():
            self._launcher(config)

    def _allocate_dispatch_workspace(self, op, metadata_blocks):
        def zeros(n, dtype=torch.int32):
            return torch.zeros(n, dtype=dtype, device=self.dev)

        workspace = {
            "launch_epoch": zeros(11),
            "work_head": zeros(8 * 16),
            "group_done": zeros(1),
            "g2_cnt": zeros(metadata_blocks),
            "g2_ready": zeros(metadata_blocks),
            "plan_nv": zeros(1, torch.int64),
            "send_cnt": zeros(self.experts + 1),
        }
        workspace["count_done"] = _zeroed_sym((2 * self.world_size,), torch.int32)
        if self._v41_shared:
            # shared_in (rank-local): the sync words and the shared expert's activation (m-tiles of up to 64 rows).
            sh_rows = ceildiv(self.mtpr, 64) * 64
            workspace["sh_sync"] = zeros(_SH_SYNC_WORDS)
            workspace["sh_act"] = zeros(sh_rows * self.inter_dim, torch.uint8)
            workspace["sh_act_scale"] = zeros(sh_rows * self.inter_dim // 32, torch.uint8)
        if self._protocol.tok_counters:
            # Two parity halves of per-token GEMM2 completion counts, reached through each peer's FC_INP.
            workspace["tok_done"] = _zeroed_sym((2 * self.mtpr,), torch.int32)
            # Two launch-parity halves of the per-expert receive counters (compile_mega_moe_stage1), in place of
            # the combine op's single one; allocated after tok_done, so its distance from FC_INP is unchanged.
            counters = self.epr * (self.world_size if self._protocol.local_counts else 1)
            workspace["running"] = _zeroed_sym((2 * counters,), torch.int32)
            # The routes' srcmap and weight slots, in the same two halves (fz_epr * fz_cap apart).
            # Half 1 starts epr * ll_cap past half 0; the non-compact slot layout (num_valid_max >= epr * ll_cap)
            # keeps it clear of half 0.
            assert op.num_valid_max >= self.epr * op.ll_cap, "double-buffered slots need the non-compact layout"
            meta_rows = op.num_valid_max + self.epr * op.ll_cap
            workspace["srcmap"] = _zeroed_sym((meta_rows,), torch.int32)
            workspace["wts"] = _zeroed_sym((meta_rows,), torch.float32)
        ms.shmem_barrier_all()
        workspace["p2p_count_done"] = op._p2p_table(workspace["count_done"])
        if self._protocol.tok_counters:
            workspace["p2p_running"] = op._p2p_table(workspace["running"])
            workspace["p2p_srcmap"] = op._p2p_table(workspace["srcmap"])
            workspace["p2p_wts"] = op._p2p_table(workspace["wts"])
        self._s1_dispatch_workspace = workspace

    def _build_disp_table(self):
        op = self._s1_op
        comb_op = self.comb_op
        workspace = self._s1_dispatch_workspace
        table = [0] * DISPATCH_TABLE_SIZE
        for slot in (
            "launch_epoch", "work_head", "group_done", "count_done", "p2p_count_done", "g2_cnt", "g2_ready",
            "plan_nv", "send_cnt",
        ):
            table[DispatchSlot[slot.upper()]] = workspace[slot].data_ptr()
        table[DispatchSlot.P2P_TOKEN] = op.p2p_rx_em.data_ptr()
        table[DispatchSlot.P2P_SCALE] = op.p2p_scale_em.data_ptr()
        table[DispatchSlot.P2P_WEIGHT] = op.p2p_wts_em.data_ptr()
        table[DispatchSlot.P2P_SRCMAP] = op.p2p_srcmap_em.data_ptr()
        table[DispatchSlot.RUNNING] = op.running.data_ptr()
        table[DispatchSlot.P2P_RUNNING] = op.p2p_running.data_ptr()
        if self._protocol.tok_counters:
            table[DispatchSlot.RUNNING] = workspace["running"].data_ptr()
            table[DispatchSlot.P2P_RUNNING] = workspace["p2p_running"].data_ptr()
            table[DispatchSlot.P2P_SRCMAP] = workspace["p2p_srcmap"].data_ptr()
            table[DispatchSlot.P2P_WEIGHT] = workspace["p2p_wts"].data_ptr()
        table[DispatchSlot.G2_AQ] = self._s1_out.data_ptr()
        table[DispatchSlot.G2_ASCALE] = self._s1_osd.data_ptr()
        table[DispatchSlot.G2_BQ] = self.w2.data_ptr()
        table[DispatchSlot.G2_BSCALE] = self.w2_scale.data_ptr()
        table[DispatchSlot.G2_STIDS] = op.srcmap_em.data_ptr()
        table[DispatchSlot.G2_SWEIGHTS] = op.wts_em.data_ptr()
        if self._protocol.tok_counters:
            table[DispatchSlot.G2_STIDS] = workspace["srcmap"].data_ptr()
            table[DispatchSlot.G2_SWEIGHTS] = workspace["wts"].data_ptr()
        table[DispatchSlot.G2_P2P_COMB_INP] = comb_op._p2p_comb_inp.data_ptr()
        table[DispatchSlot.FC_CNT] = comb_op.comb_bar.data_ptr()
        table[DispatchSlot.FC_XDB] = comb_op.shmem_xdev_bar_mem.data_ptr()
        table[DispatchSlot.FC_P2P_XDB] = comb_op._p2p_xdb_mem.data_ptr()
        table[DispatchSlot.FC_XDB_OFF] = self.rank * 8
        table[DispatchSlot.FC_INP] = comb_op.shmem_comb_inp_tok.data_ptr()
        table[DispatchSlot.FC_OUT] = comb_op.shmem_comb_out_tok.data_ptr()
        table[DispatchSlot.FC_TRECV] = comb_op.total_recv.data_ptr()
        if self._protocol.tok_counters:
            # tok_done reaches a peer's counters through the peer's FC_INP base, so the symmetric heap must keep
            # the two buffers at the same distance on every peer.
            tok_off = workspace["tok_done"].data_ptr() - comb_op.shmem_comb_inp_tok.data_ptr()
            for pe in range(self.world_size):
                peer_tok = ms.shmem_ptr_p2p(workspace["tok_done"].data_ptr(), self.rank, pe)
                peer_inp = ms.shmem_ptr_p2p(comb_op.shmem_comb_inp_tok.data_ptr(), self.rank, pe)
                assert peer_tok - peer_inp == tok_off, "tok_done is not heap-symmetric"
            table[DispatchSlot.TOK_DONE_OFF] = tok_off
        table[DispatchSlot.TOKEN_ROWS], table[DispatchSlot.TOKEN_SCALES] = self._s1_token_offsets
        if self._v41_shared:
            for slot in ("sh_sync", "sh_act", "sh_act_scale"):
                table[DispatchSlot[slot.upper()]] = workspace[slot].data_ptr()
        self._s1_disp_template = table
        self._s1_disp = torch.tensor(table, dtype=torch.int64, device=self.dev)
        self._s1_disp_by_w2[(self.w2.data_ptr(), self.w2_scale.data_ptr())] = self._s1_disp

    def w2_dispatch_table(self, w2, w2_scale):
        """The dispatch table for these W2 weights, built on first (eager) use; binds nothing."""
        key = (w2.data_ptr(), w2_scale.data_ptr())
        disp = self._s1_disp_by_w2.get(key)
        if disp is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("fused dispatch table for these W2 weights was not built before graph capture")
            table = list(self._s1_disp_template)
            table[DispatchSlot.G2_BQ] = key[0]
            table[DispatchSlot.G2_BSCALE] = key[1]
            disp = torch.tensor(table, dtype=torch.int64, device=self.dev)
            self._s1_disp_by_w2[key] = disp
        return disp

    def bind_weights(self, w1, w1_scale, w2, w2_scale) -> None:
        """Bind layer weights.

        W1 pointers are launch arguments; W2 pointers live in the dispatch table,
        so each distinct W2 gets its own table, built on first (eager) use and
        reused afterwards, including inside captured graphs. A refused binding
        leaves the previous one in place.
        """
        check_bindable((w1, w1_scale, w2, w2_scale), self._weight_spec)
        w1_bytes, w1_scale_bytes = w1.view(torch.uint8), w1_scale.view(torch.uint8)
        disp = self.w2_dispatch_table(w2, w2_scale)
        self._s1_w1 = w1_bytes
        self._s1_w1_scale = w1_scale_bytes
        self.w2 = w2
        self.w2_scale = w2_scale
        self._s1_disp = disp

    def launch_config(self, run_tokens: int) -> MegaMoEConfig:
        """Config of a call with ``run_tokens`` rows on this rank; an idle rank takes the 1-token bucket's."""
        return self._configs[nearest_token_bucket(max(run_tokens, 1), FUSED_TOKEN_BUCKETS)]

    def _select_config(self, tokens: int) -> MegaMoEConfig:
        config = self.launch_config(tokens)
        self._active_config = config
        return config

    def _launcher(self, config: MegaMoEConfig, v41_shared: int = 0, v41_shared_tile: tuple = ()):
        """compile_mega_moe_stage1's launch handle for a config (and shared_in K split and tile), cached per
        runtime."""
        key = (config, v41_shared, tuple(v41_shared_tile) if v41_shared else ())
        launch = self._launchers.get(key)
        if launch is not None:
            return launch
        stage1, stage2 = config.stage1, config.stage2
        assert config.p2p_quant == "none" and stage2.block_m == stage1.sort_block_m
        fused = (stage2.block_n, stage2.block_k, int(self.max_recv),
            config.fused_stage2.comb_reducers or self._reducers)
        # fmt: off
        launch = compile_mega_moe_stage1.lazy(
            model_dim=self.model_dim, inter_dim=self.inter_dim,
            experts_per_rank=self.epr, fuse_npes=self.world_size, fuse_topk=self.topk,
            fuse_cap=self._s1_cap, fuse_mtpr=self.mtpr, fuse_scale_dim=self._s1_scale_dim,
            fused=fused, num_cu=self._s1_num_cu, sort_block_m=stage1.sort_block_m, tile_n=stage1.tile_n,
            num_waves=stage1.num_waves, grid_mult=min(stage1.grid_mult, 2),
            num_dispatch_cu=min(stage1.num_dispatch_cu,
                (v41_shared and config.fused_stage1.shared_dispatch_cu) or stage1.num_dispatch_cu),
            waves_per_eu_hint=stage1.waves_per_eu_hint, b_nt=stage1.b_nt, swiglu_limit=self.swiglu_limit,
            a_dtype=self._a_dtype, act=self.act, **self._situ_kw, **_kernel_knobs(config),
            **({"v41_shared": v41_shared, "v41_shared_tile": tuple(v41_shared_tile),
                "sh_prod_xcd": self._shared_prod_xcd(config)} if v41_shared else {}),
            **({"post_combine_norm": True,
                "post_combine_zero_centered": self.post_combine_rms_zero_centered,
                "post_combine_add_residual": self.post_combine_add_residual,
                "post_combine_quant_fp8": self.post_combine_quant_fp8} if self.post_combine_rmsnorm else {}))
        # fmt: on
        self._launchers[key] = launch
        return launch

    def _shared_prod_xcd(self, config: MegaMoEConfig) -> bool:
        """Whether the shared_in kernel's producers fill whole XCDs (shared_dispatch_xcd, when its producer count is
        a number of XCDs' CUs)."""
        k1, per_xcd = config.fused_stage1, self._s1_num_cu // 8
        producers = min(config.stage1.num_dispatch_cu, k1.shared_dispatch_cu or config.stage1.num_dispatch_cu)
        return bool(k1.shared_dispatch_xcd and k1.shared_dispatch_cu and min(config.stage1.grid_mult, 2) == 2
            and self._s1_num_cu % 8 == 0 and producers % per_xcd == 0 and 0 < producers // per_xcd < 8)

    @staticmethod
    def _shared_tile(config: MegaMoEConfig, rows: int) -> tuple:
        """The shared expert's tile of a ``rows``-row call: the config's shared_tile from a tile's rows."""
        tile = config.fused_stage1.shared_tile
        return tuple(tile) if tile and rows >= tile[0] else v41_shared_tile(rows)

    def _launch(self, config: MegaMoEConfig, run_tokens, x_bf16, topk_ids, wts, stream, *, preload=False,
        shared=None, v41_shared=0, v41_shared_tile=(), pc_args=()):
        # preload: compile and load without dispatching (AOT bundles). shared / v41_shared / v41_shared_tile:
        # shared_in's tensors (None: placeholders, preload only), the kernel's GEMM1 K split and tile.
        sh_args = ()
        if v41_shared:
            if shared is None:
                sh_args = (fx.Int64(0),) * 6
            else:
                sh_args = tuple(fx.Int64(t.data_ptr()) for t in (shared.x_fp8, shared.x_scale, shared.gate_up,
                    shared.gate_up_scale, shared.down, shared.down_scale))
        if self.post_combine_rmsnorm and not pc_args:
            pc_args = (fx.Int64(0), fx.Float32(1e-6), fx.Int64(0), fx.Int64(0), fx.Int64(0), fx.Int64(0))
        # fmt: off
        (_preload_compiled if preload else _run_compiled)(
            self._launcher(config, v41_shared, v41_shared_tile), self._s1_out, self._s1_rx, self._s1_w1,
            self._s1_scale_i32, self._s1_w1_scale, self._s1_osd, fx.Int64(self._s1_disp.data_ptr()), fx.Int32(run_tokens),
            fx.Int64(x_bf16.data_ptr()), fx.Int64(topk_ids.data_ptr()), fx.Int64(wts.data_ptr()),
            fx.Int64(self._s1_epoch_parity.data_ptr()), fx.Int64(self._s1_epoch_expected.data_ptr()),
            fx.Int32(self.rank), *sh_args, *pc_args, stream)
        # fmt: on

    def preload_aot_bundle(self):
        """Load the kernel of every token bucket this runtime selects, without GPU dispatch (with shared_in: also
        the shared_in variants the buckets can take)."""
        stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        x_bf16, wts, topk_ids = self._idle_inputs
        seen = set()
        for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= self.mtpr):
            config = self._select_config(bucket)
            key = (config.stage1, config.stage2, config.fused_stage1, config.fused_stage2)
            variants = [(0, ())]
            if self._v41_shared and not config.fused_stage1.tok_done:
                # Buckets that share a config may still take different shared_in tiles (by their rows).
                shared = v41_shared_variants(bucket, self.mtpr, self.model_dim, self.inter_dim)
                variants += shared
                tile = tuple(config.fused_stage1.shared_tile)
                if tile:
                    variants += [(split, tile) for split in sorted({split for split, _ in shared})]
            for v41_shared, tile in variants:
                if (key, v41_shared, tile) in seen:
                    continue
                seen.add((key, v41_shared, tile))
                self._launch(config, 1, x_bf16, topk_ids, wts, stream, preload=True, v41_shared=v41_shared,
                    v41_shared_tile=tile)

    def shared_in_ready(self, tokens: int, shared) -> int:
        """The GEMM1 K split (a SHARED_KSPLITS one) with which this runtime's kernel computes ``shared`` (a
        weights.SharedExpertInput) for a ``tokens``-row call, bit for bit ``routed + shared.dense()``; 0 when it
        does not: not a V4.1-Flash main-model layout, the call's bucket takes tok_done, the tensors do not fit, or
        the dense tuned table runs a split the tiles do not reproduce at that row count
        (v41_shared_expert.dense_gate_up_ksplit). AITER_MEGA_SHARED_IN is MegaMoEV2's switch, not read here."""
        if not (self._v41_shared and 0 < tokens <= self.mtpr):
            return 0
        config = self._configs[nearest_token_bucket(tokens, FUSED_TOKEN_BUCKETS)]
        if config.fused_stage1.tok_done or not shared.fits(tokens, self.model_dim, self.inter_dim, self.dev):
            return 0
        return dense_gate_up_ksplit(tokens, self.model_dim, self.inter_dim)

    def forward(self, x_bf16, wts, topk_ids, *, stream=None, slice_output=True, shared_in=None,
        post_combine_norm=None, post_combine_rms_weight=None, post_combine_rms_eps=1e-6, residual=None,
        residual_out=None, out_fp8=None, out_scale=None):
        """``shared_in``: a weights.SharedExpertInput this call computes in its kernel (``shared_in_ready`` must
        hold); the output is then ``routed + shared`` (the combine buffer, as without it)."""
        run_tokens = check_forward_inputs(
            x_bf16, wts, topk_ids, max_rows=self.mtpr, model_dim=self.model_dim, topk=self.topk, device=self.dev
        )
        out_buf = self.comb_op.combine_output(self.mtpr)
        if post_combine_norm is not None:
            weight_t, eps_val, res_t, res_out_t, out_fp8_use, out_scale_use = post_combine_norm
            norm = check_post_combine_norm_inputs(
                enabled=self.post_combine_rmsnorm,
                add_residual=self.post_combine_add_residual,
                quant_fp8=self.post_combine_quant_fp8,
                weight=weight_t,
                eps=eps_val,
                residual=res_t,
                residual_out=res_out_t,
                out_fp8=out_fp8_use,
                out_scale=out_scale_use,
                run_tokens=run_tokens,
                capacity=self.mtpr,
                model_dim=self.model_dim,
                device=self.dev,
                slice_output=slice_output,
                inp=x_bf16,
                out_bf16=out_buf[:run_tokens],
            )
        else:
            out_fp8_use = out_fp8
            out_scale_use = out_scale
            if self.post_combine_quant_fp8 and out_fp8_use is None and out_scale_use is None:
                out_fp8_use = self._post_combine_fp8[:run_tokens] if slice_output else self._post_combine_fp8
                out_scale_use = self._post_combine_scale[:run_tokens] if slice_output else self._post_combine_scale
            norm = check_post_combine_norm_inputs(
                enabled=self.post_combine_rmsnorm,
                add_residual=self.post_combine_add_residual,
                quant_fp8=self.post_combine_quant_fp8,
                weight=post_combine_rms_weight,
                eps=post_combine_rms_eps,
                residual=residual,
                residual_out=residual_out,
                out_fp8=out_fp8_use,
                out_scale=out_scale_use,
                run_tokens=run_tokens,
                capacity=self.mtpr,
                model_dim=self.model_dim,
                device=self.dev,
                slice_output=slice_output,
                inp=x_bf16,
                out_bf16=out_buf[:run_tokens],
            )
        pc_args = ()
        if norm is not None:
            weight_t, eps_val, res_t, res_out_t, fp8_t, scale_t = norm
            pc_args = (
                fx.Int64(weight_t.data_ptr()),
                fx.Float32(eps_val),
                fx.Int64(res_t.data_ptr() if (res_t is not None and run_tokens) else 0),
                fx.Int64(res_out_t.data_ptr() if (res_out_t is not None and run_tokens) else 0),
                fx.Int64(fp8_t.data_ptr() if (fp8_t is not None and run_tokens) else 0),
                fx.Int64(scale_t.data_ptr() if (scale_t is not None and run_tokens) else 0),
            )
        v41_shared = 0
        if shared_in is not None:
            v41_shared = self.shared_in_ready(run_tokens, shared_in)
            if not v41_shared:
                raise ValueError("shared_in: this call cannot compute the shared expert (see shared_in_ready)")
        if run_tokens == 0:
            x_bf16, wts, topk_ids = self._idle_inputs
        if stream is None:
            stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
        elif hasattr(stream, "cuda_stream"):
            stream = fx.Stream(stream.cuda_stream)
        # Weights may have been reassigned since the last call (see MegaMoEV2's weight attributes).
        self._s1_disp = self.w2_dispatch_table(self.w2, self.w2_scale)
        # Ranks may use different token buckets in one call; an idle rank uses the 1-token bucket.
        config = self._select_config(max(run_tokens, 1))
        self._launch(config, run_tokens, x_bf16, topk_ids, wts, stream, shared=shared_in, v41_shared=v41_shared,
            v41_shared_tile=self._shared_tile(config, run_tokens) if v41_shared else (), pc_args=pc_args)
        out_tok = out_buf[:run_tokens] if slice_output else out_buf
        if self.post_combine_quant_fp8:
            return out_tok, out_fp8_use, out_scale_use
        return out_tok

    __call__ = forward
