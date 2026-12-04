# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""gfx950 page-size-1 persistent MLA decode stage-1 kernel (Split-N 8-Wave Ping-Pong):
8 waves (2 waves/SIMD) split into two 4-wave groups (even vs odd 64-key tiles),
overlapping MFMA (s_setprio 1) of one group with softmax (s_setprio 0) of the
other group. KV refills run behind QK MFMAs. Supports M <= 32
(1 WG/CU, <= 160 KB LDS, <= 256 regs/wave)."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .. import buffer_ops
from ..buffer_ops import _ptr8_to_v4i32
from ..tensor_shim import buf_load_scalar, ptr_buf_tensor, ptr_rsrc
from .mla_pagesize1_fp8_fp8_b2 import (
    _anchor,
    _asm,
    _barrier,
    _bf16_pair_amax_bits,
    _p_swizzle_chunk,
    _pin,
    _reduce4_max,
    _reduce4_sum,
    _scalar_fma,
    _wait_vmcnt,
    _wait_vmcnt_and_barrier,
)

WAVE_SIZE = 64
GROUP_WAVES = 4
NUM_GROUPS = 2
NUM_WAVES = GROUP_WAVES * NUM_GROUPS  # 8
BLOCK_THREADS = NUM_WAVES * WAVE_SIZE  # 512
MAX_ROWS = 32

QK_NOPE_HEAD_DIM = 512
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
V_HEAD_DIM = QK_NOPE_HEAD_DIM
QK_K_STEPS_128 = 5  # 4 x 128 latent + 1 x 64 RoPE
PV_LOCAL_DC = (V_HEAD_DIM // 32) // GROUP_WAVES  # 4 chunks of 32 dims per wave

PV_PREFETCH = 1
QK_PREFETCH = 1

KV_TILE_TOKENS = 64
KV_COLS = QK_HEAD_DIM // 16
TOKEN_GROUP = 16
COLUMN_GROUP = 4
BLOCK_BYTES = TOKEN_GROUP * COLUMN_GROUP * 16  # 1024
COLUMN_GROUPS = KV_COLS // COLUMN_GROUP  # 9
TOKEN_GROUP_BYTES = COLUMN_GROUPS * BLOCK_BYTES  # 9216
KV_TILE_BYTES = (KV_TILE_TOKENS // TOKEN_GROUP) * TOKEN_GROUP_BYTES  # 36864
COLS_PER_WAVE = COLUMN_GROUPS  # 9 DMAs per wave per tile

KV_SLOTS_PER_GROUP = 2
KV_TOTAL_SLOTS = NUM_GROUPS * KV_SLOTS_PER_GROUP  # 4 -> 147456 B
INDEX_SLOT_BYTES = KV_TILE_TOKENS * 4  # 256
# Page indices run 3 group tiles ahead: tile g+1 is gathered, tile g+2 touched
# into L2, tile g+3 loading.
IDX_SLOTS_PER_GROUP = 4
INDEX_TOTAL_BYTES = NUM_GROUPS * IDX_SLOTS_PER_GROUP * INDEX_SLOT_BYTES  # 2048
# L2 prefetch: each wave touches the 128 B lines of its 16 rows of tile g+2 with
# buffer_load_dword ... lds into a scratch area, one group step before the DMA,
# so the DMA hits L2 instead of MALL/HBM. Off by default (PP8_L2_TOUCH=1 turns it
# on): it measured 10-25% slower, as the extra 64-address gathers cost more than
# the latency they hide.
L2_TOUCH = int(__import__("os").environ.get("PP8_L2_TOUCH", "0"))
TOUCH_SCRATCH_BYTES = 256
# Masked/out-of-range KV gathers use this voffset: the bounds check covers
# voffset + instruction offset (column offsets up to 512 B), so -1 would wrap
# into range; -1024 stays out of range for any pool below 0xFFFFFC00 bytes.
KV_OOB_VOFF = -1024
# Fast path: drip the KV gathers of the next tile one by one through the softmax
# (5 points per 16-row tile) instead of bursts of 4 + 5: back-to-back
# buffer_load ... lds stall issue (~45 cycles each). Off by default (PP8_DRIP=1):
# the stall per DMA did not drop, as the 4 waves of a group still queue together.
DRIP = int(__import__("os").environ.get("PP8_DRIP", "0"))


def _drip_plan(n_cols, n_pts):
    """Column groups to issue at each of n_pts points, spread evenly."""
    plan = [[] for _ in range(n_pts)]
    for j in range(n_cols):
        plan[j * n_pts // n_cols].append(j)
    return plan


LDS_CAPACITY = 160 * 1024  # 163840
STAGE_COLUMNS = 64
STAGE_BYTES_PER_WAVE = 32 * (STAGE_COLUMNS * 4 + 16)  # 8704
# Group 1 dumps 4 v16f32 accumulators (64 floats/lane x 64 lanes = 16384 B) per wave
# directly into LDS slots 0..1 (73728 B) in the epilogue for exact merge by Group 0.
MERGE_BYTES_PER_WAVE = PV_LOCAL_DC * 16 * WAVE_SIZE * 4  # 16384
assert GROUP_WAVES * MERGE_BYTES_PER_WAVE <= 2 * KV_TILE_BYTES
assert GROUP_WAVES * STAGE_BYTES_PER_WAVE <= 2 * KV_TILE_BYTES

WORK_INFO_DWORDS = 8
LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
P_BIAS_LOG2 = 5.0  # 2^5 = 32; leaves +3.8 log2 headroom under E4M3 max 448 (2^8.8)
FROZEN_OVERFLOW_LOG2 = 8.4  # trips rollback safely below E4M3 max 448 (2^8.807)
REFERENCE_HEADROOM_LOG2 = 40.0
MAX_SHIFT_LOG2 = 90.0
UNIT_E8M0_X4 = 0x7F7F7F7F
_DEFAULT_STREAM = fx.Stream(None)


def _setprio(p):
    rocdl.sched_barrier(0)
    rocdl.s_setprio(p)
    rocdl.sched_barrier(0)


def _vadd(a, b):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [as_mlir_value(a), as_mlir_value(b)],
            "v_add_f32 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _vsub(a, b):
    # unpacked: LLVM pairs the two m-tiles into v_pk_add_f32, which cannot issue
    # while the partner wave's MFMA is in flight
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [as_mlir_value(a), as_mlir_value(b)],
            "v_sub_f32 $0, $1, $2",
            "=v,v,v",
            has_side_effects=False,
        )
    )


def _barrier_lgkm(n):
    _asm(f"s_waitcnt lgkmcnt({n})\ns_barrier", (), "~{memory}")


def _launch_pp8_impl(
    ptr_r,
    ptr_lse,
    ptr_final,
    ptr_final_lse,
    ptr_q,
    ptr_kv,
    kv_page_indices,
    work_indptr,
    work_info_set,
    q_scale,
    kv_scale,
    softmax_scale,
    num_pages,
    num_page_indices,
    total_q,
    num_split_rows,
    num_q_heads,
    max_seqlen_q,
    causal,
    write_final_lse,
    q_bf16,
    num_cus,
    stream,
    split_bf16,
    mask_keys,
    qk_rope_head_dim=64,
):
    assert qk_rope_head_dim in (
        0,
        64,
    ), f"qk_rope_head_dim must be 0 or 64, got {qk_rope_head_dim}"
    qk_head_dim = QK_NOPE_HEAD_DIM + qk_rope_head_dim
    qk_k_steps = 4 + (1 if qk_rope_head_dim > 0 else 0)
    cols_per_wave = qk_head_dim // 64  # 8 (D=512) or 9 (D=576)
    token_group_bytes = cols_per_wave * BLOCK_BYTES  # 8192 or 9216
    kv_tile_bytes = (
        KV_TILE_TOKENS // TOKEN_GROUP
    ) * token_group_bytes  # 32768 or 36864

    rows_max = num_q_heads * max_seqlen_q
    assert (
        1 <= rows_max <= MAX_ROWS
    ), f"pp8 requires rows_max <= {MAX_ROWS}, got {rows_max}"
    m_tiles_16 = -(-rows_max // 16)
    p_slot_bytes = 32 * 64
    m_slot_bytes = 32 * 16

    index_ring_base = KV_TOTAL_SLOTS * kv_tile_bytes
    p_ring_base = index_ring_base + INDEX_TOTAL_BYTES
    m_ring_base = p_ring_base + NUM_GROUPS * p_slot_bytes
    # M ring: [0]=M_even (512B), [1]=M_odd (512B), [2]=refs_even/odd (512B)
    touch_base_off = m_ring_base + 3 * m_slot_bytes
    # mask_keys: a score bias (0 or -inf) per key of each KV slot, written by the
    # gather and added by QK (one ds_read_b128 + 4 adds instead of per-score
    # ballot-bit tests).
    bias_base_off = touch_base_off + TOUCH_SCRATCH_BYTES
    # Gather offset table per group: entry [lane][token group] = the DMA voffset
    # of that lane for token (lane >> 2) + 16 * tg (0 VALU at gather time).
    # KV tile layout (full 128 B cache lines per gathered row chunk): blocks of
    # 8 tokens x 128 B (one column pair p) at g8 * 4096 + p * 1024, 16 B chunks
    # swizzled by ((row >> 1) & 3) | ((g8 & 1) << 2); the RoPE tail (D = 576) in
    # 16-token x 64 B blocks at ROPE_OFF + tg * 1024.
    tbl_base_off = bias_base_off + NUM_GROUPS * KV_SLOTS_PER_GROUP * KV_TILE_TOKENS * 4
    rtbl_base_off = tbl_base_off + NUM_GROUPS * WAVE_SIZE * 8 * 4
    lds_bytes = rtbl_base_off + (
        NUM_GROUPS * GROUP_WAVES * WAVE_SIZE * 4 if qk_rope_head_dim > 0 else 0
    )
    ROPE_OFF = 8 * 4 * BLOCK_BYTES
    touch_lines = (qk_head_dim + 127) // 128  # 128 B lines per row (5 or 4)
    n_touch = (1 if touch_lines <= 4 else 2) if L2_TOUCH else 0
    assert lds_bytes <= LDS_CAPACITY, f"LDS {lds_bytes} > {LDS_CAPACITY}"

    q_row_bytes = num_q_heads * qk_head_dim * (2 if q_bf16 else 1)

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        ptr_r: fx.Pointer,
        ptr_lse: fx.Pointer,
        ptr_final: fx.Pointer,
        ptr_final_lse: fx.Pointer,
        ptr_q: fx.Pointer,
        ptr_kv: fx.Pointer,
        kv_page_indices: fx.Pointer,
        work_indptr: fx.Pointer,
        work_info_set: fx.Pointer,
        q_scale: fx.Pointer,
        kv_scale: fx.Pointer,
        softmax_scale: fx.Float32,
        num_pages: fx.Int32,
        num_page_indices: fx.Int32,
        total_q: fx.Int32,
        num_split_rows: fx.Int32,
    ):
        fm_fast = (
            fx.FastMathFlags.nnan
            | fx.FastMathFlags.nsz
            | fx.FastMathFlags.arcp
            | fx.FastMathFlags.contract
            | fx.FastMathFlags.afn
            | fx.FastMathFlags.reassoc
        )
        kv_descale = ptr_buf_tensor(kv_scale, fx.Float32)[0]
        score_scale_log2e = softmax_scale * kv_descale * fx.Float32(LOG2E)
        if const_expr(not q_bf16):
            score_scale_log2e = (
                score_scale_log2e * ptr_buf_tensor(q_scale, fx.Float32)[0]
            )

        arena = fx.SharedAllocator(static=False)
        arena.allocate(lds_bytes)
        lds_addr0 = fx.Int32(fx.ptrtoint(arena.base_ptr))
        lds_bytes_ty = fx.PointerType.get(
            elem_ty=fx.Int8.ir_type, address_space=fx.AddressSpace.Shared, alignment=16
        )
        lds_i32_ty = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=4
        )
        v4i32_ty = Vec.make_type(4, fx.Int32)
        v4f32_ty = Vec.make_type(4, fx.Float32)
        v16f32_ty = Vec.make_type(16, fx.Float32)

        def lds_ptr(addr):
            return fx.inttoptr(lds_bytes_ty, addr)

        def lds_read_b128(addr):
            return Vec(fx.ptr_load(lds_ptr(addr), result_type=v4i32_ty))

        def lds_write_b128(addr, val):
            fx.ptr_store(val, lds_ptr(addr))

        def lds_read_b32(addr):
            return fx.Int32(
                fx.ptr_load(fx.inttoptr(lds_i32_ty, addr), result_type=T.i32)
            )

        def lds_write_b32(addr, val):
            fx.ptr_store(val, fx.inttoptr(lds_i32_ty, addr))

        tid = fx.Int32(fx.thread_idx.x)
        worker = fx.Int32(fx.block_idx.x)
        wave_id = fx.Int32(rocdl.readfirstlane(T.i32, (tid >> 6).ir_value()))
        group_id = fx.Int32(rocdl.readfirstlane(T.i32, (wave_id >> 2).ir_value()))
        lw = fx.Int32(rocdl.readfirstlane(T.i32, (wave_id & fx.Int32(3)).ir_value()))
        is_g0 = group_id == fx.Int32(0)
        lane = tid & (WAVE_SIZE - 1)
        half = lane >> 5
        l32 = lane & 31
        qgrp = lane >> 4
        r16 = lane & 15

        kv_rsrc = _ptr8_to_v4i32(
            ptr_rsrc(ptr_kv, num_records_bytes=fx.Int64(num_pages) * qk_head_dim)
        )
        idx_rsrc = _ptr8_to_v4i32(
            ptr_rsrc(kv_page_indices, num_records_bytes=fx.Int64(num_page_indices) * 4)
        )
        # Structured view of the KV pool for the gathers (as the mha_v4 sparse
        # kernels index their blocks): address = id * row_bytes + voffset, range
        # checked on the row index, so a -1 or out-of-pool id loads zeros with no
        # compare, select or multiply per token.
        _kr = Vec(kv_rsrc)
        kv_rsrc_idx = Vec.from_elements(
            [
                fx.Int32(_kr[0]),
                (fx.Int32(_kr[1]) & fx.Int32(0xFFFF)) | fx.Int32(qk_head_dim << 16),
                num_pages,
                fx.Int32(_kr[3]),
            ],
            fx.Int32,
        )

        def _opaque_i32(x):
            return fx.Int32(
                llvm.inline_asm(
                    T.i32,
                    [as_mlir_value(fx.Int32(x))],
                    "s_mov_b32 $0, $1",
                    "=s,s",
                    has_side_effects=True,
                )
            )

        # Built at each use from an opaque row count: as kernel-scope values these
        # descriptors (4 SGPRs each) stay live across the KV loop and spill.
        def _rows_rsrc(ptr, rows, row_bytes):
            return ptr_rsrc(
                ptr, num_records_bytes=fx.Int64(_opaque_i32(rows)) * row_bytes
            )

        split_elem_bytes = 2 if split_bf16 else 4

        def q_rsrc_f():
            return _rows_rsrc(ptr_q, total_q, q_row_bytes)

        def final_rsrc_f():
            return _rows_rsrc(ptr_final, total_q, num_q_heads * V_HEAD_DIM * 2)

        def final_lse_rsrc_f():
            return _rows_rsrc(ptr_final_lse, total_q, num_q_heads * 4)

        def split_rsrc_f():
            return _rows_rsrc(
                ptr_r, num_split_rows, num_q_heads * V_HEAD_DIM * split_elem_bytes
            )

        def split_lse_rsrc_f():
            return _rows_rsrc(ptr_lse, num_split_rows, num_q_heads * 4)

        work_info_rsrc = ptr_rsrc(work_info_set)

        k_c_in = [(((qgrp & 1) * 2 + e) ^ (r16 >> 2)) * 16 for e in range_constexpr(2)]

        p_write_base = _p_swizzle_chunk(r16, lw) * 16 + qgrp * 4
        p_read_base = [
            _p_swizzle_chunk(l32, half * 2 + e) * 16 for e in range_constexpr(2)
        ]
        m_write_base = r16 * 16 + lw * 4
        m_read_base = r16 * 16

        def lane_consts():
            """Lane-derived offsets, recomputed from an opaque copy of tid at each
            use: as kernel-scope values they stay live across the KV loop and
            spill (2 waves/SIMD leave 176 VGPRs next to Q in AGPRs)."""
            t = fx.Int32(
                llvm.inline_asm(
                    T.i32,
                    [as_mlir_value(tid)],
                    "v_mov_b32 $0, $1",
                    "=v,v",
                    has_side_effects=True,
                )
            )
            ln = t & (WAVE_SIZE - 1)
            c = {}
            c["lane"] = ln
            c["half"] = ln >> 5
            c["l32"] = ln & 31
            c["qgrp"] = ln >> 4
            c["r16"] = ln & 15
            c["k_cg_off"] = (c["qgrp"] >> 1) * BLOCK_BYTES + c["r16"] * 64
            c["k_c_in"] = [
                (((c["qgrp"] & 1) * 2 + e) ^ (c["r16"] >> 2)) * 16
                for e in range_constexpr(2)
            ]
            tr_block = ln >> 4
            tr_slot = ln & 15
            tr_r = tr_slot >> 1
            c["tr_lane_offsets"] = [
                c["half"] * (2 * token_group_bytes)
                + tr_r * 64
                + (((dc_parity * 2 + (tr_block & 1)) ^ (tr_r >> 2)) * 16)
                + (tr_slot & 1) * 8
                for dc_parity in range_constexpr(2)
            ]
            c["p_write_base"] = _p_swizzle_chunk(c["r16"], lw) * 16 + c["qgrp"] * 4
            c["p_read_base"] = [
                _p_swizzle_chunk(c["l32"], c["half"] * 2 + e) * 16
                for e in range_constexpr(2)
            ]
            c["m_write_base"] = c["r16"] * 16 + lw * 4
            c["m_read_base"] = c["r16"] * 16
            c["kv_lane_column_bytes"] = ((ln & 3) ^ (ln >> 4)) * 16
            c["my_idx_offset"] = (lw * TOKEN_GROUP + (ln >> 2)) * 4
            c["my_tok_in_tile"] = lw * TOKEN_GROUP + (ln >> 2)
            return c

        index_ring = lds_addr0 + index_ring_base
        p_ring = lds_addr0 + p_ring_base
        m_ring = lds_addr0 + m_ring_base
        touch_scratch = lds_addr0 + touch_base_off

        # Wave/group LDS bases, recomputed per use from opaque ids: long-lived,
        # they spill SGPRs.
        def my_tg_offset_f():
            return _opaque_i32(lw) * token_group_bytes

        def my_kv_base_f():
            return lds_addr0 + _opaque_i32(group_id) * (
                KV_SLOTS_PER_GROUP * kv_tile_bytes
            )

        _idx_base_s = index_ring + group_id * (IDX_SLOTS_PER_GROUP * INDEX_SLOT_BYTES)

        def my_idx_base_f():
            return _idx_base_s

        def my_p_addr_f():
            return p_ring + _opaque_i32(group_id) * p_slot_bytes

        def my_m_addr_f():
            return m_ring + _opaque_i32(group_id) * m_slot_bytes

        _kv_base_s = lds_addr0 + group_id * (KV_SLOTS_PER_GROUP * kv_tile_bytes)

        def kv_slot_address(slot):
            return _kv_base_s + slot * kv_tile_bytes

        def kv_slot_rel(slot):
            return slot * kv_tile_bytes

        LC = lane_consts()  # hot-loop lane values, computed once (mha_v4 style)
        # Hot LDS bases, one long-lived VGPR each (as the mha_v4 kernels do): every
        # read adds only the slot offset and an immediate, with no per-use lane math.
        _kv0 = lds_addr0 + group_id * (KV_SLOTS_PER_GROUP * kv_tile_bytes)
        # K (QK): token r16 of token group lw = row r16 & 7 of block g8 = 2 lw + (r16 >> 3);
        # 16 B chunk q = (qgrp >> 1) * 4 + (qgrp & 1) * 2 + e of column pair ks.
        _k_row = r16 & 7
        _k_sw = ((_k_row >> 1) & 3) | ((r16 >> 3) << 2)
        HB_K = [
            _kv0
            + (lw * 2 + (r16 >> 3)) * 4096
            + _k_row * 128
            + ((((qgrp >> 1) * 4 + (qgrp & 1) * 2 + e) ^ _k_sw) * 16)
            for e in range_constexpr(2)
        ]
        HB_R = [
            _kv0 + ROPE_OFF + lw * BLOCK_BYTES + r16 * 64 + k_c_in[e]
            for e in range_constexpr(2)
        ]
        # V^T (PV): rows tr_r of blocks g8 = 4 half + 2 tgi + h8 (tgi, h8 and the
        # column half are immediates in load_v_chunk), column pair lw.
        _tr_slot = LC["lane"] & 15
        _tr_r = _tr_slot >> 1
        _tr_blk = LC["lane"] >> 4
        HB_V = [
            _kv0
            + lw * BLOCK_BYTES
            + (LC["lane"] >> 5) * 16384
            + _tr_r * 128
            + (((e * 2 + (_tr_blk & 1)) ^ ((_tr_r >> 1) & 3)) * 16)
            + (_tr_slot & 1) * 8
            for e in range_constexpr(2)
        ]
        _p0 = p_ring + group_id * p_slot_bytes
        HB_PR = [_p0 + p_read_base[e] for e in range_constexpr(2)]
        HB_PW = _p0 + p_write_base
        _m0 = m_ring + group_id * m_slot_bytes
        HB_MW = _m0 + m_write_base
        HB_MR = _m0 + m_read_base

        def hb_bias_w():
            # gather side (softmax phase): recomputed, not a long-lived VGPR
            return (
                lds_addr0
                + bias_base_off
                + group_id * (KV_SLOTS_PER_GROUP * KV_TILE_TOKENS * 4)
                + lane_consts()["my_tok_in_tile"] * 4
            )

        HB_LANE4 = LC["lane"] * 4
        # gather: this lane's token within an 8-token block (index ring byte
        # offset) and its 16 B chunk of the 128 B row (even blocks; odd: ^ 64)
        HB_IDXL = (LC["lane"] >> 3) * 4
        COLB0 = ((LC["lane"] & 7) ^ ((LC["lane"] >> 4) & 3)) * 16

        def issue_page_indices(tile_start, idx_slot):
            if lw == fx.Int32(0):
                _asm(
                    "s_mov_b32 m0, $2\nbuffer_load_dword $0, $1, $3 offen lds",
                    (
                        HB_LANE4,
                        idx_rsrc,
                        my_idx_base_f() + idx_slot * INDEX_SLOT_BYTES,
                        tile_start * 4,
                    ),
                    "v,s,s,s,~{m0},~{memory}",
                )

        def read_my_page_index(idx_slot):
            _lc = lane_consts()  # softmax phase only: not long-lived
            my_idx_offset = _lc["my_idx_offset"]
            return lds_read_b32(
                my_idx_base_f() + idx_slot * INDEX_SLOT_BYTES + my_idx_offset
            )

        def prep_my_kv_voff(page_index, tile_start=None, kv_end=None, bias_slot=None):
            _lc = lane_consts()  # softmax phase only: not long-lived
            kv_lane_column_bytes = _lc["kv_lane_column_bytes"]
            my_tok_in_tile = _lc["my_tok_in_tile"]
            if const_expr(mask_keys):
                valid_key = (page_index >= fx.Int32(0)) & (page_index < num_pages)
                if const_expr(tile_start is not None):
                    valid_key = valid_key & ((tile_start + my_tok_in_tile) < kv_end)
                voff = valid_key.select(
                    page_index * qk_head_dim + kv_lane_column_bytes,
                    fx.Int32(KV_OOB_VOFF),
                )
                if const_expr(bias_slot is not None):
                    # the 4 lanes of a token write the same value
                    lds_write_b32(
                        hb_bias_w() + bias_slot * (KV_TILE_TOKENS * 4),
                        valid_key.select(fx.Int32(0), fx.Int32(-8388608)),  # -inf bits
                    )
                vmask64 = fx.Int64(rocdl.ballot(T.i64, valid_key.ir_value()))
                vm_lo = fx.Int32(vmask64 & fx.Int64(0xFFFFFFFF))
                vm_hi = fx.Int32((vmask64 >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF))
            else:
                voff = page_index * qk_head_dim + kv_lane_column_bytes
                if const_expr(tile_start is not None):
                    in_b = (tile_start + my_tok_in_tile) < kv_end
                    voff = in_b.select(voff, fx.Int32(KV_OOB_VOFF))
                vm_lo = fx.Int32(-1)
                vm_hi = fx.Int32(-1)
            return voff, vm_lo, vm_hi

        def issue_my_kv_range(slot, voff, j_start, j_end):
            n_j = j_end - j_start
            lines = []
            for k in range_constexpr(n_j):
                # Column offsets as immediates (buffer offset field, M0 add): one
                # SGPR base instead of 2 SGPRs per column group. The LDS address is
                # M0 + instruction offset, so M0 drops the column byte offset.
                j = j_start + k
                lines.append(
                    f"s_add_u32 m0, $2, {j * BLOCK_BYTES - j * COLUMN_GROUP * 16}"
                )
                lines.append(
                    f"buffer_load_dwordx4 $0, $1, 0 offen offset:{j * COLUMN_GROUP * 16} lds"
                )
            base = kv_slot_address(slot) + my_tg_offset_f()
            _asm(
                "\n".join(lines),
                [voff, kv_rsrc, base],
                "v,s,s,~{m0},~{scc},~{memory}",
            )

        def issue_my_kv(slot, page_index, tile_start=None, kv_end=None):
            voff, vm_lo, vm_hi = prep_my_kv_voff(
                page_index, tile_start, kv_end, bias_slot=slot
            )
            issue_my_kv_range(slot, voff, 0, cols_per_wave)
            return vm_lo, vm_hi

        N_PAIR_DMA = 8  # one per 8-token block g8 (column pair lw)

        def _lds_asm(ty, addr, txt):
            return llvm.inline_asm(
                ty, [as_mlir_value(addr)], txt, "=&v,v,~{memory}", has_side_effects=True
            )

        def prep_cols(slot, idx_slot, tile_start, kv_end):
            """Column-owned gather into slot: this wave refills its column pair lw
            (the V columns its PV reads) for all 64 tokens, 8 DMAs of 8 tokens x
            128 B (whole cache lines), plus the RoPE block of its own 16 tokens.
            The raw page ids come straight from the index ring (4 ds_read2_b32);
            the structured descriptor turns them into addresses and masks invalid
            ones. asm reads, issued before PV's V reads (PV's in-order waits cover
            them: a compiler LDS load here makes LLVM wait lgkmcnt(0))."""
            ib = my_idx_base_f() + idx_slot * INDEX_SLOT_BYTES
            a = HB_IDXL + ib
            v2 = T.vec(2, T.i32)
            prs = [
                Vec(
                    _lds_asm(
                        v2,
                        a,
                        f"ds_read2_b32 $0, $1 offset0:{16 * k} offset1:{16 * k + 8}",
                    )
                )
                for k in range_constexpr(4)
            ]
            ids = [fx.Int32(prs[g // 2][g % 2]) for g in range_constexpr(8)]
            id_r = fx.Int32(0)
            if const_expr(qk_rope_head_dim > 0):
                ar = (
                    ib + lw * (TOKEN_GROUP * 4) + ((HB_LANE4 >> 4) << 2)
                )  # token (lane >> 2)
                id_r = fx.Int32(_lds_asm(T.i32, ar, "ds_read_b32 $0, $1"))
            # A partial tile: tokens past kv_end hold other rows' ids (or 0 past
            # the list); -1 makes them load zeros. Full tiles skip this (scalar).
            if tile_start + fx.Int32(KV_TILE_TOKENS) > kv_end:
                _asm("s_waitcnt lgkmcnt(0)", (), "~{memory}")
                row8 = HB_IDXL >> 2
                for g in range_constexpr(8):
                    ids[g] = (tile_start + row8 + fx.Int32(8 * g) < kv_end).select(
                        ids[g], fx.Int32(-1)
                    )
                if const_expr(qk_rope_head_dim > 0):
                    tok_r = lw * TOKEN_GROUP + (HB_LANE4 >> 4)
                    id_r = (tile_start + tok_r < kv_end).select(id_r, fx.Int32(-1))
            base = kv_slot_address(slot) + lw * BLOCK_BYTES
            soff = lw * (2 * COLUMN_GROUP * 16)  # column pair lw: 128 B
            return (slot, ids, base, soff, id_r)

        def n_cols_dma():
            return N_PAIR_DMA + (1 if qk_rope_head_dim > 0 else 0)

        def fire_col(cs, i):
            _slot, ids, base, soff, id_r = cs
            if const_expr(i < N_PAIR_DMA):
                colb = COLB0 if const_expr(i % 2 == 0) else (COLB0 ^ fx.Int32(64))
                # min_u32 maps -1 / out-of-pool ids to num_pages (past the buffer:
                # zeros); mad_u32_u24 = id * row bytes + chunk (ids < 2^24)
                llvm.inline_asm(
                    T.i32,
                    [
                        as_mlir_value(x)
                        for x in (
                            ids[i],
                            kv_rsrc,
                            base,
                            soff,
                            num_pages,
                            fx.Int32(qk_head_dim),
                            colb,
                        )
                    ],
                    "v_min_u32 $0, $5, $1\n"
                    "v_mad_u32_u24 $0, $0, $6, $7\n"
                    f"s_add_u32 m0, $3, {i * 4096}\n"
                    "buffer_load_dwordx4 $0, $2, $4 offen lds",
                    "=&v,v,s,s,s,s,s,v,~{m0},~{scc},~{memory}",
                    has_side_effects=True,
                )
            else:
                # RoPE: 16 tokens x 64 B of token group lw (the 512 B column offset
                # as an immediate; the LDS address is M0 + offset, so M0 drops it)
                colb_r = ((HB_LANE4 >> 2) & fx.Int32(3)) ^ (HB_LANE4 >> 6)
                _asm(
                    f"s_add_u32 m0, $2, {ROPE_OFF - QK_NOPE_HEAD_DIM}\n"
                    f"buffer_load_dwordx4 $0, $1, 0 idxen offen offset:{QK_NOPE_HEAD_DIM} lds",
                    [
                        Vec.from_elements([id_r, colb_r * 16], fx.Int32),
                        kv_rsrc_idx,
                        base,
                    ],
                    "v,s,s,~{m0},~{scc},~{memory}",
                )

        def issue_cols(cs, start=0):
            for i in range_constexpr(start, n_cols_dma()):
                fire_col(cs, i)

        def fire_pairs(cs):
            # the 8 column-pair DMAs (the RoPE DMA went behind the PV MFMAs)
            for i in range_constexpr(N_PAIR_DMA):
                fire_col(cs, i)

        def prep_touch(idx_slot, tile_start, kv_end):
            """Offsets of the n_touch L2-prefetch loads for this wave's 16 rows of
            the tile at tile_start: lane l touches line l >> 4 of row l & 15 (and
            line 4 in a second load); a tile past kv_end touches nothing. Call it
            before the step's DMAs: the compiler puts a vmcnt(0) (it cannot see the
            asm DMAs) before the first use of a spilled value, which is here."""
            _lc = lane_consts()
            lane = _lc["lane"]
            if const_expr(n_touch == 0):
                return []
            tok = lane & fx.Int32(15)
            pi = lds_read_b32(
                my_idx_base_f()
                + idx_slot * INDEX_SLOT_BYTES
                + (lw * fx.Int32(TOKEN_GROUP) + tok) * fx.Int32(4)
            )
            ok = (tile_start + fx.Int32(KV_TILE_TOKENS)) <= kv_end
            if const_expr(mask_keys):
                ok = ok & (pi >= fx.Int32(0)) & (pi < num_pages)
            row = pi * fx.Int32(qk_head_dim)
            voffs = [ok.select(row + (lane >> 4) * fx.Int32(128), fx.Int32(-1))]
            if const_expr(n_touch == 2):
                voffs.append(ok.select(row + fx.Int32(512), fx.Int32(-1)))
            return voffs

        def fire_touch(voffs):
            """Issue the touches after the DMAs they must not delay; the QK vmcnt
            waits count them (n_touch)."""
            if const_expr(n_touch > 0):
                lines = ["s_mov_b32 m0, $1", "s_nop 0"]
                for k in range_constexpr(n_touch):
                    lines.append(f"buffer_load_dword ${2 + k}, $0, 0 offen lds")
                _asm(
                    "\n".join(lines),
                    [kv_rsrc, touch_scratch] + voffs,
                    ",".join(["s", "s"] + ["v"] * n_touch) + ",~{m0},~{memory}",
                )

        def load_q_fp8(qo_start, safe_rows):
            q_rsrc = q_rsrc_f()
            is_lo = qgrp < fx.Int32(2)
            zero8 = fx.full(8, 0, fx.Int32)
            ops = []
            for mt in range_constexpr(m_tiles_16):
                row_base = (qo_start * num_q_heads + safe_rows[mt]) * qk_head_dim
                mt_ops = []
                for ks in range_constexpr(qk_k_steps):
                    if const_expr(ks < 4):
                        off = row_base + ks * 128 + qgrp * 32
                        lo = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, off >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        hi = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, (off + 16) >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        packed = lo.shuffle(hi, list(range(8)))
                    else:
                        off = row_base + 512 + (qgrp & 1) * 32
                        lo = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, off >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        hi = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, (off + 16) >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        raw8 = lo.shuffle(hi, list(range(8)))
                        packed = Vec.from_elements(
                            [
                                is_lo.select(raw8[i], zero8[i])
                                for i in range_constexpr(8)
                            ],
                            fx.Int32,
                        )
                    mt_ops.append(packed)
                ops.extend(mt_ops)
            ops = _pin(ops, "a")
            return ops

        def _reduce16_max_i32(v_i32):
            cur = fx.Int32(v_i32)
            for xor_m in range_constexpr(4):
                addr = (lane ^ fx.Int32(1 << xor_m)) << 2
                peer = fx.Int32(
                    llvm.inline_asm(
                        T.i32,
                        [as_mlir_value(addr), as_mlir_value(cur)],
                        "ds_bpermute_b32 $0, $1, $2\ns_waitcnt lgkmcnt(0)",
                        "=v,v,v",
                        has_side_effects=True,
                    )
                )
                cur = (cur > peer).select(cur, peer)
            return cur

        def load_q_bf16(qo_start, safe_rows, rows_in_item):
            """1-pass cooperative BF16 Q load + quantize across all 8 waves:
            512 threads = 32 rows x 16 lanes/row (18 dwords/lane in 1 pass,
            16x less HBM traffic than 2-pass per-wave), staged in LDS (18.5 KB)."""
            q_rsrc = q_rsrc_f()
            is_lo = qgrp < fx.Int32(2)
            zero8 = fx.full(8, 0, fx.Int32)
            v2i16 = Vec.make_type(2, fx.Int16)

            coop_row = tid >> 4  # 0..31
            coop_col = lane & 15  # 0..15
            safe_coop_row = (coop_row < rows_in_item).select(
                coop_row, rows_in_item - fx.Int32(1)
            )
            row_base = (qo_start * num_q_heads + safe_coop_row) * (qk_head_dim * 2)

            words = []
            for ks in range_constexpr(4):
                off = row_base + ks * 256 + coop_col * 16
                c = Vec(
                    buffer_ops.buffer_load(
                        q_rsrc, off >> 2, vec_width=4, dtype=fx.Int32
                    )
                )
                words.extend([c[i] for i in range_constexpr(4)])
            if const_expr(qk_rope_head_dim > 0):
                rope_off = row_base + 1024 + coop_col * 8
                rc = Vec(
                    buffer_ops.buffer_load(
                        q_rsrc, rope_off >> 2, vec_width=2, dtype=fx.Int32
                    )
                )
                words.extend([rc[0], rc[1]])

            p_max = _bf16_pair_amax_bits(words)
            lo_b = p_max & fx.Int32(0xFFFF)
            hi_b = (p_max >> 16) & fx.Int32(0xFFFF)
            amax_b = _reduce16_max_i32((lo_b > hi_b).select(lo_b, hi_b))
            exp = (amax_b >> 7) - fx.Int32(8)
            exp = exp + ((amax_b & fx.Int32(0x7F)) > fx.Int32(0x60)).select(
                fx.Int32(1), fx.Int32(0)
            )
            exp = (exp < fx.Int32(1)).select(fx.Int32(1), exp)
            exp = (amax_b == fx.Int32(0)).select(fx.Int32(127), exp)
            rscale = (exp << 23).bitcast(fx.Float32)

            def quant_pair(w0, w1):
                dw = as_mlir_value(
                    Vec.from_elements([fx.Int32(0)], fx.Int32).bitcast(fx.Int16)
                )
                for sel, wv in ((0, w0), (1, w1)):
                    src = Vec.from_elements([fx.Int32(wv)], fx.Int32).bitcast(
                        fx.BFloat16
                    )
                    dw = rocdl.cvt_scalef32_pk_fp8_bf16(
                        v2i16, dw, as_mlir_value(src), as_mlir_value(rscale), sel == 1
                    )
                return Vec(dw).bitcast(fx.Int32)[0]

            lds_b8_ty = fx.PointerType.get(
                elem_ty=fx.Int8.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=8,
            )
            lds_row_base = lds_addr0 + coop_row * qk_head_dim
            for ks in range_constexpr(4):
                q0 = quant_pair(words[ks * 4 + 0], words[ks * 4 + 1])
                q1 = quant_pair(words[ks * 4 + 2], words[ks * 4 + 3])
                q2 = Vec.from_elements([q0, q1], fx.Int32)
                fx.ptr_store(
                    q2, fx.inttoptr(lds_b8_ty, lds_row_base + ks * 128 + coop_col * 8)
                )
            if const_expr(qk_rope_head_dim > 0):
                qr = quant_pair(words[16], words[17])
                lds_write_b32(lds_row_base + 512 + coop_col * 4, qr)
            if coop_col == fx.Int32(0):
                lds_write_b32(
                    lds_addr0 + 32 * qk_head_dim + coop_row * 4,
                    rscale.bitcast(fx.Int32),
                )
            _barrier()

            ops = []
            row_scales = []
            for mt in range_constexpr(m_tiles_16):
                r_lds = lds_addr0 + safe_rows[mt] * qk_head_dim
                row_scales.append(
                    lds_read_b32(
                        lds_addr0 + 32 * qk_head_dim + safe_rows[mt] * 4
                    ).bitcast(fx.Float32)
                )
                mt_ops = []
                for ks in range_constexpr(qk_k_steps):
                    if const_expr(ks < 4):
                        off = r_lds + ks * 128 + qgrp * 32
                        lo = lds_read_b128(off)
                        hi = lds_read_b128(off + 16)
                        packed = lo.shuffle(hi, list(range(8)))
                    else:
                        off = r_lds + 512 + (qgrp & 1) * 32
                        lo = lds_read_b128(off)
                        hi = lds_read_b128(off + 16)
                        raw8 = lo.shuffle(hi, list(range(8)))
                        packed = Vec.from_elements(
                            [
                                is_lo.select(raw8[i], zero8[i])
                                for i in range_constexpr(8)
                            ],
                            fx.Int32,
                        )
                    mt_ops.append(packed)
                ops.extend(mt_ops)
            ops = _pin(ops, "a")
            _barrier()
            return ops, row_scales

        def prepare_q(qo_start, safe_rows, rows_in_item):
            if const_expr(q_bf16):
                ops, rscales = load_q_bf16(qo_start, safe_rows, rows_in_item)
                scales = [score_scale_log2e * rs for rs in rscales]
            else:
                ops = load_q_fp8(qo_start, safe_rows)
                scales = [score_scale_log2e for _ in range_constexpr(m_tiles_16)]
            return ops, scales

        def mfma16(a, b, c):
            return Vec(
                rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    v4f32_ty,
                    [
                        as_mlir_value(a),
                        as_mlir_value(b),
                        as_mlir_value(c),
                        0,
                        0,
                        0,
                        as_mlir_value(fx.Int32(UNIT_E8M0_X4)),
                        0,
                        as_mlir_value(fx.Int32(UNIT_E8M0_X4)),
                    ],
                )
            )

        def mfma32(a, b, c, scale_b):
            return Vec(
                rocdl.mfma_scale_f32_32x32x64_f8f6f4(
                    v16f32_ty,
                    [
                        as_mlir_value(a),
                        as_mlir_value(b),
                        as_mlir_value(c),
                        0,
                        0,
                        0,
                        as_mlir_value(fx.Int32(UNIT_E8M0_X4)),
                        0,
                        as_mlir_value(scale_b),
                    ],
                )
            )

        def wait_lds_v8(operand, reads_after):
            return Vec(
                llvm.inline_asm(
                    T.vec(8, T.i32),
                    [as_mlir_value(operand)],
                    f"s_waitcnt lgkmcnt({reads_after})",
                    "=v,0",
                    has_side_effects=True,
                )
            )

        def load_k_step(k_a0, k_a1, rope_a0, rope_a1, ks, wait_vm=False):
            if const_expr(wait_vm):
                # Wait only for the 2 KV column groups (or 1 RoPE group) needed by step ks;
                # the n_touch L2 touches issued after them may stay in flight.
                rem_vm = max(0, cols_per_wave - 2 * (ks + 1)) + n_touch
                _wait_vmcnt(rem_vm)
            if const_expr(ks < 4):
                a0, a1, off = k_a0, k_a1, ks * BLOCK_BYTES
            else:
                a0, a1, off = rope_a0, rope_a1, 0
            res = llvm.inline_asm(
                ir.Type.parse("!llvm.struct<(vector<4xi32>, vector<4xi32>)>"),
                [as_mlir_value(a0), as_mlir_value(a1)],
                f"ds_read_b128 $0, $2 offset:{off}\nds_read_b128 $1, $3 offset:{off}",
                "=&v,=&v,v,v,~{memory}",
                has_side_effects=True,
            )
            k0 = Vec(llvm.extractvalue(v4i32_ty, res, [0]))
            k1 = Vec(llvm.extractvalue(v4i32_ty, res, [1]))
            return k0.shuffle(k1, list(range(8)))

        def load_k_half(k_a0, k_a1, rope_a0, rope_a1, ks, h, wait_vm=False):
            """One ds_read_b128 (half h) of K step ks; the two halves of the next
            step go behind the two MFMAs of this step (the mha_v4 interleave)."""
            if const_expr(wait_vm and h == 0):
                rem_vm = max(0, cols_per_wave - 2 * (ks + 1)) + n_touch
                _wait_vmcnt(rem_vm)
            if const_expr(ks < 4):
                a, off = (k_a0, k_a1)[h], ks * BLOCK_BYTES
            else:
                a, off = (rope_a0, rope_a1)[h], 0
            return Vec(
                llvm.inline_asm(
                    v4i32_ty,
                    [as_mlir_value(a)],
                    f"ds_read_b128 $0, $1 offset:{off}",
                    "=&v,v,~{memory}",
                    has_side_effects=True,
                )
            )

        def k_addrs(slot_addr):
            k_a0 = HB_K[0] + slot_addr
            k_a1 = HB_K[1] + slot_addr
            rope_a0 = HB_R[0] + slot_addr if const_expr(qk_rope_head_dim > 0) else k_a0
            rope_a1 = HB_R[1] + slot_addr if const_expr(qk_rope_head_dim > 0) else k_a1
            return k_a0, k_a1, rope_a0, rope_a1

        def k_step_reads(slot_addr, ks):
            a = k_addrs(slot_addr)
            return [
                load_k_half(a[0], a[1], a[2], a[3], ks, h) for h in range_constexpr(2)
            ]

        def compute_qk(
            slot_addr,
            q_ops,
            write_m=False,
            vm_lo=None,
            vm_hi=None,
            wait_vm=False,
            bias_slot=None,
            bias_now=False,
            cols=None,
            kq_pre=None,
            cols_start=0,
        ):
            qgrp = HB_LANE4 >> 6  # from HB_LANE4: no extra long-lived VGPR
            k_a0 = HB_K[0] + slot_addr
            k_a1 = HB_K[1] + slot_addr
            rope_a0 = HB_R[0] + slot_addr if const_expr(qk_rope_head_dim > 0) else k_a0
            rope_a1 = HB_R[1] + slot_addr if const_expr(qk_rope_head_dim > 0) else k_a1
            scores = [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(m_tiles_16)]

            # (masked keys: applied by the caller, see qk_and_max / add_bias)
            def ld(ks, h):
                return load_k_half(k_a0, k_a1, rope_a0, rope_a1, ks, h, wait_vm=wait_vm)

            # K one full step ahead: steps 0 and 1 in flight before the first MFMA;
            # step ks + 2 issues behind the MFMAs of step ks (one half each), and
            # one column-owned DMA goes behind each MFMA (mha_v4 interleave).
            if const_expr(kq_pre is not None):
                # step 0 was issued behind the PV MFMAs
                kq = list(kq_pre)
                if const_expr(qk_k_steps > 1):
                    kq.append([ld(1, 0), ld(1, 1)])
            else:
                kq = [[ld(0, 0), ld(0, 1)]]
                if const_expr(qk_k_steps > 1):
                    kq.append([ld(1, 0), ld(1, 1)])
            di = cols_start
            for ks in range_constexpr(qk_k_steps):
                after = 2 if ks + 1 < qk_k_steps else 0
                cur_h = kq.pop(0)
                # a plain wait between scheduling fences: a tied "=v,0" wait makes
                # LLVM copy the K operand (v_mov_b64 x4 per step in the GEMM phase)
                rocdl.sched_barrier(0)
                _asm(f"s_waitcnt lgkmcnt({after})", (), "~{memory}")
                rocdl.sched_barrier(0)
                cur_k = cur_h[0].shuffle(cur_h[1], list(range(8)))
                nk = [None, None]
                for mt in range_constexpr(m_tiles_16):
                    scores[mt] = mfma16(cur_k, q_ops[mt * qk_k_steps + ks], scores[mt])
                    rocdl.sched_barrier(0)
                    if const_expr(ks + 2 < qk_k_steps):
                        for h in range_constexpr(2):
                            if const_expr(h == mt or m_tiles_16 == 1):
                                nk[h] = ld(ks + 2, h)
                    if const_expr(cols is not None and di < N_PAIR_DMA):
                        fire_col(cols, di)
                        di += 1
                    rocdl.sched_barrier(0)
                    if const_expr(ks == qk_k_steps - 1 and write_m):
                        s_mt = scores[mt]
                        m01 = fx.Float32(s_mt[0]).maximumf(fx.Float32(s_mt[1]))
                        m23 = fx.Float32(s_mt[2]).maximumf(fx.Float32(s_mt[3]))
                        mw = _reduce4_max(m01.maximumf(m23))
                        if qgrp == fx.Int32(0):
                            lds_write_b32(
                                HB_MW + mt * 256,
                                mw.bitcast(fx.Int32),
                            )
                        rocdl.sched_barrier(0)
                if const_expr(ks + 2 < qk_k_steps):
                    kq.append(nk)
            if const_expr(cols is not None):
                for i in range_constexpr(
                    min(cols_start + qk_k_steps * m_tiles_16, N_PAIR_DMA), N_PAIR_DMA
                ):
                    fire_col(cols, i)
            return scores

        def mask_scores(scores, tile_start, row_ends):
            _lc = LC
            qgrp = HB_LANE4 >> 6  # from HB_LANE4: no extra long-lived VGPR
            neg_inf = fx.Float32(float("-inf"))
            out = []
            tok_base = tile_start + lw * TOKEN_GROUP + qgrp * 4
            for mt in range_constexpr(m_tiles_16):
                limit = row_ends[mt] - tok_base
                s_mt = scores[mt]
                out.append(
                    Vec.from_elements(
                        [
                            (fx.Int32(i) < limit).select(fx.Float32(s_mt[i]), neg_inf)
                            for i in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                )
            return out

        def mask_key_validity(scores, v4):
            neg_inf = fx.Float32(float("-inf"))
            out = []
            for mt in range_constexpr(m_tiles_16):
                s_mt = scores[mt]
                out.append(
                    Vec.from_elements(
                        [
                            (fx.Int32(v4[i]) != fx.Int32(0)).select(
                                fx.Float32(s_mt[i]), neg_inf
                            )
                            for i in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                )
            return out

        def write_local_max(scores):
            qgrp = HB_LANE4 >> 6  # from HB_LANE4: no extra long-lived VGPR
            for mt in range_constexpr(m_tiles_16):
                s_mt = scores[mt]
                m01 = fx.Float32(s_mt[0]).maximumf(fx.Float32(s_mt[1]))
                m23 = fx.Float32(s_mt[2]).maximumf(fx.Float32(s_mt[3]))
                m_wave = _reduce4_max(m01.maximumf(m23))
                if qgrp == fx.Int32(0):
                    lds_write_b32(HB_MW + mt * 256, m_wave.bitcast(fx.Int32))

        def load_v_chunk(slot_addr, local_dc):
            ch = local_dc // 2  # column half of the 128 B row
            offs = [
                tgi * 8192 + h8 * 4096 + ((ch ^ h8) * 64)
                for tgi in range_constexpr(2)
                for h8 in range_constexpr(2)
            ]
            base_even = HB_V[local_dc % 2] + slot_addr
            base_odd = base_even
            pair_ty = T.vec(2, T.i32)
            res = llvm.inline_asm(
                ir.Type.parse(
                    "!llvm.struct<(" + ", ".join(["vector<2xi32>"] * 4) + ")>"
                ),
                [as_mlir_value(base_even), as_mlir_value(base_odd)],
                f"ds_read_b64_tr_b8 $0, $4 offset:{offs[0]}\n"
                f"ds_read_b64_tr_b8 $1, $5 offset:{offs[1]}\n"
                f"ds_read_b64_tr_b8 $2, $4 offset:{offs[2]}\n"
                f"ds_read_b64_tr_b8 $3, $5 offset:{offs[3]}",
                "=&v,=&v,=&v,=&v,v,v,~{memory}",
                has_side_effects=True,
            )
            ch = [
                Vec(llvm.extractvalue(pair_ty, res, [rp])) for rp in range_constexpr(4)
            ]
            v01 = ch[0].shuffle(ch[1], list(range(4)))
            v23 = ch[2].shuffle(ch[3], list(range(4)))
            return v01.shuffle(v23, list(range(8)))

        # PV fires refill DMAs of the column group it has finished reading: after
        # MFMA dc, the DMA indices listed here (column group 2*lw: 0..3, read by
        # chunks 0, 1; column group 2*lw+1: 4..7, read by chunks 2, 3).
        # PV fires only the RoPE DMA (QK of the previous step read it); a column
        # pair's 128 B rows are free only after all 4 V chunks, so the 8 pair DMAs
        # go behind the QK MFMAs.
        PV_DMAS = {1: (N_PAIR_DMA,)} if qk_rope_head_dim > 0 else {}
        PV_DMA_COUNT = 0

        def read_p():
            """PV's P operand, as asm reads issued right after the barrier: their
            latency overlaps the refill setup and the rollback-flag read (LDS reads
            return in order, so the waits after them cover P too)."""
            ps = [
                Vec(
                    llvm.inline_asm(
                        v4i32_ty,
                        [as_mlir_value(HB_PR[e])],
                        "ds_read_b128 $0, $1",
                        "=&v,v,~{memory}",
                        has_side_effects=True,
                    )
                )
                for e in range_constexpr(2)
            ]
            return ps[0].shuffle(ps[1], list(range(8)))

        def p_scale_of(shifts):
            """PV's E8M0 scale of P per lane (rows of this lane's half): computed
            in the softmax phase, where the shift is produced."""
            l32 = (HB_LANE4 >> 2) & fx.Int32(31)
            s = (l32 < fx.Int32(16)).select(shifts[0], shifts[min(1, m_tiles_16 - 1)])
            return fx.Int32(s.to(fx.Int32)) + 127

        def accumulate_pv(
            slot_addr,
            shifts,
            outs,
            v0_prefetched=None,
            k_pre_slot=None,
            cols=None,
            p_pre=None,
            p_scale=None,
        ):
            if const_expr(p_pre is not None):
                p_op = p_pre
            else:
                p0 = lds_read_b128(HB_PR[0])
                p1 = lds_read_b128(HB_PR[1])
                p_op = p0.shuffle(p1, list(range(8)))
            if const_expr(p_scale is None):
                p_scale = p_scale_of(shifts)
            updated = list(outs)
            if const_expr(v0_prefetched is not None):
                pending = [v0_prefetched] + [
                    load_v_chunk(slot_addr, dc)
                    for dc in range_constexpr(1, PV_PREFETCH)
                ]
            else:
                pending = [
                    load_v_chunk(slot_addr, dc) for dc in range_constexpr(PV_PREFETCH)
                ]
            kq = []
            for dc in range_constexpr(PV_LOCAL_DC):
                cur_v = pending.pop(0)
                if const_expr(dc + PV_PREFETCH < PV_LOCAL_DC):
                    pending.append(load_v_chunk(slot_addr, dc + PV_PREFETCH))
                # K reads issued behind earlier MFMAs are younger than this chunk
                cur_v = wait_lds_v8(cur_v, 4 * len(pending) + 2 * len(kq))
                updated[dc] = mfma32(cur_v, p_op, updated[dc], p_scale)
                rocdl.sched_barrier(0)
                if const_expr(cols is not None and dc in PV_DMAS):
                    # chunk reads of these columns are done (in-order LDS waits)
                    for i in PV_DMAS[dc]:
                        fire_col(cols, i)
                    rocdl.sched_barrier(0)
                if const_expr(k_pre_slot is not None and dc == PV_LOCAL_DC - 1):
                    # QK's K step 0 lands during the last PV MFMA (issued after it,
                    # so its registers do not overlap the V chunks: no spills)
                    kq.append(k_step_reads(k_pre_slot, 0))
                    rocdl.sched_barrier(0)
            if const_expr(k_pre_slot is not None):
                return updated, kq
            return updated

        def wait_lds_v4(operand, reads_after):
            return Vec(
                llvm.inline_asm(
                    T.vec(4, T.i32),
                    [as_mlir_value(operand)],
                    f"s_waitcnt lgkmcnt({reads_after})",
                    "=v,0",
                    has_side_effects=True,
                )
            )

        def prefetch_m4s():
            base_m = HB_MR
            if const_expr(m_tiles_16 == 2):
                res = llvm.inline_asm(
                    ir.Type.parse("!llvm.struct<(vector<4xi32>, vector<4xi32>)>"),
                    [as_mlir_value(base_m)],
                    "ds_read_b128 $0, $2 offset:0\nds_read_b128 $1, $2 offset:256",
                    "=&v,=&v,v,~{memory}",
                    has_side_effects=True,
                )
                return [
                    Vec(llvm.extractvalue(v4i32_ty, res, [0])),
                    Vec(llvm.extractvalue(v4i32_ty, res, [1])),
                ]
            r0 = llvm.inline_asm(
                v4i32_ty,
                [as_mlir_value(base_m)],
                "ds_read_b128 $0, $1 offset:0",
                "=&v,v,~{memory}",
                has_side_effects=True,
            )
            return [Vec(r0)]

        def softmax_and_write_p(scores, rm, rf, rs, score_scales, m4s=None):
            neg_inf = fx.Float32(float("-inf"))
            if const_expr(m4s is None):
                m4s = prefetch_m4s()
            new_rm, new_rf, new_rs, shifts = [], [], [], []
            for mt in range_constexpr(m_tiles_16):
                rem = m_tiles_16 - 1 - mt
                m4 = wait_lds_v4(m4s[mt], rem).bitcast(fx.Float32)
                m01 = fx.Float32(m4[0]).maximumf(fx.Float32(m4[1]))
                m23 = fx.Float32(m4[2]).maximumf(fx.Float32(m4[3]))
                row_max = m01.maximumf(m23)
                sc = score_scales[mt]
                nmax = _anchor(rm[mt].maximumf(fmath.ceil(row_max * sc)))
                nref = _anchor(
                    (rf[mt] == neg_inf).select(
                        nmax + fx.Float32(REFERENCE_HEADROOM_LOG2), rf[mt]
                    )
                )
                has_sc = nmax != neg_inf
                sh = has_sc.select(
                    nmax - nref - fx.Float32(P_BIAS_LOG2), fx.Float32(0.0)
                )
                sh = sh.maximumf(fx.Float32(-127.0)).minimumf(
                    fx.Float32(MAX_SHIFT_LOG2)
                )
                bi = has_sc.select(fx.Float32(P_BIAS_LOG2) - nmax, fx.Float32(0.0))
                s_mt = scores[mt]
                a0 = _scalar_fma(s_mt[0], sc, bi)
                a1 = _scalar_fma(s_mt[1], sc, bi)
                a2 = _scalar_fma(s_mt[2], sc, bi)
                a3 = _scalar_fma(s_mt[3], sc, bi)
                p0 = _anchor(fx.Float32(rocdl.exp2(T.f32, a0.ir_value())))
                p1 = _anchor(fx.Float32(rocdl.exp2(T.f32, a1.ir_value())))
                p2 = _anchor(fx.Float32(rocdl.exp2(T.f32, a2.ir_value())))
                p3 = _anchor(fx.Float32(rocdl.exp2(T.f32, a3.ir_value())))
                w = rocdl.cvt_pk_fp8_f32(
                    T.i32,
                    as_mlir_value(p0),
                    as_mlir_value(p1),
                    as_mlir_value(fx.Int32(0)),
                    0,
                )
                w = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32, as_mlir_value(p2), as_mlir_value(p3), w, 1
                    )
                )
                lds_write_b32(HB_PW + mt * 1024, w)
                with fx.fastmath(fm_fast):
                    lsum = (p0 + p1) + (p2 + p3)
                    wt = fx.Float32(rocdl.exp2(T.f32, sh.ir_value()))
                    nrs = _anchor(rs[mt] + lsum * wt)
                new_rm.append(nmax)
                new_rf.append(nref)
                new_rs.append(nrs)
                shifts.append(sh)
            return new_rm, new_rf, new_rs, shifts

        refs_base = m_ring + 2 * m_slot_bytes
        ov_g0_addr = refs_base + 256
        ov_g1_addr = refs_base + 260

        def softmax_frozen_and_write_p(
            scores,
            rm,
            rf,
            rs,
            sh,
            score_scales,
            ov_addr,
            gather_slot=None,
            gather_voff=None,
            drip_all=False,
        ):
            """Frozen-max fast softmax (arXiv:2611.09225): skips M LDS read/write,
            permlane max, and ceil on >99.9% of tiles. Optionally drips the second
            half of KV gathers between mt=0 and mt=1 to avoid CU TCP MSHR spikes."""
            neg_inf = fx.Float32(float("-inf"))
            ov_thresh = fx.Float32(FROZEN_OVERFLOW_LOG2)
            new_rs = []
            ov_any = fx.Boolean(False)
            half_j = cols_per_wave // 2
            n_pts = 5 * m_tiles_16
            drip_at = _drip_plan(cols_per_wave if drip_all else 0, n_pts)

            def drip(mt, k):
                for j in drip_at[5 * mt + k]:
                    issue_my_kv_range(gather_slot, gather_voff, j, j + 1)

            for mt in range_constexpr(m_tiles_16):
                if const_expr(mt == 1 and gather_slot is not None and not drip_all):
                    issue_my_kv_range(gather_slot, gather_voff, half_j, cols_per_wave)
                drip(mt, 0)
                sc = score_scales[mt]
                has_sc = rm[mt] != neg_inf
                # If row was 100%-masked on tile 0 (rm == -inf), bias = +100.0 so any
                # finite score in a later tile trips ov (> 8.4) and seeds rm exactly.
                bi = has_sc.select(
                    _vsub(fx.Float32(P_BIAS_LOG2), rm[mt]), fx.Float32(100.0)
                )
                s_mt = scores[mt]
                a0 = _scalar_fma(s_mt[0], sc, bi)
                a1 = _scalar_fma(s_mt[1], sc, bi)
                a2 = _scalar_fma(s_mt[2], sc, bi)
                a3 = _scalar_fma(s_mt[3], sc, bi)
                amax = a0.maximumf(a1).maximumf(a2.maximumf(a3))
                ov_any = ov_any | (amax > ov_thresh)
                drip(mt, 1)
                p0 = _anchor(fx.Float32(rocdl.exp2(T.f32, a0.ir_value())))
                p1 = _anchor(fx.Float32(rocdl.exp2(T.f32, a1.ir_value())))
                p2 = _anchor(fx.Float32(rocdl.exp2(T.f32, a2.ir_value())))
                p3 = _anchor(fx.Float32(rocdl.exp2(T.f32, a3.ir_value())))
                drip(mt, 2)
                w = rocdl.cvt_pk_fp8_f32(
                    T.i32,
                    as_mlir_value(p0),
                    as_mlir_value(p1),
                    as_mlir_value(fx.Int32(0)),
                    0,
                )
                w = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32, as_mlir_value(p2), as_mlir_value(p3), w, 1
                    )
                )
                lds_write_b32(HB_PW + mt * 1024, w)
                drip(mt, 3)
                with fx.fastmath(fm_fast):
                    lsum = (p0 + p1) + (p2 + p3)
                    wt = fx.Float32(rocdl.exp2(T.f32, sh[mt].ir_value()))
                    nrs = _anchor(rs[mt] + lsum * wt)
                new_rs.append(nrs)
                drip(mt, 4)
            if const_expr(m_tiles_16 == 1 and gather_slot is not None and not drip_all):
                issue_my_kv_range(gather_slot, gather_voff, half_j, cols_per_wave)
            if fx.Int64(rocdl.ballot(T.i64, ov_any.ir_value())) != fx.Int64(0):
                lds_write_b32(ov_addr, fx.Int32(1))
            return new_rs

        def attend_tiles(kv_start, kv_end, row_ends, mask_from, q_ops, score_scales):
            neg_inf = fx.Float32(float("-inf"))
            m = m_tiles_16
            n_tiles = (kv_end - kv_start + fx.Int32(KV_TILE_TOKENS - 1)) >> 6
            n_steps = (n_tiles + fx.Int32(1)) >> 1

            # Prologue: clear overflow flags + load tile 0 (G0) and tile 1 (G1) + prefetch indices 2 and 3.
            if tid == fx.Int32(0):
                lds_write_b32(ov_g0_addr, fx.Int32(0))
                lds_write_b32(ov_g1_addr, fx.Int32(0))
            my_t0 = kv_start + group_id * fx.Int32(KV_TILE_TOKENS)
            # Ids of group tiles 0..3 (id slot g & 3), then tiles 0 and 1 (KV slot g).
            for g in range_constexpr(4):
                if my_t0 + fx.Int32(2 * g * KV_TILE_TOKENS) < kv_end:
                    issue_page_indices(
                        my_t0 + fx.Int32(2 * g * KV_TILE_TOKENS), fx.Int32(g)
                    )
            _wait_vmcnt_and_barrier(0)
            for g in range_constexpr(2):
                cs0 = prep_cols(
                    fx.Int32(g),
                    fx.Int32(g),
                    my_t0 + fx.Int32(2 * g * KV_TILE_TOKENS),
                    kv_end,
                )
                _asm("s_waitcnt lgkmcnt(0)", (), "~{memory}")
                issue_cols(cs0)
            _wait_vmcnt_and_barrier(0)
            vm0_lo = fx.Int32(-1)
            vm0_hi = fx.Int32(-1)

            o_rm = 0
            o_rf = m
            o_rs = 2 * m
            o_sh = 3 * m
            o_sc = 4 * m
            o_ot = 5 * m
            o_vm = 5 * m + PV_LOCAL_DC

            def unpack_g0(st):
                return (
                    [fx.Float32(st[o_rm + i]) for i in range_constexpr(m)],
                    [fx.Float32(st[o_rf + i]) for i in range_constexpr(m)],
                    [fx.Float32(st[o_rs + i]) for i in range_constexpr(m)],
                    [fx.Float32(st[o_sh + i]) for i in range_constexpr(m)],
                    [Vec(st[o_sc + i]) for i in range_constexpr(m)],
                    [Vec(st[o_ot + i]) for i in range_constexpr(PV_LOCAL_DC)],
                    fx.Int32(st[o_vm]),
                    fx.Int32(st[o_vm + 1]),
                )

            g1_o_ot = 4 * m
            g1_o_v0 = 4 * m + PV_LOCAL_DC
            g1_o_vm = 4 * m + PV_LOCAL_DC + 1

            def unpack_g1(st):
                return (
                    [fx.Float32(st[o_rm + i]) for i in range_constexpr(m)],
                    [fx.Float32(st[o_rf + i]) for i in range_constexpr(m)],
                    [fx.Float32(st[o_rs + i]) for i in range_constexpr(m)],
                    [fx.Float32(st[o_sh + i]) for i in range_constexpr(m)],
                    [Vec(st[g1_o_ot + i]) for i in range_constexpr(PV_LOCAL_DC)],
                    Vec(st[g1_o_v0]),
                    fx.Int32(st[g1_o_vm]),
                    fx.Int32(st[g1_o_vm + 1]),
                )

            def read_bias(idx_slot):
                """Raw page ids of my 4 keys (keys 4 qgrp .. +3 of token group lw) of
                the tile in idx_slot (mask_keys): one ds_read_b128 at the start of
                the softmax phase."""
                if const_expr(mask_keys):
                    return lds_read_b128(
                        my_idx_base_f()
                        + idx_slot * INDEX_SLOT_BYTES
                        + lw * (TOKEN_GROUP * 4)
                        + ((HB_LANE4 >> 6) << 4)
                    )
                return None

            def add_bias(sc, ids4):
                # a key with an id outside [0, num_pages) (unsigned compare also
                # catches -1) scores -inf
                if const_expr(not mask_keys):
                    return sc
                neg_inf = fx.Float32(float("-inf"))
                ok = [
                    fx.Int32(ids4[i]).to(fx.Uint32) < num_pages.to(fx.Uint32)
                    for i in range_constexpr(4)
                ]
                return [
                    Vec.from_elements(
                        [
                            ok[i].select(fx.Float32(s[i]), neg_inf)
                            for i in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                    for s in sc
                ]

            def qk_and_max(
                slot,
                tile_start,
                do_mask,
                vm_lo,
                vm_hi,
                wait_vm=False,
                write_m=True,
                cols=None,
                kq_pre=None,
                cols_start=0,
                ids_slot=None,
            ):
                if const_expr(write_m and mask_keys):
                    # exact steps write the row max during QK: mask the keys first
                    sc = compute_qk(
                        kv_slot_rel(slot),
                        q_ops,
                        write_m=False,
                        vm_lo=vm_lo,
                        vm_hi=vm_hi,
                        wait_vm=wait_vm,
                        cols=cols,
                        kq_pre=kq_pre,
                        cols_start=cols_start,
                    )
                    sc = add_bias(sc, read_bias(ids_slot))
                    if tile_start + fx.Int32(KV_TILE_TOKENS) > mask_from:
                        sc = mask_scores(sc, tile_start, row_ends)
                    write_local_max(sc)
                    return sc
                if const_expr(not do_mask):
                    return compute_qk(
                        kv_slot_rel(slot),
                        q_ops,
                        write_m=write_m,
                        vm_lo=vm_lo,
                        vm_hi=vm_hi,
                        wait_vm=wait_vm,
                        bias_slot=slot,
                        bias_now=write_m,
                        cols=cols,
                        kq_pre=kq_pre,
                        cols_start=cols_start,
                    )
                sc = compute_qk(
                    kv_slot_rel(slot),
                    q_ops,
                    write_m=False,
                    vm_lo=vm_lo,
                    vm_hi=vm_hi,
                    wait_vm=wait_vm,
                    bias_slot=slot,
                    bias_now=write_m,
                    cols=cols,
                    kq_pre=kq_pre,
                    cols_start=cols_start,
                )
                if tile_start + fx.Int32(KV_TILE_TOKENS) > mask_from:
                    sc = mask_scores(sc, tile_start, row_ends)
                if const_expr(write_m):
                    write_local_max(sc)
                return sc

            def slot4(x):
                return x & fx.Int32(3)

            def g0_step(st, k, fast_path, exact_softmax=False):
                # Group tile g = absolute tile 2g; KV slot g & 1, id slot g % 3.
                rm, rf, rs, sh, sc, ot, vm_lo, vm_hi = unpack_g0(st)
                cur = k & fx.Int32(1)
                nxt = cur ^ fx.Int32(1)
                e_start = kv_start + k * fx.Int32(2 * KV_TILE_TOKENS)
                e_next = e_start + fx.Int32(2 * KV_TILE_TOKENS)
                e_ids = e_start + fx.Int32(8 * KV_TILE_TOKENS)
                # Phase B (prio=0): Softmax(k); prepare the refill of slot cur with
                # tile k+2 (index reads, offsets, bias); the gather of tile k+1
                # (behind the QK MFMAs of step k-1) lands before the barrier.
                if const_expr(exact_softmax):
                    m4s = prefetch_m4s()
                    rm, rf, rs, sh = softmax_and_write_p(
                        sc, rm, rf, rs, score_scales, m4s
                    )
                else:
                    b4 = read_bias(slot4(k))
                    # group 1's rollback check of the previous step (moved here from
                    # its end: same barrier order), after the id read it overlaps
                    # Keep the LDS read inside the step guard.
                    if k >= fx.Int32(2):  # noqa: SIM102
                        if lds_read_b32(ov_g1_addr) != fx.Int32(0):
                            _barrier()
                            _barrier()
                    rs_prev = list(rs)
                    sc = add_bias(sc, b4)
                    rs = softmax_frozen_and_write_p(
                        sc,
                        rm,
                        rf,
                        rs,
                        sh,
                        score_scales,
                        ov_g0_addr,
                    )
                # end of the softmax phase (not the long phase): the refill ids of
                # tile k+2 (loaded two steps ago), the partial-tile test and PV's
                # p_scale, so the GEMM phase starts with the P reads
                cs = prep_cols(
                    cur,
                    slot4(k + fx.Int32(2)),
                    e_start + fx.Int32(4 * KV_TILE_TOKENS),
                    kv_end,
                )
                ps = p_scale_of(sh)
                v0 = load_v_chunk(kv_slot_rel(cur), 0)
                _wait_vmcnt(0)
                _setprio(1)
                _barrier_lgkm(4)
                # Phase A (prio=1): P first, then the rollback flag (its wait covers
                # P); PV(k), ids of tile k+4, QK(k+1) with the refill DMAs of slot
                # cur behind its MFMAs.
                p_pre = read_p()
                # The exact step has no rollback state.
                if const_expr(not exact_softmax):  # noqa: SIM102
                    if lds_read_b32(ov_g0_addr) != fx.Int32(0):
                        write_local_max(sc)
                        _barrier()
                        rm, rf, rs, sh = softmax_and_write_p(
                            sc, rm, rf, rs_prev, score_scales
                        )
                        if tid == fx.Int32(0):
                            lds_write_b32(ov_g0_addr, fx.Int32(0))
                        _barrier()
                        v0 = load_v_chunk(kv_slot_rel(cur), 0)
                        p_pre = read_p()
                        ps = p_scale_of(sh)
                ot, kq = accumulate_pv(
                    kv_slot_rel(cur),
                    sh,
                    ot,
                    v0_prefetched=v0,
                    k_pre_slot=kv_slot_rel(nxt),
                    cols=cs,
                    p_pre=p_pre,
                    p_scale=ps,
                )
                if e_ids < kv_end:
                    issue_page_indices(e_ids, slot4(k))
                if const_expr(fast_path):
                    sc = qk_and_max(
                        nxt,
                        e_next,
                        False,
                        vm_lo,
                        vm_hi,
                        write_m=False,
                        cols=cs,
                        kq_pre=kq,
                        cols_start=PV_DMA_COUNT,
                    )
                else:
                    if e_next < kv_end:
                        sc = qk_and_max(
                            nxt,
                            e_next,
                            True,
                            vm_lo,
                            vm_hi,
                            write_m=False,
                            cols=cs,
                            kq_pre=kq,
                            cols_start=PV_DMA_COUNT,
                        )
                    else:
                        fire_pairs(cs)
                _setprio(0)
                _barrier()
                return rm + rf + rs + sh + sc + ot + [vm_lo, vm_hi]

            def g1_step(st, k, fast_path, exact_softmax=False):
                # Group tile g = absolute tile 2g + 1; KV slot g & 1, id slot g % 3.
                rm, rf, rs, sh, ot, v0, vm_lo, vm_hi = unpack_g1(st)
                cur = k & fx.Int32(1)
                nxt = cur ^ fx.Int32(1)
                o_start = (
                    kv_start
                    + fx.Int32(KV_TILE_TOKENS)
                    + k * fx.Int32(2 * KV_TILE_TOKENS)
                )
                o_next = o_start + fx.Int32(2 * KV_TILE_TOKENS)
                o_ids = o_start + fx.Int32(4 * KV_TILE_TOKENS)
                # Phase B (prio=1): PV(k-1), ids of tile k+2, QK(k) with the refill
                # DMAs of slot nxt (tile k+1) behind its MFMAs.
                sc = [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(m)]
                cs = None
                if const_expr(not exact_softmax):
                    p_pre = read_p()
                    cs = prep_cols(nxt, slot4(k + fx.Int32(1)), o_next, kv_end)
                    ot, kq = accumulate_pv(
                        kv_slot_rel(nxt),
                        sh,
                        ot,
                        v0_prefetched=v0,
                        k_pre_slot=kv_slot_rel(cur),
                        cols=cs,
                        p_pre=p_pre,
                        p_scale=vm_lo,
                    )
                if o_ids < kv_end:
                    issue_page_indices(o_ids, slot4(k + fx.Int32(2)))
                if const_expr(fast_path):
                    sc = qk_and_max(
                        cur,
                        o_start,
                        False,
                        vm_lo,
                        vm_hi,
                        write_m=False,
                        cols=cs,
                        kq_pre=kq,
                        cols_start=PV_DMA_COUNT,
                    )
                else:
                    if o_start < kv_end:
                        sc = qk_and_max(
                            cur,
                            o_start,
                            True,
                            vm_lo,
                            vm_hi,
                            write_m=exact_softmax,
                            cols=cs,
                            kq_pre=None if exact_softmax else kq,
                            cols_start=PV_DMA_COUNT,
                            ids_slot=slot4(k),
                        )
                    else:
                        if const_expr(not exact_softmax):
                            fire_pairs(cs)
                _setprio(0)
                _barrier()
                b4 = read_bias(slot4(k))
                # Keep the flag read inside the trace-time branch.
                if const_expr(not exact_softmax):  # noqa: SIM102
                    if lds_read_b32(ov_g0_addr) != fx.Int32(0):
                        _barrier()
                        _barrier()
                # Phase A (prio=0): Softmax(k); the gather of tile k+1 lands before
                # the barrier.
                if const_expr(exact_softmax):
                    if o_start < kv_end:
                        m4s_edge = prefetch_m4s()
                        rm, rf, rs, sh = softmax_and_write_p(
                            sc, rm, rf, rs, score_scales, m4s_edge
                        )
                        v0 = load_v_chunk(kv_slot_rel(cur), 0)
                        _wait_vmcnt(0)
                        _setprio(1)
                        _barrier_lgkm(4)
                    else:
                        _wait_vmcnt(0)
                        _setprio(1)
                        _barrier()
                else:
                    rs_prev = list(rs)
                    if o_start < kv_end:
                        sc = add_bias(sc, b4)
                        rs = softmax_frozen_and_write_p(
                            sc,
                            rm,
                            rf,
                            rs,
                            sh,
                            score_scales,
                            ov_g1_addr,
                        )
                        v0 = load_v_chunk(kv_slot_rel(cur), 0)
                        _wait_vmcnt(0)
                        _setprio(1)
                        _barrier_lgkm(4)
                    else:
                        _wait_vmcnt(0)
                        _setprio(1)
                        _barrier()
                    if lds_read_b32(ov_g1_addr) != fx.Int32(0):
                        if o_start < kv_end:
                            write_local_max(sc)
                        _barrier()
                        if o_start < kv_end:
                            rm, rf, rs, sh = softmax_and_write_p(
                                sc, rm, rf, rs_prev, score_scales
                            )
                        if (lw == fx.Int32(0)) & (HB_LANE4 == fx.Int32(0)):
                            lds_write_b32(ov_g1_addr, fx.Int32(0))
                        _barrier()
                        if o_start < kv_end:
                            v0 = load_v_chunk(kv_slot_rel(cur), 0)
                # PV's p_scale for the next step (vm_lo slot: unused since the keys
                # are masked from their ids)
                return rm + rf + rs + sh + ot + [v0, p_scale_of(sh), vm_hi]

            init_rm = [neg_inf for _ in range_constexpr(m)]
            init_rf = [neg_inf for _ in range_constexpr(m)]
            init_rs = [fx.Float32(0.0) for _ in range_constexpr(m)]
            init_sh = [fx.Float32(0.0) for _ in range_constexpr(m)]
            init_ot = [
                fx.full(16, 0.0, fx.Float32) for _ in range_constexpr(PV_LOCAL_DC)
            ]
            init_v0 = fx.full(8, 0, fx.Int32)
            final_rf, final_rs, final_ot = init_rf, init_rs, init_ot

            if is_g0:
                _setprio(1)
                sc0 = qk_and_max(
                    fx.Int32(0),
                    kv_start,
                    True,
                    vm0_lo,
                    vm0_hi,
                    write_m=True,
                    ids_slot=fx.Int32(0),
                )
                _setprio(0)
                _barrier()
                state0 = (
                    init_rm
                    + init_rf
                    + init_rs
                    + init_sh
                    + sc0
                    + init_ot
                    + [vm0_lo, vm0_hi]
                )
                state0 = g0_step(state0, fx.Int32(0), False, exact_softmax=True)
                avail_g0 = mask_from - kv_start - fx.Int32(3 * KV_TILE_TOKENS)
                raw_g0 = (avail_g0 >= fx.Int32(0)).select(
                    (avail_g0 >> 7) + fx.Int32(1), fx.Int32(1)
                )
                max_g0 = n_steps - fx.Int32(1)
                fast_g0 = (raw_g0 > max_g0).select(max_g0, raw_g0)
                fast_g0 = (fast_g0 < fx.Int32(1)).select(fx.Int32(1), fast_g0)
                fast_g0 = (fast_g0 > n_steps).select(n_steps, fast_g0)
                for k in range(fx.Int32(1), fast_g0, fx.Int32(1)):
                    state0 = g0_step(state0, fx.Int32(k), True, exact_softmax=False)
                for k in range(fast_g0, n_steps, fx.Int32(1)):
                    state0 = g0_step(state0, fx.Int32(k), False, exact_softmax=False)
                # group 1's rollback check of its last step (the in-step checks
                # sit at the start of the next step)
                # Keep the LDS read inside the step-count guard.
                if n_steps >= fx.Int32(2):  # noqa: SIM102
                    if lds_read_b32(ov_g1_addr) != fx.Int32(0):
                        _barrier()
                        _barrier()
                _, final_rf, final_rs, _, _, final_ot, _, _ = unpack_g0(state0)
            else:
                _setprio(1)
                _barrier()
                state1 = (
                    init_rm
                    + init_rf
                    + init_rs
                    + init_sh
                    + init_ot
                    + [init_v0, vm0_lo, vm0_hi]
                )
                state1 = g1_step(state1, fx.Int32(0), False, exact_softmax=True)
                hi1 = (n_tiles - fx.Int32(2)) >> 1
                hi2 = (mask_from - kv_start) >> 7
                fast_g1 = (hi1 < hi2).select(hi1, hi2)
                fast_g1 = (fast_g1 > n_steps).select(n_steps, fast_g1)
                fast_g1 = (fast_g1 < fx.Int32(1)).select(fx.Int32(1), fast_g1)
                for k in range(fx.Int32(1), fast_g1, fx.Int32(1)):
                    state1 = g1_step(state1, fx.Int32(k), True, exact_softmax=False)
                for k in range(fast_g1, n_steps, fx.Int32(1)):
                    state1 = g1_step(state1, fx.Int32(k), False, exact_softmax=False)
                if (n_tiles & fx.Int32(1)) == fx.Int32(0):
                    rm_f, rf_f, rs_f, sh_f, ot_f, v0_f, vl_f, vh_f = unpack_g1(state1)
                    ot_f = accumulate_pv(
                        kv_slot_rel((n_steps - fx.Int32(1)) & fx.Int32(1)),
                        sh_f,
                        ot_f,
                        v0_prefetched=v0_f,
                        p_scale=vl_f,
                    )
                    state1 = rm_f + rf_f + rs_f + sh_f + ot_f + [v0_f, vl_f, vh_f]
                _setprio(0)
                _, final_rf, final_rs, _, final_ot, _, _, _ = unpack_g1(state1)

            return final_rf, final_rs, final_ot

        merge_lane = lds_addr0 + lw * MERGE_BYTES_PER_WAVE + lane * 16
        stage_base = lds_addr0 + 2 * kv_tile_bytes + lw * STAGE_BYTES_PER_WAVE

        def finish_item(
            references, running_sums, outs, partial_qo_loc, qo_start, rows_in_item
        ):
            _lc = lane_consts()
            l32 = _lc["l32"]
            m_write_base = _lc["m_write_base"]
            qgrp = _lc["qgrp"]
            r16 = _lc["r16"]
            half = _lc["half"]
            lane = _lc["lane"]
            neg_inf = fx.Float32(float("-inf"))
            for mt in range_constexpr(m_tiles_16):
                sw = _reduce4_sum(running_sums[mt], fm_fast)
                if qgrp == fx.Int32(0):
                    lds_write_b32(
                        my_m_addr_f() + m_write_base + mt * 256, sw.bitcast(fx.Int32)
                    )
                    if lw == fx.Int32(0):
                        lds_write_b32(
                            refs_base + group_id * 128 + (mt * 16 + r16) * 4,
                            references[mt].bitcast(fx.Int32),
                        )
            if not is_g0:
                for dc in range_constexpr(PV_LOCAL_DC):
                    o_dc = outs[dc]
                    for quad in range_constexpr(4):
                        q4 = Vec.from_elements(
                            [o_dc[quad * 4 + i] for i in range_constexpr(4)],
                            fx.Float32,
                        ).bitcast(fx.Int32)
                        off = (dc * 4 + quad) * 1024
                        _asm(
                            f"ds_write_b128 $0, $1 offset:{off}",
                            (merge_lane, q4),
                            "v,v,~{memory}",
                        )
            _barrier()

            if is_g0:
                se4 = lds_read_b128(m_ring + l32 * 16).bitcast(fx.Float32)
                so4 = lds_read_b128(m_ring + m_slot_bytes + l32 * 16).bitcast(
                    fx.Float32
                )
                with fx.fastmath(fm_fast):
                    sum_e = (fx.Float32(se4[0]) + fx.Float32(se4[1])) + (
                        fx.Float32(se4[2]) + fx.Float32(se4[3])
                    )
                    sum_o = (fx.Float32(so4[0]) + fx.Float32(so4[1])) + (
                        fx.Float32(so4[2]) + fx.Float32(so4[3])
                    )
                ref_e = lds_read_b32(refs_base + l32 * 4).bitcast(fx.Float32)
                ref_o = lds_read_b32(refs_base + 128 + l32 * 4).bitcast(fx.Float32)
                has_e = sum_e > fx.Float32(0.0)
                has_o = sum_o > fx.Float32(0.0)
                has_any = has_e | has_o
                ref_e_s = has_e.select(ref_e, neg_inf)
                ref_o_s = has_o.select(ref_o, neg_inf)
                ref_g = ref_e_s.maximumf(ref_o_s)
                we = has_e.select(
                    fx.Float32(rocdl.exp2(T.f32, (ref_e_s - ref_g).ir_value())),
                    fx.Float32(0.0),
                )
                wo = has_o.select(
                    fx.Float32(rocdl.exp2(T.f32, (ref_o_s - ref_g).ir_value())),
                    fx.Float32(0.0),
                )
                with fx.fastmath(fm_fast):
                    tot_sum = sum_e * we + sum_o * wo
                    inv_sum = (
                        has_any.select(
                            fx.Float32(rocdl.rcp(T.f32, tot_sum.ir_value())),
                            fx.Float32(0.0),
                        )
                        * kv_descale
                    )
                    scale_e = we * inv_sum
                    scale_o = wo * inv_sum
                lse_val = has_any.select(
                    (ref_g + fmath.log2(tot_sum)) * fx.Float32(LN2), neg_inf
                )

                def store_output(rsrc, row_base, as_bf16):
                    elem_bytes = 2 if as_bf16 else 4
                    pitch = STAGE_COLUMNS * elem_bytes + 16
                    lanes_per_row = STAGE_COLUMNS * elem_bytes // 16
                    rows_per_store = WAVE_SIZE // lanes_per_row
                    staging = stage_base + l32 * pitch + half * 4 * elem_bytes
                    read_row = lane // lanes_per_row
                    read_offset = read_row * pitch + (lane % lanes_per_row) * 16
                    col_base = lw * (PV_LOCAL_DC * 32)
                    first_row = row_base * num_q_heads * V_HEAD_DIM
                    for chunk in range_constexpr(PV_LOCAL_DC // 2):
                        for c in range_constexpr(2):
                            dc = chunk * 2 + c
                            oe = outs[dc]
                            for quad in range_constexpr(4):
                                off = (dc * 4 + quad) * 1024
                                oo = Vec(
                                    llvm.inline_asm(
                                        v4i32_ty,
                                        [as_mlir_value(merge_lane)],
                                        f"ds_read_b128 $0, $1 offset:{off}\ns_waitcnt lgkmcnt(0)",
                                        "=&v,v,~{memory}",
                                        has_side_effects=True,
                                    )
                                ).bitcast(fx.Float32)
                                vals = Vec.from_elements(
                                    [
                                        oe[quad * 4 + i] * scale_e + oo[i] * scale_o
                                        for i in range_constexpr(4)
                                    ],
                                    fx.Float32,
                                )
                                if const_expr(as_bf16):
                                    vals = vals.to(fx.BFloat16).bitcast(fx.Int32)
                                else:
                                    vals = vals.bitcast(fx.Int32)
                                fx.ptr_store(
                                    vals,
                                    lds_ptr(staging + (c * 32 + quad * 8) * elem_bytes),
                                )
                        for k in range_constexpr(32 // rows_per_store):
                            row = k * rows_per_store + read_row
                            data = lds_read_b128(
                                stage_base + read_offset + k * rows_per_store * pitch
                            )
                            buffer_ops.buffer_store(
                                data,
                                rsrc,
                                (
                                    first_row
                                    + row * V_HEAD_DIM
                                    + col_base
                                    + chunk * STAGE_COLUMNS
                                )
                                * elem_bytes
                                + (lane % lanes_per_row) * 16,
                                mask=row < rows_in_item,
                                offset_is_bytes=True,
                            )
                        rocdl.sched_barrier(0)

                def store_lse(rsrc, row_base):
                    if (
                        (lw == fx.Int32(0))
                        & (half == fx.Int32(0))
                        & (l32 < rows_in_item)
                    ):
                        buffer_ops.buffer_store(
                            lse_val, rsrc, row_base * num_q_heads + l32
                        )

                if partial_qo_loc >= fx.Int32(0):
                    store_output(split_rsrc_f(), partial_qo_loc, bool(split_bf16))
                    store_lse(split_lse_rsrc_f(), partial_qo_loc)
                else:
                    store_output(final_rsrc_f(), qo_start, True)
                    if const_expr(write_final_lse):
                        store_lse(final_lse_rsrc_f(), qo_start)
            _barrier()

        work_start = fx.Int32(rocdl.readfirstlane(T.i32, work_indptr[worker]))
        work_end = fx.Int32(rocdl.readfirstlane(T.i32, work_indptr[worker + 1]))

        for work_idx in range(work_start, work_end, fx.Int32(1)):
            work_row = fx.Int32(work_idx) * WORK_INFO_DWORDS
            info = [
                Vec(buf_load_scalar(work_info_rsrc, work_row + h * 4, dwords=4))
                for h in range_constexpr(2)
            ]
            partial_qo_loc = fx.Int32(info[0][1])
            qo_start = fx.Int32(info[0][2])
            qo_end = fx.Int32(info[0][3])
            kv_start = fx.Int32(info[1][0])
            kv_end = fx.Int32(info[1][1])
            kv_offset = fx.Int32(info[1][2])

            q_len = qo_end - qo_start
            rows = q_len * num_q_heads
            safe_rows = []
            row_ends = []
            mask_from = kv_end
            if const_expr(causal):
                most_hidden = q_len - 1 - kv_offset
                most_hidden = (most_hidden > fx.Int32(0)).select(
                    most_hidden, fx.Int32(0)
                )
                mask_from = kv_end - most_hidden
            for mt in range_constexpr(m_tiles_16):
                r = mt * 16 + lane_consts()["r16"]
                sr = (r < rows).select(r, rows - 1)
                safe_rows.append(sr)
                if const_expr(causal):
                    qp = sr // num_q_heads
                    hid = q_len - 1 - qp - kv_offset
                    hid = (hid > fx.Int32(0)).select(hid, fx.Int32(0))
                    row_ends.append(kv_end - hid)
                else:
                    row_ends.append(kv_end)

            q_ops, score_scales = prepare_q(qo_start, safe_rows, rows)
            refs, rsums, outs = attend_tiles(
                kv_start, kv_end, row_ends, mask_from, q_ops, score_scales
            )
            finish_item(refs, rsums, outs, partial_qo_loc, qo_start, rows)

    kernel(
        ptr_r,
        ptr_lse,
        ptr_final,
        ptr_final_lse,
        ptr_q,
        ptr_kv,
        kv_page_indices,
        work_indptr,
        work_info_set,
        q_scale,
        kv_scale,
        softmax_scale,
        num_pages,
        num_page_indices,
        total_q,
        num_split_rows,
    ).launch(
        grid=(num_cus, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


@flyc.jit
def launch_mla_pagesize1_fp8_fp8_pp8(
    ptr_r: fx.Pointer,
    ptr_lse: fx.Pointer,
    ptr_final: fx.Pointer,
    ptr_final_lse: fx.Pointer,
    ptr_q: fx.Pointer,
    ptr_kv: fx.Pointer,
    kv_page_indices: fx.Pointer,
    work_indptr: fx.Pointer,
    work_info_set: fx.Pointer,
    q_scale: fx.Pointer,
    kv_scale: fx.Pointer,
    softmax_scale: fx.Float32,
    num_pages: fx.Int32,
    num_page_indices: fx.Int32,
    total_q: fx.Int32,
    num_split_rows: fx.Int32,
    num_q_heads: fx.Constexpr[int],
    max_seqlen_q: fx.Constexpr[int],
    causal: fx.Constexpr[int],
    write_final_lse: fx.Constexpr[int],
    q_bf16: fx.Constexpr[int],
    num_cus: fx.Constexpr[int],
    stream: fx.Stream = _DEFAULT_STREAM,
    split_bf16: fx.Constexpr[int] = 0,
    mask_keys: fx.Constexpr[int] = 0,
    qk_rope_head_dim: fx.Constexpr[int] = 64,
):
    _launch_pp8_impl(
        ptr_r,
        ptr_lse,
        ptr_final,
        ptr_final_lse,
        ptr_q,
        ptr_kv,
        kv_page_indices,
        work_indptr,
        work_info_set,
        q_scale,
        kv_scale,
        softmax_scale,
        num_pages,
        num_page_indices,
        total_q,
        num_split_rows,
        num_q_heads,
        max_seqlen_q,
        causal,
        write_final_lse,
        q_bf16,
        num_cus,
        stream,
        split_bf16,
        mask_keys,
        qk_rope_head_dim,
    )


launch_mla_pagesize1_fp8_fp8_pp8.compile_hints = {
    "waves_per_eu": 2,
}
