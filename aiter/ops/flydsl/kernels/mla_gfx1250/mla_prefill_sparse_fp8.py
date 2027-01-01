# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 raw-576B FP8 sparse MLA prefill & single-launch dual-bank kernel.

Computes sparse Multi-Head Latent Attention over raw float8_e4m3fn KV pools
([P, 576] = 512 NoPE + 64 RoPE, reusing V = first 512 dims in LDS) using:
  - gfx1250 TDM async gather (bank-conflict-free split 512B+16B NoPE /
    64B+16B RoPE at 77.8 KB LDS -> 4 CTAs/CU, or unified 576B),
  - unified cross-bank tile pipeline across Bank A and optional Bank B (zero
    inter-bank TDM drain bubble, zero SGPR spills),
  - fragment-outer / N-tile-inner FP8 WMMA QK schedule across 4 independent
    accumulators with V ds_load_tr8_b64 prefetch hoisted above straight-line
    SALU-masked online softmax.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import buffer_ops
from ..mega_moe_gfx1250.tdm_gather_shim import (
    TDMGatherDescriptor,
    make_tensor_gather_descriptor,
    make_tensor_gather_dgroup0,
)
from .mla_common import (
    HEADS_PER_GROUP,
    PV_D_TILES,
    QK_HEAD_DIM,
    QK_NOPE_HEAD_DIM,
    QK_ROPE_HEAD_DIM,
    WAVE_SIZE,
    _concat_ds_tr8_b64,
    _concat_wmma_operand,
    _concat_wmma_operand_k64,
    _instruction_prefetch,
    _rmem_i32,
    _xor16_f32,
    make_fp8_wmma_atom,
)

Q_NOPE_FRAGMENT_COUNT = QK_NOPE_HEAD_DIM // 128
Q_NOPE_FRAGMENT_DWORDS = 16
Q_ROPE_FRAGMENT_DWORDS = 8
QK_ACC_DWORDS = 8
PV_ACC_DWORDS = 8
KV_TILE_TOKENS = 64
KV_N_TILES = KV_TILE_TOKENS // 16
PACKED_PROB_WORDS = 2 * KV_N_TILES
KV_PAD_INTERVAL = 64
NOPE_ROW_STRIDE = QK_NOPE_HEAD_DIM + 16  # 528B: 0 bank conflicts on gfx1250
ROPE_ROW_STRIDE = QK_ROPE_HEAD_DIM + 16  # 80B:  0 bank conflicts on gfx1250
INSTRUCTION_PREFETCH_PAGES = 4

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
FP8_E4M3_MAX = 448.0
INV_FP8_E4M3_MAX = 1.0 / FP8_E4M3_MAX
P_SCALE = 256.0
INV_P_SCALE = 1.0 / P_SCALE

_DEFAULT_STREAM = fx.Stream(None)


def _add_nuw_i32(val, const_i32: int):
    v = buffer_ops._unwrap_value(val)
    if const_i32 == 0:
        return v
    c = fx.Int32(const_i32).ir_value()
    return _llvm.AddOp(v, c, overflowFlags=_llvm.IntegerOverflowFlags.nuw).result


def _kv_row_stride(pad_amount: int) -> int:
    if pad_amount <= 0:
        return QK_HEAD_DIM
    return QK_HEAD_DIM + pad_amount * (QK_HEAD_DIM // KV_PAD_INTERVAL)


def _kv_row_offset(data_offset: int, pad_amount: int) -> int:
    if pad_amount <= 0:
        return data_offset
    return data_offset + pad_amount * (data_offset // KV_PAD_INTERVAL)


@flyc.jit
def launch_mla_prefill_sparse_fp8(
    ptr_q_nope: fx.Pointer,
    ptr_q_rope: fx.Pointer,
    ptr_kv_a: fx.Pointer,
    ptr_idx_a: fx.Pointer,
    ptr_kv_b: fx.Pointer,
    ptr_idx_b: fx.Pointer,
    ptr_valid_rows: fx.Pointer,
    ptr_indptr_a: fx.Pointer,
    ptr_indptr_b: fx.Pointer,
    ptr_topk_len_a: fx.Pointer,
    ptr_topk_len_b: fx.Pointer,
    ptr_q_scale: fx.Pointer,
    ptr_kv_scale_a: fx.Pointer,
    ptr_kv_scale_b: fx.Pointer,
    ptr_out: fx.Pointer,
    ptr_lse: fx.Pointer,
    M: fx.Int32,
    P_a: fx.Int32,
    P_b: fx.Int32,
    topk_a: fx.Int32,
    topk_b: fx.Int32,
    q_nope_stride_m: fx.Int64,
    q_nope_stride_h: fx.Int32,
    q_rope_stride_m: fx.Int64,
    q_rope_stride_h: fx.Int32,
    idx_a_stride_m: fx.Int64,
    idx_b_stride_m: fx.Int64,
    out_stride_m: fx.Int64,
    out_stride_h: fx.Int32,
    lse_stride_m: fx.Int64,
    lse_stride_h: fx.Int32,
    sm_scale: fx.Float32,
    num_q_heads: fx.Constexpr[int],
    kv_a_stride_n: fx.Constexpr[int],
    kv_b_stride_n: fx.Constexpr[int],
    q_is_fp8: fx.Constexpr[int],
    two_banks: fx.Constexpr[int],
    even_n: fx.Constexpr[int],
    has_valid_rows: fx.Constexpr[int],
    return_lse: fx.Constexpr[int],
    use_int16_idx: fx.Constexpr[int],
    num_waves: fx.Constexpr[int],
    pad_amount: fx.Constexpr[int],
    num_stages: fx.Constexpr[int],
    split_kv: fx.Constexpr[int],
    use_csr: fx.Constexpr[int] = 0,
    has_topk_len: fx.Constexpr[int] = 0,
    has_scales: fx.Constexpr[int] = 0,
    stream: fx.Stream = _DEFAULT_STREAM,
):
    assert num_q_heads > 0 and num_q_heads % HEADS_PER_GROUP == 0
    assert num_waves in (1, 2, 4)
    assert num_stages in (2, 3)
    assert pad_amount in (0, 16)
    assert split_kv in (0, 1)
    assert use_csr in (0, 1, 2, 3)
    assert has_topk_len in (0, 1, 2, 3)
    assert has_scales in (0, 1)

    csr_a = int(use_csr in (1, 2))
    csr_b = int(bool(two_banks) and (use_csr in (1, 3)))
    len_a = int((has_topk_len & 1) != 0)
    len_b = int(bool(two_banks) and ((has_topk_len & 2) != 0))
    assert not ((csr_a or csr_b or len_a or len_b) and even_n)

    block_threads = num_waves * WAVE_SIZE
    head_groups = num_q_heads // HEADS_PER_GROUP
    pv_d_tiles_per_wave = PV_D_TILES // num_waves

    kv_row_stride = _kv_row_stride(pad_amount)
    kv_pad_interval = KV_PAD_INTERVAL if pad_amount > 0 else 0
    nope_stage_bytes = KV_TILE_TOKENS * NOPE_ROW_STRIDE
    rope_stage_bytes = KV_TILE_TOKENS * ROPE_ROW_STRIDE
    stage_bytes = (
        (nope_stage_bytes + rope_stage_bytes)
        if split_kv
        else (KV_TILE_TOKENS * kv_row_stride)
    )
    lds_total_bytes = num_stages * stage_bytes

    gather_rows_per_op = 16 if use_int16_idx else 8
    gather_rows_per_wave = KV_TILE_TOKENS // num_waves
    tdm_groups_per_wave = gather_rows_per_wave // gather_rows_per_op
    index_bits = 16 if use_int16_idx else 32
    pv_load_depth = (
        pv_d_tiles_per_wave if num_waves == 1 else min(8, pv_d_tiles_per_wave)
    )
    same_kv_stride = int(kv_a_stride_n == kv_b_stride_n)

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def kernel(
        ptr_q_nope: fx.Pointer,
        ptr_q_rope: fx.Pointer,
        ptr_kv_a: fx.Pointer,
        ptr_idx_a: fx.Pointer,
        ptr_kv_b: fx.Pointer,
        ptr_idx_b: fx.Pointer,
        ptr_valid_rows: fx.Pointer,
        ptr_indptr_a: fx.Pointer,
        ptr_indptr_b: fx.Pointer,
        ptr_topk_len_a: fx.Pointer,
        ptr_topk_len_b: fx.Pointer,
        ptr_q_scale: fx.Pointer,
        ptr_kv_scale_a: fx.Pointer,
        ptr_kv_scale_b: fx.Pointer,
        ptr_out: fx.Pointer,
        ptr_lse: fx.Pointer,
        M: fx.Int32,
        P_a: fx.Int32,
        P_b: fx.Int32,
        topk_a: fx.Int32,
        topk_b: fx.Int32,
        q_nope_stride_m: fx.Int64,
        q_nope_stride_h: fx.Int32,
        q_rope_stride_m: fx.Int64,
        q_rope_stride_h: fx.Int32,
        idx_a_stride_m: fx.Int64,
        idx_b_stride_m: fx.Int64,
        out_stride_m: fx.Int64,
        out_stride_h: fx.Int32,
        lse_stride_m: fx.Int64,
        lse_stride_h: fx.Int32,
        sm_scale: fx.Float32,
    ):
        fm_no_inf = (
            fx.FastMathFlags.nnan
            | fx.FastMathFlags.nsz
            | fx.FastMathFlags.arcp
            | fx.FastMathFlags.contract
            | fx.FastMathFlags.afn
            | fx.FastMathFlags.reassoc
        )

        rocdl.disable_xdl_arb_stall()
        _instruction_prefetch(INSTRUCTION_PREFETCH_PAGES)

        arena = fx.SharedAllocator(static=True)
        lds_storage = arena.allocate(lds_total_bytes)
        lds_base = lds_storage._ptr
        lds_tile = fx.Tensor(
            fx.make_view(
                fx.recast_iter(fx.Int8, lds_base),
                fx.make_layout(lds_total_bytes, 1),
            )
        )
        lds_b128_layout = fx.make_layout(4, 1)
        lds_b128_atom = fx.make_copy_atom(fx.UniversalCopy(128), fx.Int32)
        lds_i32x4_ty = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=fx.AddressSpace.Shared,
            alignment=16,
        )
        lds_bytes_ty = fx.PointerType.get(
            elem_ty=fx.Int8.ir_type,
            address_space=fx.AddressSpace.Shared,
            alignment=16,
        )

        def lds_address(byte_offset):
            address = fx.Int32(fx.ptrtoint(lds_base)) + byte_offset
            return fx.inttoptr(lds_bytes_ty, address)

        def lds_load_b128_at(base, byte_offset):
            rmem = fx.make_rmem_tensor(lds_b128_layout, fx.Int32)
            view = fx.Tensor(
                fx.make_view(
                    fx.recast_iter(lds_i32x4_ty, fx.add_offset(base, byte_offset)),
                    lds_b128_layout,
                )
            )
            fx.copy(lds_b128_atom, view, rmem)
            return rmem.load()

        def lds_store_b128_at(base, byte_offset, vec_i32x4):
            rmem = fx.make_rmem_tensor(lds_b128_layout, fx.Int32)
            rmem.store(vec_i32x4)
            view = fx.Tensor(
                fx.make_view(
                    fx.recast_iter(lds_i32x4_ty, fx.add_offset(base, byte_offset)),
                    lds_b128_layout,
                )
            )
            fx.copy(lds_b128_atom, rmem, view)

        t = fx.block_idx.x
        h_group = fx.block_idx.y
        h_base = h_group * HEADS_PER_GROUP

        tid = fx.thread_idx.x
        if const_expr(num_waves == 1):
            wave_id = fx.Int32(0)
        else:
            wave_id = fx.Int32(rocdl.readfirstlane(T.i32, tid >> 5))
        lane_id = tid & (WAVE_SIZE - 1)
        head_in_wave = lane_id & (HEADS_PER_GROUP - 1)
        lane_half = lane_id >> 4

        # ------------------------------------------------------------------
        # Load Q_nope [16, 512] and Q_rope [16, 64], quantize if BF16
        # ------------------------------------------------------------------
        q_elem_bytes = 1 if const_expr(q_is_fp8) else 2
        q_nope_base_addr = (
            fx.Int64(fx.ptrtoint(ptr_q_nope))
            + (
                fx.Int64(t) * q_nope_stride_m
                + fx.Int64(h_base) * fx.Int64(q_nope_stride_h)
            )
            * q_elem_bytes
        )
        q_rope_base_addr = (
            fx.Int64(fx.ptrtoint(ptr_q_rope))
            + (
                fx.Int64(t) * q_rope_stride_m
                + fx.Int64(h_base) * fx.Int64(q_rope_stride_h)
            )
            * q_elem_bytes
        )
        q_nope_rsrc = buffer_ops.create_buffer_resource_from_addr(q_nope_base_addr)
        q_rope_rsrc = buffer_ops.create_buffer_resource_from_addr(q_rope_base_addr)

        i32_v4_ty = T.vec(4, T.i32)
        zero_i32_ir = fx.Int32(0).ir_value()
        aux_zero_attr = buffer_ops.ir.IntegerAttr.get(
            buffer_ops.ir.IntegerType.get_signless(32), 0
        )

        def buf_load_b128_bytes(rsrc, byte_off_ir):
            return Vec(
                rocdl.raw_ptr_buffer_load(
                    i32_v4_ty,
                    rsrc,
                    buffer_ops._unwrap_value(byte_off_ir),
                    zero_i32_ir,
                    aux=aux_zero_attr,
                )
            )

        def buf_store_b128_bytes(vec4, rsrc, byte_off_ir):
            rocdl.raw_ptr_buffer_store(
                buffer_ops._unwrap_value(vec4),
                rsrc,
                buffer_ops._unwrap_value(byte_off_ir),
                zero_i32_ir,
                aux=aux_zero_attr,
            )

        if const_expr(q_is_fp8):
            qn_lane_bytes = head_in_wave * q_nope_stride_h + lane_half * 16
            qr_lane_bytes = head_in_wave * q_rope_stride_h + lane_half * 16

            q_nope_operands = []
            for fragment in range_constexpr(Q_NOPE_FRAGMENT_COUNT):
                chunks = [
                    buf_load_b128_bytes(
                        q_nope_rsrc,
                        _add_nuw_i32(qn_lane_bytes, (fragment * 32 + chunk * 8) * 4),
                    )
                    for chunk in range_constexpr(4)
                ]
                q_nope_operands.append(
                    _rmem_i32(Q_NOPE_FRAGMENT_DWORDS, _concat_wmma_operand(chunks))
                )
            qr_chunks = [
                buf_load_b128_bytes(
                    q_rope_rsrc,
                    _add_nuw_i32(qr_lane_bytes, (chunk * 8) * 4),
                )
                for chunk in range_constexpr(2)
            ]
            q_rope_operand = _rmem_i32(
                Q_ROPE_FRAGMENT_DWORDS, _concat_wmma_operand_k64(qr_chunks)
            )
            score_scale_log2e = sm_scale * fx.Float32(LOG2E)
        else:
            # Coalesced BF16 Q_nope load across all 32 lanes staged via free LDS
            # [16, 1040B]; retain compact BF16 words across amax reduction so
            # Q quantization never exceeds 512 VGPRs alongside dual-bank state.
            q_lds_row_stride = 1040
            q_heads_per_wave = HEADS_PER_GROUP // num_waves
            qn_stride_h_bytes = q_nope_stride_h << fx.Int32(1)
            qn_lane_b = lane_id << fx.Int32(4)
            qn_wave_h_base = wave_id * q_heads_per_wave

            qn_offs_lo = []
            qn_offs_hi = []
            for h_local in range_constexpr(q_heads_per_wave):
                h_off = (
                    qn_lane_b + (qn_wave_h_base + fx.Int32(h_local)) * qn_stride_h_bytes
                )
                qn_offs_lo.append(h_off)
                qn_offs_hi.append(_add_nuw_i32(h_off, 512))

            qr_lane_bytes = (
                head_in_wave * q_rope_stride_h + lane_half * 16
            ) << fx.Int32(1)
            qr_offs = [
                _add_nuw_i32(qr_lane_bytes, (chunk * 16 + sub * 4) * 4)
                for chunk in range_constexpr(2)
                for sub in range_constexpr(2)
            ]
            rocdl.sched_barrier(0)

            qn_raw_burst = []
            for h_local in range_constexpr(q_heads_per_wave):
                qn_raw_burst.append(
                    buf_load_b128_bytes(q_nope_rsrc, qn_offs_lo[h_local])
                )
                qn_raw_burst.append(
                    buf_load_b128_bytes(q_nope_rsrc, qn_offs_hi[h_local])
                )
            qr_raw_burst = [
                buf_load_b128_bytes(q_rope_rsrc, qr_offs[idx])
                for idx in range_constexpr(4)
            ]

            q_wr_base = lds_address(qn_wave_h_base * q_lds_row_stride + qn_lane_b)
            for h_local in range_constexpr(q_heads_per_wave):
                row_off = h_local * q_lds_row_stride
                lds_store_b128_at(q_wr_base, row_off, qn_raw_burst[h_local * 2])
                lds_store_b128_at(
                    q_wr_base, row_off + 512, qn_raw_burst[h_local * 2 + 1]
                )

            if const_expr(num_waves > 1):
                rocdl.s_wait_dscnt(0)
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)

            q_rd_base = lds_address(head_in_wave * q_lds_row_stride + lane_half * 32)
            qn_raw_vecs = []
            local_amax = fx.Float32(0.0)
            for fragment in range_constexpr(Q_NOPE_FRAGMENT_COUNT):
                frag_vecs = []
                for chunk in range_constexpr(4):
                    pair = []
                    for sub in range_constexpr(2):
                        raw = Vec(
                            lds_load_b128_at(
                                q_rd_base,
                                (fragment * 64 + chunk * 16 + sub * 4) * 4,
                            )
                        )
                        pair.append(raw)
                        f8 = raw.bitcast(fx.BFloat16).to(fx.Float32)
                        with fx.fastmath(fm_no_inf):
                            for k in range_constexpr(8):
                                local_amax = local_amax.maximumf(fmath.absf(f8[k]))
                    frag_vecs.append(pair)
                qn_raw_vecs.append(frag_vecs)

            for idx in range_constexpr(4):
                f8 = qr_raw_burst[idx].bitcast(fx.BFloat16).to(fx.Float32)
                with fx.fastmath(fm_no_inf):
                    for k in range_constexpr(8):
                        local_amax = local_amax.maximumf(fmath.absf(f8[k]))

            if const_expr(num_waves > 1):
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)

            with fx.fastmath(fm_no_inf):
                head_amax = local_amax.maximumf(_xor16_f32(local_amax)).maximumf(
                    fx.Float32(1e-12)
                )
                q_descale = head_amax * fx.Float32(INV_FP8_E4M3_MAX)
                q_inv_scale = fx.Float32(FP8_E4M3_MAX) * fx.Float32(
                    rocdl.rcp(T.f32, head_amax.ir_value())
                )
                score_scale_log2e = sm_scale * q_descale * fx.Float32(LOG2E)

            fp8_hi = fx.Float32(FP8_E4M3_MAX)
            fp8_lo = fx.Float32(-FP8_E4M3_MAX)
            one_f32 = fx.Float32(1.0)

            def quantize_raw_bf16(raw_vec4):
                vec_f8 = raw_vec4.bitcast(fx.BFloat16).to(fx.Float32)
                with fx.fastmath(fm_no_inf):
                    scaled = vec_f8 * q_inv_scale
                    clamped = Vec.from_elements(
                        [
                            scaled[k].maximumf(fp8_lo).minimumf(fp8_hi)
                            for k in range_constexpr(8)
                        ],
                        fx.Float32,
                    )
                return Vec(
                    rocdl.cvt_scalef32_pk8_fp8_f32(
                        T.vec(2, T.i32),
                        clamped.ir_value(),
                        one_f32.ir_value(),
                    )
                )

            q_nope_operands = []
            for fragment in range_constexpr(Q_NOPE_FRAGMENT_COUNT):
                chunks = []
                for chunk in range_constexpr(4):
                    lo = quantize_raw_bf16(qn_raw_vecs[fragment][chunk][0])
                    hi = quantize_raw_bf16(qn_raw_vecs[fragment][chunk][1])
                    chunks.append(lo.shuffle(hi, [0, 1, 2, 3]))
                q_nope_operands.append(
                    _rmem_i32(Q_NOPE_FRAGMENT_DWORDS, _concat_wmma_operand(chunks))
                )

            qr_chunks = []
            for chunk in range_constexpr(2):
                lo = quantize_raw_bf16(qr_raw_burst[chunk * 2])
                hi = quantize_raw_bf16(qr_raw_burst[chunk * 2 + 1])
                qr_chunks.append(lo.shuffle(hi, [0, 1, 2, 3]))
            q_rope_operand = _rmem_i32(
                Q_ROPE_FRAGMENT_DWORDS, _concat_wmma_operand_k64(qr_chunks)
            )

        if const_expr(has_scales):
            if const_expr(q_is_fp8):
                q_s = fx.Float32(1.0)
                if fx.Int64(fx.ptrtoint(ptr_q_scale)) != fx.Int64(0):
                    q_s = fx.Float32(ptr_q_scale[fx.Int32(0)])
                with fx.fastmath(fm_no_inf):
                    score_scale_log2e = score_scale_log2e * q_s

            kv_s_a = fx.Float32(1.0)
            if fx.Int64(fx.ptrtoint(ptr_kv_scale_a)) != fx.Int64(0):
                kv_s_a = fx.Float32(ptr_kv_scale_a[fx.Int32(0)])
            with fx.fastmath(fm_no_inf):
                score_scale_log2e_a = score_scale_log2e * kv_s_a

            if const_expr(two_banks):
                kv_s_b = fx.Float32(1.0)
                if fx.Int64(fx.ptrtoint(ptr_kv_scale_b)) != fx.Int64(0):
                    kv_s_b = fx.Float32(ptr_kv_scale_b[fx.Int32(0)])
                with fx.fastmath(fm_no_inf):
                    score_scale_log2e_b = score_scale_log2e * kv_s_b
        else:
            score_scale_log2e_a = score_scale_log2e

        rocdl.sched_barrier(0)

        qk_wmma_k128 = make_fp8_wmma_atom(128)
        qk_wmma_k64 = make_fp8_wmma_atom(64)

        # ------------------------------------------------------------------
        # LDS addressing helpers for K (ds_load_b128) and V (ds_load_tr8_b64)
        # ------------------------------------------------------------------
        v_row = (lane_id >> 3) * 4 + (lane_id & 3)
        v_col = ((lane_id & 7) >> 2) * 8

        def k_tile_bases(stage):
            stage_off = stage * stage_bytes
            if const_expr(split_kv):
                nope_bases = [
                    lds_address(
                        stage_off
                        + (n_tile * 16 + head_in_wave) * NOPE_ROW_STRIDE
                        + lane_half * 16
                    )
                    for n_tile in range_constexpr(KV_N_TILES)
                ]
                rope_bases = [
                    lds_address(
                        stage_off
                        + nope_stage_bytes
                        + (n_tile * 16 + head_in_wave) * ROPE_ROW_STRIDE
                        + lane_half * 16
                    )
                    for n_tile in range_constexpr(KV_N_TILES)
                ]
                return nope_bases, rope_bases
            bases = [
                lds_address(
                    stage_off
                    + (n_tile * 16 + head_in_wave) * kv_row_stride
                    + lane_half * 16
                )
                for n_tile in range_constexpr(KV_N_TILES)
            ]
            return bases, bases

        def v_tile_bases(stage):
            stage_off = stage * stage_bytes
            row_stride = NOPE_ROW_STRIDE if const_expr(split_kv) else kv_row_stride
            return [
                lds_address(stage_off + (token_tile * 16 + v_row) * row_stride + v_col)
                for token_tile in range_constexpr(KV_N_TILES)
            ]

        def load_k_nope_one(nope_bases, fragment, n_tile):
            return [
                Vec(
                    lds_load_b128_at(
                        nope_bases[n_tile],
                        const_expr(
                            (fragment * 128 + chunk * 32)
                            if split_kv
                            else _kv_row_offset(fragment * 128 + chunk * 32, pad_amount)
                        ),
                    )
                )
                for chunk in range_constexpr(4)
            ]

        def load_k_rope_one(rope_bases, n_tile):
            return [
                Vec(
                    lds_load_b128_at(
                        rope_bases[n_tile],
                        const_expr(
                            (chunk * 32)
                            if split_kv
                            else _kv_row_offset(
                                QK_NOPE_HEAD_DIM + chunk * 32, pad_amount
                            )
                        ),
                    )
                )
                for chunk in range_constexpr(2)
            ]

        def load_v_operand(v_bases, d_tile):
            global_d_tile = wave_id * pv_d_tiles_per_wave + d_tile
            v_data_offset = global_d_tile * 16
            if const_expr((not split_kv) and (pad_amount > 0)):
                v_padded_offset = (
                    v_data_offset + (v_data_offset // KV_PAD_INTERVAL) * pad_amount
                )
            else:
                v_padded_offset = v_data_offset
            chunks = [
                Vec(
                    rocdl.ds_load_tr8_b64(
                        T.vec(2, T.i32),
                        fx.add_offset(v_bases[token_tile], v_padded_offset).llvm_ptr,
                    )
                )
                for token_tile in range_constexpr(KV_N_TILES)
            ]
            return _concat_ds_tr8_b64(chunks)

        def compute_qk(stage):
            # Fragment-outer, N-tile-inner schedule with 2-step sliding LDS
            # prefetch (48 K VGPRs peak vs 128, keeping wave VGPRs <= 512) and
            # 4 independent WMMA accumulators (zero same-accumulator RAW stalls).
            nope_bases, rope_bases = k_tile_bases(stage)
            zero_qk = fx.full(QK_ACC_DWORDS, 0.0, fx.Float32)
            acc_qks = []
            for _ in range_constexpr(KV_N_TILES):
                acc = fx.make_rmem_tensor(QK_ACC_DWORDS, fx.Float32)
                acc.store(zero_qk)
                acc_qks.append(acc)

            total_nope_steps = Q_NOPE_FRAGMENT_COUNT * KV_N_TILES
            qk_pf_depth = 2
            staged_nope = {
                s: load_k_nope_one(nope_bases, s // KV_N_TILES, s % KV_N_TILES)
                for s in range_constexpr(qk_pf_depth)
            }
            staged_rope = {}
            for step in range_constexpr(total_nope_steps):
                frag = step // KV_N_TILES
                n_tile = step % KV_N_TILES
                pf_step = step + qk_pf_depth
                if const_expr(pf_step < total_nope_steps):
                    staged_nope[pf_step] = load_k_nope_one(
                        nope_bases, pf_step // KV_N_TILES, pf_step % KV_N_TILES
                    )
                else:
                    r_idx = (pf_step - total_nope_steps) * 2
                    staged_rope[r_idx] = load_k_rope_one(rope_bases, r_idx)
                    staged_rope[r_idx + 1] = load_k_rope_one(rope_bases, r_idx + 1)

                k_operand = _rmem_i32(
                    Q_NOPE_FRAGMENT_DWORDS,
                    _concat_wmma_operand(staged_nope.pop(step)),
                )
                fx.gemm(
                    qk_wmma_k128,
                    acc_qks[n_tile],
                    k_operand,
                    q_nope_operands[frag],
                    acc_qks[n_tile],
                )

            for n_tile in range_constexpr(KV_N_TILES):
                k_rope_operand = _rmem_i32(
                    Q_ROPE_FRAGMENT_DWORDS,
                    _concat_wmma_operand_k64(staged_rope.pop(n_tile)),
                )
                fx.gemm(
                    qk_wmma_k64,
                    acc_qks[n_tile],
                    k_rope_operand,
                    q_rope_operand,
                    acc_qks[n_tile],
                )
            return [
                Vec(acc_qks[n_tile].load()) for n_tile in range_constexpr(KV_N_TILES)
            ]

        def pack_attn(r_max, r_sum, r_outs):
            return [r_max, r_sum] + list(r_outs)

        def unpack_attn(state):
            r_max = fx.Float32(state[0])
            r_sum = fx.Float32(state[1])
            r_outs = [Vec(state[2 + i]) for i in range_constexpr(pv_d_tiles_per_wave)]
            return r_max, r_sum, r_outs

        def pack_loop(
            r_max, r_sum, r_outs, stage, me, mo, p1a, p1b, p2a, p2b, p3a, p3b
        ):
            return (
                [r_max, r_sum]
                + list(r_outs)
                + [stage, me, mo, p1a, p1b, p2a, p2b, p3a, p3b]
            )

        def unpack_loop(state):
            r_max = fx.Float32(state[0])
            r_sum = fx.Float32(state[1])
            r_outs = [Vec(state[2 + i]) for i in range_constexpr(pv_d_tiles_per_wave)]
            base = 2 + pv_d_tiles_per_wave
            stage = fx.Int32(state[base])
            me = fx.Int32(state[base + 1])
            mo = fx.Int32(state[base + 2])
            p1a = fx.Int32(state[base + 3])
            p1b = fx.Int32(state[base + 4])
            p2a = fx.Int32(state[base + 5])
            p2b = fx.Int32(state[base + 6])
            p3a = fx.Int32(state[base + 7])
            p3b = fx.Int32(state[base + 8])
            return r_max, r_sum, r_outs, stage, me, mo, p1a, p1b, p2a, p2b, p3a, p3b

        zero_out = fx.full(PV_ACC_DWORDS, 0.0, fx.Float32)

        def clear_masked_v_rows(stage, mask_even, mask_odd):
            # Mixed tiles redirect masked lanes to an in-tile valid row in
            # issue_tile_from_indices, so LDS V-clearing only runs on completely
            # masked 64-key tiles (zero overhead on dense or partial-mask tiles).
            if (mask_even | mask_odd) == fx.Int32(0):
                zero_v4 = fx.full(4, 0, fx.Int32)
                v_clear_stride = (
                    NOPE_ROW_STRIDE if const_expr(split_kv) else kv_row_stride
                )
                stage_off = stage * stage_bytes
                clr_base = lds_address(stage_off + (lane_id << fx.Int32(4)))
                if const_expr((not split_kv) and (pad_amount > 0)):
                    clr_base_hi = lds_address(
                        stage_off + 512 + ((lane_id & fx.Int32(7)) << fx.Int32(4))
                    )
                for row_byte_off in range(
                    wave_id * fx.Int32(v_clear_stride),
                    fx.Int32(KV_TILE_TOKENS * v_clear_stride),
                    fx.Int32(num_waves * v_clear_stride),
                ):
                    lds_store_b128_at(clr_base, row_byte_off, zero_v4)
                    if const_expr((not split_kv) and (pad_amount > 0)):
                        lds_store_b128_at(clr_base_hi, row_byte_off, zero_v4)
                rocdl.s_wait_dscnt(0)
                if const_expr(num_waves > 1):
                    rocdl.s_barrier_signal(-1)
                    rocdl.s_barrier_wait(-1)

        def softmax_and_pv(
            stage,
            mask_even,
            mask_odd,
            attn_state,
            cur_score_scale,
            cur_kv_scale=None,
        ):
            running_max, running_sum, running_outs = unpack_attn(attn_state)
            qk_accs = compute_qk(stage)

            negative_inf = fx.Float32(float("-inf"))
            # Scale before masking to -inf so cur_score_scale == 0.0 never
            # evaluates -inf * 0.0 = NaN and masked NaN K lanes are discarded.
            my_even = (lane_half == fx.Int32(0)).select(
                mask_even, mask_even.shrui(fx.Int32(4))
            )
            my_odd = (lane_half == fx.Int32(0)).select(
                mask_odd, mask_odd.shrui(fx.Int32(4))
            )
            masked_vecs = []
            for n_tile in range_constexpr(KV_N_TILES):
                scaled_qk = qk_accs[n_tile] * cur_score_scale
                t_scores = []
                for i in range_constexpr(QK_ACC_DWORDS):
                    bit = 1 << (n_tile * 8 + (i >> 1))
                    m_word = my_even if const_expr((i & 1) == 0) else my_odd
                    is_v = (m_word & fx.Int32(bit)) != fx.Int32(0)
                    t_scores.append(is_v.select(scaled_qk[i], negative_inf))
                masked_vecs.append(Vec.from_elements(t_scores, fx.Float32))
            qk_accs = masked_vecs

            # Hoist initial V ds_load_tr8_b64 burst above unified softmax so LDS
            # latency drains under exp2/FMA and v_pk_mul_f32 interleaves with exp2.
            v_bases = v_tile_bases(stage)
            staged_v = {
                d_tile: load_v_operand(v_bases, d_tile)
                for d_tile in range_constexpr(pv_load_depth)
            }

            partial_maxes = []
            for n_tile in range_constexpr(KV_N_TILES):
                tm = qk_accs[n_tile][0]
                for i in range_constexpr(1, QK_ACC_DWORDS):
                    tm = tm.maximumf(qk_accs[n_tile][i])
                partial_maxes.append(tm)

            local_max = partial_maxes[0]
            for n_tile in range_constexpr(1, KV_N_TILES):
                local_max = local_max.maximumf(partial_maxes[n_tile])
            tile_max = local_max.maximumf(_xor16_f32(local_max))

            new_max = running_max.maximumf(tile_max)
            new_max_safe = (new_max == negative_inf).select(fx.Float32(0.0), new_max)
            alpha = fx.Float32(
                rocdl.exp2(T.f32, (running_max - new_max_safe).ir_value())
            )
            neg_new_max = fx.Float32(0.0) - new_max_safe

            packed_words = []
            sum_vec = fx.full(QK_ACC_DWORDS, 0.0, fx.Float32)
            for n_tile in range_constexpr(KV_N_TILES):
                with fx.fastmath(fm_no_inf):
                    arg_v = qk_accs[n_tile] + neg_new_max
                probs = [
                    fx.Float32(rocdl.exp2(T.f32, arg_v[i].ir_value()))
                    for i in range_constexpr(QK_ACC_DWORDS)
                ]
                p_vec = Vec.from_elements(probs, fx.Float32)
                with fx.fastmath(fm_no_inf):
                    sum_vec = p_vec if n_tile == 0 else sum_vec + p_vec
                pair = Vec(
                    rocdl.cvt_scalef32_pk8_fp8_f32(
                        T.vec(2, T.i32),
                        p_vec.ir_value(),
                        fx.Float32(INV_P_SCALE).ir_value(),
                    )
                )
                packed_words.extend([pair[0], pair[1]])

            local_sum = fx.Float32(0.0)
            with fx.fastmath(fm_no_inf):
                for i in range_constexpr(QK_ACC_DWORDS):
                    local_sum = local_sum + sum_vec[i]
                new_sum = running_sum * alpha + local_sum

            p_operand = _rmem_i32(
                PACKED_PROB_WORDS, Vec.from_elements(packed_words, fx.Int32)
            )
            if const_expr(has_scales and two_banks):
                eff_kv_scale = ((mask_even | mask_odd) != fx.Int32(0)).select(
                    cur_kv_scale, fx.Float32(0.0)
                )
            updated_outs = []
            for d_tile in range_constexpr(pv_d_tiles_per_wave):
                prefetch_tile = d_tile + pv_load_depth
                if const_expr(prefetch_tile < pv_d_tiles_per_wave):
                    staged_v[prefetch_tile] = load_v_operand(v_bases, prefetch_tile)
                v_operand = _rmem_i32(PV_ACC_DWORDS, staged_v.pop(d_tile))
                if const_expr(has_scales and two_banks):
                    acc_pv = fx.make_rmem_tensor(PV_ACC_DWORDS, fx.Float32)
                    acc_pv.store(zero_out)
                    fx.gemm(qk_wmma_k64, acc_pv, v_operand, p_operand, acc_pv)
                    tile_pv = Vec(acc_pv.load())
                    with fx.fastmath(fm_no_inf):
                        updated_outs.append(
                            running_outs[d_tile] * alpha + tile_pv * eff_kv_scale
                        )
                else:
                    with fx.fastmath(fm_no_inf):
                        scaled_acc = running_outs[d_tile] * alpha
                    acc_pv = fx.make_rmem_tensor(PV_ACC_DWORDS, fx.Float32)
                    acc_pv.store(scaled_acc)
                    fx.gemm(qk_wmma_k64, acc_pv, v_operand, p_operand, acc_pv)
                    updated_outs.append(Vec(acc_pv.load()))

            return pack_attn(new_max, new_sum, updated_outs)

        # ------------------------------------------------------------------
        # Unified online softmax & tile pipeline across Bank A (+ Bank B)
        # ------------------------------------------------------------------
        attn_state = pack_attn(
            fx.Float32(float("-inf")),
            fx.Float32(0.0),
            [zero_out for _ in range_constexpr(pv_d_tiles_per_wave)],
        )

        kv_a_addr = fx.Int64(fx.ptrtoint(ptr_kv_a))
        if const_expr(csr_a):
            start_a = fx.Int32(ptr_indptr_a[t])
            end_a = fx.Int32(ptr_indptr_a[t + fx.Int32(1)])
            raw_len_a = end_a - start_a
            row_topk_a = (raw_len_a > fx.Int32(0)).select(raw_len_a, fx.Int32(0))
            idx_a_row_addr = fx.Int64(fx.ptrtoint(ptr_idx_a)) + fx.Int64(start_a) * 4
        else:
            row_topk_a = topk_a
            idx_a_row_addr = (
                fx.Int64(fx.ptrtoint(ptr_idx_a)) + fx.Int64(t) * idx_a_stride_m * 4
            )
        if const_expr(len_a):
            tl_a = fx.Int32(ptr_topk_len_a[t])
            tl_a = (tl_a > fx.Int32(0)).select(tl_a, fx.Int32(0))
            row_topk_a = (tl_a < row_topk_a).select(tl_a, row_topk_a)
        nt_a = (row_topk_a + fx.Int32(KV_TILE_TOKENS - 1)) // fx.Int32(KV_TILE_TOKENS)

        if const_expr(two_banks):
            kv_b_addr = fx.Int64(fx.ptrtoint(ptr_kv_b))
            if const_expr(csr_b):
                start_b = fx.Int32(ptr_indptr_b[t])
                end_b = fx.Int32(ptr_indptr_b[t + fx.Int32(1)])
                raw_len_b = end_b - start_b
                row_topk_b = (raw_len_b > fx.Int32(0)).select(raw_len_b, fx.Int32(0))
                idx_b_row_addr = (
                    fx.Int64(fx.ptrtoint(ptr_idx_b)) + fx.Int64(start_b) * 4
                )
            else:
                row_topk_b = topk_b
                idx_b_row_addr = (
                    fx.Int64(fx.ptrtoint(ptr_idx_b)) + fx.Int64(t) * idx_b_stride_m * 4
                )
            if const_expr(len_b):
                tl_b = fx.Int32(ptr_topk_len_b[t])
                tl_b = (tl_b > fx.Int32(0)).select(tl_b, fx.Int32(0))
                row_topk_b = (tl_b < row_topk_b).select(tl_b, row_topk_b)
            nt_b = (row_topk_b + fx.Int32(KV_TILE_TOKENS - 1)) // fx.Int32(
                KV_TILE_TOKENS
            )
            total_nt = nt_a + nt_b
        else:
            total_nt = nt_a

        i8_glb_ty = fx.PointerType.get(
            elem_ty=fx.Int8.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=1,
        )

        if const_expr(has_valid_rows):
            vr_byte = fx.Int32(ptr_valid_rows[t])
            row_ok = vr_byte != fx.Int32(0)
            run_kv = (total_nt > fx.Int32(0)) & row_ok
        else:
            run_kv = total_nt > fx.Int32(0)

        if run_kv:
            nt_m1 = total_nt - fx.Int32(1)
            fb_a = fx.Int32(rocdl.readfirstlane(T.i32, t % P_a))
            if const_expr(two_banks):
                fb_b = fx.Int32(rocdl.readfirstlane(T.i32, t % P_b))
                # RDNA raw buffer loads disable HW OOB checking, so redirect
                # empty-bank prefetch addresses to the non-empty bank.
                idx_a_safe_addr = (row_topk_a > fx.Int32(0)).select(
                    idx_a_row_addr, idx_b_row_addr
                )
                idx_b_safe_addr = (row_topk_b > fx.Int32(0)).select(
                    idx_b_row_addr, idx_a_row_addr
                )
            else:
                idx_a_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    idx_a_row_addr,
                    num_records_bytes=fx.Int64(row_topk_a) * 4,
                )

            zero_indices = [fx.Int32(0) for _ in range_constexpr(gather_rows_per_op)]

            def make_bank_descs(cur_ptr_kv, cur_P, cur_stride_i32):
                if const_expr(split_kv):
                    kv_nope_pages = fx.Tensor(
                        fx.make_view(cur_ptr_kv, fx.make_layout(QK_NOPE_HEAD_DIM, 1))
                    )
                    kv_rope_pages = fx.Tensor(
                        fx.make_view(
                            fx.add_offset(cur_ptr_kv, QK_NOPE_HEAD_DIM),
                            fx.make_layout(QK_ROPE_HEAD_DIM, 1),
                        )
                    )
                    nope_tpl = make_tensor_gather_descriptor(
                        global_ptr=kv_nope_pages,
                        lds_memref=lds_tile,
                        row_indices=zero_indices,
                        row_width=QK_NOPE_HEAD_DIM,
                        tensor_dim0=QK_NOPE_HEAD_DIM,
                        tensor_dim1=cur_P,
                        stride=kv_a_stride_n,
                        elem_bytes=1,
                        pad_interval=QK_NOPE_HEAD_DIM,
                        pad_amount=16,
                        index_size=index_bits,
                        gather_tile_dim1=gather_rows_per_op,
                        lds_byte_offset=fx.Index(0),
                    )
                    rope_tpl = make_tensor_gather_descriptor(
                        global_ptr=kv_rope_pages,
                        lds_memref=lds_tile,
                        row_indices=zero_indices,
                        row_width=QK_ROPE_HEAD_DIM,
                        tensor_dim0=QK_ROPE_HEAD_DIM,
                        tensor_dim1=cur_P,
                        stride=kv_a_stride_n,
                        elem_bytes=1,
                        pad_interval=QK_ROPE_HEAD_DIM,
                        pad_amount=16,
                        index_size=index_bits,
                        gather_tile_dim1=gather_rows_per_op,
                        lds_byte_offset=fx.Index(0),
                    )
                    dg1_n = nope_tpl.dgroup1
                    dg1_r = rope_tpl.dgroup1
                    if const_expr(two_banks and (not same_kv_stride)):
                        vn = Vec(dg1_n)
                        vr = Vec(dg1_r)
                        dg1_n = Vec.from_elements(
                            [
                                vn[0],
                                vn[1],
                                vn[2],
                                vn[3],
                                vn[4],
                                cur_stride_i32,
                                vn[6],
                                vn[7],
                            ],
                            fx.Int32,
                        ).ir_value()
                        dg1_r = Vec.from_elements(
                            [
                                vr[0],
                                vr[1],
                                vr[2],
                                vr[3],
                                vr[4],
                                cur_stride_i32,
                                vr[6],
                                vr[7],
                            ],
                            fx.Int32,
                        ).ir_value()
                    return kv_nope_pages, kv_rope_pages, dg1_n, dg1_r
                kv_pages = fx.Tensor(
                    fx.make_view(cur_ptr_kv, fx.make_layout(QK_HEAD_DIM, 1))
                )
                kv_tpl = make_tensor_gather_descriptor(
                    global_ptr=kv_pages,
                    lds_memref=lds_tile,
                    row_indices=zero_indices,
                    row_width=QK_HEAD_DIM,
                    tensor_dim0=QK_HEAD_DIM,
                    tensor_dim1=cur_P,
                    stride=kv_a_stride_n,
                    elem_bytes=1,
                    pad_interval=kv_pad_interval,
                    pad_amount=pad_amount,
                    index_size=index_bits,
                    gather_tile_dim1=gather_rows_per_op,
                    lds_byte_offset=fx.Index(0),
                )
                dg1 = kv_tpl.dgroup1
                if const_expr(two_banks and (not same_kv_stride)):
                    vk = Vec(dg1)
                    dg1 = Vec.from_elements(
                        [
                            vk[0],
                            vk[1],
                            vk[2],
                            vk[3],
                            vk[4],
                            cur_stride_i32,
                            vk[6],
                            vk[7],
                        ],
                        fx.Int32,
                    ).ir_value()
                return kv_pages, None, dg1, None

            if const_expr(not two_banks):
                hoisted_descs = make_bank_descs(ptr_kv_a, P_a, fx.Int32(kv_a_stride_n))

            idx_lane_off = lane_id << fx.Int32(1)
            idx_lane_bytes = lane_id << fx.Int32(3)
            i32_v2_ty = T.vec(2, T.i32)

            def load_tile_indices(req_tile):
                # Clamp speculative prefetches to [0, total_nt - 1] before bank
                # dispatch so empty Bank B (nt_b == 0) is never selected and
                # even_n loads never read past the last valid tile.
                safe_tile = (req_tile < nt_m1).select(req_tile, nt_m1)
                if const_expr(two_banks):
                    in_a = safe_tile < nt_a
                    local_tile = in_a.select(safe_tile, safe_tile - nt_a)
                    cur_idx_addr = in_a.select(idx_a_safe_addr, idx_b_safe_addr)
                    cur_topk = in_a.select(row_topk_a, row_topk_b)
                    cur_rsrc = buffer_ops.create_buffer_resource_from_addr(
                        cur_idx_addr,
                        num_records_bytes=fx.Int64(cur_topk) * 4,
                    )
                    soff_bytes = local_tile << fx.Int32(8)
                else:
                    local_tile = safe_tile
                    cur_topk = row_topk_a
                    cur_rsrc = idx_a_rsrc
                    soff_bytes = safe_tile << fx.Int32(8)

                if const_expr(even_n):
                    pair = Vec(
                        rocdl.raw_ptr_buffer_load(
                            i32_v2_ty,
                            cur_rsrc,
                            buffer_ops._unwrap_value(idx_lane_bytes),
                            buffer_ops._unwrap_value(soff_bytes),
                            aux=aux_zero_attr,
                        )
                    )
                    return fx.Int32(pair[0]), fx.Int32(pair[1])

                col_a = (local_tile << fx.Int32(6)) + idx_lane_off
                col_b = col_a + fx.Int32(1)
                off_a = (col_a < cur_topk).select(col_a << fx.Int32(2), fx.Int32(0))
                off_b = (col_b < cur_topk).select(col_b << fx.Int32(2), fx.Int32(0))
                idx_a = fx.Int32(
                    rocdl.raw_ptr_buffer_load(
                        T.i32,
                        cur_rsrc,
                        buffer_ops._unwrap_value(off_a),
                        zero_i32_ir,
                        aux=aux_zero_attr,
                    )
                )
                idx_b = fx.Int32(
                    rocdl.raw_ptr_buffer_load(
                        T.i32,
                        cur_rsrc,
                        buffer_ops._unwrap_value(off_b),
                        zero_i32_ir,
                        aux=aux_zero_attr,
                    )
                )
                return idx_a, idx_b

            def issue_tile_from_indices(idx_a, idx_b, global_tile, stage):
                if const_expr(two_banks):
                    in_a = global_tile < nt_a
                    local_tile = in_a.select(global_tile, global_tile - nt_a)
                    cur_topk = in_a.select(row_topk_a, row_topk_b)
                    fallback_row = in_a.select(fb_a, fb_b)
                    cur_kv_addr = in_a.select(kv_a_addr, kv_b_addr)
                    cur_P = in_a.select(P_a, P_b)
                    cur_stride = (
                        fx.Int32(kv_a_stride_n)
                        if const_expr(same_kv_stride)
                        else in_a.select(
                            fx.Int32(kv_a_stride_n), fx.Int32(kv_b_stride_n)
                        )
                    )
                    p0, p1, dg1_0, dg1_1 = make_bank_descs(
                        fx.inttoptr(i8_glb_ty, cur_kv_addr), cur_P, cur_stride
                    )
                else:
                    local_tile = global_tile
                    cur_topk = row_topk_a
                    fallback_row = fb_a
                    cur_P = P_a
                    p0, p1, dg1_0, dg1_1 = hoisted_descs

                # Single unsigned compare rejects both negative indices (< 0)
                # and positive OOB indices (>= cur_P, including 65536 under i16).
                in_bounds_a = fx.Uint32(idx_a) < fx.Uint32(cur_P)
                in_bounds_b = fx.Uint32(idx_b) < fx.Uint32(cur_P)
                if const_expr(even_n):
                    ok_a = in_bounds_a
                    ok_b = in_bounds_b
                else:
                    col_a = (local_tile << fx.Int32(6)) + idx_lane_off
                    in_a_col = col_a < cur_topk
                    in_b_col = (col_a + fx.Int32(1)) < cur_topk
                    ok_a = fx.Boolean(in_a_col & in_bounds_a)
                    ok_b = fx.Boolean(in_b_col & in_bounds_b)

                mask_even = fx.Int32(rocdl.ballot(T.i32, ok_a.ir_value()))
                mask_odd = fx.Int32(rocdl.ballot(T.i32, ok_b.ir_value()))
                # Redirect masked/OOB lanes to an in-tile valid row when one
                # exists so mixed tiles never gather NaN from fallback_row.
                has_even = mask_even != fx.Int32(0)
                has_any = (mask_even | mask_odd) != fx.Int32(0)
                fb_src = has_even.select(idx_a, idx_b)
                fb_mask = has_even.select(mask_even, mask_odd)
                fb_lane = fx.Int32(fmath.cttz(has_any.select(fb_mask, fx.Int32(1))))
                valid_fb = fx.Int32(
                    rocdl.readlane(T.i32, fb_src.ir_value(), fb_lane.ir_value())
                )
                tile_fb = has_any.select(valid_fb, fallback_row)
                safe_a = ok_a.select(idx_a, tile_fb)
                safe_b = ok_b.select(idx_b, tile_fb)
                stage_off = stage * stage_bytes

                if const_expr(use_int16_idx):
                    packed16 = (safe_a & fx.Int32(0xFFFF)) | (safe_b << fx.Int32(16))

                    def read_group_i16(g_idx):
                        lane_base = g_idx * 8
                        g2 = Vec.from_elements(
                            [
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32,
                                        packed16.ir_value(),
                                        fx.Int32(lane_base + k).ir_value(),
                                    )
                                )
                                for k in range_constexpr(4)
                            ],
                            fx.Int32,
                        ).ir_value()
                        g3 = Vec.from_elements(
                            [
                                fx.Int32(
                                    rocdl.readlane(
                                        T.i32,
                                        packed16.ir_value(),
                                        fx.Int32(lane_base + 4 + k).ir_value(),
                                    )
                                )
                                for k in range_constexpr(4)
                            ],
                            fx.Int32,
                        ).ir_value()
                        return g2, g3

                    def issue_groups_i16(group_indices):
                        for g_idx in group_indices:
                            g2, g3 = read_group_i16(g_idx)
                            row_off = g_idx * 16
                            if const_expr(split_kv):
                                dg0_n = make_tensor_gather_dgroup0(
                                    global_ptr=p0,
                                    lds_memref=lds_tile,
                                    index_size=16,
                                    lds_byte_offset=fx.Index(
                                        stage_off + row_off * NOPE_ROW_STRIDE
                                    ),
                                )
                                tdm_ops.tensor_load_gather(
                                    TDMGatherDescriptor(dg0_n, dg1_0, g2, g3)
                                )
                                dg0_r = make_tensor_gather_dgroup0(
                                    global_ptr=p1,
                                    lds_memref=lds_tile,
                                    index_size=16,
                                    lds_byte_offset=fx.Index(
                                        stage_off
                                        + nope_stage_bytes
                                        + row_off * ROPE_ROW_STRIDE
                                    ),
                                )
                                tdm_ops.tensor_load_gather(
                                    TDMGatherDescriptor(dg0_r, dg1_1, g2, g3)
                                )
                            else:
                                dg0 = make_tensor_gather_dgroup0(
                                    global_ptr=p0,
                                    lds_memref=lds_tile,
                                    index_size=16,
                                    lds_byte_offset=fx.Index(
                                        stage_off + row_off * kv_row_stride
                                    ),
                                )
                                tdm_ops.tensor_load_gather(
                                    TDMGatherDescriptor(dg0, dg1_0, g2, g3)
                                )

                    if const_expr(num_waves == 1):
                        issue_groups_i16([0, 1, 2, 3])
                    else:
                        for w in range_constexpr(num_waves):
                            if wave_id == fx.Int32(w):
                                issue_groups_i16(
                                    [
                                        w * tdm_groups_per_wave + lg
                                        for lg in range_constexpr(tdm_groups_per_wave)
                                    ]
                                )
                else:

                    def read_group_i32(g_idx):
                        lane_base = g_idx * 4
                        g2_el = []
                        for k in range_constexpr(2):
                            l = fx.Int32(lane_base + k).ir_value()
                            g2_el.append(
                                fx.Int32(rocdl.readlane(T.i32, safe_a.ir_value(), l))
                            )
                            g2_el.append(
                                fx.Int32(rocdl.readlane(T.i32, safe_b.ir_value(), l))
                            )
                        g3_el = []
                        for k in range_constexpr(2):
                            l = fx.Int32(lane_base + 2 + k).ir_value()
                            g3_el.append(
                                fx.Int32(rocdl.readlane(T.i32, safe_a.ir_value(), l))
                            )
                            g3_el.append(
                                fx.Int32(rocdl.readlane(T.i32, safe_b.ir_value(), l))
                            )
                        g2 = Vec.from_elements(g2_el, fx.Int32).ir_value()
                        g3 = Vec.from_elements(g3_el, fx.Int32).ir_value()
                        return g2, g3

                    def issue_groups_i32(group_indices):
                        for g_idx in group_indices:
                            g2, g3 = read_group_i32(g_idx)
                            row_off = g_idx * 8
                            if const_expr(split_kv):
                                dg0_n = make_tensor_gather_dgroup0(
                                    global_ptr=p0,
                                    lds_memref=lds_tile,
                                    index_size=32,
                                    lds_byte_offset=fx.Index(
                                        stage_off + row_off * NOPE_ROW_STRIDE
                                    ),
                                )
                                tdm_ops.tensor_load_gather(
                                    TDMGatherDescriptor(dg0_n, dg1_0, g2, g3)
                                )
                                dg0_r = make_tensor_gather_dgroup0(
                                    global_ptr=p1,
                                    lds_memref=lds_tile,
                                    index_size=32,
                                    lds_byte_offset=fx.Index(
                                        stage_off
                                        + nope_stage_bytes
                                        + row_off * ROPE_ROW_STRIDE
                                    ),
                                )
                                tdm_ops.tensor_load_gather(
                                    TDMGatherDescriptor(dg0_r, dg1_1, g2, g3)
                                )
                            else:
                                dg0 = make_tensor_gather_dgroup0(
                                    global_ptr=p0,
                                    lds_memref=lds_tile,
                                    index_size=32,
                                    lds_byte_offset=fx.Index(
                                        stage_off + row_off * kv_row_stride
                                    ),
                                )
                                tdm_ops.tensor_load_gather(
                                    TDMGatherDescriptor(dg0, dg1_0, g2, g3)
                                )

                    if const_expr(num_waves == 1):
                        issue_groups_i32([0, 1, 2, 3, 4, 5, 6, 7])
                    else:
                        for w in range_constexpr(num_waves):
                            if wave_id == fx.Int32(w):
                                issue_groups_i32(
                                    [
                                        w * tdm_groups_per_wave + lg
                                        for lg in range_constexpr(tdm_groups_per_wave)
                                    ]
                                )

                return [mask_even, mask_odd]

            ops_per_wave = tdm_groups_per_wave * (2 if split_kv else 1)

            i0_a, i0_b = load_tile_indices(fx.Int32(0))
            p1_0a, p1_0b = load_tile_indices(fx.Int32(1))
            p2_0a, p2_0b = load_tile_indices(fx.Int32(2))
            p3_0a, p3_0b = load_tile_indices(fx.Int32(3))
            rocdl.s_wait_loadcnt(3 if even_n else 6)
            init_m = issue_tile_from_indices(i0_a, i0_b, fx.Int32(0), fx.Int32(0))
            rocdl.sched_barrier(0)

            r_max0, r_sum0, r_outs0 = unpack_attn(attn_state)
            loop_state = pack_loop(
                r_max0,
                r_sum0,
                r_outs0,
                fx.Int32(0),
                init_m[0],
                init_m[1],
                p1_0a,
                p1_0b,
                p2_0a,
                p2_0b,
                p3_0a,
                p3_0b,
            )

            for tile_idx in range(fx.Int32(0), nt_m1, fx.Int32(1)):
                (
                    r_max,
                    r_sum,
                    r_outs,
                    cur_stage,
                    cur_me,
                    cur_mo,
                    p1a,
                    p1b,
                    p2a,
                    p2b,
                    p3a,
                    p3b,
                ) = unpack_loop(loop_state)
                nxt_stage = (cur_stage + fx.Int32(1)) % fx.Int32(num_stages)
                nxt_tile = tile_idx + fx.Int32(1)

                rocdl.s_wait_loadcnt(2 if even_n else 4)
                nxt_m = issue_tile_from_indices(p1a, p1b, nxt_tile, nxt_stage)

                tdm_ops.tensor_wait(ops_per_wave)
                if const_expr(num_waves > 1):
                    rocdl.s_barrier_signal(-1)
                    rocdl.s_barrier_wait(-1)
                clear_masked_v_rows(cur_stage, cur_me, cur_mo)

                npf_a, npf_b = load_tile_indices(tile_idx + fx.Int32(4))
                rocdl.sched_barrier(0)

                if const_expr(has_scales and two_banks):
                    in_a_cur = tile_idx < nt_a
                    cur_sc = in_a_cur.select(score_scale_log2e_a, score_scale_log2e_b)
                    cur_vs = in_a_cur.select(kv_s_a, kv_s_b)
                else:
                    cur_sc = score_scale_log2e_a
                    cur_vs = None

                new_attn = softmax_and_pv(
                    cur_stage,
                    cur_me,
                    cur_mo,
                    pack_attn(r_max, r_sum, r_outs),
                    cur_sc,
                    cur_vs,
                )
                n_max, n_sum, n_outs = unpack_attn(new_attn)

                if const_expr(num_waves > 1):
                    rocdl.s_barrier_signal(-1)
                    rocdl.s_barrier_wait(-1)

                loop_state = pack_loop(
                    n_max,
                    n_sum,
                    n_outs,
                    nxt_stage,
                    nxt_m[0],
                    nxt_m[1],
                    p2a,
                    p2b,
                    p3a,
                    p3b,
                    npf_a,
                    npf_b,
                )

            f_max, f_sum, f_outs, last_stage, last_me, last_mo, _, _, _, _, _, _ = (
                unpack_loop(loop_state)
            )
            tdm_ops.tensor_wait(0)
            if const_expr(num_waves > 1):
                rocdl.s_barrier_signal(-1)
                rocdl.s_barrier_wait(-1)
            clear_masked_v_rows(last_stage, last_me, last_mo)
            if const_expr(has_scales and two_banks):
                in_a_last = nt_m1 < nt_a
                last_sc = in_a_last.select(score_scale_log2e_a, score_scale_log2e_b)
                last_vs = in_a_last.select(kv_s_a, kv_s_b)
            else:
                last_sc = score_scale_log2e_a
                last_vs = None
            attn_state = softmax_and_pv(
                last_stage,
                last_me,
                last_mo,
                pack_attn(f_max, f_sum, f_outs),
                last_sc,
                last_vs,
            )

        running_max, running_sum, running_outs = unpack_attn(attn_state)

        # ------------------------------------------------------------------
        # Epilogue: normalize & write BF16 output [M, H, 512] and optional LSE
        # ------------------------------------------------------------------
        with fx.fastmath(fm_no_inf):
            total_sum = running_sum + _xor16_f32(running_sum)

        has_mass = total_sum > fx.Float32(0.0)
        if const_expr(has_valid_rows):
            ok = row_ok & has_mass
        else:
            ok = has_mass

        if const_expr(has_scales and (not two_banks)):
            with fx.fastmath(fm_no_inf):
                inv_p_scale_eff = fx.Float32(INV_P_SCALE) * kv_s_a
        else:
            inv_p_scale_eff = fx.Float32(INV_P_SCALE)

        inv_l = ok.select(
            fx.Float32(rocdl.rcp(T.f32, total_sum.ir_value())) * inv_p_scale_eff,
            fx.Float32(0.0),
        )

        out_base_addr = (
            fx.Int64(fx.ptrtoint(ptr_out))
            + (fx.Int64(t) * out_stride_m + fx.Int64(h_base) * fx.Int64(out_stride_h))
            * 2
        )
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(out_base_addr)
        if const_expr(num_waves > 1):
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)

        out_lds_row_stride = 1040
        out_wr_base = lds_address(
            head_in_wave * out_lds_row_stride
            + (wave_id * pv_d_tiles_per_wave) * 32
            + lane_half * 16
        )
        zero_f32 = fx.Float32(0.0)
        for d_tile in range_constexpr(pv_d_tiles_per_wave):
            accs = running_outs[d_tile]
            vals = [
                ok.select(accs[i] * inv_l, zero_f32)
                for i in range_constexpr(PV_ACC_DWORDS)
            ]
            packed = (
                Vec.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
            )
            lds_store_b128_at(out_wr_base, d_tile * 32, packed)

        if const_expr(num_waves > 1):
            rocdl.s_wait_dscnt(0)
            rocdl.s_barrier_signal(-1)
            rocdl.s_barrier_wait(-1)

        heads_per_wave = HEADS_PER_GROUP // num_waves
        out_rd_base = lds_address(
            (wave_id * heads_per_wave) * out_lds_row_stride + lane_id * 16
        )
        out_lane_b = lane_id << fx.Int32(4)
        out_head_stride_bytes = out_stride_h << fx.Int32(1)
        out_wave_h_base = wave_id * heads_per_wave

        out_offs_lo = []
        out_offs_hi = []
        staged_out = []
        for h_local in range_constexpr(heads_per_wave):
            h_off = (
                out_lane_b
                + (out_wave_h_base + fx.Int32(h_local)) * out_head_stride_bytes
            )
            out_offs_lo.append(h_off)
            out_offs_hi.append(_add_nuw_i32(h_off, 512))
            row_off = h_local * out_lds_row_stride
            staged_out.append(lds_load_b128_at(out_rd_base, row_off))
            staged_out.append(lds_load_b128_at(out_rd_base, row_off + 512))

        rocdl.sched_barrier(0)
        for h_local in range_constexpr(heads_per_wave):
            buf_store_b128_bytes(
                staged_out[h_local * 2], out_rsrc, out_offs_lo[h_local]
            )
            buf_store_b128_bytes(
                staged_out[h_local * 2 + 1], out_rsrc, out_offs_hi[h_local]
            )

        if const_expr(return_lse):  # noqa: SIM102 - preserve DSL staging
            if (wave_id == fx.Int32(0)) & (lane_half == fx.Int32(0)):
                lse_val = ok.select(
                    running_max * fx.Float32(LN2) + fmath.log(total_sum),
                    fx.Float32(float("-inf")),
                )
                ptr_lse[
                    fx.Int64(t) * lse_stride_m
                    + fx.Int64(h_base + head_in_wave) * fx.Int64(lse_stride_h)
                ] = lse_val

    kernel(
        ptr_q_nope,
        ptr_q_rope,
        ptr_kv_a,
        ptr_idx_a,
        ptr_kv_b,
        ptr_idx_b,
        ptr_valid_rows,
        ptr_indptr_a,
        ptr_indptr_b,
        ptr_topk_len_a,
        ptr_topk_len_b,
        ptr_q_scale,
        ptr_kv_scale_a,
        ptr_kv_scale_b,
        ptr_out,
        ptr_lse,
        M,
        P_a,
        P_b,
        topk_a,
        topk_b,
        q_nope_stride_m,
        q_nope_stride_h,
        q_rope_stride_m,
        q_rope_stride_h,
        idx_a_stride_m,
        idx_b_stride_m,
        out_stride_m,
        out_stride_h,
        lse_stride_m,
        lse_stride_h,
        sm_scale,
    ).launch(
        grid=(M, head_groups, 1),
        block=(block_threads, 1, 1),
        stream=stream,
    )


launch_mla_prefill_sparse_fp8.compile_hints = {
    "llvm_options": {
        "amdgpu-expert-scheduling-mode": True,
        "structurizecfg-skip-uniform-regions": True,
    },
}
