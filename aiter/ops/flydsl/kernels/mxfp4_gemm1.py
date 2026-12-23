# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors


import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from ..mxfp4_gemm1_kernels import _assert_supported
from . import buffer_ops, dpp_utils
from .mxfp4_gemm_common import (
    _activation_mul_batch,
    _buffer_rsrc,
    _e8m0_from_amax,
    _expert_i32_buffer_tiles,
    _fabs_f32,
    _global_f32_at,
    _global_i32_at,
    _global_i32_buffer_tiles,
    _global_i32_buffer_view,
    _global_i32_load,
    _global_scalar_tiles,
    _inline_dpp_quad_amax,
    _inline_e8m0,
    _layout_idx,
    _lds_swizzle_mask,
    _pkmax_u16,
    _scalar_store,
    _scale_mma_atoms,
    _udiv,
    _umax_i32,
    _umod,
    bq_bytes_for,
    bscale_bytes_for,
    global_typed_ptr,
    k_half_for,
    kas_per_chunk_dw_for,
    kbs_per_expert_dw_for,
    kBS_stride_k0_dw,
    kbs_stride_n0_dw_for,
    kmchunks_for,
    kStages,
    lds_acc_bytes_for,
)
from .quant_utils import emit_bf16_to_e2m3_native, emit_f32_to_e2m3_native

ACC_LDS_PAD_DW = 4


def gemm1_grid(n_tokens, BM, *, NE, TOPK, INTER, BN=256):
    num_n_blocks = 2 * INTER // BN
    if BM == 128:
        max_m_blocks = (n_tokens * TOPK + NE * (BM - 1) + BM - 1) // BM
    else:
        active = min(n_tokens * TOPK, NE)
        max_m_blocks = (n_tokens * TOPK + active * (BM - 1) + BM - 1) // BM
    return max_m_blocks * num_n_blocks


@flyc.jit
def _gemm1_body(
    lds_raw_ptr,
    arg_aq,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_mind,
    arg_aqout,
    arg_ascaleout,
    arg_hidden,
    i32_hidden_row_stride_bytes,
    arg_bias,
    bx_i32,
    lane,
    wave,
    use_nt,
    i32_ntok,
    i32_total_m_blocks,
    *,
    BM,
    BN,
    BK,
    inline_quant=False,
    prefetch_hidden=False,
    a_dtype="fp4",
    out_dtype="fp4",
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=7.0,
    enable_bias=False,
    K,
    N_OUT,
    NE,
    interleave=False,
    native_scale_layout=False,
    num_waves=4,
    k_wave=1,
    epi_splits=1,
    k_stages=kStages,
    bf16_act_quant=False,
    unsorted_topk=0,
):
    # A-code tile bytes/row: fp4 packs 2 codes/byte (BK/2); fp8 is 1 B/elem (BK).
    # fp6 (W4A6) is "wide" like fp8 where each 32-code block (24 B) sits in a 32 B
    # cell, the fp8 pitch: the inline-quant LDS tile and the GEMM1 output. The
    # prequantized input is packed instead (a_packed below).
    a_wide = a_dtype in ("fp8", "fp6")
    out_wide = out_dtype in ("fp8", "fp6")
    A_MAX_NORM = {"fp4": 6.0, "fp6": 7.5, "fp8": 448.0}[a_dtype]
    OUT_MAX_NORM = {"fp4": 6.0, "fp6": 7.5, "fp8": 448.0}[out_dtype]
    # Prequantized fp6 input is packed: 24 B per 32-element block, rows of 3K/4
    # bytes (see _a6_* below). Inline quant keeps the 32 B cells in LDS.
    a_packed = a_dtype == "fp6" and not inline_quant
    KH_TILE = a_tile_bytes(a_dtype, inline_quant, BK)
    A_SLOT_BYTES = BM * KH_TILE + a_slot_pad(BM, KH_TILE)
    K_HALF = k_half_for(K)
    # A row bytes: fp4 = K/2, fp8 = K (B is always mxfp4 -> keeps K_HALF).
    A_ROW_BYTES = (K * 3 // 4) if a_packed else (K if a_wide else K_HALF)
    K_TILES_TOTAL = K // BK
    K_TILES_PER_WAVE = K_TILES_TOTAL // k_wave
    kAS_per_chunk_dw = kas_per_chunk_dw_for(K)
    ASCALE_CHUNK_BYTES = kAS_per_chunk_dw * 4
    kBS_stride_n0_dw = kbs_stride_n0_dw_for(K)
    kBS_per_expert_dw = kbs_per_expert_dw_for(N_OUT, K)
    BQ_BYTES = bq_bytes_for(NE, N_OUT, K)
    BSCALE_BYTES = bscale_bytes_for(NE, N_OUT, K)
    NUM_N_BLOCKS = N_OUT // BN
    inter = N_OUT // 2
    OUT_AS_PER_CHUNK_DW = kas_per_chunk_dw_for(inter)
    OUT_ROW_BYTES = inter if out_wide else k_half_for(inter)
    kAStages, kSubBlocks, kMChunks, _ = _bm_constants(
        BM, BN, KH_TILE, K_TILES_TOTAL, k_wave, epi_splits, k_stages
    )
    kUnroll = K_TILES_PER_WAVE - k_stages

    k_split = (
        a_dtype in ("fp4", "fp6")
        and not inline_quant
        and BM == 128
        and BN in (256, 384)
        and num_waves == 4
        and kMChunks > 1
        and kUnroll >= 1
    )
    # fp6 stages one tile ahead: its 6 loads per wave and tile (fp4: 4) held two
    # tiles deep cost more than they hide.
    a_reg_depth = min(1 if a_dtype == "fp6" else 2, kUnroll) if k_split else 0

    BN_INT = BN // 2
    # BN384 (six 16-column tiles per wave): two N blocks instead of three for
    # N_OUT = 768, so every A tile is loaded to LDS and read from it 2/3 as often.
    if const_expr(BN == 384):
        # the rest of BN384's limits are checked by _assert_supported
        assert interleave, "BN384 needs the gate/up interleaved weight layout"
    b_aux = 2 if use_nt else 0
    M_REPS = BM // 16
    N_REPS = BN // (num_waves * 16)
    EPILOGUE_M_REPS = 1 if num_waves == 2 else M_REPS
    B_SCALE_REPS = max(1, N_REPS // 2) if interleave else 2
    wave_n = wave % fx.Int32(num_waves)
    wave_k = wave // fx.Int32(num_waves)
    aq_group_base = wave_k * fx.Int32(kAStages * BM * KH_TILE)

    mem_1x1 = fx.make_layout(1, 1)
    mem_4x1 = fx.make_layout(4, 1)

    n_block_idx = bx_i32 % fx.Int32(NUM_N_BLOCKS)
    m_block_idx = bx_i32 // fx.Int32(NUM_N_BLOCKS)
    e = rocdl.readfirstlane(T.i32, as_ir_value(_global_i32_at(arg_eids, m_block_idx)))
    m_row = m_block_idx * fx.Int32(BM)

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    lane_div_8 = lane // fx.Int32(8)
    lane_mod_8 = lane % fx.Int32(8)

    aq_num_records = fx.Int64(i32_ntok * fx.Int32(A_ROW_BYTES))
    _asc_per_mb = max(BM // 32, 1) * kAS_per_chunk_dw * 4
    ascale_num = fx.Int64(i32_total_m_blocks) * fx.Int64(_asc_per_mb)

    # Past 4 GiB the 32-bit buffer cannot reach every expert: re-base W per expert.
    if const_expr(BQ_BYTES > 0xFFFFFFFF):
        bq_tiles = _expert_i32_buffer_tiles(arg_bq, e, N_OUT * K_HALF, 4)
        e_row = fx.Int32(0)
    else:
        bq_tiles = _global_i32_buffer_tiles(arg_bq, BQ_BYTES, 4)
        e_row = e * fx.Int32(N_OUT)
    bq_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_aux), fx.Int32)

    bscale_tiles = _global_i32_buffer_tiles(arg_bscale, BSCALE_BYTES, 1)
    bscale_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)

    # aq/ascale: global->LDS async DMA (no register fragment), via BufferCopyLDS.
    aq_buf = _global_i32_buffer_view(arg_aq, aq_num_records)
    aq_dma_tiles4 = fx.logical_divide(aq_buf, mem_4x1)
    aq_dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), fx.Int32)
    aq_reg_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)

    ascale_buf = _global_i32_buffer_view(arg_ascale, ascale_num)
    ascale_dma_tiles4 = fx.logical_divide(ascale_buf, mem_4x1)
    ascale_dma_tiles1 = fx.logical_divide(ascale_buf, mem_1x1)
    ascale_dma_atom16 = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), fx.Int32)
    ascale_dma_atom4 = fx.make_copy_atom(fx.rocdl.BufferCopyLDS32b(), fx.Int32)

    if const_expr(inline_quant):
        hidden_num = fx.Int64(
            (i32_ntok - fx.Int32(1)) * i32_hidden_row_stride_bytes + fx.Int32(K * 2)
        )
        hidden_tiles = _global_i32_buffer_tiles(arg_hidden, hidden_num, 4)
        hidden_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)

    # Union LDS region [s_aq | s_asc], reused as lds_acc (f32 accumulator) in the
    # epilogue. s_aq/lds_acc start at lds_raw_ptr; s_asc follows at
    # +kAStages*BM*KH_TILE.

    cached_actual_row = []
    cached_row_plain = []  # per-lane row (8 lanes per row), register staging
    cached_row_inline = None
    if const_expr(inline_quant):
        rcls = wave_n * fx.Int32(4) + lane_div_16
        if const_expr(unsorted_topk):
            # Block b is route b alone, in row 0. Row i32_ntok is past the
            # hidden buffer, so the other rows load zeros, like sort padding.
            cached_row_inline = (rcls == fx.Int32(0)).select(
                m_block_idx // fx.Int32(unsorted_topk), i32_ntok
            )
        else:
            cached_row_inline = _global_i32_at(arg_mind, m_row + rcls)
    elif const_expr(num_waves == 2):
        for load_group in range_constexpr(2):
            idx = (
                m_row
                + wave_n * fx.Int32(BM // 2)
                + fx.Int32(load_group * 8)
                + lane_div_8
            )
            cached_actual_row.append(_global_i32_at(arg_mind, idx))
    else:
        for sub in range_constexpr(kSubBlocks):
            idx = m_row + wave_n * fx.Int32(BM // 4) + fx.Int32(sub * 8) + lane_div_8
            actual_row = _global_i32_at(arg_mind, idx)
            cached_row_plain.append(actual_row)
            if const_expr(a_wide and BM >= 64):
                cached_actual_row.append(
                    [
                        fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32,
                                (lane_div_16 + fx.Int32(row_group * 4)) * fx.Int32(32),
                                as_ir_value(actual_row),
                            )
                        )
                        for row_group in range_constexpr(2)
                    ]
                )
            else:
                cached_actual_row.append(actual_row)

    N0_HALF = N_OUT // 32
    b_load_s_base = []
    for j in range_constexpr(N_REPS):
        if const_expr(interleave):
            col = (
                n_block_idx * fx.Int32(BN)
                + wave_n * fx.Int32(N_REPS * 16)
                + fx.Int32(j * 16)
            )
        else:
            tile_il = (
                n_block_idx * fx.Int32(BN // 16)
                + wave_n * fx.Int32(N_REPS)
                + fx.Int32(j)
            )
            g = tile_il & fx.Int32(1)
            n0 = tile_il >> fx.Int32(1)
            col = (g * fx.Int32(N0_HALF) + n0) * fx.Int32(16)
        v = (e_row + col) * fx.Int32(K_HALF)
        b_load_s_base.append(rocdl.readfirstlane(T.i32, v))

    if const_expr(interleave):
        # Each scale word covers two consecutive 16-column weight tiles.
        mni_base = n_block_idx * fx.Int32(BN // 32) + wave_n * fx.Int32(
            N_REPS
        ) // fx.Int32(2)
        np_list = [mni_base + fx.Int32(mw) for mw in range(B_SCALE_REPS)]
    else:
        if const_expr(BN == 64):
            np_gate = n_block_idx
        elif const_expr(BN == 128):
            np_gate = n_block_idx * fx.Int32(2) + wave_n // fx.Int32(2)
        else:
            np_gate = n_block_idx * fx.Int32(BN // 64) + wave_n
        np_list = [np_gate, np_gate + fx.Int32(N_OUT // 64)]
    b_scale_s_base, b_scale_s_base_hi = [], []
    for mw in range_constexpr(B_SCALE_REPS):
        base = (
            e * fx.Int32(kBS_per_expert_dw) + np_list[mw] * fx.Int32(kBS_stride_n0_dw)
        ) * fx.Int32(4)
        base = rocdl.readfirstlane(T.i32, base)
        b_scale_s_base.append(base)
        b_scale_s_base_hi.append(base + fx.Int32(16 * kBS_stride_k0_dw * 4))

    scale_atoms = _scale_mma_atoms(a_dtype)
    accm = [
        [fx.make_rmem_tensor(mem_4x1, fx.Float32) for _ in range(N_REPS)]
        for _ in range(kMChunks)
    ]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(N_REPS):
            accm[i][J].store(fx.full(4, 0.0, fx.Float32))
    b = [[[None, None] for _ in range(N_REPS)] for _ in range(k_stages)]
    b_scale_v = [[None] * max(2, B_SCALE_REPS) for _ in range(k_stages)]

    # s_aq as flat i32, divided into 4-element (128-bit) and 1-element tiles.
    s_aq_i32_flat = fx.make_view(
        fx.recast_iter(fx.Int32, lds_raw_ptr),
        fx.make_layout(k_wave * kAStages * A_SLOT_BYTES // 4, 1),
    )
    s_aq_i32x4_tiles = fx.logical_divide(s_aq_i32_flat, mem_4x1)
    s_aq_i32x1_tiles = fx.logical_divide(s_aq_i32_flat, mem_1x1)
    s_aq_i16x1_tiles = fx.logical_divide(
        fx.make_view(
            fx.recast_iter(fx.Int16, lds_raw_ptr),
            fx.make_layout(k_wave * kAStages * A_SLOT_BYTES // 2, 1),
        ),
        mem_1x1,
    )
    i32x4_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    mem_2x1 = fx.make_layout(2, 1)
    s_aq_i32x2_tiles = fx.logical_divide(s_aq_i32_flat, mem_2x1)
    i32x2_copy_atom = fx.make_copy_atom(fx.UniversalCopy(64), fx.Int32)

    # ---- packed fp6 A (prequantized input) ----
    # Memory: row = K/32 cells of 24 B; an even cell holds its 6 code dwords in
    # order, an odd cell holds [d4 d5 | d0 d1 d2 d3], so that in both the 16 B part
    # (d0..d3) sits on a 16 B boundary and the 8 B part (d4, d5) on an 8 B one.
    # LDS: a K tile of a row is 12 slots of 16 B (8 cells), rows 192 B apart; row r
    # is rotated left by 3 * ((r >> 2) & 3) slots (two cells per step), which puts
    # the 16 rows a lane group reads on 16 different 16 B offsets mod 256.
    # A wave owns BM/4 rows = BM*3 slots, filled by 64-lane loads of 1 KiB in
    # lane order (slot q = 64 * load + lane). BM32's second load has 32 spare
    # lanes, which repeat lanes 0..31.
    if const_expr(a_packed):
        assert num_waves == 4 and k_wave == 1 and BK == 256 and K % 64 == 0
        A6_ROWS_W = BM // 4
        A6_SLOTS = A6_ROWS_W * 12
        A6_NLOAD = (A6_SLOTS + 63) // 64
        assert A6_NLOAD * 64 - A6_SLOTS in (0, 32)
        a6_voff, a6_q = [], []
        for d in range_constexpr(A6_NLOAD):
            q = fx.Int32(64 * d) + lane
            if const_expr(64 * (d + 1) > A6_SLOTS):
                q = q - (lane & fx.Int32(32))
            r_loc = q // fx.Int32(12)
            r = wave_n * fx.Int32(A6_ROWS_W) + r_loc
            g_slot = (
                q
                - r_loc * fx.Int32(12)
                + ((r >> fx.Int32(2)) & fx.Int32(3)) * fx.Int32(3)
            ) % fx.Int32(12)
            a6_voff.append(
                _global_i32_at(arg_mind, m_row + r) * fx.Int32(A_ROW_BYTES)
                + g_slot * fx.Int32(16)
            )
            a6_q.append(q)

    def _a6_lds_base(slot, d):
        # start of this wave's rows in the slot, plus the 16 B that precede each
        # 16-row group (three loads) -- see a_slot_pad
        return (
            aq_group_base
            + fx.Int32(slot * A_SLOT_BYTES)
            + wave_n * fx.Int32((BM // 4) * KH_TILE)
            + (wave_n * fx.Int32(A6_ROWS_W) // fx.Int32(16) + fx.Int32(d // 3))
            * fx.Int32(16)
        )

    def a6_issue_dma(slot, kt):
        for d in range_constexpr(A6_NLOAD):
            off = _a6_lds_base(slot, d) + fx.Int32(d * 1024)
            fx.copy(
                aq_dma_atom,
                fx.slice(aq_dma_tiles4, (None, a6_voff[d] // fx.Int32(16))),
                fx.slice(s_aq_i32x4_tiles, (None, off // fx.Int32(16))),
                soffset=fx.Int32(kt * KH_TILE) // 4,
            )

    def a6_load_reg(kt):
        regs = []
        for d in range_constexpr(A6_NLOAD):
            r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
            fx.copy(
                aq_reg_atom,
                fx.slice(aq_dma_tiles4, (None, a6_voff[d] // fx.Int32(16))),
                r,
                soffset=fx.Int32(kt * KH_TILE) // fx.Int32(4),
            )
            regs.append(r)
        return regs

    def a6_reg_write_lds(slot, regs):
        for d in range_constexpr(A6_NLOAD):
            dst = _a6_lds_base(slot, d) + a6_q[d] * fx.Int32(16)
            fx.copy(
                i32x4_copy_atom,
                regs[d],
                fx.slice(s_aq_i32x4_tiles, (None, dst // fx.Int32(16))),
            )

    def issue_a_load_lds(slot, kt):
        if const_expr(a_packed):
            if const_expr(A6_NLOAD * 64 == A6_SLOTS):
                a6_issue_dma(slot, kt)
            else:
                a6_reg_write_lds(slot, a6_load_reg(kt))
            return
        # A wave-wide BufferCopyLDS128b writes 1024 contiguous bytes. That is
        # eight FP4 rows or four FP8 rows. Larger FP8 tiles use two four-row
        # passes; BM32 keeps register staging, which is faster at low occupancy.
        if const_expr(num_waves == 2):
            for load_group in range_constexpr(2):
                lds_row = wave_n * fx.Int32(BM // 2) + fx.Int32(load_group * 8)
                mask = _lds_swizzle_mask(lds_row + lane_div_8)
                voffset = ((lane_mod_8 * fx.Int32(16)) ^ mask) + cached_actual_row[
                    load_group
                ] * fx.Int32(A_ROW_BYTES)
                off = (
                    aq_group_base
                    + fx.Int32(slot * (BM * KH_TILE))
                    + lds_row * fx.Int32(KH_TILE)
                )
                fx.copy(
                    aq_dma_atom,
                    fx.slice(aq_dma_tiles4, (None, voffset // fx.Int32(16))),
                    fx.slice(s_aq_i32x4_tiles, (None, off // fx.Int32(16))),
                    soffset=fx.Int32(kt * KH_TILE) // 4,
                )
            return
        for sub in range_constexpr(kSubBlocks):
            lds_row = wave_n * fx.Int32(BM // 4) + fx.Int32(sub * 8)
            if const_expr(a_wide and BM >= 64):
                for row_group in range_constexpr(2):
                    dst_row_base = lds_row + fx.Int32(row_group * 4)
                    mask = _lds_swizzle_mask(dst_row_base + lane_div_16)
                    voffset = ((lane_mod_16 * fx.Int32(16)) ^ mask) + cached_actual_row[
                        sub
                    ][row_group] * fx.Int32(A_ROW_BYTES)
                    off = (
                        aq_group_base
                        + fx.Int32(slot * (BM * KH_TILE))
                        + dst_row_base * fx.Int32(KH_TILE)
                    )
                    fx.copy(
                        aq_dma_atom,
                        fx.slice(aq_dma_tiles4, (None, voffset // fx.Int32(16))),
                        fx.slice(s_aq_i32x4_tiles, (None, off // fx.Int32(16))),
                        soffset=fx.Int32(kt * KH_TILE) // 4,
                    )
            elif const_expr(a_wide):
                actual_row = cached_actual_row[sub]
                dst_row = lds_row + lane_div_8
                mask = _lds_swizzle_mask(dst_row)
                for half in range_constexpr(2):
                    half_off = fx.Int32(half * 128)
                    src_off = (
                        actual_row * fx.Int32(A_ROW_BYTES)
                        + half_off
                        + lane_mod_8 * fx.Int32(16)
                    )
                    dst_off = (
                        aq_group_base
                        + fx.Int32(slot * (BM * KH_TILE))
                        + dst_row * fx.Int32(KH_TILE)
                        + half_off
                        + ((lane_mod_8 * fx.Int32(16)) ^ mask)
                    )
                    r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
                    fx.copy(
                        aq_reg_atom,
                        fx.slice(aq_dma_tiles4, (None, src_off // fx.Int32(16))),
                        r,
                        soffset=fx.Int32(kt * KH_TILE) // 4,
                    )
                    fx.copy(
                        i32x4_copy_atom,
                        r,
                        fx.slice(s_aq_i32x4_tiles, (None, dst_off // fx.Int32(16))),
                    )
            else:
                mask = _lds_swizzle_mask(lds_row + lane_div_8)
                voffset = ((lane_mod_8 * fx.Int32(16)) ^ mask) + cached_actual_row[
                    sub
                ] * fx.Int32(A_ROW_BYTES)
                off = (
                    aq_group_base
                    + fx.Int32(slot * (BM * KH_TILE))
                    + lds_row * fx.Int32(KH_TILE)
                )
                fx.copy(
                    aq_dma_atom,
                    fx.slice(aq_dma_tiles4, (None, voffset // fx.Int32(16))),
                    fx.slice(s_aq_i32x4_tiles, (None, off // fx.Int32(16))),
                    soffset=fx.Int32(kt * KH_TILE) // 4,
                )

    # FP8 BM32 register staging, split in two so the ds_write can trail its global load
    # by one K step (a_defer). Writing right after the load makes the A load the
    # youngest outstanding one, so the waitcnt pass emits vmcnt(0) and also drains the
    # B prefetch issued for later tiles.
    def a_fp8_stage_dst(slot, sub, half):
        lds_row = wave_n * fx.Int32(BM // 4) + fx.Int32(sub * 8)
        dst_row = lds_row + lane_div_8
        half_off = fx.Int32(half * 128)
        return (
            aq_group_base
            + fx.Int32(slot * (BM * KH_TILE))
            + dst_row * fx.Int32(KH_TILE)
            + half_off
            + ((lane_mod_8 * fx.Int32(16)) ^ _lds_swizzle_mask(dst_row))
        )

    def issue_a_load_fp8_reg(kt):
        if const_expr(a_packed):
            return a6_load_reg(kt)
        regs = []
        for sub in range_constexpr(kSubBlocks):
            for half in range_constexpr(2):
                src_off = (
                    cached_row_plain[sub] * fx.Int32(A_ROW_BYTES)
                    + fx.Int32(half * 128)
                    + lane_mod_8 * fx.Int32(16)
                )
                r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
                fx.copy(
                    aq_reg_atom,
                    fx.slice(aq_dma_tiles4, (None, src_off // fx.Int32(16))),
                    r,
                    soffset=fx.Int32(kt * KH_TILE) // fx.Int32(4),
                )
                regs.append(r)
        return regs

    def a_fp8_reg_write_lds(slot, regs):
        if const_expr(a_packed):
            a6_reg_write_lds(slot, regs)
            return
        for sub in range_constexpr(kSubBlocks):
            for half in range_constexpr(2):
                dst_off = a_fp8_stage_dst(slot, sub, half)
                fx.copy(
                    i32x4_copy_atom,
                    regs[sub * 2 + half],
                    fx.slice(s_aq_i32x4_tiles, (None, dst_off // fx.Int32(16))),
                )

    def issue_a_load_reg(kt):
        regs = []
        for sub in range_constexpr(kSubBlocks):
            lds_row = wave_n * fx.Int32(BM // 4) + fx.Int32(sub * 8)
            mask = _lds_swizzle_mask(lds_row + lane_div_8)
            voffset = ((lane_mod_8 * fx.Int32(16)) ^ mask) + cached_actual_row[
                sub
            ] * fx.Int32(A_ROW_BYTES)
            r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
            fx.copy(
                aq_reg_atom,
                fx.slice(aq_dma_tiles4, (None, voffset // fx.Int32(16))),
                r,
                soffset=fx.Int32(kt * KH_TILE) // 4,
            )
            regs.append(r)
        return regs

    def a_reg_write_lds(slot, regs):
        for sub in range_constexpr(kSubBlocks):
            lds_row = wave_n * fx.Int32(BM // 4) + fx.Int32(sub * 8)
            dst = (
                aq_group_base
                + fx.Int32(slot * (BM * KH_TILE))
                + (lds_row + lane_div_8) * fx.Int32(KH_TILE)
                + lane_mod_8 * fx.Int32(16)
            )
            fx.copy(
                i32x4_copy_atom,
                regs[sub],
                fx.slice(s_aq_i32x4_tiles, (None, dst // fx.Int32(16))),
            )

    def _lds_i32x4_frag(tile_idx):
        # ds_read_b128 straight into an i32[4] register fragment (kept as a tensor
        # so it can feed fx.gemm directly).
        r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
        fx.copy(i32x4_copy_atom, fx.slice(s_aq_i32x4_tiles, (None, tile_idx)), r)
        return r

    def issue_a_ds_read(slot, khalf=None):
        mask = _lds_swizzle_mask(lane_mod_16)
        a = [[None, None] for _ in range(kMChunks)]
        halves = range_constexpr(2) if khalf is None else (khalf,)
        if const_expr(kMChunks == 1):
            order = [(0, k) for k in halves]
        elif const_expr(not k_split):
            order = [(i, k) for k in halves for i in range_constexpr(kMChunks)]
        else:
            order = [
                (sub * 2 + i, k)
                for sub in range_constexpr(kSubBlocks)
                for k in halves
                for i in range_constexpr(2)
            ]
        for i, k in order:
            if const_expr(a_packed):
                # cell (k * 4 + lane group) of the row, at its rotated LDS position;
                # the 16 B part is 8 B into an odd cell, the 8 B part follows an
                # even cell's 16 B part and leads an odd cell.
                lds_row = lane_mod_16 + fx.Int32(i * 16)
                rho2 = ((lane_mod_16 >> fx.Int32(2)) & fx.Int32(3)) * fx.Int32(2)
                cell = (lane_div_16 + fx.Int32(k * 4 + 8) - rho2) & fx.Int32(7)
                par = lane_div_16 & fx.Int32(1)
                cbase = (
                    aq_group_base
                    + fx.Int32(slot * A_SLOT_BYTES + i * 16)
                    + lds_row * fx.Int32(KH_TILE)
                    + cell * fx.Int32(24)
                )
                lo = fx.Vector(
                    fx.memref_load_vec(
                        _lds_i32x4_frag((cbase + par * fx.Int32(8)) // fx.Int32(16))
                    )
                )
                # the 8 B part is a ds_read_b64 of its own (see a_slot_pad)
                r2 = fx.make_rmem_tensor(mem_2x1, fx.Int32)
                fx.copy(
                    i32x2_copy_atom,
                    fx.slice(
                        s_aq_i32x2_tiles,
                        (
                            None,
                            (cbase + fx.Int32(16) - par * fx.Int32(16)) // fx.Int32(8),
                        ),
                    ),
                    r2,
                )
                hi2 = fx.Vector(fx.memref_load_vec(r2))
                hi = fx.Vector.from_elements([hi2[0], hi2[1], hi2[0], hi2[1]], fx.Int32)
                t = fx.make_rmem_tensor(fx.make_layout(6, 1), fx.Int32)
                t.store(lo.shuffle(hi, list(range(6))))
                a[i][k] = t
            elif const_expr(a_wide):
                # fp8 128-K operand (v8i32) = two 16 B halves 64 B apart in the row
                # (f8f6f4 ABI), packed lo++hi. k selects the 128-K half (upper = +128 B).
                # fp6 (inline quant): the lane's 32 codes are one 32 B LDS cell (24 B
                # of codes + 8 B unused):
                # lo = its first 16 B, hi = the next 16 B.
                kbase = fx.Int32(k * 128)
                if const_expr(a_dtype == "fp6"):
                    lo_col = (lane_div_16 * fx.Int32(32) + kbase) ^ mask
                    hi_col = (lane_div_16 * fx.Int32(32) + kbase + fx.Int32(16)) ^ mask
                else:
                    lo_col = (lane_div_16 * fx.Int32(16) + kbase) ^ mask
                    hi_col = (lane_div_16 * fx.Int32(16) + kbase + fx.Int32(64)) ^ mask
                lds_row = lane_mod_16 + fx.Int32(i * 16)
                boff = (
                    aq_group_base
                    + fx.Int32(slot * (BM * KH_TILE))
                    + lds_row * fx.Int32(KH_TILE)
                )
                lo = fx.Vector(
                    fx.memref_load_vec(_lds_i32x4_frag((boff + lo_col) // fx.Int32(16)))
                )
                if const_expr(a_dtype == "fp6"):
                    # only 8 of the cell's upper 16 B are codes: ds_read_b64
                    r2 = fx.make_rmem_tensor(mem_2x1, fx.Int32)
                    fx.copy(
                        i32x2_copy_atom,
                        fx.slice(
                            s_aq_i32x2_tiles, (None, (boff + hi_col) // fx.Int32(8))
                        ),
                        r2,
                    )
                    hi2 = fx.Vector(fx.memref_load_vec(r2))
                    hi = fx.Vector.from_elements(
                        [hi2[0], hi2[1], hi2[0], hi2[1]], fx.Int32
                    )
                else:
                    hi = fx.Vector(
                        fx.memref_load_vec(
                            _lds_i32x4_frag((boff + hi_col) // fx.Int32(16))
                        )
                    )
                # the fp6 MFMA operand is 6 dwords (192 bits), fp8's is 8
                a_ndw = 6 if a_dtype == "fp6" else 8
                t = fx.make_rmem_tensor(fx.make_layout(a_ndw, 1), fx.Int32)
                t.store(lo.shuffle(hi, list(range(a_ndw))))
                a[i][k] = t
            else:
                lds_col = (lane_div_16 * fx.Int32(16) + fx.Int32(k * 64)) ^ mask
                lds_row = lane_mod_16 + fx.Int32(i * 16)
                off = (
                    aq_group_base
                    + fx.Int32(slot * (BM * KH_TILE))
                    + lds_row * fx.Int32(KH_TILE)
                    + lds_col
                )
                a[i][k] = _lds_i32x4_frag(off // fx.Int32(16))
        return a

    def issue_a_scale_load():
        chunk_base = m_row // fx.Int32(32)
        v16 = (wave_n * fx.Int32(64) + lane) * fx.Int32(16)
        v4 = (wave_n * fx.Int32(64) + lane) * fx.Int32(4)
        thread_linear = wave_n * fx.Int32(64) + lane
        if const_expr(num_waves == 2):
            bytes_per_16b_pass = num_waves * 64 * 16
            bytes_per_4b_pass = num_waves * 64 * 4
            for sub in range_constexpr(kSubBlocks):
                s_chunk = rocdl.readfirstlane(
                    T.i32,
                    (chunk_base + fx.Int32(sub)) * fx.Int32(kAS_per_chunk_dw * 4),
                )
                lds_sub = fx.Int32(sub * kAS_per_chunk_dw * 4)
                for block4k in range_constexpr(ASCALE_CHUNK_BYTES // 4096):
                    byte_off = block4k * 4096
                    for load_pass in range_constexpr(4096 // bytes_per_16b_pass):
                        pass_off = load_pass * bytes_per_16b_pass
                        s_off = rocdl.readfirstlane(
                            T.i32, s_chunk + fx.Int32(byte_off + pass_off)
                        )
                        fx.copy(
                            ascale_dma_atom16,
                            fx.slice(
                                ascale_dma_tiles4,
                                (None, v16 // fx.Int32(16)),
                            ),
                            fx.slice(
                                asc_i32x4_tiles,
                                (
                                    None,
                                    (
                                        lds_sub
                                        + fx.Int32(byte_off + pass_off)
                                        + wave_n * fx.Int32(1024)
                                    )
                                    // fx.Int32(16),
                                ),
                            ),
                            soffset=s_off // fx.Int32(4),
                        )
                full4k_bytes = (ASCALE_CHUNK_BYTES // 4096) * 4096
                remainder_bytes = ASCALE_CHUNK_BYTES - full4k_bytes
                for block1k in range_constexpr(remainder_bytes // 1024):
                    byte_off = full4k_bytes + block1k * 1024
                    for load_pass in range_constexpr(1024 // bytes_per_4b_pass):
                        pass_off = load_pass * bytes_per_4b_pass
                        s_off = rocdl.readfirstlane(
                            T.i32, s_chunk + fx.Int32(byte_off + pass_off)
                        )
                        fx.copy(
                            ascale_dma_atom4,
                            fx.slice(
                                ascale_dma_tiles1,
                                (None, v4 // fx.Int32(4)),
                            ),
                            fx.slice(
                                asc_i32_tiles,
                                (
                                    None,
                                    (
                                        lds_sub
                                        + fx.Int32(byte_off + pass_off)
                                        + wave_n * fx.Int32(256)
                                    )
                                    // fx.Int32(4),
                                ),
                            ),
                            soffset=s_off // fx.Int32(4),
                        )
                tail_bytes = remainder_bytes % 1024
                for load_pass in range_constexpr(
                    (tail_bytes + bytes_per_4b_pass - 1) // bytes_per_4b_pass
                ):
                    pass_off = load_pass * bytes_per_4b_pass
                    remaining = tail_bytes - pass_off
                    if thread_linear < fx.Int32((remaining + 3) // 4):
                        byte_off = (
                            full4k_bytes + (remainder_bytes // 1024) * 1024 + pass_off
                        )
                        s_off = rocdl.readfirstlane(T.i32, s_chunk + fx.Int32(byte_off))
                        fx.copy(
                            ascale_dma_atom4,
                            fx.slice(
                                ascale_dma_tiles1,
                                (None, v4 // fx.Int32(4)),
                            ),
                            fx.slice(
                                asc_i32_tiles,
                                (
                                    None,
                                    (
                                        lds_sub
                                        + fx.Int32(byte_off)
                                        + wave_n * fx.Int32(256)
                                    )
                                    // fx.Int32(4),
                                ),
                            ),
                            soffset=s_off // fx.Int32(4),
                        )
            return
        for sub in range_constexpr(kSubBlocks):
            s_chunk = rocdl.readfirstlane(
                T.i32, (chunk_base + fx.Int32(sub)) * fx.Int32(kAS_per_chunk_dw * 4)
            )
            lds_sub = fx.Int32(sub * kAS_per_chunk_dw * 4)
            for block4k in range_constexpr(ASCALE_CHUNK_BYTES // 4096):
                byte_off = block4k * 4096
                s_off = rocdl.readfirstlane(T.i32, s_chunk + fx.Int32(byte_off))
                fx.copy(
                    ascale_dma_atom16,
                    fx.slice(ascale_dma_tiles4, (None, v16 // fx.Int32(16))),
                    fx.slice(
                        asc_i32x4_tiles,
                        (
                            None,
                            (lds_sub + fx.Int32(byte_off) + wave_n * fx.Int32(1024))
                            // fx.Int32(16),
                        ),
                    ),
                    soffset=s_off // fx.Int32(4),
                )
            full4k_bytes = (ASCALE_CHUNK_BYTES // 4096) * 4096
            remainder_bytes = ASCALE_CHUNK_BYTES - full4k_bytes
            for block1k in range_constexpr(remainder_bytes // 1024):
                byte_off = full4k_bytes + block1k * 1024
                s_off = rocdl.readfirstlane(T.i32, s_chunk + fx.Int32(byte_off))
                fx.copy(
                    ascale_dma_atom4,
                    fx.slice(ascale_dma_tiles1, (None, v4 // fx.Int32(4))),
                    fx.slice(
                        asc_i32_tiles,
                        (
                            None,
                            (lds_sub + fx.Int32(byte_off) + wave_n * fx.Int32(256))
                            // fx.Int32(4),
                        ),
                    ),
                    soffset=s_off // fx.Int32(4),
                )
            tail_bytes = remainder_bytes % 1024
            if const_expr(tail_bytes > 0):
                byte_off = full4k_bytes + (remainder_bytes // 1024) * 1024
                if thread_linear < fx.Int32(tail_bytes // 4):
                    s_off = rocdl.readfirstlane(T.i32, s_chunk + fx.Int32(byte_off))
                    fx.copy(
                        ascale_dma_atom4,
                        fx.slice(ascale_dma_tiles1, (None, v4 // fx.Int32(4))),
                        fx.slice(
                            asc_i32_tiles,
                            (
                                None,
                                (lds_sub + fx.Int32(byte_off) + wave_n * fx.Int32(256))
                                // fx.Int32(4),
                            ),
                        ),
                        soffset=s_off // fx.Int32(4),
                    )

    # s_asc as flat i32.
    s_asc_i32_flat = fx.make_view(
        fx.recast_iter(
            fx.Int32,
            fx.add_offset(lds_raw_ptr, k_wave * kAStages * A_SLOT_BYTES),
        ),
        fx.make_layout(kSubBlocks * K_TILES_TOTAL * 64, 1),
    )
    asc_i32_tiles = fx.logical_divide(s_asc_i32_flat, mem_1x1)
    asc_i32x4_tiles = fx.logical_divide(s_asc_i32_flat, mem_4x1)

    def issue_a_scale_ds_read(kt):
        out = []
        for sub in range_constexpr(kSubBlocks):
            lds_dw = (
                fx.Int32(sub * kAS_per_chunk_dw)
                + fx.Int32(kt * 64)
                + lane_div_16 * fx.Int32(16)
                + lane_mod_16
            )
            out.append(as_ir_value(_global_i32_load(asc_i32_tiles, lds_dw)))
        return out

    lib = lane & fx.Int32(3)
    lane_shr2_and3 = (lane >> fx.Int32(2)) & fx.Int32(3)
    r_in_chunk = wave_n * fx.Int32(4) + lane_div_16

    def inline_quant_load_kt(B128_IDX, kt, row_token):
        v_voff = (
            row_token * i32_hidden_row_stride_bytes
            + lane_shr2_and3 * fx.Int32(64)
            + lib * fx.Int32(16)
        )
        s_soff = rocdl.readfirstlane(T.i32, fx.Int32(kt * (BK * 2) + B128_IDX * 256))
        r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
        fx.copy(
            hidden_copy_atom,
            fx.slice(hidden_tiles, (None, v_voff // fx.Int32(16))),
            r,
            soffset=s_soff // fx.Int32(4),
        )
        return r.load()

    def _bf16x2(dw):
        return as_ir_value(fx.Vector.from_elements([dw], fx.Int32).bitcast(fx.BFloat16))

    def _iq_block_amax(h_dw_i):
        # Per-32 amax over the 8 bf16 in this lane's block (4 bf16x2 dwords).
        hm = [h_dw_i[j] & fx.Int32(0x7FFF7FFF) for j in range_constexpr(4)]
        m01 = _pkmax_u16(hm[0], hm[1])
        m23 = _pkmax_u16(hm[2], hm[3])
        m0123 = _pkmax_u16(m01, m23)
        lo = m0123 & fx.Int32(0xFFFF)
        hi = m0123.shrui(fx.Int32(16)) & fx.Int32(0xFFFF)
        return _umax_i32(lo, hi)

    def _iq_pack_store(h_dw_i, qs_raw, B128_IDX, SUB, slot):
        # Quantize this lane's 8 elements (4 bf16x2 dwords) and store into the A-LDS
        # slot at the position issue_a_ds_read expects. fp4: 8 fp4 -> one i32 in a
        # 16 B swizzled block. fp8: 8 fp8 -> two i32; the 16 B block is
        # B128_IDX*8 + lsa3*2 + lib//2 and the byte within it is (lib%2)*8 (matches
        # the split-64 fp8 read).
        r = fx.Int32(SUB * 16) + r_in_chunk
        mask_r = _lds_swizzle_mask(r)
        row_off = (
            aq_group_base + fx.Int32(slot * (BM * KH_TILE)) + r * fx.Int32(KH_TILE)
        )
        if const_expr(a_dtype == "fp6"):
            # 8 bf16 -> 8 fp6 codes = 48 bits at bit 48*lib of the lane's 32 B LDS cell
            # (B128_IDX*4 + lane_shr2_and3). v_cvt_scalef32_pk32_fp6_bf16 converts 32
            # bf16 per lane; the 24 it does not have are zeros. Three 16-bit stores:
            # the 6 B straddle a 16 B swizzle column at lib == 2.
            cell = fx.Int32(B128_IDX * 128) + lane_shr2_and3 * fx.Int32(32)
            src = fx.Vector.from_elements(
                [h_dw_i[j] for j in range_constexpr(4)]
                + [fx.Int32(0) for _ in range_constexpr(12)],
                fx.Int32,
            ).bitcast(fx.BFloat16)
            pk = emit_bf16_to_e2m3_native(src, qs_raw)
            # 48 bits at byte 6*lib as one aligned i32 + one i16 store. Even lib:
            # i32 at +0, i16 at +4; odd lib (byte = 2 mod 4): i16 at +0, i32 at +2.
            # Neither store straddles a 16 B swizzle column.
            odd = fx.Int32(0) - (lib & fx.Int32(1))  # 0 / -1
            even = odd ^ fx.Int32(-1)
            byte = cell + lib * fx.Int32(6)
            w32 = (pk[0] & even) | (
                (pk[0].shrui(fx.Int32(16)) | (pk[1] << fx.Int32(16))) & odd
            )
            w16 = (pk[1] & even) | (pk[0] & odd)
            b32 = byte + (odd & fx.Int32(2))
            b16 = byte + (even & fx.Int32(4))
            off32 = row_off + ((b32 & fx.Int32(-16)) ^ mask_r) + (b32 & fx.Int32(15))
            off16 = row_off + ((b16 & fx.Int32(-16)) ^ mask_r) + (b16 & fx.Int32(15))
            _scalar_store(s_aq_i32x1_tiles, off32 // fx.Int32(4), w32, fx.Int32)
            _scalar_store(
                s_aq_i16x1_tiles, off16 // fx.Int32(2), w16 & fx.Int32(0xFFFF), fx.Int16
            )
        elif const_expr(a_dtype == "fp8"):
            blk_byte = (
                fx.Int32(B128_IDX * 128)
                + lane_shr2_and3 * fx.Int32(32)
                + (lib >> fx.Int32(1)) * fx.Int32(16)
            )
            off = row_off + (blk_byte ^ mask_r) + (lib & fx.Int32(1)) * fx.Int32(8)
            # cvt.pk.fp8 packs 2 fp8 into a 16b lane of a vector<2xi16> accumulator
            # (dstLoHiSel = lo/hi); two lanes -> 4 fp8 = one i32 stored to LDS.
            i16x2 = fx.Vector.make_type(2, fx.Int16)
            zero16 = fx.full(2, 0, fx.Int16)
            pk0 = rocdl.cvt_scalef32_pk_fp8_bf16(
                i16x2, zero16, _bf16x2(h_dw_i[0]), qs_raw, 0
            )
            pk0 = rocdl.cvt_scalef32_pk_fp8_bf16(
                i16x2, pk0, _bf16x2(h_dw_i[1]), qs_raw, 1
            )
            pk1 = rocdl.cvt_scalef32_pk_fp8_bf16(
                i16x2, zero16, _bf16x2(h_dw_i[2]), qs_raw, 0
            )
            pk1 = rocdl.cvt_scalef32_pk_fp8_bf16(
                i16x2, pk1, _bf16x2(h_dw_i[3]), qs_raw, 1
            )
            _scalar_store(
                s_aq_i32x1_tiles,
                off // fx.Int32(4),
                fx.Vector(pk0).bitcast(fx.Int32)[0],
                fx.Int32,
            )
            _scalar_store(
                s_aq_i32x1_tiles,
                (off + fx.Int32(4)) // fx.Int32(4),
                fx.Vector(pk1).bitcast(fx.Int32)[0],
                fx.Int32,
            )
        else:
            kb_in_kt = fx.Int32(B128_IDX * 4) + lane_shr2_and3
            off = row_off + ((kb_in_kt * fx.Int32(16)) ^ mask_r) + lib * fx.Int32(4)
            pk = as_ir_value(fx.Int32(0))
            for j in range_constexpr(4):
                pk = rocdl.cvt_scalef32_pk_fp4_bf16(
                    T.i32, pk, _bf16x2(h_dw_i[j]), qs_raw, j
                )
            _scalar_store(s_aq_i32x1_tiles, off // fx.Int32(4), fx.Int32(pk), fx.Int32)

    def _inline_quant_core_batch(specs, slot, scale_accum):
        n = len(specs)
        h_dw = [[h_v[j] for j in range_constexpr(4)] for (_b, _s, h_v) in specs]
        a = [_iq_block_amax(h_dw[i]) for i in range_constexpr(n)]
        s1 = [
            fx.Int32(
                dpp_utils.update_dpp_i32(
                    as_ir_value(a[i]),
                    as_ir_value(a[i]),
                    0xB1,
                    0xF,
                    0xF,
                    True,
                )
            )
            for i in range_constexpr(n)
        ]
        a = [_umax_i32(a[i], s1[i]) for i in range_constexpr(n)]
        s2 = [
            fx.Int32(
                dpp_utils.update_dpp_i32(
                    as_ir_value(a[i]),
                    as_ir_value(a[i]),
                    0x4E,
                    0xF,
                    0xF,
                    True,
                )
            )
            for i in range_constexpr(n)
        ]
        a = [_umax_i32(a[i], s2[i]) for i in range_constexpr(n)]
        e8 = [_inline_e8m0(a[i], max_norm=A_MAX_NORM) for i in range_constexpr(n)]
        for i in range_constexpr(n):
            B128_IDX, SUB, _hv = specs[i]
            qs_raw = as_ir_value((e8[i] << fx.Int32(23)).bitcast(fx.Float32))
            _iq_pack_store(h_dw[i], qs_raw, B128_IDX, SUB, slot)
            pack_byte = B128_IDX * 2 + SUB
            scale_accum = scale_accum | (e8[i] << fx.Int32(pack_byte * 8))
        return scale_accum

    def inline_quant_kt(B128_IDX, SUB, slot, kt, row_token, scale_accum):
        h_v = inline_quant_load_kt(B128_IDX, kt, row_token)
        return _inline_quant_core_batch([(B128_IDX, SUB, h_v)], slot, scale_accum)

    def inline_quant_pack_write(kt, scale_accum):
        lane_tgt = lane_shr2_and3 * fx.Int32(16) + r_in_chunk
        off = fx.Int32(kt * 256) + lane_tgt * fx.Int32(4)
        _scalar_store(asc_i32_tiles, off // fx.Int32(4), scale_accum, fx.Int32)

    def issue_b_load_j(b_slot, K_C, j):
        v = (
            (lane_div_16 * fx.Int32(256))
            + (lane_mod_16 * fx.Int32(16))
            + fx.Int32(K_C * 2048)
        )
        for half in range_constexpr(2):
            tile_idx = (v + fx.Int32(half * 1024)) // fx.Int32(16)
            r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
            fx.copy(
                bq_copy_atom,
                fx.slice(bq_tiles, (None, tile_idx)),
                r,
                soffset=b_load_s_base[j] // fx.Int32(4),
            )
            b_slot[j][half] = r

    def issue_b_load_half(b1, K_C, j, khalf):
        v = (
            (lane_div_16 * fx.Int32(256))
            + (lane_mod_16 * fx.Int32(16))
            + fx.Int32(K_C * 2048 + khalf * 1024)
        )
        r = fx.make_rmem_tensor(mem_4x1, fx.Int32)
        fx.copy(
            bq_copy_atom,
            fx.slice(bq_tiles, (None, v // fx.Int32(16))),
            r,
            soffset=b_load_s_base[j] // fx.Int32(4),
        )
        b1[j] = r

    def issue_b_scale_load(bs_slot, K_C):
        v = ((lane_div_16 * fx.Int32(16)) + lane_mod_16) * fx.Int32(4)
        K_C_HI = K_C // 16
        imm = (K_C - K_C_HI * 16) * (kBS_stride_k0_dw * 4)
        # Interleaved BN64/BN128 have only one scale slot.
        for mw in range_constexpr(B_SCALE_REPS):
            s_off = b_scale_s_base[mw] if K_C_HI == 0 else b_scale_s_base_hi[mw]
            idx = (v + fx.Int32(imm)) // fx.Int32(4)
            r = fx.make_rmem_tensor(mem_1x1, fx.Int32)
            fx.copy(
                bscale_copy_atom,
                fx.slice(bscale_tiles, (None, idx)),
                r,
                soffset=s_off // fx.Int32(4),
            )
            bs_slot[mw] = r.load()[0]

    def _mma(ci, opsel_a, opsel_b, a_frag, b_frag, sa, sb):
        # opsel_a/opsel_b select the e8m0 scale byte in the shared 256-K word and are
        # baked into the atom.
        fx.gemm(
            scale_atoms[(opsel_a, opsel_b)],
            ci,
            a_frag,
            b_frag,
            ci,
            scale_a=sa,
            scale_b=sb,
        )

    def mfma_cluster(b_slot, a, a_scale, bs_slot, J, khalf=None):
        if const_expr(interleave):
            mni = J // 2
        else:
            mni = J % 2
        if const_expr(khalf is None):
            bJ0, bJ1 = b_slot[J][0], b_slot[J][1]
        else:
            bJ0 = bJ1 = b_slot[J]

        def issue_cluster(scale_slot, in_b):
            sb = bs_slot[scale_slot]
            if const_expr(kMChunks == 1):
                sa = a_scale[0]
                if const_expr(khalf is None or khalf == 0):
                    _mma(accm[0][J], 0, 0 + in_b, a[0][0], bJ0, sa, sb)
                if const_expr(khalf is None or khalf == 1):
                    _mma(accm[0][J], 2, 2 + in_b, a[0][1], bJ1, sa, sb)
            else:
                for sub in range_constexpr(kSubBlocks):
                    i0 = sub * 2 + 0
                    i1 = sub * 2 + 1
                    sa = a_scale[sub]
                    if const_expr(khalf is None or khalf == 0):
                        _mma(accm[i0][J], 0, 0 + in_b, a[i0][0], bJ0, sa, sb)
                        _mma(accm[i1][J], 1, 0 + in_b, a[i1][0], bJ0, sa, sb)
                    if const_expr(khalf is None or khalf == 1):
                        _mma(accm[i0][J], 2, 2 + in_b, a[i0][1], bJ1, sa, sb)
                        _mma(accm[i1][J], 3, 2 + in_b, a[i1][1], bJ1, sa, sb)

        if const_expr(interleave and N_REPS == 1):
            # Adjacent waves consume the low/high N half of one scale word.
            if (wave_n & fx.Int32(1)) == fx.Int32(0):
                issue_cluster(0, 0)
            else:
                issue_cluster(0, 1)
        elif const_expr(BN == 64 and not interleave):
            if const_expr(num_waves == 2):
                if wave_n == fx.Int32(0):
                    issue_cluster(mni, 0)
                else:
                    issue_cluster(mni, 1)
            else:
                if wave_n == fx.Int32(0):
                    issue_cluster(0, 0)
                elif wave_n == fx.Int32(1):
                    issue_cluster(1, 0)
                elif wave_n == fx.Int32(2):
                    issue_cluster(0, 1)
                else:
                    issue_cluster(1, 1)
        elif const_expr(BN == 128 and not interleave):
            if (wave_n & fx.Int32(1)) == fx.Int32(0):
                issue_cluster(mni, 0)
            else:
                issue_cluster(mni, 1)
        else:
            issue_cluster(mni, J % 2 if const_expr(interleave) else J // 2)

    def run_k_slice_ksplit(global_k_tile):
        bh = [[None] * N_REPS for _ in range(2)]
        _ks_load = issue_a_load_fp8_reg if a_wide else issue_a_load_reg
        _ks_write = a_fp8_reg_write_lds if a_wide else a_reg_write_lds
        a_regs = [None] * a_reg_depth
        issue_a_scale_load()
        for S in range_constexpr(k_stages):
            issue_a_load_lds(S, global_k_tile(S))
        rocdl.sched_barrier(0)
        for S in range_constexpr(k_stages):
            issue_b_scale_load(b_scale_v[S], global_k_tile(S))
        for h in range_constexpr(2):
            for j in range_constexpr(N_REPS):
                issue_b_load_half(bh[h], global_k_tile(0), j, h)
        for d in range_constexpr(a_reg_depth):
            if const_expr(k_stages + d < K_TILES_PER_WAVE):
                a_regs[d] = _ks_load(global_k_tile(k_stages + d))

        for KT in range_constexpr(K_TILES_PER_WAVE):
            read_slot = KT % kAStages
            slot_b = KT % k_stages
            wt = KT + k_stages
            gpu.barrier()
            asc_cur = issue_a_scale_ds_read(global_k_tile(KT))
            if const_expr(wt < K_TILES_PER_WAVE):
                rocdl.sched_barrier(0)
                _ks_write(wt % kAStages, a_regs[KT % a_reg_depth])
                nxt = wt + a_reg_depth
                if const_expr(nxt < K_TILES_PER_WAVE):
                    a_regs[KT % a_reg_depth] = _ks_load(global_k_tile(nxt))
                rocdl.sched_barrier(0)
            for h in range_constexpr(2):
                a_h = issue_a_ds_read(read_slot, khalf=h)
                for J in range_constexpr(N_REPS):
                    mfma_cluster(bh[h], a_h, asc_cur, b_scale_v[slot_b], J, khalf=h)
                    rocdl.sched_barrier(0)
                    if const_expr(KT + 1 < K_TILES_PER_WAVE):
                        issue_b_load_half(bh[h], global_k_tile(KT + 1), J, h)
                    rocdl.sched_barrier(0)
            if const_expr(wt < K_TILES_PER_WAVE):
                issue_b_scale_load(b_scale_v[slot_b], global_k_tile(wt))

    def run_k_slice(k_tile_base_const):
        def global_k_tile(local_tile):
            return k_tile_base_const + local_tile

        if const_expr(k_split):
            run_k_slice_ksplit(global_k_tile)
            return

        _relax_prologue = (BM == 128) and not inline_quant
        a_defer = (
            a_wide
            and BM < 64
            and not inline_quant
            and num_waves == 4
            and k_stages >= 2
            and kAStages > k_stages
        )
        # (slot, regs) of the A tile whose LDS write trails by one step
        a_pending = None
        if const_expr(not inline_quant):
            issue_a_scale_load()
        hidden_prefetch = None
        if const_expr(inline_quant and prefetch_hidden):
            hidden_prefetch = (
                inline_quant_load_kt(0, global_k_tile(0), cached_row_inline),
                inline_quant_load_kt(1, global_k_tile(0), cached_row_inline),
            )
        for K_C_LOCAL in range_constexpr(k_stages):
            K_C = global_k_tile(K_C_LOCAL)
            if const_expr(inline_quant):
                scale_accum = fx.Int32(0)
                if const_expr(prefetch_hidden):
                    h_v0, h_v1 = hidden_prefetch
                    if const_expr(K_C_LOCAL + 1 < K_TILES_PER_WAVE):
                        next_k = global_k_tile(K_C_LOCAL + 1)
                        hidden_prefetch = (
                            inline_quant_load_kt(0, next_k, cached_row_inline),
                            inline_quant_load_kt(1, next_k, cached_row_inline),
                        )
                    scale_accum = _inline_quant_core_batch(
                        [(0, 0, h_v0)], K_C_LOCAL, scale_accum
                    )
                else:
                    scale_accum = inline_quant_kt(
                        0, 0, K_C_LOCAL, K_C, cached_row_inline, scale_accum
                    )

                issue_b_load_j(b[K_C_LOCAL], K_C, 0)
                if const_expr(N_REPS > 1):
                    issue_b_load_j(b[K_C_LOCAL], K_C, 1)
                if const_expr(prefetch_hidden):
                    scale_accum = _inline_quant_core_batch(
                        [(1, 0, h_v1)], K_C_LOCAL, scale_accum
                    )
                else:
                    scale_accum = inline_quant_kt(
                        1, 0, K_C_LOCAL, K_C, cached_row_inline, scale_accum
                    )
                if const_expr(N_REPS > 2):
                    issue_b_load_j(b[K_C_LOCAL], K_C, 2)
                    issue_b_load_j(b[K_C_LOCAL], K_C, 3)
                inline_quant_pack_write(K_C, scale_accum)
            else:
                issue_a_load_lds(K_C_LOCAL, K_C)
                if const_expr(not _relax_prologue):
                    for j in range_constexpr(N_REPS):
                        issue_b_load_j(b[K_C_LOCAL], K_C, j)
            if const_expr(not _relax_prologue):
                issue_b_scale_load(b_scale_v[K_C_LOCAL], K_C)
        if const_expr(_relax_prologue):
            rocdl.sched_barrier(0)
            for K_C_LOCAL in range_constexpr(k_stages):
                K_C = global_k_tile(K_C_LOCAL)
                for j in range_constexpr(N_REPS):
                    issue_b_load_j(b[K_C_LOCAL], K_C, j)
                issue_b_scale_load(b_scale_v[K_C_LOCAL], K_C)

        for OFFSET in range_constexpr(kUnroll):
            K_C_LOCAL = k_stages + OFFSET
            K_C = global_k_tile(K_C_LOCAL)
            read_slot = OFFSET % kAStages
            write_slot = K_C_LOCAL % kAStages
            slot_b = OFFSET % k_stages
            if const_expr(inline_quant and prefetch_hidden):
                h_v0, h_v1 = hidden_prefetch
                if const_expr(OFFSET + 1 < kUnroll):
                    hidden_prefetch = (
                        inline_quant_load_kt(0, K_C + 1, cached_row_inline),
                        inline_quant_load_kt(1, K_C + 1, cached_row_inline),
                    )
            gpu.barrier()
            if const_expr(BM == 128):
                asc_cur = issue_a_scale_ds_read(K_C - k_stages)
                a_cur = issue_a_ds_read(read_slot)
            else:
                a_cur = issue_a_ds_read(read_slot)
                asc_cur = issue_a_scale_ds_read(K_C - k_stages)
            if const_expr(a_defer):
                # The slot written here, (K_C - 1) % kAStages, was last read one step
                # earlier (all waves passed this step's barrier) and is first read
                # k_stages - 1 >= 1 barriers later; this step reads another slot.
                if const_expr(a_pending is not None):
                    rocdl.sched_barrier(0)
                    a_fp8_reg_write_lds(a_pending[0], a_pending[1])
                rocdl.sched_barrier(0)
                a_pending = (write_slot, issue_a_load_fp8_reg(K_C))
            elif const_expr(not inline_quant):
                if const_expr(BM == 128 and kAStages == k_stages):
                    # The two-slot BM128 ring reuses the slot just read. Every
                    # wave must finish its LDS reads before any wave's DMA
                    # overwrites rows consumed by the other waves.
                    gpu.barrier()
                # Keep the LDS reads ahead of the next DMA into LDS: if the DMA is
                # hoisted above them, the waitcnt pass cannot tell the slots apart
                # and drains every in-flight load (vmcnt(0)) before the reads.
                rocdl.sched_barrier(0)
                issue_a_load_lds(write_slot, K_C)
            if const_expr(inline_quant and not prefetch_hidden):
                h_v0 = inline_quant_load_kt(0, K_C, cached_row_inline)
                h_v1 = inline_quant_load_kt(1, K_C, cached_row_inline)
                rocdl.sched_barrier(0)
            for J in range_constexpr(N_REPS):
                if const_expr(BM != 128):
                    rocdl.sched_barrier(0)
                    rocdl.s_setprio(1)
                mfma_cluster(b[slot_b], a_cur, asc_cur, b_scale_v[slot_b], J)
                if const_expr(BM != 128):
                    rocdl.s_setprio(0)
                rocdl.sched_barrier(0)
                issue_b_load_j(b[slot_b], K_C, J)
                rocdl.sched_barrier(0)
            issue_b_scale_load(b_scale_v[slot_b], K_C)
            if const_expr(inline_quant):
                scale_accum = _inline_quant_core_batch(
                    [(0, 0, h_v0), (1, 0, h_v1)], write_slot, fx.Int32(0)
                )
                inline_quant_pack_write(K_C, scale_accum)

        for S in range_constexpr(k_stages):
            kt_local = K_TILES_PER_WAVE - k_stages + S
            kt = global_k_tile(kt_local)
            gpu.barrier()
            if const_expr(BM == 128):
                asc_cur = issue_a_scale_ds_read(kt)
                a_cur = issue_a_ds_read(kt_local % kAStages)
            else:
                a_cur = issue_a_ds_read(kt_local % kAStages)
                asc_cur = issue_a_scale_ds_read(kt)
            if const_expr(a_defer and a_pending is not None):
                # Last A tile of the main loop; it is read at tail step S + 1.
                rocdl.sched_barrier(0)
                a_fp8_reg_write_lds(a_pending[0], a_pending[1])
                a_pending = None
                rocdl.sched_barrier(0)
            for J in range_constexpr(N_REPS):
                mfma_cluster(
                    b[kt_local % k_stages],
                    a_cur,
                    asc_cur,
                    b_scale_v[kt_local % k_stages],
                    J,
                )

    if const_expr(k_wave == 1):
        run_k_slice(0)
    elif const_expr(k_wave == 2):
        if wave_k == fx.Int32(0):
            run_k_slice(0)
        else:
            run_k_slice(K_TILES_PER_WAVE)
    else:
        if wave_k == fx.Int32(0):
            run_k_slice(0)
        elif wave_k == fx.Int32(1):
            run_k_slice(K_TILES_PER_WAVE)
        elif wave_k == fx.Int32(2):
            run_k_slice(2 * K_TILES_PER_WAVE)
        else:
            run_k_slice(3 * K_TILES_PER_WAVE)

    if const_expr(a_dtype == "fp6"):
        # Keep the epilogue's address arithmetic out of the last K tiles: hoisted
        # there it lifts the VGPR high-water mark past 256.
        rocdl.sched_barrier(0)
    gpu.barrier()

    # lds_acc reuses the s_aq region (offset 0) as an f32 accumulator.
    # Four dwords of row padding rotate each four-row store group by 16 banks
    # on gfx950, avoiding the 4-way conflict from a BN-aligned row stride.
    ACC_LDS_STRIDE = BN + ACC_LDS_PAD_DW
    ACC_ROWS = BM // epi_splits
    acc_layout = fx.make_layout((ACC_ROWS, BN), (ACC_LDS_STRIDE, 1))
    ACC_GROUP_STRIDE = ACC_ROWS * ACC_LDS_STRIDE

    def acc_idx(group, row, col):
        return group * fx.Int32(ACC_GROUP_STRIDE) + _layout_idx(acc_layout, row, col)

    acc_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    acc_flat_view = fx.make_view(
        fx.recast_iter(fx.Float32, lds_raw_ptr),
        fx.make_layout(k_wave * ACC_GROUP_STRIDE, 1),
    )
    acc_flat_tiles = fx.logical_divide(acc_flat_view, mem_1x1)

    def acc_store(idx, value):
        r = fx.make_rmem_tensor(mem_1x1, fx.Float32)
        r.store(fx.Vector.from_elements([value], fx.Float32))
        fx.copy(acc_copy_atom, r, fx.slice(acc_flat_tiles, (None, idx)))

    def acc_load(idx):
        r = fx.make_rmem_tensor(mem_1x1, fx.Float32)
        fx.copy(acc_copy_atom, fx.slice(acc_flat_tiles, (None, idx)), r)
        return r.load()[0]

    def acc_load_sum(row, col):
        value = acc_load(acc_idx(fx.Int32(0), row, col))
        for group in range_constexpr(1, k_wave):
            value = value + acc_load(acc_idx(fx.Int32(group), row, col))
        return value

    tx_i32 = wave_n * fx.Int32(64) + lane
    if const_expr(num_waves == 2):
        m_lane = tx_i32 // fx.Int32(4)
        n_lane = tx_i32 % fx.Int32(4)
        wave_grp = fx.Int32(0)
        kk = n_lane
    else:
        m_lane = tx_i32 // fx.Int32(16)
        n_lane = tx_i32 % fx.Int32(16)
        wave_grp = n_lane // fx.Int32(4)
        kk = n_lane % fx.Int32(4)
        # BN384 extra pass: 32 rows x column groups 4, 5
        m_lane_b = tx_i32 // fx.Int32(8)
        grp_b = fx.Int32(4) + (tx_i32 % fx.Int32(8)) // fx.Int32(4)

    CHUNKS_PER_SPLIT = kMChunks // epi_splits

    def store_acc_split(split):
        for i_local in range_constexpr(CHUNKS_PER_SPLIT):
            i = split * CHUNKS_PER_SPLIT + i_local
            row_base = fx.Int32(i_local * 16) + lane_div_16 * fx.Int32(4)
            for J in range_constexpr(N_REPS):
                # Both weight layouts assign alternating gate/up tiles to the
                # same accumulators, including BN64's pairs of adjacent waves.
                if const_expr(BN == 64):
                    if const_expr(num_waves == 2):
                        gate_up = fx.Int32(J % 2)
                        n16 = wave_n
                        lds_col = (
                            gate_up * fx.Int32(BN_INT)
                            + n16 * fx.Int32(16)
                            + lane_mod_16
                        )
                    else:
                        gate_up = wave_n & fx.Int32(1)
                        n16 = wave_n >> fx.Int32(1)
                        lds_col = (
                            gate_up * fx.Int32(BN_INT)
                            + n16 * fx.Int32(16)
                            + lane_mod_16
                        )
                else:
                    is_up = (J % 2) == 1
                    J_local = J // 2
                    col_local = (
                        wave_n * fx.Int32(BN // 8)
                        + fx.Int32(J_local * 16)
                        + lane_mod_16
                    )
                    lds_col = fx.Int32(BN_INT) + col_local if is_up else col_local
                vec = fx.Vector(fx.memref_load_vec(accm[i][J]))
                for v in range_constexpr(4):
                    idx = acc_idx(wave_k, row_base + fx.Int32(v), lds_col)
                    acc_store(idx, vec[v])

    MR_PER_SPLIT = EPILOGUE_M_REPS // epi_splits
    scales_per_mr = [None] * EPILOGUE_M_REPS
    scales_b = [None] * (EPILOGUE_M_REPS // 2)
    assert BN != 384 or MR_PER_SPLIT % 2 == 0

    def run_epilogue(split):
        # Sorted payloads can exceed 2 GiB. The buffer resource starts at this
        # block's first sorted row in i64, so each lane's byte offset stays below
        # BM * OUT_ROW_BYTES and fits the i32 buffer offset.
        assert BM * OUT_ROW_BYTES < 1 << 31
        aqout_rsrc = _buffer_rsrc(
            arg_aqout + fx.Int64(m_row) * fx.Int64(OUT_ROW_BYTES), BM * OUT_ROW_BYTES
        )

        def store_payload(row_local, packed0, packed1, grp, kq):
            row_off = row_local * fx.Int32(OUT_ROW_BYTES)
            if const_expr(out_dtype == "fp6"):
                # The four lanes of a 32-column group hold 48 bits each; together
                # they write the whole 32 B cell (24 B of codes + 8 B of zeros) as
                # four aligned 8 B stores, so no cache line is left partly written.
                # Lane kq needs the head of lane kq+1's bits (quad rotate by DPP).
                p1 = packed1 & fx.Int32(0xFFFF)
                n0 = fx.Int32(
                    dpp_utils.update_dpp_i32(packed0, packed0, 0x39, 0xF, 0xF, True)
                )
                n1 = fx.Int32(dpp_utils.update_dpp_i32(p1, p1, 0x39, 0xF, 0xF, True))
                mix = p1 | (n0 << fx.Int32(16))
                lo1 = packed0.shrui(fx.Int32(16)) | (p1 << fx.Int32(16))
                hi2 = n0.shrui(fx.Int32(16)) | (n1 << fx.Int32(16))
                is0 = kq == fx.Int32(0)
                is1 = kq == fx.Int32(1)
                is2 = kq == fx.Int32(2)
                zero = fx.Int32(0)
                lo = is0.select(packed0, is1.select(lo1, is2.select(mix, zero)))
                hi = is0.select(mix, is1.select(n0, is2.select(hi2, zero)))
                byte_pos = (
                    n_block_idx * fx.Int32(BN_INT)
                    + grp * fx.Int32(32)
                    + kq * fx.Int32(8)
                )
                buffer_ops.buffer_store(
                    fx.Vector.from_elements([lo, hi], fx.Int32),
                    aqout_rsrc,
                    row_off + byte_pos,
                    offset_is_bytes=True,
                )
            elif const_expr(out_dtype == "fp8"):
                byte_pos = (
                    n_block_idx * fx.Int32(BN_INT)
                    + grp * fx.Int32(32)
                    + kq * fx.Int32(8)
                )
                buffer_ops.buffer_store(
                    fx.Vector.from_elements([packed0, packed1], fx.Int32),
                    aqout_rsrc,
                    row_off + byte_pos,
                    offset_is_bytes=True,
                )
            else:
                byte_pos = (
                    n_block_idx * fx.Int32(BN_INT // 2)
                    + grp * fx.Int32(16)
                    + kq * fx.Int32(4)
                )
                buffer_ops.buffer_store(
                    packed0, aqout_rsrc, row_off + byte_pos, offset_is_bytes=True
                )

        def bias_for(grp, kq):
            if const_expr(not enable_bias):
                return None, None
            bias_gate = [None] * 8
            bias_up = [None] * 8
            bias_base = e * fx.Int32(N_OUT)
            for ee in range_constexpr(8):
                out_col = n_block_idx * fx.Int32(BN_INT) + (
                    grp * fx.Int32(32) + fx.Int32(8) * kq + fx.Int32(ee)
                )
                bias_gate[ee] = _global_f32_at(arg_bias, bias_base + out_col)
                bias_up[ee] = _global_f32_at(
                    arg_bias, bias_base + fx.Int32(inter) + out_col
                )
            return bias_gate, bias_up

        def epi_pass(row_lds, row_local, grp, kq, bias_gate, bias_up):

            gate_vs = [None] * 8
            up_vs = [None] * 8
            for ee in range_constexpr(8):
                col_in_grp = fx.Int32(8) * kq + fx.Int32(ee)
                gate_col = grp * fx.Int32(32) + col_in_grp
                up_col = fx.Int32(BN_INT) + gate_col
                gate_vs[ee] = acc_load_sum(row_lds, gate_col)
                up_vs[ee] = acc_load_sum(row_lds, up_col)
                if const_expr(enable_bias):
                    gate_vs[ee] = gate_vs[ee] + bias_gate[ee]
                    up_vs[ee] = up_vs[ee] + bias_up[ee]
            result = _activation_mul_batch(
                gate_vs,
                up_vs,
                act=act,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                swiglu_limit=swiglu_limit,
                swiglu_alpha_first=bf16_act_quant,
            )
            if const_expr(out_dtype == "fp8" or bf16_act_quant):
                # Match the existing two-stage path: activation is materialized
                # as BF16 before the inter-stage MX quantization.
                result = [value.to(fx.BFloat16).to(fx.Float32) for value in result]

            local_max = _fabs_f32(result[0])
            for ee in range_constexpr(1, 8):
                local_max = local_max.maximumf(_fabs_f32(result[ee]))
            lm_i = _inline_dpp_quad_amax(local_max.bitcast(fx.Int32))
            local_max = lm_i.bitcast(fx.Float32)

            e8m0, qscale = _e8m0_from_amax(local_max, max_norm=OUT_MAX_NORM)

            qscale_raw = as_ir_value(qscale)
            if const_expr(out_dtype == "fp6"):
                # v_cvt_scalef32_2xpk16_fp6_f32: 2 x 16 f32 -> 32 fp6 codes; this lane
                # has 8, the rest are zeros
                zero = fx.Float32(0.0)
                # (code 2i = src0[i], code 2i+1 = src1[i])
                src0 = fx.Vector.from_elements(
                    [result[2 * q] for q in range_constexpr(4)]
                    + [zero for _ in range_constexpr(12)],
                    fx.Float32,
                )
                src1 = fx.Vector.from_elements(
                    [result[2 * q + 1] for q in range_constexpr(4)]
                    + [zero for _ in range_constexpr(12)],
                    fx.Float32,
                )
                pk = emit_f32_to_e2m3_native(src0, src1, qscale_raw)
                store_payload(row_local, pk[0], pk[1], grp, kq)
            elif const_expr(out_dtype == "fp8"):
                i16x2 = fx.Vector.make_type(2, fx.Int16)
                zero16 = fx.full(2, 0, fx.Int16)
                packed0 = rocdl.cvt_scalef32_pk_fp8_f32(
                    i16x2,
                    zero16,
                    as_ir_value(result[0]),
                    as_ir_value(result[1]),
                    qscale_raw,
                    0,
                )
                packed0 = rocdl.cvt_scalef32_pk_fp8_f32(
                    i16x2,
                    packed0,
                    as_ir_value(result[2]),
                    as_ir_value(result[3]),
                    qscale_raw,
                    1,
                )
                packed1 = rocdl.cvt_scalef32_pk_fp8_f32(
                    i16x2,
                    zero16,
                    as_ir_value(result[4]),
                    as_ir_value(result[5]),
                    qscale_raw,
                    0,
                )
                packed1 = rocdl.cvt_scalef32_pk_fp8_f32(
                    i16x2,
                    packed1,
                    as_ir_value(result[6]),
                    as_ir_value(result[7]),
                    qscale_raw,
                    1,
                )
                store_payload(
                    row_local,
                    fx.Vector(packed0).bitcast(fx.Int32)[0],
                    fx.Vector(packed1).bitcast(fx.Int32)[0],
                    grp,
                    kq,
                )
            else:
                packed_i32 = as_ir_value(fx.Int32(0))
                for w in range_constexpr(4):
                    packed_i32 = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32,
                        packed_i32,
                        as_ir_value(result[2 * w]),
                        as_ir_value(result[2 * w + 1]),
                        qscale_raw,
                        w,
                    )
                store_payload(
                    row_local,
                    fx.Int32(packed_i32),
                    fx.Int32(0),
                    grp,
                    kq,
                )
            return e8m0

        bias_a = bias_for(wave_grp, kk)
        if const_expr(BN == 384):
            # 192 output columns = six 32-column groups. Groups 0..3 go as for
            # BN256 (16 rows x 4 groups per pass); groups 4 and 5 take one more
            # pass per 32 rows, with the lanes mapped to 32 rows x 2 groups.
            bias_b = bias_for(grp_b, kk)
            for pr in range_constexpr(
                split * MR_PER_SPLIT // 2, (split + 1) * MR_PER_SPLIT // 2
            ):
                for h in range_constexpr(2):
                    mr = pr * 2 + h
                    scales_per_mr[mr] = epi_pass(
                        fx.Int32((mr - split * MR_PER_SPLIT) * 16) + m_lane,
                        fx.Int32(mr * 16) + m_lane,
                        wave_grp,
                        kk,
                        *bias_a,
                    )
                scales_b[pr] = epi_pass(
                    fx.Int32((pr * 2 - split * MR_PER_SPLIT) * 16) + m_lane_b,
                    fx.Int32(pr * 32) + m_lane_b,
                    grp_b,
                    kk,
                    *bias_b,
                )
        else:
            for mr in range_constexpr(split * MR_PER_SPLIT, (split + 1) * MR_PER_SPLIT):
                scales_per_mr[mr] = epi_pass(
                    fx.Int32((mr - split * MR_PER_SPLIT) * 16) + m_lane,
                    fx.Int32(mr * 16) + m_lane,
                    wave_grp,
                    kk,
                    *bias_a,
                )

    def store_scales():
        # Generic scale chunks cover 32 sorted rows; native BM16 GEMM2 consumes
        # one padded chunk per M block. Derive the active runtime extent.
        num_scale_chunks = (
            i32_total_m_blocks
            if native_scale_layout
            else (i32_total_m_blocks * fx.Int32(BM) + fx.Int32(31)) // fx.Int32(32)
        )
        ascaleout_layout = fx.make_layout(
            (num_scale_chunks, 2, 4, 16), (OUT_AS_PER_CHUNK_DW, 64, 16, 1)
        )
        ascaleout_i8_tiles = _global_scalar_tiles(arg_ascaleout, fx.Int8, 1 << 26)
        ascaleout_i16_tiles = _global_scalar_tiles(arg_ascaleout, fx.Int16, 1 << 25)
        if kk == fx.Int32(0):
            if const_expr(BN == 64):
                ku = n_block_idx >> fx.Int32(3)
                scale_wave_grp = n_block_idx & fx.Int32(3)
                ikxdl = (n_block_idx >> fx.Int32(2)) & fx.Int32(1)
            elif const_expr(BN == 128):
                # Match shuffle_scale's physical layout for logical scale column
                # c = 2*n_block_idx + wave_grp:
                #   (ku, n4, n2) = (c//8, c%4, (c//4)%2).
                ku = n_block_idx >> fx.Int32(2)
                scale_wave_grp = (n_block_idx * fx.Int32(2) + wave_grp) & fx.Int32(3)
                ikxdl = (n_block_idx >> fx.Int32(1)) & fx.Int32(1)
            elif const_expr(BN == 384):
                # logical scale column c = 6 * n_block_idx + group
                c_a = n_block_idx * fx.Int32(6) + wave_grp
                ku = c_a >> fx.Int32(3)
                scale_wave_grp = c_a & fx.Int32(3)
                ikxdl = (c_a >> fx.Int32(2)) & fx.Int32(1)
            else:
                ku = n_block_idx >> fx.Int32(1)
                scale_wave_grp = wave_grp
                ikxdl = n_block_idx & fx.Int32(1)
            if const_expr(BM == 16):
                if const_expr(native_scale_layout):
                    # Native GEMM2 addresses one padded scale chunk per BM16
                    # block. Each A scale is duplicated for GEMM2's two N16
                    # MFMA selectors.
                    chunk = m_block_idx
                    dword_off = _layout_idx(
                        ascaleout_layout, chunk, ku, scale_wave_grp, m_lane
                    )
                    duplicated_scale = scales_per_mr[0] | (
                        scales_per_mr[0] << fx.Int32(8)
                    )
                    # ikxdl selects one of the two disjoint 16-bit halves of
                    # the dword, so a narrow store replaces the atomic merge.
                    _scalar_store(
                        ascaleout_i16_tiles,
                        dword_off * fx.Int32(2) + ikxdl,
                        duplicated_scale,
                        fx.Int16,
                    )
                else:
                    # Generic v2 GEMM2 packs two BM16 blocks into one 32-row
                    # scale chunk.
                    chunk = m_block_idx >> fx.Int32(1)
                    row_half = m_block_idx & fx.Int32(1)
                    dword_off = _layout_idx(
                        ascaleout_layout, chunk, ku, scale_wave_grp, m_lane
                    )
                    byte_pos = ikxdl * fx.Int32(2) + row_half
                    _scalar_store(
                        ascaleout_i8_tiles,
                        dword_off * fx.Int32(4) + byte_pos,
                        scales_per_mr[0],
                        fx.Int8,
                    )
            elif const_expr(num_waves == 2):
                chunk = m_block_idx
                row_half = m_lane >> fx.Int32(4)
                row_in_16 = m_lane & fx.Int32(15)
                dword_off = _layout_idx(
                    ascaleout_layout, chunk, ku, scale_wave_grp, row_in_16
                )
                byte_pos = ikxdl * fx.Int32(2) + row_half
                _scalar_store(
                    ascaleout_i8_tiles,
                    dword_off * fx.Int32(4) + byte_pos,
                    scales_per_mr[0],
                    fx.Int8,
                )
            else:
                for sub in range_constexpr(kSubBlocks):
                    chunk = m_block_idx * fx.Int32(kSubBlocks) + fx.Int32(sub)
                    dword_off = _layout_idx(
                        ascaleout_layout, chunk, ku, scale_wave_grp, m_lane
                    )
                    pair_i32 = scales_per_mr[sub * 2 + 0] | (
                        scales_per_mr[sub * 2 + 1] << fx.Int32(8)
                    )
                    addr = dword_off * fx.Int32(4) + ikxdl * fx.Int32(2)
                    _scalar_store(
                        ascaleout_i16_tiles,
                        addr // fx.Int32(2),
                        pair_i32,
                        fx.Int16,
                    )
                    if const_expr(BN == 384):
                        c_b = n_block_idx * fx.Int32(6) + grp_b
                        dword_b = _layout_idx(
                            ascaleout_layout,
                            chunk,
                            c_b >> fx.Int32(3),
                            c_b & fx.Int32(3),
                            m_lane_b & fx.Int32(15),
                        )
                        _scalar_store(
                            ascaleout_i8_tiles,
                            dword_b * fx.Int32(4)
                            + ((c_b >> fx.Int32(2)) & fx.Int32(1)) * fx.Int32(2)
                            + (m_lane_b >> fx.Int32(4)),
                            scales_b[sub],
                            fx.Int8,
                        )

    if const_expr(epi_splits > 1):
        for split in range_constexpr(epi_splits):
            if const_expr(split > 0):
                gpu.barrier()
            store_acc_split(split)
            gpu.barrier()
            run_epilogue(split)
        store_scales()
    else:
        store_acc_split(0)
        gpu.barrier()
        if wave_k == fx.Int32(0):
            if const_expr(num_waves == 2):
                run_epilogue(0)
                store_scales()
            elif const_expr(BN == 64):
                if wave_grp == fx.Int32(0):
                    run_epilogue(0)
                    store_scales()
            elif const_expr(BN == 128):
                if wave_grp < fx.Int32(2):
                    run_epilogue(0)
                    store_scales()
            else:
                run_epilogue(0)
                store_scales()


def a_tile_bytes(a_dtype, inline_quant, BK):
    """A bytes per row and K tile, in LDS and (for prequantized input) in memory."""
    if a_dtype == "fp6" and not inline_quant:
        return BK * 3 // 4
    return BK if a_dtype in ("fp8", "fp6") else BK // 2


def a_slot_pad(BM, KH_TILE):
    """Extra LDS bytes per A slot for packed fp6 rows (the only 192 B tile rows).

    Each 16-row group is preceded by 16 B, so groups are 3088 B apart instead of
    3072 B. Two operands' ds_read_b64 are then never a multiple of 512 B apart, and
    the backend cannot fuse them into one ds_read2st64_b64 -- whose result has to
    be split with register copies behind an s_waitcnt, stalling the reads."""
    return BM if KH_TILE == 192 else 0


def _bm_constants(
    BM, BN, KH_TILE, K_TILES_TOTAL, k_wave=1, epi_splits=1, k_stages=kStages
):
    kAStages = 2 if (BM == 128 and BN < 256) else k_stages + 1
    kSubBlocks = 1 if BM < 32 else BM // 32
    kMChunks = kmchunks_for(BM)
    s_aq_bytes = k_wave * kAStages * (BM * KH_TILE + a_slot_pad(BM, KH_TILE))
    s_asc_bytes = kSubBlocks * K_TILES_TOTAL * 256
    lds_acc_bytes = k_wave * lds_acc_bytes_for(BM // epi_splits, BN + ACC_LDS_PAD_DW)
    lds_bytes = max(s_aq_bytes + s_asc_bytes, lds_acc_bytes)
    return kAStages, kSubBlocks, kMChunks, lds_bytes


LDS_2WG_LIMIT = 65 * 1024

MIN_N_BLOCKS_FOR_SHALLOW_K = 4


def default_k_stages(BM, BN, KH_TILE, K_TILES_TOTAL, N_OUT, k_wave=1, epi_splits=1):
    """Pick the deepest K pipeline that still fits two workgroups per CU."""
    if N_OUT // BN < MIN_N_BLOCKS_FOR_SHALLOW_K:
        return kStages
    *_, lds = _bm_constants(BM, BN, KH_TILE, K_TILES_TOTAL, k_wave, epi_splits, kStages)
    if lds <= LDS_2WG_LIMIT:
        return kStages
    *_, lds_shallow = _bm_constants(
        BM, BN, KH_TILE, K_TILES_TOTAL, k_wave, epi_splits, 1
    )
    return 1 if lds_shallow <= LDS_2WG_LIMIT else kStages


def default_epi_splits(BM, BN, k_wave=1, num_waves=4):
    if BN in (256, 384) and num_waves == 4 and k_wave == 1 and BM == 128:
        return 2
    return 1


def compile_gemm1_a4w4_port(
    BM=32,
    use_nt=True,
    inline_quant=False,
    *,
    prefetch_hidden=False,
    D_HIDDEN,
    D_INTER,
    NE,
    BN=256,
    BK=256,
    interleave=False,
    xcd_swizzle=0,
    a_dtype="fp4",
    out_dtype="fp4",
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=7.0,
    enable_bias=False,
    native_scale_layout=False,
    num_waves=4,
    k_wave=1,
    bf16_act_quant=False,
    unsorted_topk=0,
):
    """Compile GEMM1 with expert-sorted output.

    ``unsorted_topk`` (the top-k, 0 = off): the routes are not sorted. Sorted
    block b is route b alone, with expert ``sorted_expert_ids[b]`` (topk_ids
    itself), and the kernel writes the sort outputs GEMM2 reads (sorted token
    ids, sorted weights, cumsum) and zeroes GEMM2's atomic output.
    """
    assert not unsorted_topk or inline_quant, "unsorted routes need inline quant"
    try:
        _assert_supported(
            D_HIDDEN=D_HIDDEN,
            D_INTER=D_INTER,
            BM=BM,
            use_nt=use_nt,
            inline_quant=inline_quant,
            prefetch_hidden=prefetch_hidden,
            BN=BN,
            BK=BK,
            a_dtype=a_dtype,
            out_dtype=out_dtype,
            act=act,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            swiglu_limit=swiglu_limit,
            num_waves=num_waves,
            native_scale_layout=native_scale_layout,
            k_wave=k_wave,
        )
    except NotImplementedError as exc:
        raise AssertionError(str(exc)) from exc
    KH_TILE = a_tile_bytes(a_dtype, inline_quant, BK)
    assert (
        D_HIDDEN % BK == 0
    ), f"D_HIDDEN (K) must be a multiple of {BK}, got {D_HIDDEN}"
    N_OUT = 2 * D_INTER
    assert N_OUT % BN == 0, f"2*D_INTER (N_OUT) must be a multiple of {BN}, got {N_OUT}"
    K_TILES_TOTAL = D_HIDDEN // BK
    assert (
        K_TILES_TOTAL % k_wave == 0
    ), f"D_HIDDEN/BK={K_TILES_TOTAL} must be divisible by k_wave={k_wave}"
    assert K_TILES_TOTAL // k_wave >= kStages, (
        f"K tiles per k_wave must be >= {kStages}, got " f"{K_TILES_TOTAL // k_wave}"
    )
    NUM_N_BLOCKS = N_OUT // BN

    epi_splits = default_epi_splits(BM, BN, k_wave, num_waves)
    assert (
        epi_splits >= 1 and (epi_splits & (epi_splits - 1)) == 0
    ), f"epi_splits must be a power of two, got {epi_splits}"
    if epi_splits > 1:
        assert (
            BN in (256, 384) and num_waves == 4 and k_wave == 1
        ), "epi_splits > 1 requires BN256/BN384, 4 waves, k_wave 1"
        assert (
            kmchunks_for(BM) % epi_splits == 0
        ), f"epi_splits={epi_splits} does not divide BM={BM} evenly"

    k_stages = default_k_stages(
        BM, BN, KH_TILE, K_TILES_TOTAL, N_OUT, k_wave, epi_splits
    )
    assert (
        1 <= k_stages <= K_TILES_TOTAL // k_wave
    ), f"k_stages must be in [1, {K_TILES_TOTAL // k_wave}], got {k_stages}"

    _, _, _, lds_bytes = _bm_constants(
        BM, BN, KH_TILE, K_TILES_TOTAL, k_wave, epi_splits, k_stages
    )

    variant_tag = "iq" if inline_quant else ("nt" if use_nt else "cached")
    # Preserve inline NT symbols while distinguishing cached B-weight loads.
    if inline_quant and not use_nt:
        variant_tag += "_cached"
    if prefetch_hidden:
        variant_tag += "_hpf"
    # Tag with H/INTER/NE so different shape specializations get distinct
    # kernel/smem symbols (so KIMI and non-KIMI instances never collide).
    #
    # situ_beta / situ_linear_beta / swiglu_limit are deliberately absent: they
    # are floats, so they would make ugly symbols, and they cannot collide.
    # FlyDSL's disk cache is not keyed on this symbol name but on the traced IR,
    # where all three are constants.
    gu_tag = "il" if interleave else "sep"
    name_suffix = (
        f"{a_dtype}_h{D_HIDDEN}_i{D_INTER}_ne{NE}_bm{BM}_{variant_tag}_{gu_tag}"
    )
    if native_scale_layout:
        name_suffix += "_native_scale"
    if out_dtype != "fp4":
        name_suffix += f"_o{out_dtype}"
    if act != "silu":
        name_suffix += f"_{act}"
    if enable_bias:
        name_suffix += "_bias"
    if BN != 256:
        name_suffix += f"_bn{BN}"
    if xcd_swizzle > 0:
        name_suffix += f"_xcd{xcd_swizzle}"
    if num_waves == 2:
        name_suffix += "_w2"
    if k_wave > 1:
        name_suffix += f"_kw{k_wave}"
    if epi_splits > 1:
        name_suffix += f"_es{epi_splits}"
    if bf16_act_quant:
        name_suffix += "_bf16q"
    if unsorted_topk:
        name_suffix += f"_unsorted{unsorted_topk}"

    block_threads = num_waves * k_wave * 64
    # Unsorted: dword stores per thread that zero the D_HIDDEN bf16 per token.
    zero_iters = (
        -(-(D_HIDDEN // 2) // (unsorted_topk * NUM_N_BLOCKS * block_threads))
        if unsorted_topk
        else 0
    )

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"gemm1_a4w4_port_{name_suffix}",
        known_block_size=[block_threads, 1, 1],
    )
    def gemm1_kernel(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_mind: fx.Int64,
        i32_ntok: fx.Int32,
        arg_aqout: fx.Int64,
        arg_ascaleout: fx.Int64,
        arg_hidden: fx.Int64,
        i32_hidden_row_stride_bytes: fx.Int32,
        arg_bias: fx.Int64,
        arg_topk_weights: fx.Int64,
        arg_sorted_ids: fx.Int64,
        arg_sorted_weights: fx.Int64,
        arg_out: fx.Int64,
    ):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx = gpu.thread_id("x")
        bx = gpu.block_id("x")
        tx_i32 = fx.Int32(tx)
        bx_i32 = fx.Int32(bx)
        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)
        if const_expr(unsorted_topk):
            total_m_blocks = i32_ntok * fx.Int32(unsorted_topk)
        else:
            cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
            total_m_blocks = cumsum0 // fx.Int32(BM)
        bound = total_m_blocks * fx.Int32(NUM_N_BLOCKS)

        NXCD = 8
        xq = _udiv(bound, NXCD)
        xr = _umod(bound, NXCD)

        def _xcd(pid):
            xc = _umod(pid, NXCD)
            wgid = xc * xq + (xc < xr).select(xc, xr) + _udiv(pid, NXCD)
            ng = fx.Int32(xcd_swizzle * NUM_N_BLOCKS)
            group_id = wgid // ng
            first_pid_m = group_id * fx.Int32(xcd_swizzle)
            remaining_m = total_m_blocks - first_pid_m
            sw = fx.Int32(xcd_swizzle)
            group_size_m = (remaining_m < sw).select(remaining_m, sw)
            wig = wgid % ng
            m_block = first_pid_m + (wig % group_size_m)
            n_block = wig // group_size_m
            return m_block * fx.Int32(NUM_N_BLOCKS) + n_block

        if bx_i32 < bound:
            if const_expr(unsorted_topk):
                # In place of the sort launch: block b's rows (route b, then
                # padding as the sort writes it) and cumsum, plus a zeroed output.
                b = bx_i32 // fx.Int32(NUM_N_BLOCKS)
                if (bx_i32 % fx.Int32(NUM_N_BLOCKS) == fx.Int32(0)) & (
                    tx_i32 < fx.Int32(BM)
                ):
                    row0 = tx_i32 == fx.Int32(0)
                    route = (b // fx.Int32(unsorted_topk)) | (
                        (b % fx.Int32(unsorted_topk)) << fx.Int32(24)
                    )
                    weight = global_typed_ptr(arg_topk_weights, T.f32)[b]
                    row = b * fx.Int32(BM) + tx_i32
                    global_typed_ptr(arg_sorted_ids, T.i32)[row] = row0.select(
                        route, i32_ntok
                    )
                    global_typed_ptr(arg_sorted_weights, T.f32)[row] = row0.select(
                        weight, fx.Float32(0.0)
                    )
                if bx_i32 + tx_i32 == fx.Int32(0):
                    cumsum = global_typed_ptr(arg_cumsum, T.i32)
                    cumsum[0] = total_m_blocks * fx.Int32(BM)
                    cumsum[1] = i32_ntok
                for i in range_constexpr(zero_iters):
                    dw = (fx.Int32(i) * bound + bx_i32) * fx.Int32(
                        block_threads
                    ) + tx_i32
                    if dw < i32_ntok * fx.Int32(D_HIDDEN // 2):
                        global_typed_ptr(arg_out, T.i32)[dw] = fx.Int32(0)
            if const_expr(xcd_swizzle > 0):
                tile = _xcd(bx_i32)
            else:
                tile = bx_i32
            _gemm1_body(
                lds_raw_ptr,
                arg_aq,
                arg_ascale,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_mind,
                arg_aqout,
                arg_ascaleout,
                arg_hidden,
                i32_hidden_row_stride_bytes,
                arg_bias,
                tile,
                lane,
                wave,
                use_nt,
                i32_ntok,
                total_m_blocks,
                BM=BM,
                BN=BN,
                BK=BK,
                inline_quant=inline_quant,
                prefetch_hidden=prefetch_hidden,
                a_dtype=a_dtype,
                out_dtype=out_dtype,
                act=act,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                swiglu_limit=swiglu_limit,
                enable_bias=enable_bias,
                K=D_HIDDEN,
                N_OUT=N_OUT,
                NE=NE,
                interleave=interleave,
                native_scale_layout=native_scale_layout,
                num_waves=num_waves,
                k_wave=k_wave,
                epi_splits=epi_splits,
                k_stages=k_stages,
                bf16_act_quant=bf16_act_quant,
                unsorted_topk=unsorted_topk,
            )

    @flyc.jit
    def launch_gemm1(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_mind: fx.Int64,
        i32_ntok: fx.Int32,
        i32_grid: fx.Int32,
        arg_aqout: fx.Int64,
        arg_ascaleout: fx.Int64,
        arg_hidden: fx.Int64,
        i32_hidden_row_stride_bytes: fx.Int32,
        arg_bias: fx.Int64,
        arg_topk_weights: fx.Int64,
        arg_sorted_ids: fx.Int64,
        arg_sorted_weights: fx.Int64,
        arg_out: fx.Int64,
        stream: fx.Stream,
    ):
        grid_x = fx.Int64(i32_grid)
        gemm1_kernel(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_mind,
            i32_ntok,
            arg_aqout,
            arg_ascaleout,
            arg_hidden,
            i32_hidden_row_stride_bytes,
            arg_bias,
            arg_topk_weights,
            arg_sorted_ids,
            arg_sorted_weights,
            arg_out,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    llvm_opts = {}
    if k_stages == 1:
        llvm_opts["amdgpu-sched-strategy"] = "iterative-minreg"
    if a_dtype == "fp8":
        # a8w4 stage 1: FlyDSL >= 0.5.5 (new LLVM) loses 3-5% on large shapes; reverse
        # local assignment recovers it. a4w4 keeps the defaults.
        llvm_opts["greedy-reverse-local-assignment"] = True
    if llvm_opts:
        launch_gemm1.compile_hints = {"llvm_options": llvm_opts}
    return launch_gemm1
