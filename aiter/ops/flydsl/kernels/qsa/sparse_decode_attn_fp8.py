# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sparse-decode attention over an fp8 KV pool for gfx950.

Variant of ``sparse_decode_attn`` for an fp8 (e4m3, unit-scale) KV pool. Q
stays bf16, K and V are converted fp8->bf16 (exact) in registers, QK and PV
both run on ``mfma_f32_16x16x32_bf16`` with fp32 accumulation, and P is carried
as two bf16 terms (``hi = bf16(p)`` and ``lo = bf16(p - hi)``) accumulated in
the same fp32 PV accumulator. Every running max (tile, wave, split, and the
reduce kernel's split merge of these partials) tracks sign-normalized QK,
shifted by a power of two for tiny scales. Only the difference is converted
to log2 units, so a large common QK offset cannot quantize a small logit
difference. Each wave processes a
32-token tile: two 16-row QK MFMAs (tokens permuted so each lane owns 8
consecutive tokens and the QK output is already the PV B fragment) and two
32-deep PV MFMAs (the P hi and residual terms) per 16 output dimensions. K/V
are staged directly into LDS by async global->LDS DMA; V is transposed on read
with ``ds_read_tr8_b64``.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from .sparse_decode_attn import HEAD_DIM, LOG2E, _round_up

WAVE = 64
NUM_WAVES = 4
BLOCK_THREADS = WAVE * NUM_WAVES
TILE_TOKENS = 32
# A KV split always covers whole wave rounds of 32-token tiles.
SPLIT_TOKEN_ALIGN = NUM_WAVES * TILE_TOKENS
# 16-byte XOR swizzles for the fp8 K/V LDS tiles.
V_ROW_STRIDE = HEAD_DIM
V_TILE_BYTES = TILE_TOKENS * V_ROW_STRIDE
K_TILE_BYTES = TILE_TOKENS * HEAD_DIM
# f32 epilogue rows padded by 4 elements so the 4 concurrent waves/head lanes
# spread across all 32 LDS banks instead of aliasing on one bank group.
MERGE_STRIDE = HEAD_DIM + 4


def _lds_layout(group_size: int, tokens_per_split: int) -> tuple[int, ...]:
    """Byte offsets of the LDS regions (slots, Q, denominators, V and K tiles,
    maxima, sums, tile bounds) and the total."""
    slot_bytes = _round_up(tokens_per_split * 4, 16)
    q_off = slot_bytes
    q_bytes = 16 * HEAD_DIM * 2  # bf16 Q
    denom_off = q_off + q_bytes  # single-split inverse denominator, per head
    denom_bytes = 16 * 4
    v_off = _round_up(denom_off + denom_bytes, 16)
    k_off = v_off + NUM_WAVES * V_TILE_BYTES
    merge_bytes = NUM_WAVES * group_size * MERGE_STRIDE * 4
    # K and V tiles are both dead by the epilogue, so the merge reuses them.
    v_region = max(NUM_WAVES * (V_TILE_BYTES + K_TILE_BYTES), merge_bytes)
    m_off = v_off + v_region
    l_off = m_off + NUM_WAVES * 16 * 4
    hi_off = l_off + NUM_WAVES * 16 * 4
    total_bytes = _round_up(hi_off + NUM_WAVES * 4, 16)
    return 0, q_off, denom_off, v_off, k_off, m_off, l_off, hi_off, total_bytes


def max_tokens_per_split(group_size: int, lds_bytes: int) -> int:
    """The longest split, in whole 128-token rounds, whose staged pool slots (4
    bytes a token) fit in ``lds_bytes`` next to the kernel's other LDS."""
    fixed = _lds_layout(group_size, 0)[-1]
    return (lds_bytes - fixed) // 4 // SPLIT_TOKEN_ALIGN * SPLIT_TOKEN_ALIGN


def fp8_softmax_factors(scale: float) -> tuple[float, float]:
    """Multipliers for QK and for differences of the resulting maxima."""
    # Opposite finite QK can overflow on subtraction. Shift tiny scales
    # by 23 bits so even the smallest fp32 subnormal becomes normal.
    # For |scale| >= 2^-120 any overflowing gap exceeds 255 after scaling,
    # and its exponential already rounds to zero.
    factor = 2.0**-23 if abs(scale) < 2.0**-120 else 1.0
    return (-factor if scale < 0 else factor), abs(scale * LOG2E) / factor


def _mem_barrier():
    # Pin LDS loads ahead of the async copies; without a barrier LLVM sinks
    # each slot load next to its DMA and serializes the whole gather stream.
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


@functools.cache
def build_sparse_decode_attn_fp8(
    *,
    group_size: int,
    topk: int,
    softmax_scale: float,
    single_split: bool,
    row_req_i64: bool,
    seq_lens_i64: bool,
    num_splits: int,
    tokens_per_split: int,
    slot_offsets_i32: bool = True,
):
    """Compile-time specialization of the fp8 attention kernel and its launcher."""
    assert 1 <= group_size <= 16, group_size
    G = group_size
    NS = int(num_splits)
    TPS = int(tokens_per_split)
    assert TPS % SPLIT_TOKEN_ALIGN == 0, (TPS, SPLIT_TOKEN_ALIGN)
    slot_iters = (TPS + BLOCK_THREADS - 1) // BLOCK_THREADS
    PIPELINE = TPS > SPLIT_TOKEN_ALIGN
    HROUNDS = (G + NUM_WAVES - 1) // NUM_WAVES

    slot_off, q_off, denom_off, v_off, k_off, m_off, l_off, hi_off, total_bytes = (
        _lds_layout(G, TPS)
    )

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, total_bytes // 4, 16]

    def _gptr(base, elem_ty, align):
        ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Global, align)
        return fx.recast_iter(ty, base)

    def _load_i32(base, idx):
        return fx.ptr_load(fx.add_offset(_gptr(base, fx.Int32, 4), idx))

    def _load_i64_as_i32(base, idx):
        return fx.Int32(fx.ptr_load(fx.add_offset(_gptr(base, fx.Int64, 8), idx)))

    _load_row_req = _load_i64_as_i32 if row_req_i64 else _load_i32
    _load_seq_len = _load_i64_as_i32 if seq_lens_i64 else _load_i32
    qk_factor, exponent_factor = fp8_softmax_factors(float(softmax_scale))
    scale_abs = fx.Float32(exponent_factor)
    fp8_unit_scale = fx.Float32(1.0)

    def _fp8x8_to_bf16(raw):
        """8 fp8 (v2i32, one 8-byte LDS load) -> 8 bf16, exact (no pool scales)."""
        halves = []
        for w in range_constexpr(2):
            for hi_half in (False, True):
                pair = fx.Vector(
                    rocdl.cvt_scalef32_pk_bf16_fp8(
                        T.vec(2, T.bf16),
                        raw[w].ir_value(),
                        fp8_unit_scale.ir_value(),
                        hi_half,
                    )
                )
                halves += [pair[0], pair[1]]
        return fx.Vector.from_elements(halves, dtype=fx.BFloat16)

    @flyc.kernel(known_block_size=(BLOCK_THREADS, 1, 1))
    def sparse_decode_attn_fp8_kernel(
        q_ptr: fx.Pointer,
        k_ptr: fx.Pointer,
        v_ptr: fx.Pointer,
        req_to_token_ptr: fx.Pointer,
        row_req_ptr: fx.Pointer,
        indices_ptr: fx.Pointer,
        seq_lens_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        num_kv_heads: fx.Int32,
        indices_stride: fx.Int32,
        req_to_token_stride: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        warp = tid // WAVE
        lane = tid % WAVE
        g = lane // 16
        s = lane % 16
        row = fx.Int32(gpu.block_id("x"))
        kvh = fx.Int32(gpu.block_id("y"))
        split = fx.Int32(gpu.block_id("z"))

        q = _gptr(q_ptr, fx.BFloat16, 16)
        k_cache = _gptr(k_ptr, fx.Int8, 16)
        v_cache = _gptr(v_ptr, fx.Int8, 16)
        req_to_token = _gptr(req_to_token_ptr, fx.Int32, 4)
        indices = _gptr(indices_ptr, fx.Int32, 4)

        v8_bf16 = fx.Vector.make_type(8, fx.BFloat16)
        v2_i32 = fx.Vector.make_type(2, fx.Int32)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_base = fx.recast_iter(fx.Uint8, lds.buf.ptr)
        lds_base16 = fx.recast_iter(
            fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16), lds.buf.ptr
        )
        g2s_atom = fx.make_copy_atom(fx.rocdl.cdna4.GlobalLoadAsyncLDS128b(), 128)
        copy16_layout = fx.make_layout(16, 1)

        def _lds_ptr(byte_off, elem_ty, align=None):
            p = fx.add_offset(lds_base, fx.make_int_tuple(byte_off))
            a = dsl_size_of(elem_ty) if align is None else align
            ptr_ty = fx.PointerType.get(elem_ty.ir_type, fx.AddressSpace.Shared, a)
            return fx.recast_iter(ptr_ty, p)

        def _lds_load(byte_off, elem_ty):
            return fx.ptr_load(_lds_ptr(byte_off, elem_ty))

        def _lds_load_vec(byte_off, elem_ty, n):
            return fx.ptr_load(
                _lds_ptr(byte_off, elem_ty), result_type=fx.Vector.make_type(n, elem_ty)
            )

        def _lds_store(byte_off, elem_ty, value, align=None):
            fx.ptr_store(value, _lds_ptr(byte_off, elem_ty, align))

        def _lds_zero16(byte_off):
            # Zero one 16-byte V chunk; a masked token may map to a pool slot
            # holding NaN (an unreferenced slot), which 0 * V would leak.
            _lds_store(byte_off, fx.Int32, fx.Vector.filled(4, 0, fx.Int32), 16)

        # ---- Q global loads early: overlap with the slot chain below ----
        hq = num_kv_heads * G
        q_row = warp * 4 + g
        q_valid = q_row < G
        q_head = q_valid.select(q_row, fx.Int32(0))
        q_elem = (row * hq + kvh * G + q_head) * HEAD_DIM + s * 16
        q_u0 = fx.ptr_load(fx.add_offset(q, q_elem), result_type=v8_bf16)
        q_u1 = fx.ptr_load(fx.add_offset(q, q_elem + 8), result_type=v8_bf16)

        # ---- Prologue: this split's positions -> pool slots in LDS ----
        req = _load_row_req(row_req_ptr, row)
        seq_len = _load_seq_len(seq_lens_ptr, row)
        split_start = split * fx.Int32(TPS)
        idx_row = fx.Int64(row) * fx.Int64(indices_stride)
        r2t_row = fx.Int64(req) * fx.Int64(req_to_token_stride)
        zero_i32 = fx.Int32(0)
        hi = zero_i32
        slot_locals = []
        slot_in_range = []
        slot_pos = []
        for j in range_constexpr(slot_iters):
            local = tid + j * BLOCK_THREADS
            tok = split_start + local
            if const_expr((j + 1) * BLOCK_THREADS <= TPS):
                in_range = tok < topk
            else:
                in_range = (local < TPS) & (tok < topk)
            safe_tok = fx.Int64(in_range.select(tok, zero_i32))
            slot_locals.append(local)
            slot_in_range.append(in_range)
            slot_pos.append(fx.ptr_load(fx.add_offset(indices, idx_row + safe_tok)))
        slot_valid = []
        slot_raw = []
        for j in range_constexpr(slot_iters):
            valid = slot_in_range[j] & (slot_pos[j] >= 0) & (slot_pos[j] < seq_len)
            safe_pos = fx.Int64(valid.select(slot_pos[j], zero_i32))
            slot_valid.append(valid)
            slot_raw.append(
                fx.ptr_load(fx.add_offset(req_to_token, r2t_row + safe_pos))
            )
        _mem_barrier()
        for j in range_constexpr(slot_iters):
            local = slot_locals[j]
            slot = slot_valid[j].select(slot_raw[j], fx.Int32(-1))
            if const_expr(slot_offsets_i32):
                slot = (slot >= 0).select(
                    slot * fx.Int32(num_kv_heads) * fx.Int32(HEAD_DIM),
                    fx.Int32(-1),
                )
            if const_expr((j + 1) * BLOCK_THREADS <= TPS):
                _lds_store(slot_off + local * 4, fx.Int32, slot, 4)
            else:
                if local < TPS:
                    _lds_store(slot_off + local * 4, fx.Int32, slot, 4)
            hi = fx.max(hi, slot_valid[j].select(local + 1, zero_i32))
        for sh in (32, 16, 8, 4, 2, 1):
            hi = fx.max(hi, hi.shuffle_xor(sh, WAVE))
        if lane == 0:
            _lds_store(hi_off + warp * 4, fx.Int32, hi, 4)

        # Slots are visible to every wave before the K/V DMA starts.
        gpu.barrier()

        # Lane s owns query head s.
        hi_w = _lds_load_vec(hi_off, fx.Int32, NUM_WAVES)
        hi = fx.max(fx.max(hi_w[0], hi_w[1]), fx.max(hi_w[2], hi_w[3]))
        num_tiles = (hi + (TILE_TOKENS - 1)) // TILE_TOKENS
        slot_stride = fx.Int64(num_kv_heads) * fx.Int64(HEAD_DIM)
        kv_head_off = fx.Int64(kvh) * fx.Int64(HEAD_DIM)
        wave_v_off = v_off + warp * V_TILE_BYTES
        wave_k_off = k_off + warp * K_TILE_BYTES
        neg_inf = fx.Float32(float("-inf"))
        zero_f = fx.Float32(0.0)
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
        kx_s = (s % 4) | (((s // 4) & 1) << 2)
        v_tok_lane = 8 * g + s // 2
        v_lane_row = wave_v_off + v_tok_lane * HEAD_DIM + 8 * (s % 2)
        v_swz_s = s // 2
        k_row0 = wave_k_off + (8 * (s // 4) + (s % 4)) * HEAD_DIM + 8 * (g % 2)
        k_row1 = k_row0 + 4 * HEAD_DIM
        n_iters = (num_tiles - warp + (NUM_WAVES - 1)) // NUM_WAVES

        # ---- Prologue K/V prefetch overlaps the Q staging below ----
        pref_tile = warp * TILE_TOKENS
        pref_slots = [
            _lds_load(slot_off + (pref_tile + p * 4 + g) * 4, fx.Int32)
            for p in range_constexpr(TILE_TOKENS // 4)
        ]
        _mem_barrier()
        for p in range_constexpr(TILE_TOKENS // 4):
            tokp = p * 4 + g
            safe_i = (pref_slots[p] >= 0).select(pref_slots[p], zero_i32)
            safe = (
                fx.Int64(safe_i)
                if const_expr(slot_offsets_i32)
                else fx.Int64(safe_i) * slot_stride
            )
            tk = fx.Int32(tokp)
            k_swz = (tk & 3) | (((tk >> 3) & 1) << 2)
            goff = safe + kv_head_off + (s ^ k_swz) * 16
            kdst = wave_k_off + tokp * HEAD_DIM + s * 16
            src_k = fx.make_view(fx.add_offset(k_cache, goff), copy16_layout)
            dst_k = fx.make_view(fx.add_offset(lds_base16, kdst), copy16_layout)
            fx.copy_atom_call(g2s_atom, src_k, dst_k)
        rocdl.asyncmark()
        if const_expr(not PIPELINE):
            for p in range_constexpr(TILE_TOKENS // 4):
                tokp = p * 4 + g
                safe_i = (pref_slots[p] >= 0).select(pref_slots[p], zero_i32)
                safe = (
                    fx.Int64(safe_i)
                    if const_expr(slot_offsets_i32)
                    else fx.Int64(safe_i) * slot_stride
                )
                tk = fx.Int32(tokp)
                vdst = wave_v_off + tokp * HEAD_DIM + s * 16
                if pref_slots[p] >= 0:
                    goff = safe + kv_head_off + (s ^ (tk & 7)) * 16
                    src_v = fx.make_view(fx.add_offset(v_cache, goff), copy16_layout)
                    # The DMA writes lane i at M0 + i*16 with M0 = the lowest
                    # active lane's LDS pointer, so pass the wave-uniform 4-token
                    # group base; a masked first lane diverts from this branch and
                    # would otherwise shift the copy into another group's rows.
                    dst_v = fx.make_view(
                        fx.add_offset(lds_base16, wave_v_off + p * 4 * HEAD_DIM),
                        copy16_layout,
                    )
                    fx.copy_atom_call(g2s_atom, src_v, dst_v)
                else:
                    _lds_zero16(vdst)
            rocdl.asyncmark()

        # ---- Stage Q as bf16 [16 heads][256] ----
        _lds_store(q_off + (q_row * HEAD_DIM + s * 16) * 2, fx.BFloat16, q_u0, 16)
        _lds_store(q_off + (q_row * HEAD_DIM + s * 16 + 8) * 2, fx.BFloat16, q_u1, 16)
        gpu.barrier()

        q_ops = [
            _lds_load_vec(
                q_off + (s * HEAD_DIM + 32 * step + 8 * g) * 2, fx.BFloat16, 8
            )
            for step in range_constexpr(HEAD_DIM // 32)
        ]

        init = [neg_inf, zero_f] + [zero4 for _ in range_constexpr(16)]
        for it, state in range(fx.Int32(0), n_iters, fx.Int32(1), init=init):
            m_old = state[0]
            l_old = state[1]
            o_acc = [fx.Vector(state[2 + m]) for m in range_constexpr(16)]
            it_i32 = fx.Int32(it)
            tile_local = (warp + it_i32 * NUM_WAVES) * TILE_TOKENS

            slots_lo = _lds_load_vec(slot_off + (tile_local + 8 * g) * 4, fx.Int32, 4)
            slots_hi = _lds_load_vec(
                slot_off + (tile_local + 8 * g + 4) * 4, fx.Int32, 4
            )
            if const_expr(PIPELINE):
                stage_slots = [
                    _lds_load(slot_off + (tile_local + p * 4 + g) * 4, fx.Int32)
                    for p in range_constexpr(TILE_TOKENS // 4)
                ]
                _mem_barrier()
                # V_cur group; K_cur from the previous iteration is older.
                for p in range_constexpr(TILE_TOKENS // 4):
                    tokp = p * 4 + g
                    safe_i = (stage_slots[p] >= 0).select(stage_slots[p], zero_i32)
                    safe = (
                        fx.Int64(safe_i)
                        if const_expr(slot_offsets_i32)
                        else fx.Int64(safe_i) * slot_stride
                    )
                    tk = fx.Int32(tokp)
                    vdst = wave_v_off + tokp * HEAD_DIM + s * 16
                    if stage_slots[p] >= 0:
                        goff = safe + kv_head_off + (s ^ (tk & 7)) * 16
                        src_v = fx.make_view(
                            fx.add_offset(v_cache, goff), copy16_layout
                        )
                        # The DMA writes lane i at M0 + i*16 with M0 = the lowest
                        # active lane's LDS pointer, so pass the wave-uniform
                        # 4-token group base; a masked first lane diverts from
                        # this branch and would otherwise shift the copy into
                        # another group's rows.
                        dst_v = fx.make_view(
                            fx.add_offset(lds_base16, wave_v_off + p * 4 * HEAD_DIM),
                            copy16_layout,
                        )
                        fx.copy_atom_call(g2s_atom, src_v, dst_v)
                    else:
                        _lds_zero16(vdst)
                rocdl.asyncmark()
                rocdl.wait_asyncmark(1)

                # Read K_cur into registers, then reuse the K buffer for K_next.
                k0_ops = []
                k1_ops = []
                for step in range_constexpr(HEAD_DIM // 32):
                    c0 = (2 * step + g // 2) ^ kx_s
                    k0_ops.append(_lds_load_vec(k_row0 + c0 * 16, fx.Int32, 2))
                    k1_ops.append(_lds_load_vec(k_row1 + c0 * 16, fx.Int32, 2))
                _mem_barrier()
                rocdl.s_waitcnt(lgkmcnt=0)

                next_it = (it_i32 + fx.Int32(1) < n_iters).select(
                    it_i32 + fx.Int32(1), it_i32
                )
                next_tile = (warp + next_it * NUM_WAVES) * TILE_TOKENS
                next_slots = [
                    _lds_load(slot_off + (next_tile + p * 4 + g) * 4, fx.Int32)
                    for p in range_constexpr(TILE_TOKENS // 4)
                ]
                _mem_barrier()
                for p in range_constexpr(TILE_TOKENS // 4):
                    tokp = p * 4 + g
                    safe_i = (next_slots[p] >= 0).select(next_slots[p], zero_i32)
                    safe = (
                        fx.Int64(safe_i)
                        if const_expr(slot_offsets_i32)
                        else fx.Int64(safe_i) * slot_stride
                    )
                    tk = fx.Int32(tokp)
                    k_swz = (tk & 3) | (((tk >> 3) & 1) << 2)
                    goff = safe + kv_head_off + (s ^ k_swz) * 16
                    kdst = wave_k_off + tokp * HEAD_DIM + s * 16
                    src_k = fx.make_view(fx.add_offset(k_cache, goff), copy16_layout)
                    dst_k = fx.make_view(fx.add_offset(lds_base16, kdst), copy16_layout)
                    fx.copy_atom_call(g2s_atom, src_k, dst_k)
                rocdl.asyncmark()
            else:
                # Single-iteration waves already prefetched K and V above.
                _mem_barrier()
                rocdl.wait_asyncmark(1)
                k0_ops = []
                k1_ops = []
                for step in range_constexpr(HEAD_DIM // 32):
                    c0 = (2 * step + g // 2) ^ kx_s
                    k0_ops.append(_lds_load_vec(k_row0 + c0 * 16, fx.Int32, 2))
                    k1_ops.append(_lds_load_vec(k_row1 + c0 * 16, fx.Int32, 2))
                _mem_barrier()

            # ---- QK: 2 x 16-token M-tiles, 8 K-steps of 32 dims ----
            acc0 = zero4
            acc1 = zero4
            for step in range_constexpr(HEAD_DIM // 32):
                # Exact QK: bf16 Q x fp8->bf16 K, fp32 accumulation.  Same M/token
                # permutation as the fp8 path, so acc0/acc1 keep the PV B layout.
                k0_b = _fp8x8_to_bf16(k0_ops[step])
                k1_b = _fp8x8_to_bf16(k1_ops[step])
                acc0 = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [k0_b, q_ops[step], acc0, 0, 0, 0]
                    )
                )
                acc1 = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [k1_b, q_ops[step], acc1, 0, 0, 0]
                    )
                )

            # ---- Mask + online softmax ----
            # Keep the max on sign-normalized QK (with an optional power
            # of two), so subtracting a nearby logit is exact (Sterbenz) and
            # only the difference is scaled. Multiplying each QK by
            # scale * log2(e) first would quantify a small difference against
            # the large common offset (122880/16*log2e = 11080 has a 2^-10
            # ulp, turning a 1/256 logit gap into 5 ulps).
            valid_lo = [slots_lo[v] >= 0 for v in range_constexpr(4)]
            valid_hi = [slots_hi[v] >= 0 for v in range_constexpr(4)]
            if const_expr(qk_factor != 1.0):
                u_lo = [
                    fx.Float32(acc0[v]) * fx.Float32(qk_factor)
                    for v in range_constexpr(4)
                ]
                u_hi = [
                    fx.Float32(acc1[v]) * fx.Float32(qk_factor)
                    for v in range_constexpr(4)
                ]
            else:
                u_lo = [fx.Float32(acc0[v]) for v in range_constexpr(4)]
                u_hi = [fx.Float32(acc1[v]) for v in range_constexpr(4)]
            sc = [valid_lo[v].select(u_lo[v], neg_inf) for v in range_constexpr(4)] + [
                valid_hi[v].select(u_hi[v], neg_inf) for v in range_constexpr(4)
            ]
            tile_max = fx.maxnumf(
                fx.maxnumf(fx.maxnumf(sc[0], sc[1]), fx.maxnumf(sc[2], sc[3])),
                fx.maxnumf(fx.maxnumf(sc[4], sc[5]), fx.maxnumf(sc[6], sc[7])),
            )
            tile_max = fx.maxnumf(tile_max, tile_max.shuffle_xor(16, WAVE))
            tile_max = fx.maxnumf(tile_max, tile_max.shuffle_xor(32, WAVE))
            m_new = fx.maxnumf(m_old, tile_max)
            m_safe = (m_new > neg_inf).select(m_new, zero_f)
            alpha = (m_old > neg_inf).select(
                fx.exp2((m_old - m_safe) * scale_abs, fastmath="fast"), zero_f
            )
            probs = [
                valid_lo[v].select(
                    fx.exp2((u_lo[v] - m_safe) * scale_abs, fastmath="fast"), zero_f
                )
                for v in range_constexpr(4)
            ] + [
                valid_hi[v].select(
                    fx.exp2((u_hi[v] - m_safe) * scale_abs, fastmath="fast"), zero_f
                )
                for v in range_constexpr(4)
            ]
            l_new = l_old * alpha + (
                ((probs[0] + probs[1]) + (probs[2] + probs[3]))
                + ((probs[4] + probs[5]) + (probs[6] + probs[7]))
            )

            # Two bf16 P terms carry ~16 bits: one bf16 term rounds p against
            # the tile's running max, and a value just above a bf16 midpoint
            # (e.g. exp(-2^-9) -> 1.0) can collapse a probability pair that
            # shares this 32-token tile; the residual keeps the difference.
            # The bf16 hi is rounded
            # in integer ops because the FlyDSL canonicalizer folds
            # extf(truncf(p)) back to p, which would zero the residual.
            p_f32 = fx.Vector.from_elements(probs, dtype=fx.Float32)
            p_u = p_f32.bitcast(fx.Uint32)
            p_hi_u = (
                p_u + fx.Uint32(0x7FFF) + ((p_u >> fx.Uint32(16)) & fx.Uint32(1))
            ) & fx.Uint32(0xFFFF0000)
            p_hi_f32 = p_hi_u.bitcast(fx.Float32)
            p_op = p_hi_f32.to(fx.BFloat16)
            p_lo_op = (p_f32 - p_hi_f32).to(fx.BFloat16)

            # ---- PV: V (A) x P (B), output [dim][head] ----
            if const_expr(PIPELINE):
                rocdl.wait_asyncmark(1)  # drains V_cur, leaves K_next
            else:
                rocdl.wait_asyncmark(0)
            v_ops = [
                fx.Vector(
                    rocdl.ds_read_tr8_b64(
                        v2_i32,
                        fx.to_llvm_ptr(
                            _lds_ptr(v_lane_row + (m ^ v_swz_s) * 16, fx.Uint8, 8)
                        ),
                    ).result
                )
                for m in range_constexpr(16)
            ]
            _mem_barrier()
            new_o = []
            for m in range_constexpr(16):
                v_op = _fp8x8_to_bf16(v_ops[m])
                o_hi = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [v_op, p_op, o_acc[m] * alpha, 0, 0, 0]
                    )
                )
                # Both P terms accumulate into the same fp32 accumulator.
                new_o.append(
                    fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.f32x4, [v_op, p_lo_op, o_hi, 0, 0, 0]
                        )
                    )
                )

            results = yield [m_new, l_new] + new_o

        rocdl.wait_asyncmark(0)

        m_w = results[0]
        l_w = results[1]
        o_w = [fx.Vector(results[2 + m]) for m in range_constexpr(16)]

        # ---- Epilogue: merge the four waves, then write partials/output ----
        def _max4(xs):
            return fx.maxnumf(fx.maxnumf(xs[0], xs[1]), fx.maxnumf(xs[2], xs[3]))

        def _per_wave(base_off, head):
            return [
                _lds_load(base_off + (w * 16 + head) * 4, fx.Float32)
                for w in range_constexpr(NUM_WAVES)
            ]

        l_w = l_w + l_w.shuffle_xor(16, WAVE)
        l_w = l_w + l_w.shuffle_xor(32, WAVE)
        if (g == 0) & (s < G):
            _lds_store(m_off + (warp * 16 + s) * 4, fx.Float32, m_w, 4)
            _lds_store(l_off + (warp * 16 + s) * 4, fx.Float32, l_w, 4)
        gpu.barrier()
        if s < G:
            m_max = _max4(_per_wave(m_off, s))
            m_max_safe = (m_max > neg_inf).select(m_max, zero_f)
            own_scale = (m_w > neg_inf).select(
                fx.exp2((m_w - m_max_safe) * scale_abs, fastmath="fast"), zero_f
            )
            for m in range_constexpr(16):
                _lds_store(
                    v_off + ((warp * G + s) * MERGE_STRIDE + 16 * m + 4 * g) * 4,
                    fx.Float32,
                    o_w[m] * own_scale,
                    4,
                )

        out = _gptr(out_ptr, fx.BFloat16, 2)
        part_m = _gptr(part_m_ptr, fx.Float32, 4)
        part_l = _gptr(part_l_ptr, fx.Float32, 4)
        part_o = _gptr(part_o_ptr, fx.Float32, 16)
        if (warp == 0) & (g == 0) & (s < G):
            hm = _per_wave(m_off, s)
            hl = _per_wave(l_off, s)
            h_max = _max4(hm)
            h_max_safe = (h_max > neg_inf).select(h_max, zero_f)
            h_sum = zero_f
            for w in range_constexpr(NUM_WAVES):
                h_sum = h_sum + hl[w] * (hm[w] > neg_inf).select(
                    fx.exp2((hm[w] - h_max_safe) * scale_abs, fastmath="fast"),
                    zero_f,
                )
            if const_expr(single_split):
                inv_denom = (h_sum > zero_f).select(
                    fx.Float32(rocdl.rcp(T.f32, h_sum)), zero_f
                )
                _lds_store(denom_off + s * 4, fx.Float32, inv_denom, 4)
            else:
                part = ((row * num_kv_heads + kvh) * NS + split) * G + s
                fx.ptr_store(h_max, fx.add_offset(part_m, part))
                fx.ptr_store(h_sum, fx.add_offset(part_l, part))
        gpu.barrier()

        # Each wave drains ceil(G/4) heads; its 64 lanes cover all 256 dims
        # four at a time with 16-byte LDS/global accesses.
        d4 = lane * 4
        for hr in range_constexpr(HROUNDS):
            h = warp + hr * NUM_WAVES
            if h < G:
                o_acc4 = fx.Vector.filled(4, 0.0, fx.Float32)
                for w in range_constexpr(NUM_WAVES):
                    o_off = v_off + ((w * G + h) * MERGE_STRIDE + d4) * 4
                    o_acc4 = o_acc4 + _lds_load_vec(o_off, fx.Float32, 4)
                if const_expr(single_split):
                    inv_denom = _lds_load(denom_off + h * 4, fx.Float32)
                    o_vec4 = o_acc4 * fx.full(4, inv_denom, fx.Float32)
                    fx.ptr_store(
                        o_vec4.to(fx.BFloat16),
                        fx.add_offset(out, (row * hq + kvh * G + h) * HEAD_DIM + d4),
                    )
                else:
                    # The split's unnormalized sum(exp * V) in fp32; the merge
                    # divides once, so a split's output is never rounded first.
                    part = ((row * num_kv_heads + kvh) * NS + split) * G + h
                    fx.ptr_store(
                        o_acc4,
                        fx.add_offset(part_o, fx.Int64(part) * HEAD_DIM + fx.Int64(d4)),
                    )

    @flyc.jit
    def launch(
        q_ptr: fx.Pointer,
        k_ptr: fx.Pointer,
        v_ptr: fx.Pointer,
        req_to_token_ptr: fx.Pointer,
        row_req_ptr: fx.Pointer,
        indices_ptr: fx.Pointer,
        seq_lens_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        part_m_ptr: fx.Pointer,
        part_l_ptr: fx.Pointer,
        part_o_ptr: fx.Pointer,
        num_rows: fx.Int32,
        num_kv_heads: fx.Int32,
        num_splits: fx.Int32,
        tokens_per_split: fx.Int32,
        indices_stride: fx.Int32,
        req_to_token_stride: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        with CompilationContext.compile_hints({"fastmath": "contract"}):
            sparse_decode_attn_fp8_kernel(
                q_ptr,
                k_ptr,
                v_ptr,
                req_to_token_ptr,
                row_req_ptr,
                indices_ptr,
                seq_lens_ptr,
                out_ptr,
                part_m_ptr,
                part_l_ptr,
                part_o_ptr,
                num_kv_heads,
                indices_stride,
                req_to_token_stride,
            ).launch(
                grid=(num_rows, num_kv_heads, NS),
                block=(BLOCK_THREADS, 1, 1),
                stream=stream,
            )

    return launch
