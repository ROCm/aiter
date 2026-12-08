# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sage attention forward for gfx1201 (RDNA4): INT8 Q K^T, FP8 P V.

The inputs are what ``aiter.ops.triton.quant.sage_attention_quant_wrappers.sage_quant``
produces (the scheme of the Triton ``fav3_sage`` kernel): Q and K as int8 with one
fp32 scale per (batch, head, block) -- the Q block is BLOCK_M rows, the K block
BLOCK_N rows -- with ``softmax_scale * log2(e)`` folded into Q and K smoothed
upstream; V as fp8 (e4m3) with one fp32 scale per (batch, head, channel); O in
bf16 / f16.

Structure (one workgroup per (batch, BLOCK_M query rows, head)):
  - Each wave owns ROW_GROUPS x 16 query rows. GEMM1 runs on the IU8 WMMA with
    an i32 accumulator; every K fragment read from LDS feeds one WMMA per row
    group. The scores are dequantized by ``q_scale[q block] * k_scale[kv block]``
    inside the exp2 argument; the running max is kept in dequantized log2 units
    (Q carries softmax_scale * log2 e, so no further softmax scale is applied).
  - P is packed to fp8 with a 2^8 lift that cancels in P / l, and GEMM2 runs
    on the FP8 WMMA. The per-channel V scale is applied with 1 / l at the end.
  - With ``return_lse`` the kernel also writes the row log-sum-exp (natural
    log, fp32 ``[batch, heads, seq]``) of the scores it saw: ln 2 * (m + log2 l
    - 8). Without it the LSE code is not compiled.
  - K and V tiles are double-buffered in LDS: one barrier per tile; the tile
    two ahead is loaded into registers while the current tile is computed.
  - V is read either as BSHD (transposed into LDS with byte stores) or, with
    ``v_transposed``, as ``[batch, heads, head_dim, padded_seq]`` rows (the row
    length a multiple of BLOCK_N, zeros past the KV length) stored to LDS as
    they are.

WMMA 16x16x16 register layout (wave32): A/B operands are two i32 registers with
8 packed 8-bit values per lane (lane16 = row, klane*8 = k offset); the result is
8 accumulator values per lane, element si = C[klane*8+si][lane16].

Requires head_dim % 32 == 0 and head_dim >= 64; Q heads a multiple of K/V heads.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import (
    const_expr,
    gpu,
    range_constexpr,
)
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw

from ..layout_utils import crd2idx, idx2crd
from ..tensor_shim import (
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .flash_attn_func_common import flatten_scores, mask_scores

# E4M3FN tops out at 448, so 2**8 = 256 is the largest exact power-of-two lift
# that keeps the maximum scaled softmax probability in range.
_FP8_PROBABILITY_LOG2_SCALE = 8.0
_LN2 = math.log(2.0)
LDS_BUFFERS = 2
LDS_PAD_BYTES = 8  # row strides stay multiples of 8 bytes (one WMMA fragment)


def _fmul_scalar(a, b):
    """Typed scalar FP math; launch compile hints carry the fast-math policy."""
    return fx.Float32(a) * fx.Float32(b)


def _fadd_scalar(a, b):
    return fx.Float32(a) + fx.Float32(b)


def _fsub_scalar(a, b):
    return fx.Float32(a) - fx.Float32(b)


def _fmax(a, b):
    return fx.maxnumf(a, b)


def _fmul_vec(a, b):
    return (Vec(a) * Vec(b)).ir_value()


def _wave32_peer(value):
    return fx.Float32(value).shuffle_xor(16, 32)


def _pack_probabilities_fp8(probabilities, quantized_sum):
    """Pack eight probabilities and add their quantized values to the sum."""
    i32_ty = fx.Int32.ir_type
    zero_i32 = fx.Int32(0).ir_value()
    packed0 = fx.rocdl.cvt_pk_fp8_f32(
        i32_ty, probabilities[0], probabilities[1], zero_i32, 0
    )
    packed0 = fx.rocdl.cvt_pk_fp8_f32(
        i32_ty, probabilities[2], probabilities[3], packed0, 1
    )
    packed1 = fx.rocdl.cvt_pk_fp8_f32(
        i32_ty, probabilities[4], probabilities[5], zero_i32, 0
    )
    packed1 = fx.rocdl.cvt_pk_fp8_f32(
        i32_ty, probabilities[6], probabilities[7], packed1, 1
    )

    packed_ones = fx.Int32(0x38383838).ir_value()  # Four E4M3 1.0 values.
    quantized_sum = fx.rocdl.dot4_f32_fp8_fp8_(
        T.f32,
        packed0,
        packed_ones,
        quantized_sum,
    )
    quantized_sum = fx.rocdl.dot4_f32_fp8_fp8_(
        T.f32,
        packed1,
        packed_ones,
        quantized_sum,
    )
    return [packed0, packed1], quantized_sum


def _update_online_softmax(
    raw_scores,
    score_scale,
    m_running,
    l_running,
    o_accs,
    probability_log2_scale,
    c_zero_f,
    *,
    num_scores,
    d_chunks,
):
    """Online softmax on dequantized int32 scores.

    ``raw_scores`` are the fp32-converted i32 accumulator values (masked
    entries are -inf); ``score_scale`` is the tile's ``q_scale * k_scale``,
    already including softmax_scale * log2 e. The running max is kept in
    scaled units, so the scale is applied once per score inside the exp2
    argument.
    """
    local_max = raw_scores[0]
    for idx in range_constexpr(num_scores - 1):
        local_max = _fmax(local_max, raw_scores[idx + 1])
    row_max_raw = _fmax(local_max, _wave32_peer(local_max))
    row_max = _fmul_scalar(row_max_raw, score_scale)
    m_new = _fmax(m_running, row_max)

    corr = fx.exp2(_fsub_scalar(m_running, m_new), fastmath="fast")
    neg_m_lifted = _fadd_scalar(_fsub_scalar(c_zero_f, m_new), probability_log2_scale)

    packed_probabilities = []
    local_sum = _raw(c_zero_f)
    for pack_idx in range_constexpr(num_scores // 8):
        base = pack_idx * 8
        probabilities = []
        for idx in range(8):
            arg = fx.math.fma(raw_scores[base + idx], _raw(score_scale), neg_m_lifted)
            probabilities.append(fx.exp2(arg, fastmath="fast"))
        packed, local_sum = _pack_probabilities_fp8(probabilities, local_sum)
        packed_probabilities.append(packed)

    tile_sum = _fadd_scalar(local_sum, _wave32_peer(local_sum))
    l_new = _fadd_scalar(_fmul_scalar(corr, l_running), tile_sum)
    corr_vec = fx.Vector.from_elements([corr], fx.Float32).broadcast_to(8).ir_value()
    for chunk in range_constexpr(d_chunks):
        o_accs[chunk] = _fmul_vec(o_accs[chunk], corr_vec)
    return packed_probabilities, m_new, l_new, o_accs


def get_sage_attn_lds_bytes(head_dim: int, block_n: int) -> int:
    """Return the kernel's exact static LDS allocation (two K and two V tiles)."""
    k_bytes = block_n * (head_dim + LDS_PAD_BYTES)
    v_bytes = head_dim * (block_n + LDS_PAD_BYTES)
    return LDS_BUFFERS * (k_bytes + v_bytes)


def build_sage_attn_module(
    num_heads,
    head_dim,
    num_kv_heads=None,
    causal=False,
    dtype_str="bf16",
    waves_per_eu=2,
    block_m=None,
    block_n=None,
    row_groups=2,
    v_transposed=False,
    qkv_layout="bshd",
    tail_mask=False,
    cross_attn=False,
    return_lse=False,
    unsafe_fp_math=True,
    fast_fp_math=True,
    daz=True,
):
    """Build the gfx1201 Sage attention kernel for one (heads, head_dim, tiles).

    Args:
        num_heads, num_kv_heads: Q heads and K/V heads (GQA when they differ).
        causal: causal mask (self-attention only).
        dtype_str: output type, "bf16" or "f16".
        block_m, block_n: query rows per workgroup and keys per LDS tile;
            they are also the Q and K scale blocks.
        row_groups: 16-row groups per wave (1 or 2); 2 halves the LDS reads
            per WMMA at twice the accumulator registers.
        v_transposed: V arrives as ``[batch, kv_heads, head_dim, seq]``.
        qkv_layout: "bshd" or "bhsd" for Q, K and O (V follows v_transposed).
        tail_mask: the KV length may not be a multiple of block_n; K/V rows
            past it read the last real row and their scores are masked.
        cross_attn: the KV length differs from the Q length.
        return_lse: also store the per-row log-sum-exp (fp32, natural log).
    """
    # ---- WMMA / wave32 constants ----
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    WMMA_LANE_K = 8
    K_SUB_N = 32
    ROW_GROUPS = int(row_groups)
    ROWS_PER_WAVE = WMMA_M * ROW_GROUPS

    BLOCK_M = block_m if block_m is not None else 256
    BLOCK_N = block_n if block_n is not None else 64
    assert ROW_GROUPS in (1, 2), f"row_groups must be 1 or 2, got {row_groups}"
    assert (
        BLOCK_N % K_SUB_N == 0
    ), f"BLOCK_N ({BLOCK_N}) must be a multiple of K_SUB_N ({K_SUB_N})"
    assert (
        BLOCK_M % ROWS_PER_WAVE == 0
    ), f"BLOCK_M ({BLOCK_M}) must be a multiple of {ROWS_PER_WAVE}"
    assert head_dim % 32 == 0 and head_dim >= 64
    assert dtype_str in ("f16", "bf16")
    NUM_KV_HEADS = num_heads if num_kv_heads is None else int(num_kv_heads)
    assert num_heads % NUM_KV_HEADS == 0, (num_heads, NUM_KV_HEADS)
    GROUP = num_heads // NUM_KV_HEADS

    N_SUB_TILES = BLOCK_N // K_SUB_N
    NUM_S_ACCS = N_SUB_TILES * 2
    NUM_S_VALS = NUM_S_ACCS * 8
    NUM_WAVES = BLOCK_M // ROWS_PER_WAVE
    BLOCK_SIZE = NUM_WAVES * WARP_SIZE
    K_STEP_QK = WMMA_K
    K_STEPS_QK = head_dim // K_STEP_QK
    D_CHUNK = WMMA_N
    D_CHUNKS = head_dim // D_CHUNK
    PV_K_STEP = WMMA_K
    PV_K_STEPS = K_SUB_N // PV_K_STEP

    NUM_HEADS = num_heads
    HEAD_DIM = head_dim
    CAUSAL = causal
    TAIL_MASK = tail_mask
    HAS_MASKED = CAUSAL or TAIL_MASK
    CROSS_ATTN = cross_attn
    RETURN_LSE = bool(return_lse)
    V_TRANSPOSED = v_transposed
    assert qkv_layout in ("bshd", "bhsd"), qkv_layout
    BHSD = qkv_layout == "bhsd"
    STRIDE_TOKEN_Q = NUM_HEADS * HEAD_DIM
    STRIDE_TOKEN_KV = NUM_KV_HEADS * HEAD_DIM

    _name_flags = (
        f"{'_causal' if causal else ''}"
        f"{'_cross' if cross_attn else ''}"
        f"{'_tail' if tail_mask else ''}"
        f"{'_vt' if v_transposed else ''}"
        f"{'_bhsd' if BHSD else ''}"
        f"{'_gqa' + str(GROUP) if GROUP > 1 else ''}"
        f"{'_lse' if RETURN_LSE else ''}"
    )
    KERNEL_NAME = (
        f"sage_attn_gfx1201_h{num_heads}_d{head_dim}"
        f"_m{BLOCK_M}n{BLOCK_N}r{ROW_GROUPS}{_name_flags}"
    )

    # ---- LDS layout: two K tiles (row-major), two V_T tiles (d rows) ----
    K_STRIDE = HEAD_DIM + LDS_PAD_BYTES
    K_STRIDE_I32 = K_STRIDE // 4
    K_STRIDE_I64 = K_STRIDE // 8
    V_T_STRIDE = BLOCK_N + LDS_PAD_BYTES
    V_T_STRIDE_I32 = V_T_STRIDE // 4
    V_T_STRIDE_I64 = V_T_STRIDE // 8
    LDS_K_TILE_BYTES = BLOCK_N * K_STRIDE
    LDS_V_TILE_BYTES = HEAD_DIM * V_T_STRIDE
    V_BYTE_BASE = LDS_BUFFERS * LDS_K_TILE_BYTES
    LDS_TOTAL_BYTES = LDS_BUFFERS * (LDS_K_TILE_BYTES + LDS_V_TILE_BYTES)
    assert LDS_TOTAL_BYTES <= 64 * 1024, LDS_TOTAL_BYTES

    # Cooperative 16-byte loads: K rows (BLOCK_N x HEAD_DIM / 16 chunks) and V
    # (BSHD: the same chunking; transposed input: HEAD_DIM rows of BLOCK_N / 16).
    VEC_WIDTH = 16
    K_THREADS_PER_ROW = HEAD_DIM // VEC_WIDTH
    K_ITEMS = BLOCK_N * K_THREADS_PER_ROW
    K_BATCHES = (K_ITEMS + BLOCK_SIZE - 1) // BLOCK_SIZE
    K_GUARD = K_BATCHES * BLOCK_SIZE != K_ITEMS
    if V_TRANSPOSED:
        V_CHUNKS_PER_ROW = BLOCK_N // VEC_WIDTH
        V_ITEMS = HEAD_DIM * V_CHUNKS_PER_ROW
    else:
        V_CHUNKS_PER_ROW = K_THREADS_PER_ROW
        V_ITEMS = K_ITEMS
    V_BATCHES = (V_ITEMS + BLOCK_SIZE - 1) // BLOCK_SIZE
    V_GUARD = V_BATCHES * BLOCK_SIZE != V_ITEMS

    @fx.struct
    class SharedStorage:
        kv: fx.Array[fx.Int32, LDS_TOTAL_BYTES // 4, 16]

    _NUMERIC_MAP = {"f16": fx.Float16, "bf16": fx.BFloat16}
    elem_numeric_cls = _NUMERIC_MAP[dtype_str]

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def sage_attn_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv_real: fx.Int32,
        seq_len_kv: fx.Int32,
        v_t_row_len: fx.Int32,
        q_scale: fx.Tensor,
        k_scale: fx.Tensor,
        v_scale: fx.Tensor,
    ):
        elem_dtype = elem_numeric_cls
        q_buf = ptr_buf_tensor(Q, fx.Int32, unit_elems=2, unit_stride=1)
        k_buf = ptr_buf_tensor(K, fx.Int32, unit_elems=4, unit_stride=1)
        v_buf = ptr_buf_tensor(V, fx.Int32, unit_elems=4, unit_stride=1)
        o_buf = ptr_buf_tensor(O, elem_dtype, unit_elems=8, unit_stride=1)
        qs_buf = ptr_buf_tensor(q_scale, fx.Float32)
        ks_buf = ptr_buf_tensor(k_scale, fx.Float32)
        vs_buf = ptr_buf_tensor(v_scale, fx.Float32, unit_elems=4, unit_stride=1)
        if const_expr(RETURN_LSE):
            lse_buf = ptr_buf_tensor(LSE, fx.Float32)

        wmma_fp8 = fx.make_mma_atom(
            fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, fx.Float8E4M3FN, fx.Float32)
        )
        wmma_i8 = fx.make_mma_atom(
            fx.rocdl.WMMA(
                WMMA_M, WMMA_N, WMMA_K, fx.Int8, fx.Int32, sign_a=True, sign_b=True
            )
        )

        def wmma_acc(atom, acc_cls, a_v2i32, b_pair, c_v8):
            """One WMMA through the typed atom; operands stay packed i32."""
            a_frag = fx.make_rmem_tensor(2, fx.Int32)
            b_frag = fx.make_rmem_tensor(2, fx.Int32)
            c_frag = fx.make_rmem_tensor(8, acc_cls)
            a_frag.store(Vec(a_v2i32))
            b_frag.store(Vec.from_elements(b_pair, fx.Int32))
            c_frag.store(Vec(c_v8))
            fx.gemm(atom, c_frag, a_frag, b_frag, c_frag)
            return c_frag.load().ir_value()

        seq_len_v = fx.Uint64(seq_len)
        seq_len_kv_real_v = fx.Uint64(seq_len_kv_real)
        if const_expr(CROSS_ATTN):
            seq_len_kv_v = fx.Uint64(seq_len_kv)
        else:
            seq_len_kv_v = seq_len_v

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_i32_ptr = lds.kv.ptr
        lds_i8_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Int8.ir_type, lds_i32_ptr.address_space),
            lds_i32_ptr,
        )
        lds_i64_ptr = fx.recast_iter(
            fx.PointerType.get(fx.Int64.ir_type, lds_i32_ptr.address_space),
            lds_i32_ptr,
        )

        def lds_frag_load(offset_i64):
            """One 8-byte WMMA fragment from LDS (8-byte units) as v2i32."""
            view = fx.make_view(
                lds_i64_ptr + fx.Int32(offset_i64), fx.make_layout(1, 1)
            )
            return Vec(view.load()).bitcast(fx.Int32).ir_value()

        block_id = fx.Uint64(gpu.block_idx.x)
        tid = fx.Uint64(gpu.thread_idx.x)
        wave_id = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        lane16 = lane % 16
        klane = lane // 16
        lane16_i32 = fx.Int32(lane16)
        klane_i32 = fx.Int32(klane)

        head_idx = block_id % NUM_HEADS
        kv_head_idx = head_idx // GROUP if const_expr(GROUP > 1) else head_idx
        batch_q_tile_id = block_id // NUM_HEADS
        num_q_tiles = (seq_len_v + BLOCK_M - 1) // BLOCK_M
        q_tile_idx = batch_q_tile_id % num_q_tiles
        batch_idx = batch_q_tile_id // num_q_tiles
        q_start = q_tile_idx * BLOCK_M
        wave_q_offset = wave_id * ROWS_PER_WAVE

        def q_global_idx(token_idx, col):
            if const_expr(BHSD):
                row = (batch_idx * NUM_HEADS + head_idx) * seq_len_v + token_idx
                return row * HEAD_DIM + col
            token = batch_idx * seq_len_v + token_idx
            return token * STRIDE_TOKEN_Q + head_idx * HEAD_DIM + col

        def kv_global_idx(token_idx, col):
            if const_expr(BHSD):
                row = (
                    batch_idx * NUM_KV_HEADS + kv_head_idx
                ) * seq_len_kv_v + token_idx
                return row * HEAD_DIM + col
            token = batch_idx * seq_len_kv_v + token_idx
            return token * STRIDE_TOKEN_KV + kv_head_idx * HEAD_DIM + col

        # Transposed V rows hold v_t_row_len tokens: a multiple of BLOCK_N (so
        # every tile chunk stays inside its row and rows are 16-byte aligned)
        # with zeros past the KV length.
        v_t_row_len_v = fx.Uint64(v_t_row_len)

        def vt_global_idx(d_row, token_idx):
            # V as [batch, kv_heads, head_dim, v_t_row_len]
            row = (batch_idx * NUM_KV_HEADS + kv_head_idx) * HEAD_DIM + d_row
            return row * v_t_row_len_v + token_idx

        def kv_row_safe(row_idx):
            """Rows past the KV length read the last real row (finite data;
            their scores are masked, their probabilities are zero)."""
            if const_expr(TAIL_MASK):
                last = seq_len_kv_real_v - fx.Uint64(1)
                return (row_idx < seq_len_kv_real_v).select(row_idx, last)
            return row_idx

        def _load_global_16b(buffer, byte_idx):
            return buf_copy_load(
                buffer, fx.Int32(byte_idx // fx.Uint64(4)), elem=fx.Int32, unit_elems=4
            ).ir_value()

        # ---- cooperative K / V tile loads (registers) and LDS commits ----
        k_load_layout = fx.make_layout(
            (BLOCK_N, K_THREADS_PER_ROW), (K_THREADS_PER_ROW, 1)
        )
        k_lds_layout = fx.make_layout((BLOCK_N, HEAD_DIM // 4), (K_STRIDE_I32, 1))
        v_load_layout = fx.make_layout(
            (V_ITEMS // V_CHUNKS_PER_ROW, V_CHUNKS_PER_ROW), (V_CHUNKS_PER_ROW, 1)
        )

        def k_item_coords(batch):
            item = fx.Index(tid) + batch * BLOCK_SIZE
            row, chunk = idx2crd(item, k_load_layout)
            return item, row, chunk

        def v_item_coords(batch):
            item = fx.Index(tid) + batch * BLOCK_SIZE
            row, chunk = idx2crd(item, v_load_layout)
            return item, row, chunk

        def load_k_tile(tile_start):
            tile_start = fx.Uint64(tile_start)
            vecs = []
            for batch in range_constexpr(K_BATCHES):
                _, row, chunk = k_item_coords(batch)
                row_u = fx.Uint64(row)
                if const_expr(K_GUARD):
                    row_u = row_u % fx.Uint64(BLOCK_N)
                row_idx = kv_row_safe(tile_start + row_u)
                col = fx.Uint64(chunk) * VEC_WIDTH
                vecs.append(_load_global_16b(k_buf, kv_global_idx(row_idx, col)))
            return vecs

        def commit_k_tile(vecs, buf):
            base_i32 = buf * (LDS_K_TILE_BYTES // 4)
            for batch in range_constexpr(K_BATCHES):
                item, row, chunk = k_item_coords(batch)
                idx = crd2idx((row, chunk * (VEC_WIDTH // 4)), k_lds_layout)

                def _store():
                    for wi in range_constexpr(4):
                        fx.ptr_store(
                            Vec(vecs[batch])[wi],
                            lds_i32_ptr + fx.Int32(base_i32 + fx.Int32(idx) + wi),
                        )

                if const_expr(K_GUARD):
                    if item < K_ITEMS:
                        _store()
                else:
                    _store()

        def load_v_tile(tile_start):
            tile_start = fx.Uint64(tile_start)
            vecs = []
            for batch in range_constexpr(V_BATCHES):
                _, row, chunk = v_item_coords(batch)
                row_u = fx.Uint64(row)
                if const_expr(V_TRANSPOSED):
                    # row = d, chunk = 16 kv tokens
                    if const_expr(V_GUARD):
                        row_u = row_u % fx.Uint64(HEAD_DIM)
                    tok = tile_start + fx.Uint64(chunk) * VEC_WIDTH
                    vecs.append(_load_global_16b(v_buf, vt_global_idx(row_u, tok)))
                else:
                    if const_expr(V_GUARD):
                        row_u = row_u % fx.Uint64(BLOCK_N)
                    row_idx = kv_row_safe(tile_start + row_u)
                    col = fx.Uint64(chunk) * VEC_WIDTH
                    vecs.append(_load_global_16b(v_buf, kv_global_idx(row_idx, col)))
            return vecs

        def commit_v_tile(vecs, buf):
            base_bytes = V_BYTE_BASE + buf * LDS_V_TILE_BYTES
            for batch in range_constexpr(V_BATCHES):
                item, row, chunk = v_item_coords(batch)

                def _store():
                    if const_expr(V_TRANSPOSED):
                        # d row `row`, tokens chunk*16 .. +16: four dword stores.
                        idx_i32 = fx.Int32(row) * V_T_STRIDE_I32 + fx.Int32(chunk) * (
                            VEC_WIDTH // 4
                        )
                        for wi in range_constexpr(4):
                            fx.ptr_store(
                                Vec(vecs[batch])[wi],
                                lds_i32_ptr
                                + fx.Int32(base_bytes // 4)
                                + idx_i32
                                + fx.Int32(wi),
                            )
                    else:
                        # kv row `row`, channels chunk*16 .. +16: transposed
                        # byte scatter into V_T[d][kv].
                        v_bytes = Vec(vecs[batch]).bitcast(fx.Int8)
                        for j in range_constexpr(VEC_WIDTH):
                            d_col = fx.Int32(chunk) * VEC_WIDTH + j
                            byte_idx = (
                                fx.Int32(base_bytes)
                                + d_col * V_T_STRIDE
                                + fx.Int32(row)
                            )
                            fx.ptr_store(v_bytes[j], lds_i8_ptr + byte_idx)

                if const_expr(V_GUARD):
                    if item < V_ITEMS:
                        _store()
                else:
                    _store()

        # ---- Q fragments per row group ----
        q_rows = []
        q_ok = []
        q_b_packs = []
        c_zero_v2i32 = Vec.filled(2, 0, fx.Int32).ir_value()
        for rg in range_constexpr(ROW_GROUPS):
            q_row = q_start + wave_q_offset + fx.Uint64(rg * WMMA_M) + lane16
            in_bounds = q_row < seq_len_v
            q_row_safe = in_bounds.select(q_row, fx.Uint64(0))
            packs = []
            for ks in range_constexpr(K_STEPS_QK):
                q_col = fx.Uint64(ks * K_STEP_QK) + klane * fx.Uint64(WMMA_LANE_K)
                raw = buf_copy_load(
                    q_buf,
                    fx.Int32(q_global_idx(q_row_safe, q_col) // fx.Uint64(4)),
                    elem=fx.Int32,
                    unit_elems=2,
                ).ir_value()
                raw_safe = in_bounds.select(raw, c_zero_v2i32)
                packs.append([_raw(Vec(raw_safe)[0]), _raw(Vec(raw_safe)[1])])
            q_rows.append(q_row)
            q_ok.append(in_bounds)
            q_b_packs.append(packs)

        # ---- constants and block scales ----
        c_neg_inf = fx.Float32(float("-inf"))
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_lift = fx.Float32(_FP8_PROBABILITY_LOG2_SCALE)
        c_ln2 = fx.Float32(_LN2)
        c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
        c_zero_v8i32 = Vec.filled(8, 0, fx.Int32)
        scale_row_q = batch_idx * fx.Uint64(NUM_HEADS) + head_idx
        scale_row_kv = batch_idx * fx.Uint64(NUM_KV_HEADS) + kv_head_idx
        num_kv_blocks = (seq_len_kv_v + BLOCK_N - 1) // BLOCK_N
        q_desc = fx.Float32(qs_buf[fx.Int32(scale_row_q * num_q_tiles + q_tile_idx)])
        k_scale_base = scale_row_kv * num_kv_blocks

        # Per-lane fragment bases in 8-byte LDS units (buffer 0).
        k_frag_base = lane16_i32 * K_STRIDE_I64 + klane_i32
        v_frag_base = (
            fx.Int32(V_BYTE_BASE // 8) + lane16_i32 * V_T_STRIDE_I64 + klane_i32
        )

        _q_end = q_start + BLOCK_M
        if const_expr(CAUSAL):
            kv_upper = (_q_end < seq_len_v).select(_q_end, seq_len_v)
        else:
            kv_upper = seq_len_kv_real_v

        def safe_tile(start):
            return (start < kv_upper).select(start, fx.Uint64(0))

        # ---- prologue: tile 0 into buffer 0, tile 1 into registers ----
        commit_k_tile(load_k_tile(fx.Uint64(0)), 0)
        commit_v_tile(load_v_tile(fx.Uint64(0)), 0)
        k_pref = load_k_tile(safe_tile(fx.Uint64(BLOCK_N)))
        v_pref = load_v_tile(safe_tile(fx.Uint64(BLOCK_N)))

        init_args = []
        for rg in range_constexpr(ROW_GROUPS):
            init_args += [_raw(c_neg_inf), _raw(c_zero_f)]
            for _ in range_constexpr(D_CHUNKS):
                init_args.append(_raw(c_zero_v8f32))
        for b in range_constexpr(K_BATCHES):
            init_args.append(k_pref[b])
        for b in range_constexpr(V_BATCHES):
            init_args.append(v_pref[b])
        PER_RG = 2 + D_CHUNKS
        KV_OFF = ROW_GROUPS * PER_RG

        def tile_step(kv_block_start, args, masked):
            """One BLOCK_N tile. ``masked`` (a trace-time flag) applies the
            causal / tail mask to the scores; only the tiles that cross the
            diagonal or the KV length run with it."""
            kv_start = fx.Uint64(kv_block_start)
            m_run = [args[rg * PER_RG] for rg in range_constexpr(ROW_GROUPS)]
            l_run = [args[rg * PER_RG + 1] for rg in range_constexpr(ROW_GROUPS)]
            o_accs = [
                [args[rg * PER_RG + 2 + dc] for dc in range_constexpr(D_CHUNKS)]
                for rg in range_constexpr(ROW_GROUPS)
            ]
            k_pref = [args[KV_OFF + b] for b in range_constexpr(K_BATCHES)]
            v_pref = [args[KV_OFF + K_BATCHES + b] for b in range_constexpr(V_BATCHES)]

            kv_block_idx = kv_start // fx.Uint64(BLOCK_N)
            cur = fx.Int32(kv_block_idx % fx.Uint64(2))
            nxt = fx.Int32(1) - cur

            # All waves are done with buffer `nxt` (tile i-1) and buffer `cur`
            # (tile i) is complete: publish tile i+1, then fetch tile i+2.
            gpu.barrier()
            commit_k_tile(k_pref, nxt)
            commit_v_tile(v_pref, nxt)
            k_pref = load_k_tile(safe_tile(kv_start + fx.Uint64(2 * BLOCK_N)))
            v_pref = load_v_tile(safe_tile(kv_start + fx.Uint64(2 * BLOCK_N)))

            k_desc = fx.Float32(ks_buf[fx.Int32(k_scale_base + kv_block_idx)])
            score_scale = _fmul_scalar(q_desc, k_desc)
            # A zero block scale makes every score zero; keep the masked -inf
            # scores finite-safe with the smallest normal scale.
            score_scale = (score_scale == c_zero_f).select(
                fx.Float32(2.0**-126), score_scale
            )

            k_base = k_frag_base + cur * (LDS_K_TILE_BYTES // 8)
            v_base = v_frag_base + cur * (LDS_V_TILE_BYTES // 8)

            # ==== GEMM1: S^T = K Q^T on the IU8 WMMA, K fragments shared ====
            s_accs = [
                [_raw(c_zero_v8i32) for _ in range(NUM_S_ACCS)]
                for _ in range_constexpr(ROW_GROUPS)
            ]
            for ks in range_constexpr(K_STEPS_QK):
                k_step = ks * K_STEP_QK // 8
                for st in range_constexpr(N_SUB_TILES):
                    row0 = st * K_SUB_N
                    frag_a = lds_frag_load(k_base + (row0 * K_STRIDE_I64 + k_step))
                    frag_b = lds_frag_load(
                        k_base + ((row0 + 16) * K_STRIDE_I64 + k_step)
                    )
                    for rg in range_constexpr(ROW_GROUPS):
                        s_accs[rg][st * 2] = wmma_acc(
                            wmma_i8,
                            fx.Int32,
                            frag_a,
                            q_b_packs[rg][ks],
                            s_accs[rg][st * 2],
                        )
                        s_accs[rg][st * 2 + 1] = wmma_acc(
                            wmma_i8,
                            fx.Int32,
                            frag_b,
                            q_b_packs[rg][ks],
                            s_accs[rg][st * 2 + 1],
                        )

            # ==== softmax per row group ====
            p_packs = []
            for rg in range_constexpr(ROW_GROUPS):
                raw = [
                    Vec(acc, dtype=fx.Int32).to(fx.Float32).ir_value()
                    for acc in s_accs[rg]
                ]
                scores = flatten_scores(raw, num_s_accs=NUM_S_ACCS)
                if masked:
                    scores = mask_scores(
                        scores,
                        kv_start,
                        klane,
                        fx.Int32(q_rows[rg]),
                        seq_len_kv_real,
                        c_neg_inf,
                        num_s_accs=NUM_S_ACCS,
                        causal=CAUSAL,
                    )
                packs, m_new, l_new, o_new = _update_online_softmax(
                    scores,
                    score_scale,
                    m_run[rg],
                    l_run[rg],
                    o_accs[rg],
                    c_lift,
                    c_zero_f,
                    num_scores=NUM_S_VALS,
                    d_chunks=D_CHUNKS,
                )
                m_run[rg], l_run[rg], o_accs[rg] = m_new, l_new, o_new
                # packs[acc] holds the 16 kv rows of S accumulator `acc`:
                # the B fragment of GEMM2 for (sub tile st, k step pks).
                p_packs.append(packs)

            # ==== GEMM2: O^T += V^T P on the FP8 WMMA, V fragments shared ====
            for st in range_constexpr(N_SUB_TILES):
                for pks in range_constexpr(PV_K_STEPS):
                    tok = (st * K_SUB_N + pks * PV_K_STEP) // 8
                    for dc in range_constexpr(D_CHUNKS):
                        frag_v = lds_frag_load(
                            v_base + (dc * D_CHUNK * V_T_STRIDE_I64 + tok)
                        )
                        for rg in range_constexpr(ROW_GROUPS):
                            o_accs[rg][dc] = wmma_acc(
                                wmma_fp8,
                                fx.Float32,
                                frag_v,
                                p_packs[rg][st * 2 + pks],
                                o_accs[rg][dc],
                            )

            yield_args = []
            for rg in range_constexpr(ROW_GROUPS):
                yield_args += [m_run[rg], l_run[rg]] + o_accs[rg]
            for b in range_constexpr(K_BATCHES):
                yield_args.append(k_pref[b])
            for b in range_constexpr(V_BATCHES):
                yield_args.append(v_pref[b])
            return yield_args

        # Tiles that need no mask run first; the tiles on the causal diagonal
        # and the partial last tile of the KV length run with the mask.
        full_tiles_end = (seq_len_kv_real_v // fx.Uint64(BLOCK_N)) * fx.Uint64(BLOCK_N)
        if const_expr(not HAS_MASKED):
            full_upper = kv_upper
        elif const_expr(CAUSAL):
            full_upper = (q_start < full_tiles_end).select(q_start, full_tiles_end)
        else:
            full_upper = full_tiles_end
        loop_results = init_args
        for kv_block_start, args in range(
            fx.Uint64(0), full_upper, fx.Uint64(BLOCK_N), init=init_args
        ):
            loop_results = yield tile_step(kv_block_start, args, False)
        if const_expr(HAS_MASKED):
            for kv_block_start, args in range(
                full_upper, kv_upper, fx.Uint64(BLOCK_N), init=loop_results
            ):
                loop_results = yield tile_step(kv_block_start, args, True)

        # ---- epilogue: O = acc / l * v_scale[d] ----
        v_scale_base = scale_row_kv * fx.Uint64(HEAD_DIM)
        for rg in range_constexpr(ROW_GROUPS):
            l_final = loop_results[rg * PER_RG + 1]
            inv_l = c_one_f / fx.Float32(l_final)
            inv_l_vec = (
                Vec.from_elements([inv_l], fx.Float32).broadcast_to(8).ir_value()
            )
            if q_ok[rg]:
                for dc in range_constexpr(D_CHUNKS):
                    d_col = fx.Uint64(dc * D_CHUNK) + klane * fx.Uint64(8)
                    vs_idx = v_scale_base + d_col
                    vs_lo = buf_copy_load(
                        vs_buf, fx.Int32(vs_idx), elem=fx.Float32, unit_elems=4
                    )
                    vs_hi = buf_copy_load(
                        vs_buf,
                        fx.Int32(vs_idx + fx.Uint64(4)),
                        elem=fx.Float32,
                        unit_elems=4,
                    )
                    vs_vec = Vec.from_elements(
                        [vs_lo[i] for i in range(4)] + [vs_hi[i] for i in range(4)],
                        fx.Float32,
                    ).ir_value()
                    o_acc = loop_results[rg * PER_RG + 2 + dc]
                    o_norm = _fmul_vec(_fmul_vec(o_acc, inv_l_vec), vs_vec)
                    o_out = Vec(o_norm).to(elem_dtype).ir_value()
                    buf_copy_store(
                        o_buf,
                        fx.Int32(q_global_idx(q_rows[rg], d_col)),
                        o_out,
                        elem=elem_dtype,
                        unit_elems=8,
                    )
                if const_expr(RETURN_LSE):
                    # lse = ln(sum exp s) = ln 2 * (m + log2 l - 8): m is the
                    # running max in log2 units and l carries the 2^8 lift of
                    # P. Both lane halves hold the row's m and l; lanes 0-15
                    # store.
                    if klane == fx.Uint64(0):
                        m_final = fx.Float32(loop_results[rg * PER_RG])
                        log2_l = fx.Float32(
                            fx.rocdl.log(T.f32, fx.Float32(l_final).ir_value())
                        )
                        lse_val = (m_final + log2_l - c_lift) * c_ln2
                        buf_copy_store(
                            lse_buf,
                            fx.Int32(scale_row_q * seq_len_v + q_rows[rg]),
                            lse_val,
                            elem=fx.Float32,
                        )

    @flyc.jit
    def launch_sage_attn(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        seq_len_kv_real: fx.Int32,
        seq_len_kv: fx.Int32,
        v_t_row_len: fx.Int32,
        q_scale: fx.Tensor,
        k_scale: fx.Tensor,
        v_scale: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        batch_size_u64 = fx.Uint64(batch_size)
        seq_len_u64 = fx.Uint64(seq_len)
        num_q_tiles = (seq_len_u64 + BLOCK_M - 1) // BLOCK_M
        grid_x = batch_size_u64 * num_q_tiles * NUM_HEADS

        sage_attn_kernel._func.__name__ = KERNEL_NAME
        passthrough_entries = (
            [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(daz)
            else None
        )
        kernel_attrs = {
            "rocdl.waves_per_eu": waves_per_eu,
            "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
            "passthrough": passthrough_entries,
        }
        launcher = sage_attn_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            seq_len,
            seq_len_kv_real,
            seq_len_kv,
            v_t_row_len,
            q_scale,
            k_scale,
            v_scale,
            value_attrs=kernel_attrs,
        )
        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_sage_attn.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False},
    }

    def _launch(*args, **kwargs):
        stream = kwargs.pop("stream", fx.Stream(None))
        _run_compiled(launch_sage_attn, *args, stream)

    def _compile(
        Q,
        K,
        V,
        O,
        LSE,
        batch_size,
        seq_len,
        seq_len_kv_real,
        seq_len_kv,
        v_t_row_len,
        q_scale,
        k_scale,
        v_scale,
        stream=None,
    ):
        return flyc.compile(
            launch_sage_attn,
            Q,
            K,
            V,
            O,
            LSE,
            batch_size,
            seq_len,
            seq_len_kv_real,
            seq_len_kv,
            v_t_row_len,
            q_scale,
            k_scale,
            v_scale,
            fx.Stream(stream),
        )

    _launch.compile = _compile
    return _launch
