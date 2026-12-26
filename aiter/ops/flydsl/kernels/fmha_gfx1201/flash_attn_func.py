# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""BF16/F16 Flash Attention kernel for gfx1201 (RDNA4).

Q/K/V are BSHD views: head_dim and heads packed, compile-time token strides
(so views of a packed tensor such as ``qkv[:, :, i]`` of ``[B, S, 3, H, D]`` are
read in place) and runtime batch strides. O is plain BSHD. K/V may have fewer
heads than Q (GQA / MQA). Any Q and KV lengths: K rows past the KV length are
clamped to the last real row and masked, V rows past it read as zero through
the buffer bound, and Q rows past the Q length are not stored. Optionally the
kernel also writes the natural-log softmax log-sum-exp of every query row.

The kernel uses wave32 16x16x16 WMMA, online softmax, and pipelined V loads.
It requires ``head_dim % 8 == 0``. A head_dim that is not a multiple of 16 is
padded to the next multiple of 16 inside the kernel: the padded Q/K/V columns
are zero and the padded output columns are not stored.
"""

import math as host_math
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..kernels_common import LOG2E as _LOG2E
from ..tensor_shim import _run_compiled, buf_base_i64, ptr_arg
from .flash_attn_func_common import (
    flatten_scores,
    kv_load_schedule,
    mask_scores,
)

NUM_PREFETCH_K = 1
NUM_PREFETCH_V = 1
_LN2 = host_math.log(2.0)


def _pad_head_dim(head_dim: int) -> int:
    """head_dim rounded up to the 16-column WMMA step."""
    return (head_dim + 15) // 16 * 16


def get_flash_attn_lds_bytes(head_dim: int, block_n: int) -> int:
    """Return the BF16/F16 kernel's exact static LDS allocation."""
    stride = _pad_head_dim(head_dim) + 4
    elements = NUM_PREFETCH_K * block_n * stride
    elements += NUM_PREFETCH_V * block_n * stride
    return elements * 2


def build_flash_attn_func_module(
    num_heads,
    head_dim,
    causal=True,
    dtype_str="bf16",
    sm_scale=None,
    waves_per_eu=2,
    flat_work_group_size=None,
    block_m=None,
    block_n=None,
    lds_vec_width=None,
    tail_mask=False,
    cross_attn=False,
    unsafe_fp_math=True,
    fast_fp_math=True,
    daz=True,
    num_kv_heads=None,
    q_token_stride=None,
    k_token_stride=None,
    v_token_stride=None,
    kv_tail=False,
    return_lse=False,
    rebase_v=False,
):
    """Build the gfx1201 Flash Attention kernel.

    num_kv_heads: K / V heads (``None`` = ``num_heads``); query head ``h`` reads
        K / V head ``h // (num_heads // num_kv_heads)``.
    q_token_stride, k_token_stride, v_token_stride: elements between consecutive
        tokens (``None`` = plain BSHD); multiples of 8, at least heads x head_dim.
    rebase_v: use a separate buffer descriptor per KV tile for large V spans.
    kv_tail: the KV length may not be a multiple of BLOCK_N; K rows past it are
        clamped to the last real row (their scores are masked).
    return_lse: also write the natural-log softmax log-sum-exp of every query
        row, fp32 ``[batch, num_heads, seq_len]``, to the ``LSE`` argument.

    The returned launcher takes ``(Q, K, V, O, batch, seq_len, seq_len_kv_real,
    seq_len_kv, stream=..., q_batch_stride=..., k_batch_stride=...,
    v_batch_stride=..., lse=...)``; batch strides are in elements and default to
    plain BSHD; ``lse`` is required with ``return_lse``.
    """

    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 16
    K_SUB_N = 32
    ROWS_PER_WAVE = WMMA_M

    BLOCK_M = block_m if block_m is not None else 128
    BLOCK_N = block_n if block_n is not None else 32

    assert (
        BLOCK_N % K_SUB_N == 0
    ), f"BLOCK_N ({BLOCK_N}) must be a multiple of K_SUB_N ({K_SUB_N})"
    assert (
        BLOCK_M % ROWS_PER_WAVE == 0
    ), f"BLOCK_M ({BLOCK_M}) must be a multiple of {ROWS_PER_WAVE}"

    N_SUB_TILES = BLOCK_N // K_SUB_N
    NUM_S_ACCS = N_SUB_TILES * 2
    NUM_S_VALS = NUM_S_ACCS * 8

    NUM_WAVES = BLOCK_M // ROWS_PER_WAVE
    if flat_work_group_size is None:
        flat_work_group_size = NUM_WAVES * WARP_SIZE
    BLOCK_SIZE = flat_work_group_size

    BLOCK_N_OUT = BLOCK_N

    assert head_dim % 8 == 0 and head_dim >= 8
    # The WMMA steps, output chunks and LDS rows use the padded width; global
    # indexing uses the real head_dim. D_TAIL marks a half-filled last step.
    HEAD_DIM_PAD = _pad_head_dim(head_dim)
    D_TAIL = HEAD_DIM_PAD != head_dim

    K_STEP_QK = WMMA_K
    K_STEPS_QK = HEAD_DIM_PAD // K_STEP_QK
    WMMA_LANE_K = 8

    D_CHUNK = WMMA_N
    D_CHUNKS = HEAD_DIM_PAD // D_CHUNK

    PV_K_STEP = WMMA_K
    PV_K_STEPS = K_SUB_N // PV_K_STEP

    assert BLOCK_M % NUM_WAVES == 0
    assert dtype_str in ("f16", "bf16")

    if sm_scale is None:
        sm_scale = 1.0 / host_math.sqrt(head_dim)

    NUM_HEADS = num_heads
    HEAD_DIM = head_dim
    CAUSAL = causal
    TAIL_MASK = tail_mask
    # cross_attn no longer changes the kernel: K/V lengths and batch strides are
    # runtime arguments for self- and cross-attention alike.
    del cross_attn
    KV_TAIL = kv_tail
    RETURN_LSE = return_lse
    REBASE_V = rebase_v
    # Large batches pass strides in 16-byte units through the Int32 launch ABI.
    BSTRIDE_UNIT = 8 if REBASE_V else 1
    NUM_KV_HEADS = num_heads if num_kv_heads is None else int(num_kv_heads)
    assert NUM_KV_HEADS >= 1 and NUM_HEADS % NUM_KV_HEADS == 0
    GROUP = NUM_HEADS // NUM_KV_HEADS
    TOK_O = NUM_HEADS * HEAD_DIM
    TOK_Q = TOK_O if q_token_stride is None else int(q_token_stride)
    TOK_K = NUM_KV_HEADS * HEAD_DIM if k_token_stride is None else int(k_token_stride)
    TOK_V = NUM_KV_HEADS * HEAD_DIM if v_token_stride is None else int(v_token_stride)
    for _name, _tok, _row in (
        ("q", TOK_Q, TOK_O),
        ("k", TOK_K, NUM_KV_HEADS * HEAD_DIM),
        ("v", TOK_V, NUM_KV_HEADS * HEAD_DIM),
    ):
        assert (
            _tok % 8 == 0 and _tok >= _row
        ), f"{_name}_token_stride must be a multiple of 8 and >= {_row}, got {_tok}"

    # K/V are row-major in LDS; padding reduces bank conflicts.
    K_STRIDE = HEAD_DIM_PAD + 4
    V_STRIDE = HEAD_DIM_PAD + 4

    if lds_vec_width is None:
        lds_vec_width = (
            16
            if os.getenv("FLYDSL_FLASH_ATTN_FUNC_ENABLE_LDS_VEC16", "1") == "1"
            else 8
        )
    if lds_vec_width not in (8, 16):
        raise ValueError(f"lds_vec_width must be 8 or 16, got {lds_vec_width}")
    # With a padded head_dim, 8-wide K/V pieces are either all real columns or
    # all padding, so the padding is a whole-piece select.
    VEC_WIDTH = 8 if D_TAIL else lds_vec_width
    (
        THREADS_PER_ROW_LOAD,
        NUM_BATCHES_KV,
        KV_NEEDS_GUARD,
    ) = kv_load_schedule(BLOCK_SIZE, HEAD_DIM_PAD, BLOCK_N, VEC_WIDTH)
    NUM_KV_CHUNKS = BLOCK_N * THREADS_PER_ROW_LOAD

    # Buffer loads cap at dwordx4, so V rows are fetched in 8-element pieces.
    V_SUBVECS = VEC_WIDTH // 8
    NUM_V_FRAGMENTS = (BLOCK_N // 16) * D_CHUNKS
    # Each wave must own a whole number of 16x16 V fragments.
    # Transposed loads read complete 16x16 fragments. Partial rows or columns
    # need the zero fill provided by the row-major buffer loads.
    USE_TRANSPOSE_V = not (KV_TAIL or D_TAIL) and NUM_V_FRAGMENTS % NUM_WAVES == 0
    NUM_V_VECS = (
        NUM_V_FRAGMENTS // NUM_WAVES if USE_TRANSPOSE_V else NUM_BATCHES_KV * V_SUBVECS
    )

    LDS_K_TILE_SIZE = BLOCK_N * K_STRIDE
    LDS_V_TILE_SIZE = BLOCK_N * V_STRIDE
    LDS_K_TOTAL_SIZE = NUM_PREFETCH_K * LDS_K_TILE_SIZE
    LDS_V_BASE = LDS_K_TOTAL_SIZE
    LDS_V_TOTAL_SIZE = NUM_PREFETCH_V * LDS_V_TILE_SIZE
    LDS_KV_TOTAL_SIZE = LDS_K_TOTAL_SIZE + LDS_V_TOTAL_SIZE

    # A single aligned, typed arena preserves explicit K/V element offsets while
    # allowing vector-width views. SharedAllocator owns the static LDS sizing.
    _NUMERIC_MAP = {
        "f32": fx.Float32,
        "f16": fx.Float16,
        "bf16": fx.BFloat16,
    }
    elem_numeric_cls = _NUMERIC_MAP[dtype_str]

    @fx.struct
    class SharedStorage:
        kv: fx.Array[elem_numeric_cls, LDS_KV_TOTAL_SIZE, 16]

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def flash_attn_func_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        seq_len: fx.Int32,
        seq_len_kv_real: fx.Int32,
        seq_len_kv: fx.Int32,
        q_bstride: fx.Int32,
        k_bstride: fx.Int32,
        v_bstride: fx.Int32,
    ):
        elem_dtype = elem_numeric_cls

        def _fmax(a, b):
            return fx.Float32(a).maximumf(fx.Float32(b))

        def _as_elem_ptr(tensor):
            ptr_ty = fx.PointerType.get(
                elem_dtype.ir_type,
                address_space=fx.AddressSpace.Global,
            )
            return fx.inttoptr(ptr_ty, buf_base_i64(tensor))

        q_elem_ptr = _as_elem_ptr(Q)
        k_elem_ptr = _as_elem_ptr(K)
        v_elem_ptr = _as_elem_ptr(V)
        o_elem_ptr = _as_elem_ptr(O)

        def _bounds_checked_buf_ptr(ptr, num_records_bytes):
            # OOB_SELECT=3 zero-fills accesses beyond num_records. This explicit
            # descriptor is required for the branch-free V tail prefetch below.
            flags = (7 << 12) | (4 << 15) | (1 << 24) | (3 << 28)
            buf_ptr_ty = fx.PointerType.get(
                elem_ty=ptr.element_type.ir_type,
                address_space=fx.rocdl.TargetAddressSpace.BufferDesc,
                alignment=ptr.alignment,
            )
            return fx.make_ptr(
                buf_ptr_ty,
                [
                    ptr,
                    fx.Int16(0).ir_value(),
                    fx.Int64(num_records_bytes).ir_value(),
                    fx.Int32(flags).ir_value(),
                ],
            )

        wmma_atom = fx.make_mma_atom(
            fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_dtype, fx.Float32)
        )

        def wmma_acc(a_v8, b_v8, c_v8):
            """Execute one BF16/F16 gfx1201 WMMA through FlyDSL's typed atom."""
            a_frag = fx.make_rmem_tensor(8, elem_dtype)
            b_frag = fx.make_rmem_tensor(8, elem_dtype)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v8))
            b_frag.store(Vec(b_v8))
            c_frag.store(Vec(c_v8))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        seq_len_v = fx.Uint64(seq_len)
        seq_len_kv_real_v = fx.Uint64(seq_len_kv_real)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_kv = lds.kv.ptr

        def lds_view(offset, width):
            return fx.make_view(
                lds_kv + fx.Int32(offset),
                fx.make_layout(width, 1),
            )

        def lds_load(offset, width=1):
            return lds_view(offset, width).load()

        def lds_store(offset, value):
            lds_view(offset, value.numel).store(value)

        block_id = fx.Uint64(gpu.block_idx.x)
        tid = fx.Uint64(gpu.thread_idx.x)

        wave_id = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        lane16 = lane % 16
        klane = lane // 16

        wave_q_offset = wave_id * ROWS_PER_WAVE

        head_idx = block_id % NUM_HEADS
        kv_head_idx = head_idx // GROUP if const_expr(GROUP > 1) else head_idx
        batch_q_tile_id = block_id // NUM_HEADS
        num_q_tiles = (seq_len_v + BLOCK_M - 1) // BLOCK_M
        _q_tile_linear = batch_q_tile_id % num_q_tiles
        if const_expr(CAUSAL):
            # Dispatch longer causal tiles first.
            q_tile_idx = num_q_tiles - fx.Uint64(1) - _q_tile_linear
        else:
            q_tile_idx = _q_tile_linear
        batch_idx = batch_q_tile_id // num_q_tiles
        q_start = q_tile_idx * BLOCK_M

        q_batch_base = batch_idx * fx.Uint64(q_bstride) * BSTRIDE_UNIT
        k_batch_base = batch_idx * fx.Uint64(k_bstride) * BSTRIDE_UNIT

        def global_idx(token_idx, col):
            return q_batch_base + token_idx * TOK_Q + head_idx * HEAD_DIM + col

        def o_idx(token_idx, col):
            token = batch_idx * seq_len_v + token_idx
            return token * TOK_O + head_idx * HEAD_DIM + col

        def kv_global_idx(token_idx, col):
            return k_batch_base + token_idx * TOK_K + kv_head_idx * HEAD_DIM + col

        # V tail loads use the descriptor bound for zero fill.
        ELEM_BYTES = (elem_numeric_cls.width + 7) // 8
        v_base_ptr = fx.add_offset(
            v_elem_ptr, fx.Int64(batch_idx * fx.Uint64(v_bstride) * BSTRIDE_UNIT)
        )
        if const_expr(not REBASE_V):
            v_batch_elems = (seq_len_kv_real_v - fx.Uint64(1)) * fx.Uint64(
                TOK_V
            ) + fx.Uint64(NUM_KV_HEADS * HEAD_DIM)
            v_buf_ptr = _bounds_checked_buf_ptr(
                v_base_ptr, fx.Int64(v_batch_elems) * fx.Int64(ELEM_BYTES)
            )

        def v_idx(token_idx, col):
            return token_idx * TOK_V + kv_head_idx * HEAD_DIM + col

        def k_row(row_idx):
            """K row to read: rows past the KV length read the last real row
            (finite data; their scores are masked)."""
            if const_expr(KV_TAIL):
                row_idx = fx.Int64(row_idx)
                return (row_idx < fx.Int64(seq_len_kv_real_v)).select(
                    row_idx, fx.Int64(seq_len_kv_real_v) - fx.Int64(1)
                )
            return row_idx

        def _load_global_half_vec(elem_ptr, base_idx, width):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(width, 1),
            )
            return Vec(view.load())

        def _store_global_half(elem_ptr, base_idx, val):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(val.numel, 1),
            )
            view.store(Vec(val))

        def _bitcast_i32(value):
            return fx.Float32(value).bitcast(fx.Int32)

        def _pack_bf16_pair(lo, hi, shift, mask):
            lo_i32 = _bitcast_i32(lo)
            hi_i32 = _bitcast_i32(hi)
            return (hi_i32 & mask) | lo_i32.shrui(shift)

        def bf16_trunc_pack_v8(f32_vals):
            """Pack 8 f32 values into v8bf16 via bitwise truncation (upper 16 bits)."""
            _c16 = fx.Int32(16)
            _cmask = fx.Int32(0xFFFF0000)
            pairs = []
            for j in range_constexpr(4):
                pairs.append(
                    _pack_bf16_pair(f32_vals[j * 2], f32_vals[j * 2 + 1], _c16, _cmask)
                )
            return Vec.from_elements(pairs, fx.Int32).bitcast(elem_dtype)

        def k_buf_base(buf_id):
            if const_expr(isinstance(buf_id, int)):
                return fx.Int64(buf_id * LDS_K_TILE_SIZE)
            return buf_id * fx.Int64(LDS_K_TILE_SIZE)

        def v_buf_base(buf_id):
            return fx.Int64(LDS_V_BASE + buf_id * LDS_V_TILE_SIZE)

        def _load_kv_piece(elem_ptr, idx_fn, row_idx, col, width):
            """Global K/V piece at (row, col). Pieces past the real head_dim
            read a valid column of the row and are replaced by zeros."""
            if const_expr(D_TAIL):
                col_valid = col < fx.Uint64(HEAD_DIM)
                safe_col = col_valid.select(col, fx.Uint64(0))
                vec = _load_global_half_vec(elem_ptr, idx_fn(row_idx, safe_col), width)
                return col_valid.select(vec, Vec.filled(width, 0.0, elem_dtype))
            return _load_global_half_vec(elem_ptr, idx_fn(row_idx, col), width)

        def coop_load_k(tile_start, buf_id=0):
            tile_start = fx.Int64(tile_start)
            k_base = k_buf_base(buf_id)
            for batch in range_constexpr(NUM_BATCHES_KV):
                linear_chunk = tid + fx.Uint64(batch * BLOCK_SIZE)
                lds_row = linear_chunk // THREADS_PER_ROW_LOAD
                load_lane = linear_chunk % THREADS_PER_ROW_LOAD
                load_col_base = load_lane * VEC_WIDTH
                row_idx = k_row(tile_start + lds_row)
                if const_expr(KV_NEEDS_GUARD):
                    chunk_valid = linear_chunk < fx.Uint64(NUM_KV_CHUNKS)
                    if chunk_valid:
                        if const_expr(D_TAIL):
                            vec = _load_kv_piece(
                                k_elem_ptr,
                                kv_global_idx,
                                row_idx,
                                load_col_base,
                                VEC_WIDTH,
                            )
                            lds_idx = k_base + lds_row * K_STRIDE + load_col_base
                        else:
                            g_idx = kv_global_idx(row_idx, load_col_base)
                            lds_idx = k_base + lds_row * K_STRIDE + load_col_base
                            vec = _load_global_half_vec(k_elem_ptr, g_idx, VEC_WIDTH)
                        lds_store(lds_idx, vec)
                else:
                    if const_expr(D_TAIL):
                        vec = _load_kv_piece(
                            k_elem_ptr, kv_global_idx, row_idx, load_col_base, VEC_WIDTH
                        )
                        lds_idx = k_base + lds_row * K_STRIDE + load_col_base
                    else:
                        g_idx = kv_global_idx(row_idx, load_col_base)
                        lds_idx = k_base + lds_row * K_STRIDE + load_col_base
                        vec = _load_global_half_vec(k_elem_ptr, g_idx, VEC_WIDTH)
                    lds_store(lds_idx, vec)

        def _v_store_row_major(v_base, lds_row, load_col_base, col_extra, vec):
            lds_idx = v_base + lds_row * V_STRIDE + load_col_base + col_extra
            fx.ptr_store(vec, lds_kv + fx.Int32(lds_idx))

        def coop_load_v_global_rowmajor(tile_start):
            tile_start = fx.Int64(tile_start)
            if const_expr(REBASE_V):
                # The final speculative prefetch may start beyond the last row.
                remaining = fx.Int64(seq_len_kv_real_v) - tile_start
                rows = (remaining < fx.Int64(BLOCK_N)).select(
                    remaining, fx.Int64(BLOCK_N)
                )
                span = (rows - fx.Int64(1)) * fx.Int64(TOK_V) + fx.Int64(
                    NUM_KV_HEADS * HEAD_DIM
                )
                size = (rows > fx.Int64(0)).select(
                    span * fx.Int64(ELEM_BYTES), fx.Int64(0)
                )
                ptr = _bounds_checked_buf_ptr(
                    fx.add_offset(v_base_ptr, tile_start * fx.Int64(TOK_V)), size
                )
                tile_start = fx.Int64(0)
            else:
                ptr = v_buf_ptr
            vecs = []
            for batch in range_constexpr(NUM_BATCHES_KV):
                linear_chunk = tid + fx.Uint64(batch * BLOCK_SIZE)
                lds_row = linear_chunk // THREADS_PER_ROW_LOAD
                load_lane = linear_chunk % THREADS_PER_ROW_LOAD
                load_col_base = load_lane * VEC_WIDTH
                if const_expr(KV_NEEDS_GUARD):
                    # Invalid rows in a partial final load batch still execute
                    # the global load. Redirect them into the valid tile; their
                    # LDS stores are discarded below.
                    safe_row = lds_row % fx.Int64(BLOCK_N)
                    row_idx = tile_start + safe_row
                else:
                    row_idx = tile_start + lds_row
                for sv in range_constexpr(V_SUBVECS):
                    col = load_col_base + fx.Uint64(sv * 8)
                    vecs.append(_load_kv_piece(ptr, v_idx, row_idx, col, 8))
            return vecs

        def coop_store_v_lds_rowmajor(vecs, buf_id=0):
            v_base = v_buf_base(buf_id)
            for batch in range_constexpr(NUM_BATCHES_KV):
                linear_chunk = tid + fx.Uint64(batch * BLOCK_SIZE)
                lds_row = linear_chunk // THREADS_PER_ROW_LOAD
                load_lane = linear_chunk % THREADS_PER_ROW_LOAD
                load_col_base = load_lane * VEC_WIDTH
                if const_expr(KV_NEEDS_GUARD):
                    chunk_valid = linear_chunk < fx.Uint64(NUM_KV_CHUNKS)
                    if chunk_valid:
                        for sv in range_constexpr(V_SUBVECS):
                            _v_store_row_major(
                                v_base,
                                lds_row,
                                load_col_base,
                                sv * 8,
                                vecs[batch * V_SUBVECS + sv],
                            )
                else:
                    for sv in range_constexpr(V_SUBVECS):
                        _v_store_row_major(
                            v_base,
                            lds_row,
                            load_col_base,
                            sv * 8,
                            vecs[batch * V_SUBVECS + sv],
                        )

        def coop_load_v_global(tile_start):
            if const_expr(USE_TRANSPOSE_V):
                vecs = []
                for vi in range_constexpr(NUM_V_VECS):
                    frag_idx = wave_id + fx.Uint64(vi * NUM_WAVES)
                    row0 = fx.Int64(tile_start) + (frag_idx // D_CHUNKS) * 16
                    d0 = (frag_idx % D_CHUNKS) * 16
                    vec = Vec.filled(8, 0.0, elem_dtype)
                    # The final speculative prefetch may be beyond the last row.
                    if row0 + 16 <= seq_len_kv_real_v:
                        offset = v_idx(row0 + lane16, d0 + klane * 8)
                        ptr = fx.add_offset(v_base_ptr, fx.Int64(offset))
                        raw_ptr = fx.to_llvm_ptr(ptr)
                        # FlyDSL 0.5.0 has no fx.copy atom for GLOBAL_LOAD_TR_B128.
                        # Use the native load from RDNA4 ISA section 11.6.
                        vec = Vec(
                            fx.rocdl.global_load_tr_b128(
                                Vec.make_type(8, elem_dtype), raw_ptr
                            )
                        )
                    vecs.append(vec)
            else:
                vecs = coop_load_v_global_rowmajor(tile_start)
            return vecs

        def coop_store_v_lds(vecs, buf_id=0):
            if const_expr(USE_TRANSPOSE_V):
                # Swap lane-id bits 3 and 4 to match WMMA operand order.
                dst_lane = (lane % 8) + ((lane // 8) % 2) * 16 + (lane // 16) * 8
                for vi in range_constexpr(NUM_V_VECS):
                    frag_idx = wave_id + fx.Uint64(vi * NUM_WAVES)
                    lds_store(
                        v_buf_base(buf_id) + frag_idx * 256 + dst_lane * 8, vecs[vi]
                    )
            else:
                coop_store_v_lds_rowmajor(vecs, buf_id)

        q_row = q_start + wave_q_offset + lane16
        q_row_i32 = fx.Int32(q_row)

        q_in_bounds = q_row < seq_len_v
        q_row_safe = fx.Int64(q_in_bounds.select(q_row, fx.Int64(0)))

        # First KV column fully masked for this wave.
        wave_kv_limit_i32 = fx.Int32(q_start + wave_q_offset + fx.Int64(ROWS_PER_WAVE))
        c_zero_v8f16 = Vec.filled(8, 0.0, elem_dtype)
        q_b_packs = []
        for ks in range_constexpr(K_STEPS_QK):
            q_col = fx.Int64(ks * K_STEP_QK) + klane * WMMA_LANE_K
            if const_expr(D_TAIL and ks == K_STEPS_QK - 1):
                # The upper 8 columns of the last step are padding.
                q_col_valid = q_col < fx.Int64(HEAD_DIM)
                q_col = q_col_valid.select(q_col, fx.Int64(0))
            g_idx = global_idx(q_row_safe, q_col)
            raw = _load_global_half_vec(q_elem_ptr, g_idx, 8)
            if const_expr(D_TAIL and ks == K_STEPS_QK - 1):
                raw = q_col_valid.select(raw, c_zero_v8f16)
            q_b_packs.append(q_in_bounds.select(raw, c_zero_v8f16))

        c_neg_inf = fx.Float32(float("-inf"))
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_sm_scale_log2e = fx.Float32(sm_scale * _LOG2E)
        c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
        width_i32 = fx.Int32(WARP_SIZE)
        shuf_16_i32 = fx.Int32(16)

        def reduction_peer(v_f32):
            return fx.Float32(v_f32).shuffle_xor(shuf_16_i32, width_i32)

        _q_end = q_start + BLOCK_M
        if const_expr(CAUSAL):
            kv_upper = fx.Int64((_q_end < seq_len_v).select(_q_end, seq_len_v))
        else:
            # The range still executes a final partial tile; K/V live in the
            # padded allocation and TAIL_MASK excludes its padded columns.
            # Stopping at the real length avoids processing whole padded tiles.
            kv_upper = seq_len_kv_real_v

        # Non-causal carries prefetched V across iterations; causal avoids the
        # extra VGPR lifetime and loads V in the current iteration.
        PREFETCH_V_ACROSS_ITERS = not CAUSAL

        if const_expr(PREFETCH_V_ACROSS_ITERS):
            _v_vecs_init = coop_load_v_global(fx.Int64(0))

        init_args = [c_neg_inf, c_zero_f]
        for _ in range_constexpr(D_CHUNKS):
            init_args.append(c_zero_v8f32)
        if const_expr(PREFETCH_V_ACROSS_ITERS):
            for vi in range_constexpr(NUM_V_VECS):
                init_args.append(_v_vecs_init[vi])

        for kv_block_start, inner_iter_args in range(
            fx.Int64(0), kv_upper, fx.Int64(BLOCK_N_OUT), init=init_args
        ):
            m_running = inner_iter_args[0]
            l_running = inner_iter_args[1]
            o_accs = [inner_iter_args[2 + i] for i in range_constexpr(D_CHUNKS)]
            if const_expr(PREFETCH_V_ACROSS_ITERS):
                _v_vecs_tile = [
                    inner_iter_args[2 + D_CHUNKS + b]
                    for b in range_constexpr(NUM_V_VECS)
                ]

            coop_load_k(kv_block_start, 0)
            gpu.barrier()
            k_base = k_buf_base(0)

            if const_expr(not PREFETCH_V_ACROSS_ITERS):
                # Overlap the current V load with GEMM1 and softmax.
                _v_vecs_tile = coop_load_v_global(kv_block_start)

            if const_expr(CAUSAL):
                wave_needs_kv_tile = fx.Int32(kv_block_start) < wave_kv_limit_i32
            else:
                wave_needs_kv_tile = True

            # S = K @ Q^T
            s_accs = [c_zero_v8f32 for _ in range(NUM_S_ACCS)]

            if wave_needs_kv_tile:
                for ks in range_constexpr(K_STEPS_QK):
                    k_col = fx.Int64(ks * K_STEP_QK) + klane * WMMA_LANE_K

                    for st_idx in range_constexpr(N_SUB_TILES):
                        st_base_row = st_idx * K_SUB_N

                        k_row_a = lane16 + fx.Int64(st_base_row)
                        k_lds_a = k_base + k_row_a * K_STRIDE + k_col
                        k_pack_a = Vec(lds_load(k_lds_a, 8))

                        k_row_b = lane16 + fx.Int64(st_base_row + 16)
                        k_lds_b = k_base + k_row_b * K_STRIDE + k_col
                        k_pack_b = Vec(lds_load(k_lds_b, 8))

                        acc_idx_a = st_idx * 2
                        acc_idx_b = st_idx * 2 + 1
                        s_accs[acc_idx_a] = wmma_acc(
                            k_pack_a, q_b_packs[ks], s_accs[acc_idx_a]
                        )
                        s_accs[acc_idx_b] = wmma_acc(
                            k_pack_b, q_b_packs[ks], s_accs[acc_idx_b]
                        )

            s_raw = flatten_scores(s_accs, num_s_accs=NUM_S_ACCS)

            if const_expr(CAUSAL):
                kv_start_i32 = fx.Int32(kv_block_start)
                q_start_i32 = fx.Int32(q_start)
                max_kv_col_i32 = kv_start_i32 + fx.Int32(BLOCK_N - 1)
                tile_needs_mask = max_kv_col_i32 > q_start_i32
                if tile_needs_mask:
                    s_raw = mask_scores(
                        s_raw,
                        kv_block_start,
                        klane,
                        q_row_i32,
                        seq_len_kv_real_v,
                        c_neg_inf,
                        num_s_accs=NUM_S_ACCS,
                        causal=True,
                    )
            elif const_expr(TAIL_MASK):
                s_raw = mask_scores(
                    s_raw,
                    kv_block_start,
                    klane,
                    q_row_i32,
                    seq_len_kv_real_v,
                    c_neg_inf,
                    num_s_accs=NUM_S_ACCS,
                    causal=False,
                )

            local_max = s_raw[0]
            for r in range_constexpr(NUM_S_VALS - 1):
                local_max = _fmax(local_max, s_raw[r + 1])
            peer_max = reduction_peer(local_max)
            row_max = _fmax(local_max, peer_max)
            m_new_raw = _fmax(m_running, row_max)

            diff_m_raw = m_running - m_new_raw
            diff_m_scaled = diff_m_raw * c_sm_scale_log2e
            corr = fx.exp2(diff_m_scaled, fastmath="fast")

            scaled_max = c_sm_scale_log2e * m_new_raw
            neg_scaled_max = c_zero_f - scaled_max

            p_vals = []
            local_sum = c_zero_f
            for r in range_constexpr(NUM_S_VALS):
                diff = fx.math.fma(s_raw[r], c_sm_scale_log2e, neg_scaled_max)
                p = fx.exp2(diff, fastmath="fast")
                p_vals.append(p)
                local_sum = local_sum + p

            peer_sum = reduction_peer(local_sum)
            tile_sum = local_sum + peer_sum
            l_corr = corr * l_running
            l_new = l_corr + tile_sum

            corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(8)
            for dc in range_constexpr(D_CHUNKS):
                o_accs[dc] = o_accs[dc] * corr_vec

            coop_store_v_lds(_v_vecs_tile, 0)
            gpu.barrier()

            p_packs_all = []
            for st_idx in range_constexpr(N_SUB_TILES):
                p_packs_st = []
                for pks in range_constexpr(PV_K_STEPS):
                    acc_idx = st_idx * 2 + pks
                    p_base = acc_idx * 8
                    p_slice = [p_vals[p_base + j] for j in range(8)]

                    if const_expr(dtype_str == "bf16"):
                        p_packs_st.append(bf16_trunc_pack_v8(p_slice))
                    else:
                        elem_list = []
                        for j in range_constexpr(8):
                            elem_list.append(fx.Float32(p_slice[j]).to(elem_dtype))
                        p_packs_st.append(Vec.from_elements(elem_list, elem_dtype))
                p_packs_all.append(p_packs_st)

            # O += V^T @ P, pipelined across V packs.
            v_base = v_buf_base(0)

            def _load_v_pack(st_kv_base_val, pks_val, dc_val, v_base=v_base):
                if const_expr(USE_TRANSPOSE_V):
                    row0 = st_kv_base_val + pks_val * PV_K_STEP
                    frag_idx = (row0 // 16) * D_CHUNKS + dc_val
                    value = Vec(
                        lds_load(v_base + fx.Int64(frag_idx * 256) + lane * 8, 8)
                    )
                else:
                    d_pos = fx.Int64(dc_val * D_CHUNK) + lane16
                    v_elems = []
                    for k_sub in range_constexpr(8):
                        kv_row = (
                            fx.Int64(st_kv_base_val + pks_val * PV_K_STEP)
                            + klane * WMMA_LANE_K
                            + fx.Int64(k_sub)
                        )
                        v_lds_idx = v_base + kv_row * V_STRIDE + d_pos
                        v_elems.append(fx.ptr_load(lds_kv + fx.Int32(v_lds_idx)))
                    value = Vec.from_elements(v_elems, elem_dtype)
                return value

            if wave_needs_kv_tile:
                o_tmp = list(o_accs)

                cur_v_packs = []
                for st_idx in range_constexpr(N_SUB_TILES):
                    cur_v_packs.append(_load_v_pack(st_idx * K_SUB_N, 0, 0))

                for pks in range_constexpr(PV_K_STEPS):
                    for dc in range_constexpr(D_CHUNKS):
                        next_dc = dc + 1
                        next_pks = pks
                        if const_expr(next_dc >= D_CHUNKS):
                            next_dc = 0
                            next_pks = pks + 1
                        has_next = const_expr(next_pks < PV_K_STEPS)

                        next_v_packs = []
                        if const_expr(has_next):
                            for st_idx in range_constexpr(N_SUB_TILES):
                                next_v_packs.append(
                                    _load_v_pack(st_idx * K_SUB_N, next_pks, next_dc)
                                )

                        for st_idx in range_constexpr(N_SUB_TILES):
                            o_tmp[dc] = wmma_acc(
                                cur_v_packs[st_idx],
                                p_packs_all[st_idx][pks],
                                o_tmp[dc],
                            )

                        if const_expr(has_next):
                            cur_v_packs = next_v_packs

                o_accs = o_tmp

            m_running = m_new_raw
            l_running = l_new

            if const_expr(PREFETCH_V_ACROSS_ITERS):
                next_kv_start = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N_OUT)
                _v_vecs_tile = coop_load_v_global(next_kv_start)

            _yield_args = [m_running, l_running] + o_accs
            if const_expr(PREFETCH_V_ACROSS_ITERS):
                for vi in range_constexpr(NUM_V_VECS):
                    _yield_args.append(_v_vecs_tile[vi])
            loop_results = yield _yield_args

        l_final = loop_results[1]
        o_finals = [loop_results[2 + dc] for dc in range_constexpr(D_CHUNKS)]

        inv_l = c_one_f / l_final
        inv_l_vec = Vec.from_elements([inv_l], fx.Float32).broadcast_to(8)

        if q_in_bounds:
            for dc in range_constexpr(D_CHUNKS):
                o_norm_vec = o_finals[dc] * inv_l_vec
                o_trunc = Vec(o_norm_vec).to(elem_dtype)
                d_col = fx.Int64(dc * D_CHUNK) + klane * 8
                o_global = o_idx(q_row, d_col)
                if const_expr(D_TAIL and dc == D_CHUNKS - 1):
                    # The upper 8 columns of the last chunk are padding.
                    if d_col < fx.Int64(HEAD_DIM):
                        _store_global_half(o_elem_ptr, o_global, o_trunc)
                else:
                    _store_global_half(o_elem_ptr, o_global, o_trunc)

        if const_expr(RETURN_LSE):
            # lse = scale * m + ln(l), m in raw S units: log2 units first, then
            # times ln 2. Both lane halves hold the row's m and l; lanes 0-15
            # store, rows past seq_len are not stored.
            m_final = loop_results[0]
            log2_l = fx.Float32(fx.rocdl.log(T.f32, fx.Float32(l_final).ir_value()))
            lse_val = (fx.Float32(m_final) * c_sm_scale_log2e + log2_l) * fx.Float32(
                _LN2
            )
            lse_ptr = fx.inttoptr(
                fx.PointerType.get(
                    fx.Float32.ir_type, address_space=fx.AddressSpace.Global
                ),
                buf_base_i64(LSE),
            )
            if q_in_bounds & (klane == fx.Uint64(0)):
                lse_off = (batch_idx * NUM_HEADS + head_idx) * seq_len_v + q_row
                fx.make_view(
                    fx.add_offset(lse_ptr, fx.Int64(lse_off)), fx.make_layout(1, 1)
                ).store(Vec.from_elements([lse_val], fx.Float32))

    @flyc.jit
    def launch_flash_attn_func(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        seq_len_kv_real: fx.Int32,
        seq_len_kv: fx.Int32,
        q_bstride: fx.Int32,
        k_bstride: fx.Int32,
        v_bstride: fx.Int32,
        stream: fx.Stream = fx.Stream(  # noqa: B008  framework idiom: default is evaluated once at import on purpose
            None
        ),
    ):
        bs_idx = fx.Uint64(batch_size)
        sl_idx = fx.Uint64(seq_len)
        num_q_tiles = (sl_idx + BLOCK_M - 1) // BLOCK_M
        grid_x = bs_idx * num_q_tiles * NUM_HEADS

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
            "rocdl.flat_work_group_size": f"{flat_work_group_size},{flat_work_group_size}",
            "passthrough": passthrough_entries,
        }

        launcher = flash_attn_func_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            seq_len,
            seq_len_kv_real,
            seq_len_kv,
            q_bstride,
            k_bstride,
            v_bstride,
            value_attrs=kernel_attrs,
        )

        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    _fmha_compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    launch_flash_attn_func.compile_hints = dict(_fmha_compile_hints)

    def _batch_arg(stride):
        if stride % BSTRIDE_UNIT or not 0 <= stride // BSTRIDE_UNIT < 2**31:
            raise ValueError("batch stride exceeds the gfx1201 launch range")
        return stride // BSTRIDE_UNIT

    def _args(
        Q,
        K,
        V,
        O,
        batch_size,
        seq_len,
        seq_len_kv_real,
        seq_len_kv,
        q_batch_stride=None,
        k_batch_stride=None,
        v_batch_stride=None,
        lse=None,
    ):
        if RETURN_LSE and lse is None:
            raise ValueError(
                "built with return_lse=True: pass lse=, fp32 [batch, num_heads, seq_len]"
            )
        return (
            ptr_arg(Q),
            ptr_arg(K),
            ptr_arg(V),
            ptr_arg(O),
            ptr_arg(O if lse is None else lse),  # not read unless return_lse
            batch_size,
            seq_len,
            seq_len_kv_real,
            seq_len_kv,
            _batch_arg(seq_len * TOK_Q if q_batch_stride is None else q_batch_stride),
            _batch_arg(
                seq_len_kv * TOK_K if k_batch_stride is None else k_batch_stride
            ),
            _batch_arg(
                seq_len_kv * TOK_V if v_batch_stride is None else v_batch_stride
            ),
        )

    def _launch(*args, stream=None, **kwargs):
        stream = fx.Stream(None) if stream is None else stream
        _run_compiled(launch_flash_attn_func, *_args(*args, **kwargs), stream)

    def _compile(*args, stream=None, **kwargs):
        return flyc.compile(
            launch_flash_attn_func, *_args(*args, **kwargs), fx.Stream(stream)
        )

    _launch.compile = _compile
    return _launch
