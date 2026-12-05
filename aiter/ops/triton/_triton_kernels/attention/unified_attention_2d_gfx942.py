# Prefill attention over the paged KV cache on gfx942: the calls unified_attention
# sends to its 2D launch of kernel_unified_attention, causal without window, ALiBi,
# QQ bias, softcap or output quantization, head size 64, BF16 x BF16 or FP8 x FP8.
# Same algorithm as that 2D launch (one program per KV head x query
# block of BLOCK_Q tokens x G query heads, online softmax in fp32 with exp2, sinks,
# paged KV), with a KV loop that is MFMA-bound instead of VALU-bound on gfx942. Per
# 64-key tile and wave the 2D kernel issues about 470 VALU instructions against 32
# MFMAs in its BF16 loop; two thirds of them are work this loop does not do:
#
# - P -> BF16 for the P.V MFMA: gfx942 has no f32 -> bf16 convert, and Triton's
#   round-to-nearest-even emits five instructions per element (shift, and, add3,
#   NaN compare, select). Here P is rounded to nearest with ties away from zero on
#   its bit pattern (add 0x8000, keep the upper half), two instructions per pair.
#   P lies in [0, 1] (0 for masked scores) and is never NaN, so this differs from
#   round-to-nearest-even only on exact ties, by one BF16 ULP;
# - the causal mask on every KV tile: only the tiles holding the block's query
#   tokens apply it (a peeled loop); the context tiles before them run unmasked;
# - the softmax scale as a multiply on every score before the row max: the row
#   max is taken over the raw scores (the scale is positive) and the scale is
#   folded into the exp's FMA, exp2(S * c - m).
#
# Plus one block-table load per KV tile when the tile lies in one page. The FP8
# path keeps the 2D kernel's numerics (P cast to the KV's FP8 type for the P.V
# MFMA, the descales applied the same way) and gains from the mask split and the
# folded scale.
#
# MI300X, gpt-oss-120b prefill chunks (64 query / 8 KV heads, head 64, sinks),
# against the 2D kernel of AITER 0.1.28: BF16 KV on page 64 1.33-1.42x on
# 5.9-16k-token chunks over 0-71k contexts (408-429 against 302-317 TFLOPS) and
# 1.47-1.59x on 0.6-2.1k-token chunks; FP8 x FP8 on page 128 1.49-1.55x at the
# default gfx942 config, 1.10-1.12x against the tuned FP8 row of ROCm/aiter#8380.
import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.attention.unified_attention import find_seq_idx

RCP_LN2 = 1.4426950408889634
_RCP_LN2 = tl.constexpr(RCP_LN2)


@triton.jit
def _bf16_rna(x):
    # f32 -> bf16, round to nearest with ties away from zero; x is not NaN
    b = x.to(tl.uint32, bitcast=True) + 0x8000
    return (b >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _kv_tile(
    Q,
    k_base,
    v_base,
    acc,
    M,
    L,
    j,
    offs_t,
    offs_d,
    block_table_row,
    stride_k_cache_0,
    stride_k_cache_1,
    stride_v_cache_0,
    stride_v_cache_1,
    qk_scale,
    key_limit,
    prefix_len,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    MASKED: tl.constexpr,
):
    pos = j * TILE_SIZE + offs_t
    if TILE_SIZE <= BLOCK_SIZE:
        # the tile lies in one page: one block-table load
        blk = tl.load(block_table_row + (j * TILE_SIZE) // BLOCK_SIZE).to(tl.int64)
        tok = ((j * TILE_SIZE) % BLOCK_SIZE + offs_t).to(tl.int64)
        k_off = (
            blk * stride_k_cache_0 + offs_d[:, None] + tok[None, :] * stride_k_cache_1
        )
        v_off = (
            blk * stride_v_cache_0 + offs_d[None, :] + tok[:, None] * stride_v_cache_1
        )
    else:
        blk = tl.load(block_table_row + pos // BLOCK_SIZE).to(tl.int64)
        tok = (pos % BLOCK_SIZE).to(tl.int64)
        k_off = (
            blk[None, :] * stride_k_cache_0
            + offs_d[:, None]
            + tok[None, :] * stride_k_cache_1
        )
        v_off = (
            blk[:, None] * stride_v_cache_0
            + offs_d[None, :]
            + tok[:, None] * stride_v_cache_1
        )
    if MASKED:
        ok = pos < prefix_len
        K = tl.load(k_base + k_off, mask=ok[None, :], other=0.0).to(Q.dtype)
        V = tl.load(v_base + v_off, mask=ok[:, None], other=0.0).to(Q.dtype)
    else:
        K = tl.load(k_base + k_off).to(Q.dtype)
        V = tl.load(v_base + v_off).to(Q.dtype)
    S = tl.dot(Q, K)
    if MASKED:
        S = tl.where(pos[None, :] < key_limit[:, None], S, float("-inf"))
    # the scale is positive: the max of the raw scores, scaled once per row
    m_j = tl.maximum(M, tl.max(S, axis=1) * qk_scale)
    m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
    P = tl.math.exp2(S * qk_scale - m_j[:, None])
    alpha = tl.math.exp2(M - m_j)
    L = L * alpha + tl.sum(P, axis=1)
    acc = acc * alpha[:, None]
    if V.dtype == tl.bfloat16:
        acc = tl.dot(_bf16_rna(P), V, acc=acc)
    else:
        acc = tl.dot(P.to(V.dtype), V, acc=acc)
    return acc, m_j, L


@triton.jit
def kernel_unified_attention_2d_gfx942(
    output_ptr,  # [num_tokens, num_query_heads, HEAD_SIZE]
    query_ptr,  # [num_tokens, num_query_heads, HEAD_SIZE]
    key_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    value_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs + 1]
    q_descale_ptr,
    k_descale_ptr,
    v_descale_ptr,
    qk_scale,  # softmax scale * log2(e)
    num_seqs,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    block_table_stride: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    num_queries_per_kv: tl.constexpr,
    BLOCK_M: tl.constexpr,  # rows per program: BLOCK_Q query tokens x num_queries_per_kv
    BLOCK_Q: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # KV page
    TILE_SIZE: tl.constexpr,  # keys per step
    USE_SINKS: tl.constexpr,
):
    # KV head fastest: the programs of one query block are spread over the XCDs, so
    # each XCD's L2 serves the programs of one KV head
    kv_head_idx = tl.program_id(0)
    q_block_global_idx = tl.program_id(1)

    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
    )
    q_start = tl.load(query_start_len_ptr + seq_idx)
    q_len = tl.load(query_start_len_ptr + seq_idx + 1) - q_start
    q_block_local_idx = q_block_global_idx - (q_start // BLOCK_Q + seq_idx)
    if q_block_local_idx * BLOCK_Q >= q_len:
        return

    # row m: query token q_block_local_idx * BLOCK_Q + m // G, head kv_head * G + m % G
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    offs_t = tl.arange(0, TILE_SIZE)
    qi = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    head = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    row_ok = qi < q_len
    q_off = (
        (q_start + qi).to(tl.int64)[:, None] * query_stride_0
        + head[:, None] * query_stride_1
        + offs_d[None, :]
    )
    Q = tl.load(query_ptr + q_off, mask=row_ok[:, None], other=0.0)

    v_descale = 1.0
    if q_descale_ptr is not None:
        qk_scale = qk_scale * tl.load(q_descale_ptr)
    # as kernel_unified_attention: each descale applies when it is given
    if k_descale_ptr is not None:
        qk_scale = qk_scale * tl.load(k_descale_ptr)
    if v_descale_ptr is not None:
        v_descale = tl.load(v_descale_ptr)

    if USE_SINKS:
        M = tl.load(sink_ptr + head).to(tl.float32) * _RCP_LN2
    else:
        M = tl.full([BLOCK_M], float("-inf"), tl.float32)
    L = tl.full([BLOCK_M], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], tl.float32)

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    context_len = seq_len - q_len
    # keys the block's last row sees; each row sees keys < context_len + qi + 1
    prefix_len = tl.minimum(
        context_len + q_block_local_idx * BLOCK_Q + BLOCK_Q, seq_len
    )
    num_tiles = tl.cdiv(prefix_len, TILE_SIZE)
    # tiles every row of the block sees whole: no mask
    full_tiles = tl.minimum(
        (context_len + q_block_local_idx * BLOCK_Q + 1) // TILE_SIZE, num_tiles
    )
    key_limit = context_len + qi + 1
    block_table_row = block_tables_ptr + seq_idx.to(tl.int64) * block_table_stride
    k_base = key_cache_ptr + kv_head_idx * stride_k_cache_2
    v_base = value_cache_ptr + kv_head_idx * stride_v_cache_2

    for j in range(full_tiles):
        acc, M, L = _kv_tile(
            Q,
            k_base,
            v_base,
            acc,
            M,
            L,
            j,
            offs_t,
            offs_d,
            block_table_row,
            stride_k_cache_0,
            stride_k_cache_1,
            stride_v_cache_0,
            stride_v_cache_1,
            qk_scale,
            key_limit,
            prefix_len,
            BLOCK_SIZE,
            TILE_SIZE,
            False,
        )
    for j in range(full_tiles, num_tiles):
        acc, M, L = _kv_tile(
            Q,
            k_base,
            v_base,
            acc,
            M,
            L,
            j,
            offs_t,
            offs_d,
            block_table_row,
            stride_k_cache_0,
            stride_k_cache_1,
            stride_v_cache_0,
            stride_v_cache_1,
            qk_scale,
            key_limit,
            prefix_len,
            BLOCK_SIZE,
            TILE_SIZE,
            True,
        )

    acc = acc * (v_descale / L[:, None])
    o_off = (
        (q_start + qi).to(tl.int64)[:, None] * output_stride_0
        + head[:, None] * output_stride_1
        + offs_d[None, :]
    )
    tl.store(output_ptr + o_off, acc, mask=row_ok[:, None])
