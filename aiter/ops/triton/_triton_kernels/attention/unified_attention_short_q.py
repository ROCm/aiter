# Split-KV attention for short queries (speculative-decode verify, q_len = 1 + num_spec)
# on gfx942. Same algorithm as kernel_unified_attention_3d (one program per sequence x
# KV head x segment, online softmax in fp32 with exp2, sinks, the segment layout that
# reduce_segments reads), shaped for a query tile of at most 32 rows:
#
# - one wave per program and no software pipelining (num_warps 1, num_stages 1): the
#   whole query tile and its softmax stay in one wave, with no cross-wave layout
#   conversion per KV tile, and the light program lets more of them overlap loads;
# - the context tiles run without masks; only the tile(s) holding the query tokens
#   apply the causal mask and the tail of the last page (a peeled loop);
# - one block-table load per KV tile (the tile is the page), K and V loaded with .cg.
#
# At 35 seqs x 46.4k context, q_len 3, 64/8 heads, head 64, BF16 KV on MI300X: 903 us
# against 1150 us for the 3D kernel at BLOCK_M 32 (85% against 67% of HBM read).
import triton
import triton.language as tl


@triton.jit
def kernel_unified_attention_short_q(
    segm_output_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS_PER_SEQ, HEAD_SIZE] fp32
    segm_max_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS_PER_SEQ] fp32
    segm_expsum_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS_PER_SEQ] fp32
    query_ptr,  # [num_tokens, num_query_heads, HEAD_SIZE]
    key_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    value_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs + 1]
    qk_scale,  # softmax scale * log2(e)
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    block_table_stride: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BLOCK_M: tl.constexpr,  # >= max_seqlen_q * num_queries_per_kv, a power of 2
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # KV page, the tile
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    USE_SINKS: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)
    RCP_LN2: tl.constexpr = 1.4426950408889634

    q_start = tl.load(query_start_len_ptr + seq_idx)
    q_len = tl.load(query_start_len_ptr + seq_idx + 1) - q_start
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    num_tiles = tl.cdiv(seq_len, BLOCK_SIZE)
    # reduce_segments' split (it recomputes it from seq_len)
    tiles_per_segment = tl.cdiv(seq_len, NUM_SEGMENTS_PER_SEQ * BLOCK_SIZE)
    t0 = segm_idx * tiles_per_segment
    if t0 >= num_tiles or q_len <= 0:
        return
    t1 = tl.minimum(t0 + tiles_per_segment, num_tiles)

    # row m: query token m // num_queries_per_kv, head kv_head_idx * G + m % G
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    offs_t = tl.arange(0, BLOCK_SIZE)
    query_pos = offs_m // num_queries_per_kv
    query_head = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    row_mask = query_pos < q_len
    q_offset = (
        (q_start + query_pos).to(tl.int64)[:, None] * query_stride_0
        + query_head[:, None] * query_stride_1
        + offs_d[None, :]
    )
    Q = tl.load(query_ptr + q_offset, mask=row_mask[:, None], other=0.0)

    M = tl.full([BLOCK_M], float("-inf"), tl.float32)
    # nested: a constexpr-False USE_SINKS must not compile the load at all
    if USE_SINKS:  # noqa: SIM102
        if segm_idx == 0:
            M = tl.load(sink_ptr + query_head).to(tl.float32) * RCP_LN2
    L = tl.full([BLOCK_M], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], tl.float32)

    context_len = seq_len - q_len  # keys every query row sees
    t_full = tl.minimum(t1, context_len // BLOCK_SIZE)
    bt_row = block_tables_ptr + seq_idx.to(tl.int64) * block_table_stride
    tok = offs_t.to(tl.int64)
    k_tile = (
        tok[:, None] * stride_k_cache_1
        + kv_head_idx * stride_k_cache_2
        + offs_d[None, :]
    )
    v_tile = (
        tok[:, None] * stride_v_cache_1
        + kv_head_idx * stride_v_cache_2
        + offs_d[None, :]
    )

    # context tiles: every row sees every key, no mask
    for j in range(t0, t_full):
        physical_block_idx = tl.load(bt_row + j).to(tl.int64)
        K = tl.load(
            key_cache_ptr + physical_block_idx * stride_k_cache_0 + k_tile,
            cache_modifier=".cg",
        )
        V = tl.load(
            value_cache_ptr + physical_block_idx * stride_v_cache_0 + v_tile,
            cache_modifier=".cg",
        )
        S = tl.dot(Q, tl.trans(K)) * qk_scale
        m_j = tl.maximum(M, tl.max(S, axis=1))
        P = tl.math.exp2(S - m_j[:, None])
        alpha = tl.math.exp2(M - m_j)
        L = L * alpha + tl.sum(P, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(P.to(V.dtype), V, acc=acc)
        M = m_j

    # the tile(s) holding the query tokens: causal mask and the page's tail
    for j in range(tl.maximum(t0, t_full), t1):
        pos = j * BLOCK_SIZE + offs_t
        tok_mask = pos < seq_len
        physical_block_idx = tl.load(bt_row + j).to(tl.int64)
        K = tl.load(
            key_cache_ptr + physical_block_idx * stride_k_cache_0 + k_tile,
            mask=tok_mask[:, None],
            other=0.0,
        )
        V = tl.load(
            value_cache_ptr + physical_block_idx * stride_v_cache_0 + v_tile,
            mask=tok_mask[:, None],
            other=0.0,
        )
        S = tl.dot(Q, tl.trans(K)) * qk_scale
        S = tl.where(
            pos[None, :] <= (context_len + query_pos)[:, None], S, float("-inf")
        )
        m_j = tl.maximum(M, tl.max(S, axis=1))
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        P = tl.math.exp2(S - m_j[:, None])
        alpha = tl.math.exp2(M - m_j)
        L = L * alpha + tl.sum(P, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(P.to(V.dtype), V, acc=acc)
        M = m_j

    segm_offset = (
        (q_start + query_pos).to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head * NUM_SEGMENTS_PER_SEQ
        + segm_idx
    )
    tl.store(
        segm_output_ptr + segm_offset[:, None] * HEAD_SIZE + offs_d[None, :],
        acc,
        mask=row_mask[:, None],
    )
    tl.store(segm_max_ptr + segm_offset, M, mask=row_mask)
    tl.store(segm_expsum_ptr + segm_offset, L, mask=row_mask)
