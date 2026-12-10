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
#
# Batches that mix short and long contexts (a serving batch holds 2k-130k) take the
# equal-work split instead (kernel_unified_attention_short_q_balanced): with the same
# segment count for every sequence, the long sequences' programs run many times
# longer than the short ones' and form the tail of the grid (71-77% of HBM read at
# 35-51 sequences of a 2k-130k mix). One chunk length C in KV pages holds for the
# whole batch, C = max(cdiv(total pages, TARGET), cdiv(longest, MAX_SEGMENTS)), so
# sequence s gets cdiv(pages_s, C) segments, and a flat grid of TARGET + num_seqs work
# items per KV head (KV head fastest) covers them. The grid depends on the batch shape
# only, so a CUDA graph replays it on any context lengths; each program finds its
# (sequence, segment) by a prefix sum over seq_lens. Partial results are stored per
# work item, and reduce_segments_short_q_balanced merges each query row's segments
# (the sink sits in a sequence's first segment only). Same mix on MI300X: 82-84% of
# HBM read at 33-51 sequences, 994 -> 910 us at 35 sequences (1.6M tokens), 1189 ->
# 1073 us at 45 (1.9M).
import triton
import triton.language as tl


@triton.jit
def _short_q_segment(
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    qk_scale,
    query_stride_0,
    query_stride_1,
    block_table_stride,
    stride_k_cache_0,
    stride_k_cache_1,
    stride_k_cache_2,
    stride_v_cache_0,
    stride_v_cache_1,
    stride_v_cache_2,
    seq_idx,
    kv_head_idx,
    q_start,
    q_len,
    seq_len,
    t0,  # first KV page of the segment
    t1,  # one past its last
    first_segment,  # the sink goes into the sequence's first segment only
    num_queries_per_kv: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_SINKS: tl.constexpr,
):
    """Online softmax of one KV head's query rows over the KV pages [t0, t1) of
    one sequence: the unnormalized output, the running max (log2 units) and sum."""
    RCP_LN2: tl.constexpr = 1.4426950408889634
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
        if first_segment:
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
    return acc, M, L, query_pos, query_head, row_mask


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
    """The fixed split: one program per sequence x KV head x segment, the same
    segment count for every sequence (the layout reduce_segments reads)."""
    seq_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)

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
    acc, M, L, query_pos, query_head, row_mask = _short_q_segment(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        sink_ptr,
        block_tables_ptr,
        qk_scale,
        query_stride_0,
        query_stride_1,
        block_table_stride,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        seq_idx,
        kv_head_idx,
        q_start,
        q_len,
        seq_len,
        t0,
        t1,
        segm_idx == 0,
        num_queries_per_kv,
        BLOCK_M,
        HEAD_SIZE,
        BLOCK_SIZE,
        USE_SINKS,
    )
    offs_d = tl.arange(0, HEAD_SIZE)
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


@triton.jit
def _short_q_balanced_plan(
    seq_lens_ptr,
    query_start_len_ptr,
    num_seqs,
    SEQS_PADDED: tl.constexpr,
    TARGET: tl.constexpr,
    MAX_SEGMENTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The equal-work split of the batch, computed alike by every program of the
    attention and the reduce launch: per sequence its segment count and first
    work item, and the chunk length C in KV pages. Sequences without query rows
    (CUDA-graph padding) get no segment."""
    offs_s = tl.arange(0, SEQS_PADDED)
    seq_mask = offs_s < num_seqs
    seq_lens = tl.load(seq_lens_ptr + offs_s, mask=seq_mask, other=0)
    q0 = tl.load(query_start_len_ptr + offs_s, mask=seq_mask, other=0)
    q1 = tl.load(query_start_len_ptr + offs_s + 1, mask=seq_mask, other=0)
    pages = tl.where(q1 > q0, (seq_lens + BLOCK_SIZE - 1) // BLOCK_SIZE, 0)
    total = tl.sum(pages, axis=0)
    longest = tl.max(pages, axis=0)
    chunk = tl.maximum(
        (total + TARGET - 1) // TARGET, (longest + MAX_SEGMENTS - 1) // MAX_SEGMENTS
    )
    chunk = tl.maximum(chunk, 1)
    num_segments = (pages + chunk - 1) // chunk
    first_item = tl.cumsum(num_segments, 0) - num_segments
    return offs_s, num_segments, first_item, chunk, q1


@triton.jit
def kernel_unified_attention_short_q_balanced(
    part_output_ptr,  # [TARGET + num_seqs, num_kv_heads, BLOCK_M, HEAD_SIZE] fp32
    part_max_ptr,  # [TARGET + num_seqs, num_kv_heads, BLOCK_M] fp32
    part_expsum_ptr,  # [TARGET + num_seqs, num_kv_heads, BLOCK_M] fp32
    query_ptr,  # [num_tokens, num_query_heads, HEAD_SIZE]
    key_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    value_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs + 1]
    qk_scale,  # softmax scale * log2(e)
    num_seqs,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    block_table_stride: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    num_kv_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BLOCK_M: tl.constexpr,  # >= max_seqlen_q * num_queries_per_kv, a power of 2
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # KV page, the tile
    MAX_SEGMENTS: tl.constexpr,  # segments per sequence at most
    TARGET: tl.constexpr,  # work items per KV head
    SEQS_PADDED: tl.constexpr,  # >= num_seqs, a power of 2
    USE_SINKS: tl.constexpr,
):
    """The equal-work split: one program per work item x KV head, the KV head
    fastest, so a sequence's segments spread over the XCDs; work item w maps to
    the sequence whose items it falls in and its segment there."""
    pid = tl.program_id(0)
    kv_head_idx = pid % num_kv_heads
    w = pid // num_kv_heads
    offs_s, num_segments, first_item, chunk, _ = _short_q_balanced_plan(
        seq_lens_ptr,
        query_start_len_ptr,
        num_seqs,
        SEQS_PADDED,
        TARGET,
        MAX_SEGMENTS,
        BLOCK_SIZE,
    )
    seq_idx = tl.sum(((first_item + num_segments) <= w).to(tl.int32), axis=0)
    if seq_idx >= num_seqs:
        return
    segm_idx = w - tl.sum(tl.where(offs_s == seq_idx, first_item, 0), axis=0)
    q_start = tl.load(query_start_len_ptr + seq_idx)
    q_len = tl.load(query_start_len_ptr + seq_idx + 1) - q_start
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    t0 = segm_idx * chunk
    t1 = tl.minimum(t0 + chunk, tl.cdiv(seq_len, BLOCK_SIZE))
    acc, M, L, _, _, row_mask = _short_q_segment(
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        sink_ptr,
        block_tables_ptr,
        qk_scale,
        query_stride_0,
        query_stride_1,
        block_table_stride,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        seq_idx,
        kv_head_idx,
        q_start,
        q_len,
        seq_len,
        t0,
        t1,
        segm_idx == 0,
        num_queries_per_kv,
        BLOCK_M,
        HEAD_SIZE,
        BLOCK_SIZE,
        USE_SINKS,
    )
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    part_offset = (w.to(tl.int64) * num_kv_heads + kv_head_idx) * BLOCK_M + offs_m
    tl.store(
        part_output_ptr + part_offset[:, None] * HEAD_SIZE + offs_d[None, :],
        acc,
        mask=row_mask[:, None],
    )
    tl.store(part_max_ptr + part_offset, M, mask=row_mask)
    tl.store(part_expsum_ptr + part_offset, L, mask=row_mask)


@triton.jit
def reduce_segments_short_q_balanced(
    output_ptr,  # [num_tokens, num_query_heads, HEAD_SIZE]
    part_output_ptr,
    part_max_ptr,
    part_expsum_ptr,
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs + 1]
    num_seqs,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    num_kv_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    MAX_SEGMENTS: tl.constexpr,
    TARGET: tl.constexpr,
    SEQS_PADDED: tl.constexpr,
):
    """Merge the equal-work segments of one query token's heads of one KV head.
    A row with no key in a segment (sum 0: its causal limit lies before the
    segment) does not set the max; a token of no sequence (CUDA-graph padding)
    gets zeros."""
    token_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    offs_s, num_segments, first_item, _, q1 = _short_q_balanced_plan(
        seq_lens_ptr,
        query_start_len_ptr,
        num_seqs,
        SEQS_PADDED,
        TARGET,
        MAX_SEGMENTS,
        BLOCK_SIZE,
    )
    seq_idx = tl.sum(((q1 <= token_idx) & (offs_s < num_seqs)).to(tl.int32), axis=0)
    seq_segments = tl.sum(tl.where(offs_s == seq_idx, num_segments, 0), axis=0)
    w0 = tl.sum(tl.where(offs_s == seq_idx, first_item, 0), axis=0)
    query_pos = token_idx - tl.load(query_start_len_ptr + tl.minimum(seq_idx, num_seqs))
    offs_g = tl.arange(0, num_queries_per_kv)
    offs_d = tl.arange(0, HEAD_SIZE)
    M = tl.full([num_queries_per_kv], float("-inf"), tl.float32)
    L = tl.zeros([num_queries_per_kv], tl.float32)
    acc = tl.zeros([num_queries_per_kv, HEAD_SIZE], tl.float32)
    for s in range(seq_segments):
        r = (
            ((w0 + s).to(tl.int64) * num_kv_heads + kv_head_idx) * BLOCK_M
            + query_pos * num_queries_per_kv
            + offs_g
        )
        l_s = tl.load(part_expsum_ptr + r)
        m_s = tl.where(l_s > 0, tl.load(part_max_ptr + r), float("-inf"))
        o_s = tl.load(part_output_ptr + r[:, None] * HEAD_SIZE + offs_d[None, :])
        m_n = tl.maximum(M, m_s)
        m_n = tl.where(m_n > float("-inf"), m_n, 0.0)
        a = tl.math.exp2(M - m_n)
        b = tl.math.exp2(m_s - m_n)
        L = L * a + l_s * b
        acc = acc * a[:, None] + o_s * b[:, None]
        M = m_n
    res = tl.where(L[:, None] > 0, acc / L[:, None], 0.0)
    out_offset = (
        token_idx.to(tl.int64) * output_stride_0
        + (kv_head_idx * num_queries_per_kv + offs_g)[:, None] * output_stride_1
        + offs_d[None, :]
    )
    tl.store(output_ptr + out_offset, res.to(output_ptr.dtype.element_ty))
