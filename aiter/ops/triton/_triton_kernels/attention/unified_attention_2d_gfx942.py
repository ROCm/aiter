# Prefill attention over the paged KV cache on gfx942: the calls unified_attention
# sends to its 2D launch of kernel_unified_attention, causal without window, ALiBi,
# QQ bias, softcap or output quantization, head size 64, BF16 x BF16 or FP8 x FP8.
# Same work split as that 2D launch (one program per KV head x query block of
# BLOCK_Q tokens x G query heads, softmax in fp32 with exp2, sinks, paged KV), with a
# KV loop that is MFMA-bound instead of VALU-bound on gfx942. Per 64-key tile and
# wave the 2D kernel issues about 470 VALU instructions against 32 MFMAs in its BF16
# loop; most of them are work this loop does not do:
#
# - the causal mask on every KV tile: only the tiles holding the block's query
#   tokens apply it (a peeled loop); the context tiles before them run unmasked;
# - the softmax scale as a multiply on every score: it is folded into the exp's
#   FMA, exp2(S * c - m);
# - BF16 only: the online softmax. P is taken against a fixed reference per row,
#   the max of the sink, the block's first KV tile and its last unmasked tile (the
#   choice of ROCm/aiter#8418 for gfx1250), so the loop has no row max, no rescale
#   of acc and L and no alpha. P = 2^(s - ref) is exact in fp32 and BF16 range; a
#   block whose sum L passes 2^OVF_LOG2 (a score far above the reference) or is NaN
#   runs again with the online softmax. An FP8 P would overflow its format, so FP8
#   keeps the online loop;
# - BF16 only: P -> BF16 for the P.V MFMA. gfx942 has no f32 -> bf16 convert, and
#   Triton's round-to-nearest-even emits five instructions per element. Here P is
#   rounded to nearest, ties away, on its bit pattern (an add per element and one
#   v_perm per pair). With P_LOG2 != 0 (AITER_UA2D_GFX942_BF16_P_TRUNC=1) it is
#   truncated instead (the v_perm alone, 1-4.7% faster): truncation takes
#   2^-8 / (2 ln 2) = 0.282% off P on average (the mantissas of exp2 outputs are
#   log-uniform), so P is taken that much high (2^P_LOG2) before it, L carries the
#   same factor and the output is multiplied back. That leaves a per-row bias on
#   rows whose weight sits on a few keys, which a 64-120k-token logprob probe of
#   gpt-oss-120b put just outside the BF16 numerics floor; rounding to nearest
#   stays well inside it.
#
# Plus one block-table load per KV tile when the tile lies in one page, the last
# query blocks (the longest rows) dispatched first, and a KV split for launches
# that fill the CUs badly (short chunks over long contexts): SPLIT runs each
# program over one segment of the KV tiles into fp32 partials (reference, sum,
# unnormalised acc), which kernel_unified_attention_2d_gfx942_combine merges, the
# sink added once. The FP8 path keeps the 2D kernel's numerics (P cast to the KV's
# FP8 type against the running row max, the descales applied the same way).
#
# MI300X, gpt-oss-120b prefill chunks (64 query / 8 KV heads, head 64, sinks), BF16
# KV on page 64, P rounded: 1.47-1.60x the 2D kernel on 2-16k-token chunks (72.6-74.4%
# of the measured BF16 MFMA peak on 16k-token chunks; 0.96x the time of truncated P),
# 2x on a 624-token chunk with the KV split; 2.1-3.3x the 3D kernel on a single
# 64-300-token chunk over a 50-100k context. FP8 x FP8 on page 128 1.10-1.12x
# against the tuned FP8 row of ROCm/aiter#8380.
import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.attention.unified_attention import find_seq_idx

RCP_LN2 = 1.4426950408889634
_RCP_LN2 = tl.constexpr(RCP_LN2)


@triton.jit
def _bf16_truncate(x):
    # f32 -> bf16, the upper half of the bit pattern; x is not NaN
    return (
        (x.to(tl.uint32, bitcast=True) >> 16)
        .to(tl.uint16)
        .to(tl.bfloat16, bitcast=True)
    )


@triton.jit
def _bf16_rna(x):
    # f32 -> bf16, round to nearest (ties away) on the bit pattern; x is not NaN
    return (
        ((x.to(tl.uint32, bitcast=True) + 0x8000) >> 16)
        .to(tl.uint16)
        .to(tl.bfloat16, bitcast=True)
    )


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
    FIXED: tl.constexpr,
    P_LOG2: tl.constexpr,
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
    if FIXED:
        # M is the fixed reference (P's factor included): no row max, no rescale
        P = tl.math.exp2(S * qk_scale - M[:, None])
        L = L + tl.sum(P, axis=1)
        m_j = M
    else:
        # the scale is positive: the max of the raw scores, scaled once per row
        m_j = tl.maximum(M, tl.max(S, axis=1) * qk_scale)
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        if P_LOG2 != 0:
            # P in [0, 2^P_LOG2]; L carries the factor too
            P = tl.math.exp2(S * qk_scale - (m_j - P_LOG2)[:, None])
        else:
            P = tl.math.exp2(S * qk_scale - m_j[:, None])
        alpha = tl.math.exp2(M - m_j)
        L = L * alpha + tl.sum(P, axis=1)
        acc = acc * alpha[:, None]
    if V.dtype == tl.bfloat16:
        # P carries the truncation's mean only when it is truncated
        if P_LOG2 != 0:
            acc = tl.dot(_bf16_truncate(P), V, acc=acc)
        else:
            acc = tl.dot(_bf16_rna(P), V, acc=acc)
    else:
        acc = tl.dot(P.to(V.dtype), V, acc=acc)
    return acc, m_j, L


@triton.jit
def _walk(
    Q,
    k_base,
    v_base,
    acc,
    M,
    L,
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
    tile_start,
    full_tiles,
    num_tiles,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    FIXED: tl.constexpr,
    P_LOG2: tl.constexpr,
):
    # tiles [tile_start, full_tiles) unmasked, [full_tiles, num_tiles) masked
    for j in range(tile_start, full_tiles):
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
            FIXED,
            P_LOG2,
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
            FIXED,
            P_LOG2,
        )
    return acc, M, L


@triton.jit
def _tile_max(
    Q,
    k_base,
    j,
    offs_t,
    offs_d,
    block_table_row,
    stride_k_cache_0,
    stride_k_cache_1,
    key_limit,
    prefix_len,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    # the row max of a KV tile's raw scores, causal mask applied
    pos = j * TILE_SIZE + offs_t
    blk = tl.load(block_table_row + pos // BLOCK_SIZE).to(tl.int64)
    tok = (pos % BLOCK_SIZE).to(tl.int64)
    k_off = (
        blk[None, :] * stride_k_cache_0
        + offs_d[:, None]
        + tok[None, :] * stride_k_cache_1
    )
    ok = pos < prefix_len
    K = tl.load(k_base + k_off, mask=ok[None, :], other=0.0).to(Q.dtype)
    S = tl.dot(Q, K)
    S = tl.where(pos[None, :] < key_limit[:, None], S, float("-inf"))
    return tl.max(S, axis=1)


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
    segm_acc_ptr,  # SPLIT: [segments, programs, BLOCK_M, HEAD_SIZE] fp32
    segm_ref_sum_ptr,  # SPLIT: [segments, programs, 2, BLOCK_M] fp32
    qk_scale,  # softmax scale * log2(e)
    num_seqs,
    tiles_per_segment,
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
    FIXED: tl.constexpr,  # BF16: the fixed-reference loop
    P_LOG2: tl.constexpr,  # log2 of the factor a truncated P carries (0: P rounded)
    OVF_LOG2: tl.constexpr,  # FIXED: a sum above 2^OVF_LOG2 reruns the block online
    SPLIT: tl.constexpr,  # one KV segment per program_id(2), partials to segm_*
):
    # KV head fastest: the programs of one query block are spread over the XCDs, so
    # each XCD's L2 serves the programs of one KV head
    kv_head_idx = tl.program_id(0)
    # the last query blocks (the longest rows) first
    q_block_global_idx = tl.num_programs(1) - 1 - tl.program_id(1)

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
        M0 = tl.load(sink_ptr + head).to(tl.float32) * _RCP_LN2
    else:
        M0 = tl.full([BLOCK_M], float("-inf"), tl.float32)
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

    tile_start = 0
    if SPLIT:
        # one KV segment; the sink's term joins in the combine
        segm_idx = tl.program_id(2)
        tile_start = segm_idx * tiles_per_segment
        num_tiles = tl.minimum(num_tiles, tile_start + tiles_per_segment)
        full_tiles = tl.minimum(tl.maximum(full_tiles, tile_start), num_tiles)
        L0 = tl.zeros([BLOCK_M], tl.float32)
        if tile_start >= num_tiles:
            # an empty segment: reference -inf, sum 0 (its acc is not read)
            prgm = (
                segm_idx * tl.num_programs(1) + q_block_global_idx
            ) * tl.num_programs(0) + kv_head_idx
            ref_sum = segm_ref_sum_ptr + prgm.to(tl.int64) * (2 * BLOCK_M)
            tl.store(ref_sum + offs_m, tl.full([BLOCK_M], float("-inf"), tl.float32))
            tl.store(ref_sum + BLOCK_M + offs_m, L0)
            return
    else:
        # the sink's term, times the factor P carries
        L0 = tl.full([BLOCK_M], 2.0**P_LOG2, tl.float32)
    if FIXED:
        # the fixed reference: the max of the sink, the first tile and the last
        # unmasked tile (of the segment, with SPLIT), lowered by P_LOG2
        ref = (
            _tile_max(
                Q,
                k_base,
                tile_start,
                offs_t,
                offs_d,
                block_table_row,
                stride_k_cache_0,
                stride_k_cache_1,
                key_limit,
                prefix_len,
                BLOCK_SIZE,
                TILE_SIZE,
            )
            * qk_scale
        )
        last_full = tl.maximum(full_tiles - 1, tile_start)
        ref = tl.maximum(
            ref,
            _tile_max(
                Q,
                k_base,
                last_full,
                offs_t,
                offs_d,
                block_table_row,
                stride_k_cache_0,
                stride_k_cache_1,
                key_limit,
                prefix_len,
                BLOCK_SIZE,
                TILE_SIZE,
            )
            * qk_scale,
        )
        ref = tl.maximum(ref, M0)
        ref = tl.where(ref > float("-inf"), ref, 0.0) - P_LOG2
        if SPLIT:
            L = L0
        else:
            # the sink's term against the reference (P's factor included)
            L = tl.math.exp2(M0 - ref)
        acc, ref, L = _walk(
            Q,
            k_base,
            v_base,
            acc,
            ref,
            L,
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
            tile_start,
            full_tiles,
            num_tiles,
            BLOCK_SIZE,
            TILE_SIZE,
            True,
            P_LOG2,
        )
        # NaN or a sum near overflow: run the block again with the online softmax
        L_bad = tl.where(L < float("inf"), L, float("inf"))  # NaN too
        if tl.max(L_bad, axis=0) > 2.0**OVF_LOG2:
            acc, ref, L = _walk(
                Q,
                k_base,
                v_base,
                tl.zeros([BLOCK_M, HEAD_SIZE], tl.float32),
                M0,
                L0,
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
                tile_start,
                full_tiles,
                num_tiles,
                BLOCK_SIZE,
                TILE_SIZE,
                False,
                P_LOG2,
            )
            ref = ref - P_LOG2
    else:
        acc, ref, L = _walk(
            Q,
            k_base,
            v_base,
            acc,
            M0,
            L0,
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
            tile_start,
            full_tiles,
            num_tiles,
            BLOCK_SIZE,
            TILE_SIZE,
            False,
            P_LOG2,
        )
        ref = ref - P_LOG2

    if SPLIT:
        prgm = (
            tl.program_id(2) * tl.num_programs(1) + q_block_global_idx
        ) * tl.num_programs(0) + kv_head_idx
        ref_sum = segm_ref_sum_ptr + prgm.to(tl.int64) * (2 * BLOCK_M)
        tl.store(ref_sum + offs_m, ref)
        tl.store(ref_sum + BLOCK_M + offs_m, L)
        tl.store(
            segm_acc_ptr
            + prgm.to(tl.int64) * (BLOCK_M * HEAD_SIZE)
            + offs_m[:, None] * HEAD_SIZE
            + offs_d[None, :],
            acc,
        )
        return
    # acc / L, times the factor P's truncation took off (L kept it; 1 when rounded)
    acc = acc * (v_descale * 2.0**P_LOG2 / L[:, None])
    o_off = (
        (q_start + qi).to(tl.int64)[:, None] * output_stride_0
        + head[:, None] * output_stride_1
        + offs_d[None, :]
    )
    tl.store(output_ptr + o_off, acc, mask=row_ok[:, None])


@triton.jit
def kernel_unified_attention_2d_gfx942_combine(
    output_ptr,
    segm_acc_ptr,
    segm_ref_sum_ptr,
    sink_ptr,
    query_start_len_ptr,
    v_descale_ptr,
    num_seqs,
    num_segments,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    num_queries_per_kv: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    USE_SINKS: tl.constexpr,
    P_LOG2: tl.constexpr,
):
    # merge the KV segments of one (KV head, query block): references r_s (log2,
    # P's factor included), sums L_s and unnormalised acc_s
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
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    qi = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    head = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    row_ok = qi < q_len
    R = tl.full([BLOCK_M], float("-inf"), tl.float32)
    L = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], tl.float32)
    for s in range(num_segments):
        prgm = (s * tl.num_programs(1) + q_block_global_idx) * tl.num_programs(
            0
        ) + kv_head_idx
        ref_sum = segm_ref_sum_ptr + prgm.to(tl.int64) * (2 * BLOCK_M)
        r_s = tl.load(ref_sum + offs_m)
        L_s = tl.load(ref_sum + BLOCK_M + offs_m)
        a_s = tl.load(
            segm_acc_ptr
            + prgm.to(tl.int64) * (BLOCK_M * HEAD_SIZE)
            + offs_m[:, None] * HEAD_SIZE
            + offs_d[None, :],
            mask=(L_s > 0)[:, None],
            other=0.0,
        )
        R_new = tl.maximum(R, r_s)
        R_safe = tl.where(R_new > float("-inf"), R_new, 0.0)
        # exp2(-inf - finite) = 0: an empty segment adds nothing
        alpha = tl.math.exp2(R - R_safe)
        beta = tl.math.exp2(r_s - R_safe)
        L = L * alpha + L_s * beta
        acc = acc * alpha[:, None] + a_s * beta[:, None]
        R = R_new
    if USE_SINKS:
        # the references are lowered by P_LOG2: the sink's term carries the factor
        L = L + tl.math.exp2(tl.load(sink_ptr + head).to(tl.float32) * _RCP_LN2 - R)
    v_descale = 1.0
    if v_descale_ptr is not None:
        v_descale = tl.load(v_descale_ptr)
    acc = acc * (v_descale * 2.0**P_LOG2 / L[:, None])
    o_off = (
        (q_start + qi).to(tl.int64)[:, None] * output_stride_0
        + head[:, None] * output_stride_1
        + offs_d[None, :]
    )
    tl.store(output_ptr + o_off, acc, mask=row_ok[:, None])
