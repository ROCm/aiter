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
#
# With QK_INT8 (BF16 query and KV), Q.K^T runs on the INT8 MFMA, as SageAttention
# (fav3_sage) does; P.V stays BF16. kernel_unified_attention_2d_gfx942_k_int8 writes
# the call's K once into a contiguous INT8 scratch: the sequence's mean K taken out
# first (SageAttention's smooth_k: the scores lose q.mu, a constant per row, and the
# sink's logit loses it too), divided by a per-channel scale sqrt(amax |k - mu|) the
# kernel folds into Q (SmoothQuant's balance at alpha 1/2), one scale per KV tile. Q
# is quantized per query block. The int32 accumulator starts at the bit pattern of
# 1.5 x 2^23, so the sum reads as a float whose offset the exp2 FMA's row term takes
# off: no convert per score. MI300X, gpt-oss-120b prefill chunks at the 750 W power
# cap, the K pass included: 1.18x on 16k-token chunks, 1.15x on 3-8k, 1.28x on
# 1-2.4k, 1.08x under 1k. Relative rms distance to an fp32 reference on random data
# 0.013, against 0.0023 for BF16: a numerics trade the caller makes per layer (on
# gpt-oss-120b layers 18-35 stay within the BF16 floor of a 64-120k-token logprob
# probe, all layers do not).
#
# Short chunks (MI300X, gpt-oss-120b, sustained at the 750 W power cap): the 4-warp
# launches take two stages with the tile's page id from a scalar load (PAGE_ASM,
# outside the software pipeliner's view of the block table), and BF16 launches in KV
# segments also one wave per EU, which ends their VGPR spills (1.12-1.15x on
# 1.3-3.8k-token chunks over 36-96k contexts, 1.00-1.04x whole under 12k tokens,
# 1.02-1.05x for INT8 whole or in two segments); outputs are bit-identical to the
# configs they replace. The QK_INT8 K statistics take three launches
# (kernel_unified_attention_2d_gfx942_k_stats over two tiles per program, _k_reduce
# per sequence and KV head, then _k_int8) instead of a pass per tile and torch
# reductions: 63-86 us less per call.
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
def _page_id(ptr):
    # the tile's page id by a scalar load, outside the software pipeliner's view of
    # the block table
    return tl.inline_asm_elementwise(
        "s_load_dword $0, $1, 0x0\n s_waitcnt lgkmcnt(0)",
        "=s,s",
        [ptr],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _round_i8(x):
    # to int8, rounded to nearest (|x| <= 127)
    return (x + tl.where(x >= 0.0, 0.5, -0.5)).to(tl.int32).to(tl.int8)


# QK_INT8: the int32 accumulator starts at the bit pattern of 1.5 x 2^23; a sum s
# with |s| < 2^22 (HEAD_SIZE x 127^2 up to head 256) reads as the float 1.5 x 2^23 + s
_I8_ACC_INIT = tl.constexpr(0x4B400000)
_I8_ACC_INIT_F = tl.constexpr(12582912.0)


@triton.jit
def _int8_scores(Q8, K, qk_scale, ks_base, j, TILE_SIZE: tl.constexpr):
    # the scores of an INT8 tile as floats with the accumulator's offset, their
    # scale (the block's Q scale, in qk_scale, times the tile's K scale) and the
    # scaled offset the exp2's row term takes off
    S = tl.dot(Q8, K, acc=tl.full([Q8.shape[0], TILE_SIZE], _I8_ACC_INIT, tl.int32))
    scale = qk_scale * tl.load(ks_base + j)
    return S.to(tl.float32, bitcast=True), scale, scale * _I8_ACC_INIT_F


@triton.jit
def _exp2_row(m, s_off, QK_INT8: tl.constexpr):
    # the row term of P's exp2: with INT8 scores it takes their offset off too
    if QK_INT8:
        m = m + s_off
    return m


@triton.jit
def _scaled_max(S, scale, s_off, QK_INT8: tl.constexpr):
    # the row max of the scaled scores (the scale is positive)
    m = tl.max(S, axis=1) * scale
    if QK_INT8:
        m = m - s_off
    return m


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
    Q8=None,
    k8_base=None,
    ks_base=None,
    QK_INT8: tl.constexpr = False,
    HEAD_SIZE: tl.constexpr = 64,
    PAGE_ASM: tl.constexpr = False,
):
    pos = j * TILE_SIZE + offs_t
    if TILE_SIZE <= BLOCK_SIZE:
        # the tile lies in one page: one block-table load
        if PAGE_ASM:
            blk = _page_id(block_table_row + (j * TILE_SIZE) // BLOCK_SIZE).to(tl.int64)
        else:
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
    if QK_INT8:
        # K from the call's INT8 scratch (contiguous per KV head and sequence)
        k8_off = offs_d[:, None] + pos[None, :] * HEAD_SIZE
    if MASKED:
        ok = pos < prefix_len
        if QK_INT8:
            K = tl.load(k8_base + k8_off, mask=ok[None, :], other=0)
        else:
            K = tl.load(k_base + k_off, mask=ok[None, :], other=0.0).to(Q.dtype)
        V = tl.load(v_base + v_off, mask=ok[:, None], other=0.0).to(Q.dtype)
    else:
        if QK_INT8:
            K = tl.load(k8_base + k8_off)
        else:
            K = tl.load(k_base + k_off).to(Q.dtype)
        V = tl.load(v_base + v_off).to(Q.dtype)
    if QK_INT8:
        S, scale, s_off = _int8_scores(Q8, K, qk_scale, ks_base, j, TILE_SIZE)
    else:
        S = tl.dot(Q, K)
        scale = qk_scale
        s_off = 0.0
    if MASKED:
        S = tl.where(pos[None, :] < key_limit[:, None], S, float("-inf"))
    if FIXED:
        # M is the fixed reference (P's factor included): no row max, no rescale
        P = tl.math.exp2(S * scale - _exp2_row(M, s_off, QK_INT8)[:, None])
        L = L + tl.sum(P, axis=1)
        m_j = M
    else:
        # the max of the raw scores, scaled once per row
        m_j = tl.maximum(M, _scaled_max(S, scale, s_off, QK_INT8))
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        if P_LOG2 != 0:
            # P in [0, 2^P_LOG2]; L carries the factor too
            P = tl.math.exp2(
                S * scale - _exp2_row(m_j - P_LOG2, s_off, QK_INT8)[:, None]
            )
        else:
            P = tl.math.exp2(S * scale - _exp2_row(m_j, s_off, QK_INT8)[:, None])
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
    Q8=None,
    k8_base=None,
    ks_base=None,
    QK_INT8: tl.constexpr = False,
    HEAD_SIZE: tl.constexpr = 64,
    PAGE_ASM: tl.constexpr = False,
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
            Q8,
            k8_base,
            ks_base,
            QK_INT8,
            HEAD_SIZE,
            PAGE_ASM,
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
            Q8,
            k8_base,
            ks_base,
            QK_INT8,
            HEAD_SIZE,
            PAGE_ASM,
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
    qk_scale,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    Q8=None,
    k8_base=None,
    ks_base=None,
    QK_INT8: tl.constexpr = False,
    HEAD_SIZE: tl.constexpr = 64,
):
    # the row max of a KV tile's scaled scores, causal mask applied
    pos = j * TILE_SIZE + offs_t
    ok = pos < prefix_len
    if QK_INT8:
        K = tl.load(
            k8_base + offs_d[:, None] + pos[None, :] * HEAD_SIZE,
            mask=ok[None, :],
            other=0,
        )
        S, scale, s_off = _int8_scores(Q8, K, qk_scale, ks_base, j, TILE_SIZE)
    else:
        blk = tl.load(block_table_row + pos // BLOCK_SIZE).to(tl.int64)
        tok = (pos % BLOCK_SIZE).to(tl.int64)
        k_off = (
            blk[None, :] * stride_k_cache_0
            + offs_d[:, None]
            + tok[None, :] * stride_k_cache_1
        )
        K = tl.load(k_base + k_off, mask=ok[None, :], other=0.0).to(Q.dtype)
        S = tl.dot(Q, K)
        scale = qk_scale
        s_off = 0.0
    S = tl.where(pos[None, :] < key_limit[:, None], S, float("-inf"))
    return _scaled_max(S, scale, s_off, QK_INT8)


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
    # QK_INT8, from kernel_unified_attention_2d_gfx942_k_int8 and _k_stats
    k_int8_ptr=None,  # [num_kv_heads, num_seqs, tiles x TILE_SIZE, HEAD_SIZE] int8
    k_tile_scale_ptr=None,  # [num_kv_heads, num_seqs, tiles] fp32
    k_mean_ptr=None,  # [num_kv_heads, num_seqs, HEAD_SIZE] fp32, the sequence's mean K
    k_chan_scale_ptr=None,  # as k_mean_ptr: the per-channel K scale
    segm_sink_shift_ptr=None,  # SPLIT with sinks: [programs, BLOCK_M] fp32
    stride_k_int8_0: tl.int64 = 0,
    stride_k_int8_1: tl.int64 = 0,
    stride_k_tile_scale_0: tl.int64 = 0,
    stride_k_tile_scale_1: tl.int64 = 0,
    stride_k_stat_0: tl.int64 = 0,  # of k_mean_ptr and k_chan_scale_ptr
    stride_k_stat_1: tl.int64 = 0,
    QK_INT8: tl.constexpr = False,  # Q.K^T on the INT8 MFMA (BF16 only)
    PAGE_ASM: tl.constexpr = False,  # the tile's page id by a scalar load (_page_id)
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

    Q8 = None
    k8_base = None
    ks_base = None
    if QK_INT8:
        # Q times the per-channel K scale, to INT8 with one scale per block (amax
        # to 127), rounded to nearest; its scale rides in qk_scale
        stat_off = (
            kv_head_idx * stride_k_stat_0
            + seq_idx.to(tl.int64) * stride_k_stat_1
            + offs_d
        )
        Qf = Q.to(tl.float32)
        Qc = Qf * tl.load(k_chan_scale_ptr + stat_off)[None, :]
        q_amax = tl.max(tl.max(tl.abs(Qc), axis=1), axis=0)
        q_scale = tl.where(q_amax > 0.0, q_amax * (1.0 / 127.0), 1.0)
        Q8 = _round_i8(Qc * (1.0 / q_scale))
        # the scores lack q.mu (K smoothed): the sink's logit too
        sink_shift = qk_scale * tl.sum(
            Qf * tl.load(k_mean_ptr + stat_off)[None, :], axis=1
        )
        qk_scale = qk_scale * q_scale
        k8_base = (
            k_int8_ptr
            + kv_head_idx * stride_k_int8_0
            + seq_idx.to(tl.int64) * stride_k_int8_1
        )
        ks_base = (
            k_tile_scale_ptr
            + kv_head_idx * stride_k_tile_scale_0
            + seq_idx.to(tl.int64) * stride_k_tile_scale_1
        )

    if USE_SINKS:
        M0 = tl.load(sink_ptr + head).to(tl.float32) * _RCP_LN2
        if QK_INT8:
            M0 = M0 - sink_shift
            if SPLIT:  # noqa: SIM102 (SPLIT is a constexpr)
                # the combine adds the sink's term: the shift goes with it
                if tl.program_id(2) == 0:
                    shift_off = (
                        q_block_global_idx * tl.num_programs(0) + kv_head_idx
                    ).to(tl.int64) * BLOCK_M
                    tl.store(segm_sink_shift_ptr + shift_off + offs_m, sink_shift)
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
        ref = _tile_max(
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
            qk_scale,
            BLOCK_SIZE,
            TILE_SIZE,
            Q8,
            k8_base,
            ks_base,
            QK_INT8,
            HEAD_SIZE,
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
                qk_scale,
                BLOCK_SIZE,
                TILE_SIZE,
                Q8,
                k8_base,
                ks_base,
                QK_INT8,
                HEAD_SIZE,
            ),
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
            Q8,
            k8_base,
            ks_base,
            QK_INT8,
            HEAD_SIZE,
            PAGE_ASM,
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
                Q8,
                k8_base,
                ks_base,
                QK_INT8,
                HEAD_SIZE,
                PAGE_ASM,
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
            Q8,
            k8_base,
            ks_base,
            QK_INT8,
            HEAD_SIZE,
            PAGE_ASM,
        )
        ref = ref - P_LOG2

    if SPLIT:
        prgm = (
            tl.program_id(2) * tl.num_programs(1) + q_block_global_idx
        ) * tl.num_programs(0) + kv_head_idx
        ref_sum = segm_ref_sum_ptr + prgm.to(tl.int64) * (2 * BLOCK_M)
        if not USE_SINKS:
            # a row without keys in this segment (its causal horizon ends before
            # the segment) took reference 0: store -inf, or the combine would take
            # 0 as the row's max and underflow its real segments to 0 / 0
            ref = tl.where(L > 0.0, ref, float("-inf"))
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
    segm_sink_shift_ptr=None,  # QK_INT8 with sinks: [programs, BLOCK_M] fp32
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
        sink = tl.load(sink_ptr + head).to(tl.float32) * _RCP_LN2
        if segm_sink_shift_ptr is not None:
            # INT8 scores lack q.mu: so does the sink's logit
            shift_off = (q_block_global_idx * tl.num_programs(0) + kv_head_idx).to(
                tl.int64
            ) * BLOCK_M
            sink = sink - tl.load(segm_sink_shift_ptr + shift_off + offs_m)
        L = L + tl.math.exp2(sink - R)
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


@triton.jit
def kernel_unified_attention_2d_gfx942_k_stats(
    k_sum_ptr,  # [num_kv_heads, num_seqs, groups, HEAD_SIZE] fp32
    k_max_ptr,  # as k_sum_ptr
    k_min_ptr,  # as k_sum_ptr
    key_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    block_table_stride: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    TILES: tl.constexpr,  # K tiles per program
):
    # QK_INT8: the sum, max and min over the keys of a group of TILES K tiles
    # (TILES x TILE_SIZE keys of one KV head of one sequence), per channel; groups
    # past the sequence are not written (_k_reduce reads the sequence's own)
    group_idx = tl.program_id(0)
    seq_idx = tl.program_id(1)
    kv_head_idx = tl.program_id(2)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    if group_idx * TILES * TILE_SIZE >= seq_len:
        return
    offs_d = tl.arange(0, HEAD_SIZE)
    k_sum = tl.zeros([HEAD_SIZE], tl.float32)
    k_max = tl.full([HEAD_SIZE], float("-inf"), tl.float32)
    k_min = tl.full([HEAD_SIZE], float("inf"), tl.float32)
    for i in range(TILES):
        pos = (group_idx * TILES + i) * TILE_SIZE + tl.arange(0, TILE_SIZE)
        ok = pos < seq_len
        blk = tl.load(
            block_tables_ptr
            + seq_idx.to(tl.int64) * block_table_stride
            + pos // BLOCK_SIZE,
            mask=ok,
            other=0,
        ).to(tl.int64)
        k_off = (
            blk[:, None] * stride_k_cache_0
            + (pos % BLOCK_SIZE).to(tl.int64)[:, None] * stride_k_cache_1
            + offs_d[None, :]
        )
        K = tl.load(
            key_cache_ptr + kv_head_idx * stride_k_cache_2 + k_off,
            mask=ok[:, None],
            other=0.0,
        ).to(tl.float32)
        k_sum += tl.sum(K, axis=0)
        k_max = tl.maximum(
            k_max, tl.max(tl.where(ok[:, None], K, float("-inf")), axis=0)
        )
        k_min = tl.minimum(
            k_min, tl.min(tl.where(ok[:, None], K, float("inf")), axis=0)
        )
    out = (
        (kv_head_idx * tl.num_programs(1) + seq_idx) * tl.num_programs(0) + group_idx
    ).to(tl.int64) * HEAD_SIZE + offs_d
    tl.store(k_sum_ptr + out, k_sum)
    tl.store(k_max_ptr + out, k_max)
    tl.store(k_min_ptr + out, k_min)


@triton.jit
def kernel_unified_attention_2d_gfx942_k_reduce(
    k_mean_ptr,  # [num_kv_heads, num_seqs, HEAD_SIZE] fp32
    k_chan_scale_ptr,  # as k_mean_ptr
    k_sum_ptr,  # [num_kv_heads, num_seqs, groups, HEAD_SIZE] fp32, from _k_stats
    k_max_ptr,  # as k_sum_ptr
    k_min_ptr,  # as k_sum_ptr
    seq_lens_ptr,  # [num_seqs]
    num_groups,
    HEAD_SIZE: tl.constexpr,
    GROUP_KEYS: tl.constexpr,  # keys per group of _k_stats
    GB: tl.constexpr = 32,  # groups per load
):
    # QK_INT8, one (sequence, KV head): the mean K over the sequence's keys and the
    # per-channel scale sqrt(amax |k - mean|) from _k_stats's groups
    seq_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    num_seqs = tl.num_programs(0)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    seq_groups = tl.cdiv(seq_len, GROUP_KEYS)
    offs_d = tl.arange(0, HEAD_SIZE)
    base = (kv_head_idx * num_seqs + seq_idx).to(tl.int64) * num_groups * HEAD_SIZE
    k_sum = tl.zeros([GB, HEAD_SIZE], tl.float32)
    k_max = tl.full([GB, HEAD_SIZE], float("-inf"), tl.float32)
    k_min = tl.full([GB, HEAD_SIZE], float("inf"), tl.float32)
    for g0 in range(0, seq_groups, GB):
        gi = g0 + tl.arange(0, GB)
        m = (gi < seq_groups)[:, None]
        off = base + gi.to(tl.int64)[:, None] * HEAD_SIZE + offs_d[None, :]
        k_sum += tl.load(k_sum_ptr + off, mask=m, other=0.0)
        k_max = tl.maximum(k_max, tl.load(k_max_ptr + off, mask=m, other=float("-inf")))
        k_min = tl.minimum(k_min, tl.load(k_min_ptr + off, mask=m, other=float("inf")))
    o = (kv_head_idx * num_seqs + seq_idx).to(tl.int64) * HEAD_SIZE + offs_d
    mean = tl.sum(k_sum, axis=0) / tl.maximum(seq_len, 1).to(tl.float32)
    amax = tl.maximum(tl.max(k_max, axis=0) - mean, mean - tl.min(k_min, axis=0))
    tl.store(k_mean_ptr + o, mean)
    tl.store(k_chan_scale_ptr + o, tl.sqrt(tl.maximum(amax, 1e-6)))


@triton.jit
def kernel_unified_attention_2d_gfx942_k_int8(
    k_int8_ptr,  # [num_kv_heads, num_seqs, tiles x TILE_SIZE, HEAD_SIZE] int8
    k_tile_scale_ptr,  # [num_kv_heads, num_seqs, tiles] fp32
    key_cache_ptr,  # [num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    k_mean_ptr,  # [num_kv_heads, num_seqs, HEAD_SIZE] fp32
    k_chan_scale_ptr,  # as k_mean_ptr
    block_table_stride: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_int8_0: tl.int64,
    stride_k_int8_1: tl.int64,
    stride_k_tile_scale_0: tl.int64,
    stride_k_tile_scale_1: tl.int64,
    stride_k_stat_0: tl.int64,
    stride_k_stat_1: tl.int64,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    # QK_INT8: one K tile (TILE_SIZE keys of one KV head of one sequence) of the
    # paged BF16 cache to INT8, (k - mean) / channel scale with one fp32 scale (amax
    # to 127), rounded to nearest; keys past the sequence are written as 0
    tile_idx = tl.program_id(0)
    seq_idx = tl.program_id(1)
    kv_head_idx = tl.program_id(2)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    if tile_idx * TILE_SIZE >= seq_len:
        return
    pos = tile_idx * TILE_SIZE + tl.arange(0, TILE_SIZE)
    offs_d = tl.arange(0, HEAD_SIZE)
    ok = pos < seq_len
    blk = tl.load(
        block_tables_ptr
        + seq_idx.to(tl.int64) * block_table_stride
        + pos // BLOCK_SIZE,
        mask=ok,
        other=0,
    ).to(tl.int64)
    k_off = (
        blk[:, None] * stride_k_cache_0
        + (pos % BLOCK_SIZE).to(tl.int64)[:, None] * stride_k_cache_1
        + offs_d[None, :]
    )
    K = tl.load(
        key_cache_ptr + kv_head_idx * stride_k_cache_2 + k_off,
        mask=ok[:, None],
        other=0.0,
    ).to(tl.float32)
    stat_off = (
        kv_head_idx * stride_k_stat_0 + seq_idx.to(tl.int64) * stride_k_stat_1 + offs_d
    )
    K = tl.where(ok[:, None], K - tl.load(k_mean_ptr + stat_off)[None, :], 0.0)
    K = K / tl.load(k_chan_scale_ptr + stat_off)[None, :]
    amax = tl.max(tl.max(tl.abs(K), axis=1), axis=0)
    scale = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
    k8_off = (
        kv_head_idx * stride_k_int8_0
        + seq_idx.to(tl.int64) * stride_k_int8_1
        + pos.to(tl.int64)[:, None] * HEAD_SIZE
        + offs_d[None, :]
    )
    tl.store(k_int8_ptr + k8_off, _round_i8(K * (1.0 / scale)))
    tl.store(
        k_tile_scale_ptr
        + kv_head_idx * stride_k_tile_scale_0
        + seq_idx.to(tl.int64) * stride_k_tile_scale_1
        + tile_idx,
        scale,
    )
