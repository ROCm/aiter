# The kernels in this file are adapted from vLLM:
# https://github.com/vllm-project/vllm/blob/main/vllm/attention/ops/triton_unified_attention.py
import torch
import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.types import e4m3_dtype

float8_info = torch.finfo(e4m3_dtype)


@triton.jit
def fast_exp(x):
    RCP_LN2: tl.constexpr = 1.4426950408889634
    return tl.math.exp2(x * RCP_LN2)


@triton.jit
def cdiv_fn(x, y):
    return (x + y - 1) // y


@triton.jit
def apply_softcap(S, x):
    Sdiv = S / x
    p1 = tl.math.exp2(Sdiv)
    p2 = tl.math.exp2(-Sdiv)
    return x * (p1 - p2) / (p1 + p2)


@triton.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
    use_q_block_mode: tl.constexpr,
):
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val

        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid

    return left - 1


@triton.jit
def split_window_tiles(seq_len, query_len, TILE_SIZE, SLIDING_WINDOW: tl.constexpr):
    """First tile and tile count a sliding-window split carves for one sequence.

    No row sees a key before row 0's first, seq_len - query_len - SLIDING_WINDOW
    + 1, so the split covers only [tile_lo, cdiv(seq_len, TILE_SIZE)). The 3d
    kernels and reduce_segments must carve alike.
    """
    tile_lo = tl.maximum(seq_len - query_len - SLIDING_WINDOW + 1, 0) // TILE_SIZE
    return tile_lo, cdiv_fn(seq_len, TILE_SIZE) - tile_lo


_kernel_unified_attention_2d_repr = make_kernel_repr(
    "kernel_unified_attention_2d",
    [
        "num_query_heads",
        "num_queries_per_kv",
        "BLOCK_SIZE",
        "TILE_SIZE",
        "HEAD_SIZE",
        "HEAD_SIZE_PADDED",
        "V_HEAD_SIZE",
        "V_HEAD_SIZE_PADDED",
        "USE_ALIBI_SLOPES",
        "USE_QQ_BIAS",
        "USE_SOFTCAP",
        "USE_SINKS",
        "SLIDING_WINDOW",
        "BLOCK_Q",
        "BLOCK_M",
        "ALL_DECODE",
        "SHUFFLED_KV_CACHE",
        "SPLIT_UNMASKED_LOOP",
        "K_WIDTH",
    ],
)


@triton.jit(repr=_kernel_unified_attention_2d_repr)
def kernel_unified_attention_2d(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    alibi_slopes_ptr,  # [num_query_heads]
    qq_bias_ptr,  # [num_query_tokens, num_query_tokens]
    scale: tl.constexpr,  # float32
    q_descale_ptr,  # float32
    k_descale_ptr,  # float32
    v_descale_ptr,  # float32
    out_scale_ptr,  # float32
    softcap,  # float32
    num_query_heads: tl.constexpr,  # int
    num_queries_per_kv: tl.constexpr,  # int
    block_table_stride: tl.int64,  # int
    query_stride_0: tl.int64,  # int
    query_stride_1: tl.int64,  # int, should be equal to head_size
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    qq_bias_stride_0: tl.int64,  # int
    BLOCK_SIZE: tl.constexpr,  # int
    TILE_SIZE: tl.constexpr,  # int must be power of 2
    HEAD_SIZE: tl.constexpr,  # int
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    V_HEAD_SIZE: tl.constexpr,  # int, value head size (may differ from HEAD_SIZE)
    V_HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    USE_ALIBI_SLOPES: tl.constexpr,  # bool
    USE_QQ_BIAS: tl.constexpr,  # bool
    USE_SOFTCAP: tl.constexpr,  # bool
    USE_SINKS: tl.constexpr,  # bool
    SLIDING_WINDOW: tl.constexpr,  # int
    stride_k_cache_0: tl.int64,  # int
    stride_k_cache_1: tl.int64,  # int
    stride_k_cache_2: tl.int64,  # int
    stride_k_cache_3: tl.constexpr,  # int
    stride_v_cache_0: tl.int64,  # int
    stride_v_cache_1: tl.int64,  # int
    stride_v_cache_2: tl.int64,  # int
    stride_v_cache_3: tl.constexpr,  # int
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,  # int
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
    ALL_DECODE: tl.constexpr = False,  # bool
    SHUFFLED_KV_CACHE: tl.constexpr = False,  # bool
    SPLIT_UNMASKED_LOOP: tl.constexpr = False,  # bool
    K_WIDTH: tl.constexpr = 0,  # int
):
    # SPLIT_UNMASKED_LOOP does not support SHUFFLED_KV_CACHE or SLIDING_WINDOW.
    tl.static_assert(
        not (SPLIT_UNMASKED_LOOP and SHUFFLED_KV_CACHE),
        "SPLIT_UNMASKED_LOOP does not support SHUFFLED_KV_CACHE",
    )
    tl.static_assert(
        not (SPLIT_UNMASKED_LOOP and SLIDING_WINDOW > 0),
        "SPLIT_UNMASKED_LOOP does not support sliding-window attention",
    )

    kv_head_idx = tl.program_id(0)
    q_block_global_idx = tl.program_id(1)

    # needed to use exp2 (exp2 -> exp conversion)
    RCP_LN2 = 1.4426950408889634
    qk_scale = scale * RCP_LN2

    if ALL_DECODE:
        seq_idx = q_block_global_idx
        q_block_local_idx: tl.int32 = 0
        cur_batch_query_len: tl.int32 = 1
        cur_batch_in_all_start_index: tl.int32 = q_block_global_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
        )

        q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx

        q_block_local_idx = q_block_global_idx - q_block_start_idx

        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
        cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1)

        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

        if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
            return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_vd = tl.arange(0, V_HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    offs_shfl = None
    if SHUFFLED_KV_CACHE:
        offs_shfl = tl.arange(0, TILE_SIZE * HEAD_SIZE_PADDED)

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    if HEAD_SIZE_PADDED != HEAD_SIZE:
        dim_mask = offs_d < HEAD_SIZE
    else:
        dim_mask = tl.full((1,), 1, dtype=tl.int1)
    if V_HEAD_SIZE_PADDED != V_HEAD_SIZE:
        v_dim_mask = offs_vd < V_HEAD_SIZE
    else:
        v_dim_mask = tl.full((1,), 1, dtype=tl.int1)
    query_mask_0 = query_pos < cur_batch_query_len
    query_mask_1 = query_offset_1 < num_query_heads

    if ALL_DECODE or BLOCK_M >= num_query_heads:
        Q_cache_modifier: tl.constexpr = ".cg"
    else:
        Q_cache_modifier: tl.constexpr = ""
    # Q : (BLOCK_M, HEAD_SIZE_PADDED)
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        other=0.0,
        cache_modifier=Q_cache_modifier,
    )

    block_table_offset = seq_idx * block_table_stride

    if not USE_SINKS:
        M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    else:
        # Prescale with RCP_LN2, needed for exp2
        M = (
            tl.load(
                sink_ptr + query_offset_1,
                mask=query_mask_1,
                other=float("-inf"),
            ).to(dtype=tl.float32)
            * RCP_LN2
        )

    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, V_HEAD_SIZE_PADDED], dtype=tl.float32)

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # context length for this particular sequences
    context_len = seq_len - cur_batch_query_len

    # alibi slope for this head
    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0
        )

    # query-query attention bias
    if USE_QQ_BIAS:
        qq_bias_row_ptrs = (
            qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0
        )  # shape: [BLOCK_M]

    # compute the length of the longest sequence prefix spanned by any
    # query token in the current q_block (q_block_local_idx)
    max_seq_prefix_len = (
        context_len
        + q_block_local_idx * BLOCK_Q
        + (BLOCK_M - 1) // num_queries_per_kv
        + 1
    )

    # adjust for potential padding in the last q_block by considering the
    # actual sequence length
    max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
    # The last tile can run past the sequence; keep its block-table reads inside the table.
    last_block_idx = tl.maximum(max_seq_prefix_len - 1, 0) // BLOCK_SIZE

    # calculate the number of tiles that need to be processed to
    # cover the longest sequence prefix (due to causal masking, tiles beyond
    # this prefix can be skipped)
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)

    # ---- Sliding-window tile pruning --------------------
    # Default: keep previous global behavior
    tile_start = 0
    tile_end = num_tiles
    if SLIDING_WINDOW > 0:
        # Query rows covered by this Q-block
        qpos_lo = q_block_local_idx * BLOCK_Q
        qpos_hi = tl.minimum(
            qpos_lo + (BLOCK_M - 1) // num_queries_per_kv,
            cur_batch_query_len - 1,
        )
        # For sliding window, each query position q can only attend to
        # keys in the range [q_abs - SLIDING_WINDOW + 1, q_abs]
        # where q_abs = context_len + q
        # The union of allowed key positions for this Q-block is:
        # [context_len + qpos_lo - SLIDING_WINDOW + 1, context_len + qpos_hi]
        first_allowed_key = context_len + qpos_lo - SLIDING_WINDOW + 1
        last_allowed_key = context_len + qpos_hi
        # Convert to tile indices and clamp
        tile_start = tl.maximum(0, first_allowed_key // TILE_SIZE)
        tile_end = tl.minimum((last_allowed_key // TILE_SIZE) + 1, num_tiles)
    if q_descale_ptr is not None:
        q_descale = tl.load(q_descale_ptr)
        qk_scale = qk_scale * q_descale
    else:
        q_descale = None
    if k_descale_ptr is not None and v_descale_ptr is not None:
        k_descale = tl.load(k_descale_ptr)
        v_descale = tl.load(v_descale_ptr)
        qk_scale = qk_scale * k_descale
    else:
        k_descale = None
        v_descale = None
    KV_cache_modifier: tl.constexpr = ".cg" if ALL_DECODE else ""

    masked_tile_start = tile_start
    if SPLIT_UNMASKED_LOOP:
        min_query_key_limit = context_len + q_block_local_idx * BLOCK_Q + 1
        unmasked_tile_end = tl.minimum(min_query_key_limit // TILE_SIZE, tile_end)
        unmasked_tile_end = tl.maximum(unmasked_tile_end, tile_start)

        for j in range(tile_start, unmasked_tile_end):
            seq_offset = j * TILE_SIZE + offs_t

            physical_block_idx = tl.load(
                block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
            ).to(tl.int64)
            v_offset = (
                physical_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_2
                + offs_vd[None, :] * stride_v_cache_3
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
            )
            k_offset = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + offs_d[:, None] * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )

            K_load = tl.load(
                key_cache_ptr + k_offset,
                mask=dim_mask[:, None],
                other=0.0,
                cache_modifier=KV_cache_modifier,
            )
            K = K_load.to(Q.dtype)

            V_load = tl.load(
                value_cache_ptr + v_offset,
                mask=v_dim_mask[None, :],
                other=0.0,
                cache_modifier=KV_cache_modifier,
            )
            V = V_load.to(Q.dtype)

            S = qk_scale * tl.dot(Q, K)

            if USE_SOFTCAP:
                S = apply_softcap(S, softcap) * RCP_LN2

            if USE_ALIBI_SLOPES:
                S += alibi_slope[:, None] * (seq_offset - context_len) * RCP_LN2

            if USE_QQ_BIAS:
                key_rel_pos = seq_offset - context_len
                is_query_key = key_rel_pos >= 0 and key_rel_pos < qq_bias_stride_0
                qq_bias = tl.load(
                    qq_bias_row_ptrs + key_rel_pos[None, :],
                    mask=query_mask_0[:, None] & is_query_key[None, :],
                    other=0.0,
                )
                S += qq_bias * RCP_LN2

            m_j = tl.maximum(M, tl.max(S, axis=1))
            m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
            P = tl.math.exp2(S - m_j[:, None])
            l_j = tl.sum(P, axis=1)
            alpha = tl.math.exp2(M - m_j)
            acc = acc * alpha[:, None]
            L = L * alpha + l_j
            M = m_j
            acc = tl.dot(P.to(V.dtype), V, acc=acc)

        masked_tile_start = unmasked_tile_end

    for j in range(masked_tile_start, tile_end):
        seq_offset = j * TILE_SIZE + offs_t
        # to reduce the masking effect when not needed
        if TILE_SIZE == BLOCK_SIZE:
            tile_mask = tl.full((1,), 1, dtype=tl.int1)
        else:
            tile_mask = seq_offset < max_seq_prefix_len

        k_mask = None
        v_mask = None
        other = None
        if SHUFFLED_KV_CACHE:
            physical_block_idx_shfl = tl.load(
                block_tables_ptr + block_table_offset + j
            ).to(tl.int64)
            k_offset = (
                physical_block_idx_shfl * stride_k_cache_0
                + kv_head_idx * stride_k_cache_1
                + offs_shfl
            )

            v_offset = (
                physical_block_idx_shfl * stride_v_cache_0
                + kv_head_idx * stride_v_cache_1
                + offs_shfl
            )
        else:
            physical_block_idx = tl.load(
                block_tables_ptr
                + block_table_offset
                + tl.minimum(seq_offset // BLOCK_SIZE, last_block_idx)
            ).to(tl.int64)

            v_offset = (
                physical_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_2
                + offs_vd[None, :] * stride_v_cache_3
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
            )
            v_mask = v_dim_mask[None, :] & tile_mask[:, None]

            k_offset = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + offs_d[:, None] * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )
            k_mask = dim_mask[:, None] & tile_mask[None, :]
            other = 0.0

        # K : (HEAD_SIZE, TILE_SIZE)
        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=k_mask,
            other=other,
            cache_modifier=KV_cache_modifier,
        )

        K = K_load.to(Q.dtype)
        if SHUFFLED_KV_CACHE:
            K = (
                K.reshape(
                    HEAD_SIZE_PADDED // K_WIDTH,
                    TILE_SIZE,
                    K_WIDTH,
                )
                .permute(1, 0, 2)
                .reshape(TILE_SIZE, HEAD_SIZE_PADDED)
                .trans(1, 0)
            )

        # V : (TILE_SIZE, HEAD_SIZE)
        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=v_mask,
            other=other,
            cache_modifier=KV_cache_modifier,
        )

        V = V_load.to(Q.dtype)
        if SHUFFLED_KV_CACHE:
            V = (
                V.reshape(
                    TILE_SIZE // K_WIDTH,
                    HEAD_SIZE_PADDED,
                    K_WIDTH,
                )
                .permute(0, 2, 1)
                .reshape(TILE_SIZE, HEAD_SIZE_PADDED)
            )

        # S : (BLOCK_M, TILE_SIZE)
        # qk_scale = scale * RCP_LN2 (log_2 e) so that we can use exp2 later
        S = qk_scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            # softcap here uses exp2 and consumes RCP_LN2 conversion.
            # multiply by RCP_LN2 again to be used in later exp2
            S = apply_softcap(S, softcap) * RCP_LN2
        seq_mask = seq_offset[None, :] < context_len + query_pos[:, None] + 1

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        if SLIDING_WINDOW > 0:
            S = tl.where(
                (context_len + query_pos[:, None] - seq_offset) < SLIDING_WINDOW,
                S,
                float("-inf"),
            )

        if USE_ALIBI_SLOPES:
            # prescale w. RCP_LN2 for later exp2
            S += alibi_slope[:, None] * (seq_offset - context_len) * RCP_LN2

        if USE_QQ_BIAS:
            # compute key positions relative to query section
            key_rel_pos = seq_offset - context_len  # shape: [BLOCK_SIZE]
            # load bias only for keys that correspond to queries
            is_query_key = key_rel_pos >= 0 and key_rel_pos < qq_bias_stride_0
            qq_bias = tl.load(
                qq_bias_row_ptrs + key_rel_pos[None, :],
                # avoid OOB for context keys and for padded query rows
                mask=query_mask_0[:, None] & is_query_key[None, :],
                other=0.0,
            )
            # prescale w. RCP_LN2 for later exp2
            S += qq_bias * RCP_LN2

        # compute running maximum
        # m_j : (BLOCK_M,)
        m_j = tl.maximum(M, tl.max(S, axis=1))

        # For sliding window there's a chance the max is -inf due to masking of
        # the entire row. In this case we need to set m_j 0 to avoid NaN
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)

        # P : (BLOCK_M, TILE_SIZE)
        P = tl.math.exp2(S - m_j[:, None])

        # l_j : (BLOCK_M,)
        l_j = tl.sum(P, axis=1)

        # alpha : (BLOCK_M, )
        alpha = tl.math.exp2(M - m_j)

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc = acc * alpha[:, None]

        # update constants
        L = L * alpha + l_j
        M = m_j

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc = tl.dot(P.to(V.dtype), V, acc=acc)

    # epilogue
    # This helps the compiler do Newton Raphson on l_i vs on acc which is much larger.
    if v_descale is not None:
        one_over_L = v_descale / L[:, None]
    else:
        one_over_L = 1.0 / L[:, None]
    acc = acc * one_over_L
    if out_scale_ptr is not None:
        acc = acc / tl.load(out_scale_ptr)

    if output_ptr.type.element_ty.is_fp8():
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    output_offset = (
        query_offset_0[:, None] * output_stride_0
        + query_offset_1[:, None] * output_stride_1
        + offs_vd[None, :]
    )

    tl.store(
        output_ptr + output_offset,
        acc,
        mask=v_dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
    )


kernel_unified_attention_3d_repr = make_kernel_repr(
    "kernel_unified_attention_3d",
    [
        "num_query_heads",
        "num_queries_per_kv",
        "BLOCK_SIZE",
        "TILE_SIZE",
        "HEAD_SIZE",
        "V_HEAD_SIZE",
        "NUM_SEGMENTS_PER_SEQ",
        "num_warps",
        "waves_per_eu",
        "num_stages",
        "ALL_DECODE",
        "SHUFFLED_KV_CACHE",
        "IS_Q_FP8",
        "IS_KV_FP8",
    ],
)


@triton.jit(repr=kernel_unified_attention_3d_repr)
def kernel_unified_attention_3d(
    segm_output_ptr,
    # [num_tokens, num_query_heads, num_segments, head_size]
    segm_max_ptr,  # [num_tokens, num_query_heads, num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, num_segments]
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    sink_ptr,  # [num_query_heads]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    alibi_slopes_ptr,  # [num_query_heads]
    qq_bias_ptr,  # [num_query_tokens, num_query_tokens]
    scale,  # float32
    q_descale_ptr,  # float32
    k_descale_ptr,  # float32
    v_descale_ptr,  # float32
    out_scale_ptr,  # float32
    softcap,  # float32
    num_query_heads: tl.constexpr,  # int
    num_queries_per_kv: tl.constexpr,  # int
    block_table_stride: tl.int64,  # int
    query_stride_0: tl.int64,  # int
    query_stride_1: tl.int64,  # int, should be equal to head_size
    qq_bias_stride_0: tl.int64,  # int
    BLOCK_SIZE: tl.constexpr,  # int
    TILE_SIZE: tl.constexpr,  # int, must be power of 2
    HEAD_SIZE: tl.constexpr,  # int
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    V_HEAD_SIZE: tl.constexpr,  # int, value head size (may differ from HEAD_SIZE)
    V_HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    USE_ALIBI_SLOPES: tl.constexpr,  # bool
    USE_QQ_BIAS: tl.constexpr,  # bool
    USE_SOFTCAP: tl.constexpr,  # bool
    USE_SINKS: tl.constexpr,  # bool
    SLIDING_WINDOW: tl.constexpr,  # int
    stride_k_cache_0: tl.int64,  # int
    stride_k_cache_1: tl.int64,  # int
    stride_k_cache_2: tl.int64,  # int
    stride_k_cache_3: tl.constexpr,  # int
    stride_v_cache_0: tl.int64,  # int
    stride_v_cache_1: tl.int64,  # int
    stride_v_cache_2: tl.int64,  # int
    stride_v_cache_3: tl.constexpr,  # int
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,  # int
    num_warps: tl.constexpr,  # int
    waves_per_eu: tl.constexpr,  # int
    num_stages: tl.constexpr,  # int
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,  # int
    ALL_DECODE: tl.constexpr = False,  # bool
    SHUFFLED_KV_CACHE: tl.constexpr = False,  # bool
    K_WIDTH: tl.constexpr = 0,  # int
    IS_Q_FP8: tl.constexpr = False,  # bool
    IS_KV_FP8: tl.constexpr = False,  # bool
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)

    # needed to use exp2 (exp2 -> exp conversion)
    RCP_LN2 = 1.4426950408889634
    qk_scale = scale * RCP_LN2

    if ALL_DECODE:
        seq_idx = q_block_global_idx
        q_block_local_idx: tl.int32 = 0
        cur_batch_query_len: tl.int32 = 1
        cur_batch_in_all_start_index: tl.int32 = q_block_global_idx
    else:
        seq_idx = find_seq_idx(
            query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
        )

        q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx

        q_block_local_idx = q_block_global_idx - q_block_start_idx

        cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
        cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1)

        cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

        if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
            return

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # number of segments for this particular sequence
    num_segments = NUM_SEGMENTS_PER_SEQ
    if SLIDING_WINDOW > 0:
        tile_lo, window_tiles = split_window_tiles(
            seq_len, cur_batch_query_len, TILE_SIZE, SLIDING_WINDOW
        )
        tiles_per_segment = cdiv_fn(window_tiles, num_segments)
        segm_tile_start = tile_lo + segm_idx * tiles_per_segment
    else:
        tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)
        segm_tile_start = segm_idx * tiles_per_segment

    if segm_tile_start * TILE_SIZE >= seq_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_vd = tl.arange(0, V_HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)

    offs_shfl = None
    if SHUFFLED_KV_CACHE:
        offs_shfl = tl.arange(0, TILE_SIZE * HEAD_SIZE_PADDED)

    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    if HEAD_SIZE_PADDED != HEAD_SIZE:
        dim_mask = offs_d < HEAD_SIZE
    else:
        dim_mask = tl.full((1,), 1, dtype=tl.int1)
    if V_HEAD_SIZE_PADDED != V_HEAD_SIZE:
        v_dim_mask = offs_vd < V_HEAD_SIZE
    else:
        v_dim_mask = tl.full((1,), 1, dtype=tl.int1)
    # Rows past BLOCK_Q tokens belong to the next q block, which stores them.
    query_mask_0 = (query_pos < cur_batch_query_len) & (
        offs_m // num_queries_per_kv < BLOCK_Q
    )
    query_mask_1 = query_offset_1 < num_query_heads

    # Q : (BLOCK_M, HEAD_SIZE_PADDED)
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        other=0.0,
    )

    block_table_offset = seq_idx * block_table_stride

    if USE_SINKS:
        if segm_idx == 0:
            # Prescale with RCP_LN2, needed for exp2
            M = (
                tl.load(
                    sink_ptr + query_offset_1,
                    mask=query_mask_1,
                    other=float("-inf"),
                ).to(dtype=tl.float32)
                * RCP_LN2
            )
        else:
            M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    else:
        M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)

    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, V_HEAD_SIZE_PADDED], dtype=tl.float32)

    # context length for this particular sequences
    context_len = seq_len - cur_batch_query_len

    # alibi slope for this head
    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0
        )

    # query-query attention bias
    if USE_QQ_BIAS:
        qq_bias_row_ptrs = (
            qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0
        )  # shape: [BLOCK_M]

    # compute the length of the longest sequence prefix spanned by any
    # query token in the current q_block (q_block_local_idx)
    max_seq_prefix_len = (
        context_len
        + q_block_local_idx * BLOCK_Q
        + (BLOCK_M - 1) // num_queries_per_kv
        + 1
    )

    # adjust for potential padding in the last q_block by considering the
    # actual sequence length
    max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
    # The last tile can run past the sequence; keep its block-table reads inside the table.
    last_block_idx = tl.maximum(max_seq_prefix_len - 1, 0) // BLOCK_SIZE

    # calculate the number of tiles that need to be processed to
    # cover the longest sequence prefix (due to causal masking, tiles beyond
    # this prefix can be skipped)
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)

    KV_cache_modifier: tl.constexpr = ".cg" if ALL_DECODE else ""
    if q_descale_ptr is not None:
        q_descale = tl.load(q_descale_ptr)
        qk_scale = qk_scale * q_descale
    else:
        q_descale = None

    if k_descale_ptr is not None:
        k_scale = tl.load(k_descale_ptr)
        qk_scale = qk_scale * k_scale
    else:
        k_scale = None

    out_factor: tl.float32 = 1.0
    if v_descale_ptr is not None:
        out_factor = tl.load(v_descale_ptr)

    if out_scale_ptr is not None:
        out_factor = out_factor / tl.load(out_scale_ptr)

    # iterate through tiles within current segment
    for j in range(
        segm_tile_start,
        min(segm_tile_start + tiles_per_segment, num_tiles),
    ):
        seq_offset = j * TILE_SIZE + offs_t
        if TILE_SIZE == BLOCK_SIZE:
            tile_mask = tl.full((1,), 1, dtype=tl.int1)
        else:
            tile_mask = seq_offset < max_seq_prefix_len

        k_mask = None
        v_mask = None
        other = None
        if SHUFFLED_KV_CACHE:
            physical_block_idx_shfl = tl.load(
                block_tables_ptr + block_table_offset + j
            ).to(tl.int64)
            k_offset = (
                physical_block_idx_shfl * stride_k_cache_0
                + kv_head_idx * stride_k_cache_1
                + offs_shfl
            )

            v_offset = (
                physical_block_idx_shfl * stride_v_cache_0
                + kv_head_idx * stride_v_cache_1
                + offs_shfl
            )
        else:
            physical_block_idx = tl.load(
                block_tables_ptr
                + block_table_offset
                + tl.minimum(seq_offset // BLOCK_SIZE, last_block_idx)
            ).to(tl.int64)

            v_offset = (
                physical_block_idx[:, None] * stride_v_cache_0
                + kv_head_idx * stride_v_cache_2
                + offs_vd[None, :] * stride_v_cache_3
                + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
            )
            v_mask = v_dim_mask[None, :] & tile_mask[:, None]

            k_offset = (
                physical_block_idx[None, :] * stride_k_cache_0
                + kv_head_idx * stride_k_cache_2
                + offs_d[:, None] * stride_k_cache_3
                + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
            )
            k_mask = dim_mask[:, None] & tile_mask[None, :]
            other = 0.0

        # K : (HEAD_SIZE, TILE_SIZE)
        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=k_mask,
            other=other,
            cache_modifier=KV_cache_modifier,
        )

        K = K_load.to(Q.dtype)
        if SHUFFLED_KV_CACHE:
            K = (
                K.reshape(
                    HEAD_SIZE_PADDED // K_WIDTH,
                    TILE_SIZE,
                    K_WIDTH,
                )
                .permute(1, 0, 2)
                .reshape(TILE_SIZE, HEAD_SIZE_PADDED)
                .trans(1, 0)
            )

        # V : (TILE_SIZE, HEAD_SIZE)
        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=v_mask,
            other=other,
            cache_modifier=KV_cache_modifier,
        )

        V = V_load.to(Q.dtype)
        if SHUFFLED_KV_CACHE:
            V = (
                V.reshape(
                    TILE_SIZE // K_WIDTH,
                    HEAD_SIZE_PADDED,
                    K_WIDTH,
                )
                .permute(0, 2, 1)
                .reshape(TILE_SIZE, HEAD_SIZE_PADDED)
            )

        seq_mask = seq_offset[None, :] < context_len + query_pos[:, None] + 1

        # S : (BLOCK_M, TILE_SIZE)
        # qk_scale = scale * RCP_LN2 (log_2 e) so that we can use exp2 later
        S = qk_scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            # softcap here uses exp2 and consumes RCP_LN2 conversion.
            # multiply by RCP_LN2 again to be used in later exp2
            S = apply_softcap(S, softcap) * RCP_LN2

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        if SLIDING_WINDOW > 0:
            S = tl.where(
                (context_len + query_pos[:, None] - seq_offset) < SLIDING_WINDOW,
                S,
                float("-inf"),
            )

        if USE_ALIBI_SLOPES:
            # prescale w. RCP_LN2 for later exp2
            S += alibi_slope[:, None] * (seq_offset - context_len) * RCP_LN2

        if USE_QQ_BIAS:
            # compute key positions relative to query section
            key_rel_pos = seq_offset - context_len  # shape: [BLOCK_SIZE]
            # load bias only for keys that correspond to queries
            is_query_key = key_rel_pos >= 0 and key_rel_pos < qq_bias_stride_0
            qq_bias = tl.load(
                qq_bias_row_ptrs + key_rel_pos[None, :],
                # avoid OOB for context keys and for padded query rows
                mask=query_mask_0[:, None] & is_query_key[None, :],
                other=0.0,
            )
            # prescale w. RCP_LN2 for later exp2
            S += qq_bias * RCP_LN2

        # compute running maximum
        # m_j : (BLOCK_M,)
        m_j = tl.maximum(M, tl.max(S, axis=1))

        # For sliding window there's a chance the max is -inf due to masking of
        # the entire row. In this case we need to set m_j 0 to avoid NaN
        m_j = tl.where(m_j > float("-inf"), m_j, 0.0)

        # P : (BLOCK_M, TILE_SIZE,)
        P = tl.math.exp2(S - m_j[:, None])

        # l_j : (BLOCK_M,)
        l_j = tl.sum(P, axis=1)

        # alpha : (BLOCK_M, )
        alpha = tl.math.exp2(M - m_j)

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc = acc * alpha[:, None]

        # update constants
        L = L * alpha + l_j
        M = m_j

        # acc : (BLOCK_M, HEAD_SIZE_PADDED)
        acc = tl.dot(P.to(V.dtype), V, acc=acc)

    acc = acc * out_factor
    if NUM_SEGMENTS_PER_SEQ == 1:
        one_over_L = 1.0 / L[:, None]
        acc = acc * one_over_L

    segm_output_offset = (
        query_offset_0[:, None].to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
        + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
        + segm_idx * V_HEAD_SIZE_PADDED
        + offs_vd[None, :]
    )
    tl.store(
        segm_output_ptr + segm_output_offset,
        acc,
        mask=v_dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
    )
    if NUM_SEGMENTS_PER_SEQ > 1:
        segm_offset = (
            query_offset_0.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
            + query_offset_1 * NUM_SEGMENTS_PER_SEQ
            + segm_idx
        )
        tl.store(segm_max_ptr + segm_offset, M, mask=query_mask_0 & query_mask_1)
        tl.store(segm_expsum_ptr + segm_offset, L, mask=query_mask_0 & query_mask_1)


_reduce_segments_repr = make_kernel_repr(
    "reduce_segments",
    [
        "num_query_heads",
        "TILE_SIZE",
        "HEAD_SIZE",
        "V_HEAD_SIZE",
        "NUM_SEGMENTS_PER_SEQ",
        "SEGMENT_BLOCK",
        "BLOCK_D",
    ],
)


@triton.jit(repr=_reduce_segments_repr)
def reduce_segments(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    segm_output_ptr,
    # [num_tokens, num_query_heads, max_num_segments, head_size]
    segm_max_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    seq_lens_ptr,  # [num_seqs]
    num_seqs,  # int
    num_query_heads: tl.constexpr,  # int
    out_scale_ptr,  # float32
    segm_tiles_ptr,  # [1] int32 tiles a KV segment covers (split rebalance), or None
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    block_table_stride: tl.int64,  # int
    TILE_SIZE: tl.constexpr,  # int
    HEAD_SIZE: tl.constexpr,  # int, must be power of 2
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    V_HEAD_SIZE: tl.constexpr,  # int, value head size (may differ from HEAD_SIZE)
    V_HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,  # int
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
    SEGMENT_BLOCK: tl.constexpr = 0,  # segments per merge step, 0 = all at once
    BLOCK_D: tl.constexpr = 0,  # head-dim slice per program (grid axis 2), 0 = all
    SLIDING_WINDOW: tl.constexpr = 0,  # int, the producer's; carves its window
    # Epilogue (Qwen3-Next / Qwen3.5 attention output gate): out * sigmoid(gate),
    # gate [num_tokens, num_query_heads * V_HEAD_SIZE], rounded as the unfused ops.
    # (None without the gate: a constexpr, so the ungated kernel keeps its arguments)
    gate_ptr=None,
    gate_stride_0=None,
    # Output row r is query token rows[r] (only those rows are reduced), or None.
    rows_ptr=None,
):
    out_row_idx = tl.program_id(0)
    if rows_ptr is not None:
        query_token_idx = tl.load(rows_ptr + out_row_idx).to(tl.int32)
    else:
        query_token_idx = out_row_idx
    query_head_idx = tl.program_id(1)

    out_scale = None
    if out_scale_ptr is not None:
        out_scale = 1 / tl.load(out_scale_ptr)

    seq_idx = find_seq_idx(
        query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
    )

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # number of segments for this particular sequence
    num_segments = NUM_SEGMENTS_PER_SEQ
    if segm_tiles_ptr is not None:
        # gfx1250 split rebalance: every segment covers the same number of tiles
        tiles_per_segment = tl.load(segm_tiles_ptr)
        # create masks for subsequent loads
        act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    elif SLIDING_WINDOW > 0:
        query_len = tl.load(query_start_len_ptr + seq_idx + 1) - tl.load(
            query_start_len_ptr + seq_idx
        )
        _, window_tiles = split_window_tiles(
            seq_len, query_len, TILE_SIZE, SLIDING_WINDOW
        )
        tiles_per_segment = cdiv_fn(window_tiles, num_segments)
        # create masks for subsequent loads
        act_num_segments = cdiv_fn(window_tiles, tiles_per_segment)
    else:
        tiles_per_segment = cdiv_fn(seq_len, num_segments * TILE_SIZE)
        # create masks for subsequent loads
        act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    single_tile: tl.constexpr = (
        SEGMENT_BLOCK == 0 or SEGMENT_BLOCK >= NUM_SEGMENTS_PER_SEQ
    )
    if single_tile:
        segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
            [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
        )

    # BLOCK_D splits the head dim across grid axis 2, so a small batch still
    # launches enough programs to keep the reduce bandwidth- not latency-bound.
    if BLOCK_D == 0:
        D_TILE: tl.constexpr = V_HEAD_SIZE_PADDED
        offs_vd = tl.arange(0, V_HEAD_SIZE_PADDED)
    else:
        D_TILE: tl.constexpr = BLOCK_D
        offs_vd = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    if V_HEAD_SIZE_PADDED != V_HEAD_SIZE:
        v_dim_mask = offs_vd < V_HEAD_SIZE
    else:
        v_dim_mask = tl.full((1,), 1, dtype=tl.int1)

    if gate_ptr is not None:
        # issued before the segment loads, so its latency hides under them
        gate = tl.load(
            gate_ptr
            + query_token_idx.to(tl.int64) * gate_stride_0
            + query_head_idx * V_HEAD_SIZE
            + offs_vd,
            mask=v_dim_mask,
            other=0.0,
        )

    if single_tile:
        # load segment maxima
        segm_offset = (
            query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
            + query_head_idx * NUM_SEGMENTS_PER_SEQ
            + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
        )
        segm_max = tl.load(
            segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf")
        )
        overall_max = tl.max(segm_max)

        # load and rescale segment exp sums
        segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
        segm_expsum = segm_expsum * tl.math.exp2(segm_max - overall_max)
        overall_expsum = tl.sum(segm_expsum)

        # load, rescale, and add segment attention outputs
        segm_output_offset = (
            query_token_idx.to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
            + query_head_idx * (NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
            + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * V_HEAD_SIZE_PADDED
            + offs_vd[None, :]
        )
        segm_output = tl.load(
            segm_output_ptr + segm_output_offset,
            mask=segm_mask[:, None] & v_dim_mask[None, :],
            other=0.0,
        )
        segm_output *= tl.math.exp2(segm_max - overall_max)[:, None]
        acc_sum = tl.sum(segm_output, axis=0)
    else:
        segm_base = (
            query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
            + query_head_idx * NUM_SEGMENTS_PER_SEQ
        )
        segm_output_base = query_token_idx.to(tl.int64) * (
            num_query_heads * NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED
        ) + query_head_idx * (NUM_SEGMENTS_PER_SEQ * V_HEAD_SIZE_PADDED)
        # Pass 1: the global max and exp-sum from the [S] statistics. Pass 2 then
        # weights each output tile by a fixed factor, so its loads carry no
        # loop-carried rescale and can be issued back to back.
        offs_all = tl.arange(0, NUM_SEGMENTS_PER_SEQ)
        all_mask = offs_all < act_num_segments
        segm_max_all = tl.load(
            segm_max_ptr + segm_base + offs_all, mask=all_mask, other=float("-inf")
        )
        overall_max = tl.max(segm_max_all)
        segm_expsum_all = tl.load(
            segm_expsum_ptr + segm_base + offs_all, mask=all_mask, other=0.0
        )
        overall_expsum = tl.sum(
            segm_expsum_all * tl.math.exp2(segm_max_all - overall_max)
        )

        offs_s = tl.arange(0, SEGMENT_BLOCK)
        acc_sum = tl.zeros([D_TILE], dtype=tl.float32)
        for s0 in range(0, act_num_segments, SEGMENT_BLOCK):
            segs = s0 + offs_s
            segm_mask = segs < act_num_segments
            weight = tl.math.exp2(
                tl.load(
                    segm_max_ptr + segm_base + segs,
                    mask=segm_mask,
                    other=float("-inf"),
                )
                - overall_max
            )
            segm_output = tl.load(
                segm_output_ptr
                + segm_output_base
                + segs[:, None] * V_HEAD_SIZE_PADDED
                + offs_vd[None, :],
                mask=segm_mask[:, None] & v_dim_mask[None, :],
                other=0.0,
            )
            acc_sum += tl.sum(segm_output * weight[:, None], axis=0)
    # safely divide by overall_expsum, returning 0.0 if overall_expsum is 0
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    if out_scale_ptr is not None:
        acc = acc * out_scale

    if output_ptr.type.element_ty.is_fp8():
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    result = acc.to(output_ptr.type.element_ty)
    if gate_ptr is not None:
        gate = tl.sigmoid(gate.to(tl.float32)).to(gate.dtype).to(tl.float32)
        result = (result.to(tl.float32) * gate).to(output_ptr.type.element_ty)

    # write result
    output_offset = (
        out_row_idx * output_stride_0 + query_head_idx * output_stride_1 + offs_vd
    )
    tl.store(
        output_ptr + output_offset,
        result,
        mask=v_dim_mask,
    )


@triton.jit
def attention_output_gate_rows(
    out_ptr,  # [num_rows, width]
    x_ptr,  # [num_tokens, width] (row stride x_stride_0)
    gate_ptr,  # [num_tokens, width] (row stride gate_stride_0), or None
    rows_ptr,  # [num_rows] (out row r is token rows[r]), or None
    x_stride_0: tl.int64,
    gate_stride_0: tl.int64,
    out_stride_0: tl.int64,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The epilogue of reduce_segments for attention that ends without it (2d, or 3d
    with one segment): out[r] = x[rows[r]] * sigmoid(gate[rows[r]])."""
    out_row = tl.program_id(0)
    token = out_row.to(tl.int64)
    if rows_ptr is not None:
        token = tl.load(rows_ptr + out_row).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(x_ptr + token * x_stride_0 + cols, mask=mask)
    if gate_ptr is not None:
        gate = tl.load(gate_ptr + token * gate_stride_0 + cols, mask=mask)
        gate = tl.sigmoid(gate.to(tl.float32)).to(gate.dtype).to(tl.float32)
        x = (x.to(tl.float32) * gate).to(out_ptr.type.element_ty)
    tl.store(out_ptr + out_row.to(tl.int64) * out_stride_0 + cols, x, mask=mask)


@triton.jit
def _floor_div_pos(a, b: tl.constexpr):
    """`a // b` rounded toward minus infinity (torch's integer `//`) for b > 0.

    Triton's integer division truncates like C, which differs only for a < 0."""
    q = a // b
    return q - ((q * b != a) & (a < 0)).to(q.dtype)


@triton.jit
def unified_attention_3d_split_rebalance_kernel(
    seqused_k_ptr,  # [num_seqs]
    segm_tiles_ptr,  # [1] int32, out
    num_seqs,
    stride_seqused_k,
    num_kv_heads,
    TILE_SIZE: tl.constexpr,
    PROGRAMS: tl.constexpr,
    MIN_TILES: tl.constexpr,
    MAX_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """The gfx1250 split rebalance's tiles per segment, in one program.

    The same integer arithmetic as the torch expression it replaces, so the
    result is bitwise the same for every input:
      clamp(floor((sum_i floor((seqused_k[i] + TILE_SIZE - 1) / TILE_SIZE)
                   * num_kv_heads + PROGRAMS - 1) / PROGRAMS),
            MIN_TILES, MAX_TILES) as int32.
    The per-sequence tile count is in seqused_k's own dtype; the sum, the head
    product and the division by PROGRAMS are int64, as torch's integer `sum`
    promotes.
    """
    acc = tl.zeros([BLOCK], dtype=tl.int64)
    for start in range(0, num_seqs, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        s = tl.load(
            seqused_k_ptr + offs * stride_seqused_k, mask=offs < num_seqs, other=0
        )
        acc += _floor_div_pos(s + (TILE_SIZE - 1), TILE_SIZE).to(tl.int64)
    want = tl.sum(acc, axis=0) * num_kv_heads
    want = _floor_div_pos(want + (PROGRAMS - 1), PROGRAMS)
    want = tl.minimum(tl.maximum(want, MIN_TILES), MAX_TILES)
    tl.store(segm_tiles_ptr, want.to(tl.int32))


_merge_kv_ring_splits_repr = make_kernel_repr(
    "merge_kv_ring_splits", ["NUM_SPLITS", "SB", "H", "HB", "D"]
)


@triton.jit(repr=_merge_kv_ring_splits_repr)
def merge_kv_ring_splits(
    partial_acc_ptr,  # [num_tokens, H, NUM_SPLITS, D] fp32: each split's normalized output acc / L
    partial_m_ptr,  # [num_tokens, H, NUM_SPLITS] fp32 raw row max
    partial_l_ptr,  # [num_tokens, H, NUM_SPLITS] fp32 exp sum
    output_ptr,
    output_stride_0,
    output_stride_1,
    QK_SCALE,  # softmax scale * log2(e)
    NUM_SPLITS: tl.constexpr,
    SB: tl.constexpr,  # splits per loop step (power of 2)
    H: tl.constexpr,
    HB: tl.constexpr,  # heads per program (power of 2, divides H)
    D: tl.constexpr,
):
    """Merge the gfx1250 2D loop variant 3 split-KV partials of one query token and HB heads (grid: tokens x H / HB).

    Up to 8 splits: one unrolled step with per-split loads. More: [HB, SB, D] tiles, SB splits at a time, with a running
    max / sum (any NUM_SPLITS). Every split writes its M / L, and
    split 0 writes the neutral M = -inf, L = 0 for the empty splits, so an empty split gets weight 0 and its stale
    acc is selected away, not multiplied."""
    tok = tl.program_id(0)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    d = tl.arange(0, D)
    row = tok * (H * NUM_SPLITS) + h * NUM_SPLITS
    if NUM_SPLITS <= 8:
        # few splits: per-split [HB, D] loads, unrolled
        s = tl.arange(0, SB)
        ml = row[:, None] + s[None, :]
        smask = (s < NUM_SPLITS)[None, :]
        m_s = tl.load(partial_m_ptr + ml, mask=smask, other=float("-inf"))
        l_s = tl.load(partial_l_ptr + ml, mask=smask, other=0.0)
        mmax = tl.max(m_s, axis=1)
        w = tl.exp2((m_s - mmax[:, None]) * QK_SCALE)
        wl = w * l_s
        o = tl.zeros([HB, D], dtype=tl.float32)
        for si in tl.static_range(NUM_SPLITS):
            a = tl.load(partial_acc_ptr + (row + si)[:, None] * D + d[None, :])
            sel = s[None, :] == si
            ws = tl.sum(tl.where(sel, w, 0.0), axis=1)[:, None]
            cs = tl.sum(tl.where(sel, wl, 0.0), axis=1)[:, None]
            o += tl.where(ws > 0.0, a.to(tl.float32) * cs, 0.0)
        o = o / tl.sum(wl, axis=1)[:, None]
    else:
        m_run = tl.full([HB], float("-inf"), dtype=tl.float32)
        l_run = tl.zeros([HB], dtype=tl.float32)
        o = tl.zeros([HB, D], dtype=tl.float32)
        for s0 in range(0, NUM_SPLITS, SB):
            s = s0 + tl.arange(0, SB)
            smask = (s < NUM_SPLITS)[None, :]
            ml = row[:, None] + s[None, :]
            m_s = tl.load(partial_m_ptr + ml, mask=smask, other=float("-inf"))
            l_s = tl.load(partial_l_ptr + ml, mask=smask, other=0.0)
            a = tl.load(
                partial_acc_ptr + ml[:, :, None] * D + d[None, None, :],
                mask=smask[:, :, None],
                other=0.0,
            ).to(tl.float32)
            m_new = tl.maximum(m_run, tl.max(m_s, axis=1))
            m_ref = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.exp2((m_run - m_ref) * QK_SCALE)
            wl = tl.exp2((m_s - m_ref[:, None]) * QK_SCALE) * l_s
            live = wl > 0.0
            l_run = l_run * alpha + tl.sum(tl.where(live, wl, 0.0), axis=1)
            o = o * alpha[:, None] + tl.sum(
                tl.where(live[:, :, None], a * wl[:, :, None], 0.0), axis=1
            )
            m_run = m_new
        o = o / l_run[:, None]
    tl.store(
        output_ptr + tok * output_stride_0 + h[:, None] * output_stride_1 + d[None, :],
        o.to(output_ptr.dtype.element_ty),
    )


_merge_kv_ring_splits_full_repr = make_kernel_repr(
    "merge_kv_ring_splits_full", ["NUM_SPLITS", "H", "HB", "D"]
)


@triton.jit(repr=_merge_kv_ring_splits_full_repr)
def merge_kv_ring_splits_full(
    partial_acc_ptr,  # [num_tokens, H, NUM_SPLITS, D] fp32: each split's normalized output acc / L
    partial_m_ptr,  # [num_tokens, H, NUM_SPLITS] fp32 raw row max
    partial_l_ptr,  # [num_tokens, H, NUM_SPLITS] fp32 exp sum
    output_ptr,
    output_stride_0,
    output_stride_1,
    QK_SCALE,  # softmax scale * log2(e)
    NUM_SPLITS: tl.constexpr,  # <= 8 (unrolled)
    H: tl.constexpr,
    HB: tl.constexpr,  # heads per program (power of 2, divides H)
    D: tl.constexpr,
):
    """Merge for loop variant 3 splits, at most 8 (grid: tokens x H / HB). Same math as
    merge_kv_ring_splits' unrolled step, with per-split [HB] row weights: every thread computes its own rows'
    weights (no cross-lane max / sum), and one reciprocal per row replaces the per-element divide. Empty splits
    (neutral M = -inf, L = 0, acc not written) get weight 0 and their acc is selected away.
    """
    tok = tl.program_id(0)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    d = tl.arange(0, D)
    row = tok * (H * NUM_SPLITS) + h * NUM_SPLITS
    mmax = tl.load(partial_m_ptr + row)
    for si in tl.static_range(1, NUM_SPLITS):
        mmax = tl.maximum(mmax, tl.load(partial_m_ptr + row + si))
    l_sum = tl.zeros([HB], dtype=tl.float32)
    o = tl.zeros([HB, D], dtype=tl.float32)
    for si in tl.static_range(NUM_SPLITS):
        a = tl.load(partial_acc_ptr + (row + si)[:, None] * D + d[None, :])
        w = tl.exp2((tl.load(partial_m_ptr + row + si) - mmax) * QK_SCALE)
        wl = w * tl.load(partial_l_ptr + row + si)
        l_sum += wl
        o += tl.where(w[:, None] > 0.0, a.to(tl.float32) * wl[:, None], 0.0)
    o = o * (1.0 / l_sum)[:, None]
    tl.store(
        output_ptr + tok * output_stride_0 + h[:, None] * output_stride_1 + d[None, :],
        o.to(output_ptr.dtype.element_ty),
    )


_merge_kv_ring_splits_seqlen_repr = make_kernel_repr(
    "merge_kv_ring_splits_seqlen", ["NUM_SPLITS", "SB", "SB0", "H", "HB", "D"]
)


@triton.jit(repr=_merge_kv_ring_splits_seqlen_repr)
def merge_kv_ring_splits_seqlen(
    partial_acc_ptr,  # [num_tokens, H, NUM_SPLITS, D] fp32: each split's normalized output acc / L
    partial_m_ptr,  # [num_tokens, H, NUM_SPLITS] fp32 raw row max
    partial_l_ptr,  # [num_tokens, H, NUM_SPLITS] fp32 exp sum
    output_ptr,
    output_stride_0,
    output_stride_1,
    query_start_len_ptr,  # [num_seqs + 1]
    seq_lens_ptr,  # [num_seqs]
    num_seqs,
    QK_SCALE,  # softmax scale * log2(e)
    NUM_SPLITS: tl.constexpr,
    SB: tl.constexpr,  # splits per loop step (power of 2)
    SB0: tl.constexpr,  # splits loaded before S_eff is known (power of 2, <= SB)
    H: tl.constexpr,
    HB: tl.constexpr,  # heads per program (power of 2, divides H)
    D: tl.constexpr,
    SEQS_PADDED: tl.constexpr,  # power of 2 >= num_seqs
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_QUERIES_PER_KV: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """Merge the gfx1250 Gluon 2D loop variant 3 split-KV partials (full attention) of one query token and HB heads
    (grid: tokens x H / HB) when the kernel ran with SPLIT_NEUTRAL_ML=False. The grid's NUM_SPLITS follows the host's
    max_seqlen_k, but a row's live split count S_eff = min(NUM_SPLITS, max(tiles // 3, 1)) follows its sequence's real
    length; it is recomputed here from seq_lens with the kernel's carving (AttentionProgram.initialize), and only
    splits < S_eff are read (the other slots hold stale data)."""
    tok = tl.program_id(0)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    d = tl.arange(0, D)
    row = tok * (H * NUM_SPLITS) + h * NUM_SPLITS
    # the first SB0 splits are loaded before S_eff is known (it needs a dependent chain of loads); slots >= S_eff are
    # selected away (never multiplied: they may hold NaN)
    s = tl.arange(0, SB0)
    ml = row[:, None] + s[None, :]
    in_grid = (s < NUM_SPLITS)[None, :]
    m_s = tl.load(partial_m_ptr + ml, mask=in_grid, other=float("-inf"))
    l_s = tl.load(partial_l_ptr + ml, mask=in_grid, other=0.0)
    a = tl.load(
        partial_acc_ptr + ml[:, :, None] * D + d[None, None, :],
        mask=in_grid[:, :, None],
        other=0.0,
    )

    i = tl.arange(0, SEQS_PADDED)
    ends = tl.load(query_start_len_ptr + 1 + i, mask=i < num_seqs, other=2147483647)
    seq = tl.sum((ends <= tok).to(tl.int32), axis=0)
    q_start = tl.load(query_start_len_ptr + seq)
    q_len = tl.load(query_start_len_ptr + seq + 1) - q_start
    seq_len = tl.load(seq_lens_ptr + seq).to(tl.int32)
    context_len = seq_len - q_len
    q_block = (tok - q_start) // BLOCK_Q
    if CAUSAL:
        prefix = tl.maximum(
            1,
            tl.minimum(
                context_len
                + q_block * BLOCK_Q
                + (BLOCK_M - 1) // NUM_QUERIES_PER_KV
                + 1,
                seq_len,
            ),
        )
    else:
        prefix = seq_len
    num_tiles = (prefix + TILE_SIZE - 1) // TILE_SIZE
    s_eff = tl.maximum(tl.minimum(num_tiles // 3, NUM_SPLITS), 1)

    live = (s < s_eff)[None, :]
    m_s = tl.where(live, m_s, float("-inf"))
    m_run = tl.max(
        m_s, axis=1
    )  # split 0 is always live and every row has a key: finite
    wl = tl.where(live, tl.exp2((m_s - m_run[:, None]) * QK_SCALE) * l_s, 0.0)
    l_run = tl.sum(wl, axis=1)
    o = tl.sum(tl.where(live[:, :, None], a, 0.0) * wl[:, :, None], axis=1)
    if NUM_SPLITS > SB0:
        for s0 in range(SB0, s_eff, SB):
            sk = s0 + tl.arange(0, SB)
            live_k = (sk < s_eff)[None, :]
            ml_k = row[:, None] + sk[None, :]
            m_k = tl.load(partial_m_ptr + ml_k, mask=live_k, other=float("-inf"))
            l_k = tl.load(partial_l_ptr + ml_k, mask=live_k, other=0.0)
            a_k = tl.load(
                partial_acc_ptr + ml_k[:, :, None] * D + d[None, None, :],
                mask=live_k[:, :, None],
                other=0.0,
            )
            m_new = tl.maximum(m_run, tl.max(m_k, axis=1))
            alpha = tl.exp2((m_run - m_new) * QK_SCALE)
            wl_k = tl.where(
                live_k, tl.exp2((m_k - m_new[:, None]) * QK_SCALE) * l_k, 0.0
            )
            l_run = l_run * alpha + tl.sum(wl_k, axis=1)
            o = o * alpha[:, None] + tl.sum(a_k * wl_k[:, :, None], axis=1)
            m_run = m_new
    o = o / l_run[:, None]
    tl.store(
        output_ptr + tok * output_stride_0 + h[:, None] * output_stride_1 + d[None, :],
        o.to(output_ptr.dtype.element_ty),
    )
