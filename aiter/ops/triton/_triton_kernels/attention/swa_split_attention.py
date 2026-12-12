# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernels for causal sliding-window paged attention with short multi-token
queries (speculative-decode drafters): the window's KV tiles are split into segments,
one program per (query block, KV head, segment) holding every row of the block, then
a reduce merges the segments.
"""

import triton
import triton.language as tl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_swa_split_attention_repr = make_kernel_repr(
    "_swa_split_attention_kernel",
    [
        "NUM_QUERIES_PER_KV",
        "BLOCK_SIZE",
        "TILE_SIZE",
        "HEAD_SIZE",
        "SLIDING_WINDOW",
        "BLOCK_M",
        "NUM_SEGMENTS",
        "WINDOW_SEGMENTS",
        "DIRECT",
    ],
)

_swa_split_reduce_repr = make_kernel_repr(
    "_swa_split_reduce_kernel",
    ["NUM_QUERY_HEADS", "HEAD_SIZE", "NUM_SEGMENTS", "BLOCK_H"],
)


@triton.jit(repr=_swa_split_attention_repr)
def _swa_split_attention_kernel(
    output_ptr,  # [num_tokens, num_query_heads, head_size], written when DIRECT
    segm_output_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS, head_size] fp32
    segm_max_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS] fp32
    segm_expsum_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS] fp32
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blocks, block_size, num_kv_heads, head_size]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs + 1]
    scale,
    num_q_blocks,  # query blocks per sequence
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_QUERIES_PER_KV: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    WINDOW_SEGMENTS: tl.constexpr,  # split the window's tiles, not the whole sequence
    DIRECT: tl.constexpr,  # one segment: finish the softmax here, no reduce
):
    pid_q = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)
    seq_idx = pid_q // num_q_blocks
    q_block_idx = pid_q % num_q_blocks

    q_start = tl.load(query_start_len_ptr + seq_idx)
    q_len = tl.load(query_start_len_ptr + seq_idx + 1) - q_start
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    qpos_lo = q_block_idx * BLOCK_Q
    if qpos_lo >= q_len:
        return
    context_len = seq_len - q_len

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = qpos_lo + offs_m // NUM_QUERIES_PER_KV
    query_head = kv_head_idx * NUM_QUERIES_PER_KV + offs_m % NUM_QUERIES_PER_KV
    # rows past the block's BLOCK_Q queries (BLOCK_M padding) and past the query stay masked
    row_mask = (offs_m < BLOCK_Q * NUM_QUERIES_PER_KV) & (query_pos < q_len)
    query_row = (q_start + query_pos).to(tl.int64)

    Q = tl.load(
        query_ptr
        + query_row[:, None] * query_stride_0
        + query_head[:, None] * query_stride_1
        + offs_d[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )

    # keys any row of this block may see: causal prefix, then the sliding window
    qpos_hi = tl.minimum(qpos_lo + BLOCK_Q, q_len) - 1
    max_seq_prefix_len = tl.minimum(context_len + qpos_hi + 1, seq_len)
    tile_start = tl.maximum(context_len + qpos_lo - SLIDING_WINDOW + 1, 0) // TILE_SIZE
    tile_end = (max_seq_prefix_len + TILE_SIZE - 1) // TILE_SIZE
    # segment layout of the sequence, the same for all of its query blocks
    if WINDOW_SEGMENTS:
        base_tile = tl.maximum(context_len - SLIDING_WINDOW + 1, 0) // TILE_SIZE
    else:
        base_tile = 0
    num_tiles = (seq_len + TILE_SIZE - 1) // TILE_SIZE - base_tile
    tiles_per_segment = (num_tiles + NUM_SEGMENTS - 1) // NUM_SEGMENTS
    segm_lo = base_tile + segm_idx * tiles_per_segment
    loop_lo = tl.maximum(segm_lo, tile_start)
    loop_hi = tl.minimum(segm_lo + tiles_per_segment, tile_end)

    block_table_ptr = block_tables_ptr + seq_idx * block_table_stride
    M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE], dtype=tl.float32)
    query_abs_pos = context_len + query_pos[:, None]

    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        # slots past the visible prefix read its last key instead (masked in S below)
        load_offset = tl.minimum(seq_offset, max_seq_prefix_len - 1)
        physical_block_idx = tl.load(block_table_ptr + load_offset // BLOCK_SIZE).to(
            tl.int64
        )
        slot = load_offset % BLOCK_SIZE
        # K, V : (TILE_SIZE, HEAD_SIZE), rows contiguous in the cache
        K = tl.load(
            key_cache_ptr
            + physical_block_idx[:, None] * stride_k_cache_0
            + slot[:, None] * stride_k_cache_1
            + kv_head_idx * stride_k_cache_2
            + offs_d[None, :]
        )
        V = tl.load(
            value_cache_ptr
            + physical_block_idx[:, None] * stride_v_cache_0
            + slot[:, None] * stride_v_cache_1
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :]
        )

        seq_mask = (seq_offset[None, :] <= query_abs_pos) & (
            (query_abs_pos - seq_offset[None, :]) < SLIDING_WINDOW
        )
        S = tl.zeros([BLOCK_M, TILE_SIZE], dtype=tl.float32)
        S += scale * tl.dot(Q, tl.trans(K))
        S = tl.where(row_mask[:, None] & seq_mask, S, float("-inf"))

        # online softmax step
        m_j = tl.maximum(M, tl.max(S, axis=1))
        safe_m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
        P = tl.exp(S - safe_m_j[:, None])
        alpha = tl.exp(M - safe_m_j)
        L = L * alpha + tl.sum(P, axis=1)
        M = m_j
        acc = acc * alpha[:, None]

        # keys before the block's window may be stale: keep them out of 0 * V
        V = tl.where(
            ((context_len + qpos_lo - seq_offset) < SLIDING_WINDOW)[:, None], V, 0.0
        )
        acc += tl.dot(P.to(V.dtype), V)

    if DIRECT:
        # a row with no visible key (L = 0) gets 0, as in the reduce
        acc = tl.where(L[:, None] > 0.0, acc / L[:, None], 0.0)
        tl.store(
            output_ptr
            + query_row[:, None] * output_stride_0
            + query_head[:, None] * output_stride_1
            + offs_d[None, :],
            acc,
            mask=row_mask[:, None],
        )
    else:
        # every segment of a live row is written, so the reduce reads no stale scratch
        segm_offset = (
            query_row * (NUM_QUERY_HEADS * NUM_SEGMENTS)
            + query_head * NUM_SEGMENTS
            + segm_idx
        )
        tl.store(
            segm_output_ptr + segm_offset[:, None] * HEAD_SIZE + offs_d[None, :],
            acc,
            mask=row_mask[:, None],
        )
        tl.store(segm_max_ptr + segm_offset, M, mask=row_mask)
        tl.store(segm_expsum_ptr + segm_offset, L, mask=row_mask)


@triton.jit(repr=_swa_split_reduce_repr)
def _swa_split_reduce_kernel(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    segm_output_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS, head_size] fp32
    segm_max_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS] fp32
    segm_expsum_ptr,  # [num_tokens, num_query_heads, NUM_SEGMENTS] fp32
    query_start_len_ptr,  # [num_seqs + 1]
    num_seqs,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    NUM_QUERY_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    BLOCK_H: tl.constexpr,  # query heads per program
):
    token_idx = tl.program_id(0)
    # tokens past the batch (graph padding) have no partials
    if token_idx >= tl.load(query_start_len_ptr + num_seqs):
        return
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = heads < NUM_QUERY_HEADS
    offs_s = tl.arange(0, NUM_SEGMENTS)
    offs_d = tl.arange(0, HEAD_SIZE)
    segm_offset = (
        token_idx.to(tl.int64) * (NUM_QUERY_HEADS * NUM_SEGMENTS)
        + heads[:, None] * NUM_SEGMENTS
        + offs_s[None, :]
    )
    segm_max = tl.load(
        segm_max_ptr + segm_offset, mask=head_mask[:, None], other=float("-inf")
    )
    segm_expsum = tl.load(
        segm_expsum_ptr + segm_offset, mask=head_mask[:, None], other=0.0
    )
    segm_output = tl.load(
        segm_output_ptr + segm_offset[:, :, None] * HEAD_SIZE + offs_d[None, None, :],
        mask=head_mask[:, None, None],
        other=0.0,
    )
    # empty segments keep M = -inf, L = 1 and must not set the maximum
    valid = (segm_expsum > 0) & (segm_max != float("-inf"))
    segm_max = tl.where(valid, segm_max, float("-inf"))
    overall_max = tl.max(segm_max, axis=1)
    segm_scale = tl.where(valid, tl.exp(segm_max - overall_max[:, None]), 0.0)
    overall_expsum = tl.sum(segm_expsum * segm_scale, axis=1)
    acc = tl.sum(segm_output * segm_scale[:, :, None], axis=1)
    acc = tl.where(overall_expsum[:, None] == 0.0, 0.0, acc / overall_expsum[:, None])
    tl.store(
        output_ptr
        + token_idx * output_stride_0
        + heads[:, None] * output_stride_1
        + offs_d[None, :],
        acc,
        mask=head_mask[:, None],
    )
