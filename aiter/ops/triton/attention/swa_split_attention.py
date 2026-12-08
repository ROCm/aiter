# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Causal sliding-window paged attention for short multi-token queries
(speculative-decode drafters, e.g. 8 query rows per request): same inputs and output
as unified_attention, with the window split across programs instead of one program
walking it."""

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.swa_split_attention import (
    _swa_split_attention_kernel,
    _swa_split_reduce_kernel,
)

# Longest per-request query the split takes (BLOCK_M = 64 rows of q tokens x q heads per KV head).
SWA_SPLIT_MAX_SEQLEN_Q = 8
# gfx1250 (MI455X) launch, tuned on 24 q / 4 KV heads, d 64, window 2048, bf16:
# query blocks x KV heads up to -> (NUM_SEGMENTS, TILE_SIZE, num_warps, reduce BLOCK_H).
_SWA_SPLIT_LAUNCH = (
    (16, (32, 32, 4, 2)),
    (32, (16, 32, 4, 2)),
    (128, (8, 32, 2, 2)),
    (1 << 30, (4, 32, 2, 4)),
)


def swa_split_attention_supported(
    q, k, v, max_seqlen_q, causal, window_size, softcap=0, **unsupported
):
    """Whether swa_split_attention takes this call; unsupported are the
    unified_attention options (alibi_slopes, sinks, qq_bias, output_scale, ...)."""
    head_size = q.shape[2]
    return (
        causal is True
        and window_size[0] >= 0
        and 0 < max_seqlen_q
        and max_seqlen_q * (q.shape[1] // k.shape[2]) <= 64
        and max_seqlen_q <= SWA_SPLIT_MAX_SEQLEN_Q
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and head_size >= 16
        and head_size == triton.next_power_of_2(head_size)
        and k.shape[3] == head_size
        and v.shape[3] == head_size
        and k.stride(3) == 1
        and v.stride(3) == 1
        and q.stride(2) == 1
        and not softcap
        and all(x is None for x in unsupported.values())
    )


def swa_split_attention(
    q,  # [num_tokens, num_query_heads, head_size]
    k,  # [num_blocks, block_size, num_kv_heads, head_size]
    v,  # [num_blocks, block_size, num_kv_heads, head_size]
    out,  # [num_tokens, num_query_heads, head_size]
    cu_seqlens_q,  # [num_seqs + 1]
    max_seqlen_q,
    seqused_k,  # [num_seqs], context + query tokens
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,  # (sliding_window - 1, 0)
    block_table,  # [num_seqs, max_num_blocks_per_seq]
    # (NUM_SEGMENTS, TILE_SIZE, num_warps, reduce BLOCK_H) instead of the tuned table
    launch=None,
    # split the whole sequence instead of the window (unified_attention's 3D order)
    window_segments: bool = True,
):
    assert swa_split_attention_supported(q, k, v, max_seqlen_q, causal, window_size)
    num_tokens, num_query_heads, head_size = q.shape
    num_seqs = seqused_k.shape[0]
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    BLOCK_M = max(16, triton.next_power_of_2(max_seqlen_q * num_queries_per_kv))
    BLOCK_Q = BLOCK_M // num_queries_per_kv
    num_q_blocks = triton.cdiv(max_seqlen_q, BLOCK_Q)

    if launch is None:
        fill = num_seqs * num_q_blocks * num_kv_heads
        launch = next(cfg for max_fill, cfg in _SWA_SPLIT_LAUNCH if fill <= max_fill)
    num_segments, tile_size, num_warps, block_h = launch
    direct = num_segments == 1

    if direct:
        segm_output = segm_max = segm_expsum = out  # unused
    else:
        segm_output = torch.empty(
            (num_tokens, num_query_heads, num_segments, head_size),
            dtype=torch.float32,
            device=q.device,
        )
        segm_max = torch.empty(
            (num_tokens, num_query_heads, num_segments),
            dtype=torch.float32,
            device=q.device,
        )
        segm_expsum = torch.empty_like(segm_max)

    _swa_split_attention_kernel[(num_seqs * num_q_blocks, num_kv_heads, num_segments)](
        out,
        segm_output,
        segm_max,
        segm_expsum,
        q,
        k,
        v,
        block_table,
        seqused_k,
        cu_seqlens_q,
        softmax_scale,
        num_q_blocks,
        block_table.stride(0),
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        NUM_QUERY_HEADS=num_query_heads,
        NUM_QUERIES_PER_KV=num_queries_per_kv,
        BLOCK_SIZE=k.shape[1],
        TILE_SIZE=tile_size,
        HEAD_SIZE=head_size,
        SLIDING_WINDOW=1 + window_size[0],
        BLOCK_M=BLOCK_M,
        BLOCK_Q=BLOCK_Q,
        NUM_SEGMENTS=num_segments,
        WINDOW_SEGMENTS=window_segments,
        DIRECT=direct,
        num_warps=num_warps,
    )
    if not direct:
        _swa_split_reduce_kernel[(num_tokens, triton.cdiv(num_query_heads, block_h))](
            out,
            segm_output,
            segm_max,
            segm_expsum,
            cu_seqlens_q,
            num_seqs,
            out.stride(0),
            out.stride(1),
            NUM_QUERY_HEADS=num_query_heads,
            HEAD_SIZE=head_size,
            NUM_SEGMENTS=num_segments,
            BLOCK_H=block_h,
        )
