# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from torch import Tensor

from ..jit.core import compile_ops

MD_NAME = "module_unified_attention_verify_gfx942"

HEAD = 512
PSLOT = 64 * HEAD + 128  # floats per workspace slot of the balanced split: 64 rows x 512, max[64], sum[64]
ONE_SEQ_SEGMENTS = 64  # the split of a call of one sequence (a power of 2: reduce_segments' arange)
TILE = 32  # keys per tile; reduce_segments recomputes each segment's range from it


@compile_ops("module_unified_attention_verify_gfx942", develop=True)
def unified_attention_verify_gfx942_split(
    segm_output: Tensor,
    segm_max: Tensor,
    segm_expsum: Tensor,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    cu_seqlens_q: Tensor,
    softmax_scale: float,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    num_seqs: int,
    max_seqlen_q: int,
    num_segments: int,
    k_as_v_rot_half: int,
) -> None: ...


@compile_ops("module_unified_attention_verify_gfx942", develop=True)
def unified_attention_verify_gfx942_balanced(
    out: Tensor,
    workspace: Tensor,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    cu_seqlens_q: Tensor,
    softmax_scale: float,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    num_seqs: int,
    max_seqlen_q: int,
    num_workgroups: int,
    k_as_v_rot_half: int,
) -> None: ...


def unified_attention_verify_gfx942(
    out: Tensor,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    cu_seqlens_q: Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    q_descale: Tensor,
    k_descale: Tensor,
    v_descale: Tensor,
    k_as_v_rot_half: int = 0,
) -> Tensor:
    """gfx942 speculative-decode verify attention at head size 512 (FP8 q and paged KV, pages of 64, 8 query
    heads per KV head, at most 8 query tokens per sequence) into ``out`` [tokens, heads, 512] BF16.

    A call of one sequence splits its keys into 64 segments, merged by ``reduce_segments``; a call of several
    splits the call's key tiles evenly over one workgroup per CU and merges each workgroup's pieces in a
    combine kernel. ``k_as_v_rot_half`` > 0 reads V's dims [r, 256) and [256 + r, 512) from the key's K row
    (a layer whose V equals K on the dims RoPE leaves unrotated, K and V caches with equal strides)."""
    num_seqs = seq_lens.shape[0]
    if num_seqs == 1:
        num_tokens, num_heads = q.shape[0], q.shape[1]
        segm_output = torch.empty(
            num_tokens, num_heads, ONE_SEQ_SEGMENTS, HEAD, dtype=torch.float32, device=q.device
        )
        segm_max = torch.empty(num_tokens, num_heads, ONE_SEQ_SEGMENTS, dtype=torch.float32, device=q.device)
        segm_expsum = torch.empty_like(segm_max)
        unified_attention_verify_gfx942_split(
            segm_output,
            segm_max,
            segm_expsum,
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            cu_seqlens_q,
            softmax_scale,
            q_descale,
            k_descale,
            v_descale,
            num_seqs,
            max_seqlen_q,
            ONE_SEQ_SEGMENTS,
            k_as_v_rot_half,
        )
        from .triton._triton_kernels.attention.unified_attention import reduce_segments

        # the gfx942 table's reduce entry for head size 512 (D_GEQ_512)
        reduce_segments[(num_tokens, num_heads, 1)](
            output_ptr=out,
            segm_output_ptr=segm_output,
            segm_max_ptr=segm_max,
            segm_expsum_ptr=segm_expsum,
            seq_lens_ptr=seq_lens,
            num_seqs=num_seqs,
            num_query_heads=num_heads,
            out_scale_ptr=None,
            output_stride_0=out.stride(0),
            output_stride_1=out.stride(1),
            block_table_stride=block_table.stride(0),
            HEAD_SIZE=HEAD,
            HEAD_SIZE_PADDED=HEAD,
            V_HEAD_SIZE=HEAD,
            V_HEAD_SIZE_PADDED=HEAD,
            query_start_len_ptr=cu_seqlens_q,
            NUM_SEGMENTS_PER_SEQ=ONE_SEQ_SEGMENTS,
            TILE_SIZE=TILE,
            SLIDING_WINDOW=0,
            BLOCK_Q=None,
            SEGMENT_BLOCK=32,
            num_warps=2,
            num_stages=1,
            waves_per_eu=2,
            enable_fp_fusion=True,
        )
        return out
    num_workgroups = torch.cuda.get_device_properties(q.device).multi_processor_count
    workspace = torch.empty(
        (num_workgroups + num_seqs * k_cache.shape[2]) * PSLOT, dtype=torch.float32, device=q.device
    )
    unified_attention_verify_gfx942_balanced(
        out,
        workspace,
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        cu_seqlens_q,
        softmax_scale,
        q_descale,
        k_descale,
        v_descale,
        num_seqs,
        max_seqlen_q,
        num_workgroups,
        k_as_v_rot_half,
    )
    return out
