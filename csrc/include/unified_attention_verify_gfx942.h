#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"

namespace aiter {

// gfx942: speculative-decode verify attention at head size 512 over a paged FP8 (e4m3fnuz) KV cache, 8 query
// heads per KV head, KV pages of 64 tokens, at most 64 query rows (8 query tokens) per KV head. q
// [tokens, heads, 512] FP8, k_cache / v_cache [blocks, 64, kv heads, 512] views of the cache with the call's own
// K/V already written, block_table [seqs, max blocks] int32, seq_lens [seqs] int32 (each sequence's length
// including its queries), cu_seqlens_q [seqs + 1] int32 (the queries are each sequence's last positions,
// causal), the descales one fp32 each. k_as_v_rot_half > 0: V's dims [r, 256) and [256 + r, 512) are read
// from the key's K row (a layer whose V equals K on the dims RoPE leaves unrotated).

// The split-KV kernels' partials: each sequence's keys split into num_segments segments; segm_output
// [tokens, heads, num_segments, 512], segm_max and segm_expsum [tokens, heads, num_segments] (log2 units), for
// reduce_segments.
void unified_attention_verify_gfx942_split(const aiter_tensor_t& segm_output,
                                           const aiter_tensor_t& segm_max,
                                           const aiter_tensor_t& segm_expsum,
                                           const aiter_tensor_t& q,
                                           const aiter_tensor_t& k_cache,
                                           const aiter_tensor_t& v_cache,
                                           const aiter_tensor_t& block_table,
                                           const aiter_tensor_t& seq_lens,
                                           const aiter_tensor_t& cu_seqlens_q,
                                           float softmax_scale,
                                           const aiter_tensor_t& q_descale,
                                           const aiter_tensor_t& k_descale,
                                           const aiter_tensor_t& v_descale,
                                           int num_seqs,
                                           int max_seqlen_q,
                                           int num_segments,
                                           int k_as_v_rot_half);

// The call's key tiles split evenly over num_workgroups workgroups (one per CU) and merged into out
// [tokens, heads, 512] BF16; workspace fp32, (num_workgroups + num_seqs * kv heads) * (64 * 512 + 128) floats.
void unified_attention_verify_gfx942_balanced(const aiter_tensor_t& out,
                                              const aiter_tensor_t& workspace,
                                              const aiter_tensor_t& q,
                                              const aiter_tensor_t& k_cache,
                                              const aiter_tensor_t& v_cache,
                                              const aiter_tensor_t& block_table,
                                              const aiter_tensor_t& seq_lens,
                                              const aiter_tensor_t& cu_seqlens_q,
                                              float softmax_scale,
                                              const aiter_tensor_t& q_descale,
                                              const aiter_tensor_t& k_descale,
                                              const aiter_tensor_t& v_descale,
                                              int num_seqs,
                                              int max_seqlen_q,
                                              int num_workgroups,
                                              int k_as_v_rot_half);

} // namespace aiter
