#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"

namespace aiter {

// gfx942: causal paged attention of long prefill calls at head size 512 with FP8 q and KV, 8 query heads
// per KV head and KV pages of 64 tokens; out [tokens, heads, 512] BF16, q [tokens, heads, 512],
// k_cache / v_cache [blocks, 64, kv heads, 512], the descales one float each. The work items (KV head,
// query block of 16 tokens) from num_unsplit on run as num_segments segments over their key range, with
// partial outputs in part (fp32, (items - num_unsplit) x num_segments x (128 x 512 + 256)) and their
// output rows in part_rows (int32, (items - num_unsplit) x 128); num_segments 1 splits nothing.
void unified_attention_long_prefill_gfx942(const aiter_tensor_t& out,
                                           const aiter_tensor_t& q,
                                           const aiter_tensor_t& k_cache,
                                           const aiter_tensor_t& v_cache,
                                           const aiter_tensor_t& block_table,
                                           const aiter_tensor_t& seqused_k,
                                           const aiter_tensor_t& cu_seqlens_q,
                                           float softmax_scale,
                                           const aiter_tensor_t& q_descale,
                                           const aiter_tensor_t& k_descale,
                                           const aiter_tensor_t& v_descale,
                                           int num_seqs,
                                           int num_unsplit,
                                           int num_segments,
                                           const aiter_tensor_t& part,
                                           const aiter_tensor_t& part_rows);

} // namespace aiter
