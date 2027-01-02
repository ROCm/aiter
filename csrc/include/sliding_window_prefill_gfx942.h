#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"

namespace aiter {

// gfx942: sliding-window prefill and extend attention at head size 256 over a paged FP8 (e4m3fnuz) KV
// cache, 2 query heads per KV head and KV pages of 32 tokens. out and q [tokens, heads, 256] BF16 (the
// query is cast to FP8 in the kernel), k_cache / v_cache [blocks, 32, kv heads, 256] views of the cache with
// the chunk's own K/V already written, block_table [seqs, max blocks] int32, seq_lens [seqs] int32 (each
// sequence's length including the chunk), cu_seqlens_q [seqs + 1] int32 (the chunk's rows of each
// sequence, its last query_len positions), the descales one fp32 each. A row at position pos attends to
// the keys pos - window_left .. pos.
void sliding_window_prefill_gfx942(const aiter_tensor_t& out,
                                   const aiter_tensor_t& q,
                                   const aiter_tensor_t& k_cache,
                                   const aiter_tensor_t& v_cache,
                                   const aiter_tensor_t& block_table,
                                   const aiter_tensor_t& seq_lens,
                                   const aiter_tensor_t& cu_seqlens_q,
                                   float softmax_scale,
                                   const aiter_tensor_t& k_descale,
                                   const aiter_tensor_t& v_descale,
                                   int num_seqs,
                                   int window_left);

} // namespace aiter
