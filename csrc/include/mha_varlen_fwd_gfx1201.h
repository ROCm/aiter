#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_tensor.h"

namespace aiter {

// Packed variable-length flash-attention forward for gfx1201 (RDNA4): contiguous BF16
// q [total_q, heads_q, 128], k/v [total_k, heads_kv, 128] and out like q; cu_seqlens_q/k are
// INT32 [batch + 1] token offsets on the same GPU; max_seqlen_q bounds every query length and
// max_seqlen_k is the longest KV length (it only selects the kernel).
// The causal mask is aligned to the bottom right of each sequence; rows that see no key are
// written as zeros. kernel selects the implementation: 0 by the size of the call, 1 the
// eight-wave workgroups that share K/V tiles through LDS, 2 to 5 the 16-row workgroups whose
// 1, 2, 4 or 8 waves split the keys.
void mha_varlen_fwd_gfx1201(aiter_tensor_t& q,
                            aiter_tensor_t& k,
                            aiter_tensor_t& v,
                            aiter_tensor_t& out,
                            aiter_tensor_t& cu_seqlens_q,
                            aiter_tensor_t& cu_seqlens_k,
                            int max_seqlen_q,
                            int max_seqlen_k,
                            float softmax_scale,
                            bool causal,
                            int kernel);

} // namespace aiter
