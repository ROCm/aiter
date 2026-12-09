#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_tensor.h"

namespace aiter {

// Dense flash-attention forward for gfx1201 (RDNA4): BF16 q [batch, seqlen_q, heads_q, 128] and
// k/v [batch, seqlen_k, heads_kv, 128] views (any batch/token/head strides, unit last stride),
// BF16 out like q and FP32 softmax_lse [batch, heads_q, seqlen_q] (natural log). The causal mask
// is aligned to the bottom right (seqlen_q <= seqlen_k).
void flash_attn_fwd_gfx1201(aiter_tensor_t& q,
                            aiter_tensor_t& k,
                            aiter_tensor_t& v,
                            aiter_tensor_t& out,
                            aiter_tensor_t& softmax_lse,
                            float softmax_scale,
                            bool causal);

} // namespace aiter
