#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_tensor.h"

namespace aiter {

// Causal paged prefill attention for gfx1201 (RDNA4): BF16 (or INT8 + scalar q_scale) Q
// [tokens, Hq, 128], BF16 K/V cache views [blocks, page, Hkv, 128] (any block/token/head
// strides, unit last stride), BF16 out [tokens, Hq, 128].
void paged_prefill_gfx1201_fwd(aiter_tensor_t& q,
                               aiter_tensor_t& k_cache,
                               aiter_tensor_t& v_cache,
                               aiter_tensor_t& out,
                               aiter_tensor_t& cu_seqlens_q,
                               aiter_tensor_t& seqused_k,
                               aiter_tensor_t& block_table,
                               float softmax_scale,
                               float q_scale);

// INT8 K/V cache -> BF16 copies with the same strides: bf16(int8 * scale[kv_head, dim]).
void paged_prefill_gfx1201_dequant_kv(aiter_tensor_t& k_cache,
                                      aiter_tensor_t& v_cache,
                                      aiter_tensor_t& k_scale,
                                      aiter_tensor_t& v_scale,
                                      aiter_tensor_t& k_out,
                                      aiter_tensor_t& v_out);

} // namespace aiter
