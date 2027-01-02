// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"

namespace aiter {

// qsa_sparse_paged_gqa for one K/V head on gfx950: attention of q (bf16 [tokens, 16 or 32, 256])
// over the 2,048 positions of each token in logical_indices (-1 = unused). block_table maps the
// pages of a request to pages of k_cache and v_cache (bf16 [pages, page, 1, 256]), and
// token_to_request gives the request of each token.
void qsa_sparse_paged_mqa(aiter_tensor_t& out,
                          const aiter_tensor_t& q,
                          const aiter_tensor_t& k_cache,
                          const aiter_tensor_t& v_cache,
                          const aiter_tensor_t& logical_indices,
                          const aiter_tensor_t& block_table,
                          const aiter_tensor_t& token_to_request,
                          double softmax_scale);

} // namespace aiter
