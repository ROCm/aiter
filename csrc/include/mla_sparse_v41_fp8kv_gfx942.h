// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#include "aiter_tensor.h"

namespace aiter {
// gfx942 split-KV partials for DSv4.1 MXFP8 sparse attention (MI308X, 80 CUs).
// Writes part_acc [T * S * H, 512] and part_ml [T * S * H, 2] in the layout of
// an external log2-unit split combine + sink. T >= 0, 1 <= H <= 16, D == 512.
// The 80-CU / 6-token policy lives in the Python helpers, not in this launch.
// CSR is unchecked: each indptr is length T + 1 and monotonic, and each index
// is inside its plane or -1. That contract matches the ATOM kernel.
void mla_sparse_v41_fp8kv_split_partials_gfx942(aiter_tensor_t& query,
                                                aiter_tensor_t& prefix_data,
                                                aiter_tensor_t& prefix_scale,
                                                aiter_tensor_t& kv_indices_prefix,
                                                aiter_tensor_t& kv_indptr_prefix,
                                                aiter_tensor_t& extend_data,
                                                aiter_tensor_t& extend_scale,
                                                aiter_tensor_t& kv_indices_extend,
                                                aiter_tensor_t& kv_indptr_extend,
                                                aiter_tensor_t& part_acc,
                                                aiter_tensor_t& part_ml,
                                                float softmax_scale,
                                                int num_splits);
} // namespace aiter
