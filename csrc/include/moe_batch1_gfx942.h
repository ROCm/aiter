// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"

namespace aiter {

// One decode token's DeepSeek-V4.1-Flash TP4 MoE on gfx942 (385 experts, 7 routes, hidden 5120,
// intermediate 576, per-channel FP8 weights preshuffled with shuffle_weight(16, 16)).
// Gate-up: x bf16 [5120] -> act bf16 [7, 576], silu(min(g, limit)) * clamp(u, -limit, limit).
// Rows of a route with an id outside [0, 385), or every row when has_count and count[0] is 0,
// are left as they are and read no weight.
void moe_batch1_gfx942_gateup(aiter_tensor_t& act,
                              const aiter_tensor_t& x,
                              const aiter_tensor_t& w1,
                              const aiter_tensor_t& w1_scale,
                              const aiter_tensor_t& topk_ids,
                              double limit,
                              const aiter_tensor_t& count,
                              bool has_count);

// Down: out bf16 [5120] = sum over routes, in route order, of each route's bf16-rounded
// weighted term; a route with an id outside [0, 385), or every route when has_count and
// count[0] is 0, adds nothing. Writes every output; no atomics.
void moe_batch1_gfx942_down(aiter_tensor_t& out,
                            const aiter_tensor_t& act,
                            const aiter_tensor_t& w2,
                            const aiter_tensor_t& w2_scale,
                            const aiter_tensor_t& topk_ids,
                            const aiter_tensor_t& topk_weight,
                            const aiter_tensor_t& count,
                            bool has_count);

} // namespace aiter
