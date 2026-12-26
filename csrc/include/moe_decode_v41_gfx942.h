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

// 2 to 16 tokens, each with the batch-1 kernels' arithmetic and bits; each expert's weights are
// read once for up to 8 of the tokens routed to it.
// Prep: x bf16 [T, 5120] -> xs uint8 [T, 2, 5120] (FP8 hi, lo) and xscale fp32 [T]; groups the
// routes of the first count[0] (has_count) or T tokens by expert into grp (int32 [561]). Routes
// with an id outside [0, 385) are dropped.
void moe_smallbatch_gfx942_prep(aiter_tensor_t& xs,
                                aiter_tensor_t& xscale,
                                aiter_tensor_t& grp,
                                const aiter_tensor_t& x,
                                const aiter_tensor_t& topk_ids,
                                const aiter_tensor_t& count,
                                bool has_count);

// Gate-up: act bf16 [7 T, 576], row 7 t + r for token t's route r; rows of dropped routes are
// left as they are.
void moe_smallbatch_gfx942_gateup(aiter_tensor_t& act,
                                  const aiter_tensor_t& xs,
                                  const aiter_tensor_t& xscale,
                                  const aiter_tensor_t& grp,
                                  const aiter_tensor_t& w1,
                                  const aiter_tensor_t& w1_scale,
                                  double limit);

// Down: terms bf16 [7 T, 5120], each route's weighted term; rows of dropped routes are left as
// they are.
void moe_smallbatch_gfx942_down(aiter_tensor_t& terms,
                                const aiter_tensor_t& act,
                                const aiter_tensor_t& grp,
                                const aiter_tensor_t& w2,
                                const aiter_tensor_t& w2_scale,
                                const aiter_tensor_t& topk_weight);

// Sum: out bf16 [T, 5120], each token's terms in route order; a dropped route adds 0, so a
// token past the count gets 0.
void moe_smallbatch_gfx942_sum(aiter_tensor_t& out, const aiter_tensor_t& terms, const aiter_tensor_t& grp);

} // namespace aiter
