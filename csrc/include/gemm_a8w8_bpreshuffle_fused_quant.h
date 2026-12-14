// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"
#include <optional>

namespace aiter {

// out[1, N] = bf16 of one bf16 row x[1, K] through a per-channel FP8 weight
// preshuffled with shuffle_weight(w, layout=(16, 16)), the per-token quant of x
// included. x_q / x_scale, when given, receive the quantized row and its scale.
// gfx942; N % 16 == 0; K a multiple of 256 among the instantiated ones.
void gemm_a8w8_bpreshuffle_fused_quant(aiter_tensor_t& out,
                                       const aiter_tensor_t& x,
                                       const aiter_tensor_t& weight,
                                       const aiter_tensor_t& w_scale,
                                       std::optional<aiter_tensor_t> x_q     = std::nullopt,
                                       std::optional<aiter_tensor_t> x_scale = std::nullopt);

} // namespace aiter
