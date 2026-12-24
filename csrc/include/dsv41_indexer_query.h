// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"

namespace aiter {

// One decode token's DeepSeek-V4.1 indexer query on gfx942, in one launch: the
// preshuffled FP8 wq_b GEMV of qr (fp8 [1280], one fp32 scale), GPT-J RoPE of
// each 128-wide head's last 64 dims at positions[0], each head's per-token FP8
// quant into q_out [32, 128] / q_scale_out [32], and the head weights with that
// scale and weights_scale folded in, scaled_out [32].
void dsv41_indexer_query(aiter_tensor_t& q_out,
                         aiter_tensor_t& q_scale_out,
                         aiter_tensor_t& scaled_out,
                         const aiter_tensor_t& qr,
                         const aiter_tensor_t& qr_scale,
                         const aiter_tensor_t& weight,
                         const aiter_tensor_t& w_scale,
                         const aiter_tensor_t& head_weights,
                         double weights_scale,
                         const aiter_tensor_t& cos,
                         const aiter_tensor_t& sin,
                         const aiter_tensor_t& positions);

} // namespace aiter
