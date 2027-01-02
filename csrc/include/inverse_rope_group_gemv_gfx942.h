// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"

namespace aiter {

// One decode token's DeepSeek-V4.1 TP4 attention output on gfx942, in one launch: the GPT-J
// inverse RoPE of each 512-wide head's last 64 dims of o (bf16 [1, 16, 512]) at positions[0],
// with the fp32 FMA and bf16 rounding of a separate in-place pass, then the grouped BF16 wo_a
// projection out [1, 2, 1024] = bf16(sum_k x[g, k] * weight[g, r, k]) of the two 4096-wide
// groups. o is not modified; a position outside the cos / sin tables writes zeros.
void inverse_rope_group_gemv_gfx942(aiter_tensor_t& out,
                                    const aiter_tensor_t& o,
                                    const aiter_tensor_t& weight,
                                    const aiter_tensor_t& cos_cache,
                                    const aiter_tensor_t& sin_cache,
                                    const aiter_tensor_t& positions);

} // namespace aiter
