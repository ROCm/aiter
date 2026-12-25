// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <optional>

#include "aiter_tensor.h"
#include "custom_all_reduce.h"

namespace aiter {

void fused_allreduce_short_conv(fptr_t _fa,
                                const aiter_tensor_t& inp,
                                const aiter_tensor_t& out,
                                const aiter_tensor_t& attention,
                                const aiter_tensor_t& weight,
                                const aiter_tensor_t& conv_state,
                                const aiter_tensor_t& conv_state_indices,
                                const aiter_tensor_t& has_state,
                                double scale,
                                std::optional<aiter_tensor_t> partial,
                                std::optional<aiter_tensor_t> track_mask,
                                std::optional<aiter_tensor_t> track_indices,
                                int64_t reg_ptr,
                                int64_t reg_bytes);

} // namespace aiter
