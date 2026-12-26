#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"

namespace aiter {

void silu_and_mul(const aiter_tensor_t& out, const aiter_tensor_t& input, float limit = 0.0f);
void swiglu_and_mul(const aiter_tensor_t& out, const aiter_tensor_t& input);
void silu_and_mul_bias(const aiter_tensor_t& out,
                       const aiter_tensor_t& input,
                       const aiter_tensor_t& expert_ids,
                       const aiter_tensor_t& bias);
void swiglu_and_mul_bias(const aiter_tensor_t& out,
                         const aiter_tensor_t& input,
                         const aiter_tensor_t& expert_ids,
                         const aiter_tensor_t& bias);
void gelu_and_mul_bias(const aiter_tensor_t& out,
                       const aiter_tensor_t& input,
                       const aiter_tensor_t& expert_ids,
                       const aiter_tensor_t& bias);
void scaled_silu_and_mul(const aiter_tensor_t& out, const aiter_tensor_t& input, const aiter_tensor_t& scale);
// Group-32 MXFP8 output: out [..., d] e4m3, scale [..., d / 32] e8m0 (or u8). gfx950 only.
void silu_and_mul_mxfp8(const aiter_tensor_t& out,
                        const aiter_tensor_t& input,
                        const aiter_tensor_t& scale,
                        float limit = 0.0f,
                        bool double_bf16_round = false,
                        bool floor_1e30 = false);
void silu_and_mul_quant(const aiter_tensor_t& out, const aiter_tensor_t& input,
                        const aiter_tensor_t& scale, int group_size,
                        float limit = 0.0f, bool shuffle_scale = false);
void situv2_and_mul_quant(const aiter_tensor_t& out,
                          const aiter_tensor_t& input,
                          const aiter_tensor_t& scale,
                          int group_size,
                          float beta,
                          float linear_beta,
                          bool shuffle_scale = false);
void gelu_and_mul(const aiter_tensor_t& out, const aiter_tensor_t& input);
void gelu_tanh_and_mul(const aiter_tensor_t& out, const aiter_tensor_t& input);
void gelu_fast(const aiter_tensor_t& out, const aiter_tensor_t& input);
void relu2(const aiter_tensor_t& out, const aiter_tensor_t& input);

} // namespace aiter
