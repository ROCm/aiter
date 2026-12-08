// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"

#include <optional>
#include <string>

void opus_moe_stage2_a8w4_decode_fwd(
    aiter_tensor_t& inter_states,
    aiter_tensor_t& w2,
    aiter_tensor_t& a2_scale,
    aiter_tensor_t& w2_scale,
    aiter_tensor_t& sorted_token_ids,
    std::optional<aiter_tensor_t> sorted_weights,
    aiter_tensor_t& sorted_expert_ids,
    aiter_tensor_t& num_valid_ids,
    aiter_tensor_t& out,
    int token_num,
    int topk,
    int block_m,
    int kernel_id,
    int inter_dim_pad,
    std::optional<aiter_tensor_t> bias2);

void opus_moe_stage2_reduce_token_slot_route_output_fwd(aiter_tensor_t& route_out,
                                                        aiter_tensor_t& out,
                                                        int topk,
                                                        int block_n);

void opus_moe_stage1_a8w4_fwd(
    aiter_tensor_t& hidden_states,
    aiter_tensor_t& w1,
    aiter_tensor_t& hidden_scale,
    aiter_tensor_t& w1_scale,
    std::optional<aiter_tensor_t> bias,
    aiter_tensor_t& sorted_token_ids,
    aiter_tensor_t& sorted_expert_ids,
    aiter_tensor_t& num_valid_ids,
    aiter_tensor_t& out,
    aiter_tensor_t& out_scale,
    int topk,
    int block_m,
    const std::string& kernelName,
    int inter_dim_pad,
    int activation,
    float swiglu_limit,
    float situ_beta,
    float situ_linear_beta);
