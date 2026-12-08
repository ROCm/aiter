// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "opus_moe.h"

#include "aiter_enum.h"
#include "aiter_hip_common.h"
#include "aiter_stream.h"

#include "opus_moe_arch.cuh"
#include "gfx950/opus_moe_arch_gfx950.cuh"
#include "gfx950/a8w4/stage1/opus_moe_stage1_a8w4_dispatch_gfx950.cuh"
#include "gfx950/a8w4/opus_moe_stage2_a8w4_decode_dispatch_gfx950.cuh"
#include "opus_moe_common.cuh"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace {
struct U32ExtentBytesResult
{
    bool valid;
    uint32_t bytes;
};

constexpr U32ExtentBytesResult compute_u32_extent_bytes(int64_t size0,
                                                        int64_t stride0) noexcept
{
    if(size0 < 0 || stride0 < 0)
        return {false, 0};

    const uint64_t size = static_cast<uint64_t>(size0);
    const uint64_t stride = static_cast<uint64_t>(stride0);
    constexpr uint64_t max_extent = std::numeric_limits<uint32_t>::max();
    if(stride != 0 && size > max_extent / stride)
        return {false, 0};

    return {true, static_cast<uint32_t>(size * stride)};
}

constexpr auto kMaxU32Extent =
    compute_u32_extent_bytes(std::numeric_limits<uint32_t>::max(), 1);
static_assert(kMaxU32Extent.valid &&
                  kMaxU32Extent.bytes == std::numeric_limits<uint32_t>::max(),
              "UINT32_MAX bytes must remain representable");
static_assert(!compute_u32_extent_bytes(2, int64_t{1} << 31).valid,
              "a 4 GiB extent must be rejected");
static_assert(!compute_u32_extent_bytes(1, (int64_t{1} << 32) + 1).valid,
              "an extent greater than 4 GiB must be rejected");

OpusMoeStage2Bf16Kernel opus_moe_stage2_bf16_tune_dispatch(int id)
{
    switch(opus_get_gfx_arch())
    {
    case OpusGfxArch::Gfx950:
        return opus_moe_stage2_bf16_tune_dispatch_gfx950(id);
    default:
    {
        const auto& info = opus_get_arch_info();
        AITER_CHECK(false,
                    "opus_moe: BF16 stage2 dispatch is only implemented for gfx950; "
                    "current device ",
                    info.dev,
                    " has gcnArchName='",
                    info.name,
                    "'.");
    }
    }
}

void check_contiguous_last_dim(const aiter_tensor_t& t, const char* name)
{
    AITER_CHECK(t.dim() > 0, name, " must have at least one dimension");
    AITER_CHECK(t.stride(-1) == 1, name, " last dimension must be contiguous");
}

unsigned int checked_u32_extent_bytes(const aiter_tensor_t& t, const char* name)
{
    AITER_CHECK(t.size(0) >= 0 && t.stride(0) >= 0,
                name,
                " must have non-negative size(0) and stride(0)");
    const auto extent = compute_u32_extent_bytes(t.size(0), t.stride(0));
    AITER_CHECK(extent.valid,
                name,
                " byte extent exceeds the 32-bit make_gmem limit");
    static_assert(std::numeric_limits<unsigned int>::max() ==
                      std::numeric_limits<uint32_t>::max(),
                  "make_gmem requires a 32-bit unsigned int extent");
    return static_cast<unsigned int>(extent.bytes);
}

int active_sorted_block_upper_bound(const aiter_tensor_t& sorted_expert_ids,
                                    int token_num,
                                    int topk)
{
    AITER_CHECK(token_num >= 0 && topk > 0,
                "invalid route shape: token_num=",
                token_num,
                " topk=",
                topk);
    // Opus sorting compacts non-empty expert blocks at the front of
    // sorted_expert_ids. Every non-empty block owns at least one route, so the
    // number of blocks that downstream kernels can consume is bounded by the
    // number of input routes. Avoid launching the allocation tail reserved for
    // worst-case expert padding, which is especially large for decode shapes.
    const int64_t route_count = static_cast<int64_t>(token_num) * topk;
    const int64_t metadata_capacity = sorted_expert_ids.size(0);
    const int64_t launch_blocks =
        route_count < metadata_capacity ? route_count : metadata_capacity;
    AITER_CHECK(launch_blocks <= std::numeric_limits<int>::max(),
                "sorted route block count exceeds int range: ",
                launch_blocks);
    return static_cast<int>(launch_blocks);
}

void check_tensor(const aiter_tensor_t& t,
                  const char* name,
                  int expected_dim,
                  const char* expected_shape,
                  AiterDtype expected_dtype,
                  const char* expected_dtype_name)
{
    AITER_CHECK(t.dim() == expected_dim,
                name,
                " must be ",
                expected_dim,
                "-D ",
                expected_shape,
                ", got ndim=",
                t.dim());
    AITER_CHECK(t.dtype() == expected_dtype,
                name,
                " must be ",
                expected_dtype_name,
                ", got ",
                AiterDtype_to_str(t.dtype()));
    check_contiguous_last_dim(t, name);
}

void check_i32_metadata(const aiter_tensor_t& t, const char* name, bool non_empty)
{
    AITER_CHECK(t.dim() == 1, name, " must be 1-D, got ndim=", t.dim());
    AITER_CHECK(t.dtype() == AITER_DTYPE_i32,
                name,
                " must be int32, got ",
                AiterDtype_to_str(t.dtype()));
    AITER_CHECK(t.is_contiguous(), name, " must be contiguous");
    if(non_empty)
        AITER_CHECK(t.size(0) > 0, name, " must be non-empty");
}

void check_same_device(const aiter_tensor_t& ref,
                       const char* ref_name,
                       const aiter_tensor_t& t,
                       const char* name)
{
    AITER_CHECK(t.device_id == ref.device_id,
                name,
                " must be on the same device as ",
                ref_name);
}

void check_sorted_weights(const std::optional<aiter_tensor_t>& sorted_weights)
{
    if(!sorted_weights.has_value())
        return;
    AITER_CHECK(sorted_weights->dtype() == AITER_DTYPE_fp32,
                "sorted_weights must be fp32 when provided, got ",
                AiterDtype_to_str(sorted_weights->dtype()));
    AITER_CHECK(sorted_weights->is_contiguous(), "sorted_weights must be contiguous");
}

int select_bf16_kernel_id(int requested_kernel_id)
{
    const int selected_kernel_id =
        requested_kernel_id == opus_moe::kStage2KidAuto
            ? opus_moe::kStage2KidBf16GemmStyle256x256x64TokenSlotRouteOutNoOobNFast
            : requested_kernel_id;

    AITER_CHECK(opus_moe::stage2_bf16_kid_is_valid(selected_kernel_id),
                "opus_moe_stage2_route_reduce_fwd got unsupported kernel_id=",
                selected_kernel_id,
                " (",
                opus_moe::stage2_bf16_kid_name(selected_kernel_id),
                ")");
    return selected_kernel_id;
}

int select_a8w4_kernel_id(int requested_kernel_id, int block_m)
{
    int selected_kernel_id = requested_kernel_id;
    if(selected_kernel_id == opus_moe::kStage2KidAuto)
    {
        // Auto selects a direct-atomic kernel by sort block_m. Route-out kernels
        // must be requested explicitly because they require a different output
        // layout and follow-up reduce.
        selected_kernel_id =
            opus_moe::stage2_a8w4_auto_direct_atomic_kid(block_m);
    }
    AITER_CHECK(opus_moe::stage2_a8w4_kid_is_valid(selected_kernel_id),
                "opus_moe_stage2_a8w4_decode_fwd got unsupported kernel_id=",
                selected_kernel_id,
                " (",
                opus_moe::stage2_a8w4_kid_name(selected_kernel_id),
                ")");
    const int sort_block_m =
        opus_moe::stage2_a8w4_kid_sort_block_m(selected_kernel_id);
    AITER_CHECK(sort_block_m == block_m,
                "kernel_id=",
                selected_kernel_id,
                " (",
                opus_moe::stage2_a8w4_kid_name(selected_kernel_id),
                ") requires sorted block_m=",
                sort_block_m,
                ", got ",
                block_m);
    return selected_kernel_id;
}

void check_a8w4_output_layout(const aiter_tensor_t& out,
                              int selected_kernel_id,
                              bool route_out_fp8,
                              int token_num,
                              int actual_topk,
                              int model_dim)
{
    const bool route_out_mode =
        opus_moe::stage2_a8w4_kid_uses_route_out(selected_kernel_id);
    const int expected_output_rows = route_out_mode ? token_num * actual_topk : token_num;
    if(route_out_fp8)
    {
        check_tensor(out,
                     "out",
                     2,
                     "[token * topk, model_dim + model_dim / 8]",
                     AITER_DTYPE_u8,
                     "uint8");
        AITER_CHECK(out.size(0) == expected_output_rows &&
                        out.size(1) == model_dim + model_dim / 8,
                    "MXFP8 route-out shape must be [",
                    expected_output_rows,
                    ", ",
                    model_dim + model_dim / 8,
                    "] for kernel_id=",
                    selected_kernel_id,
                    " (",
                    opus_moe::stage2_a8w4_kid_name(selected_kernel_id),
                    ")");
    }
    else if(route_out_mode)
    {
        check_tensor(out,
                     "out",
                     2,
                     "[token * topk, model_dim]",
                     AITER_DTYPE_bf16,
                     "bf16");
        AITER_CHECK(out.size(0) == expected_output_rows && out.size(1) == model_dim,
                    "BF16 route-out shape must be [",
                    expected_output_rows,
                    ", ",
                    model_dim,
                    "] for kernel_id=",
                    selected_kernel_id,
                    " (",
                    opus_moe::stage2_a8w4_kid_name(selected_kernel_id),
                    ")");
    }
    else
    {
        check_tensor(out, "out", 2, "[token, model_dim]", AITER_DTYPE_bf16, "bf16");
        AITER_CHECK(out.size(0) == expected_output_rows && out.size(1) == model_dim,
                    "out shape must be [",
                    expected_output_rows,
                    ", ",
                    model_dim,
                    "] for kernel_id=",
                    selected_kernel_id,
                    " (",
                    opus_moe::stage2_a8w4_kid_name(selected_kernel_id),
                    ")");
    }
}

} // namespace

void opus_moe_stage2_route_reduce_fwd(aiter_tensor_t& inter_states,
                                      aiter_tensor_t& w2,
                                      aiter_tensor_t& sorted_token_ids,
                                      std::optional<aiter_tensor_t> sorted_weights,
                                      aiter_tensor_t& sorted_expert_ids,
                                      aiter_tensor_t& num_valid_ids,
                                      aiter_tensor_t& route_out,
                                      aiter_tensor_t& out,
                                      int block_m,
                                      int kernel_id)
{
    check_tensor(
        inter_states, "inter_states", 3, "[token, topk, inter_dim]", AITER_DTYPE_bf16, "bf16");
    check_tensor(w2, "w2", 3, "[expert, model_dim, inter_dim]", AITER_DTYPE_bf16, "bf16");
    check_tensor(out, "out", 2, "[output_rows, model_dim]", AITER_DTYPE_bf16, "bf16");
    check_tensor(route_out, "route_out", 2, "[route, model_dim]", AITER_DTYPE_bf16, "bf16");
    check_i32_metadata(sorted_token_ids, "sorted_token_ids", false);
    check_i32_metadata(sorted_expert_ids, "sorted_expert_ids", true);
    check_i32_metadata(num_valid_ids, "num_valid_ids", true);
    check_sorted_weights(sorted_weights);
    check_same_device(inter_states, "inter_states", w2, "w2");
    check_same_device(inter_states, "inter_states", sorted_token_ids, "sorted_token_ids");
    check_same_device(inter_states, "inter_states", sorted_expert_ids, "sorted_expert_ids");
    check_same_device(inter_states, "inter_states", num_valid_ids, "num_valid_ids");
    check_same_device(inter_states, "inter_states", route_out, "route_out");
    check_same_device(inter_states, "inter_states", out, "out");
    if(sorted_weights.has_value())
        check_same_device(inter_states, "inter_states", *sorted_weights, "sorted_weights");

    const int token_num = static_cast<int>(inter_states.size(0));
    const int actual_topk = static_cast<int>(inter_states.size(1));
    const int inter_dim = static_cast<int>(inter_states.size(2));
    const int num_experts = static_cast<int>(w2.size(0));
    const int model_dim = static_cast<int>(w2.size(1));
    const int route_rows = token_num * actual_topk;

    AITER_CHECK(w2.size(2) == inter_dim,
                "w2 inter_dim mismatch, got w2.size(2)=",
                w2.size(2),
                " inter_states.size(2)=",
                inter_dim);
    AITER_CHECK(out.size(0) == token_num && out.size(1) == model_dim,
                "out shape must be [token_num, model_dim]");
    AITER_CHECK(route_out.size(0) >= route_rows && route_out.size(1) == model_dim,
                "route_out shape must be at least [token_num * topk, model_dim]");
    AITER_CHECK(block_m > 0, "block_m must be positive");

    const int selected_kernel_id = select_bf16_kernel_id(kernel_id);
    if(token_num == 0 || model_dim == 0 || inter_dim == 0)
        return;

    opus_moe_stage2_bf16_kargs decode_kargs{};
    decode_kargs.inter_states = reinterpret_cast<const hip_bfloat16*>(inter_states.data_ptr());
    decode_kargs.w2 = reinterpret_cast<const hip_bfloat16*>(w2.data_ptr());
    decode_kargs.sorted_token_ids = reinterpret_cast<const int32_t*>(sorted_token_ids.data_ptr());
    decode_kargs.sorted_weights = sorted_weights.has_value()
                                      ? reinterpret_cast<const float*>(sorted_weights->data_ptr())
                                      : nullptr;
    decode_kargs.sorted_expert_ids =
        reinterpret_cast<const int32_t*>(sorted_expert_ids.data_ptr());
    decode_kargs.num_valid_ids = reinterpret_cast<const int32_t*>(num_valid_ids.data_ptr());
    decode_kargs.route_out_bf16 = reinterpret_cast<hip_bfloat16*>(route_out.data_ptr());
    decode_kargs.token_num = token_num;
    decode_kargs.topk = actual_topk;
    decode_kargs.num_experts = num_experts;
    decode_kargs.model_dim = model_dim;
    decode_kargs.inter_dim = inter_dim;
    decode_kargs.block_m = block_m;
    decode_kargs.stride_a_t = inter_states.stride(0);
    decode_kargs.stride_a_k = inter_states.stride(1);
    decode_kargs.stride_w_e = w2.stride(0);
    decode_kargs.stride_w_h = w2.stride(1);
    decode_kargs.stride_route_out_t = route_out.stride(0);

    opus_moe_stage2_route_reduce_kargs reduce_kargs{};
    reduce_kargs.route_out = reinterpret_cast<const uint8_t*>(route_out.data_ptr());
    reduce_kargs.out_bf16 = reinterpret_cast<hip_bfloat16*>(out.data_ptr());
    reduce_kargs.token_num = token_num;
    reduce_kargs.topk = actual_topk;
    reduce_kargs.model_dim = model_dim;
    reduce_kargs.stride_o_t = out.stride(0);
    reduce_kargs.stride_route_out_t = route_out.stride(0);
    reduce_kargs.route_out_fp8 = 0;
    reduce_kargs.route_out_row_bytes = 0;

    HipDeviceGuard guard(inter_states.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    const int sorted_blocks =
        active_sorted_block_upper_bound(sorted_expert_ids, token_num, actual_topk);
    auto launcher = opus_moe_stage2_bf16_tune_dispatch(selected_kernel_id);
    launcher(decode_kargs, sorted_blocks, stream);
    HIP_CALL_LAUNCH(hipGetLastError());

    opus_moe_stage2_reduce_token_slot_route_output_launch_gfx950(
        reduce_kargs, stream, kOpusMoeStage2RouteOutputReduceBf16BlockN);
    HIP_CALL_LAUNCH(hipGetLastError());
}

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
    int actual_topk,
    int block_m,
    int kernel_id,
    int inter_dim_pad,
    std::optional<aiter_tensor_t> bias2)
{
    const bool inter_states_sorted = inter_states.dim() == 2;
    check_tensor(inter_states,
                 "inter_states",
                 inter_states_sorted ? 2 : 3,
                 inter_states_sorted ? "[sorted_row, inter_dim]" :
                                       "[token, topk, packed_inter_dim]",
                 AITER_DTYPE_fp8,
                 "fp8");
    check_tensor(
        w2, "w2", 3, "[expert, model_dim, packed_inter_dim]", AITER_DTYPE_fp4x2, "fp4x2");
    check_tensor(
        a2_scale, "a2_scale", 2, "[route, scale_cols]", AITER_DTYPE_fp8_e8m0, "fp8_e8m0");
    check_tensor(w2_scale,
                 "w2_scale",
                 2,
                 "[expert * model_dim, scale_cols]",
                 AITER_DTYPE_fp8_e8m0,
                 "fp8_e8m0");
    check_i32_metadata(sorted_token_ids, "sorted_token_ids", false);
    check_i32_metadata(sorted_expert_ids, "sorted_expert_ids", true);
    check_i32_metadata(num_valid_ids, "num_valid_ids", true);
    check_sorted_weights(sorted_weights);
    check_same_device(inter_states, "inter_states", w2, "w2");
    check_same_device(inter_states, "inter_states", a2_scale, "a2_scale");
    check_same_device(inter_states, "inter_states", w2_scale, "w2_scale");
    check_same_device(inter_states, "inter_states", sorted_token_ids, "sorted_token_ids");
    check_same_device(inter_states, "inter_states", sorted_expert_ids, "sorted_expert_ids");
    check_same_device(inter_states, "inter_states", num_valid_ids, "num_valid_ids");
    check_same_device(inter_states, "inter_states", out, "out");
    if(sorted_weights.has_value())
        check_same_device(inter_states, "inter_states", *sorted_weights, "sorted_weights");

    const int logical_inter_dim = static_cast<int>(
        inter_states_sorted ? inter_states.size(1) : inter_states.size(2));
    const int effective_inter_dim = logical_inter_dim - inter_dim_pad;
    const int num_experts = static_cast<int>(w2.size(0));
    const int model_dim = static_cast<int>(w2.size(1));
    const int packed_inter_dim = static_cast<int>(w2.size(2));
    const int sorted_blocks =
        active_sorted_block_upper_bound(sorted_expert_ids, token_num, actual_topk);
    const int packed_k_tile_width =
        opus_moe::kStage2A8W4DecodeBKLogical /
        opus_moe::kStage2A8W4DecodeFp4ValuesPerByte;

    AITER_CHECK(actual_topk > 0,
                "Opus A8W4 stage2 requires positive topk, got ",
                actual_topk);
    AITER_CHECK(model_dim > 0,
                "Opus A8W4 stage2 requires positive model_dim, got ",
                model_dim);
    AITER_CHECK(num_experts > 0,
                "Opus A8W4 stage2 requires positive experts, got ",
                num_experts);
    AITER_CHECK(inter_dim_pad >= 0 && logical_inter_dim > inter_dim_pad,
                "Opus A8W4 stage2 requires 0 <= inter_dim_pad < logical_inter_dim, got "
                "logical_inter_dim=",
                logical_inter_dim,
                " inter_dim_pad=",
                inter_dim_pad);
    AITER_CHECK(opus_moe::stage2_a8w4_effective_inter_dim_is_supported(effective_inter_dim),
                "Opus A8W4 stage2 effective_inter_dim must be at least ",
                2 * packed_k_tile_width,
                " and divisible by ",
                packed_k_tile_width,
                ", got ",
                effective_inter_dim);

    const int selected_kernel_id = select_a8w4_kernel_id(kernel_id, block_m);
    const int kernel_block_n = opus_moe::stage2_a8w4_kid_block_n(selected_kernel_id);
    const int expected_scale_cols =
        (((effective_inter_dim / packed_k_tile_width) + 1) / 2) *
        opus_moe::kStage2A8W4DecodeScaleGroupsPerRowPack;

    AITER_CHECK(kernel_block_n > 0 && model_dim % kernel_block_n == 0,
                "Opus A8W4 stage2 kernel_id=",
                selected_kernel_id,
                " (",
                opus_moe::stage2_a8w4_kid_name(selected_kernel_id),
                ") requires model_dim to be a multiple of block_n=",
                kernel_block_n,
                ", got ",
                model_dim);
    AITER_CHECK(packed_inter_dim ==
                    logical_inter_dim / opus_moe::kStage2A8W4DecodeFp4ValuesPerByte,
                "w2 packed inter_dim mismatch, expected ",
                logical_inter_dim / opus_moe::kStage2A8W4DecodeFp4ValuesPerByte,
                ", got ",
                packed_inter_dim);
    AITER_CHECK(a2_scale.size(0) >= sorted_token_ids.size(0) &&
                    a2_scale.size(1) >= expected_scale_cols,
                "a2_scale shape must cover sorted route rows and packed scale cols=",
                expected_scale_cols);
    AITER_CHECK(w2_scale.size(0) >= num_experts * model_dim &&
                    w2_scale.size(1) >= expected_scale_cols,
                "w2_scale shape must be at least [expert * model_dim, ",
                expected_scale_cols,
                "]");

    // Route-output kernels contain both BF16 and MXFP8 epilogues. Infer the
    // runtime path from the workspace dtype so callers can force the lossless
    // BF16 path without changing the tuned kid, sort block size, or schedule.
    const bool route_out_mode =
        opus_moe::stage2_a8w4_kid_uses_route_out(selected_kernel_id);
    const bool kid_route_out_fp8 =
        opus_moe::stage2_a8w4_kid_route_fp8(selected_kernel_id);
    const bool route_out_fp8 = route_out_mode && out.dtype() == AITER_DTYPE_u8;
    AITER_CHECK(!route_out_fp8 || kid_route_out_fp8,
                "uint8 MXFP8 route-out is only valid for an MXFP8 route-output kid; got ",
                opus_moe::stage2_a8w4_kid_name(selected_kernel_id));
    AITER_CHECK(!route_out_fp8 || model_dim % 8 == 0,
                "MXFP8 route-out requires model_dim to be a multiple of 8, got ",
                model_dim);
    check_a8w4_output_layout(
        out, selected_kernel_id, route_out_fp8, token_num, actual_topk, model_dim);
    AITER_CHECK(out.stride(1) == 1,
                "Opus A8W4 stage2 expects contiguous columns in out, got stride(1)=",
                out.stride(1));
    if(bias2.has_value())
    {
        check_tensor(*bias2, "bias2", 2, "[expert, model_dim]", AITER_DTYPE_fp32, "fp32");
        check_same_device(inter_states, "inter_states", *bias2, "bias2");
        AITER_CHECK(bias2->size(0) >= num_experts && bias2->size(1) >= model_dim &&
                        bias2->stride(1) == 1,
                    "Opus A8W4 stage2 bias2 must be contiguous-column [expert >= ",
                    num_experts,
                    ", model_dim >= ",
                    model_dim,
                    "], got [",
                    bias2->size(0),
                    ", ",
                    bias2->size(1),
                    "]");
    }
    if(token_num == 0 || model_dim == 0 || logical_inter_dim == 0)
        return;

    opus_moe_stage2_a8w4_kargs kargs{};
    kargs.inter_states_fp8 = reinterpret_cast<const uint8_t*>(inter_states.data_ptr());
    kargs.w2_fp4 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
    kargs.a2_scale_e8m0 = reinterpret_cast<const uint8_t*>(a2_scale.data_ptr());
    kargs.w2_scale_e8m0 = reinterpret_cast<const uint8_t*>(w2_scale.data_ptr());
    kargs.sorted_token_ids = reinterpret_cast<const int32_t*>(sorted_token_ids.data_ptr());
    kargs.sorted_weights = sorted_weights.has_value()
                               ? reinterpret_cast<const float*>(sorted_weights->data_ptr())
                               : nullptr;
    kargs.sorted_expert_ids =
        reinterpret_cast<const int32_t*>(sorted_expert_ids.data_ptr());
    kargs.num_valid_ids = reinterpret_cast<const int32_t*>(num_valid_ids.data_ptr());
    kargs.out_bf16 = reinterpret_cast<hip_bfloat16*>(out.data_ptr());
    kargs.stride_a_t = inter_states.stride(0);
    kargs.stride_a_k = inter_states_sorted ? 0 : inter_states.stride(1);
    kargs.stride_w_e = w2.stride(0);
    kargs.stride_w_h = w2.stride(1);
    kargs.stride_a_scale_route = a2_scale.stride(0);
    kargs.stride_w_scale_row = w2_scale.stride(0);
    kargs.stride_o_t = route_out_fp8 ? 0 : out.stride(0);
    kargs.k_tiles = effective_inter_dim / packed_k_tile_width;
    kargs.a_scale_words_per_row_pack = static_cast<int>(
        kargs.stride_a_scale_route *
        (2 * opus_moe::kStage2A8W4DecodeMfmaM) / sizeof(uint32_t));
    kargs.w_scale_words_per_row_pack = static_cast<int>(
        kargs.stride_w_scale_row *
        (2 * opus_moe::kStage2A8W4DecodeMfmaM) / sizeof(uint32_t));
    kargs.token_num = token_num;
    kargs.topk = actual_topk;
    kargs.num_experts = num_experts;
    kargs.model_dim = model_dim;
    kargs.sorted_blocks = sorted_blocks;
    kargs.sort_block_m = block_m;
    kargs.a_scale_rows = static_cast<int>(a2_scale.size(0));
    // Keep a runtime route-out guard: the MXFP8 path codegen is measurably more
    // stable than making route-out a pure compile-time else branch.
    kargs.route_out_fp8 = route_out_fp8 ? 1 : 0;
    kargs.route_out_row_bytes = route_out_fp8 ? out.stride(0) : 0;
    // A non-null bias2 selects the bias2 kernel instance of the same kid.
    kargs.bias2 = bias2.has_value()
                      ? reinterpret_cast<const float*>(bias2->data_ptr())
                      : nullptr;
    kargs.stride_bias2_e = bias2.has_value() ? bias2->stride(0) : 0;

    HipDeviceGuard guard(inter_states.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();

    opus_moe_stage2_a8w4_decode_dispatch_gfx950(
        selected_kernel_id, kargs, stream);
    HIP_CALL_LAUNCH(hipGetLastError());
}

void opus_moe_stage2_reduce_token_slot_route_output_fwd(aiter_tensor_t& route_out,
                                                        aiter_tensor_t& out,
                                                        int topk,
                                                        int block_n)
{
    // fp8 route_out is uint8-packed; bf16 route_out is bf16. Derive mode from dtype
    // (no OPUS_ROUTE_FP8 env): keeps reduce in sync with the decode kid that produced it.
    const int route_out_fp8 = (route_out.dtype() == AITER_DTYPE_u8) ? 1 : 0;
    check_tensor(out, "out", 2, "[token, model_dim]", AITER_DTYPE_bf16, "bf16");
    check_same_device(route_out, "route_out", out, "out");
    AITER_CHECK(topk > 0, "route_out reduce requires positive topk, got ", topk);
    const int token_num = static_cast<int>(out.size(0));
    const int actual_topk = topk;
    const int model_dim = static_cast<int>(out.size(1));
    if(!route_out_fp8)
    {
        check_tensor(route_out, "route_out", 3, "[token, topk, model_dim]",
                     AITER_DTYPE_bf16, "bf16");
        AITER_CHECK(route_out.size(0) == token_num && route_out.size(1) == actual_topk &&
                        route_out.size(2) == model_dim,
                    "bf16 route_out shape must be [",
                    token_num,
                    ", ",
                    actual_topk,
                    ", ",
                    model_dim,
                    "]");
        AITER_CHECK(route_out.stride(0) == route_out.stride(1) * topk,
                    "route_out must be contiguous over [token, topk] rows");
    }
    else
    {
        check_tensor(route_out,
                     "route_out",
                     2,
                     "[token * topk, model_dim + model_dim / 8]",
                     AITER_DTYPE_u8,
                     "uint8");
        AITER_CHECK(model_dim % 8 == 0,
                    "MXFP8 route_out reduce requires model_dim to be a multiple of 8, got ",
                    model_dim);
        const int64_t expected_rows = static_cast<int64_t>(token_num) * actual_topk;
        const int64_t expected_cols = static_cast<int64_t>(model_dim) + model_dim / 8;
        AITER_CHECK(route_out.size(0) == expected_rows && route_out.size(1) == expected_cols,
                    "MXFP8 route_out shape must be [",
                    expected_rows,
                    ", ",
                    expected_cols,
                    "], got [",
                    route_out.size(0),
                    ", ",
                    route_out.size(1),
                    "]");
        AITER_CHECK(route_out.stride(0) >= expected_cols,
                    "MXFP8 route_out row stride must cover model_dim + model_dim / 8 bytes");
    }
    if(token_num == 0 || model_dim == 0)
        return;

    opus_moe_stage2_route_reduce_kargs kargs{};
    kargs.route_out = reinterpret_cast<const uint8_t*>(route_out.data_ptr());
    kargs.out_bf16 = reinterpret_cast<hip_bfloat16*>(out.data_ptr());
    kargs.token_num = token_num;
    kargs.topk = actual_topk;
    kargs.model_dim = model_dim;
    kargs.stride_route_out_t = route_out_fp8 ? 0 : route_out.stride(1);
    kargs.stride_o_t = out.stride(0);
    kargs.route_out_fp8 = route_out_fp8;
    kargs.route_out_row_bytes = route_out_fp8 ? route_out.stride(0) : 0;

    HipDeviceGuard guard(route_out.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    opus_moe_stage2_reduce_token_slot_route_output_launch_gfx950(
        kargs, stream, block_n);
    HIP_CALL_LAUNCH(hipGetLastError());
}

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
    float situ_linear_beta)
{
    check_tensor(hidden_states,
                 "hidden_states",
                 2,
                 "[token, model_dim]",
                 AITER_DTYPE_fp8,
                 "fp8");
    check_tensor(
        w1, "w1", 3, "[expert, 2 * inter_dim, packed_model_dim]", AITER_DTYPE_fp4x2, "fp4x2");
    check_tensor(hidden_scale,
                 "hidden_scale",
                 2,
                 "[route, hidden_scale_cols]",
                 AITER_DTYPE_fp8_e8m0,
                 "fp8_e8m0");
    check_tensor(w1_scale,
                 "w1_scale",
                 2,
                 "[expert * 2 * inter_dim, hidden_scale_cols]",
                 AITER_DTYPE_fp8_e8m0,
                 "fp8_e8m0");
    if(bias.has_value())
        check_tensor(*bias, "bias", 2, "[expert, 2 * inter_dim]", AITER_DTYPE_fp32, "fp32");
    const bool output_sorted = out.dim() == 2;
    check_tensor(out,
                 "out",
                 output_sorted ? 2 : 3,
                 output_sorted ? "[sorted_row, inter_dim]" : "[token, topk, inter_dim]",
                 AITER_DTYPE_fp8,
                 "fp8");
    check_tensor(out_scale,
                 "out_scale",
                 2,
                 "[sorted_route_rows_padded, output_scale_cols_padded]",
                 AITER_DTYPE_fp8_e8m0,
                 "fp8_e8m0");
    check_i32_metadata(sorted_token_ids, "sorted_token_ids", false);
    check_i32_metadata(sorted_expert_ids, "sorted_expert_ids", true);
    check_i32_metadata(num_valid_ids, "num_valid_ids", true);
    if(bias.has_value())
        check_same_device(hidden_states, "hidden_states", *bias, "bias");

    const int token_num = static_cast<int>(hidden_states.size(0));
    const int model_dim = static_cast<int>(hidden_states.size(1));
    const int num_experts = static_cast<int>(w1.size(0));
    const int gate_up_dim = static_cast<int>(w1.size(1));
    const int packed_model_dim = static_cast<int>(w1.size(2));
    const int inter_dim =
        static_cast<int>(output_sorted ? out.size(1) : out.size(2));
    const int sorted_blocks =
        active_sorted_block_upper_bound(sorted_expert_ids, token_num, topk);
    const int effective_inter_dim = inter_dim - inter_dim_pad;
    const int kernel_id = opus_moe::stage1_a8w4_kid_from_name(kernelName.c_str());
    const ActivationType activation_type = static_cast<ActivationType>(activation);
    AITER_CHECK(activation_type == ActivationType::Silu ||
                    activation_type == ActivationType::Swiglu ||
                    activation_type == ActivationType::Situv2,
                "Opus A8W4 stage1 activation must be Silu (0), Swiglu (2), or "
                "Situv2 (3), got ",
                activation);
    AITER_CHECK(swiglu_limit > 0.0f, "swiglu_limit must be positive");
    if(activation_type == ActivationType::Situv2)
    {
        AITER_CHECK(situ_beta > 0.0f, "situ_beta must be positive");
        AITER_CHECK(situ_linear_beta > 0.0f, "situ_linear_beta must be positive");
    }
    AITER_CHECK(kernel_id != opus_moe::kStage1A8W4KidInvalid,
                "Invalid Opus A8W4 stage1 kernel name: ",
                kernelName);

    const int expected_block_m = opus_moe::stage1_a8w4_kid_sort_block_m(kernel_id);
    AITER_CHECK(block_m == expected_block_m,
                "Opus A8W4 stage1 kernel_id=",
                kernel_id,
                " (",
                opus_moe::stage1_a8w4_kid_name(kernel_id),
                ") expects sorted block_m=",
                expected_block_m,
                ", got ",
                block_m);
    constexpr int scale_group = opus_moe::stage1_a8w4::kScaleGroupLogicalK;
    constexpr int mfma_k = opus_moe::stage1_a8w4::kMfmaK;
    AITER_CHECK(opus_moe::stage1_a8w4_kid_supports_shape(
                    kernel_id, model_dim, inter_dim, inter_dim_pad),
                "Opus A8W4 stage1 kernel_id=",
                kernel_id,
                " (",
                opus_moe::stage1_a8w4_kid_name(kernel_id),
                ") does not support shape model_dim=",
                model_dim,
                " inter_dim=",
                inter_dim,
                " inter_dim_pad=",
                inter_dim_pad,
                " effective_inter_dim=",
                effective_inter_dim);
    const int hidden_scale_cols = model_dim / scale_group;
    const int out_scale_cols = inter_dim / scale_group;
    const int k_steps = model_dim / mfma_k;
    AITER_CHECK(gate_up_dim == 2 * inter_dim,
                "w1.size(1) must equal 2 * inter_dim, got ",
                gate_up_dim,
                " vs ",
                2 * inter_dim);
    AITER_CHECK(packed_model_dim == model_dim / opus_moe::stage1_a8w4::kFp4ValuesPerByte,
                "w1 packed model dim mismatch, expected ",
                model_dim / opus_moe::stage1_a8w4::kFp4ValuesPerByte,
                ", got ",
                packed_model_dim);
    if(!output_sorted)
        AITER_CHECK(out.size(0) == token_num,
                    "out token dimension must match hidden_states token dimension");
    AITER_CHECK(hidden_scale.size(1) >= hidden_scale_cols,
                "hidden_scale second dimension must cover model_dim / ",
                scale_group);
    AITER_CHECK(w1_scale.size(0) >= num_experts * gate_up_dim &&
                    w1_scale.size(1) >= hidden_scale_cols,
                "w1_scale shape must be at least [expert * 2 * inter_dim, model_dim / ",
                scale_group,
                "]");
    if(bias.has_value())
    {
        AITER_CHECK(bias->size(0) >= num_experts && bias->size(1) >= gate_up_dim,
                    "bias shape must be at least [expert, 2 * inter_dim]");
    }
    AITER_CHECK(out_scale.size(0) >= sorted_blocks * block_m &&
                    out_scale.size(1) >= out_scale_cols,
                "out_scale shape must cover sorted_blocks * block_m rows and inter_dim / ",
                scale_group,
                " columns");

    opus_moe::stage1_a8w4::OpusMoeStage1A8W4Kargs kargs{};
    kargs.hidden_fp8 = reinterpret_cast<const uint8_t*>(hidden_states.data_ptr());
    kargs.w1_fp4 = reinterpret_cast<const uint8_t*>(w1.data_ptr());
    kargs.hidden_scale_e8m0 = reinterpret_cast<const uint8_t*>(hidden_scale.data_ptr());
    kargs.w1_scale_e8m0 = reinterpret_cast<const uint8_t*>(w1_scale.data_ptr());
    kargs.w1_bias =
        bias.has_value() ? reinterpret_cast<const float*>(bias->data_ptr()) : nullptr;
    kargs.sorted_token_ids = reinterpret_cast<const int32_t*>(sorted_token_ids.data_ptr());
    kargs.sorted_expert_ids =
        reinterpret_cast<const int32_t*>(sorted_expert_ids.data_ptr());
    kargs.num_valid_ids = reinterpret_cast<const int32_t*>(num_valid_ids.data_ptr());
    kargs.inter_states_fp8 = reinterpret_cast<uint8_t*>(out.data_ptr());
    kargs.inter_states_scale_e8m0 = reinterpret_cast<uint8_t*>(out_scale.data_ptr());
    kargs.stride_hidden_t = hidden_states.stride(0);
    kargs.stride_w1_e = w1.stride(0);
    kargs.stride_w1_bias_e = bias.has_value() ? bias->stride(0) : 0;
    kargs.stride_out_t = out.stride(0);
    kargs.stride_out_k = output_sorted ? 0 : out.stride(1);
    kargs.stride_out_scale_route = out_scale.stride(0);
    kargs.token_num = token_num;
    kargs.topk = topk;
    kargs.num_experts = num_experts;
    kargs.inter_dim = inter_dim;
    kargs.hidden_scale_cols = hidden_scale_cols;
    kargs.k_steps = k_steps;
    kargs.activation = activation_type;
    kargs.swiglu_limit = swiglu_limit;
    kargs.situ_beta = situ_beta;
    kargs.situ_linear_beta = situ_linear_beta;

    // Byte extent per global tensor (1-byte dtypes: size(0)*stride(0)) -> make_gmem bounds check.
    kargs.hidden_size_bytes = checked_u32_extent_bytes(hidden_states, "hidden_states");
    kargs.w1_size_bytes = checked_u32_extent_bytes(w1, "w1");
    kargs.hidden_scale_size_bytes =
        checked_u32_extent_bytes(hidden_scale, "hidden_scale");
    kargs.w1_scale_size_bytes = checked_u32_extent_bytes(w1_scale, "w1_scale");
    kargs.out_size_bytes = checked_u32_extent_bytes(out, "out");
    kargs.out_scale_size_bytes = checked_u32_extent_bytes(out_scale, "out_scale");

    HipDeviceGuard guard(hidden_states.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    opus_moe::stage1_a8w4::dispatch(
        kernel_id, effective_inter_dim, sorted_blocks, kargs, stream);
    HIP_CALL_LAUNCH(hipGetLastError());
}
