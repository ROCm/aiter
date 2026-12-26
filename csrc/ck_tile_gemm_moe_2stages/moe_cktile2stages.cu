// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "moe_cktile2stages_common.cuh"
#include "moe_cktile2stages_lookup.h"
#include "moe_cktile2stages_manifest_common.h"
#include "moe_cktile2stages_name_dispatch.h"
#include "py_itfs_common.h"
#include "moe_cktile2stages_heuristic_dispatch_common.h"
#include "aiter_enum.h"
#include <cmath>

template <typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename CDataType,
          int stage = 1>
MoeKernel
moe_dispatch(int M, int N, int K, int block_m, int activation, bool has_bias, bool split_k)
{
    // For a given shape, either find the best kernel via lookup or heuristic.
    // For many small M shapes, we bucket them to the next largest kernel.
    // This is fine since kernels are padded anyway.

    // static const auto lookup = [&]
    // {
    //   return RowwiseKernelMap{GENERATE_LOOKUP_TABLE(ABDataType, AccDataType, CDataType)};
    // }();

    // // First check if this shape(M,N,K) is available in the direct lookup.
    // auto it = lookup.find({M, N, K});
    // // If we found an optimal kernel, use it.
    // if (it != lookup.end())
    // {
    //   return it->second;
    // }

    // int padded_m = M;
    // if (M > 1 && M <= 16)
    // {
    //   padded_m = 16;
    // }
    // else if (M <= 16384)
    // {
    //   padded_m = nextPow2(M);
    // }
    // else if (M <= 20480)
    // {
    //   padded_m = 20480;
    // }
    // // Second check if this shape(padded_m,N,K) is available in the direct lookup.
    // it = lookup.find({padded_m, N, K});
    // // If we found an optimal kernel, use it.
    // if (it != lookup.end())
    // {
    //   return it->second;
    // }
    // Otherwise, use heuristics.
    if(split_k)
    {
        if(activation == 2 && has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      true,
                                                      true>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      true,
                                                      true>::dispatch(M, N, K, block_m);
            }
        }
        else if(activation == 2 && !has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      false,
                                                      true>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      false,
                                                      true>::dispatch(M, N, K, block_m);
            }
        }
        else if(activation == 0 && has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      true,
                                                      true>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      true,
                                                      true>::dispatch(M, N, K, block_m);
            }
        }
        else if(activation == 0 && !has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      false,
                                                      true>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      false,
                                                      true>::dispatch(M, N, K, block_m);
            }
        }
    }
    else
    {
        if(activation == 2 && has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      true,
                                                      false>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      true,
                                                      false>::dispatch(M, N, K, block_m);
            }
        }
        else if(activation == 2 && !has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      false,
                                                      false>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      2,
                                                      false,
                                                      false>::dispatch(M, N, K, block_m);
            }
        }
        else if(activation == 0 && has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      true,
                                                      false>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      true,
                                                      false>::dispatch(M, N, K, block_m);
            }
        }
        else if(activation == 0 && !has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      false,
                                                      false>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      0,
                                                      false,
                                                      false>::dispatch(M, N, K, block_m);
            }
        }
        else if(activation == static_cast<int>(ActivationType::Relu2) && !has_bias)
        {
            if(stage == 1)
            {
                return moe_gemm1_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      3,
                                                      false,
                                                      false>::dispatch(M, N, K, block_m);
            }
            else
            {
                return moe_gemm2_heuristic_dispatcher<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      CDataType,
                                                      3,
                                                      false,
                                                      false>::dispatch(M, N, K, block_m);
            }
        }
    }
    TORCH_CHECK(false,
	            "moe_dispatch: unsupported (activation=", activation,
	            ", has_bias=", has_bias, ", split_k=", split_k,
	            ") combination \u2014 no generated kernel instance covers this case");
}

torch::Tensor cktile_moe_gemm1(torch::Tensor& XQ,
                               torch::Tensor& WQ,
                               torch::Tensor& Y,
                               torch::Tensor& sorted_ids,
                               torch::Tensor& sorted_expert_ids,
                               torch::Tensor& max_token_ids,
                               int topk,
                               std::optional<int> n_padded_zeros,
                               std::optional<int> k_padded_zeros,
                               std::optional<torch::Tensor> topk_weight,
                               std::optional<torch::Tensor> x_scale,
                               std::optional<torch::Tensor> w_scale,
                               std::optional<torch::Tensor> exp_bias,
                               std::optional<int> activation,
                               std::optional<int> block_m,
                               std::optional<int> split_k,
                               std::string kernel_name)
{
    TORCH_CHECK(Y.dtype() == at::ScalarType::BFloat16 || Y.dtype() == at::ScalarType::Half ||
                    Y.dtype() == at::ScalarType::Float,
                "Out dtype only support BFloat16/Float16/Float32!");
    if(exp_bias.has_value())
    {
        TORCH_CHECK(exp_bias.value().dtype() == at::ScalarType::Float,
                    "CK-Tile MoE stage1 expects fp32 bias.");
    }
    if(x_scale.has_value() && w_scale.has_value())
    {
        TORCH_CHECK(x_scale.value().dtype() == w_scale.value().dtype(),
                    "Scales should have the same dtype!");
    }
    int64_t token = XQ.size(0);
    int M         = std::min(sorted_ids.size(0), token * topk * block_m.value());
    int N         = WQ.size(1);
    int K         = XQ.size(-1);
    int MPerBlock = block_m.has_value() ? block_m.value() : 32;

    bool has_bias = exp_bias.has_value();
    int act_op    = activation.has_value() ? activation.value() : -1;
    int k_batch   = split_k.has_value() ? split_k.value() : 1;
    // The output width picks the kernel kind: N wide is the raw gate|up split-k
    // workspace (also at k_batch == 1), N/2 is the fused gate/up epilogue.
    // Relu2 is non-gated, so its N-wide output is not split-k.
    const bool gate_only = act_op == static_cast<int>(ActivationType::Relu2);
    TORCH_CHECK(Y.size(-1) == N || (!gate_only && 2 * Y.size(-1) == N),
                "cktile_moe_gemm1: Y.size(-1)=",
                Y.size(-1),
                gate_only ? " must be N="
                          : " must be N (split-k workspace) or N/2 (gate/up) for N=",
                N);
    const bool split_k_kind = !gate_only && Y.size(-1) == N;
    TORCH_CHECK(k_batch == 1 || !gate_only,
                "cktile_moe_gemm1: Relu2 (gate-only) has no split-k kernel, got k_batch=",
                k_batch);
    TORCH_CHECK(k_batch == 1 || split_k_kind,
                "cktile_moe_gemm1: k_batch=",
                k_batch,
                " needs the N-wide split-k workspace (N=",
                N,
                "), got Y.size(-1)=",
                Y.size(-1));
    // The pipeline skips the k_padded_zeros tail in every split, not only the last.
    TORCH_CHECK(k_batch == 1 || k_padded_zeros.value_or(0) == 0,
                "cktile_moe_gemm1: k_batch=",
                k_batch,
                " drops K data with k_padded_zeros=",
                k_padded_zeros.value_or(0));
    // An FP32 Y is the split-k workspace that the k_batch partials are summed in.
    TORCH_CHECK(Y.dtype() != at::ScalarType::Float ||
                    (split_k_kind && XQ.dtype() == at::ScalarType::BFloat16),
                "cktile_moe_gemm1: an FP32 Y must be the N-wide split-k workspace of BF16 "
                "activations, got XQ dtype ",
                XQ.dtype(),
                " and Y.size(-1)=",
                Y.size(-1),
                " for N=",
                N);

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(device_of(Y));

    // Name-based dispatch: look up kernel by name directly
    if(!kernel_name.empty())
    {
        // The name lookup holds the BF16-output instances only.
        TORCH_CHECK(Y.dtype() != at::ScalarType::Float,
                    "cktile_moe_gemm1: kernel ",
                    kernel_name,
                    " writes BF16; an FP32 split-k workspace takes the heuristic kernel");
        TORCH_CHECK((kernel_name.find("SplitK") != std::string::npos) == split_k_kind,
                    "cktile_moe_gemm1: kernel ",
                    kernel_name,
                    " does not match Y.size(-1)=",
                    Y.size(-1),
                    " (N=",
                    N,
                    ")");
        const auto& nlookup = get_cktile_name_lookup();
        auto it             = nlookup.find(kernel_name);
        if(it != nlookup.end())
        {
            return it->second(XQ,
                              WQ,
                              Y,
                              sorted_ids,
                              sorted_expert_ids,
                              max_token_ids,
                              topk,
                              n_padded_zeros,
                              k_padded_zeros,
                              topk_weight,
                              x_scale,
                              w_scale,
                              exp_bias,
                              act_op,
                              k_batch);
        }
        TORCH_CHECK(false, "CKTile kernel not found: ", kernel_name);
    }
    // if (!XQ || !WQ || !sorted_ids || !sorted_expert_ids || !max_token_ids || !topk_weight)
    // {
    //     std::cerr << "detect null ptr !" << std::endl;
    //     return;
    // }

    if(XQ.dtype() == torch_fp8)
    {
        //     if (Y.dtype() == at::ScalarType::Half)
        //     {
        //        moe_dispatch<fp8, fp8, float, fp16, 1>(M, N, K, MPerBlock)(XQ, WQ, Y, sorted_ids,
        //        sorted_expert_ids, max_token_ids, topk, topk_weight, x_scale, w_scale, exp_bias);
        //     }
        // if (Y.dtype() == at::ScalarType::BFloat16)
        // {
        //     moe_dispatch<fp8, fp8, float, bf16, 1>(M, N, K, MPerBlock)(XQ, WQ, Y, sorted_ids,
        //     sorted_expert_ids, max_token_ids, topk, topk_weight, x_scale, w_scale, exp_bias);
        // }
        if(WQ.dtype() == torch_fp4x2 && Y.dtype() == at::ScalarType::BFloat16)
        {
            moe_dispatch<fp8, pk_fp4, float, bf16, 1>(
                M, N, K, MPerBlock, act_op, has_bias, split_k_kind)(XQ,
                                                                    WQ,
                                                                    Y,
                                                                    sorted_ids,
                                                                    sorted_expert_ids,
                                                                    max_token_ids,
                                                                    topk,
                                                                    n_padded_zeros,
                                                                    k_padded_zeros,
                                                                    topk_weight,
                                                                    x_scale,
                                                                    w_scale,
                                                                    exp_bias,
                                                                    act_op,
                                                                    k_batch);
        }
    }
    else if((XQ.dtype() == at::ScalarType::BFloat16 || XQ.dtype() == at::ScalarType::Half) &&
            (WQ.dtype() == torch_fp4x2)) // a16w4
    {
        // if (Y.dtype() == at::ScalarType::Half)
        // {
        //    moe_dispatch<fp16, pk_fp4, float, fp16, 1>(M, N, K, MPerBlock)(XQ, WQ, Y, sorted_ids,
        //    sorted_expert_ids, max_token_ids, topk, topk_weight, x_scale, w_scale, exp_bias);
        // }
        if(Y.dtype() == at::ScalarType::BFloat16)
        {
            moe_dispatch<bf16, pk_fp4, float, bf16, 1>(
                M, N, K, MPerBlock, act_op, has_bias, split_k_kind)(XQ,
                                                                    WQ,
                                                                    Y,
                                                                    sorted_ids,
                                                                    sorted_expert_ids,
                                                                    max_token_ids,
                                                                    topk,
                                                                    n_padded_zeros,
                                                                    k_padded_zeros,
                                                                    topk_weight,
                                                                    x_scale,
                                                                    w_scale,
                                                                    exp_bias,
                                                                    act_op,
                                                                    k_batch);
        }
        else if(Y.dtype() == at::ScalarType::Float)
        {
            moe_dispatch<bf16, pk_fp4, float, float, 1>(
                M, N, K, MPerBlock, act_op, has_bias, split_k_kind)(XQ,
                                                                    WQ,
                                                                    Y,
                                                                    sorted_ids,
                                                                    sorted_expert_ids,
                                                                    max_token_ids,
                                                                    topk,
                                                                    n_padded_zeros,
                                                                    k_padded_zeros,
                                                                    topk_weight,
                                                                    x_scale,
                                                                    w_scale,
                                                                    exp_bias,
                                                                    act_op,
                                                                    k_batch);
        }
    }
    else
    {
        TORCH_CHECK(false, "Unsupported scales/output dtype!");
    }
    return Y;
}

torch::Tensor cktile_moe_gemm2(torch::Tensor& XQ,
                               torch::Tensor& WQ,
                               torch::Tensor& Y,
                               torch::Tensor& sorted_ids,
                               torch::Tensor& sorted_expert_ids,
                               torch::Tensor& max_token_ids,
                               int topk,
                               std::optional<int> n_padded_zeros,
                               std::optional<int> k_padded_zeros,
                               std::optional<torch::Tensor> topk_weight,
                               std::optional<torch::Tensor> x_scale,
                               std::optional<torch::Tensor> w_scale,
                               std::optional<torch::Tensor> exp_bias,
                               std::optional<int> activation,
                               std::optional<int> block_m,
                               std::optional<int> split_k,
                               std::string kernel_name)
{
    TORCH_CHECK(Y.dtype() == at::ScalarType::BFloat16 || Y.dtype() == at::ScalarType::Half,
                "Out dtype only support BFloat16/Float16!");
    if(exp_bias.has_value())
    {
        TORCH_CHECK(exp_bias.value().dtype() == at::ScalarType::Float,
                    "CK-Tile MoE stage2 expects fp32 bias.");
    }
    int64_t token = XQ.size(0);
    int MPerBlock = block_m.has_value() ? block_m.value() : 32;
    int M         = std::min(sorted_ids.size(0), token * topk * MPerBlock);
    int N         = WQ.size(1);
    int K         = XQ.size(-1);

    bool has_bias = exp_bias.has_value();
    int act_op    = activation.has_value() ? activation.value() : -1;
    int k_batch   = split_k.has_value() ? split_k.value() : 1;
    // moe_gemm checks the per-split K of gemm1 only.
    TORCH_CHECK(k_batch == 1, "cktile_moe_gemm2: split-k is not supported, got k_batch=", k_batch);

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(device_of(Y));

    // Name-based dispatch: look up kernel by name directly
    if(!kernel_name.empty())
    {
        const auto& nlookup = get_cktile_name_lookup();
        auto it             = nlookup.find(kernel_name);
        if(it != nlookup.end())
        {
            return it->second(XQ,
                              WQ,
                              Y,
                              sorted_ids,
                              sorted_expert_ids,
                              max_token_ids,
                              topk,
                              n_padded_zeros,
                              k_padded_zeros,
                              topk_weight,
                              x_scale,
                              w_scale,
                              exp_bias,
                              act_op,
                              k_batch);
        }
        TORCH_CHECK(false, "CKTile kernel not found: ", kernel_name);
    }
    // if (!XQ. || !WQ || !sorted_ids || !sorted_expert_ids || !max_token_ids || !topk_weight)
    // {
    //     std::cerr << "detect null ptr !" << std::endl;
    //     return;
    // }

    if(XQ.dtype() == torch_fp8)
    {
        //     if (Y.dtype() == at::ScalarType::Half)
        //     {
        //        moe_dispatch<fp8, fp8, float, fp16, 2>(M, N, K, MPerBlock)(XQ, WQ, Y, sorted_ids,
        //        sorted_expert_ids, max_token_ids, topk, topk_weight, x_scale, w_scale, exp_bias);
        //     }
        // if (Y.dtype() == at::ScalarType::BFloat16)
        // {
        //     moe_dispatch<fp8, fp8, float, bf16, 2>(M, N, K, MPerBlock)(XQ, WQ, Y, sorted_ids,
        //     sorted_expert_ids, max_token_ids, topk, topk_weight, x_scale, w_scale, exp_bias);
        // }
        if(WQ.dtype() == torch_fp4x2 && Y.dtype() == at::ScalarType::BFloat16)
        {
            moe_dispatch<fp8, pk_fp4, float, bf16, 2>(
                M, N, K, MPerBlock, act_op, has_bias, k_batch > 1)(XQ,
                                                                   WQ,
                                                                   Y,
                                                                   sorted_ids,
                                                                   sorted_expert_ids,
                                                                   max_token_ids,
                                                                   topk,
                                                                   n_padded_zeros,
                                                                   k_padded_zeros,
                                                                   topk_weight,
                                                                   x_scale,
                                                                   w_scale,
                                                                   exp_bias,
                                                                   act_op,
                                                                   k_batch);
        }
    }
    else if((XQ.dtype() == at::ScalarType::BFloat16 || XQ.dtype() == at::ScalarType::Half) &&
            (WQ.dtype() == torch_fp4x2)) // a16w4
    {
        // if (Y.dtype() == at::ScalarType::Half)
        // {
        //    moe_dispatch<fp16, pk_fp4, float, fp16, 2>(M, N, K, MPerBlock)(XQ, WQ, Y, sorted_ids,
        //    sorted_expert_ids, max_token_ids, topk, topk_weight, x_scale, w_scale, exp_bias);
        // }
        if(Y.dtype() == at::ScalarType::BFloat16)
        {
            moe_dispatch<bf16, pk_fp4, float, bf16, 2>(
                M, N, K, MPerBlock, act_op, has_bias, k_batch > 1)(XQ,
                                                                   WQ,
                                                                   Y,
                                                                   sorted_ids,
                                                                   sorted_expert_ids,
                                                                   max_token_ids,
                                                                   topk,
                                                                   n_padded_zeros,
                                                                   k_padded_zeros,
                                                                   topk_weight,
                                                                   x_scale,
                                                                   w_scale,
                                                                   exp_bias,
                                                                   act_op,
                                                                   k_batch);
        }
    }
    else
    {
        TORCH_CHECK(false, "Unsupported scales/output dtype!");
    }
    return Y;
}
