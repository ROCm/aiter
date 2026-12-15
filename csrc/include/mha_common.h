#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

// Include these 2 headers instead of torch/extension.h since we don't need all of the torch
// headers.
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/HIPGeneratorImpl.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <torch/nn/functional.h>
#include <torch/python.h>

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...)                                     \
    TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), \
                #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

namespace aiter {
__global__ void ParsePhiloxCudaState(at::PhiloxCudaState arg, uint64_t* rng_state);

// Picks the split-KV count for the paged forward. Same logic as CK's
// num_splits_heuristic (example/ck_tile/01_fmha/fmha_fwd_runner.hpp): it only looks at how
// well batch * heads * q-tiles fill the device, not at the KV length. Pure function so that
// it can be unit-tested without a GPU.
inline int num_splits_heuristic_ck(int batch_nheads_mblocks, int num_SMs, int max_splits)
{
    // If we have enough to almost fill the SMs, then just use 1 split
    if(batch_nheads_mblocks >= 0.8f * num_SMs)
    {
        return 1;
    }
    max_splits           = std::min(max_splits, num_SMs);
    float max_efficiency = 0.f;
    std::vector<float> efficiency;
    efficiency.reserve(max_splits);
    for(int num_splits = 1; num_splits <= max_splits; num_splits++)
    {
        float n_waves = float(batch_nheads_mblocks * num_splits) / num_SMs;
        float eff     = n_waves / ceil(n_waves);
        if(eff > max_efficiency)
        {
            max_efficiency = eff;
        }
        efficiency.push_back(eff);
    }
    for(int num_splits = 1; num_splits <= max_splits; num_splits++)
    {
        if(efficiency[num_splits - 1] >= 0.85 * max_efficiency)
        {
            return num_splits;
        }
    }
    return 1;
}

// CK gives each split ceil(num_n_blocks / num_splits) KV tiles, so a count that does not lower
// that only adds empty splits. Drop those.
inline int clamp_num_splits_to_kv_tiles(int num_splits, int num_n_blocks)
{
    auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };
    int n        = std::max(1, std::min(num_splits, num_n_blocks));
    while(n > 1 && ceildiv(num_n_blocks, n) == ceildiv(num_n_blocks, n - 1))
    {
        --n;
    }
    return n;
}

inline int override_num_splits_if_necessary(int batch,
                                            int nhead,
                                            int max_seqlen_q,
                                            int max_seqlen_k,
                                            int hdim_v,
                                            float p_drop,
                                            int num_splits)
{
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
        return num_splits;

    hipDeviceProp_t props{};
    status = hipGetDeviceProperties(&props, device);
    if(status != hipSuccess)
        return num_splits;

    // TODO - tile size should match the TileFmhaShape, hardcode for now. These are the q-tile
    // (kM0) and the KV tile (kN0) of the gfx9 split-KV instances: kM0 is 32 rows for head dim
    // 32 and 64 for head dims 64-256, kN0 is 64 for head dims up to 64 and 128 above.
    const int kM0 = hdim_v <= 32 ? 32 : 64;
    const int kN0 = hdim_v <= 64 ? 64 : 128;

    const int num_m_blocks = (max_seqlen_q + kM0 - 1) / kM0;
    const int num_n_blocks = (max_seqlen_k + kN0 - 1) / kN0;

    if(num_splits < 1 && p_drop == 0.0f)
    {
        const int fill_splits = num_splits_heuristic_ck(
            batch * nhead * num_m_blocks, props.multiProcessorCount * 2, 128);
        return clamp_num_splits_to_kv_tiles(fill_splits, num_n_blocks);
    }

    return num_splits;
}

template <typename ARG>
inline void print_fmha_fwd_args(ARG args)
{
    printf("seqlen_q = %d\n", args.seqlen_q);
    printf("seqlen_k = %d\n", args.seqlen_k);
    printf("batch = %d\n", args.batch);
    printf("max_seqlen_q = %d\n", args.max_seqlen_q);
    printf("hdim_q = %d\n", args.hdim_q);
    printf("hdim_v = %d\n", args.hdim_v);
    printf("nhead_q = %d\n", args.nhead_q);
    printf("nhead_k = %d\n", args.nhead_k);
    printf("scale_s = %f\n", args.scale_s);
    printf("scale_p = %f\n", args.scale_p);
    printf("scale_o = %f\n", args.scale_o);
    printf("stride_q = %d\n", args.stride_q);
    printf("stride_k = %d\n", args.stride_k);
    printf("stride_v = %d\n", args.stride_v);
    printf("stride_bias = %d\n", args.stride_bias);
    printf("stride_randval = %d\n", args.stride_randval);
    printf("stride_o = %d\n", args.stride_o);
    printf("nhead_stride_q = %d\n", args.nhead_stride_q);
    printf("nhead_stride_k = %d\n", args.nhead_stride_k);
    printf("nhead_stride_v = %d\n", args.nhead_stride_v);
    printf("nhead_stride_bias = %d\n", args.nhead_stride_bias);
    printf("nhead_stride_randval = %d\n", args.nhead_stride_randval);
    printf("nhead_stride_lse = %d\n", args.nhead_stride_lse);
    printf("nhead_stride_o = %d\n", args.nhead_stride_o);
    printf("batch_stride_q = %d\n", args.batch_stride_q);
    printf("batch_stride_k = %d\n", args.batch_stride_k);
    printf("batch_stride_v = %d\n", args.batch_stride_v);
    printf("batch_stride_bias = %d\n", args.batch_stride_bias);
    printf("batch_stride_randval = %d\n", args.batch_stride_randval);
    printf("batch_stride_lse = %d\n", args.batch_stride_lse);
    printf("batch_stride_o = %d\n", args.batch_stride_o);
    printf("window_size_left = %d\n", args.window_size_left);
    printf("window_size_right = %d\n", args.window_size_right);
    printf("sink_size = %d\n", args.sink_size);
    printf("mask_type = %d\n", args.mask_type);
    printf("p_drop = %f\n", args.p_drop);
    printf("s_randval = %d\n", args.s_randval);
}

} // namespace aiter
