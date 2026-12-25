// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Split-K merge of the opus MLA sparse prefill kernels with the fused inverse-RoPE + per-32 UE8M0 MXFP8 output.
// The splits keep fp32 partial O / max / sum (mla_prefill_split.h). This kernel folds them in fp32 with the
// attention sink exactly like pa_decode_ps_reduce_hip_kernel, and only then rounds to bf16, applies the inverse
// GPT-J rotation and quantizes -- the bf16 reducer is never reused with an fp8 output.
//
// A block is one (token, head); a thread is one of the 512 columns, so a 32-column MXFP8 group is 32 lanes.

#pragma once

#include <cfloat>

#include "mla_prefill_kargs.h"
#include "mla_prefill_split.h"
#include "gfx950/mla_mxfp8_epilogue.hpp"

template <int PARTS>
__global__ __launch_bounds__(512) void opus_mla_prefill_split_reduce_mxfp8_kernel(
    const opus_mla_prefill_split_args split,
    const float* __restrict__ attn_sink,
    const int H,
    const opus_mla_prefill_mxfp8_args mx)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    namespace epi = opus_mla_mxfp8_epilogue;
    constexpr float LOG2_E = 1.44269504089f;
    const int tok  = blockIdx.x;
    const int head = blockIdx.y;
    const int c    = threadIdx.x;

    const int64_t row0 = static_cast<int64_t>(tok) * PARTS * H + head; // split s: row0 + s * H
    float pm[PARTS], ps[PARTS];
    float gmax = -FLT_MAX;
#pragma unroll
    for(int s = 0; s < PARTS; ++s)
    {
        pm[s] = split.partial_max[row0 + static_cast<int64_t>(s) * H];
        ps[s] = split.partial_sum[row0 + static_cast<int64_t>(s) * H];
        gmax  = fmaxf(gmax, pm[s]);
    }
    // A split without keys stores max = -FLT_MAX and sum 0: it carries no weight.
    const bool finite_max = gmax > -FLT_MAX;
    const float safe_max  = finite_max ? gmax : 0.0f;
    float w[PARTS];
    float esum = 0.0f;
#pragma unroll
    for(int s = 0; s < PARTS; ++s)
    {
        w[s] = pm[s] > -FLT_MAX ? ps[s] * exp2f((pm[s] - safe_max) * LOG2_E) : 0.0f;
        esum += w[s];
    }
    if(attn_sink != nullptr && finite_max)
        esum += exp2f((attn_sink[head] - safe_max) * LOG2_E);
    const float inv = 1.0f / (esum > 0.0f ? esum : 1.0f);

    float acc = 0.0f;
#pragma unroll
    for(int s = 0; s < PARTS; ++s)
        acc = fmaf(split.partial_o[(row0 + static_cast<int64_t>(s) * H) * 512 + c], w[s] * inv, acc);

    float x = epi::bf16_round(acc);
    const float partner = __shfl_xor(x, 1, 64);
    if(c >= 448)
    {
        if(const float* cs = epi::rope_row(mx, tok))
        {
            const int k = (c - 448) >> 1;
            const float cos_k = cs[k], sin_k = cs[32 + k];
            x = (c & 1) ? x * cos_k - partner * sin_k : x * cos_k + partner * sin_k;
        }
    }

    float a = fabsf(x);
#pragma unroll
    for(int off = 16; off >= 1; off >>= 1)
        a = fmaxf(a, __shfl_xor(a, off, 32));
    const int e    = epi::e8m0_exponent(a);
    const unsigned q = epi::pack_fp8x4(x, 0.0f, 0.0f, 0.0f, e);
    reinterpret_cast<unsigned char*>(mx.out_data_ptr)[static_cast<int64_t>(tok) * mx.stride_data_n +
                                                      static_cast<int64_t>(head) * 512 + c] =
        static_cast<unsigned char>(q & 0xffu);
    if((c & 31) == 0)
        reinterpret_cast<unsigned char*>(mx.out_scale_ptr)[static_cast<int64_t>(tok) * mx.stride_scale_n +
                                                           static_cast<int64_t>(head) * 16 + (c >> 5)] =
            static_cast<unsigned char>(e);
#endif
}
