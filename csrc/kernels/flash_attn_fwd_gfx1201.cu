// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx1201 dense flash-attention forward. Device code lives in flash_attn_fwd_gfx1201_kernel.h and
// is only compiled for gfx1201; other targets get trapping stubs and the Python wrapper never
// routes them here.

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "flash_attn_fwd_gfx1201.h"
#include "flash_attn_fwd_gfx1201_kernel.h"
#include "gfx1201_attention_layout.cuh"

namespace {

namespace fak = fa_gfx1201;

// eight waves per SIMD: at most 192 VGPR, four workgroups per WGP
template <bool CAUSAL, bool DEFAULT_SCALE>
__global__ __launch_bounds__(fak::NW * 32)
    __attribute__((amdgpu_waves_per_eu(8, 8))) void flash_attn_fwd_gfx1201_kernel(fak::Params P)
{
#if defined(__gfx1201__)
    fak::fwd_body<CAUSAL, DEFAULT_SCALE>(P, blockIdx.x);
#else
    __builtin_trap();
#endif
}

} // namespace

namespace aiter {

void flash_attn_fwd_gfx1201(aiter_tensor_t& q,
                            aiter_tensor_t& k,
                            aiter_tensor_t& v,
                            aiter_tensor_t& out,
                            aiter_tensor_t& softmax_lse,
                            float softmax_scale,
                            bool causal)
{
    AITER_CHECK(q.is_gpu() && k.device_id == q.device_id && v.device_id == q.device_id &&
                    out.device_id == q.device_id && softmax_lse.device_id == q.device_id,
                "q, k, v, out and softmax_lse must be on the same GPU");
    AITER_CHECK(q.dtype() == AITER_DTYPE_bf16 && k.dtype() == AITER_DTYPE_bf16 &&
                    v.dtype() == AITER_DTYPE_bf16 && out.dtype() == AITER_DTYPE_bf16,
                "q, k, v and out must be BF16");
    AITER_CHECK(softmax_lse.dtype() == AITER_DTYPE_fp32, "softmax_lse must be FP32");
    AITER_CHECK(
        q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4 && softmax_lse.dim() == 3,
        "q/k/v/out must be [batch, seqlen, heads, 128], softmax_lse [batch, heads, seqlen]");
    for(int d = 0; d < 4; ++d)
    {
        AITER_CHECK(k.size(d) == v.size(d), "k/v shape mismatch");
        AITER_CHECK(out.size(d) == q.size(d), "out shape mismatch");
    }
    AITER_CHECK(q.size(3) == fak::D && k.size(3) == fak::D, "head size must be 128");
    AITER_CHECK(q.size(0) == k.size(0), "q/k batch mismatch");
    AITER_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 && out.stride(3) == 1,
                "last dimension must be contiguous");
    const int64_t batch = q.size(0);
    const int64_t sq    = q.size(1);
    const int64_t sk    = k.size(1);
    const int hq        = static_cast<int>(q.size(2));
    const int hkv       = static_cast<int>(k.size(2));
    AITER_CHECK(hkv > 0 && hq % hkv == 0, "query heads must be a multiple of kv heads");
    AITER_CHECK(softmax_lse.size(0) == batch && softmax_lse.size(1) == hq &&
                    softmax_lse.size(2) == sq && softmax_lse.stride(2) == 1,
                "softmax_lse must be [batch, heads_q, seqlen_q] with unit last stride");
    AITER_CHECK(output_rows_disjoint(out) && output_rows_disjoint(softmax_lse),
                "out and softmax_lse must have non-overlapping rows");
    AITER_CHECK(sq < (int64_t(1) << 30) && sk < (int64_t(1) << 30), "sequence too long");
    AITER_CHECK(!causal || sq <= sk, "causal attention needs seqlen_q <= seqlen_k");
    AITER_CHECK(softmax_scale > 0.f && softmax_scale < __builtin_inff(),
                "softmax_scale must be positive and finite");
    AITER_CHECK(
        ((q.stride(0) | q.stride(1) | q.stride(2) | k.stride(0) | k.stride(1) | k.stride(2) |
          v.stride(0) | v.stride(1) | v.stride(2) | out.stride(0) | out.stride(1) | out.stride(2)) *
         2) % 16 ==
                0 &&
            reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
        "16-byte aligned rows are required");
    AITER_CHECK(k.stride(1) * (int64_t(fak::KT) - 1) * 2 + fak::D * 2 < (int64_t(1) << 31) &&
                    v.stride(1) * (int64_t(fak::KT) - 1) * 2 + fak::D * 2 < (int64_t(1) << 31),
                "token stride too large for 32-bit tile offsets");
    if(batch == 0 || sq == 0 || hq == 0)
        return;
    AITER_CHECK(sk > 0, "seqlen_k must be positive");

    fak::Params P{};
    P.q                   = q.data_ptr();
    P.k                   = k.data_ptr();
    P.v                   = v.data_ptr();
    P.out                 = out.data_ptr();
    P.lse                 = reinterpret_cast<float*>(softmax_lse.data_ptr());
    P.q_stride_b          = q.stride(0);
    P.q_stride_s          = q.stride(1);
    P.q_stride_h          = q.stride(2);
    P.k_stride_b          = k.stride(0);
    P.k_stride_s          = k.stride(1);
    P.k_stride_h          = k.stride(2);
    P.v_stride_b          = v.stride(0);
    P.v_stride_s          = v.stride(1);
    P.v_stride_h          = v.stride(2);
    P.o_stride_b          = out.stride(0);
    P.o_stride_s          = out.stride(1);
    P.o_stride_h          = out.stride(2);
    P.lse_stride_b        = softmax_lse.stride(0);
    P.lse_stride_h        = softmax_lse.stride(1);
    P.num_heads_q         = hq;
    P.num_heads_kv        = hkv;
    P.seqlen_q            = static_cast<int>(sq);
    P.seqlen_k            = static_cast<int>(sk);
    P.num_q_blocks        = static_cast<int>((sq + fak::BM - 1) / fak::BM);
    P.scale_log2          = softmax_scale * 1.4426950408889634f;
    const int64_t nblocks = batch * hq * P.num_q_blocks;
    AITER_CHECK(nblocks < (int64_t(1) << 31), "grid too large");

    HipDeviceGuard device_guard(q.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const dim3 grid(static_cast<unsigned>(nblocks));
    const dim3 block(fak::NW * 32);
    const bool default_scale = P.scale_log2 == fak::kDefaultScaleLog2;
    if(causal && default_scale)
        hipLaunchKernelGGL((flash_attn_fwd_gfx1201_kernel<true, true>), grid, block, 0, stream, P);
    else if(causal)
        hipLaunchKernelGGL((flash_attn_fwd_gfx1201_kernel<true, false>), grid, block, 0, stream, P);
    else if(default_scale)
        hipLaunchKernelGGL((flash_attn_fwd_gfx1201_kernel<false, true>), grid, block, 0, stream, P);
    else
        hipLaunchKernelGGL(
            (flash_attn_fwd_gfx1201_kernel<false, false>), grid, block, 0, stream, P);
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
