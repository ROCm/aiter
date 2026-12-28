// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx1201 packed variable-length flash-attention forward. Device code lives in
// mha_varlen_fwd_gfx1201_kernel.h and is only compiled for gfx1201; other targets get trapping
// stubs and the Python dispatch never routes them here.

#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "mha_varlen_fwd_gfx1201.h"
#include "mha_varlen_fwd_gfx1201_kernel.h"

namespace {

namespace vk = mha_varlen_gfx1201;

// eight waves per SIMD: at most 192 VGPR, four workgroups per WGP
template <int NW, bool CAUSAL, bool DEFAULT_SCALE>
__global__ __launch_bounds__(NW * 32)
    __attribute__((amdgpu_waves_per_eu(8, 8))) void mha_varlen_fwd_gfx1201_kernel(vk::Params P)
{
#if defined(__gfx1201__)
    vk::fwd_body<NW, CAUSAL, DEFAULT_SCALE>(P);
#else
    __builtin_trap();
#endif
}

// 16-row workgroups whose NS waves split the key range: wave-private K/V
template <int NS, bool CAUSAL, bool DEFAULT_SCALE>
__global__ __launch_bounds__(NS * 32) void mha_varlen_fwd_gfx1201_split_kernel(vk::Params P)
{
#if defined(__gfx1201__)
    vk::fwd_body_split<NS, CAUSAL, DEFAULT_SCALE>(P);
#else
    __builtin_trap();
#endif
}

template <int NW>
void launch_lds(const vk::Params& P, bool causal, bool default_scale, const dim3& grid, hipStream_t stream)
{
    const dim3 block(NW * 32);
    if(causal && default_scale)
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_kernel<NW, true, true>), grid, block, 0, stream, P);
    else if(causal)
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_kernel<NW, true, false>), grid, block, 0, stream, P);
    else if(default_scale)
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_kernel<NW, false, true>), grid, block, 0, stream, P);
    else
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_kernel<NW, false, false>), grid, block, 0, stream, P);
}

template <int NS>
void launch_split(const vk::Params& P, bool causal, bool default_scale, const dim3& grid, hipStream_t stream)
{
    const dim3 block(NS * 32);
    if(causal && default_scale)
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_split_kernel<NS, true, true>), grid, block, 0, stream, P);
    else if(causal)
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_split_kernel<NS, true, false>), grid, block, 0, stream, P);
    else if(default_scale)
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_split_kernel<NS, false, true>), grid, block, 0, stream, P);
    else
        hipLaunchKernelGGL((mha_varlen_fwd_gfx1201_split_kernel<NS, false, false>), grid, block, 0, stream, P);
}

// Kernel for a call, from sizes the host knows without reading the offsets: tiles = 16-row
// workgroups (an upper estimate over the sequences), steps = 16-key steps of the longest KV.
// A wave of the 16-row kernel is bound by the latency of its own K/V loads, so few tiles with
// many steps split the keys over more waves; once the tiles would fill the machine, the
// eight-wave kernel wins because it reads K/V once per 128 rows. Boundaries measured on one
// R9700 (gfx1201). Returns 0 for the eight-wave kernel, otherwise the waves per 16 rows.
int select_split(int64_t tiles, int64_t steps, bool causal)
{
    const double work = double(tiles) * double(steps) * (causal ? 0.5 : 1.0);
    if(tiles <= 96)
        return steps >= 16 ? 8 : steps >= 8 ? 4 : steps >= 4 ? 2 : 1;
    if(tiles <= 192)
        return steps >= 32 ? 4 : steps >= 4 ? 2 : 1;
    if(tiles <= 1000)
    {
        const bool four = steps >= 32 && tiles <= 300;
        if(work <= 5000)
            return four ? 4 : steps >= 4 ? 2 : 1;
        if(work <= 12000)
            return four ? 4 : 1;
        if(steps >= 48 && work <= 45000)
            return 2;
        return 0;
    }
    return steps <= 4 ? 1 : 0;
}

bool packed_bf16(const aiter_tensor_t& t)
{
    return t.dim() == 3 && t.dtype() == AITER_DTYPE_bf16 && t.size(2) == vk::D && t.is_contiguous() &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

} // namespace

namespace aiter {

void mha_varlen_fwd_gfx1201(aiter_tensor_t& q,
                            aiter_tensor_t& k,
                            aiter_tensor_t& v,
                            aiter_tensor_t& out,
                            aiter_tensor_t& cu_seqlens_q,
                            aiter_tensor_t& cu_seqlens_k,
                            int max_seqlen_q,
                            int max_seqlen_k,
                            float softmax_scale,
                            bool causal,
                            int kernel)
{
    AITER_CHECK(q.is_gpu() && k.device_id == q.device_id && v.device_id == q.device_id &&
                    out.device_id == q.device_id && cu_seqlens_q.device_id == q.device_id &&
                    cu_seqlens_k.device_id == q.device_id,
                "q, k, v, out and cu_seqlens must be on the same GPU");
    AITER_CHECK(packed_bf16(q) && packed_bf16(k) && packed_bf16(v) && packed_bf16(out),
                "q, k, v and out must be contiguous 16-byte aligned BF16 [tokens, heads, 128]");
    AITER_CHECK(k.size(0) == v.size(0) && k.size(1) == v.size(1), "k/v shape mismatch");
    AITER_CHECK(out.size(0) == q.size(0) && out.size(1) == q.size(1), "out shape mismatch");
    AITER_CHECK(cu_seqlens_q.dtype() == AITER_DTYPE_i32 && cu_seqlens_k.dtype() == AITER_DTYPE_i32 &&
                    cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1 &&
                    cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous() &&
                    cu_seqlens_q.size(0) == cu_seqlens_k.size(0),
                "cu_seqlens_q and cu_seqlens_k must be contiguous INT32 [batch + 1]");
    const int64_t batch = cu_seqlens_q.size(0) - 1;
    const int64_t hq    = q.size(1);
    const int64_t hkv   = k.size(1);
    AITER_CHECK(hkv > 0 && hq % hkv == 0, "query heads must be a multiple of kv heads");
    AITER_CHECK(softmax_scale > 0.f && softmax_scale < __builtin_inff(),
                "softmax_scale must be positive and finite");
    AITER_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0, "max_seqlen_q/k must not be negative");
    if(batch <= 0 || q.size(0) == 0 || max_seqlen_q == 0)
        return;
    const int64_t group = hq / hkv;
    // token and row indices stay in 32 bits, tile offsets inside a KV tile as well
    AITER_CHECK(q.size(0) * hq < (int64_t(1) << 31) && k.size(0) < (int64_t(1) << 30) &&
                    hkv * vk::D * 2 * vk::KT < (int64_t(1) << 31),
                "sequence or head count too large");

    vk::Params P{};
    P.q          = q.data_ptr();
    P.k          = k.data_ptr();
    P.v          = v.data_ptr();
    P.out        = out.data_ptr();
    P.cu_q       = reinterpret_cast<const int*>(cu_seqlens_q.data_ptr());
    P.cu_k       = reinterpret_cast<const int*>(cu_seqlens_k.data_ptr());
    P.heads_q    = static_cast<int>(hq);
    P.heads_kv   = static_cast<int>(hkv);
    P.group      = static_cast<int>(group);
    P.scale_log2 = softmax_scale * 1.4426950408889634f;

    AITER_CHECK(kernel >= 0 && kernel <= 5, "kernel must be 0 (automatic) or 1 to 5");
    const int64_t rows = int64_t(max_seqlen_q) * group;
    // 0: eight-wave LDS kernel, otherwise the number of waves that split the keys of 16 rows
    int split = 0;
    if(kernel == 0)
        split = select_split(hkv * ((q.size(0) * group + 15) / 16 + batch),
                             (int64_t(max_seqlen_k) + 15) / 16,
                             causal);
    else if(kernel >= 2)
        split = 1 << (kernel - 2);
    const int rows_wg     = split ? 16 : 128;
    const int64_t nblocks = (rows + rows_wg - 1) / rows_wg;
    AITER_CHECK(nblocks < (int64_t(1) << 31) && batch < (int64_t(1) << 31), "grid too large");

    HipDeviceGuard device_guard(q.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    const dim3 grid(static_cast<unsigned>(nblocks),
                    static_cast<unsigned>(hkv),
                    static_cast<unsigned>(batch));
    const bool default_scale = P.scale_log2 == vk::kDefaultScaleLog2;
    switch(split)
    {
    case 0: launch_lds<8>(P, causal, default_scale, grid, stream); break;
    case 1: launch_split<1>(P, causal, default_scale, grid, stream); break;
    case 2: launch_split<2>(P, causal, default_scale, grid, stream); break;
    case 4: launch_split<4>(P, causal, default_scale, grid, stream); break;
    default: launch_split<8>(P, causal, default_scale, grid, stream); break;
    }
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
