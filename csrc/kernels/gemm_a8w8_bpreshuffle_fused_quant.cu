// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

// One bf16 token through a per-channel FP8 projection whose weight is preshuffled
// (shuffle_weight(w, layout=(16, 16))), with the per-token quant in the same launch:
//   x_q, x_scale = dynamic_per_token_scaled_quant(x)   (same bits)
//   out[n]       = bf16((sum_k x_q[k] * W[n, k]) * x_scale * w_scale[n])
// The preshuffled weight is [N/16][K/32][2][16 rows][16 k] bytes, so one 1 KB load of a
// wave is the A operand of two v_mfma_f32_16x16x32_fp8_fp8 for 16 rows x 64 k.
//
// A workgroup owns 16 output rows and its four waves split K. Every wave issues all of
// its weight loads before the quant, agrees on the row's amax with the others through
// LDS, quantizes its quarter of x into LDS, then runs its MFMA chain with x_q in every
// B column. The waves' partial sums meet in LDS, in a fixed order.

#define AITER_NO_TORCH_TYPES
#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "gemm_a8w8_bpreshuffle_fused_quant.h"
#include "gemm_dispatch_utils.h"

#include <cstdint>

namespace aiter {
namespace {

constexpr int kWaves = 4;

#if defined(__gfx942__)
typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f)
{
    uint32_t u = __float_as_uint(f);
    if((u & 0x7fffffffu) > 0x7f800000u)
        return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template <int CTRL>
__device__ __forceinline__ float dpp_max(float x)
{
    return fmaxf(
        x, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), CTRL, 0xf, 0xf, true)));
}

__device__ __forceinline__ float wave_max(float x)
{
    x = dpp_max<0xb1>(x);  // quad_perm [1, 0, 3, 2]
    x = dpp_max<0x4e>(x);  // quad_perm [2, 3, 0, 1]
    x = dpp_max<0x124>(x); // row_shr 4
    x = dpp_max<0x128>(x); // row_shr 8
    x = fmaxf(
        x,
        __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x142, 0xa, 0xf, false)));
    x = fmaxf(
        x,
        __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x143, 0xc, 0xf, false)));
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 63));
}

// dynamic_per_token_scaled_quant's fp8 store on gfx942: scale by the inverted row scale,
// clamp to +-240, v_cvt_pk_fp8_f32.
template <bool HI>
__device__ __forceinline__ uint32_t quant2(float a, float b, float inv, uint32_t old)
{
    a = __builtin_amdgcn_fmed3f(a * inv, -240.f, 240.f);
    b = __builtin_amdgcn_fmed3f(b * inv, -240.f, 240.f);
    return __builtin_amdgcn_cvt_pk_fp8_f32(a, b, old, HI);
}

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
#endif

// NI: 1 KB weight loads per wave (16 rows x 64 k each), so K = kWaves * NI * 64.
template <int NI>
__global__ __launch_bounds__(kWaves * 64) void gemm_a8w8_bpreshuffle_fused_quant_kernel(
    const uint16_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ out,
    uint8_t* __restrict__ x_q_out,
    float* __restrict__ x_scale_out)
{
#if defined(__gfx942__)
    constexpr int K   = kWaves * NI * 64;
    constexpr int KW  = K / kWaves;     // k per wave
    constexpr int XV  = KW / 8;         // 16-byte bf16 vectors of x per wave
    constexpr int XPL = (XV + 63) / 64; // of them per lane
    __shared__ __attribute__((aligned(16))) uint8_t xq[K];
    __shared__ float amax_w[kWaves];
    __shared__ f32x4 part[kWaves][4];

    const int wave = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int nb   = blockIdx.x;
    const int k0   = wave * KW;

    // x first: the quant waits only for it while the weights stream in.
    uint4 xs[XPL];
    const uint4* xb = reinterpret_cast<const uint4*>(x + k0);
#pragma unroll
    for(int j = 0; j < XPL; ++j)
        if(j * 64 + lane < XV)
            xs[j] = xb[j * 64 + lane];
    uint4 wv[NI];
    const uint4* wb =
        reinterpret_cast<const uint4*>(w + (size_t(nb) * (K / 32) + size_t(k0 / 32)) * 512);
#pragma unroll
    for(int i = 0; i < NI; ++i)
        wv[i] = wb[i * 64 + lane];
    float ws = 0.f;
    if(threadIdx.x < 16)
        ws = w_scale[nb * 16 + threadIdx.x];
    __builtin_amdgcn_sched_barrier(0);

    float m = 0.f;
#pragma unroll
    for(int j = 0; j < XPL; ++j)
        if(j * 64 + lane < XV)
        {
            const uint32_t e[4] = {xs[j].x, xs[j].y, xs[j].z, xs[j].w};
#pragma unroll
            for(int q = 0; q < 4; ++q)
                m = fmaxf(m, fmaxf(fabsf(bf16_lo(e[q])), fabsf(bf16_hi(e[q]))));
        }
    m = wave_max(m);
    if(lane == 0)
        amax_w[wave] = m;
    __syncthreads();
    float amax = amax_w[0];
#pragma unroll
    for(int v = 1; v < kWaves; ++v)
        amax = fmaxf(amax, amax_w[v]);
    const float row_scale = amax * float(1.0 / 240.0);
    const float inv       = __builtin_amdgcn_rcpf(row_scale);

#pragma unroll
    for(int j = 0; j < XPL; ++j)
        if(j * 64 + lane < XV)
        {
            const uint32_t e[4] = {xs[j].x, xs[j].y, xs[j].z, xs[j].w};
            uint32_t q0         = quant2<false>(bf16_lo(e[0]), bf16_hi(e[0]), inv, 0);
            q0                  = quant2<true>(bf16_lo(e[1]), bf16_hi(e[1]), inv, q0);
            uint32_t q1         = quant2<false>(bf16_lo(e[2]), bf16_hi(e[2]), inv, 0);
            q1                  = quant2<true>(bf16_lo(e[3]), bf16_hi(e[3]), inv, q1);
            const int at        = k0 + (j * 64 + lane) * 8;
            *reinterpret_cast<uint2*>(xq + at) = make_uint2(q0, q1);
            if(x_q_out != nullptr && nb == 0)
                *reinterpret_cast<uint2*>(x_q_out + at) = make_uint2(q0, q1);
        }
    if(x_scale_out != nullptr && nb == 0 && threadIdx.x == 0)
        *x_scale_out = row_scale;
    // A wave reads back only the quarter it wrote: in-order LDS, no barrier needed.

    f32x4 acc   = {0.f, 0.f, 0.f, 0.f};
    const int q = lane >> 4;
#pragma unroll
    for(int i = 0; i < NI; ++i)
    {
        const uint4 b = *reinterpret_cast<const uint4*>(xq + k0 + i * 64 + q * 16);
        const long a0 = (long(wv[i].y) << 32) | wv[i].x;
        const long a1 = (long(wv[i].w) << 32) | wv[i].z;
        const long b0 = (long(b.y) << 32) | b.x;
        const long b1 = (long(b.w) << 32) | b.z;
        acc           = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a0, b0, acc, 0, 0, 0);
        acc           = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a1, b1, acc, 0, 0, 0);
    }
    // Lane l holds rows 4 * (l / 16) .. + 3 of column l % 16, and every column is the same.
    if((lane & 15) == 0)
        part[wave][q] = acc;
    __syncthreads();
    if(threadIdx.x < 16)
    {
        const int r = threadIdx.x;
        float s     = 0.f;
#pragma unroll
        for(int v = 0; v < kWaves; ++v)
            s += part[v][r >> 2][r & 3];
        out[nb * 16 + r] = f32_to_bf16_rne((s * row_scale) * ws);
    }
#endif
}

template <int NI>
void launch(const aiter_tensor_t& x,
            const aiter_tensor_t& weight,
            const aiter_tensor_t& w_scale,
            aiter_tensor_t& out,
            uint8_t* x_q,
            float* x_scale,
            int n,
            hipStream_t stream)
{
    gemm_a8w8_bpreshuffle_fused_quant_kernel<NI><<<dim3(n / 16), dim3(kWaves * 64), 0, stream>>>(
        static_cast<const uint16_t*>(x.data_ptr()),
        static_cast<const uint8_t*>(weight.data_ptr()),
        static_cast<const float*>(w_scale.data_ptr()),
        static_cast<uint16_t*>(out.data_ptr()),
        x_q,
        x_scale);
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace

void gemm_a8w8_bpreshuffle_fused_quant(aiter_tensor_t& out,
                                       const aiter_tensor_t& x,
                                       const aiter_tensor_t& weight,
                                       const aiter_tensor_t& w_scale,
                                       std::optional<aiter_tensor_t> x_q,
                                       std::optional<aiter_tensor_t> x_scale)
{
    AITER_CHECK(get_device_gfx() == "gfx942", __func__, " runs on gfx942 only");
    AITER_CHECK(x.dtype() == AITER_DTYPE_bf16 && x.is_contiguous() &&
                    x.numel() == size_t(x.size(-1)),
                __func__,
                " x must be one contiguous bf16 row");
    AITER_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                __func__,
                " x must be 16-byte aligned");
    const int k = x.size(-1);
    AITER_CHECK(weight.dtype() == AITER_DTYPE_fp8 && weight.dim() == 2 && weight.is_contiguous() &&
                    weight.size(1) == k,
                __func__,
                " weight must be a contiguous fp8 [N, K] with K = x's ",
                k);
    const int n = weight.size(0);
    AITER_CHECK(n % 16 == 0, __func__, " N must be a multiple of 16, got ", n);
    AITER_CHECK(w_scale.dtype() == AITER_DTYPE_fp32 && w_scale.is_contiguous() &&
                    w_scale.numel() == size_t(n),
                __func__,
                " w_scale must be a contiguous fp32 per-channel scale of N = ",
                n);
    AITER_CHECK(out.dtype() == AITER_DTYPE_bf16 && out.is_contiguous() && out.numel() == size_t(n),
                __func__,
                " out must be a contiguous bf16 row of N = ",
                n);
    uint8_t* x_q_ptr = nullptr;
    if(x_q.has_value())
    {
        AITER_CHECK(x_q->dtype() == AITER_DTYPE_fp8 && x_q->is_contiguous() &&
                        x_q->numel() == size_t(k) &&
                        reinterpret_cast<uintptr_t>(x_q->data_ptr()) % 8 == 0,
                    __func__,
                    " x_q must be a contiguous, 8-byte aligned fp8 row of K = ",
                    k);
        x_q_ptr = static_cast<uint8_t*>(x_q->data_ptr());
    }
    float* x_scale_ptr = nullptr;
    if(x_scale.has_value())
    {
        AITER_CHECK(x_scale->dtype() == AITER_DTYPE_fp32 && x_scale->numel() == 1,
                    __func__,
                    " x_scale must hold one fp32");
        x_scale_ptr = static_cast<float*>(x_scale->data_ptr());
    }

    HipDeviceGuard device_guard(x.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    AITER_CHECK(k % (kWaves * 64) == 0, __func__, " K must be a multiple of 256, got ", k);
    switch(k / (kWaves * 64))
    {
#define FUSED_QUANT_GEMV_CASE(NI) \
    case NI: launch<NI>(x, weight, w_scale, out, x_q_ptr, x_scale_ptr, n, stream); break;
        FUSED_QUANT_GEMV_CASE(2)
        FUSED_QUANT_GEMV_CASE(3)
        FUSED_QUANT_GEMV_CASE(4)
        FUSED_QUANT_GEMV_CASE(5)
        FUSED_QUANT_GEMV_CASE(6)
        FUSED_QUANT_GEMV_CASE(8)
        FUSED_QUANT_GEMV_CASE(10)
        FUSED_QUANT_GEMV_CASE(12)
        FUSED_QUANT_GEMV_CASE(14)
        FUSED_QUANT_GEMV_CASE(16)
        FUSED_QUANT_GEMV_CASE(20)
        FUSED_QUANT_GEMV_CASE(24)
        FUSED_QUANT_GEMV_CASE(28)
        FUSED_QUANT_GEMV_CASE(32)
#undef FUSED_QUANT_GEMV_CASE
    default: AITER_CHECK(false, __func__, " K = ", k, " is not instantiated");
    }
}

} // namespace aiter
