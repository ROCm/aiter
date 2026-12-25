// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

// DeepSeek-V4.1's decode indexer query for one token in one launch on gfx942, the result of
//   y      = bf16((qr . W) * qr_scale * w_scale)       gemm_a8w8_bpreshuffle (one MFMA chain a
//   16-row tile) y      = GPT-J RoPE of each 128-wide head's last 64 dims, bf16 cos/sin rows at
//   positions[0] q, qs  = dynamic_per_token_scaled_quant of each head's 128 values (amax floor
//   1e-10, IEEE 1/x, +-240) scaled = (head_weights * qs) * weights_scale       in fp32
// W is shuffle_weight(w, layout=(16, 16)): [N/16][K/32][2][16 rows][16 k] bytes.
// One workgroup a head (32 heads), one wave a 16-row tile of the head's 128 rows (8 waves), K =
// 1280.

#define AITER_NO_TORCH_TYPES
#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "dsv41_indexer_query.h"
#include "gemm_dispatch_utils.h"

#include <cstdint>

namespace aiter {
namespace {

constexpr int kHeads = 32, kHeadDim = 128, kK = 1280, kRope = 64, kHalf = kRope / 2;
constexpr int kTiles = kHeadDim / 16; // waves a workgroup
constexpr int kNI    = kK / 64;       // 1 KB weight loads a wave

#if defined(__gfx942__)
typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t bf16_rne(float f)
{
    uint32_t u = __float_as_uint(f);
    if((u & 0x7fffffffu) > 0x7f800000u)
        return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float bf(uint32_t b) { return __uint_as_float(b << 16); }

template <int CTRL>
__device__ __forceinline__ float dpp(float x)
{
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), CTRL, 0xf, 0xf, true));
}

__device__ __forceinline__ float wave_max(float x)
{
    x = fmaxf(dpp<0xb1>(x), x);  // quad_perm [1, 0, 3, 2]
    x = fmaxf(dpp<0x4e>(x), x);  // quad_perm [2, 3, 0, 1]
    x = fmaxf(dpp<0x141>(x), x); // row_half_mirror
    x = fmaxf(dpp<0x140>(x), x); // row_mirror
    x = fmaxf(
        __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x142, 0xa, 0xf, false)),
        x);
    x = fmaxf(
        __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x143, 0xc, 0xf, false)),
        x);
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 63));
}
#endif

template <typename POS>
__global__
__launch_bounds__(kTiles * 64) void dsv41_indexer_query_kernel(const uint8_t* __restrict__ qr,
                                                               const float* __restrict__ qr_scale,
                                                               const uint8_t* __restrict__ w,
                                                               const float* __restrict__ w_scale,
                                                               const uint16_t* __restrict__ head_w,
                                                               float weights_scale,
                                                               const uint16_t* __restrict__ cos,
                                                               const uint16_t* __restrict__ sin,
                                                               const POS* __restrict__ positions,
                                                               uint8_t* __restrict__ q_out,
                                                               float* __restrict__ q_scale_out,
                                                               float* __restrict__ scaled_out)
{
#if defined(__gfx942__)
    __shared__ __attribute__((aligned(16))) uint8_t xq[kK];
    __shared__ uint32_t ylds[kHeadDim];

    const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, h = blockIdx.x;
    const int nb = h * kTiles + wave; // 16-row block of W
    const int g4 = lane >> 4;

    // qr first: its LDS store then waits on this load alone, not on the weight stream behind it.
    uint4 xv = make_uint4(0, 0, 0, 0);
    if(tid < kK / 16)
        xv = reinterpret_cast<const uint4*>(qr)[tid];
    uint4 wv[kNI];
    const uint4* wb = reinterpret_cast<const uint4*>(w + size_t(nb) * (kK / 32) * 512);
#pragma unroll
    for(int i = 0; i < kNI; ++i)
        wv[i] = wb[i * 64 + lane];
    float4 ws = make_float4(0.f, 0.f, 0.f, 0.f);
    if((lane & 15) == 0)
        ws = *reinterpret_cast<const float4*>(w_scale + nb * 16 + 4 * g4);
    const float xs = *qr_scale;
    // Wave 0's lanes 32..63 rotate pair p = lane - 32 of the head's 64-wide tail.
    const long long pos = static_cast<long long>(positions[0]);
    const int p         = lane >= kHalf ? lane - kHalf : 0;
    const uint32_t craw = cos[pos * kHalf + p], sraw = sin[pos * kHalf + p];
    const uint32_t hw = head_w[h];
    __builtin_amdgcn_sched_barrier(0);
    if(tid < kK / 16)
        reinterpret_cast<uint4*>(xq)[tid] = xv;
    __syncthreads();

    f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for(int i = 0; i < kNI; ++i)
    {
        const uint4 bq = *reinterpret_cast<const uint4*>(xq + i * 64 + g4 * 16);
        const long a0  = (long(wv[i].y) << 32) | wv[i].x;
        const long a1  = (long(wv[i].w) << 32) | wv[i].z;
        const long b0  = (long(bq.y) << 32) | bq.x;
        const long b1  = (long(bq.w) << 32) | bq.z;
        acc            = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a0, b0, acc, 0, 0, 0);
        acc            = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a1, b1, acc, 0, 0, 0);
    }
    if((lane & 15) == 0)
    {
        const float wsv[4] = {ws.x, ws.y, ws.z, ws.w};
#pragma unroll
        for(int j = 0; j < 4; ++j)
            ylds[wave * 16 + 4 * g4 + j] = bf16_rne((acc[j] * xs) * wsv[j]);
    }
    __syncthreads();
    if(wave != 0)
        return;

    // Lane l owns the pair (2l, 2l + 1); lanes 32..63 hold the RoPE tail. bf16 x bf16 products are
    // exact in fp32, so every multiply-add form of the rotation rounds once, the same way.
    float e = bf(ylds[2 * lane]), o = bf(ylds[2 * lane + 1]);
    if(lane >= kHalf)
    {
        const float c = bf(craw), s = bf(sraw);
        const float re = e * c - o * s, ro = o * c + e * s;
        e = bf(bf16_rne(re));
        o = bf(bf16_rne(ro));
    }
    const float amax      = fmaxf(1e-10f, wave_max(fmaxf(fabsf(e), fabsf(o))));
    const float row_scale = amax * (1.0f / 240.0f);
    const float inv       = __fdiv_rn(1.0f, row_scale);
    const float a         = __builtin_amdgcn_fmed3f(e * inv, -240.f, 240.f);
    const float b         = __builtin_amdgcn_fmed3f(o * inv, -240.f, 240.f);
    const uint32_t pk     = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    reinterpret_cast<uint16_t*>(q_out + h * kHeadDim)[lane] = uint16_t(pk & 0xffffu);
    if(lane == 0)
    {
        q_scale_out[h] = row_scale;
        scaled_out[h]  = (bf(hw) * row_scale) * weights_scale;
    }
#endif
}

} // namespace

void dsv41_indexer_query(aiter_tensor_t& q_out,
                         aiter_tensor_t& q_scale_out,
                         aiter_tensor_t& scaled_out,
                         const aiter_tensor_t& qr,
                         const aiter_tensor_t& qr_scale,
                         const aiter_tensor_t& weight,
                         const aiter_tensor_t& w_scale,
                         const aiter_tensor_t& head_weights,
                         double weights_scale,
                         const aiter_tensor_t& cos,
                         const aiter_tensor_t& sin,
                         const aiter_tensor_t& positions)
{
    AITER_CHECK(get_device_gfx() == "gfx942", __func__, " runs on gfx942 only");
    AITER_CHECK(qr.dtype() == AITER_DTYPE_fp8 && qr.is_contiguous() && qr.numel() == size_t(kK) &&
                    reinterpret_cast<uintptr_t>(qr.data_ptr()) % 16 == 0,
                __func__,
                " qr must be one contiguous, 16-byte aligned fp8 row of ",
                kK);
    AITER_CHECK(qr_scale.dtype() == AITER_DTYPE_fp32 && qr_scale.numel() == 1,
                __func__,
                " qr_scale must hold one fp32");
    AITER_CHECK(weight.dtype() == AITER_DTYPE_fp8 && weight.is_contiguous() && weight.dim() == 2 &&
                    weight.size(0) == kHeads * kHeadDim && weight.size(1) == kK,
                __func__,
                " weight must be a contiguous preshuffled fp8 [",
                kHeads * kHeadDim,
                ", ",
                kK,
                "]");
    AITER_CHECK(w_scale.dtype() == AITER_DTYPE_fp32 && w_scale.is_contiguous() &&
                    w_scale.numel() == size_t(kHeads * kHeadDim),
                __func__,
                " w_scale must be a contiguous fp32 per-channel scale");
    AITER_CHECK(head_weights.dtype() == AITER_DTYPE_bf16 && head_weights.is_contiguous() &&
                    head_weights.numel() == size_t(kHeads),
                __func__,
                " head_weights must be ",
                kHeads,
                " contiguous bf16");
    AITER_CHECK(cos.dtype() == AITER_DTYPE_bf16 && sin.dtype() == AITER_DTYPE_bf16 &&
                    cos.is_contiguous() && sin.is_contiguous() && cos.size(-1) == kHalf &&
                    sin.size(-1) == kHalf,
                __func__,
                " cos / sin must be contiguous bf16 [positions, ",
                kHalf,
                "]");
    AITER_CHECK(positions.numel() >= 1 &&
                    (positions.dtype() == AITER_DTYPE_i32 || positions.dtype() == AITER_DTYPE_i64),
                __func__,
                " positions must be int32 or int64");
    AITER_CHECK(q_out.dtype() == AITER_DTYPE_fp8 && q_out.is_contiguous() &&
                    q_out.numel() == size_t(kHeads * kHeadDim),
                __func__,
                " q_out must be a contiguous fp8 [",
                kHeads,
                ", ",
                kHeadDim,
                "]");
    AITER_CHECK(q_scale_out.dtype() == AITER_DTYPE_fp32 && q_scale_out.is_contiguous() &&
                    q_scale_out.numel() == size_t(kHeads),
                __func__,
                " q_scale_out must be ",
                kHeads,
                " contiguous fp32");
    AITER_CHECK(scaled_out.dtype() == AITER_DTYPE_fp32 && scaled_out.is_contiguous() &&
                    scaled_out.numel() == size_t(kHeads),
                __func__,
                " scaled_out must be ",
                kHeads,
                " contiguous fp32");

    HipDeviceGuard device_guard(qr.device_id);
    const hipStream_t stream = aiter::getCurrentHIPStream();
    auto launch              = [&](auto pos_tag) {
        using pos_t = decltype(pos_tag);
        dsv41_indexer_query_kernel<pos_t><<<dim3(kHeads), dim3(kTiles * 64), 0, stream>>>(
            static_cast<const uint8_t*>(qr.data_ptr()),
            static_cast<const float*>(qr_scale.data_ptr()),
            static_cast<const uint8_t*>(weight.data_ptr()),
            static_cast<const float*>(w_scale.data_ptr()),
            static_cast<const uint16_t*>(head_weights.data_ptr()),
            static_cast<float>(weights_scale),
            static_cast<const uint16_t*>(cos.data_ptr()),
            static_cast<const uint16_t*>(sin.data_ptr()),
            static_cast<const pos_t*>(positions.data_ptr()),
            static_cast<uint8_t*>(q_out.data_ptr()),
            static_cast<float*>(q_scale_out.data_ptr()),
            static_cast<float*>(scaled_out.data_ptr()));
    };
    if(positions.dtype() == AITER_DTYPE_i64)
        launch(int64_t{});
    else
        launch(int32_t{});
    HIP_CALL_LAUNCH(hipGetLastError());
}

} // namespace aiter
