// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

// gfx942 prefill path of mega_mhc (H=5120, hc=4, BF16): the row and gate kernels
// around a hipBLASLt GEMM. One wave per row reads 1 KB contiguous per instruction,
// where the split-K stream kernels read 64-128 B per row per instruction. The
// module builds with -ffp-contract=off so the post-mix keeps separate multiplies
// and adds, as the reference rounds it. API and dispatch: aiter/ops/mega_mhc.py.
#define AITER_NO_TORCH_TYPES
#include "aiter_hip_common.h"
#include "aiter_stream.h"
#include "mega_mhc_rows_gfx942.h"
#include <cstdint>
#include <limits>

namespace aiter {
namespace {

constexpr int kHc = 4;
// __launch_bounds__ of both kernels; the row kernel runs one wave per row.
constexpr int kBlock        = 256;
constexpr int kRowsPerBlock = kBlock / 64;
// Mixing columns of fn: 4 pre + 4 post + 16 comb. The pack holds their hi
// products at [0, 24) and their lo products at [24, 48).
constexpr int kMix = 6 * kHc;

struct RowArgs
{
    const uint16_t* x;
    const uint16_t* res;
    const float* post_in;
    const float* comb_in;
    const float* pre_prev;
    const void* norm_w;
    uint16_t* res_out;
    uint16_t* y;
    float* sq;
    int64_t x_stride;
    int64_t res_stride;
    int32_t m;
    int32_t h;
    int32_t w_f32;
    float norm_eps;
};

// dots(i, t) = dots[t * dot_t + i * dot_i]
struct GateArgs
{
    const float* dots;
    const float* sq;
    const float* scale;
    const float* base;
    float* pre;
    float* post;
    float* comb;
    int64_t dot_t;
    int64_t dot_i;
    int32_t m;
    int32_t iters;
    float inv_k;
    float rms_eps;
    float pre_eps;
    float sk_eps;
    float post_mult;
};

__device__ __forceinline__ float bf16_to_f32(uint32_t b) { return __uint_as_float(b << 16); }

// Round to nearest even; NaN stays a quiet NaN.
__device__ __forceinline__ uint32_t f32_to_bf16(float f)
{
    uint32_t u = __float_as_uint(f);
    if((u & 0x7fffffffu) > 0x7f800000u)
        return (u >> 16) | 0x40u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int e)
{
    return e < 2 ? (e == 0 ? v.x : v.y) : (e == 2 ? v.z : v.w);
}

__device__ __forceinline__ uint32_t lane_bf16(const uint4& v, int e)
{
    return (word_of(v, e >> 1) >> ((e & 1) * 16)) & 0xffffu;
}

__device__ __forceinline__ uint4 pack8(const uint32_t* b)
{
    return make_uint4(
        b[0] | (b[1] << 16), b[2] | (b[3] << 16), b[4] | (b[5] << 16), b[6] | (b[7] << 16));
}

// R'_j = post_j * y + sum_h comb[h][j] * R_h (BF16), x1 = sum_j pre_j * R'_j (BF16),
// sq = (sum R'^2, sum x1^2), then the RMSNorm of x1 written in place.
template <bool kPost, bool kIdentityPre>
__device__ __forceinline__ void mhc_rows(const RowArgs& a)
{
    const int row  = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    if(row >= a.m)
        return;
    float pk[kHc], cm[kHc][kHc], pp[kHc];
    if constexpr(kPost)
    {
#pragma unroll
        for(int k = 0; k < kHc; ++k)
            pk[k] = a.post_in[row * kHc + k];
#pragma unroll
        for(int j = 0; j < kHc; ++j)
#pragma unroll
            for(int k = 0; k < kHc; ++k)
                cm[j][k] = a.comb_in[row * kHc * kHc + j * kHc + k];
    }
    if constexpr(!kIdentityPre)
    {
#pragma unroll
        for(int k = 0; k < kHc; ++k)
            pp[k] = a.pre_prev[row * kHc + k];
    }
    const uint16_t* xrow = kPost ? a.x + static_cast<int64_t>(row) * a.x_stride : nullptr;
    const uint16_t* rrow = a.res + static_cast<int64_t>(row) * a.res_stride;
    uint16_t* orow = kPost ? a.res_out + static_cast<int64_t>(row) * (kHc * a.h) : nullptr;
    uint16_t* yrow = a.y + static_cast<int64_t>(row) * a.h;
    float sq_r = 0.f, sq_x = 0.f;
    for(int col = 8 * lane; col < a.h; col += 512)
    {
        uint4 xv, rv[kHc];
        if constexpr(kPost)
            xv = *reinterpret_cast<const uint4*>(xrow + col);
#pragma unroll
        for(int k = 0; k < kHc; ++k)
            rv[k] = *reinterpret_cast<const uint4*>(rrow + static_cast<int64_t>(k) * a.h + col);
        uint32_t bits[kHc][8];
#pragma unroll
        for(int e = 0; e < 8; ++e)
        {
            if constexpr(kPost)
            {
                float r[kHc];
#pragma unroll
                for(int k = 0; k < kHc; ++k)
                    r[k] = bf16_to_f32(lane_bf16(rv[k], e));
                const float xa = bf16_to_f32(lane_bf16(xv, e));
#pragma unroll
                for(int k = 0; k < kHc; ++k)
                {
                    float v    = xa * pk[k];
                    v          = v + r[0] * cm[0][k];
                    v          = v + r[1] * cm[1][k];
                    v          = v + r[2] * cm[2][k];
                    v          = v + r[3] * cm[3][k];
                    bits[k][e] = f32_to_bf16(v);
                }
            }
            else
            {
#pragma unroll
                for(int k = 0; k < kHc; ++k)
                    bits[k][e] = lane_bf16(rv[k], e);
            }
        }
        if constexpr(kPost)
        {
#pragma unroll
            for(int k = 0; k < kHc; ++k)
                *reinterpret_cast<uint4*>(orow + static_cast<int64_t>(k) * a.h + col) =
                    pack8(bits[k]);
        }
        uint32_t yb[8];
#pragma unroll
        for(int e = 0; e < 8; ++e)
        {
            float yv = 0.f;
#pragma unroll
            for(int k = 0; k < kHc; ++k)
            {
                const float g = bf16_to_f32(bits[k][e]);
                // identity_pre is stream 0 alone
                if constexpr(kIdentityPre)
                {
                    if(k == 0)
                        yv = g;
                }
                else
                {
                    yv = yv + pp[k] * g;
                }
                sq_r = __builtin_fmaf(g, g, sq_r);
            }
            yb[e]          = f32_to_bf16(yv);
            const float yr = bf16_to_f32(yb[e]);
            sq_x           = __builtin_fmaf(yr, yr, sq_x);
        }
        *reinterpret_cast<uint4*>(yrow + col) = pack8(yb);
    }
#pragma unroll
    for(int off = 32; off > 0; off >>= 1)
    {
        sq_r += __shfl_xor(sq_r, off);
        sq_x += __shfl_xor(sq_x, off);
    }
    if(lane == 0)
    {
        a.sq[2 * row]     = sq_r;
        a.sq[2 * row + 1] = sq_x;
    }
    const float rstd = 1.f / sqrtf(__builtin_fmaf(sq_x, 1.f / a.h, a.norm_eps));
    // each lane rereads only the columns it wrote above
    for(int col = 8 * lane; col < a.h; col += 512)
    {
        const uint4 yv = *reinterpret_cast<const uint4*>(yrow + col);
        float w[8];
        if(a.w_f32)
        {
            const float4* wp =
                reinterpret_cast<const float4*>(static_cast<const float*>(a.norm_w) + col);
            const float4 w0 = wp[0], w1 = wp[1];
            w[0] = w0.x;
            w[1] = w0.y;
            w[2] = w0.z;
            w[3] = w0.w;
            w[4] = w1.x;
            w[5] = w1.y;
            w[6] = w1.z;
            w[7] = w1.w;
        }
        else
        {
            const uint4 wv =
                *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(a.norm_w) + col);
#pragma unroll
            for(int e = 0; e < 8; ++e)
                w[e] = bf16_to_f32(lane_bf16(wv, e));
        }
        uint32_t ob[8];
#pragma unroll
        for(int e = 0; e < 8; ++e)
            ob[e] = f32_to_bf16((bf16_to_f32(lane_bf16(yv, e)) * rstd) * w[e]);
        *reinterpret_cast<uint4*>(yrow + col) = pack8(ob);
    }
}

template <bool kPost, bool kIdentityPre>
__global__ void __launch_bounds__(kBlock) mhc_rows_gfx942_kernel(const RowArgs a)
{
    mhc_rows<kPost, kIdentityPre>(a);
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }

// One thread per row: the gates from the mixing dots (hi + lo products of the GEMM).
__global__ void __launch_bounds__(kBlock) mhc_gates_rows_gfx942_kernel(const GateArgs a)
{
    const int row = blockIdx.x * kBlock + threadIdx.x;
    if(row >= a.m)
        return;
    const float* d = a.dots + static_cast<int64_t>(row) * a.dot_t;
    float v[kMix];
#pragma unroll
    for(int i = 0; i < kMix; ++i)
        v[i] = d[i * a.dot_i] + d[(i + kMix) * a.dot_i];
    const float rs = 1.f / sqrtf(__builtin_fmaf(a.sq[2 * row], a.inv_k, a.rms_eps));
    const float s0 = a.scale[0], s1 = a.scale[1], s2 = a.scale[2];
    float pre[kHc], post[kHc], c[kHc * kHc];
#pragma unroll
    for(int j = 0; j < kHc; ++j)
    {
        pre[j]  = sigmoidf(v[j] * rs * s0 + a.base[j]) + a.pre_eps;
        post[j] = sigmoidf(v[kHc + j] * rs * s1 + a.base[kHc + j]) * a.post_mult;
    }
#pragma unroll
    for(int i = 0; i < kHc * kHc; ++i)
        c[i] = v[2 * kHc + i] * rs * s2 + a.base[2 * kHc + i];
#pragma unroll
    for(int j = 0; j < kHc; ++j)
    {
        float* r       = c + j * kHc;
        const float mx = fmaxf(fmaxf(r[0], r[1]), fmaxf(r[2], r[3]));
#pragma unroll
        for(int k = 0; k < kHc; ++k)
            r[k] = expf(r[k] - mx);
        const float s = (r[0] + r[1]) + (r[2] + r[3]);
#pragma unroll
        for(int k = 0; k < kHc; ++k)
            r[k] = r[k] / s + a.sk_eps;
    }
    // The first pass normalizes columns only: the softmax already normalized rows.
    for(int it = 0; it < a.iters; ++it)
    {
        if(it > 0)
        {
#pragma unroll
            for(int j = 0; j < kHc; ++j)
            {
                float* r      = c + j * kHc;
                const float s = (r[0] + r[1]) + (r[2] + r[3]) + a.sk_eps;
#pragma unroll
                for(int k = 0; k < kHc; ++k)
                    r[k] = r[k] / s;
            }
        }
#pragma unroll
        for(int k = 0; k < kHc; ++k)
        {
            const float s = (c[k] + c[kHc + k]) + (c[2 * kHc + k] + c[3 * kHc + k]) + a.sk_eps;
#pragma unroll
            for(int j = 0; j < kHc; ++j)
                c[j * kHc + k] = c[j * kHc + k] / s;
        }
    }
    reinterpret_cast<float4*>(a.pre)[row]  = make_float4(pre[0], pre[1], pre[2], pre[3]);
    reinterpret_cast<float4*>(a.post)[row] = make_float4(post[0], post[1], post[2], post[3]);
    float4* co = reinterpret_cast<float4*>(a.comb + static_cast<int64_t>(row) * (kHc * kHc));
#pragma unroll
    for(int j = 0; j < kHc; ++j)
        co[j] = make_float4(c[j * kHc], c[j * kHc + 1], c[j * kHc + 2], c[j * kHc + 3]);
}

// align: 16 for tensors the kernels load or store as 16-byte vectors, 4 for the
// FP32 tensors they read element by element.
void check_tensor(const aiter_tensor_t& t,
                  const aiter_tensor_t& ref,
                  AiterDtype dtype,
                  size_t numel,
                  const char* name,
                  size_t align = 16)
{
    AITER_CHECK(
        t.is_gpu() && t.device_id == ref.device_id, name, " must be on the residual device");
    AITER_CHECK(t.dtype() == dtype && t.is_contiguous() && t.numel() == numel,
                name,
                " has an invalid dtype, size or layout");
    AITER_CHECK(numel == 0 || reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0,
                name,
                " must be ",
                align,
                "-byte aligned");
}

} // namespace

void mega_mhc_rows_gfx942_phase1(aiter_tensor_t& residual_out,
                                 aiter_tensor_t& layer_input,
                                 aiter_tensor_t& sq,
                                 aiter_tensor_t& residual,
                                 aiter_tensor_t& sublayer_out,
                                 aiter_tensor_t& post_mix,
                                 aiter_tensor_t& comb_mix,
                                 aiter_tensor_t& pre_mix,
                                 aiter_tensor_t& norm_weight,
                                 float norm_eps,
                                 bool has_post,
                                 bool identity_pre)
{
    // A refused shape surfaces as a Python error rather than an abort.
    aiter_detail::AiterThrowGuard throw_guard;
    AITER_CHECK(residual.is_gpu() && residual.dim() == 3 && residual.size(1) == kHc,
                "residual must be a GPU (T, 4, H) tensor");
    const HipDeviceGuard guard(residual.device_id);
    // The row kernel maps one wave of 64 lanes to a row.
    AITER_CHECK(get_warp_size_func() == 64, "mega_mhc_rows_gfx942_phase1 requires wave64");
    const int64_t t = residual.size(0);
    const int64_t h = residual.size(2);
    AITER_CHECK(t >= 0 && t <= std::numeric_limits<int32_t>::max() / (kHc * kHc) && h > 0 &&
                    h % 8 == 0 && h <= std::numeric_limits<int32_t>::max() / kHc,
                "unsupported T or H: H must be a positive multiple of 8");
    AITER_CHECK(norm_weight.dtype() == AITER_DTYPE_bf16 || norm_weight.dtype() == AITER_DTYPE_fp32,
                "norm_weight must be BF16 or FP32");
    check_tensor(residual, residual, AITER_DTYPE_bf16, t * kHc * h, "residual");
    check_tensor(layer_input, residual, AITER_DTYPE_bf16, t * h, "layer_input");
    check_tensor(sq, residual, AITER_DTYPE_fp32, t * 2, "sq", 4);
    check_tensor(norm_weight, residual, norm_weight.dtype(), h, "norm_weight");
    if(has_post)
    {
        check_tensor(residual_out, residual, AITER_DTYPE_bf16, t * kHc * h, "residual_out");
        check_tensor(sublayer_out, residual, AITER_DTYPE_bf16, t * h, "sublayer_out");
        check_tensor(post_mix, residual, AITER_DTYPE_fp32, t * kHc, "post_mix", 4);
        check_tensor(comb_mix, residual, AITER_DTYPE_fp32, t * kHc * kHc, "comb_mix", 4);
    }
    if(!identity_pre)
        check_tensor(pre_mix, residual, AITER_DTYPE_fp32, t * kHc, "pre_mix", 4);
    if(t == 0)
        return;

    RowArgs args{};
    args.x          = has_post ? static_cast<const uint16_t*>(sublayer_out.data_ptr()) : nullptr;
    args.res        = static_cast<const uint16_t*>(residual.data_ptr());
    args.post_in    = has_post ? static_cast<const float*>(post_mix.data_ptr()) : nullptr;
    args.comb_in    = has_post ? static_cast<const float*>(comb_mix.data_ptr()) : nullptr;
    args.pre_prev   = identity_pre ? nullptr : static_cast<const float*>(pre_mix.data_ptr());
    args.norm_w     = norm_weight.data_ptr();
    args.res_out    = has_post ? static_cast<uint16_t*>(residual_out.data_ptr()) : nullptr;
    args.y          = static_cast<uint16_t*>(layer_input.data_ptr());
    args.sq         = static_cast<float*>(sq.data_ptr());
    args.x_stride   = has_post ? h : 0;
    args.res_stride = kHc * h;
    args.m          = static_cast<int32_t>(t);
    args.h          = static_cast<int32_t>(h);
    args.w_f32      = norm_weight.dtype() == AITER_DTYPE_fp32;
    args.norm_eps   = norm_eps;

    const hipStream_t stream = getCurrentHIPStream();
    const dim3 grid(static_cast<unsigned>((t + kRowsPerBlock - 1) / kRowsPerBlock));
#define AITER_MHC_ROWS_LAUNCH(POST, IDENTITY) \
    mhc_rows_gfx942_kernel<POST, IDENTITY><<<grid, kBlock, 0, stream>>>(args)
    if(has_post)
    {
        if(identity_pre)
            AITER_MHC_ROWS_LAUNCH(true, true);
        else
            AITER_MHC_ROWS_LAUNCH(true, false);
    }
    else
    {
        if(identity_pre)
            AITER_MHC_ROWS_LAUNCH(false, true);
        else
            AITER_MHC_ROWS_LAUNCH(false, false);
    }
#undef AITER_MHC_ROWS_LAUNCH
    HIP_CALL(hipGetLastError());
}

void mega_mhc_rows_gfx942_gates(aiter_tensor_t& next_pre,
                                aiter_tensor_t& post_out,
                                aiter_tensor_t& comb_out,
                                aiter_tensor_t& dots,
                                aiter_tensor_t& sq,
                                aiter_tensor_t& hc_scale,
                                aiter_tensor_t& hc_base,
                                int hidden,
                                float rms_eps,
                                float hc_pre_eps,
                                float hc_sinkhorn_eps,
                                float hc_post_mult,
                                int sinkhorn_repeat,
                                bool transposed)
{
    aiter_detail::AiterThrowGuard throw_guard;
    AITER_CHECK(next_pre.is_gpu() && next_pre.dim() == 2 && next_pre.size(1) == kHc,
                "next_pre must be a GPU (T, 4) tensor");
    const int64_t t = next_pre.size(0);
    AITER_CHECK(t >= 0 && t <= std::numeric_limits<int32_t>::max() / (kHc * kHc),
                "unsupported T");
    AITER_CHECK(hidden > 0 && hidden <= std::numeric_limits<int32_t>::max() / kHc,
                "unsupported H");
    AITER_CHECK(sinkhorn_repeat >= 1, "sinkhorn_repeat must be positive");
    check_tensor(next_pre, next_pre, AITER_DTYPE_fp32, t * kHc, "next_pre");
    check_tensor(post_out, next_pre, AITER_DTYPE_fp32, t * kHc, "post_out");
    check_tensor(comb_out, next_pre, AITER_DTYPE_fp32, t * kHc * kHc, "comb_out");
    check_tensor(sq, next_pre, AITER_DTYPE_fp32, t * 2, "sq", 4);
    check_tensor(hc_scale, next_pre, AITER_DTYPE_fp32, 3, "hc_scale", 4);
    check_tensor(hc_base, next_pre, AITER_DTYPE_fp32, kMix, "hc_base", 4);
    // The pack pads its 2 * kMix product columns to 64.
    constexpr int64_t kPackRows = 64;
    AITER_CHECK(dots.is_gpu() && dots.device_id == next_pre.device_id &&
                    dots.dtype() == AITER_DTYPE_fp32 && dots.dim() == 2 &&
                    reinterpret_cast<uintptr_t>(dots.data_ptr()) % 4 == 0,
                "dots must be a 2-D FP32 tensor on the residual device");
    int64_t dot_t, dot_i;
    if(transposed)
    {
        AITER_CHECK(dots.size(0) == 2 * kMix && dots.size(1) == t && dots.stride(1) == 1,
                    "dots must be (48, T) with unit column stride");
        dot_t = 1;
        dot_i = dots.stride(0);
    }
    else
    {
        AITER_CHECK(dots.size(0) == t && dots.size(1) == kPackRows && dots.stride(1) == 1,
                    "dots must be (T, 64) with unit column stride");
        dot_t = dots.stride(0);
        dot_i = 1;
    }
    if(t == 0)
        return;

    GateArgs args{};
    args.dots      = static_cast<const float*>(dots.data_ptr());
    args.sq        = static_cast<const float*>(sq.data_ptr());
    args.scale     = static_cast<const float*>(hc_scale.data_ptr());
    args.base      = static_cast<const float*>(hc_base.data_ptr());
    args.pre       = static_cast<float*>(next_pre.data_ptr());
    args.post      = static_cast<float*>(post_out.data_ptr());
    args.comb      = static_cast<float*>(comb_out.data_ptr());
    args.dot_t     = dot_t;
    args.dot_i     = dot_i;
    args.m         = static_cast<int32_t>(t);
    args.iters     = sinkhorn_repeat;
    args.inv_k     = static_cast<float>(1.0 / (static_cast<double>(kHc) * hidden));
    args.rms_eps   = rms_eps;
    args.pre_eps   = hc_pre_eps;
    args.sk_eps    = hc_sinkhorn_eps;
    args.post_mult = hc_post_mult;

    const HipDeviceGuard guard(next_pre.device_id);
    const hipStream_t stream = getCurrentHIPStream();
    mhc_gates_rows_gfx942_kernel<<<dim3(static_cast<unsigned>((t + kBlock - 1) / kBlock)),
                                   kBlock,
                                   0,
                                   stream>>>(args);
    HIP_CALL(hipGetLastError());
}

} // namespace aiter
