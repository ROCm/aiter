// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Horizontally fused Q/K RMSNorm + partial NeoX RoPE, with optional
// sparse-layer KV/index-cache insert. This ports the AME/vLLM operator into
// aiter's pybind/JIT extension style.

#include "fused_qknorm_idxrqknorm.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "aiter_dispatch.h"
#include "aiter_stream.h"
#include "gemm_dispatch_utils.h"
#include "aiter_opus_plus.h"
#include "opus/opus.hpp"
#include "quant_utils.cuh"

namespace aiter {
namespace fused_qknorm_idxrqknorm_ops {

constexpr int kHeadDim = 128;
constexpr int kNumLanes = 32;
constexpr int kElemsPerLane = kHeadDim / kNumLanes;

// ---- lane exchanges inside a 32-lane logical warp ----------------------------------------------
// __shfl_xor lowers to ds_bpermute (an LDS-pipe round trip per exchange). On gfx950 the xor-1/2/4/8
// partners are a DPP modifier of the consuming VALU op and xor-16 is v_permlane16_swap, so the
// norm / amax butterflies and the RoPE partner exchange cost a few cycles each instead of ~100.
// Technique of amd-kernels' norm_rope_nvfp4_insert; the lane map and the arithmetic are the
// shuffle version's.
template <int M>
__device__ __forceinline__ float xorLane(float x)
{
#if defined(__gfx950__)
    const int v = __builtin_bit_cast(int, x);
    int r;
    if constexpr(M == 1)
        r = __builtin_amdgcn_update_dpp(v, v, 0xB1, 0xF, 0xF, false); // quad_perm [1,0,3,2]
    else if constexpr(M == 2)
        r = __builtin_amdgcn_update_dpp(v, v, 0x4E, 0xF, 0xF, false); // quad_perm [2,3,0,1]
    else if constexpr(M == 4) // banks 1,3 take lane-4 (row_shr:4), banks 0,2 lane+4 (row_shl:4)
        r = __builtin_amdgcn_update_dpp(
            __builtin_amdgcn_update_dpp(v, v, 0x114, 0xF, 0xA, false), v, 0x104, 0xF, 0x5, false);
    else if constexpr(M == 8)
        r = __builtin_amdgcn_update_dpp(v, v, 0x128, 0xF, 0xF, false); // row_ror:8
    else
        return __shfl_xor(x, M, 32);
    return __builtin_bit_cast(float, r);
#else
    return __shfl_xor(x, M, 32);
#endif
}

// Sum over the 32 lanes (all five xor steps). The xor-16 step is commutative, so the unordered
// permlane16_swap pair is summed as is; the steps run in the order of warpReduceSum (16, 8, 4, 2,
// 1), so the result is bit-identical to it.
template <bool kBuiltin = false>
__device__ __forceinline__ float warpSum32(float x)
{
#if defined(__gfx950__)
    if constexpr(kBuiltin)
    {
        // the same swap as an asm that is not volatile: the scheduler may interleave and merge it
        // with other work (the builtin folds the two results of swap(v, v) into one register)
        unsigned a = __builtin_bit_cast(unsigned, x), b = a;
        asm("s_nop 1\n\tv_permlane16_swap_b32 %0, %1\n\ts_nop 1" : "+v"(a), "+v"(b));
        x = __builtin_bit_cast(float, a) + __builtin_bit_cast(float, b);
    }
    else
    {
        // v_permlane16_swap of x with itself leaves (row 0/2 value, row 1/3 value) in the two
        // registers of every lane. Inline asm: the compiler folds the two-result builtin to a
        // single register.
        unsigned a = __builtin_bit_cast(unsigned, x), b = a;
        asm volatile("s_nop 1\n\tv_permlane16_swap_b32 %0, %1\n\ts_nop 1" : "+v"(a), "+v"(b));
        x = __builtin_bit_cast(float, a) + __builtin_bit_cast(float, b);
    }
#else
    x += __shfl_xor(x, 16, 32);
#endif
    x += xorLane<8>(x);
    x += xorLane<4>(x);
    x += xorLane<2>(x);
    x += xorLane<1>(x);
    return x;
}

__device__ __forceinline__ float warpReduceSum(float val)
{
#pragma unroll
    for(int mask = 16; mask > 0; mask >>= 1)
    {
        val += __shfl_xor(val, mask, 32);
    }
    return val;
}

__device__ __forceinline__ float warpReduceMax(float val)
{
#pragma unroll
    for(int mask = 16; mask > 0; mask >>= 1)
    {
        val = fmaxf(val, __shfl_xor(val, mask, 32));
    }
    return val;
}

// Per-token dynamic quant scale = amax / fp8_max so the largest |value| maps to the
// fp8 max. The fp8 max is arch-dependent: OCP e4m3fn (448) on gfx950+, e4m3fnuz (240)
// on gfx942. opus::finfo<cache_t>::max() resolves this at compile time per arch and
// matches the opus::cast<fp8> hardware clamp range, so do NOT hardcode 448 here.
template <typename cache_t>
__device__ __forceinline__ float fp8Max()
{
    return static_cast<float>(opus::finfo<cache_t>::max());
}

template <typename scalar_t>
__device__ __forceinline__ void loadElems(const scalar_t* __restrict__ src,
                                          float (&elems)[kElemsPerLane])
{
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        elems[i] = static_cast<float>(src[i]);
    }
}

template <typename scalar_t>
__device__ __forceinline__ void storeElems(scalar_t* __restrict__ dst,
                                           const float (&elems)[kElemsPerLane])
{
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        dst[i] = static_cast<scalar_t>(elems[i]);
    }
}

template <typename scalar_t>
__device__ __forceinline__ void copyRawElems(const scalar_t* __restrict__ src,
                                             scalar_t* __restrict__ dst)
{
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
}

template <typename scalar_t, typename cache_t, vllm::Fp8KVCacheDataType kv_dt>
__device__ __forceinline__ void storeCacheElems(cache_t* __restrict__ dst,
                                                const float (&elems)[kElemsPerLane],
                                                float scale)
{
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        if constexpr(kv_dt == vllm::Fp8KVCacheDataType::kAuto)
        {
            dst[i] = static_cast<cache_t>(elems[i]);
        }
        else
        {
            const scalar_t rounded = static_cast<scalar_t>(elems[i]);
            dst[i] = opus::cast<cache_t>(static_cast<float>(rounded) / scale);
        }
    }
}

// index_q gather: qkv dtype, or unit-scale e4m3 (4787's q_idx contract; no scale tensor).
// When neither gather buffer is provided, write the packed qkv index-Q row (inplace).
template <typename scalar_t>
__device__ __forceinline__ void storeIndexQElems(scalar_t* __restrict__ index_q_out,
                                                 opus::fp8_t* __restrict__ index_q_fp8_out,
                                                 scalar_t* __restrict__ fallback_ptr,
                                                 const float (&elems)[kElemsPerLane],
                                                 int64_t token_idx,
                                                 int niq,
                                                 int iq_head,
                                                 int dim_base)
{
    const int64_t off = token_idx * static_cast<int64_t>(niq) * kHeadDim +
                        static_cast<int64_t>(iq_head) * kHeadDim + dim_base;
    if(index_q_fp8_out != nullptr)
    {
        storeCacheElems<scalar_t, opus::fp8_t, vllm::Fp8KVCacheDataType::kFp8E4M3>(
            index_q_fp8_out + off, elems, 1.0f);
    }
    else if(index_q_out != nullptr)
    {
        storeElems(index_q_out + off, elems);
    }
    else if(fallback_ptr != nullptr)
    {
        storeElems(fallback_ptr, elems);
    }
}

template <typename scalar_t, typename cache_t, vllm::Fp8KVCacheDataType kv_dt>
__device__ __forceinline__ void copyOrQuantizeCacheElems(const scalar_t* __restrict__ src,
                                                         cache_t* __restrict__ dst,
                                                         float scale)
{
    if constexpr(kv_dt == vllm::Fp8KVCacheDataType::kAuto)
    {
        copyRawElems(src, dst);
    }
    else
    {
        float elems[kElemsPerLane];
        loadElems(src, elems);
        storeCacheElems<scalar_t, cache_t, kv_dt>(dst, elems, scale);
    }
}

// Strided V store for the SHUFFLE (asm) layout: the kElemsPerLane elements owned
// by a lane are `stride` apart in the destination cache (V layout interleaves the
// intra-page position x-remainder between consecutive head-dim elements). Source
// is the raw (no norm/rope) qkv row, contiguous.
template <typename scalar_t, typename cache_t, vllm::Fp8KVCacheDataType kv_dt>
__device__ __forceinline__ void storeCacheElemsStrided(const scalar_t* __restrict__ src,
                                                       cache_t* __restrict__ dst,
                                                       int64_t stride,
                                                       float scale)
{
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        if constexpr(kv_dt == vllm::Fp8KVCacheDataType::kAuto)
        {
            dst[i * stride] = static_cast<cache_t>(src[i]);
        }
        else
        {
            dst[i * stride] = opus::cast<cache_t>(static_cast<float>(src[i]) / scale);
        }
    }
}

// What a lane reads from global memory for the norm and the rope: its kElemsPerLane norm weights
// and the cos / sin pair of each of its dims. They stay in the storage type (converting would
// make the loader wait for the loads), so a caller issues them together with the row's and
// converts when it computes. The loads are unconditional, so the compiler cannot fold them into
// the branches that use them: a lane without rotated dims reads (and ignores) a valid pair.
template <typename scalar_t>
struct NormRopeOperands
{
    scalar_t w[kElemsPerLane];
    scalar_t c[kElemsPerLane];
    scalar_t s[kElemsPerLane];
};

template <typename scalar_t>
__device__ __forceinline__ void loadNormWeights(const scalar_t* __restrict__ weight,
                                                int lane_id,
                                                NormRopeOperands<scalar_t>& ops)
{
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        ops.w[i] = weight[lane_id * kElemsPerLane + i];
    }
}

template <typename scalar_t>
__device__ __forceinline__ void loadRopeOperands(const scalar_t* __restrict__ cos_sin_cache,
                                                 int64_t pos,
                                                 int lane_id,
                                                 int rotary_dim,
                                                 NormRopeOperands<scalar_t>& ops)
{
    const int half   = rotary_dim / 2;
    const int dim0   = lane_id * kElemsPerLane;
    const int i_base = min(dim0 < half ? dim0 : dim0 - half, half - kElemsPerLane);
    const scalar_t* cos_ptr = cos_sin_cache + pos * rotary_dim;
    const scalar_t* sin_ptr = cos_ptr + half;
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        ops.c[i] = cos_ptr[i_base + i];
        ops.s[i] = sin_ptr[i_base + i];
    }
}

// RMSNorm (with the (1 + weight) form) and partial NeoX RoPE of one row, on the operands
// loadNormWeights / loadRopeOperands read.
template <typename scalar_t, bool kBuiltinSwap = false>
__device__ __forceinline__ void normAndRope(float (&elems)[kElemsPerLane],
                                            int lane_id,
                                            float eps,
                                            const NormRopeOperands<scalar_t>& ops,
                                            bool do_rope,
                                            int rotary_dim)
{
    float sumsq = 0.0f;
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        sumsq += elems[i] * elems[i];
    }
    sumsq = warpSum32<kBuiltinSwap>(sumsq);
    const float rms_rcp = rsqrtf(sumsq / static_cast<float>(kHeadDim) + eps);
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        elems[i] = elems[i] * rms_rcp * (1.0f + static_cast<float>(ops.w[i]));
    }

    if(do_rope)
    {
        const int half = rotary_dim / 2;
        const int dim0 = lane_id * kElemsPerLane;
        const bool in_rope = dim0 < rotary_dim;

        if(in_rope)
        {
            const bool first_half = dim0 < half;
            const int partner_lane = first_half ? (dim0 + half) / kElemsPerLane
                                                : (dim0 - half) / kElemsPerLane;
#pragma unroll
            for(int i = 0; i < kElemsPerLane; ++i)
            {
                const float c       = static_cast<float>(ops.c[i]);
                const float s       = static_cast<float>(ops.s[i]);
                // rotary_dim 64 (MiniMax-M3): partner_lane == lane ^ 8, a row_ror:8 DPP move
                const float partner = rotary_dim == 64 ? xorLane<8>(elems[i])
                                                       : __shfl(elems[i], partner_lane, 32);
                elems[i] = first_half ? elems[i] * c - partner * s : elems[i] * c + partner * s;
            }
        }
    }
}

// ---- MXFP4 row write (index K, main K/V) -----------------------------------------------
// One 128-token page is [128 x 64 B e2m1][128 x 4 B e8m0], 8704 B. Low nibble = even element,
// one e8m0 per 32 elements.
constexpr int kFp4PageTokens = 128;
constexpr int kFp4DataBytes  = kHeadDim / 2;  // packed e2m1 bytes per token
constexpr int kFp4ScaleBytes = kHeadDim / 32; // e8m0 bytes per token
constexpr int kFp4PageBytes  = kFp4PageTokens * (kFp4DataBytes + kFp4ScaleBytes);
// kElemsPerLane lanes of a 32-lane warp cover one head row; this many make one e8m0 group.
constexpr int kFp4LanesPerGroup = 32 / kElemsPerLane;

// ceil(log2(amax / 6)) + 127: copy of indexer_fp4_scale_e8m0 in cache_kernels.cu, pinned to
// per_1x32_f4_quant by the mxfp4_scale_rule mode of op_tests/test_fused_qknorm_idxrqknorm.py.
__device__ __forceinline__ uint8_t mxfp4ScaleE8m0(const float amax)
{
    constexpr float fp4_max     = static_cast<float>(opus::finfo<opus::fp4_t>::max());
    constexpr float inv_fp4_max = 1.0f / fp4_max;
    constexpr float eps_amax    = fp4_max * __builtin_bit_cast(float, 0x00800000u);

    const uint32_t bits = __builtin_bit_cast(uint32_t, fmaxf(amax, eps_amax) * inv_fp4_max);
    uint8_t exponent    = (bits >> 23) & 0xFF;
    if(exponent == 0xFF)
    {
        return exponent;
    }
    if(bits & 0x7FFFFF)
    {
        exponent += 1;
    }
    return exponent;
}

// Quantize one lane's kElemsPerLane elements of a head row into row `slot` of the MXFP4
// pages at `cache` (page = slot / 128 at s_block bytes, + head_off bytes). The elements are
// rounded to scalar_t first, so the bytes are the quantization of the row "auto" would store.
template <typename scalar_t>
__device__ __forceinline__ void storeMxfp4Row(uint8_t* __restrict__ cache,
                                              int64_t slot,
                                              int64_t s_block,
                                              int64_t head_off,
                                              const float (&elems)[kElemsPerLane],
                                              int lane_id)
{
    uint8_t* page = cache + (slot / kFp4PageTokens) * s_block + head_off;
    const int tok = static_cast<int>(slot % kFp4PageTokens);
    float v[kElemsPerLane];
    float local_amax = 0.0f;
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        v[i]       = static_cast<float>(static_cast<scalar_t>(elems[i]));
        local_amax = fmaxf(local_amax, fabsf(v[i]));
    }
#pragma unroll
    for(int mask = 1; mask < kFp4LanesPerGroup; mask <<= 1)
    {
        local_amax = fmaxf(local_amax, __shfl_xor(local_amax, mask, 32));
    }
    const uint8_t e8m0 = mxfp4ScaleE8m0(local_amax);
    const float scale  = __builtin_bit_cast(float, static_cast<uint32_t>(e8m0) << 23);

    uint16_t packed = 0;
#pragma unroll
    for(int j = 0; j < kElemsPerLane / 2; ++j)
    {
        const opus::fp32x2_t pair = {v[2 * j], v[2 * j + 1]};
        const uint8_t byte = __builtin_bit_cast(uint8_t, scaled_cast<opus::fp4_t>(pair, scale));
        packed |= static_cast<uint16_t>(byte) << (8 * j);
    }
    *reinterpret_cast<uint16_t*>(page + tok * kFp4DataBytes + lane_id * (kElemsPerLane / 2)) =
        packed;
    if(lane_id % kFp4LanesPerGroup == 0)
    {
        page[kFp4PageTokens * kFp4DataBytes + tok * kFp4ScaleBytes + lane_id / kFp4LanesPerGroup] =
            e8m0;
    }
}

// ---- NVFP4 row write (index K, main K/V) -----------------------------------------------
// e2m1 data + one e4m3 scale per 16 elements (4 lanes), no per-token scale. The arithmetic is
// that of the torch reference in op_tests/test_fused_qknorm_nvfp4.py, written as integer/compare
// routines (nv*Int) and, on gfx950, as the same conversions in hardware; the bytes are the same
// on every arch. Pages:
//   index page, 9216 B : [128 tok x 64 B e2m1][128 tok x 8 B e4m3]
//   KV page, 2*nkv*9216 B : [K: nkv x 8192 B data | nkv x 1024 B scale][V: same]
//     K data  t*64 + d/2           K scale in MFMA lane order (nvKScaleOff)
//     V data  ((t/8)*128 + d)*4 B, token t%8 is nibble t%8 of that 32-bit word; V scale g*128 + t
constexpr int kNvLanesPerGroup = 16 / kElemsPerLane;
constexpr int kNvTokens        = 128;
constexpr int kNvHeadData      = kNvTokens * (kHeadDim / 2);  // 8192
constexpr int kNvHeadScale     = kNvTokens * (kHeadDim / 16); // 1024
constexpr int kNvHeadSide      = kNvHeadData + kNvHeadScale;  // 9216 == an index page
constexpr int kNvIndexPage     = kNvHeadSide;

// e4m3fn byte of x in [0, 448], round to nearest even.
__device__ __forceinline__ uint32_t nvE4m3ByteInt(float x)
{
    const uint32_t bits   = __builtin_bit_cast(uint32_t, x);
    const uint32_t normal = ((bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20) - 960u;
    // subnormal (x < 2^-6): m * 2^-9, m = RNE(x * 512) by the 1.5 * 2^23 trick
    const uint32_t sub =
        static_cast<uint32_t>(static_cast<int>((x * 512.0f + 12582912.0f) - 12582912.0f));
    return x >= 0.015625f ? normal : sub;
}

__device__ __forceinline__ float nvE4m3ValueInt(uint32_t byte)
{
    const uint32_t e = byte >> 3, m = byte & 7u;
    return e > 0 ? __builtin_bit_cast(float, ((e + 120u) << 23) | (m << 20))
                 : static_cast<float>(m) * 0.001953125f;
}

// e2m1 code (sign in bit 3): nearest grid value, ties to the even code.
__device__ __forceinline__ uint32_t nvE2m1CodeInt(float y)
{
    const float a = fabsf(y);
    const int mag = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) +
                    (a >= 3.5f) + (a > 5.0f);
    return static_cast<uint32_t>(mag) | ((__builtin_bit_cast(uint32_t, y) >> 31) << 3);
}

// The same three on gfx950's converts (RNE, the same grids), which are a few instructions each
// instead of a compare / select chain. They give the same bytes as the integer routines for every
// input of the quantizer below: the e2m1 code on all 2^32 fp32 bit patterns, the e4m3 byte on all
// of [0, 448], the e4m3 value on every byte it is given (0 .. 0x7E). op_tests/test_fused_qknorm_nvfp4.py
// checks the kernel against a torch oracle. The integer routines stay as the other arches' path.
// Like them, the quantizer needs gs > 0 (a negative scale gives a negative sf, which is outside
// the e4m3 byte's [0, 448] and where the two differ).
#if defined(__gfx950__)

// x in [0, 448] (the mask drops the sign of -0). Past 448 the convert gives NaN.
__device__ __forceinline__ uint32_t nvE4m3ByteHw(float x)
{
    int w = 0;
    w     = __builtin_amdgcn_cvt_pk_fp8_f32(x, 0.0f, w, 0);
    return static_cast<uint32_t>(w) & 0x7Fu;
}

__device__ __forceinline__ float nvE4m3ValueHw(uint32_t byte)
{
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(byte), 0);
}

// Four e2m1 codes as nibbles, element 0 lowest. The convert gives a NaN the largest magnitude;
// the integer code gives it magnitude 0 (every compare is false), so a NaN is first replaced by
// the zero of its sign. Infinities saturate to the largest magnitude in both.
__device__ __forceinline__ uint32_t nvE2m1PackHw(const float (&y)[kElemsPerLane])
{
    float t[kElemsPerLane];
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        t[i] = y[i] != y[i] ? __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, y[i]) &
                                                            0x80000000u)
                            : y[i];
    }
    uint32_t w = 0;
    w          = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(w, t[0], t[1], 1.0f, 0);
    w          = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(w, t[2], t[3], 1.0f, 1);
    return w & 0xFFFFu;
}
#endif

__device__ __forceinline__ uint32_t nvE4m3Byte(float x)
{
#if defined(__gfx950__)
    return nvE4m3ByteHw(x);
#else
    return nvE4m3ByteInt(x);
#endif
}

__device__ __forceinline__ float nvE4m3Value(uint32_t byte)
{
#if defined(__gfx950__)
    return nvE4m3ValueHw(byte);
#else
    return nvE4m3ValueInt(byte);
#endif
}

// Four e2m1 codes of y as nibbles, element 0 lowest.
__device__ __forceinline__ uint32_t nvE2m1Pack(const float (&y)[kElemsPerLane])
{
#if defined(__gfx950__)
    return nvE2m1PackHw(y);
#else
    return nvE2m1CodeInt(y[0]) | (nvE2m1CodeInt(y[1]) << 4) | (nvE2m1CodeInt(y[2]) << 8) |
           (nvE2m1CodeInt(y[3]) << 12);
#endif
}

// Correctly rounded 1/d without the denormal-mode switching and ~25-instruction expansion of
// __fdiv_rn: v_rcp_f32 refined by two FMA Newton steps. Identical to __fdiv_rn(1, d) over every
// positive normal fp32 (2^31 patterns, exhaustive on gfx950); outside [2^-100, 2^100] (and for 0 /
// inf / nan) it falls back to __fdiv_rn.
__device__ __forceinline__ float rcpRN(float d)
{
#if !defined(__gfx950__)
    return __fdiv_rn(1.0f, d);
#else
    const float a = fabsf(d);
    if(!(a >= 0x1p-100f && a <= 0x1p100f))
    {
        return __fdiv_rn(1.0f, d);
    }
    float r        = __builtin_amdgcn_rcpf(d);
    const float e  = fmaf(-d, r, 1.0f);
    r              = fmaf(r, e, r);
    const float e2 = fmaf(-d, r, 1.0f);
    return fmaf(r, e2, r);
#endif
}

// One lane's kElemsPerLane elements (already scalar_t-rounded) -> its four codes as nibbles
// (element 0 lowest) + the group's scale byte.
template <bool kPf = false>
__device__ __forceinline__ uint32_t nvQuantLane(const float (&v)[kElemsPerLane],
                                                float gs,
                                                uint32_t& packed,
                                                float rgs = 0.0f) // kPf: rcpRN(gs), hoisted
{
    float amax = 0.0f;
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    static_assert(kNvLanesPerGroup == 4, "the xor-1/2 exchanges below span one group");
    amax = fmaxf(amax, xorLane<1>(amax));
    amax = fmaxf(amax, xorLane<2>(amax));
    const float one_sixth = 0.1666666716337204f; // float32(1/6), as the torch reference
    const float sf        = fminf(amax * one_sixth * (kPf ? rgs : rcpRN(gs)), 448.0f);
    const uint32_t sbyte  = nvE4m3Byte(sf);
    const float sv        = nvE4m3Value(sbyte);
    const float quant     = sv != 0.0f ? rcpRN(sv * gs) : 0.0f;
    float y[kElemsPerLane];
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        y[i] = v[i] * quant;
    }
    packed = nvE2m1Pack(y);
    return sbyte;
}

// token-major data (low nibble = even element); the callers write the scale bytes. The store
// assumes no alignment (the row layout's planes may start at any byte).
__device__ __forceinline__ void
nvStoreRowData(uint8_t* __restrict__ data_row, int lane_id, uint32_t packed)
{
    const uint16_t bytes = static_cast<uint16_t>(packed);
    __builtin_memcpy(data_row + lane_id * (kElemsPerLane / 2), &bytes, sizeof(bytes));
}

// K scale byte offset (MFMA lane order) of token pos, group g, inside a head's scale region.
__device__ __forceinline__ int nvKScaleOff(int pos, int g)
{
    const int r = pos % 32;
    const int n = 4 * (r / 8) + r % 4;
    return ((((pos / 32) * 4 + g / 2) * 16 + n) * 2 + (r % 8) / 4) * 2 + g % 2;
}

// Index-K row of token `pos` in a 9216 B page (main K uses storeNvfp4KRow).
// kRows: a row of the NVFP4 row layout (NvRows below) instead: `page` is the payload of the
// row's (page, head) and `scales` its scale rows, and the sign of a code is the row layout's.
// That layout's rule is the one of ATOM's Triton NVFP4 stores (kv_nvfp4_store, index_fp4_store):
// scale = e4m3(amax / 6), codes = e2m1(x * (1 / scale)), in IEEE arithmetic. The scale byte and
// the magnitudes are nvQuantLane's with gs = 1: amax * float32(1/6) rounds to the e4m3 byte of
// amax / 6 for every bf16 / fp16 amax (all of them checked; not so for every fp32). A code is
// signed where x < 0 and the scale byte is not 0, so -0, a NaN and every element of a
// zero-scale group code +0. The sign is read from x's bits, because this file is built with
// fp32 denormals flushed and the product may be one (it is never zero for a non-zero x and
// scale).
template <typename scalar_t, bool kRound = true, bool kPf = false, bool kRows = false>
__device__ __forceinline__ void storeNvfp4IndexRow(uint8_t* __restrict__ page,
                                                   int pos,
                                                   const float (&elems)[kElemsPerLane],
                                                   int lane_id,
                                                   float rgs                   = 0.0f,
                                                   uint8_t* __restrict__ scales = nullptr)
{
    static_assert(!kRows || sizeof(scalar_t) == 2, "the row layout's scale rule: 16-bit dtypes");
    float v[kElemsPerLane];
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        // kRound = false: the caller passes values already rounded to scalar_t
        v[i] = kRound ? static_cast<float>(static_cast<scalar_t>(elems[i])) : elems[i];
    }
    uint32_t packed;
    const uint32_t sb = nvQuantLane<kPf>(v, 1.0f, packed, rgs);
    if constexpr(kRows)
    {
        packed &= 0x7777u;
#pragma unroll
        for(int i = 0; i < kElemsPerLane; ++i)
        {
            // x < 0 (not -0, not NaN) with a non-zero scale
            const uint32_t bits = __builtin_bit_cast(uint32_t, v[i]);
            if(sb != 0 && bits > 0x80000000u && bits <= 0xFF800000u)
            {
                packed |= 8u << (4 * i);
            }
        }
    }
    nvStoreRowData(page + pos * (kHeadDim / 2), lane_id, packed);
    if(lane_id % kNvLanesPerGroup == 0)
    {
        if constexpr(kRows)
        {
            scales[pos * (kHeadDim / 16) + lane_id / kNvLanesPerGroup] = sb;
        }
        else
        {
            page[kNvHeadData + pos * (kHeadDim / 16) + lane_id / kNvLanesPerGroup] = sb;
        }
    }
}

template <typename scalar_t, bool kRound = true, bool kPf = false>
__device__ __forceinline__ void storeNvfp4KRow(uint8_t* __restrict__ page,
                                               int nkv,
                                               int head,
                                               int pos,
                                               float gs,
                                               const float (&elems)[kElemsPerLane],
                                               int lane_id,
                                               float rgs = 0.0f)
{
    float v[kElemsPerLane];
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        // kRound = false: the caller passes values already rounded to scalar_t
        v[i] = kRound ? static_cast<float>(static_cast<scalar_t>(elems[i])) : elems[i];
    }
    uint32_t packed;
    const uint32_t sb = nvQuantLane<kPf>(v, gs, packed, rgs);
    nvStoreRowData(page + head * kNvHeadData + pos * (kHeadDim / 2), lane_id, packed);
    if(lane_id % kNvLanesPerGroup == 0)
    {
        page[nkv * kNvHeadData + head * kNvHeadScale +
             nvKScaleOff(pos, lane_id / kNvLanesPerGroup)] = sb;
    }
}

// V of token `pos` alone: its nibble of each element's word, atomic xor (other tokens of the
// octet, in this or another warp, share the word).
template <typename scalar_t>
__device__ __forceinline__ void storeNvfp4VToken(uint8_t* __restrict__ page,
                                                 int nkv,
                                                 int head,
                                                 int pos,
                                                 float gs,
                                                 const scalar_t (&row)[kElemsPerLane],
                                                 int lane_id)
{
    uint32_t* words = reinterpret_cast<uint32_t*>(page + nkv * kNvHeadSide + head * kNvHeadData +
                                                  (pos / 8) * 512) +
                      lane_id * kElemsPerLane;
    const int shift = ((pos % 8) / 2) * 8 + (pos % 2) * 4;
    const uint4 old = *reinterpret_cast<const uint4*>(words); // in flight during the quantization
    float v[kElemsPerLane];
    loadElems(row, v);
    uint32_t packed;
    const uint32_t sb = nvQuantLane(v, gs, packed);
    // The nibble of token `pos` is written by this token only (a slot is written once per call), so
    // one xor of (old ^ new) << shift per word lands it without disturbing the other tokens'
    // nibbles of the octet (they flip disjoint bits, and xors commute): two 64-bit atomics per lane
    // instead of 4 x (and + or). `old` is a plain load issued before the quantization; only its own
    // nibble is used, and no other token changes that nibble.
    const uint32_t d0 = ((((old.x >> shift) ^ (packed >> 0)) & 0xFu) << shift);
    const uint32_t d1 = ((((old.y >> shift) ^ (packed >> 4)) & 0xFu) << shift);
    const uint32_t d2 = ((((old.z >> shift) ^ (packed >> 8)) & 0xFu) << shift);
    const uint32_t d3 = ((((old.w >> shift) ^ (packed >> 12)) & 0xFu) << shift);
    using u64 = unsigned long long;
    u64* w64  = reinterpret_cast<u64*>(words);
    atomicXor(w64, static_cast<u64>(d0) | (static_cast<u64>(d1) << 32));
    atomicXor(w64 + 1, static_cast<u64>(d2) | (static_cast<u64>(d3) << 32));
    if(lane_id % kNvLanesPerGroup == 0)
    {
        page[nkv * (kNvHeadSide + kNvHeadData) + head * kNvHeadScale +
             (lane_id / kNvLanesPerGroup) * kNvTokens + pos] = sb;
    }
}

// ---- NVFP4 row layout --------------------------------------------------------------------
// Per (page, kv head) a token-major payload [128 tok x 64 B e2m1] (low nibble = even element)
// and its scale plane [128 tok x 8 B e4m3], each plane its own tensor with its own strides: the
// layout of the MiniMax-M3 sparse NVFP4 pool (ATOM) and of the NVFP4 K/V the FlyDSL paged decode
// reads. No global scale; the row is rounded to scalar_t first (the row "auto" would store),
// then written by storeNvfp4IndexRow's kRows form (gs = 1 and its reciprocal hoisted).
// NvRows: the arguments the page-128 ones do not carry, strides in bytes. The K/V payloads
// kv_cache_k / kv_cache_v take their page and head strides in k/v_s_block and k/v_s_head.
struct NvRows
{
    // K/V scale planes k_scale / v_scale, byte [pages, nkv, 128, 8].
    int64_t k_scale_page = 0;
    int64_t k_scale_head = 0;
    int64_t v_scale_page = 0;
    int64_t v_scale_head = 0;
    // Index rows (kNvIndexRows): index_cache is the e2m1 payload [pages, 128, 64] and
    // index_scale its E4M3 plane [pages, 128, 8], each with its page stride.
    uint8_t* index_scale     = nullptr;
    int64_t index_page       = 0;
    int64_t index_scale_page = 0;
};

template <typename scalar_t,
          typename cache_t,
          typename index_cache_t,
          vllm::Fp8KVCacheDataType kv_dt,
          vllm::Fp8KVCacheDataType index_dt,
          bool kPerTokenKVScale,
          bool kStaticKVScale,
          bool kIsSparse,
          bool kProcessIndex,
          bool kInsertKV,
          bool kAsmLayout,
          bool kIndexFp4,
          bool kKvFp4,
          bool kNvfp4,
          bool kQFp8,
          bool kNvRows      = false,
          bool kNvIndexRows = false>
__global__ void fusedQKNormIdxrQKNormKernel(
    scalar_t* __restrict__ qkv,
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ index_q_out,
    opus::fp8_t* __restrict__ index_q_fp8_out,
    const scalar_t* __restrict__ q_norm_w,
    const scalar_t* __restrict__ k_norm_w,
    const scalar_t* __restrict__ iq_norm_w,
    const scalar_t* __restrict__ ik_norm_w,
    const scalar_t* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    const int64_t* __restrict__ index_slot_mapping,
    cache_t* __restrict__ kv_cache_k,
    cache_t* __restrict__ kv_cache_v,
    index_cache_t* __restrict__ index_cache,
    // Per-token dynamic-quant OUTPUT dequant scales (fp8 per-token path only).
    // Null for the SGLang unit-scale fp8 contract. Layout mirrors
    // reshape_and_cache_with_pertoken_quant:
    //   asm_layout : [num_blocks, num_kv_heads, block_size]
    //     idx = block_idx*(nkv*block_size) + head*block_size + block_offset
    //   page-128   : [num_kv_heads, max_kv_tokens]
    //     idx = head*max_kv_tokens + slot
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    float eps,
    int rotary_dim,
    int num_tokens,
    int nq,
    int nkv,
    int niq,
    int block_size,
    int x,
    int max_kv_tokens,
    // page-128 (asm_layout=false) strides for the separate K/V caches
    // (each [num_blocks, block_size, num_kv_heads, head_dim]); unused when kAsmLayout.
    int64_t k_s_block,
    int64_t k_s_token,
    int64_t k_s_head,
    int64_t v_s_block,
    int64_t v_s_token,
    int64_t v_s_head,
    // Main Q as unit-scale e4m3 (kQFp8 only; replaces the q_out row).
    opus::fp8_t* __restrict__ q_fp8_out,
    // The NVFP4 row layout's scale-plane strides (kNvRows) and index rows (kNvIndexRows).
    NvRows nv_rows)
{
    // NVFP4 is K, V and index-K pages together: never a fallback to the MXFP4 stores.
    static_assert(!kNvfp4 || (kKvFp4 && kIndexFp4), "kNvfp4 requires kKvFp4 and kIndexFp4");
    // The NVFP4 row-layout K/V: k_scale / v_scale are its scale planes (bytes), the payload
    // strides are k/v_s_block and k/v_s_head, the scale-plane strides nv_rows.k/v_scale_*.
    static_assert(!kNvRows || (kKvFp4 && !kNvfp4 && !kIndexFp4),
                  "kNvRows is the main K/V NVFP4 row layout, without fp4 index pages");
    // The NVFP4 index row layout comes with the row-layout K/V: index_cache is its payload,
    // nv_rows.index_* its scale plane and page strides.
    static_assert(!kNvIndexRows || kNvRows, "kNvIndexRows requires kNvRows");
    const int warps_per_block = blockDim.x / 32;
    const int lane_id = threadIdx.x % 32;
    const int global_warp_idx = blockIdx.x * warps_per_block + (threadIdx.x / 32);

    const int v_slots = kInsertKV ? nkv : 0;
    const int idx_slots = kProcessIndex ? niq + 1 : 0;
    const int slots_per_token = nq + nkv + v_slots + idx_slots;
    const int token_idx = global_warp_idx / slots_per_token;
    const int slot = global_warp_idx % slots_per_token;
    if(token_idx >= num_tokens)
    {
        return;
    }

    const int k_begin = nq;
    const int v_begin = nq + nkv;
    const int iq_begin = nq + nkv + v_slots;
    const int ik_slot = iq_begin + niq;
    const bool is_q = slot < k_begin;
    const bool is_k = slot >= k_begin && slot < v_begin;
    bool is_v = false;
    if constexpr(kInsertKV)
    {
        is_v = slot >= v_begin && slot < v_begin + nkv;
    }
    bool is_iq = false;
    bool is_ik = false;
    if constexpr(kProcessIndex)
    {
        is_iq = slot >= iq_begin && slot < ik_slot;
        is_ik = slot == ik_slot;
    }

    const int dim_base = lane_id * kElemsPerLane;
    const int qkv_row = (nq + 2 * nkv + (kIsSparse ? (niq + 1) : 0)) * kHeadDim;

    scalar_t* row_ptr = nullptr;
    const scalar_t* norm_w = nullptr;
    bool do_rope = true;
    int head = 0;

    if(is_q)
    {
        row_ptr = qkv + static_cast<int64_t>(token_idx) * qkv_row + slot * kHeadDim;
        norm_w = q_norm_w;
    }
    else if(is_k)
    {
        head = slot - k_begin;
        row_ptr = qkv + static_cast<int64_t>(token_idx) * qkv_row + slot * kHeadDim;
        norm_w = k_norm_w;
    }
    else if(is_v)
    {
        head = slot - v_begin;
        row_ptr = qkv + static_cast<int64_t>(token_idx) * qkv_row + slot * kHeadDim;
        do_rope = false;
    }
    else if constexpr(kProcessIndex)
    {
        if(is_iq)
        {
            const int ih = slot - iq_begin;
            row_ptr =
                qkv + static_cast<int64_t>(token_idx) * qkv_row +
                (nq + 2 * nkv + ih) * kHeadDim;
            norm_w = iq_norm_w;
        }
        else
        {
            row_ptr =
                qkv + static_cast<int64_t>(token_idx) * qkv_row +
                (nq + 2 * nkv + niq) * kHeadDim;
            norm_w = ik_norm_w;
        }
    }

    scalar_t* store_ptr = row_ptr;
    if(is_q && q_out != nullptr)
    {
        store_ptr = q_out + static_cast<int64_t>(token_idx) * nq * kHeadDim + slot * kHeadDim;
    }

    // The row and slot_mapping are loaded here, before the V branch, which uses both: the loads
    // are in flight while the rest of the loads (position, norm weight, cos / sin) issue below,
    // not chained behind them. V reuses `raw` so that the compiler keeps the row load here
    // instead of sinking it past the branch into the non-V path.
    scalar_t raw[kElemsPerLane];
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        raw[i] = row_ptr[dim_base + i];
    }

    int64_t slot_val = -1;
    bool has_slot    = false;
    if constexpr(kInsertKV)
    {
        if constexpr(kProcessIndex)
        {
            slot_val = (is_ik ? index_slot_mapping : slot_mapping)[token_idx];
            has_slot = is_ik || is_k || is_v;
        }
        else
        {
            slot_val = slot_mapping[token_idx];
            has_slot = is_k || is_v;
        }
    }

    if constexpr(kInsertKV)
    {
        if(is_v)
        {
            const int64_t mapped_slot = has_slot ? slot_val : -1;
            if constexpr(kKvFp4)
            {
                if constexpr(kNvRows)
                {
                    if(mapped_slot >= 0)
                    {
                        // NVFP4 row-layout main V: the raw row (already in scalar_t).
                        float velems[kElemsPerLane];
                        loadElems(raw, velems);
                        const int64_t page = mapped_slot / kNvTokens;
                        storeNvfp4IndexRow<scalar_t, false, true, true>(
                            reinterpret_cast<uint8_t*>(kv_cache_v) + head * v_s_head +
                                page * v_s_block,
                            static_cast<int>(mapped_slot % kNvTokens),
                            velems,
                            lane_id,
                            1.0f,
                            reinterpret_cast<uint8_t*>(v_scale) + head * nv_rows.v_scale_head +
                                page * nv_rows.v_scale_page);
                    }
                }
                else if constexpr(kNvfp4)
                {
                    if(mapped_slot >= 0)
                    {
                        // NVFP4 main V: the raw row, its nibbles of the octet's words by atomic
                        // and/or (the other tokens of the octet, in any warp, share the words).
                        // Caller contract: no two tokens of one step write the same slot.
                        uint8_t* page = reinterpret_cast<uint8_t*>(kv_cache_v) +
                                        (mapped_slot / kNvTokens) * v_s_block;
                        storeNvfp4VToken<scalar_t>(page,
                                                   nkv,
                                                   head,
                                                   static_cast<int>(mapped_slot % kNvTokens),
                                                   *v_scale,
                                                   raw,
                                                   lane_id);
                    }
                }
                else if(mapped_slot >= 0)
                {
                    // MXFP4 main V: the raw row, one e8m0 per 32 elements (8 lanes).
                    float velems[kElemsPerLane];
                    loadElems(raw, velems);
                    storeMxfp4Row<scalar_t>(reinterpret_cast<uint8_t*>(kv_cache_v),
                                            mapped_slot,
                                            v_s_block,
                                            static_cast<int64_t>(head) * v_s_head,
                                            velems,
                                            lane_id);
                }
            }
            else if(mapped_slot >= 0)
            {
                // Per-token dynamic quant: amax over the lane's raw V elems, then a
                // full-warp max -> the (token, head) head-dim amax. scale = amax/FP8_MAX.
                float v_scale_val = 1.0f;
                if constexpr(kv_dt != vllm::Fp8KVCacheDataType::kAuto &&
                             kPerTokenKVScale)
                {
                    float local_amax = 0.0f;
#pragma unroll
                    for(int i = 0; i < kElemsPerLane; ++i)
                    {
                        local_amax = fmaxf(local_amax,
                                           fabsf(static_cast<float>(row_ptr[dim_base + i])));
                    }
                    const float amax = warpReduceMax(local_amax);
                    v_scale_val = (amax > 0.0f) ? amax / fp8Max<cache_t>() : 1.0f;
                    if(lane_id == 0)
                    {
                        const int64_t b = mapped_slot / block_size;
                        const int64_t t = mapped_slot % block_size;
                        const int64_t scale_idx =
                            kAsmLayout
                                ? (b * (static_cast<int64_t>(nkv) * block_size) +
                                   static_cast<int64_t>(head) * block_size + t)
                                : (static_cast<int64_t>(head) * max_kv_tokens + mapped_slot);
                        v_scale[scale_idx] = v_scale_val;
                    }
                }
                else if constexpr(kStaticKVScale)
                {
                    v_scale_val = *v_scale;
                }
                if constexpr(kAsmLayout)
                {
                    // V SHUFFLE: [num_blocks, num_kv_heads, block_size/x, head_dim, x]
                    //   off(d) = b*(nkv*hd*bs) + h*(hd*bs) + (t/x)*(hd*x) + d*x + (t%x)
                    // The kElemsPerLane elements of a lane (consecutive d) are x apart.
                    const int64_t b = mapped_slot / block_size;
                    const int64_t t = mapped_slot % block_size;
                    const int64_t v_base =
                        b * (static_cast<int64_t>(nkv) * kHeadDim * block_size) +
                        static_cast<int64_t>(head) * kHeadDim * block_size +
                        (t / x) * (static_cast<int64_t>(kHeadDim) * x) +
                        static_cast<int64_t>(dim_base) * x + (t % x);
                    storeCacheElemsStrided<scalar_t, cache_t, kv_dt>(
                        row_ptr + dim_base, kv_cache_v + v_base, x, v_scale_val);
                }
                else
                {
                    // page-128 V cache [num_blocks, block_size, num_kv_heads, head_dim]
                    const int64_t b = mapped_slot / block_size;
                    const int64_t t = mapped_slot % block_size;
                    const int64_t off =
                        b * v_s_block + t * v_s_token + head * v_s_head;
                    copyOrQuantizeCacheElems<scalar_t, cache_t, kv_dt>(
                        row_ptr + dim_base, kv_cache_v + off + dim_base, v_scale_val);
                }
            }
            return;
        }
    }

    // Past the V branch every warp has a norm weight and rotates. All the loads of the norm and
    // the rope are issued together, none behind a condition (which the compiler would fold into
    // the code that uses them, waiting for each right after issuing it): position, weight, then
    // cos / sin once the position is back. They stay in the storage type until they are used.
    NormRopeOperands<scalar_t> ops;
    const int64_t pos = positions[token_idx];
    loadNormWeights(norm_w, lane_id, ops);
    loadRopeOperands(cos_sin_cache, pos, lane_id, rotary_dim, ops);
    float elems[kElemsPerLane];
    loadElems(raw, elems);
    normAndRope(elems, lane_id, eps, ops, do_rope, rotary_dim);
    const int64_t mapped_slot = has_slot ? slot_val : -1;

    if constexpr(kInsertKV)
    {
        if(is_q)
        {
            if constexpr(kQFp8)
            {
                // Saturate (+-inf too); the compares keep NaN a NaN.
                const float fp8_max = fp8Max<opus::fp8_t>();
#pragma unroll
                for(int i = 0; i < kElemsPerLane; ++i)
                {
                    elems[i] = elems[i] > fp8_max    ? fp8_max
                               : elems[i] < -fp8_max ? -fp8_max
                                                     : elems[i];
                }
                storeCacheElems<scalar_t, opus::fp8_t, vllm::Fp8KVCacheDataType::kFp8E4M3>(
                    q_fp8_out + static_cast<int64_t>(token_idx) * nq * kHeadDim +
                        slot * kHeadDim + dim_base,
                    elems,
                    1.0f);
            }
            else
            {
                storeElems(store_ptr + dim_base, elems);
            }
        }
        if constexpr(kProcessIndex)
        {
            if(is_iq)
            {
                storeIndexQElems(index_q_out,
                                 index_q_fp8_out,
                                 store_ptr + dim_base,
                                 elems,
                                 token_idx,
                                 niq,
                                 slot - iq_begin,
                                 dim_base);
            }
        }

        if(mapped_slot >= 0)
        {
            if constexpr(kProcessIndex)
            {
                if(is_ik)
                {
                    if constexpr(kNvIndexRows)
                    {
                        const int64_t page = mapped_slot / kNvTokens;
                        storeNvfp4IndexRow<scalar_t, true, true, true>(
                            reinterpret_cast<uint8_t*>(index_cache) + page * nv_rows.index_page,
                            static_cast<int>(mapped_slot % kNvTokens),
                            elems,
                            lane_id,
                            1.0f,
                            nv_rows.index_scale + page * nv_rows.index_scale_page);
                    }
                    else if constexpr(kNvfp4)
                    {
                        storeNvfp4IndexRow<scalar_t>(reinterpret_cast<uint8_t*>(index_cache) +
                                                         (mapped_slot / kNvTokens) * kNvIndexPage,
                                                     static_cast<int>(mapped_slot % kNvTokens),
                                                     elems,
                                                     lane_id);
                    }
                    else if constexpr(kIndexFp4)
                    {
                        storeMxfp4Row<scalar_t>(reinterpret_cast<uint8_t*>(index_cache),
                                                mapped_slot,
                                                kFp4PageBytes,
                                                0,
                                                elems,
                                                lane_id);
                    }
                    else
                    {
                        storeCacheElems<scalar_t, index_cache_t, index_dt>(
                            index_cache + mapped_slot * kHeadDim + dim_base, elems, 1.0f);
                    }
                }
            }
            if constexpr(kKvFp4)
            {
                if(is_k)
                {
                    if constexpr(kNvRows)
                    {
                        const int64_t page = mapped_slot / kNvTokens;
                        storeNvfp4IndexRow<scalar_t, true, true, true>(
                            reinterpret_cast<uint8_t*>(kv_cache_k) + head * k_s_head +
                                page * k_s_block,
                            static_cast<int>(mapped_slot % kNvTokens),
                            elems,
                            lane_id,
                            1.0f,
                            reinterpret_cast<uint8_t*>(k_scale) + head * nv_rows.k_scale_head +
                                page * nv_rows.k_scale_page);
                    }
                    else if constexpr(kNvfp4)
                    {
                        storeNvfp4KRow<scalar_t>(reinterpret_cast<uint8_t*>(kv_cache_k) +
                                                     (mapped_slot / kNvTokens) * k_s_block,
                                                 nkv,
                                                 head,
                                                 static_cast<int>(mapped_slot % kNvTokens),
                                                 *k_scale,
                                                 elems,
                                                 lane_id);
                    }
                    else
                    {
                        storeMxfp4Row<scalar_t>(reinterpret_cast<uint8_t*>(kv_cache_k),
                                                mapped_slot,
                                                k_s_block,
                                                static_cast<int64_t>(head) * k_s_head,
                                                elems,
                                                lane_id);
                    }
                }
            }
            else if(is_k)
            {
                // Per-token dynamic quant: amax over the lane's post-norm/rope K elems,
                // then a full-warp max -> the (token, head) head-dim amax.
                float k_scale_val = 1.0f;
                if constexpr(kv_dt != vllm::Fp8KVCacheDataType::kAuto &&
                             kPerTokenKVScale)
                {
                    float local_amax = 0.0f;
#pragma unroll
                    for(int i = 0; i < kElemsPerLane; ++i)
                    {
                        local_amax = fmaxf(local_amax, fabsf(elems[i]));
                    }
                    const float amax = warpReduceMax(local_amax);
                    k_scale_val = (amax > 0.0f) ? amax / fp8Max<cache_t>() : 1.0f;
                    if(lane_id == 0)
                    {
                        const int64_t b = mapped_slot / block_size;
                        const int64_t t = mapped_slot % block_size;
                        const int64_t scale_idx =
                            kAsmLayout
                                ? (b * (static_cast<int64_t>(nkv) * block_size) +
                                   static_cast<int64_t>(head) * block_size + t)
                                : (static_cast<int64_t>(head) * max_kv_tokens + mapped_slot);
                        k_scale[scale_idx] = k_scale_val;
                    }
                }
                else if constexpr(kStaticKVScale)
                {
                    k_scale_val = *k_scale;
                }
                if constexpr(kAsmLayout)
                {
                    // K SHUFFLE: [num_blocks, num_kv_heads, head_dim/x, block_size, x]
                    //   off(d) = b*(nkv*(hd/x)*bs*x) + h*((hd/x)*bs*x)
                    //            + (d/x)*(bs*x) + t*x + (d%x)
                    // kElemsPerLane <= x, so a lane's elements share d/x and (d%x) runs
                    // contiguously -> a contiguous run of kElemsPerLane in the cache.
                    const int64_t b = mapped_slot / block_size;
                    const int64_t t = mapped_slot % block_size;
                    const int d0 = dim_base;  // = lane_id * kElemsPerLane
                    const int64_t k_off =
                        b * (static_cast<int64_t>(nkv) * (kHeadDim / x) * block_size * x) +
                        static_cast<int64_t>(head) * ((kHeadDim / x) * block_size * x) +
                        static_cast<int64_t>(d0 / x) * (static_cast<int64_t>(block_size) * x) +
                        t * x + (d0 % x);
                    storeCacheElems<scalar_t, cache_t, kv_dt>(
                        kv_cache_k + k_off, elems, k_scale_val);
                }
                else
                {
                    // page-128 K cache [num_blocks, block_size, num_kv_heads, head_dim]
                    const int64_t b = mapped_slot / block_size;
                    const int64_t t = mapped_slot % block_size;
                    const int64_t off = b * k_s_block + t * k_s_token + head * k_s_head;
                    storeCacheElems<scalar_t, cache_t, kv_dt>(
                        kv_cache_k + off + dim_base, elems, k_scale_val);
                }
            }
        }
    }
    else
    {
        if constexpr(kProcessIndex)
        {
            if(is_iq)
            {
                storeIndexQElems(index_q_out,
                                 index_q_fp8_out,
                                 store_ptr + dim_base,
                                 elems,
                                 token_idx,
                                 niq,
                                 slot - iq_begin,
                                 dim_base);
                return;
            }
        }
        storeElems(store_ptr + dim_base, elems);
    }
}

// ---- NVFP4 prefill insert ------------------------------------------------------------------
// The generic kernel above runs one 32-lane warp per (token, head): a 256-thread block is 8 such
// warps, each of which loads its own position / slot / norm weight / cos-sin pair and (for V) its
// own token's nibbles with two 64-bit atomics per lane. For the MiniMax-M3 TP4 head set
// (16 q / 1 kv / 1 index heads, head_dim 128, rotary 64) at prefill sizes that per-warp overhead
// bounds the kernel, not the arithmetic. This variant keeps the arithmetic (it calls the same
// normAndRope / nvQuantLane / store helpers) and changes the work mapping, after amd-kernels'
// norm_rope_nvfp4_insert (Apache-2.0):
//   * a wave64 takes ONE head (or the V head) of 2 * TP tokens: lanes 0..31 token 2t, lanes 32..63
//     token 2t + 1 of every pair t, so 19 + TP waves cover 2 * TP tokens instead of 10 * 2 * TP
//     half-waves, and the per-wave setup is paid once per 2 * TP tokens;
//   * positions and slots of the wave's tokens are scalar loads (the wave's token window is
//     wave-uniform), the global K / V scales too;
//   * cos / sin: one 8 B vector load per lane serves two token pairs (lanes 0..15 of a half fetch
//     pair 2j's cache row, lanes 16..31 pair 2j + 1's; a lane holds cos or sin of its dims and
//     takes the other from the lane 8 apart, the second pair from the lane 16 apart);
//   * V: the first token of a RUN (consecutive rows with consecutive slots inside one octet of 8)
//     quantizes the run's rows and writes the octet's words once. A run that covers its whole
//     octet is stored plainly (no other token can write that octet: slots are distinct); a shorter
//     run xors its own nibbles in, as the generic path does per token. Runs are found from the
//     slots alone, so any slot pattern with distinct slots is correct: a call that is not
//     run-shaped (decode, scattered slots) degenerates to one-token runs, i.e. the generic
//     path's work, with no host check.
// gfx950 only (permlane16 / DPP); the host launches it for that head set only.
constexpr int kPfNQ  = 16;
constexpr int kPfNKV = 1;
constexpr int kPfNIQ = 1;
constexpr int kPfRot = 64;
constexpr int kPfNR  = kPfNQ + kPfNKV + 1 + kPfNIQ;                       // norm + rope waves
constexpr int kPfRow = (kPfNQ + 2 * kPfNKV + kPfNIQ + 1) * kHeadDim;      // qkv row, elements
constexpr int kPfBlockWaves = 4;

// lane l ^ 16 of the 32-lane half (v_permlane16_swap of v with itself: a = row 0 / 2 value, b =
// row 1 / 3 value in every lane)
__device__ __forceinline__ uint32_t pfXor16(uint32_t v, bool hi16)
{
    uint32_t a = v, b = v;
    asm("s_nop 1\n\tv_permlane16_swap_b32 %0, %1\n\ts_nop 1" : "+v"(a), "+v"(b));
    return hi16 ? a : b;
}

__device__ __forceinline__ uint32_t pfXor8(uint32_t v)
{
    return __builtin_bit_cast(uint32_t, xorLane<8>(__builtin_bit_cast(float, v)));
}

// qkv rows through a buffer descriptor: tokens past the end read as zero (no clamping of the
// token index), and the 32-bit lane offset / wave-uniform row offset split keeps the address math
// in SGPRs. 0x00020000 is the gfx9 descriptor word 3 (raw 32-bit-offset buffer).
__device__ __forceinline__ uint2 pfLoadRow(__amdgpu_buffer_rsrc_t rsrc, int voff, int soff)
{
    const auto v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, voff, soff, 0);
    return make_uint2(v[0], v[1]);
}

template <typename scalar_t>
__device__ __forceinline__ void pfUnpack(uint2 v, scalar_t (&o)[kElemsPerLane])
{
    static_assert(sizeof(scalar_t) * kElemsPerLane == sizeof(uint2), "4 x 16-bit lane row");
    __builtin_memcpy(o, &v, sizeof(v));
}

// Four fp32 -> four bf16 as 2 x v_cvt_pk_bf16_f32 (RNE; the same bits as the software
// float -> hip_bfloat16 rounding of the generic kernel for every finite input, and a NaN stays a
// NaN). `r` gets the rounded values back as fp32.
typedef unsigned pfU32x2 __attribute__((ext_vector_type(2)));
typedef float pfF2 __attribute__((ext_vector_type(2)));
typedef __bf16 pfBf2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint2 pfPackBf16(const float (&e)[kElemsPerLane], float (&r)[kElemsPerLane])
{
    const pfBf2 lo = __builtin_convertvector(pfF2{e[0], e[1]}, pfBf2);
    const pfBf2 hi = __builtin_convertvector(pfF2{e[2], e[3]}, pfBf2);
    const uint32_t l = __builtin_bit_cast(uint32_t, lo), h = __builtin_bit_cast(uint32_t, hi);
    r[0] = __builtin_bit_cast(float, l << 16);
    r[1] = __builtin_bit_cast(float, l & 0xFFFF0000u);
    r[2] = __builtin_bit_cast(float, h << 16);
    r[3] = __builtin_bit_cast(float, h & 0xFFFF0000u);
    return make_uint2(l, h);
}

// The quantizer of nvQuantLane without the branch of rcpRN: the reciprocal is the two-step FMA
// refinement only, and `bad` is set when its input is outside the range where that is exact (the
// caller then redoes the rows with nvQuantLane). Lets the scheduler interleave the 8 rows of a run.
__device__ __forceinline__ uint32_t pfQuantLaneFast(const float (&v)[kElemsPerLane],
                                                    float gs,
                                                    float rgs,
                                                    uint32_t& packed,
                                                    bool& bad)
{
    float amax = 0.0f;
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = fmaxf(amax, xorLane<1>(amax));
    amax = fmaxf(amax, xorLane<2>(amax));
    const float one_sixth = 0.1666666716337204f;
    const float sf        = fminf(amax * one_sixth * rgs, 448.0f);
    const uint32_t sbyte  = nvE4m3Byte(sf);
    const float sv        = nvE4m3Value(sbyte);
    const float d         = sv * gs;
    const float a         = fabsf(d);
    bad |= sv != 0.0f && !(a >= 0x1p-100f && a <= 0x1p100f);
    float r        = __builtin_amdgcn_rcpf(d);
    const float e  = fmaf(-d, r, 1.0f);
    r              = fmaf(r, e, r);
    const float e2 = fmaf(-d, r, 1.0f);
    r              = fmaf(r, e2, r);
    const float quant = sv != 0.0f ? r : 0.0f;
    float y[kElemsPerLane];
#pragma unroll
    for(int i = 0; i < kElemsPerLane; ++i)
    {
        y[i] = v[i] * quant;
    }
    packed = nvE2m1Pack(y);
    return sbyte;
}

// A run of `len` (<= NR) V rows of one head, tokens tok.., slots slot.. (consecutive, one octet).
template <typename scalar_t, int NR>
__device__ __forceinline__ void pfVRun(__amdgpu_buffer_rsrc_t qkv_rsrc,
                                       int h2,
                                       int tok,
                                       int slot,
                                       int len,
                                       int hl,
                                       float gs,
                                       float rgs,
                                       uint8_t* __restrict__ page)
{
    const int p0       = slot & 7;
    const int pos0     = slot & (kNvTokens - 1);
    const bool full    = len == 8; // implies p0 == 0
    uint2 rows[NR];
#pragma unroll
    for(int r = 0; r < NR; ++r)
    {
        // row tok + r: the wave-uniform part (tok - h2 + r) rows in the SGPR offset
        rows[r] = pfLoadRow(qkv_rsrc,
                            h2 * kPfRow * 2 + (kPfNQ + kPfNKV) * kHeadDim * 2 + hl * 8,
                            (tok - h2 + r) * kPfRow * 2);
    }
    uint32_t* words = reinterpret_cast<uint32_t*>(page + kPfNKV * kNvHeadSide +
                                                  (pos0 / 8) * 512) +
                      hl * kElemsPerLane;
    uint8_t* sbytes = page + kPfNKV * (kNvHeadSide + kNvHeadData) +
                      (hl / kNvLanesPerGroup) * kNvTokens + (pos0 & ~7);
    const bool leader = hl % kNvLanesPerGroup == 0;
    uint4 old         = make_uint4(0, 0, 0, 0);
    if(!full)
    {
        old = *reinterpret_cast<const uint4*>(words); // in flight during the quantization
    }
    uint32_t w[kElemsPerLane] = {0, 0, 0, 0};
    uint32_t sc[2]            = {0, 0};
    if constexpr(NR == 8)
    {
        if(full)
        {
            // a whole octet: eight rows without guards or branches, so that they interleave
            bool bad = false;
#pragma unroll
            for(int r = 0; r < 8; ++r)
            {
                scalar_t raw[kElemsPerLane];
                pfUnpack(rows[r], raw);
                float v[kElemsPerLane];
                loadElems(raw, v);
                uint32_t packed;
                const uint32_t sb = pfQuantLaneFast(v, gs, rgs, packed, bad);
#pragma unroll
                for(int i = 0; i < kElemsPerLane; ++i)
                {
                    w[i] |= ((packed >> (4 * i)) & 0xFu) << (4 * r);
                }
                sc[r / 4] |= sb << ((r % 4) * 8);
            }
            if(__builtin_amdgcn_ballot_w64(bad))
            {
                // a scale product outside [2^-100, 2^100] (never for sane scales): the exact path
                for(int i = 0; i < kElemsPerLane; ++i)
                {
                    w[i] = 0;
                }
                sc[0] = sc[1] = 0;
#pragma unroll
                for(int r = 0; r < 8; ++r)
                {
                    scalar_t raw[kElemsPerLane];
                    pfUnpack(rows[r], raw);
                    float v[kElemsPerLane];
                    loadElems(raw, v);
                    uint32_t packed;
                    const uint32_t sb = nvQuantLane<true>(v, gs, packed, rgs);
#pragma unroll
                    for(int i = 0; i < kElemsPerLane; ++i)
                    {
                        w[i] |= ((packed >> (4 * i)) & 0xFu) << (4 * r);
                    }
                    sc[r / 4] |= sb << ((r % 4) * 8);
                }
            }
            *reinterpret_cast<uint4*>(words) = make_uint4(w[0], w[1], w[2], w[3]);
            if(leader)
            {
                uint32_t* sp = reinterpret_cast<uint32_t*>(sbytes);
                sp[0]        = sc[0];
                sp[1]        = sc[1];
            }
            return;
        }
    }
#pragma unroll
    for(int r = 0; r < NR; ++r)
    {
        if(r < len)
        {
            scalar_t raw[kElemsPerLane];
            pfUnpack(rows[r], raw);
            float v[kElemsPerLane];
            loadElems(raw, v);
            uint32_t packed;
            const uint32_t sb = nvQuantLane<true>(v, gs, packed, rgs);
            const int sh      = (p0 + r) * 4;
#pragma unroll
            for(int i = 0; i < kElemsPerLane; ++i)
            {
                w[i] |= ((packed >> (4 * i)) & 0xFu) << sh;
            }
            if constexpr(NR == 8)
            {
                sc[r / 4] |= sb << ((r % 4) * 8);
            }
            if(!full && leader)
            {
                sbytes[p0 + r] = static_cast<uint8_t>(sb);
            }
        }
    }
    if(full)
    {
        *reinterpret_cast<uint4*>(words) = make_uint4(w[0], w[1], w[2], w[3]);
        if(leader)
        {
            uint32_t* sp = reinterpret_cast<uint32_t*>(sbytes);
            sp[0]        = sc[0];
            sp[1]        = sc[1];
        }
    }
    else
    {
        // xor of (old ^ new) over this run's nibbles only; other runs of the octet flip other bits
        const uint32_t mask = ((1u << (4 * len)) - 1u) << (4 * p0);
        using u64           = unsigned long long;
        u64* w64            = reinterpret_cast<u64*>(words);
        const u64 d01 = static_cast<u64>((old.x ^ w[0]) & mask) |
                        (static_cast<u64>((old.y ^ w[1]) & mask) << 32);
        const u64 d23 = static_cast<u64>((old.z ^ w[2]) & mask) |
                        (static_cast<u64>((old.w ^ w[3]) & mask) << 32);
        atomicXor(w64, d01);
        atomicXor(w64 + 1, d23);
    }
}

template <typename scalar_t, int TP>
__global__ __launch_bounds__(kPfBlockWaves * 64) void fusedNvfp4InsertPrefillKernel(
    const scalar_t* __restrict__ qkv,
    scalar_t* __restrict__ q_out,
    opus::fp8_t* __restrict__ index_q_out,
    const scalar_t* __restrict__ q_norm_w,
    const scalar_t* __restrict__ k_norm_w,
    const scalar_t* __restrict__ iq_norm_w,
    const scalar_t* __restrict__ ik_norm_w,
    const scalar_t* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    const int64_t* __restrict__ index_slot_mapping,
    uint8_t* kv_cache,
    uint8_t* index_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float eps,
    int n,
    int64_t kv_stride)
{
#if defined(__gfx950__)
    constexpr int S   = kPfNR + TP; // waves per 2 * TP tokens
    constexpr int TPW = 2 * TP;
    const int wave    = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int wid     = blockIdx.x * kPfBlockWaves + wave;
    const int group   = wid / S;
    const int s       = wid - group * S;
    const int tok0    = group * TPW;
    if(tok0 >= n)
    {
        return;
    }
    const int lane = threadIdx.x & 63;
    const int hl   = lane & 31;
    const int h2   = lane >> 5;
    const bool hi16 = (hl & 16) != 0;
    const int dim0  = hl * kElemsPerLane;
    const auto qkv_rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<scalar_t*>(qkv), static_cast<short>(0), n * kPfRow * 2, 0x00020000);

    if(s < kPfNR)
    {
        const bool is_q  = s < kPfNQ;
        const bool is_k  = s == kPfNQ;
        const bool is_ik = s == kPfNQ + 1;
        // head column of the qkv row: q s, k nq, index-q nq + 2 nkv, index-k nq + 2 nkv + niq
        const int col = is_q ? s : is_k ? kPfNQ : is_ik ? kPfNQ + 2 * kPfNKV + kPfNIQ
                                                        : kPfNQ + 2 * kPfNKV;
        const scalar_t* nw = is_q ? q_norm_w : is_k ? k_norm_w : is_ik ? ik_norm_w : iq_norm_w;

        // every load of the wave first
        uint2 xr[TP];
#pragma unroll
        for(int t = 0; t < TP; ++t)
        {
            xr[t] = pfLoadRow(qkv_rsrc,
                              h2 * kPfRow * 2 + col * kHeadDim * 2 + hl * 8,
                              (tok0 + 2 * t) * kPfRow * 2);
        }
        // positions / slots: two tokens (16 B) per scalar load, the pair start clamped so that the
        // load stays inside the arrays (tokens past n are computed from the last pair and masked)
        const int pn = n >= 2 ? n - 2 : 0;
        uint32_t pos_t[TP];
        int slot_t[TP];
#pragma unroll
        for(int t = 0; t < TP; ++t)
        {
            const int pi = min(tok0 + 2 * t, pn);
            const uint4 pp = *reinterpret_cast<const uint4*>(positions + pi);
            asm volatile("" ::"s"(pp.y), "s"(pp.w)); // keep one s_load_dwordx4
            const int e    = min(tok0 + 2 * t + h2 - pi, 1);
            pos_t[t]       = (e ? pp.z : pp.x);
        }
        if(is_k || is_ik)
        {
            const int64_t* sm = is_k ? slot_mapping : index_slot_mapping;
#pragma unroll
            for(int t = 0; t < TP; ++t)
            {
                const int pi   = min(tok0 + 2 * t, pn);
                const uint4 pp = *reinterpret_cast<const uint4*>(sm + pi);
                const int e    = min(tok0 + 2 * t + h2 - pi, 1);
                // sm is int64: pp.x/pp.z are the low words of the two slots, pp.y/pp.w the high
                // words. A negative int64 slot is padding and must be skipped exactly as the
                // generic kernel does (slot_mapping[token_idx] < 0); its sign lives entirely in
                // the high word, so a slot is "skip" iff its high word is negative. Keep the low
                // word as the (int32) slot index only for non-negative slots.
                const int lo   = e ? pp.z : pp.x;
                const int hi   = e ? pp.w : pp.y;
                slot_t[t]      = (hi < 0) ? -1 : lo;
            }
        }
        else
        {
#pragma unroll
            for(int t = 0; t < TP; ++t)
            {
                slot_t[t] = -1;
            }
        }
        const uint2 wv = *reinterpret_cast<const uint2*>(nw + dim0);
        // cos / sin of two token pairs per 8 B load (see the header comment)
        uint2 cw[TP], sw[TP];
        const bool first = hl < kPfRot / 2 / kElemsPerLane;
#pragma unroll
        for(int j = 0; j < TP / 2; ++j)
        {
            // (a select between two array elements would index a private array by lane, which
            // the compiler promotes to LDS addressed through the dispatch packet: the opaque
            // moves keep the two positions in registers)
            uint32_t pa = pos_t[2 * j], pb = pos_t[2 * j + 1];
            asm("" : "+v"(pa), "+v"(pb));
            const uint32_t p_ld = hi16 ? pb : pa;
            uint2 own           = *reinterpret_cast<const uint2*>(
                cos_sin_cache + static_cast<int64_t>(p_ld) * kPfRot + (hl & 15) * kElemsPerLane);
#pragma unroll
            for(int pair = 0; pair < 2; ++pair)
            {
                if(pair == 1)
                {
                    own.x = pfXor16(own.x, hi16);
                    own.y = pfXor16(own.y, hi16);
                }
                const uint2 oth = make_uint2(pfXor8(own.x), pfXor8(own.y));
                cw[2 * j + pair] = first ? own : oth;
                sw[2 * j + pair] = first ? oth : own;
            }
        }

        float elems[TP][kElemsPerLane];
        uint2 outw[TP];
#pragma unroll
        for(int t = 0; t < TP; ++t)
        {
            NormRopeOperands<scalar_t> ops;
            __builtin_memcpy(ops.w, &wv, sizeof(wv));
            __builtin_memcpy(ops.c, &cw[t], sizeof(uint2));
            __builtin_memcpy(ops.s, &sw[t], sizeof(uint2));
            scalar_t raw[kElemsPerLane];
            pfUnpack(xr[t], raw);
            loadElems(raw, elems[t]);
            normAndRope<scalar_t, true>(elems[t], hl, eps, ops, true, kPfRot);
            outw[t] = pfPackBf16(elems[t], elems[t]);
        }

        if(is_q)
        {
#pragma unroll
            for(int t = 0; t < TP; ++t)
            {
                const int tk = tok0 + 2 * t + h2;
                if(tk < n)
                {
                    // non-temporal: q / index-q are read once, by the next GEMM, and should not
                    // evict the cache lines the insert is still using
                    __builtin_nontemporal_store(
                        pfU32x2{outw[t].x, outw[t].y},
                        reinterpret_cast<pfU32x2*>(q_out + static_cast<int64_t>(tk) * kPfNQ * kHeadDim +
                                                   s * kHeadDim + dim0));
                }
            }
        }
        else if(!is_k && !is_ik) // index-q
        {
#pragma unroll
            for(int t = 0; t < TP; ++t)
            {
                const int tk = tok0 + 2 * t + h2;
                if(tk < n)
                {
                    // the generic path's unit-scale e4m3 convert of each element, as one dword
                    int w = 0;
                    w     = __builtin_amdgcn_cvt_pk_fp8_f32(elems[t][0], elems[t][1], w, 0);
                    w     = __builtin_amdgcn_cvt_pk_fp8_f32(elems[t][2], elems[t][3], w, 1);
                    __builtin_nontemporal_store(
                        w,
                        reinterpret_cast<int*>(index_q_out + static_cast<int64_t>(tk) * kHeadDim +
                                               dim0));
                }
            }
        }
        else if(is_k)
        {
            const float gs  = *k_scale;
            const float rgs = rcpRN(gs);
#pragma unroll
            for(int t = 0; t < TP; ++t)
            {
                const int tk = tok0 + 2 * t + h2;
                if(tk < n && slot_t[t] >= 0)
                {
                    storeNvfp4KRow<scalar_t, false, true>(kv_cache + static_cast<int64_t>(slot_t[t] >> 7) * kv_stride,
                                             kPfNKV,
                                             0,
                                             slot_t[t] & (kNvTokens - 1),
                                             gs,
                                             elems[t],
                                             hl,
                                             rgs);
                }
            }
        }
        else // index-k
        {
#pragma unroll
            for(int t = 0; t < TP; ++t)
            {
                const int tk = tok0 + 2 * t + h2;
                if(tk < n && slot_t[t] >= 0)
                {
                    storeNvfp4IndexRow<scalar_t, false, true>(
                        index_cache + static_cast<int64_t>(slot_t[t] >> 7) * kNvIndexPage,
                        slot_t[t] & (kNvTokens - 1),
                        elems[t],
                        hl,
                        1.0f);
                }
            }
        }
    }
    else
    {
        // V wave: one token per half. Lane k (0..8) of a half holds the slot of token tok - 1 + k;
        // a token continues its predecessor's run when its slot is the predecessor's + 1 inside
        // one octet.
        const int tok  = tok0 + 2 * (s - kPfNR) + h2;
        const int widx = tok - 1 + hl;
        const bool wv  = (hl < 9) & (widx >= 0) & (widx < n);
        // slot_mapping is int64: read the full slot so a negative (padding) slot is skipped exactly
        // as the generic kernel does (slot_mapping[token_idx] < 0). `a` stays a 32-bit low word for
        // the DPP run-length exchange below, but is forced to -1 when the token is out of range or
        // the full int64 slot is negative (its sign lives in the high word).
        const int64_t a64 = slot_mapping[wv ? widx : 0];
        int a             = (!wv || a64 < 0) ? -1 : static_cast<int>(a64);
        const int ap   = __builtin_amdgcn_update_dpp(-1, a, 0x111, 0xF, 0xF, false); // row_shr:1
        const bool cont =
            (hl >= 1) & (hl <= 8) & (a >= 0) & (ap >= 0) & (a == ap + 1) & ((a & 7) != 0);
        const uint64_t votes = __builtin_amdgcn_ballot_w64(cont);
        const uint32_t cb    = static_cast<uint32_t>(votes >> (h2 * 32)) & 0x1FFu;
        const int a_lo       = __builtin_amdgcn_readlane(a, 1);
        const int a_hi       = __builtin_amdgcn_readlane(a, 33);
        const int slot       = h2 ? a_hi : a_lo;
        const float gs       = *v_scale;
        const float rgs      = rcpRN(gs);
        const int len        = 1 + __builtin_ctz(~(cb >> 2));
        if(slot >= 0 && !(cb & 2u))
        {
            uint8_t* page = kv_cache + static_cast<int64_t>(slot >> 7) * kv_stride;
            if(len <= 4)
            {
                pfVRun<scalar_t, 4>(qkv_rsrc, h2, tok, slot, len, hl, gs, rgs, page);
            }
            else
            {
                pfVRun<scalar_t, 8>(qkv_rsrc, h2, tok, slot, len, hl, gs, rgs, page);
            }
        }
    }
#endif // __gfx950__
}

// Tokens from which the prefill variant is used (read once; AITER_FUSED_QKNORM_NVFP4_PREFILL_MIN_TOKENS
// overrides it, a value above any call size keeps the generic kernel).
constexpr int kPfDefaultMinTokens = 2;

static int pfMinTokens()
{
    static const int v = [] {
        const char* e = std::getenv("AITER_FUSED_QKNORM_NVFP4_PREFILL_MIN_TOKENS");
        return e != nullptr ? std::atoi(e) : kPfDefaultMinTokens;
    }();
    return v;
}

// The prefill variant's wave loads/stores of the norm weights and cos/sin cache use uint2 (8 B)
// accesses whose base must itself be 8 B aligned (the per-lane offset `dim0` is always a multiple
// of kElemsPerLane * sizeof(scalar_t), i.e. 8 B, so only the tensor's own storage_offset can break
// alignment, e.g. a bf16 view sliced at an odd element offset).
static bool pfPtrAligned8(const void* p)
{
    return (reinterpret_cast<uintptr_t>(p) % 8) == 0;
}

static bool pfDeviceIsGfx950()
{
    constexpr int kMaxDev = 64;
    static std::atomic<int> cache[kMaxDev]; // 0 unknown, 1 gfx950, 2 other
    int dev = 0;
    if(hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev)
    {
        return false;
    }
    int c = cache[dev].load(std::memory_order_relaxed);
    if(c == 0)
    {
        c = get_gpu_arch() == "gfx950" ? 1 : 2;
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c == 1;
}

// The launch itself (no gating): TP4 head set, bf16, e4m3 index_q_out, gfx950.
template <typename scalar_t>
static void pfLaunch(const scalar_t* qkv,
                     scalar_t* q_out,
                     opus::fp8_t* index_q_fp8_out,
                     const scalar_t* q_norm_w,
                     const scalar_t* k_norm_w,
                     const scalar_t* iq_norm_w,
                     const scalar_t* ik_norm_w,
                     const scalar_t* cos_sin_cache,
                     const int64_t* positions,
                     const int64_t* slot_mapping,
                     const int64_t* index_slot_mapping,
                     uint8_t* kv_cache,
                     uint8_t* index_cache,
                     const float* k_scale,
                     const float* v_scale,
                     float eps,
                     int num_tokens,
                     int64_t kv_stride,
                     hipStream_t stream)
{
    // token pairs per wave: two below 3072 tokens (more, smaller waves hide the latency of the
    // few-wave calls), four above (fewer waves, less scalar setup per token; eight pairs measured
    // slower everywhere)
    const bool two = num_tokens < 3072;
    const auto go  = [&](auto tp_c) {
        constexpr int TP = decltype(tp_c)::value;
        const int64_t waves =
            static_cast<int64_t>((num_tokens + 2 * TP - 1) / (2 * TP)) * (kPfNR + TP);
        const int grid = static_cast<int>((waves + kPfBlockWaves - 1) / kPfBlockWaves);
        fusedNvfp4InsertPrefillKernel<scalar_t, TP><<<grid, kPfBlockWaves * 64, 0, stream>>>(
            qkv,
            q_out,
            index_q_fp8_out,
            q_norm_w,
            k_norm_w,
            iq_norm_w,
            ik_norm_w,
            cos_sin_cache,
            positions,
            slot_mapping,
            index_slot_mapping,
            kv_cache,
            index_cache,
            k_scale,
            v_scale,
            eps,
            num_tokens,
            kv_stride);
    };
    if(two)
    {
        go(std::integral_constant<int, 2>{});
    }
    else
    {
        go(std::integral_constant<int, 4>{});
    }
}

// The kernel addresses qkv through a buffer descriptor whose byte extent and row offsets are 32-bit
// ints: larger calls run the generic kernel (64-bit row addresses).
constexpr int kPfMaxTokens = INT32_MAX / (kPfRow * 2);

// Launches the prefill variant when this call is one it takes: gfx950, the TP4 head set, bf16,
// bf16 q_out + e4m3 index_q_out, from pfMinTokens() to kPfMaxTokens tokens. Returns false (nothing launched)
// otherwise, and the caller runs the generic kernel.
template <typename scalar_t>
static bool launchNvfp4Prefill(const scalar_t* qkv,
                               scalar_t* q_out,
                               opus::fp8_t* index_q_fp8_out,
                               const scalar_t* q_norm_w,
                               const scalar_t* k_norm_w,
                               const scalar_t* iq_norm_w,
                               const scalar_t* ik_norm_w,
                               const scalar_t* cos_sin_cache,
                               const int64_t* positions,
                               const int64_t* slot_mapping,
                               const int64_t* index_slot_mapping,
                               uint8_t* kv_cache,
                               uint8_t* index_cache,
                               const float* k_scale,
                               const float* v_scale,
                               float eps,
                               int rotary_dim,
                               int num_tokens,
                               int nq,
                               int nkv,
                               int niq,
                               int64_t kv_stride,
                               bool process_index,
                               bool insert_kv,
                               const opus::fp8_t* q_fp8_out,
                               hipStream_t stream)
{
    if constexpr(!std::is_same_v<scalar_t, hip_bfloat16>)
    {
        return false;
    }
    else
    {
        if(!process_index || !insert_kv || q_out == nullptr || q_fp8_out != nullptr ||
           index_q_fp8_out == nullptr || nq != kPfNQ || nkv != kPfNKV || niq != kPfNIQ ||
           rotary_dim != kPfRot || num_tokens < 2 || num_tokens < pfMinTokens() ||
           num_tokens > kPfMaxTokens || !pfDeviceIsGfx950())
        {
            return false;
        }
        // A norm weight or the cos/sin cache can be a contiguous view with an odd storage_offset
        // (e.g. sliced at element 1): shape/dtype/contiguity checks upstream do not catch that, but
        // it breaks the uint2 loads below. Decline to the generic kernel instead of risking a
        // misaligned load.
        if(!pfPtrAligned8(q_norm_w) || !pfPtrAligned8(k_norm_w) || !pfPtrAligned8(iq_norm_w) ||
           !pfPtrAligned8(ik_norm_w) || !pfPtrAligned8(cos_sin_cache))
        {
            return false;
        }
        pfLaunch<scalar_t>(qkv,
                           q_out,
                           index_q_fp8_out,
                           q_norm_w,
                           k_norm_w,
                           iq_norm_w,
                           ik_norm_w,
                           cos_sin_cache,
                           positions,
                           slot_mapping,
                           index_slot_mapping,
                           kv_cache,
                           index_cache,
                           k_scale,
                           v_scale,
                           eps,
                           num_tokens,
                           kv_stride,
                           stream);
        return true;
    }
}

template <typename scalar_t,
          typename cache_t,
          typename index_cache_t,
          vllm::Fp8KVCacheDataType kv_dt,
          vllm::Fp8KVCacheDataType index_dt,
          bool kIndexFp4 = false,
          bool kKvFp4 = false,
          bool kNvfp4 = false,
          bool kNvRows = false,
          bool kNvIndexRows = false>
void launchFusedQKNormIdxrQKNorm(
    scalar_t* qkv,
    scalar_t* q_out,
    scalar_t* index_q_out,
    opus::fp8_t* index_q_fp8_out,
    const scalar_t* q_norm_w,
    const scalar_t* k_norm_w,
    const scalar_t* iq_norm_w,
    const scalar_t* ik_norm_w,
    const scalar_t* cos_sin_cache,
    const int64_t* positions,
    const int64_t* slot_mapping,
    const int64_t* index_slot_mapping,
    cache_t* kv_cache_k,
    cache_t* kv_cache_v,
    index_cache_t* index_cache,
    float* k_scale,
    float* v_scale,
    float eps,
    int rotary_dim,
    int num_tokens,
    int nq,
    int nkv,
    int niq,
    int block_size,
    int x,
    int max_kv_tokens,
    int64_t k_s_block,
    int64_t k_s_token,
    int64_t k_s_head,
    int64_t v_s_block,
    int64_t v_s_token,
    int64_t v_s_head,
    bool has_index,
    bool process_index,
    bool insert_kv,
    bool per_token_kv_scale,
    bool static_kv_scale,
    bool asm_layout,
    hipStream_t stream,
    opus::fp8_t* q_fp8_out = nullptr,
    NvRows nv_rows         = {})
{
    const int v_slots = insert_kv ? nkv : 0;
    const int idx_slots = process_index ? niq + 1 : 0;
    const int slots_per_token = nq + nkv + v_slots + idx_slots;
    constexpr int kBlockSize = 256;
    constexpr int kWarpsPerBlock = kBlockSize / 32;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) * slots_per_token;
    const int grid = static_cast<int>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
    if(grid == 0)
    {
        return;
    }

#define LAUNCH_Q(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, PER_TOKEN, STATIC_SCALE, QFP8)      \
    fusedQKNormIdxrQKNormKernel<scalar_t,                                                    \
                                cache_t,                                                     \
                                index_cache_t,                                               \
                                kv_dt,                                                       \
                                index_dt,                                                    \
                                PER_TOKEN,                                                   \
                                STATIC_SCALE,                                                \
                                IS_SPARSE,                                                   \
                                PROCESS_INDEX,                                               \
                                INSERT,                                                      \
                                ASM,                                                         \
                                kIndexFp4,                                                   \
                                kKvFp4,                                                      \
                                kNvfp4,                                                      \
                                QFP8,                                                        \
                                kNvRows,                                                     \
                                kNvIndexRows>                                                \
        <<<grid, kBlockSize, 0, stream>>>(qkv,                                               \
                                          q_out,                                             \
                                          index_q_out,                                       \
                                          index_q_fp8_out,                                   \
                                          q_norm_w,                                          \
                                          k_norm_w,                                          \
                                          iq_norm_w,                                         \
                                          ik_norm_w,                                         \
                                          cos_sin_cache,                                     \
                                          positions,                                         \
                                          slot_mapping,                                      \
                                          index_slot_mapping,                                \
                                          kv_cache_k,                                        \
                                          kv_cache_v,                                        \
                                          index_cache,                                       \
                                          k_scale,                                           \
                                          v_scale,                                           \
                                          eps,                                               \
                                          rotary_dim,                                        \
                                          num_tokens,                                        \
                                          nq,                                                \
                                          nkv,                                               \
                                          niq,                                               \
                                          block_size,                                        \
                                          x,                                                 \
                                          max_kv_tokens,                                     \
                                          k_s_block,                                         \
                                          k_s_token,                                         \
                                          k_s_head,                                          \
                                          v_s_block,                                         \
                                          v_s_token,                                         \
                                          v_s_head,                                          \
                                          q_fp8_out,                                         \
                                          nv_rows)

// The e4m3 q_out store is compiled in only where it can run (insert mode), so the other
// instantiations are unchanged.
#define LAUNCH(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, PER_TOKEN, STATIC_SCALE)               \
    do                                                                                       \
    {                                                                                        \
        if constexpr(INSERT)                                                                 \
        {                                                                                    \
            if(q_fp8_out != nullptr)                                                         \
            {                                                                                \
                LAUNCH_Q(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, PER_TOKEN, STATIC_SCALE, true); \
            }                                                                                \
            else                                                                             \
            {                                                                                \
                LAUNCH_Q(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, PER_TOKEN, STATIC_SCALE, false); \
            }                                                                                \
        }                                                                                    \
        else                                                                                 \
        {                                                                                    \
            LAUNCH_Q(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, PER_TOKEN, STATIC_SCALE, false); \
        }                                                                                    \
    } while(0)

#define LAUNCH_SCALE(IS_SPARSE, PROCESS_INDEX, INSERT, ASM)     \
    do                                                          \
    {                                                           \
        if(per_token_kv_scale)                                  \
        {                                                       \
            LAUNCH(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, true, false); \
        }                                                       \
        else if(static_kv_scale)                                 \
        {                                                       \
            LAUNCH(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, false, true); \
        }                                                       \
        else                                                    \
        {                                                       \
            LAUNCH(IS_SPARSE, PROCESS_INDEX, INSERT, ASM, false, false); \
        }                                                       \
    } while(0)

#define LAUNCH_ASM(IS_SPARSE, PROCESS_INDEX, INSERT)             \
    do                                                          \
    {                                                           \
        if(asm_layout)                                          \
        {                                                       \
            LAUNCH_SCALE(IS_SPARSE, PROCESS_INDEX, INSERT, true); \
        }                                                       \
        else                                                    \
        {                                                       \
            LAUNCH_SCALE(IS_SPARSE, PROCESS_INDEX, INSERT, false); \
        }                                                       \
    } while(0)

    if constexpr(kKvFp4)
    {
        if constexpr(kNvfp4)
        {
            // MiniMax-M3 TP4 prefill: the wave-per-head-of-2*TP-tokens variant (falls through to
            // the generic kernel when the call is not one it takes)
            if(launchNvfp4Prefill<scalar_t>(qkv,
                                            q_out,
                                            index_q_fp8_out,
                                            q_norm_w,
                                            k_norm_w,
                                            iq_norm_w,
                                            ik_norm_w,
                                            cos_sin_cache,
                                            positions,
                                            slot_mapping,
                                            index_slot_mapping,
                                            reinterpret_cast<uint8_t*>(kv_cache_k),
                                            reinterpret_cast<uint8_t*>(index_cache),
                                            k_scale,
                                            v_scale,
                                            eps,
                                            rotary_dim,
                                            num_tokens,
                                            nq,
                                            nkv,
                                            niq,
                                            k_s_block,
                                            process_index,
                                            insert_kv,
                                            q_fp8_out,
                                            stream))
            {
                return;
            }
        }
        // FP4 (MXFP4/NVFP4) main KV: sparse insert only, pages are not shuffled and carry no
        // fp32 per-token scales.
        if(process_index)
        {
            LAUNCH(true, true, true, false, false, false);
        }
        // (a row-layout call whose index cache is not of the model dtype has an index branch)
        else if constexpr(!kNvRows || std::is_same_v<index_cache_t, scalar_t>)
        {
            LAUNCH(true, false, true, false, false, false);
        }
    }
    else if(has_index)
    {
        if(insert_kv)
        {
            if(process_index)
            {
                LAUNCH_ASM(true, true, true);
            }
            else
            {
                LAUNCH_ASM(true, false, true);
            }
        }
        else
        {
            if(process_index)
            {
                LAUNCH_ASM(true, true, false);
            }
            else
            {
                LAUNCH_ASM(true, false, false);
            }
        }
    }
    else
    {
        if(insert_kv)
        {
            LAUNCH_ASM(false, false, true);
        }
        else
        {
            LAUNCH_ASM(false, false, false);
        }
    }
#undef LAUNCH_ASM
#undef LAUNCH_SCALE
#undef LAUNCH
#undef LAUNCH_Q
}

} // namespace fused_qknorm_idxrqknorm_ops

static void fused_qknorm_idxrqknorm_impl(
    aiter_tensor_t& qkv,
    const aiter_tensor_t& q_norm_weight,
    const aiter_tensor_t& k_norm_weight,
    const aiter_tensor_t& cos_sin_cache,
    const aiter_tensor_t& positions,
    int64_t num_heads,
    int64_t num_kv_heads,
    int64_t rotary_dim,
    double eps,
    std::optional<aiter_tensor_t> index_q_norm_weight,
    std::optional<aiter_tensor_t> index_k_norm_weight,
    int64_t num_index_heads,
    std::optional<aiter_tensor_t> slot_mapping,
    std::optional<aiter_tensor_t> kv_cache_k,
    std::optional<aiter_tensor_t> kv_cache_v,
    std::optional<aiter_tensor_t> index_cache,
    int64_t block_size,
    std::optional<aiter_tensor_t> q_out,
    std::optional<aiter_tensor_t> index_q_out,
    std::optional<aiter_tensor_t> index_slot_mapping,
    const std::string& kv_cache_dtype,
    const std::string& index_cache_dtype,
    std::optional<aiter_tensor_t> k_scale,
    std::optional<aiter_tensor_t> v_scale,
    bool asm_layout,
    bool skip_index_branch,
    std::optional<aiter_tensor_t> index_scale)
{
    using namespace fused_qknorm_idxrqknorm_ops;

    AITER_CHECK(qkv.is_gpu() && qkv.is_contiguous(), "qkv must be contiguous CUDA");
    AITER_CHECK(positions.is_gpu() && positions.is_contiguous() &&
                    positions.dtype() == AITER_DTYPE_i64,
                "positions must be contiguous int64 CUDA");
    AITER_CHECK(cos_sin_cache.is_gpu() && cos_sin_cache.is_contiguous(),
                "cos_sin_cache must be contiguous CUDA");
    AITER_CHECK(cos_sin_cache.dtype() == qkv.dtype(),
                "cos_sin_cache dtype must match qkv");
    AITER_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == rotary_dim,
                "cos_sin_cache shape must be [max_pos, rotary_dim]");
    AITER_CHECK(q_norm_weight.is_gpu() && k_norm_weight.is_gpu() &&
                    q_norm_weight.is_contiguous() && k_norm_weight.is_contiguous(),
                "q/k norm weights must be contiguous CUDA tensors");
    AITER_CHECK(q_norm_weight.dtype() == qkv.dtype() &&
                    k_norm_weight.dtype() == qkv.dtype(),
                "q/k norm weight dtype must match qkv");
    AITER_CHECK(q_norm_weight.numel() == kHeadDim && k_norm_weight.numel() == kHeadDim,
                "q/k norm weight must have 128 elements");
    AITER_CHECK(rotary_dim > 0 && rotary_dim % 8 == 0 && rotary_dim <= kHeadDim,
                "rotary_dim must be a positive multiple of 8 and <= 128");

    const int num_tokens = static_cast<int>(qkv.size(0));
    const int nq = static_cast<int>(num_heads);
    const int nkv = static_cast<int>(num_kv_heads);
    const int niq = static_cast<int>(num_index_heads);
    AITER_CHECK(nq > 0 && nkv > 0 && niq >= 0, "num_heads/num_kv_heads must be positive");
    const bool has_index = niq > 0;
    AITER_CHECK(!skip_index_branch || has_index,
                "skip_index_branch requires num_index_heads > 0");
    const bool process_index = has_index && !skip_index_branch;
    // Both layouts use the separate kv_cache_k / kv_cache_v caches; asm_layout only
    // selects the cache element addressing (page-16 SHUFFLE vs plain page-128).
    AITER_CHECK(kv_cache_k.has_value() == kv_cache_v.has_value(),
                "kv_cache_k and kv_cache_v must be provided together");
    const bool insert_kv = kv_cache_k.has_value();
    const bool nvfp4_kv_cache    = kv_cache_dtype == "nvfp4";
    // index_cache_dtype='nvfp4' with index_scale is the NVFP4 index row layout (payload
    // [num_pages, 128, 64] + E4M3 scales [num_pages, 128, 8], addressed by
    // index_slot_mapping); without it, the 9216 B index pages of the page layout.
    const bool nvfp4_index_rows  = index_scale.has_value();
    const bool nvfp4_index_cache = index_cache_dtype == "nvfp4" && !nvfp4_index_rows;
    // kv_cache_dtype='nvfp4' with byte (uint8 / e4m3) k_scale / v_scale is the NVFP4 row
    // layout: K/V payload [num_pages, num_kv_heads, 128, 64] and scale planes
    // [num_pages, num_kv_heads, 128, 8], with an auto, fp8 or NVFP4 row-layout (index_scale)
    // index cache. With fp32 global k_scale / v_scale it is the page layout, one mode with
    // the NVFP4 index pages.
    const auto is_bytes = [](const aiter_tensor_t& t) {
        return t.dtype() == AITER_DTYPE_u8 || t.dtype() == AITER_DTYPE_fp8;
    };
    const bool nvfp4_rows = nvfp4_kv_cache && k_scale.has_value() && is_bytes(*k_scale);
    const bool fp4_kv_cache = kv_cache_dtype == "mxfp4" || nvfp4_kv_cache;
    HipDeviceGuard device_guard(qkv.device_id);
    // opus has no fp4 conversion off gfx950: the stores would silently write zeros. The NVFP4
    // row layout needs no convert (integer and compare routines off gfx950), so it also runs on
    // the gfx1250 family (gfx1250, gfx1250-strict: the kernel source has no branch that tells
    // them apart). get_device_gfx() reads the arch once per device.
    if(nvfp4_rows)
    {
        const std::string_view gfx = get_device_gfx();
        AITER_CHECK(gfx == "gfx950" || gfx == "gfx1250" || gfx == "gfx1250-strict",
                    "fused_qknorm_idxrqknorm NVFP4 row-layout K/V requires gfx950 or gfx1250");
    }
    else if(fp4_kv_cache || index_cache_dtype == "mxfp4" || index_cache_dtype == "nvfp4")
    {
        AITER_CHECK(get_device_gfx() == "gfx950",
                    "fused_qknorm_idxrqknorm mxfp4/nvfp4 caches require gfx950");
    }
    AITER_CHECK(!fp4_kv_cache || (insert_kv && has_index),
                "kv_cache_dtype='mxfp4'/'nvfp4' requires the sparse insert mode "
                "(kv caches + index slots in qkv)");
    AITER_CHECK(!nvfp4_index_rows ||
                    (nvfp4_rows && index_cache_dtype == "nvfp4" && !skip_index_branch),
                "index_scale (the NVFP4 index row layout) requires index_cache_dtype='nvfp4' "
                "with the NVFP4 row-layout K/V (byte k_scale / v_scale) and the index branch");
    AITER_CHECK(nvfp4_rows || nvfp4_kv_cache == nvfp4_index_cache ||
                    (nvfp4_kv_cache && skip_index_branch),
                "kv_cache_dtype='nvfp4' and index_cache_dtype='nvfp4' go together "
                "(index_cache_dtype may be 'auto' only with skip_index_branch)");
    AITER_CHECK(!nvfp4_rows || nvfp4_index_rows ||
                    (index_cache_dtype != "nvfp4" && index_cache_dtype != "mxfp4"),
                "the NVFP4 row-layout K/V cache takes an auto, fp8 or row-layout nvfp4 "
                "(index_scale) index cache");
    const bool fp8_kv_cache =
        insert_kv && kv_cache_dtype.rfind("fp8", 0) == 0;
    const bool fp8_kv_per_token =
        fp8_kv_cache &&
        (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3");
    const bool fp8_kv_static =
        fp8_kv_cache && kv_cache_dtype == "fp8_e4m3_static";
    const bool fp8_index_cache =
        insert_kv && process_index && index_cache_dtype.rfind("fp8", 0) == 0;
    const bool fp4_index_cache = index_cache_dtype == "mxfp4" || nvfp4_index_cache;
    AITER_CHECK(!fp4_index_cache || (insert_kv && process_index),
                "index_cache_dtype='mxfp4'/'nvfp4' requires the sparse insert mode "
                "(kv caches + index branch)");
    const int expected_row = (nq + 2 * nkv + (has_index ? niq + 1 : 0)) * kHeadDim;
    AITER_CHECK(positions.dim() == 1 && positions.size(0) >= num_tokens,
                "positions must be 1D with at least num_tokens elements");
    AITER_CHECK(qkv.dim() == 2 && qkv.size(1) == expected_row,
                "qkv must be [num_tokens, (num_heads + 2*num_kv_heads"
                " + optional index heads) * 128]");
    if(process_index)
    {
        AITER_CHECK(index_q_norm_weight.has_value() && index_k_norm_weight.has_value(),
                    "index branch requires both index norm weights");
        AITER_CHECK(index_q_norm_weight->is_gpu() && index_k_norm_weight->is_gpu() &&
                        index_q_norm_weight->is_contiguous() &&
                        index_k_norm_weight->is_contiguous(),
                    "index norm weights must be contiguous CUDA tensors");
        AITER_CHECK(index_q_norm_weight->dtype() == qkv.dtype() &&
                        index_k_norm_weight->dtype() == qkv.dtype(),
                    "index norm weights dtype must match qkv");
        AITER_CHECK(index_q_norm_weight->numel() == kHeadDim &&
                        index_k_norm_weight->numel() == kHeadDim,
                    "index norm weights must have 128 elements");
    }

    // page-128 K/V cache strides ([num_blocks, block_size, num_kv_heads, head_dim]);
    // unused in asm_layout (kernel computes SHUFFLE offsets directly).
    int64_t k_s_block = 0;
    int64_t k_s_token = 0;
    int64_t k_s_head = 0;
    int64_t v_s_block = 0;
    int64_t v_s_token = 0;
    int64_t v_s_head = 0;
    int x = 0;  // SHUFFLE interleave factor = 16 / cache_itemsize (asm_layout only)
    int max_kv_tokens = 0;  // page-128 per-token scale stride (scales: [nkv, max_kv_tokens])
    NvRows nv_rows{};       // NVFP4 row layout: the scale-plane strides and the index rows
    // Whether t is a plane of the NVFP4 row layout, [pages, (heads,) 128, width] on qkv's device
    // (heads = 0: no head dim): uint8, or a byte dtype for a scale plane; token rows contiguous;
    // free page / head strides (bytes) that keep its (page, head)s apart, so that no two rows the
    // kernel writes share bytes: pages step over a whole page's heads, or heads over a whole
    // head's pages (an expanded view, stride 0, would alias its pages). Any base and any such
    // strides will do: the stores assume no alignment.
    const auto nv_plane = [&](const aiter_tensor_t& t, int64_t pages, int64_t heads, int width,
                              bool scales) {
        const int d = heads ? 4 : 3;
        if(!(t.is_gpu() && t.device_id == qkv.device_id &&
             (scales ? is_bytes(t) : t.dtype() == AITER_DTYPE_u8) && t.dim() == d &&
             t.size(0) == pages && (!heads || t.size(1) == heads) && t.size(d - 2) == kNvTokens &&
             t.size(d - 1) == width && t.stride(d - 1) == 1 && t.stride(d - 2) == width))
        {
            return false;
        }
        const int64_t block = int64_t{kNvTokens} * width; // bytes of one (page, head)
        const int64_t np = pages, sp = t.stride(0);
        const int64_t nh = heads ? heads : 1, sh = heads ? t.stride(1) : 0;
        // a dim of one entry is never stepped
        const auto clears = [](int64_t n, int64_t stride, int64_t bytes) {
            return n <= 1 || stride >= bytes;
        };
        return (clears(np, sp, block + (nh - 1) * sh) && clears(nh, sh, block)) ||
               (clears(nh, sh, block + (np - 1) * sp) && clears(np, sp, block));
    };
    if(insert_kv)
    {
        AITER_CHECK(block_size > 0, "block_size must be positive in insert mode");
        AITER_CHECK(slot_mapping.has_value() && slot_mapping->is_gpu() &&
                        slot_mapping->is_contiguous() &&
                        slot_mapping->dtype() == AITER_DTYPE_i64,
                    "insert mode requires contiguous int64 CUDA slot_mapping");
        AITER_CHECK(slot_mapping->dim() == 1 && slot_mapping->size(0) >= num_tokens,
                    "slot_mapping must be 1D with at least num_tokens elements");
        if(process_index && !index_slot_mapping.has_value())
        {
            index_slot_mapping = slot_mapping;
        }
        if(process_index)
        {
            AITER_CHECK(index_slot_mapping.has_value() && index_slot_mapping->is_gpu() &&
                            index_slot_mapping->is_contiguous() &&
                            index_slot_mapping->dtype() == AITER_DTYPE_i64,
                        "sparse insert mode requires contiguous int64 CUDA index_slot_mapping");
            AITER_CHECK(index_slot_mapping->dim() == 1 &&
                            index_slot_mapping->size(0) >= num_tokens,
                        "index_slot_mapping must be 1D with at least num_tokens elements");
            AITER_CHECK(index_cache.has_value() && index_cache->is_gpu() &&
                            (nvfp4_index_rows || index_cache->is_contiguous()),
                        "sparse insert mode requires contiguous CUDA index_cache");
            AITER_CHECK(index_cache_dtype == "auto" || index_cache_dtype.rfind("fp8", 0) == 0 ||
                            fp4_index_cache || nvfp4_index_rows,
                        "sparse insert mode expects index_cache_dtype='auto', fp8, mxfp4 or nvfp4");
            if(nvfp4_index_rows)
            {
                // The same 128 tokens a page as the K/V pool.
                const aiter_tensor_t& ip = *index_cache;
                const aiter_tensor_t& is = *index_scale;
                AITER_CHECK(nv_plane(ip, ip.size(0), 0, kHeadDim / 2, false) &&
                                nv_plane(is, ip.size(0), 0, kHeadDim / 16, true),
                            "nvfp4 row-layout index_cache / index_scale must be uint8 "
                            "[num_pages, 128, 64] and byte [num_pages, 128, 8] planes with "
                            "contiguous token rows and non-overlapping pages, on qkv's device");
                nv_rows.index_scale      = reinterpret_cast<uint8_t*>(is.data_ptr());
                nv_rows.index_page       = ip.stride(0);
                nv_rows.index_scale_page = is.stride(0);
            }
            else if(nvfp4_index_cache)
            {
                AITER_CHECK(index_cache->dtype() == AITER_DTYPE_u8 &&
                                index_cache->numel() % kNvIndexPage == 0,
                            "nvfp4 sparse insert mode requires a uint8 index_cache of whole "
                            "9216 B pages");
            }
            else if(fp4_index_cache)
            {
                AITER_CHECK(index_cache->dtype() == AITER_DTYPE_u8 &&
                                index_cache->numel() % kFp4PageBytes == 0,
                            "mxfp4 sparse insert mode requires a uint8 index_cache of whole "
                            "8704 B pages");
            }
            else if(fp8_index_cache)
            {
                AITER_CHECK(index_cache->dtype() == AITER_DTYPE_fp8 ||
                                index_cache->dtype() == AITER_DTYPE_u8,
                            "fp8 sparse insert mode requires fp8 or uint8 index_cache");
            }
            else
            {
                AITER_CHECK(index_cache->dtype() == qkv.dtype(),
                            "non-fp8 sparse insert mode requires matching index_cache");
            }
        }

        // K/V cache dtype + scale checks (common to both layouts). kv_cache_k is the
        // dtype reference for both the SHUFFLE and page-128 caches.
        const aiter_tensor_t& kc = *kv_cache_k;
        AITER_CHECK(kc.is_gpu(), "kv cache must be CUDA");
        if(fp8_kv_cache)
        {
            AITER_CHECK(kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3" ||
                            kv_cache_dtype == "fp8_e4m3_unit" ||
                            kv_cache_dtype == "fp8_e4m3_static",
                        "fused_qknorm_idxrqknorm fp8 cache insert supports "
                        "fp8/fp8_e4m3 per-token, fp8_e4m3_unit, or "
                        "fp8_e4m3_static only");
            AITER_CHECK(kc.dtype() == AITER_DTYPE_fp8 || kc.dtype() == AITER_DTYPE_u8,
                        "fp8 kv_cache must use float8_e4m3 or uint8 storage");
            AITER_CHECK(k_scale.has_value() == v_scale.has_value(),
                        "k_scale and v_scale must be provided together");
            if(fp8_kv_per_token)
            {
                // k_scale/v_scale are per-token dynamic-quant OUTPUT tensors (fp32).
                // Their exact shape is validated in the layout branches below.
                AITER_CHECK(k_scale.has_value() && k_scale->is_gpu() && v_scale->is_gpu() &&
                                k_scale->is_contiguous() && v_scale->is_contiguous() &&
                                k_scale->dtype() == AITER_DTYPE_fp32 &&
                                v_scale->dtype() == AITER_DTYPE_fp32,
                            "fp8 per-token insert requires contiguous float32 CUDA "
                            "k_scale/v_scale output tensors");
            }
            else if(fp8_kv_static)
            {
                AITER_CHECK(k_scale.has_value() && v_scale.has_value() &&
                                k_scale->is_gpu() && v_scale->is_gpu() &&
                                k_scale->is_contiguous() && v_scale->is_contiguous() &&
                                k_scale->dtype() == AITER_DTYPE_fp32 &&
                                v_scale->dtype() == AITER_DTYPE_fp32 &&
                                k_scale->numel() == 1 && v_scale->numel() == 1,
                            "fp8_e4m3_static requires single-element contiguous "
                            "float32 CUDA k_scale/v_scale input tensors");
            }
            else
            {
                AITER_CHECK(!k_scale.has_value(),
                            "fp8_e4m3_unit does not accept k_scale/v_scale tensors");
            }
        }
        else
        {
            AITER_CHECK(kv_cache_dtype == "auto" || fp4_kv_cache,
                        "non-fp8 fused_qknorm_idxrqknorm expects kv_cache_dtype='auto', 'mxfp4' "
                        "or 'nvfp4'");
            AITER_CHECK(fp4_kv_cache ? kc.dtype() == AITER_DTYPE_u8 : kc.dtype() == qkv.dtype(),
                        "kv_cache dtype must match qkv for a non-fp8 cache (uint8 for "
                        "mxfp4/nvfp4)");
            AITER_CHECK(nvfp4_kv_cache || !fp4_kv_cache ||
                            (!k_scale.has_value() && !v_scale.has_value()),
                        "kv_cache_dtype='mxfp4' keeps its scales in the pages: no k_scale/v_scale");
            AITER_CHECK(!nvfp4_kv_cache || nvfp4_rows ||
                            (k_scale.has_value() && v_scale.has_value() && k_scale->is_gpu() &&
                             v_scale->is_gpu() && k_scale->dtype() == AITER_DTYPE_fp32 &&
                             v_scale->dtype() == AITER_DTYPE_fp32 && k_scale->numel() == 1 &&
                             v_scale->numel() == 1),
                        "kv_cache_dtype='nvfp4' takes the fp32 global k_scale/v_scale, one "
                        "element each");
        }

        // Whether the index cache holds `tokens` rows (whole pages: 8704 B mxfp4, 9216 B nvfp4).
        const auto index_holds = [&](int64_t tokens) {
            return nvfp4_index_cache ? index_cache->numel() / kNvIndexPage * kNvTokens >= tokens
                   : fp4_index_cache
                       ? index_cache->numel() / kFp4PageBytes * kFp4PageTokens >= tokens
                       : index_cache->numel() >= tokens * kHeadDim;
        };
        AITER_CHECK(!nvfp4_kv_cache || block_size == kNvTokens,
                    "kv_cache_dtype='nvfp4' pages hold 128 tokens: block_size must be 128");
        if(nvfp4_rows)
        {
            // Row layout: payload [num_pages, nkv, 128, 64] and scales [num_pages, nkv, 128, 8],
            // each plane on its own strides (nv_plane).
            const int64_t pages = kv_cache_k->size(0);
            AITER_CHECK(nv_plane(*kv_cache_k, pages, nkv, kHeadDim / 2, false) &&
                            nv_plane(*kv_cache_v, pages, nkv, kHeadDim / 2, false),
                        "nvfp4 row-layout kv_cache_k / kv_cache_v must be uint8 "
                        "[num_pages, num_kv_heads, 128, 64] with contiguous token rows and "
                        "non-overlapping pages and heads, on qkv's device");
            AITER_CHECK(v_scale.has_value() &&
                            nv_plane(*k_scale, pages, nkv, kHeadDim / 16, true) &&
                            nv_plane(*v_scale, pages, nkv, kHeadDim / 16, true),
                        "nvfp4 row-layout k_scale / v_scale must be byte "
                        "[num_pages, num_kv_heads, 128, 8] planes with contiguous token rows "
                        "and non-overlapping pages and heads, on qkv's device");
            k_s_block            = kv_cache_k->stride(0);
            k_s_head             = kv_cache_k->stride(1);
            v_s_block            = kv_cache_v->stride(0);
            v_s_head             = kv_cache_v->stride(1);
            nv_rows.k_scale_page = k_scale->stride(0);
            nv_rows.k_scale_head = k_scale->stride(1);
            nv_rows.v_scale_page = v_scale->stride(0);
            nv_rows.v_scale_head = v_scale->stride(1);
            // The index cache, of any type, is addressed by index_slot_mapping alone (an fp8
            // or model-dtype one may be a token-major staging buffer), so the KV pages do not
            // size it. Caller contract, as in asm_layout: every non-negative
            // index_slot_mapping entry is below the rows it holds.
            AITER_CHECK(!process_index || index_cache->device_id == qkv.device_id,
                        "index_cache must be on qkv's device");
        }
        else if(nvfp4_kv_cache)
        {
            // [num_pages, 2 * num_kv_heads * 9216] uint8, K side then V side; kv_cache_k and
            // kv_cache_v are the same pages. The page stride (bytes) may be wider; 16 B aligned
            // for the 16 B V loads and the 64-bit V nibble atomics.
            AITER_CHECK(
                kv_cache_k->dtype() == AITER_DTYPE_u8 && kv_cache_v->dtype() == AITER_DTYPE_u8 &&
                    kv_cache_k->data_ptr() == kv_cache_v->data_ptr() && kv_cache_k->dim() == 2 &&
                    kv_cache_k->size(1) == 2 * nkv * kNvHeadSide && kv_cache_k->stride(1) == 1 &&
                    kv_cache_k->stride(0) % 16 == 0 && kv_cache_k->data_ptr() != nullptr &&
                    reinterpret_cast<uintptr_t>(kv_cache_k->data_ptr()) % 16 == 0,
                "nvfp4 kv_cache_k and kv_cache_v must be the same uint8 "
                "[num_pages, 2 * num_kv_heads * 9216] pages (16 B aligned)");
            // A page stride below the page size (e.g. an expanded view, stride 0) would alias
            // distinct pages.
            AITER_CHECK(kv_cache_k->size(0) <= 1 || kv_cache_k->stride(0) >= kv_cache_k->size(1),
                        "nvfp4 kv_cache page stride must be at least the page size");
            // The launch runs on qkv's device and reads these through raw pointers.
            AITER_CHECK(kv_cache_k->device_id == qkv.device_id &&
                            k_scale->device_id == qkv.device_id &&
                            v_scale->device_id == qkv.device_id &&
                            (!process_index || index_cache->device_id == qkv.device_id),
                        "nvfp4 kv_cache, k_scale, v_scale and index_cache must be on qkv's device");
            k_s_block = kv_cache_k->stride(0);
            v_s_block = k_s_block;
            if(process_index)
            {
                AITER_CHECK(index_holds(kv_cache_k->size(0) * block_size),
                            "index_cache must contain at least num_blocks * block_size rows");
            }
        }
        else if(fp4_kv_cache)
        {
            // [num_pages, num_kv_heads, 8704] uint8 per side: one page of kFp4PageTokens
            // tokens per (page, head), [128 x 64 B e2m1][128 x 4 B e8m0]; the strides are
            // the pages' own (bytes), so K and V may be views into one single-region pool.
            AITER_CHECK(block_size == kFp4PageTokens,
                        "kv_cache_dtype='mxfp4' pages hold 128 tokens: block_size must be 128");
            AITER_CHECK(kv_cache_k->is_gpu() && kv_cache_v->is_gpu() &&
                            kv_cache_k->dtype() == AITER_DTYPE_u8 &&
                            kv_cache_v->dtype() == AITER_DTYPE_u8,
                        "mxfp4 kv_cache_k/kv_cache_v must be uint8 CUDA tensors");
            AITER_CHECK(kv_cache_k->dim() == 3 && kv_cache_k->size(1) == nkv &&
                            kv_cache_k->size(2) == kFp4PageBytes && kv_cache_k->stride(2) == 1 &&
                            kv_cache_v->dim() == 3 && kv_cache_v->size(0) == kv_cache_k->size(0) &&
                            kv_cache_v->size(1) == nkv &&
                            kv_cache_v->size(2) == kFp4PageBytes && kv_cache_v->stride(2) == 1,
                        "mxfp4 kv_cache_k/kv_cache_v must be [num_pages, num_kv_heads, 8704] "
                        "with the same num_pages and a contiguous last dim");
            k_s_block = kv_cache_k->stride(0);
            k_s_head  = kv_cache_k->stride(1);
            v_s_block = kv_cache_v->stride(0);
            v_s_head  = kv_cache_v->stride(1);
            if(process_index)
            {
                AITER_CHECK(index_holds(kv_cache_k->size(0) * block_size),
                            "index_cache must contain at least num_blocks * block_size rows");
            }
        }
        else if(asm_layout)
        {
            // SHUFFLE (asm_layout) caches, matching reshape_and_cache(asm_layout=true):
            //   K [num_blocks, num_kv_heads, head_dim/x, block_size, x]
            //   V [num_blocks, num_kv_heads, block_size/x, head_dim, x]
            // with x = 16 / cache_itemsize and block_size the (physical) ASM page.
            const int itemsize = static_cast<int>(kv_cache_k->element_size());
            AITER_CHECK(itemsize > 0 && (16 % itemsize) == 0,
                        "asm_layout kv cache element size must divide 16");
            x = 16 / itemsize;
            AITER_CHECK(kHeadDim % x == 0 && block_size % x == 0,
                        "asm_layout requires x | head_dim and x | block_size");
            AITER_CHECK(kv_cache_k->is_gpu() && kv_cache_k->is_contiguous() &&
                            kv_cache_v->is_gpu() && kv_cache_v->is_contiguous(),
                        "asm_layout kv_cache_k/kv_cache_v must be contiguous CUDA");
            AITER_CHECK(kv_cache_k->dtype() == kv_cache_v->dtype(),
                        "asm_layout kv_cache_k/kv_cache_v dtype must match");
            AITER_CHECK(kv_cache_k->dim() == 5 && kv_cache_k->size(1) == nkv &&
                            kv_cache_k->size(2) == kHeadDim / x &&
                            kv_cache_k->size(3) == block_size && kv_cache_k->size(4) == x,
                        "kv_cache_k must be [num_blocks, num_kv_heads, head_dim/x, "
                        "block_size, x]");
            // The page spans are equal for separately allocated K/V caches. Packed
            // LBHNC storage instead exposes K from the beginning of each packed
            // block and V from an offset base pointer, so their contiguous tensor
            // spans intentionally have different size(0). Rebased slot mappings
            // still address the same logical page domain in both views.
            AITER_CHECK(kv_cache_v->dim() == 5 && kv_cache_v->size(1) == nkv &&
                            kv_cache_v->size(2) == block_size / x &&
                            kv_cache_v->size(3) == kHeadDim && kv_cache_v->size(4) == x,
                        "kv_cache_v must be [page_span, num_kv_heads, block_size/x, "
                        "head_dim, x]");
            if(process_index)
            {
                // Main-cache size(0) is a physical storage span in packed LBHNC
                // mode and includes gaps belonging to the opposite K/V side. It
                // therefore cannot define the independently mapped index-cache
                // capacity: no capacity check is possible here. Caller contract (as for
                // slot_mapping): every non-negative index_slot_mapping entry must be below
                // the rows index_cache holds (numel / 128; numel / 8704 * 128 for mxfp4).
                AITER_CHECK(index_cache->numel() % kHeadDim == 0,
                            "index_cache must contain contiguous 128-element rows");
            }
            // strides unused in asm_layout (kernel computes SHUFFLE offsets directly).
            if(fp8_kv_per_token)
            {
                // Per-token dequant scales: [num_blocks, num_kv_heads, block_size]
                // (mirrors reshape_and_cache_with_pertoken_quant asm_layout).
                // For packed views, the shorter span is the common page-id
                // domain reachable from both offset base pointers.
                const int64_t scale_page_span =
                    kv_cache_k->size(0) < kv_cache_v->size(0)
                        ? kv_cache_k->size(0)
                        : kv_cache_v->size(0);
                AITER_CHECK(k_scale->numel() >= scale_page_span * nkv * block_size &&
                                v_scale->numel() >= scale_page_span * nkv * block_size,
                            "asm_layout fp8 per-token k_scale/v_scale must have at least "
                            "common_page_span * num_kv_heads * block_size elements");
            }
        }
        else
        {
            // page-128 caches as separate K and V tensors
            //   [num_blocks, block_size, num_kv_heads, head_dim] (head_dim contiguous).
            // These are typically the key/value slices of a fused
            // [num_blocks, 2, block_size, num_kv_heads, head_dim] cache.
            AITER_CHECK(kv_cache_k->is_gpu() && kv_cache_v->is_gpu(),
                        "kv_cache_k/kv_cache_v must be CUDA");
            AITER_CHECK(kv_cache_k->dtype() == kv_cache_v->dtype(),
                        "kv_cache_k/kv_cache_v dtype must match");
            AITER_CHECK(kv_cache_k->dim() == 4 && kv_cache_k->size(1) == block_size &&
                            kv_cache_k->size(2) == nkv && kv_cache_k->size(3) == kHeadDim &&
                            kv_cache_k->stride(3) == 1,
                        "page-128 kv_cache_k must be [num_blocks, block_size, "
                        "num_kv_heads, 128] with contiguous head_dim");
            AITER_CHECK(kv_cache_v->dim() == 4 && kv_cache_v->size(0) == kv_cache_k->size(0) &&
                            kv_cache_v->size(1) == block_size && kv_cache_v->size(2) == nkv &&
                            kv_cache_v->size(3) == kHeadDim && kv_cache_v->stride(3) == 1,
                        "page-128 kv_cache_v must be [num_blocks, block_size, "
                        "num_kv_heads, 128] with contiguous head_dim");
            if(process_index)
            {
                AITER_CHECK(index_holds(kv_cache_k->size(0) * block_size),
                            "index_cache must contain at least num_blocks * block_size * 128 elements");
            }
            k_s_block = kv_cache_k->stride(0);
            k_s_token = kv_cache_k->stride(1);
            k_s_head = kv_cache_k->stride(2);
            v_s_block = kv_cache_v->stride(0);
            v_s_token = kv_cache_v->stride(1);
            v_s_head = kv_cache_v->stride(2);
            if(fp8_kv_per_token)
            {
                // Per-token dequant scales: [num_kv_heads, max_kv_tokens] with
                // idx = head * max_kv_tokens + slot (mirrors
                // reshape_and_cache_with_pertoken_quant page-128). max_kv_tokens is the
                // scale tensor's last-dim size (caller-sized to cover all slots).
                AITER_CHECK(k_scale->dim() == 2 && v_scale->dim() == 2 &&
                                k_scale->size(0) == nkv && v_scale->size(0) == nkv &&
                                k_scale->size(1) == v_scale->size(1),
                            "page-128 fp8 per-token k_scale/v_scale must be "
                            "[num_kv_heads, max_kv_tokens]");
                max_kv_tokens = static_cast<int>(k_scale->size(1));
                const int64_t num_blocks = kv_cache_k->size(0);
                AITER_CHECK(max_kv_tokens >= num_blocks * block_size,
                            "page-128 fp8 per-token scale max_kv_tokens must be >= "
                            "num_blocks * block_size");
            }
        }
    }

    const bool q_is_fp8 = q_out.has_value() && (q_out->dtype() == AITER_DTYPE_fp8 ||
                                                q_out->dtype() == AITER_DTYPE_u8);
    if(q_out.has_value())
    {
        AITER_CHECK(!q_is_fp8 || insert_kv, "fp8 q_out requires the insert mode (kv caches)");
        AITER_CHECK(q_out->is_gpu() && q_out->is_contiguous() &&
                        (q_out->dtype() == qkv.dtype() || q_is_fp8),
                    "q_out must be contiguous CUDA and match qkv dtype or fp8 e4m3");
        AITER_CHECK(q_out->numel() == static_cast<int64_t>(num_tokens) * nq * kHeadDim,
                    "q_out must have num_tokens * num_heads * 128 elements");
    }
    if(index_q_out.has_value())
    {
        AITER_CHECK(has_index, "index_q_out requires num_index_heads > 0");
        const bool index_q_is_fp8 = index_q_out->dtype() == AITER_DTYPE_fp8 ||
                                    index_q_out->dtype() == AITER_DTYPE_u8;
        AITER_CHECK(index_q_out->is_gpu() && index_q_out->is_contiguous() &&
                        (index_q_out->dtype() == qkv.dtype() || index_q_is_fp8),
                    "index_q_out must be contiguous CUDA and match qkv dtype or fp8 e4m3");
        AITER_CHECK(index_q_out->numel() == static_cast<int64_t>(num_tokens) * niq * kHeadDim,
                    "index_q_out must have num_tokens * num_index_heads * 128 elements");
    }

    const hipStream_t stream = aiter::getCurrentHIPStream();

    AITER_DISPATCH_FLOATING16_TYPES_rmTorch(qkv.dtype(), "fused_qknorm_idxrqknorm", [&] {
        using T = scalar_t;
        const bool index_q_is_fp8 =
            index_q_out.has_value() && (index_q_out->dtype() == AITER_DTYPE_fp8 ||
                                        index_q_out->dtype() == AITER_DTYPE_u8);
        T* index_q_ptr = (!index_q_is_fp8 && index_q_out.has_value())
                             ? reinterpret_cast<T*>(index_q_out->data_ptr())
                             : nullptr;
        opus::fp8_t* index_q_fp8_ptr =
            index_q_is_fp8 ? reinterpret_cast<opus::fp8_t*>(index_q_out->data_ptr())
                           : nullptr;
        T* q_ptr = (!q_is_fp8 && q_out.has_value()) ? reinterpret_cast<T*>(q_out->data_ptr())
                                                    : nullptr;
        opus::fp8_t* q_fp8_ptr =
            q_is_fp8 ? reinterpret_cast<opus::fp8_t*>(q_out->data_ptr()) : nullptr;
        if(fp4_kv_cache || fp4_index_cache)
        {
            // FP4 (MXFP4/NVFP4) main K/V and/or index K (sparse insert only); the other cache
            // keeps its type.
            const bool kv_scaled = fp8_kv_per_token || fp8_kv_static || nvfp4_kv_cache;
            auto launch_fp4 = [&]<typename CacheT,
                                  typename IndexT,
                                  vllm::Fp8KVCacheDataType kv_dt,
                                  vllm::Fp8KVCacheDataType index_dt,
                                  bool kIndexFp4,
                                  bool kKvFp4,
                                  bool kNv,
                                  bool kNvRowsT      = false,
                                  bool kNvIndexRowsT = false>() {
                launchFusedQKNormIdxrQKNorm<T, CacheT, IndexT, kv_dt, index_dt, kIndexFp4, kKvFp4,
                                            kNv, kNvRowsT, kNvIndexRowsT>(
                    reinterpret_cast<T*>(qkv.data_ptr()),
                    q_ptr,
                    index_q_ptr,
                    index_q_fp8_ptr,
                    reinterpret_cast<const T*>(q_norm_weight.data_ptr()),
                    reinterpret_cast<const T*>(k_norm_weight.data_ptr()),
                    process_index ? reinterpret_cast<const T*>(index_q_norm_weight->data_ptr())
                                  : nullptr,
                    process_index ? reinterpret_cast<const T*>(index_k_norm_weight->data_ptr())
                                  : nullptr,
                    reinterpret_cast<const T*>(cos_sin_cache.data_ptr()),
                    reinterpret_cast<int64_t*>(positions.data_ptr()),
                    reinterpret_cast<int64_t*>(slot_mapping->data_ptr()),
                    process_index ? reinterpret_cast<int64_t*>(index_slot_mapping->data_ptr())
                                  : nullptr,
                    reinterpret_cast<CacheT*>(kv_cache_k->data_ptr()),
                    reinterpret_cast<CacheT*>(kv_cache_v->data_ptr()),
                    process_index ? reinterpret_cast<IndexT*>(index_cache->data_ptr()) : nullptr,
                    kv_scaled ? reinterpret_cast<float*>(k_scale->data_ptr()) : nullptr,
                    kv_scaled ? reinterpret_cast<float*>(v_scale->data_ptr()) : nullptr,
                    static_cast<float>(eps),
                    static_cast<int>(rotary_dim),
                    num_tokens,
                    nq,
                    nkv,
                    niq,
                    static_cast<int>(block_size),
                    x,
                    max_kv_tokens,
                    k_s_block,
                    k_s_token,
                    k_s_head,
                    v_s_block,
                    v_s_token,
                    v_s_head,
                    has_index,
                    process_index,
                    insert_kv,
                    fp8_kv_per_token,
                    fp8_kv_static,
                    asm_layout,
                    stream,
                    q_fp8_ptr,
                    nv_rows);
            };
            using Dt = vllm::Fp8KVCacheDataType;
            if(nvfp4_rows)
            {
                // The index cache keeps its type (fp8, the model dtype or NVFP4 rows); an
                // index-less call never reads it.
                if(nvfp4_index_rows)
                {
                    launch_fp4.template operator()<uint8_t, uint8_t, Dt::kAuto, Dt::kAuto, false,
                                                   true, false, true, true>();
                }
                else if(fp8_index_cache)
                {
                    launch_fp4.template operator()<uint8_t, opus::fp8_t, Dt::kAuto, Dt::kFp8E4M3,
                                                   false, true, false, true>();
                }
                else
                {
                    launch_fp4.template
                    operator()<uint8_t, T, Dt::kAuto, Dt::kAuto, false, true, false, true>();
                }
            }
            else if(nvfp4_kv_cache)
            {
                launch_fp4.template
                operator()<uint8_t, uint8_t, Dt::kAuto, Dt::kAuto, true, true, true>();
            }
            else if(fp4_kv_cache && fp4_index_cache)
            {
                launch_fp4.template
                operator()<uint8_t, uint8_t, Dt::kAuto, Dt::kAuto, true, true, false>();
            }
            else if(fp4_kv_cache && process_index && index_cache_dtype != "auto")
            {
                launch_fp4.template
                operator()<uint8_t, opus::fp8_t, Dt::kAuto, Dt::kFp8E4M3, false, true, false>();
            }
            else if(fp4_kv_cache)
            {
                launch_fp4
                    .template operator()<uint8_t, T, Dt::kAuto, Dt::kAuto, false, true, false>();
            }
            else if(fp8_kv_cache)
            {
                launch_fp4.template
                operator()<opus::fp8_t, uint8_t, Dt::kFp8E4M3, Dt::kAuto, true, false, false>();
            }
            else
            {
                launch_fp4
                    .template operator()<T, uint8_t, Dt::kAuto, Dt::kAuto, true, false, false>();
            }
            return;
        }
        if(fp8_kv_cache)
        {
            if(fp8_index_cache)
            {
                launchFusedQKNormIdxrQKNorm<T,
                                            opus::fp8_t,
                                            opus::fp8_t,
                                            vllm::Fp8KVCacheDataType::kFp8E4M3,
                                            vllm::Fp8KVCacheDataType::kFp8E4M3>(
                reinterpret_cast<T*>(qkv.data_ptr()),
                q_ptr,
                index_q_ptr,
                index_q_fp8_ptr,
                reinterpret_cast<const T*>(q_norm_weight.data_ptr()),
                reinterpret_cast<const T*>(k_norm_weight.data_ptr()),
                process_index ? reinterpret_cast<const T*>(index_q_norm_weight->data_ptr())
                              : nullptr,
                process_index ? reinterpret_cast<const T*>(index_k_norm_weight->data_ptr())
                              : nullptr,
                reinterpret_cast<const T*>(cos_sin_cache.data_ptr()),
                reinterpret_cast<int64_t*>(positions.data_ptr()),
                insert_kv ? reinterpret_cast<int64_t*>(slot_mapping->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<int64_t*>(index_slot_mapping->data_ptr())
                    : nullptr,
                insert_kv ? reinterpret_cast<opus::fp8_t*>(kv_cache_k->data_ptr()) : nullptr,
                insert_kv ? reinterpret_cast<opus::fp8_t*>(kv_cache_v->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<opus::fp8_t*>(index_cache->data_ptr())
                    : nullptr,
                (fp8_kv_per_token || fp8_kv_static)
                    ? reinterpret_cast<float*>(k_scale->data_ptr())
                    : nullptr,
                (fp8_kv_per_token || fp8_kv_static)
                    ? reinterpret_cast<float*>(v_scale->data_ptr())
                    : nullptr,
                static_cast<float>(eps),
                static_cast<int>(rotary_dim),
                num_tokens,
                nq,
                nkv,
                niq,
                static_cast<int>(block_size),
                x,
                max_kv_tokens,
                k_s_block,
                k_s_token,
                k_s_head,
                v_s_block,
                v_s_token,
                v_s_head,
                has_index,
                process_index,
                insert_kv,
                fp8_kv_per_token,
                fp8_kv_static,
                asm_layout,
                stream,
                q_fp8_ptr);
            }
            else
            {
                launchFusedQKNormIdxrQKNorm<T,
                                            opus::fp8_t,
                                            T,
                                            vllm::Fp8KVCacheDataType::kFp8E4M3,
                                            vllm::Fp8KVCacheDataType::kAuto>(
                reinterpret_cast<T*>(qkv.data_ptr()),
                q_ptr,
                index_q_ptr,
                index_q_fp8_ptr,
                reinterpret_cast<const T*>(q_norm_weight.data_ptr()),
                reinterpret_cast<const T*>(k_norm_weight.data_ptr()),
                process_index ? reinterpret_cast<const T*>(index_q_norm_weight->data_ptr())
                              : nullptr,
                process_index ? reinterpret_cast<const T*>(index_k_norm_weight->data_ptr())
                              : nullptr,
                reinterpret_cast<const T*>(cos_sin_cache.data_ptr()),
                reinterpret_cast<int64_t*>(positions.data_ptr()),
                insert_kv ? reinterpret_cast<int64_t*>(slot_mapping->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<int64_t*>(index_slot_mapping->data_ptr())
                    : nullptr,
                insert_kv ? reinterpret_cast<opus::fp8_t*>(kv_cache_k->data_ptr()) : nullptr,
                insert_kv ? reinterpret_cast<opus::fp8_t*>(kv_cache_v->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<T*>(index_cache->data_ptr())
                    : nullptr,
                (fp8_kv_per_token || fp8_kv_static)
                    ? reinterpret_cast<float*>(k_scale->data_ptr())
                    : nullptr,
                (fp8_kv_per_token || fp8_kv_static)
                    ? reinterpret_cast<float*>(v_scale->data_ptr())
                    : nullptr,
                static_cast<float>(eps),
                static_cast<int>(rotary_dim),
                num_tokens,
                nq,
                nkv,
                niq,
                static_cast<int>(block_size),
                x,
                max_kv_tokens,
                k_s_block,
                k_s_token,
                k_s_head,
                v_s_block,
                v_s_token,
                v_s_head,
                has_index,
                process_index,
                insert_kv,
                fp8_kv_per_token,
                fp8_kv_static,
                asm_layout,
                stream,
                q_fp8_ptr);
            }
        }
        else
        {
            if(fp8_index_cache)
            {
                launchFusedQKNormIdxrQKNorm<T,
                                            T,
                                            opus::fp8_t,
                                            vllm::Fp8KVCacheDataType::kAuto,
                                            vllm::Fp8KVCacheDataType::kFp8E4M3>(
                reinterpret_cast<T*>(qkv.data_ptr()),
                q_ptr,
                index_q_ptr,
                index_q_fp8_ptr,
                reinterpret_cast<const T*>(q_norm_weight.data_ptr()),
                reinterpret_cast<const T*>(k_norm_weight.data_ptr()),
                process_index ? reinterpret_cast<const T*>(index_q_norm_weight->data_ptr())
                              : nullptr,
                process_index ? reinterpret_cast<const T*>(index_k_norm_weight->data_ptr())
                              : nullptr,
                reinterpret_cast<const T*>(cos_sin_cache.data_ptr()),
                reinterpret_cast<int64_t*>(positions.data_ptr()),
                insert_kv ? reinterpret_cast<int64_t*>(slot_mapping->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<int64_t*>(index_slot_mapping->data_ptr())
                    : nullptr,
                insert_kv ? reinterpret_cast<T*>(kv_cache_k->data_ptr()) : nullptr,
                insert_kv ? reinterpret_cast<T*>(kv_cache_v->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<opus::fp8_t*>(index_cache->data_ptr())
                    : nullptr,
                nullptr,
                nullptr,
                static_cast<float>(eps),
                static_cast<int>(rotary_dim),
                num_tokens,
                nq,
                nkv,
                niq,
                static_cast<int>(block_size),
                x,
                max_kv_tokens,
                k_s_block,
                k_s_token,
                k_s_head,
                v_s_block,
                v_s_token,
                v_s_head,
                has_index,
                process_index,
                insert_kv,
                fp8_kv_per_token,
                fp8_kv_static,
                asm_layout,
                stream,
                q_fp8_ptr);
            }
            else
            {
                launchFusedQKNormIdxrQKNorm<T,
                                            T,
                                            T,
                                            vllm::Fp8KVCacheDataType::kAuto,
                                            vllm::Fp8KVCacheDataType::kAuto>(
                reinterpret_cast<T*>(qkv.data_ptr()),
                q_ptr,
                index_q_ptr,
                index_q_fp8_ptr,
                reinterpret_cast<const T*>(q_norm_weight.data_ptr()),
                reinterpret_cast<const T*>(k_norm_weight.data_ptr()),
                process_index ? reinterpret_cast<const T*>(index_q_norm_weight->data_ptr())
                              : nullptr,
                process_index ? reinterpret_cast<const T*>(index_k_norm_weight->data_ptr())
                              : nullptr,
                reinterpret_cast<const T*>(cos_sin_cache.data_ptr()),
                reinterpret_cast<int64_t*>(positions.data_ptr()),
                insert_kv ? reinterpret_cast<int64_t*>(slot_mapping->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<int64_t*>(index_slot_mapping->data_ptr())
                    : nullptr,
                insert_kv ? reinterpret_cast<T*>(kv_cache_k->data_ptr()) : nullptr,
                insert_kv ? reinterpret_cast<T*>(kv_cache_v->data_ptr()) : nullptr,
                (insert_kv && process_index)
                    ? reinterpret_cast<T*>(index_cache->data_ptr())
                    : nullptr,
                nullptr,
                nullptr,
                static_cast<float>(eps),
                static_cast<int>(rotary_dim),
                num_tokens,
                nq,
                nkv,
                niq,
                static_cast<int>(block_size),
                x,
                max_kv_tokens,
                k_s_block,
                k_s_token,
                k_s_head,
                v_s_block,
                v_s_token,
                v_s_head,
                has_index,
                process_index,
                insert_kv,
                fp8_kv_per_token,
                fp8_kv_static,
                asm_layout,
                stream,
                q_fp8_ptr);
            }
        }
    });
}

void fused_qknorm_idxrqknorm(
    aiter_tensor_t& qkv,
    const aiter_tensor_t& q_norm_weight,
    const aiter_tensor_t& k_norm_weight,
    const aiter_tensor_t& cos_sin_cache,
    const aiter_tensor_t& positions,
    int64_t num_heads,
    int64_t num_kv_heads,
    int64_t rotary_dim,
    double eps,
    std::optional<aiter_tensor_t> index_q_norm_weight,
    std::optional<aiter_tensor_t> index_k_norm_weight,
    int64_t num_index_heads,
    std::optional<aiter_tensor_t> slot_mapping,
    std::optional<aiter_tensor_t> kv_cache_k,
    std::optional<aiter_tensor_t> kv_cache_v,
    std::optional<aiter_tensor_t> index_cache,
    int64_t block_size,
    std::optional<aiter_tensor_t> q_out,
    std::optional<aiter_tensor_t> index_q_out,
    std::optional<aiter_tensor_t> index_slot_mapping,
    const std::string& kv_cache_dtype,
    const std::string& index_cache_dtype,
    std::optional<aiter_tensor_t> k_scale,
    std::optional<aiter_tensor_t> v_scale,
    bool asm_layout,
    bool skip_index_branch,
    std::optional<aiter_tensor_t> index_scale)
{
    fused_qknorm_idxrqknorm_impl(qkv,
                                                q_norm_weight,
                                                k_norm_weight,
                                                cos_sin_cache,
                                                positions,
                                                num_heads,
                                                num_kv_heads,
                                                rotary_dim,
                                                eps,
                                                index_q_norm_weight,
                                                index_k_norm_weight,
                                                num_index_heads,
                                                slot_mapping,
                                                kv_cache_k,
                                                kv_cache_v,
                                                index_cache,
                                                block_size,
                                                q_out,
                                                index_q_out,
                                                index_slot_mapping,
                                                kv_cache_dtype,
                                                index_cache_dtype,
                                                k_scale,
                                                v_scale,
                                                asm_layout,
                                                skip_index_branch,
                                                index_scale);
}


// The NVFP4 insert (decode and prefill) for a caller that has already validated its operands (the
// Python front checks dtypes, shapes, strides, devices): raw device pointers and the stream, no
// aiter_tensor_t marshalling. One entry for every token count: the launcher picks the prefill
// variant from pfMinTokens() tokens and the generic (decode) kernel below that. The head set is the
// TP4 one (16 q / 1 kv / 1 index heads, rotary 64, block_size 128), bf16 qkv, e4m3 index_q_out.
// This entry itself only checks num_tokens and the device arch below: it does NOT re-validate
// dtypes, shapes, strides, alignment or devices, so a call that bypasses the Python front
// (_nvfp4_raw_front in aiter/ops/fused_qknorm_idxrqknorm.py) with unvalidated pointers is unsafe.
void fused_qknorm_nvfp4_raw(int64_t qkv,
                            int64_t q_out,
                            int64_t index_q_out,
                            int64_t q_norm_weight,
                            int64_t k_norm_weight,
                            int64_t index_q_norm_weight,
                            int64_t index_k_norm_weight,
                            int64_t cos_sin_cache,
                            int64_t positions,
                            int64_t slot_mapping,
                            int64_t index_slot_mapping,
                            int64_t kv_cache,
                            int64_t index_cache,
                            int64_t k_scale,
                            int64_t v_scale,
                            int64_t num_tokens,
                            int64_t kv_page_stride_bytes,
                            double eps,
                            int64_t stream)
{
    using namespace fused_qknorm_idxrqknorm_ops;
    using T  = hip_bfloat16;
    using Dt = vllm::Fp8KVCacheDataType;
    AITER_CHECK(num_tokens >= 1 && pfDeviceIsGfx950(), "nvfp4 insert: gfx950 and at least 1 token");
    auto* kv = reinterpret_cast<uint8_t*>(kv_cache);
    launchFusedQKNormIdxrQKNorm<T, uint8_t, uint8_t, Dt::kAuto, Dt::kAuto, true, true, true>(
        reinterpret_cast<T*>(qkv),
        reinterpret_cast<T*>(q_out),
        nullptr,
        reinterpret_cast<opus::fp8_t*>(index_q_out),
        reinterpret_cast<const T*>(q_norm_weight),
        reinterpret_cast<const T*>(k_norm_weight),
        reinterpret_cast<const T*>(index_q_norm_weight),
        reinterpret_cast<const T*>(index_k_norm_weight),
        reinterpret_cast<const T*>(cos_sin_cache),
        reinterpret_cast<const int64_t*>(positions),
        reinterpret_cast<const int64_t*>(slot_mapping),
        reinterpret_cast<const int64_t*>(index_slot_mapping),
        kv,
        kv, // K and V share the pages
        reinterpret_cast<uint8_t*>(index_cache),
        reinterpret_cast<float*>(k_scale),
        reinterpret_cast<float*>(v_scale),
        static_cast<float>(eps),
        kPfRot,
        static_cast<int>(num_tokens),
        kPfNQ,
        kPfNKV,
        kPfNIQ,
        128, // block_size
        0,   // x (asm_layout only)
        0,   // max_kv_tokens (page-128 fp8 scales only)
        kv_page_stride_bytes,
        0,
        0,
        kv_page_stride_bytes,
        0,
        0,
        true,  // has_index
        true,  // process_index
        true,  // insert_kv
        false, // per_token_kv_scale
        false, // static_kv_scale
        false, // asm_layout
        reinterpret_cast<hipStream_t>(stream),
        nullptr);
}

} // namespace aiter
