// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// HIP device kernels and launches for 32-row/shared-KV attention and BF16 paths.
// Public ctypes entrypoints and tensor validation are in fused_norm_rope_attn_rope_cast.cu.
#include "attention_32rows.cuh"
#include "dispatch.hpp"
#include "q_norm.cuh"
#include <cmath>
#include <hip/hip_runtime.h>

using B8 = opus::vector_t<B, 8>;
using F4 = opus::vector_t<float, 4>;

__device__ __forceinline__ float f32(B x)
{
    return __uint_as_float(uint32_t(__builtin_bit_cast(uint16_t, x)) << 16);
}
__device__ __forceinline__ float packed_row_max(float x)
{
    auto a = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
    x      = fmaxf(__uint_as_float(a[0]), __uint_as_float(a[1]));
    auto b = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
    return fmaxf(__uint_as_float(b[0]), __uint_as_float(b[1]));
}

// H64 bounds FP8 decode live ranges and shares CSR validity in LDS.
// H128 uses eight waves so all heads share one decoded KV tile.
// Both keep head-major Q and the original output layout.
template <bool RotateQ, int KvLayout>
__global__ __launch_bounds__(256, 2) void fused_norm_rope_attn_rope_cast_kernel_64(
    FusedNormRopeAttnRopeCastArgs a)
{
#if defined(__gfx950__)
    using T = FusedMla32RowsTraits<16, 32, 512, 4>;
    using namespace fused_mla_32rows;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, group = lane / 16;
    const int hl = wave * 16 + lane % 16, h = blockIdx.y * 64 + hl, t = blockIdx.x;
    const int hload   = min(h, a.heads - 1);
    const float q_inv = fused_q_norm::inv_rms<4, 16>(
        a.q + (int64_t(t) * a.heads + hload) * 512, group, a.q_norm, a.norm_eps);
    __shared__ __align__(16) B kv_tile[2 * T::smem_kv_tile_elems];
    const int64_t pos = a.positions64 ? static_cast<const int64_t*>(a.positions)[t]
                                      : static_cast<const int*>(a.positions)[t];
    const B* cs       = a.cos + pos * 32;
    const B* sn       = a.sin + pos * 32;
    opus::vector_t<B, 128> q;
    opus::vector_t<float, 8> o[16];
    opus::static_for<16>([&](auto chunk) {
        opus::clear(o[int(chunk)]);
        int d = int(chunk) * 32 + group * 8;
        B8 x  = *reinterpret_cast<const B8*>(a.q + (int64_t(t) * a.heads + hload) * 512 + d);
        if(a.q_norm)
            fused_q_norm::apply(x, q_inv);
        if constexpr(RotateQ && int(chunk) >= 14)
        {
            opus::static_for<4>([&](auto pair) {
                int i = int(pair) * 2, ri = (d + i - 448) / 2;
                float x0 = f32(x[i]), x1 = f32(x[i + 1]), c = f32(cs[ri]), s = f32(sn[ri]);
                x[i]     = static_cast<B>(fmaf(x0, c, -x1 * s));
                x[i + 1] = static_cast<B>(fmaf(x0, s, x1 * c));
            });
        }
        opus::set_slice(q, x, opus::number<int(chunk) * 8>{}, opus::number<int(chunk) * 8 + 8>{});
    });
    constexpr float log2e = 1.4426950408889634f;
    float m = -__FLT_MAX__, actual_max = -INFINITY, l = 0;
    int begin = max(0, min(a.prefix_capacity, a.prefix_indptr[t]));
    int end   = max(begin, min(a.prefix_capacity, a.prefix_indptr[t + 1]));
    if(end > begin)
    {
        PackedCacheSource64<(KvLayout != fused_kv_layout::contiguous_bf16_rows), KvLayout> src{
            a.pool, a.prefix_at(begin), end - begin, a.cache.num_rows, a.cache};
        packed_prefill_accum64<T>(src,
                                  end - begin,
                                  (end - begin + 31) / 32,
                                  reinterpret_cast<char*>(kv_tile),
                                  q,
                                  o,
                                  actual_max,
                                  m,
                                  l,
                                  a.softmax_scale * log2e);
    }
    __syncthreads();
    if(a.extend_indptr)
    {
        begin = max(0, min(a.extend_capacity, a.extend_indptr[t]));
        end   = max(begin, min(a.extend_capacity, a.extend_indptr[t + 1]));
        if(end > begin)
        {
            PackedCacheSource64<false> src{
                a.extend_kv, a.extend + begin, end - begin, a.extend_rows};
            packed_prefill_accum64<T>(src,
                                      end - begin,
                                      (end - begin + 31) / 32,
                                      reinterpret_cast<char*>(kv_tile),
                                      q,
                                      o,
                                      actual_max,
                                      m,
                                      l,
                                      a.softmax_scale * log2e);
        }
    }
    __syncthreads();
    auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
    if(h < a.heads)
    {
        const float sink    = a.sink ? a.sink[h] * log2e : -INFINITY;
        const float final_m = fmaxf(m, sink);
        const float rescale = __builtin_amdgcn_exp2f(m - final_m);
        const float denom   = l * rescale + __builtin_amdgcn_exp2f(sink - final_m);
        const float inv     = denom > 0 ? rescale / denom : 0;
        if(group == 0)
        {
            if(a.lse)
                a.lse[int64_t(t) * a.heads + h] = l > 0 ? m / log2e + logf(l) : INFINITY;
            if(a.max_logits)
                a.max_logits[int64_t(t) * a.heads + h] = actual_max / log2e;
        }
        opus::static_for<16>([&](auto chunk) {
            F4 x[2] = {opus::slice(o[int(chunk)], opus::number<0>{}, opus::number<4>{}),
                       opus::slice(o[int(chunk)], opus::number<4>{}, opus::number<8>{})};
            // ATOM's attention returns BF16 before inverse_rope_group_quant.
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) {
                    x[int(n)][int(i)] = f32(static_cast<B>(x[int(n)][int(i)] * inv));
                });
                if constexpr(int(chunk) >= 14)
                {
                    opus::static_for<2>([&](auto pair) {
                        int i   = int(pair) * 2,
                            ri  = (int(chunk) * 32 + int(n) * 16 + group * 4 + i - 448) / 2;
                        float c = f32(cs[ri]), s = f32(sn[ri]), x0 = x[int(n)][i],
                              x1         = x[int(n)][i + 1];
                        x[int(n)][i]     = x0 * c + x1 * s;
                        x[int(n)][i + 1] = x1 * c - x0 * s;
                    });
                }
            });
            float amax = 0;
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) { amax = fmaxf(amax, fabsf(x[int(n)][int(i)])); });
            });
            amax          = fmaxf(packed_row_max(amax), 1e-8f);
            unsigned bits = __float_as_uint(amax / 448.0f);
            int exponent  = int((bits - 1) >> 23) + 1 - 127;
            float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
            if(group == 0)
                a.scales[(int64_t(t) * a.heads + h) * 16 + int(chunk)] = exponent + 127;
            opus::static_for<2>([&](auto n) {
                int d      = int(chunk) * 32 + int(n) * 16 + group * 4;
                auto quant = opus::cast<opus::fp8_t>(x[int(n)] * mul);
                *reinterpret_cast<uint32_t*>(staging + hl * 528 + d) =
                    __builtin_bit_cast(uint32_t, quant);
                if(a.debug_out)
                    *reinterpret_cast<F4*>(a.debug_out + (int64_t(t) * a.heads + h) * 512 + d) =
                        x[int(n)];
            });
        });
    }
    __syncthreads();
    using U4 = opus::vector_t<uint32_t, 4>;
    for(int i = tid; i < min(64, a.heads - int(blockIdx.y) * 64) * 32; i += 256)
        *reinterpret_cast<U4*>(a.out + (int64_t(t) * a.heads + blockIdx.y * 64) * 512 + i * 16) =
            *reinterpret_cast<const U4*>(staging + (i / 32) * 528 + (i % 32) * 16);
#endif
}

template <bool RotateQ, bool LateLoad, int KvLayout>
__global__ __launch_bounds__(512, 1) void fused_norm_rope_attn_rope_cast_kernel_128(
    FusedNormRopeAttnRopeCastArgs a)
{
#if defined(__gfx950__)
    using T = FusedMla32RowsTraits<16, 32, 512, 8>;
    using namespace fused_mla_32rows;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, group = lane / 16;
    const int hl = wave * 16 + lane % 16, h = blockIdx.y * 128 + hl, t = blockIdx.x;
    const int hload   = min(h, a.heads - 1);
    const float q_inv = fused_q_norm::inv_rms<4, 16>(
        a.q + (int64_t(t) * a.heads + hload) * 512, group, a.q_norm, a.norm_eps);
    __shared__ __align__(16) B kv_tile[2 * T::smem_kv_tile_elems];
    const int64_t pos = a.positions64 ? static_cast<const int64_t*>(a.positions)[t]
                                      : static_cast<const int*>(a.positions)[t];
    const B* cs       = a.cos + pos * 32;
    const B* sn       = a.sin + pos * 32;
    opus::vector_t<B, 128> q;
    opus::vector_t<float, 8> o[16];
    opus::static_for<16>([&](auto chunk) {
        opus::clear(o[int(chunk)]);
        int d = int(chunk) * 32 + group * 8;
        B8 x  = *reinterpret_cast<const B8*>(a.q + (int64_t(t) * a.heads + hload) * 512 + d);
        if(a.q_norm)
            fused_q_norm::apply(x, q_inv);
        if constexpr(RotateQ && int(chunk) >= 14)
        {
            opus::static_for<4>([&](auto pair) {
                int i = int(pair) * 2, ri = (d + i - 448) / 2;
                float x0 = f32(x[i]), x1 = f32(x[i + 1]), c = f32(cs[ri]), s = f32(sn[ri]);
                x[i]     = static_cast<B>(fmaf(x0, c, -x1 * s));
                x[i + 1] = static_cast<B>(fmaf(x0, s, x1 * c));
            });
        }
        opus::set_slice(q, x, opus::number<int(chunk) * 8>{}, opus::number<int(chunk) * 8 + 8>{});
    });
    constexpr float log2e = 1.4426950408889634f;
    float m = -__FLT_MAX__, actual_max = -INFINITY, l = 0;
    int begin = max(0, min(a.prefix_capacity, a.prefix_indptr[t]));
    int end   = max(begin, min(a.prefix_capacity, a.prefix_indptr[t + 1]));
    if(end > begin)
    {
        PackedCacheSource128<(KvLayout != fused_kv_layout::contiguous_bf16_rows),
                             LateLoad,
                             KvLayout>
            src{a.pool, a.prefix_at(begin), end - begin, a.cache.num_rows, a.cache};
        packed_prefill_accum128<T, LateLoad>(src,
                                             end - begin,
                                             (end - begin + 31) / 32,
                                             reinterpret_cast<char*>(kv_tile),
                                             q,
                                             o,
                                             actual_max,
                                             m,
                                             l,
                                             a.softmax_scale * log2e);
    }
    __syncthreads();
    if(a.extend_indptr)
    {
        begin = max(0, min(a.extend_capacity, a.extend_indptr[t]));
        end   = max(begin, min(a.extend_capacity, a.extend_indptr[t + 1]));
        if(end > begin)
        {
            PackedCacheSource128<false, LateLoad> src{
                a.extend_kv, a.extend + begin, end - begin, a.extend_rows};
            packed_prefill_accum128<T, LateLoad>(src,
                                                 end - begin,
                                                 (end - begin + 31) / 32,
                                                 reinterpret_cast<char*>(kv_tile),
                                                 q,
                                                 o,
                                                 actual_max,
                                                 m,
                                                 l,
                                                 a.softmax_scale * log2e);
        }
    }
    __syncthreads();
    auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
    if(h < a.heads)
    {
        const float sink    = a.sink ? a.sink[h] * log2e : -INFINITY;
        const float final_m = fmaxf(m, sink);
        const float rescale = __builtin_amdgcn_exp2f(m - final_m);
        const float denom   = l * rescale + __builtin_amdgcn_exp2f(sink - final_m);
        const float inv     = denom > 0 ? rescale / denom : 0;
        if(group == 0)
        {
            if(a.lse)
                a.lse[int64_t(t) * a.heads + h] = l > 0 ? m / log2e + logf(l) : INFINITY;
            if(a.max_logits)
                a.max_logits[int64_t(t) * a.heads + h] = actual_max / log2e;
        }
        opus::static_for<16>([&](auto chunk) {
            F4 x[2] = {opus::slice(o[int(chunk)], opus::number<0>{}, opus::number<4>{}),
                       opus::slice(o[int(chunk)], opus::number<4>{}, opus::number<8>{})};
            // ATOM's attention returns BF16 before inverse_rope_group_quant.
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) {
                    x[int(n)][int(i)] = f32(static_cast<B>(x[int(n)][int(i)] * inv));
                });
                if constexpr(int(chunk) >= 14)
                {
                    opus::static_for<2>([&](auto pair) {
                        int i   = int(pair) * 2,
                            ri  = (int(chunk) * 32 + int(n) * 16 + group * 4 + i - 448) / 2;
                        float c = f32(cs[ri]), s = f32(sn[ri]), x0 = x[int(n)][i],
                              x1         = x[int(n)][i + 1];
                        x[int(n)][i]     = x0 * c + x1 * s;
                        x[int(n)][i + 1] = x1 * c - x0 * s;
                    });
                }
            });
            float amax = 0;
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) { amax = fmaxf(amax, fabsf(x[int(n)][int(i)])); });
            });
            amax          = fmaxf(packed_row_max(amax), 1e-8f);
            unsigned bits = __float_as_uint(amax / 448.0f);
            int exponent  = int((bits - 1) >> 23) + 1 - 127;
            float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
            if(group == 0)
                a.scales[(int64_t(t) * a.heads + h) * 16 + int(chunk)] = exponent + 127;
            opus::static_for<2>([&](auto n) {
                int d      = int(chunk) * 32 + int(n) * 16 + group * 4;
                auto quant = opus::cast<opus::fp8_t>(x[int(n)] * mul);
                *reinterpret_cast<uint32_t*>(staging + hl * 528 + d) =
                    __builtin_bit_cast(uint32_t, quant);
                if(a.debug_out)
                    *reinterpret_cast<F4*>(a.debug_out + (int64_t(t) * a.heads + h) * 512 + d) =
                        x[int(n)];
            });
        });
    }
    __syncthreads();
    using U4 = opus::vector_t<uint32_t, 4>;
    for(int i = tid; i < min(128, a.heads - int(blockIdx.y) * 128) * 32; i += 512)
        *reinterpret_cast<U4*>(a.out + (int64_t(t) * a.heads + blockIdx.y * 128) * 512 + i * 16) =
            *reinterpret_cast<const U4*>(staging + (i / 32) * 528 + (i % 32) * 16);
#endif
}

// Small-head kernels reuse a common KV panel and compute disjoint PV
// dimensions. QK repeats for each output partition, as it did for padded heads.
// No weight/channel permutation or extra launch is required.
template <bool RotateQ, int Parts, int KvLayout>
__global__ __launch_bounds__(256, 2) void fused_norm_rope_attn_rope_cast_kernel_small(
    FusedNormRopeAttnRopeCastArgs a)
{
#if defined(__gfx950__)
    using T = FusedMla32RowsTraits<16, 32, 512, 4>;
    using namespace fused_mla_32rows;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, group = lane / 16;
    constexpr int BH = 64 / Parts, OSlices = 16 / Parts;
    const int part = wave % Parts;
    const int hl = (wave / Parts) * 16 + lane % 16, h = blockIdx.y * BH + hl, t = blockIdx.x;
    const int hload   = min(h, a.heads - 1);
    const float q_inv = fused_q_norm::inv_rms<4, 16>(
        a.q + (int64_t(t) * a.heads + hload) * 512, group, a.q_norm, a.norm_eps);
    __shared__ __align__(16) B kv_tile[2 * T::smem_kv_tile_elems];
    const int64_t pos = a.positions64 ? static_cast<const int64_t*>(a.positions)[t]
                                      : static_cast<const int*>(a.positions)[t];
    const B* cs       = a.cos + pos * 32;
    const B* sn       = a.sin + pos * 32;
    opus::vector_t<B, 128> q;
    opus::vector_t<float, 8> o[OSlices];
    opus::static_for<OSlices>([&](auto i) { opus::clear(o[int(i)]); });
    opus::static_for<16>([&](auto chunk) {
        int d = int(chunk) * 32 + group * 8;
        B8 x  = *reinterpret_cast<const B8*>(a.q + (int64_t(t) * a.heads + hload) * 512 + d);
        if(a.q_norm)
            fused_q_norm::apply(x, q_inv);
        if constexpr(RotateQ && int(chunk) >= 14)
        {
            opus::static_for<4>([&](auto pair) {
                int i = int(pair) * 2, ri = (d + i - 448) / 2;
                float x0 = f32(x[i]), x1 = f32(x[i + 1]), c = f32(cs[ri]), s = f32(sn[ri]);
                x[i]     = static_cast<B>(fmaf(x0, c, -x1 * s));
                x[i + 1] = static_cast<B>(fmaf(x0, s, x1 * c));
            });
        }
        opus::set_slice(q, x, opus::number<int(chunk) * 8>{}, opus::number<int(chunk) * 8 + 8>{});
    });
    constexpr float log2e = 1.4426950408889634f;
    float m = -__FLT_MAX__, actual_max = -INFINITY, l = 0;
    int begin = max(0, min(a.prefix_capacity, a.prefix_indptr[t]));
    int end   = max(begin, min(a.prefix_capacity, a.prefix_indptr[t + 1]));
    if(end > begin)
    {
        PackedCacheSourceSmall<(KvLayout != fused_kv_layout::contiguous_bf16_rows), KvLayout> src{
            a.pool, a.prefix_at(begin), end - begin, a.cache.num_rows, a.cache};
        packed_prefill_accum_small<T, Parts>(src,
                                             end - begin,
                                             (end - begin + 31) / 32,
                                             reinterpret_cast<char*>(kv_tile),
                                             q,
                                             o,
                                             actual_max,
                                             m,
                                             l,
                                             a.softmax_scale * log2e);
    }
    __syncthreads();
    if(a.extend_indptr)
    {
        begin = max(0, min(a.extend_capacity, a.extend_indptr[t]));
        end   = max(begin, min(a.extend_capacity, a.extend_indptr[t + 1]));
        if(end > begin)
        {
            PackedCacheSourceSmall<false> src{
                a.extend_kv, a.extend + begin, end - begin, a.extend_rows};
            packed_prefill_accum_small<T, Parts>(src,
                                                 end - begin,
                                                 (end - begin + 31) / 32,
                                                 reinterpret_cast<char*>(kv_tile),
                                                 q,
                                                 o,
                                                 actual_max,
                                                 m,
                                                 l,
                                                 a.softmax_scale * log2e);
        }
    }
    __syncthreads();
    auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
    if(h < a.heads)
    {
        const float sink    = a.sink ? a.sink[h] * log2e : -INFINITY;
        const float final_m = fmaxf(m, sink);
        const float rescale = __builtin_amdgcn_exp2f(m - final_m);
        const float denom   = l * rescale + __builtin_amdgcn_exp2f(sink - final_m);
        const float inv     = denom > 0 ? rescale / denom : 0;
        if(group == 0 && part == 0)
        {
            if(a.lse)
                a.lse[int64_t(t) * a.heads + h] = l > 0 ? m / log2e + logf(l) : INFINITY;
            if(a.max_logits)
                a.max_logits[int64_t(t) * a.heads + h] = actual_max / log2e;
        }
        opus::static_for<OSlices>([&](auto local_chunk) {
            const int chunk = int(local_chunk) + part * OSlices;
            F4 x[2] = {opus::slice(o[int(local_chunk)], opus::number<0>{}, opus::number<4>{}),
                       opus::slice(o[int(local_chunk)], opus::number<4>{}, opus::number<8>{})};
            // ATOM's attention returns BF16 before inverse_rope_group_quant.
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) {
                    x[int(n)][int(i)] = f32(static_cast<B>(x[int(n)][int(i)] * inv));
                });
                if(chunk >= 14)
                {
                    opus::static_for<2>([&](auto pair) {
                        int i   = int(pair) * 2,
                            ri  = (int(chunk) * 32 + int(n) * 16 + group * 4 + i - 448) / 2;
                        float c = f32(cs[ri]), s = f32(sn[ri]), x0 = x[int(n)][i],
                              x1         = x[int(n)][i + 1];
                        x[int(n)][i]     = x0 * c + x1 * s;
                        x[int(n)][i + 1] = x1 * c - x0 * s;
                    });
                }
            });
            float amax = 0;
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) { amax = fmaxf(amax, fabsf(x[int(n)][int(i)])); });
            });
            amax          = fmaxf(packed_row_max(amax), 1e-8f);
            unsigned bits = __float_as_uint(amax / 448.0f);
            int exponent  = int((bits - 1) >> 23) + 1 - 127;
            float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
            if(group == 0)
                a.scales[(int64_t(t) * a.heads + h) * 16 + int(chunk)] = exponent + 127;
            opus::static_for<2>([&](auto n) {
                int d      = int(chunk) * 32 + int(n) * 16 + group * 4;
                auto quant = opus::cast<opus::fp8_t>(x[int(n)] * mul);
                *reinterpret_cast<uint32_t*>(staging + hl * 528 + d) =
                    __builtin_bit_cast(uint32_t, quant);
                if(a.debug_out)
                    *reinterpret_cast<F4*>(a.debug_out + (int64_t(t) * a.heads + h) * 512 + d) =
                        x[int(n)];
            });
        });
    }
    __syncthreads();
    using U4 = opus::vector_t<uint32_t, 4>;
    for(int i = tid; i < min(BH, a.heads - int(blockIdx.y) * BH) * 32; i += 256)
        *reinterpret_cast<U4*>(a.out + (int64_t(t) * a.heads + blockIdx.y * BH) * 512 + i * 16) =
            *reinterpret_cast<const U4*>(staging + (i / 32) * 528 + (i % 32) * 16);
#endif
}

template <bool RotateQ, int KvLayout>
__global__ __launch_bounds__(256, 2) void fused_norm_rope_attn_rope_cast_decode_64(
    FusedNormRopeAttnRopeCastArgs a)
{
#if defined(__gfx950__)
    using T = FusedMla32RowsTraits<16, 32, 512, 4>;
    using namespace fused_mla_32rows;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, group = lane / 16;
    const int hl = wave * 16 + lane % 16, h = blockIdx.y * 64 + hl, t = blockIdx.x;
    const int hload   = min(h, a.heads - 1);
    const float q_inv = fused_q_norm::inv_rms<4, 16>(
        a.q + (int64_t(t) * a.heads + hload) * 512, group, a.q_norm, a.norm_eps);
    __shared__ __align__(16) B kv_tile[2 * T::smem_kv_tile_elems];
    const int64_t pos = a.positions64 ? static_cast<const int64_t*>(a.positions)[t]
                                      : static_cast<const int*>(a.positions)[t];
    const B* cs       = a.cos + pos * 32;
    const B* sn       = a.sin + pos * 32;
    opus::vector_t<B, 128> q;
    opus::vector_t<float, 8> o[16];
    opus::static_for<16>([&](auto chunk) {
        opus::clear(o[int(chunk)]);
        int d = int(chunk) * 32 + group * 8;
        B8 x  = *reinterpret_cast<const B8*>(a.q + (int64_t(t) * a.heads + hload) * 512 + d);
        if(a.q_norm)
            fused_q_norm::apply(x, q_inv);
        if constexpr(RotateQ && int(chunk) >= 14)
        {
            opus::static_for<4>([&](auto pair) {
                int i = int(pair) * 2, ri = (d + i - 448) / 2;
                float x0 = f32(x[i]), x1 = f32(x[i + 1]), c = f32(cs[ri]), s = f32(sn[ri]);
                x[i]     = static_cast<B>(fmaf(x0, c, -x1 * s));
                x[i + 1] = static_cast<B>(fmaf(x0, s, x1 * c));
            });
        }
        opus::set_slice(q, x, opus::number<int(chunk) * 8>{}, opus::number<int(chunk) * 8 + 8>{});
    });
    constexpr float log2e = 1.4426950408889634f;
    float m = -__FLT_MAX__, actual_max = -INFINITY, l = 0;
    int begin = max(0, min(a.prefix_capacity, a.prefix_indptr[t]));
    int end   = max(begin, min(a.prefix_capacity, a.prefix_indptr[t + 1]));
    if(end > begin)
    {
        PackedDecodeSource64<(KvLayout != fused_kv_layout::contiguous_bf16_rows), KvLayout> src{
            a.pool, a.prefix_at(begin), end - begin, a.cache.num_rows, a.cache};
        packed_decode_accum64<T>(src,
                                 end - begin,
                                 (end - begin + 31) / 32,
                                 reinterpret_cast<char*>(kv_tile),
                                 q,
                                 o,
                                 actual_max,
                                 m,
                                 l,
                                 a.softmax_scale * log2e);
    }
    __syncthreads();
    if(a.extend_indptr)
    {
        begin = max(0, min(a.extend_capacity, a.extend_indptr[t]));
        end   = max(begin, min(a.extend_capacity, a.extend_indptr[t + 1]));
        if(end > begin)
        {
            PackedDecodeSource64<false> src{
                a.extend_kv, a.extend + begin, end - begin, a.extend_rows};
            packed_decode_accum64<T>(src,
                                     end - begin,
                                     (end - begin + 31) / 32,
                                     reinterpret_cast<char*>(kv_tile),
                                     q,
                                     o,
                                     actual_max,
                                     m,
                                     l,
                                     a.softmax_scale * log2e);
        }
    }
    __syncthreads();
    auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
    if(h < a.heads)
    {
        const float sink    = a.sink ? a.sink[h] * log2e : -INFINITY;
        const float final_m = fmaxf(m, sink);
        const float rescale = __builtin_amdgcn_exp2f(m - final_m);
        const float denom   = l * rescale + __builtin_amdgcn_exp2f(sink - final_m);
        const float inv     = denom > 0 ? rescale / denom : 0;
        if(group == 0)
        {
            if(a.lse)
                a.lse[int64_t(t) * a.heads + h] = l > 0 ? m / log2e + logf(l) : INFINITY;
            if(a.max_logits)
                a.max_logits[int64_t(t) * a.heads + h] = actual_max / log2e;
        }
        opus::static_for<16>([&](auto chunk) {
            F4 x[2] = {opus::slice(o[int(chunk)], opus::number<0>{}, opus::number<4>{}),
                       opus::slice(o[int(chunk)], opus::number<4>{}, opus::number<8>{})};
            // ATOM's attention returns BF16 before inverse_rope_group_quant.
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) {
                    x[int(n)][int(i)] = f32(static_cast<B>(x[int(n)][int(i)] * inv));
                });
                if constexpr(int(chunk) >= 14)
                {
                    opus::static_for<2>([&](auto pair) {
                        int i   = int(pair) * 2,
                            ri  = (int(chunk) * 32 + int(n) * 16 + group * 4 + i - 448) / 2;
                        float c = f32(cs[ri]), s = f32(sn[ri]), x0 = x[int(n)][i],
                              x1         = x[int(n)][i + 1];
                        x[int(n)][i]     = x0 * c + x1 * s;
                        x[int(n)][i + 1] = x1 * c - x0 * s;
                    });
                }
            });
            float amax = 0;
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) { amax = fmaxf(amax, fabsf(x[int(n)][int(i)])); });
            });
            amax          = fmaxf(packed_row_max(amax), 1e-8f);
            unsigned bits = __float_as_uint(amax / 448.0f);
            int exponent  = int((bits - 1) >> 23) + 1 - 127;
            float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
            if(group == 0)
                a.scales[(int64_t(t) * a.heads + h) * 16 + int(chunk)] = exponent + 127;
            opus::static_for<2>([&](auto n) {
                int d      = int(chunk) * 32 + int(n) * 16 + group * 4;
                auto quant = opus::cast<opus::fp8_t>(x[int(n)] * mul);
                *reinterpret_cast<uint32_t*>(staging + hl * 528 + d) =
                    __builtin_bit_cast(uint32_t, quant);
                if(a.debug_out)
                    *reinterpret_cast<F4*>(a.debug_out + (int64_t(t) * a.heads + h) * 512 + d) =
                        x[int(n)];
            });
        });
    }
    __syncthreads();
    using U4 = opus::vector_t<uint32_t, 4>;
    for(int i = tid; i < min(64, a.heads - int(blockIdx.y) * 64) * 32; i += 256)
        *reinterpret_cast<U4*>(a.out + (int64_t(t) * a.heads + blockIdx.y * 64) * 512 + i * 16) =
            *reinterpret_cast<const U4*>(staging + (i / 32) * 528 + (i % 32) * 16);
#endif
}

// A T=768 block selects one of 128 groups of six queries. Rank groups by
// their CSR row counts in 128-row buckets. Preserve group order within ties.
__device__ __forceinline__ int h64_order_768(const FusedNormRopeAttnRopeCastArgs& a, int token)
{
    constexpr int groups = 128;
    constexpr int width  = 6;
    constexpr int tokens = groups * width;
    const int prefix_end = a.prefix_indptr[tokens];
    const int window_end = a.extend_indptr[tokens];
    // Full-length and short batches use the existing CTA order.
    if((prefix_end == a.prefix_capacity && window_end == a.extend_capacity) ||
       int64_t(prefix_end) + window_end <= tokens * 128)
        return token;

    const int lane = threadIdx.x % 64;
    auto weight    = [&](int group) {
        const int begin = group * width;
        const int end   = begin + width;
        const int p0    = max(0, min(a.prefix_capacity, a.prefix_indptr[begin]));
        const int p1    = max(0, min(a.prefix_capacity, a.prefix_indptr[end]));
        const int w0    = max(0, min(a.extend_capacity, a.extend_indptr[begin]));
        const int w1    = max(0, min(a.extend_capacity, a.extend_indptr[end]));
        return min(31, (max(0, p1 - p0) + max(0, w1 - w0)) / 128);
    };
    const int low_weight  = weight(lane);
    const int high_weight = weight(lane + 64);
    const int rank        = token / width;

    // Find the largest bucket with at least rank+1 groups at or above it.
    int bucket = 0;
#pragma unroll
    for(int bit = 16; bit > 0; bit /= 2)
    {
        const int probe = bucket + bit;
        const int at_or_above =
            __popcll(__ballot(low_weight >= probe)) + __popcll(__ballot(high_weight >= probe));
        if(at_or_above > rank)
            bucket = probe;
    }
    const int above =
        __popcll(__ballot(low_weight > bucket)) + __popcll(__ballot(high_weight > bucket));
    const auto low        = __ballot(low_weight == bucket);
    const auto high       = __ballot(high_weight == bucket);
    const int ordinal     = rank - above;
    const int low_count   = __popcll(low);
    const bool upper      = ordinal >= low_count;
    const auto candidates = upper ? high : low;
    const int local_rank  = ordinal - (upper ? low_count : 0);
    const int preceding   = __popcll(candidates & ((1ull << lane) - 1));
    const auto chosen     = __ballot(((candidates >> lane) & 1) && preceding == local_rank);
    return ((upper ? 64 : 0) + __ffsll(chosen) - 1) * width + token % width;
}

// Transpose eight six-query requests at a time. Preserve the order of
// the final incomplete group and any queries outside the given range.
__device__ __forceinline__ int interleave_query_48(int index, int count)
{
    const int first = index / 48 * 48;
    return first + 48 <= count ? first + (index % 8) * 6 + index % 48 / 8 : index;
}

template <class Value, int Count, int Align>
__device__ __forceinline__ Value* persistent_job_lds()
{
    __shared__ __attribute__((aligned(Align))) Value data[Count];
    return data;
}
using fused_mla_32rows::VPrefetch;

template <bool RotateQ,
          int KvLayout,
          bool H64Schedule     = false,
          bool QNorm           = false,
          bool TwoSources      = false,
          int HeadTile         = 64,
          bool SeparateH64Rows = false,
          bool WidePositions   = false,
          bool OrderGroups     = false,
          bool SplitTail       = false,
          int TailBulk         = 256,
          int TailSplits       = 4,
          bool Scheduled       = false,
          bool RangePlan       = false,
          bool MultiTail       = false,
          VPrefetch PrefetchV  = VPrefetch::Off,
          bool SelectKScale    = false>
__device__ __forceinline__ void
fp8_qk_decode_64_step(FusedNormRopeAttnRopeCastArgs a, int4 item, int4 range = {})
{
#if defined(__gfx950__)
    if constexpr(SeparateH64Rows)
    {
        static_assert(RotateQ && H64Schedule && !QNorm && TwoSources && HeadTile == 64 &&
                      KvLayout == fused_kv_layout::strided_fp8_rows);
        a.heads                 = 64;
        a.positions64           = WidePositions;
        a.cache.data_row_stride = a.extend_cache.data_row_stride = 512;
        a.cache.scale_row_stride = a.extend_cache.scale_row_stride = 16;
        a.lse                                                      = nullptr;
        a.max_logits                                               = nullptr;
        a.debug_out                                                = nullptr;
        __builtin_assume(a.sink != nullptr);
        __builtin_assume(a.prefix != nullptr);
        __builtin_assume(a.extend != nullptr);
        __builtin_assume(a.extend_indptr != nullptr);
    }
    using T = FusedMla32RowsTraits<16, 32, 512, 4>;
    using namespace fused_mla_32rows;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, group = lane / 16;
    const int hl = wave * 16 + lane % 16, h = blockIdx.y * HeadTile + hl;
    static_assert(!SplitTail || (SeparateH64Rows && !OrderGroups));
    static_assert(TailBulk == 0 || TailBulk == 256 || TailBulk == 512);
    constexpr int bulk = TailBulk, parts = TailSplits;
    const bool tail = Scheduled ? item.y >= 0 : SplitTail && blockIdx.x >= bulk;
    const int task  = int(blockIdx.x) - bulk;
    const int part  = Scheduled ? item.y & 255 : tail ? task % parts : 0;
    int t           = Scheduled ? item.x : tail ? bulk + task / parts : int(blockIdx.x);
    if constexpr(SeparateH64Rows && !Scheduled)
    {
        // Preserve interleaving for live tails. When the last round is all
        // padding, do not transpose full queries into that round. The decision
        // is uniform across every group that could cross the boundary.
        int limit = SplitTail ? bulk : a.tokens;
        if constexpr(!SplitTail && !OrderGroups)
        {
            constexpr int workers = h64_staged_workers;
            if(a.tokens > workers && a.prefix_indptr[workers] == a.prefix_indptr[a.tokens] &&
               a.extend_indptr[workers] == a.extend_indptr[a.tokens])
                limit = workers;
        }
        t = interleave_query_48(t, limit);
    }
    if constexpr(OrderGroups)
        t = h64_order_768(a, t);
    const int hload = min(h, a.heads - 1);
    static_assert(!QNorm || RotateQ);
    float q_inv = 1.0f;
    if constexpr(QNorm)
        q_inv = fused_q_norm::inv_rms<4, 16>(
            a.q + (int64_t(t) * a.heads + hload) * 512, group, true, a.norm_eps);
    static_assert(HeadTile == 64 || HeadTile == 128);
    // Paired waves share V across head groups.
    constexpr int PVReuse       = HeadTile == 128 ? 2 : 1;
    constexpr int RawPitch      = PVReuse > 1 ? 544 : 528;
    constexpr int PVSlices      = 16 / PVReuse;
    constexpr int STAGING_ELEMS = HeadTile * 528 / sizeof(B);
    constexpr int LDS_ELEMS =
        T::smem_kv_tile_elems > STAGING_ELEMS ? T::smem_kv_tile_elems : STAGING_ELEMS;
    static_assert(PVReuse == 1 || LDS_ELEMS >= T::smem_kv_tile_elems + 8 * 64 * 8 + 128 * 2);
    // Mutually exclusive whole-query and split calls use the same LDS allocation.
    auto* kv_tile = [&]() {
        if constexpr(Scheduled)
            return persistent_job_lds<B, LDS_ELEMS, 16>();
        else
        {
            __shared__ __align__(16) B local[LDS_ELEMS];
            return &local[0];
        }
    }();
    const int64_t pos = a.positions64 ? static_cast<const int64_t*>(a.positions)[t]
                                      : static_cast<const int*>(a.positions)[t];
    const B* cs       = a.cos + pos * 32;
    const B* sn       = a.sin + pos * 32;
    constexpr int slot_bytes = SeparateH64Rows ? H64DirectKLayout::slot_bytes : 32 * RawPitch + 128;
    auto* raw_k              = [&]() {
        if constexpr(Scheduled)
            return persistent_job_lds<uint8_t, 2 * slot_bytes, 32>();
        else
        {
            __shared__ __align__(32) uint8_t local[2 * slot_bytes];
            return &local[0];
        }
    }();
    opus::vector_t<opus::fp8_t, 32> q[4];
    int q_scales[4];
    opus::vector_t<float, 8> o[16];
    opus::static_for<16>([&](auto chunk) { opus::clear(o[int(chunk)]); });
    constexpr int Ahead = PrefetchV == VPrefetch::BeforeLastQK ? 12 : 0;
    auto q_offset = [&](int step, int part) {
        return step * 128 + (group / 2) * 32 + (group % 2) * 16 + part * 64;
    };
    auto read_q = [&](int i) {
        const int d = q_offset(i / 4, (i / 2) % 2) + (i % 2) * 8;
        return *reinterpret_cast<const B8*>(a.q + (int64_t(t) * a.heads + hload) * 512 + d);
    };
    B8 loaded[Ahead > 0 ? Ahead : 1];
    if constexpr(Ahead > 0)
    {
        opus::static_for<Ahead>([&](auto i) {
            loaded[int(i)] = read_q(int(i));
        });
        __builtin_amdgcn_sched_barrier(0);
    }
    // Each lane reads the two 16-byte pieces consumed by scaled MFMA.
    // Only two scalar group maxima and one scale code cross lanes per step.
    opus::static_for<4>([&](auto step) {
        {
            int codes[2];
            opus::static_for<2>([&](auto part) {
                const int d =
                    q_offset(int(step), int(part));
                opus::vector_t<float, 16> values;
                opus::static_for<2>([&](auto sub) {
                    constexpr int index = int(step) * 4 + int(part) * 2 + int(sub);
                    B8 x;
                    if constexpr(index < Ahead)
                        x = loaded[index];
                    else
                        x = read_q(index);
                    if constexpr(QNorm)
                        fused_q_norm::apply(x, q_inv);
                    if constexpr(RotateQ && int(step) == 3 && int(part) == 1)
                        opus::static_for<4>([&](auto pair) {
                            const int i    = int(pair) * 2;
                            const int ri   = (d + int(sub) * 8 + i - 448) / 2;
                            const float x0 = f32(x[i]), x1 = f32(x[i + 1]), cv = f32(cs[ri]),
                                        sv = f32(sn[ri]);
                            x[i]           = static_cast<B>(fmaf(x0, cv, -x1 * sv));
                            x[i + 1]       = static_cast<B>(fmaf(x0, sv, x1 * cv));
                        });
                    opus::static_for<8>(
                        [&](auto j) { values[int(sub) * 8 + int(j)] = f32(x[int(j)]); });
                });
                float amax = 1e-30f;
                if constexpr(PrefetchV == VPrefetch::BeforeLastQK)
                {
                    float partial[4];
                    opus::static_for<4>([&](auto k) { partial[int(k)] = amax; });
                    opus::static_for<16>([&](auto j) {
                        constexpr int k = int(j) % 4;
                        partial[k] = fmaxf(partial[k], fabsf(values[int(j)]));
                    });
                    opus::static_for<4>([&](auto k) { amax = fmaxf(amax, partial[int(k)]); });
                }
                else
                    opus::static_for<16>([&](auto j) { amax = fmaxf(amax, fabsf(values[int(j)])); });
                const uint32_t other =
                    __builtin_amdgcn_ds_bpermute((lane ^ 16) * 4, __float_as_uint(amax));
                amax                = fmaxf(amax, __uint_as_float(other));
                const unsigned bits = __float_as_uint(amax / 448.0f);
                const int exponent  = int((bits - 1) >> 23) + 1 - 127;
                const float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
                codes[int(part)]    = exponent + 127;
                const auto quant    = opus::cast<opus::fp8_t>(values * mul);
                opus::set_slice(q[int(step)],
                                quant,
                                opus::number<int(part) * 16>{},
                                opus::number<int(part) * 16 + 16>{});
            });
            const uint32_t code = (group & 1) ? codes[1] : codes[0];
            const int src       = lane % 16 + ((group % 2) * 2 + group / 2) * 16;
            q_scales[int(step)] = __builtin_amdgcn_ds_bpermute(src * 4, code);
        }
    });
    constexpr float log2e = 1.4426950408889634f;
    float m = -__FLT_MAX__, actual_max = -INFINITY, l = 0;
    if constexpr(KvLayout == fused_kv_layout::strided_fp8_rows && TwoSources && PVReuse == 1)
    {
        int begin = RangePlan ? range.x : max(0, min(a.prefix_capacity, a.prefix_indptr[t]));
        int end = RangePlan ? range.y : max(begin, min(a.prefix_capacity, a.prefix_indptr[t + 1]));
        int extend_begin = 0, extend_end = 0;
        if(a.extend_indptr)
        {
            extend_begin = RangePlan ? range.z : max(0, min(a.extend_capacity, a.extend_indptr[t]));
            extend_end   = RangePlan
                               ? range.w
                               : max(extend_begin, min(a.extend_capacity, a.extend_indptr[t + 1]));
        }
        if(tail)
        {
            // Split the actual CSR into tiles; source boundaries can be unaligned.
            const int p_len   = end - begin, e_len = extend_end - extend_begin;
            const int p_tiles = (p_len + 31) / 32;
            const int tiles   = p_tiles + (e_len + 31) / 32;
            const int lo      = Scheduled ? item.z : tiles * part / parts;
            const int hi      = Scheduled ? item.w : tiles * (part + 1) / parts;
            end               = begin + min(p_len, hi * 32);
            begin            += min(p_len, lo * 32);
            extend_end        = extend_begin + min(e_len, max(0, hi - p_tiles) * 32);
            extend_begin     += min(e_len, max(0, lo - p_tiles) * 32);
        }
        const int prefix_tiles = (end - begin + 31) / 32;
        const int tiles        = prefix_tiles + (extend_end - extend_begin + 31) / 32;
        if(tiles)
        {
            Fp8QkSource64<fused_kv_layout::strided_fp8_rows> prefix{
                {a.pool,
                 a.prefix ? a.prefix_at(begin) : nullptr,
                 end - begin,
                 a.cache.num_rows,
                 a.cache}};
            Fp8QkSource64<fused_kv_layout::strided_fp8_rows> extend{
                {reinterpret_cast<const uint8_t*>(a.extend_kv),
                 a.extend ? a.extend + extend_begin : nullptr,
                 extend_end - extend_begin,
                 a.extend_rows,
                 a.extend_cache}};
            Fp8QkTwoSource64 src{{}, prefix, extend, prefix_tiles};
            fp8_qk_decode_accum64<T,
                                  H64Schedule,
                                  HeadTile / 64,
                                  PVReuse,
                                  SeparateH64Rows,
                                  SeparateH64Rows,
                                  PrefetchV,
                                  SelectKScale>(src,
                                                end - begin + extend_end - extend_begin,
                                                tiles,
                                                reinterpret_cast<char*>(kv_tile),
                                                q,
                                                q_scales,
                                                raw_k,
                                                o,
                                                actual_max,
                                                m,
                                                l,
                                                a.softmax_scale * log2e);
        }
    }
    else
    {
        int begin = max(0, min(a.prefix_capacity, a.prefix_indptr[t]));
        int end   = max(begin, min(a.prefix_capacity, a.prefix_indptr[t + 1]));
        if(end > begin)
        {
            Fp8QkSource64<KvLayout, RawPitch> src{
                {a.pool, a.prefix_at(begin), end - begin, a.cache.num_rows, a.cache}};
            fp8_qk_decode_accum64<T, H64Schedule, HeadTile / 64, PVReuse>(
                src,
                end - begin,
                (end - begin + 31) / 32,
                reinterpret_cast<char*>(kv_tile),
                q,
                q_scales,
                raw_k,
                o,
                actual_max,
                m,
                l,
                a.softmax_scale * log2e);
        }
        // Both sources contribute to one online softmax; normalize only after the
        // second.
        if constexpr(KvLayout == fused_kv_layout::strided_fp8_rows)
        {
            if(a.extend_indptr)
            {
                begin = max(0, min(a.extend_capacity, a.extend_indptr[t]));
                end   = max(begin, min(a.extend_capacity, a.extend_indptr[t + 1]));
                if(end > begin)
                {
                    Fp8QkSource64<fused_kv_layout::strided_fp8_rows, RawPitch> src{
                        {reinterpret_cast<const uint8_t*>(a.extend_kv),
                         a.extend + begin,
                         end - begin,
                         a.extend_rows,
                         a.extend_cache}};
                    fp8_qk_decode_accum64<T, H64Schedule, HeadTile / 64, PVReuse>(
                        src,
                        end - begin,
                        (end - begin + 31) / 32,
                        reinterpret_cast<char*>(kv_tile),
                        q,
                        q_scales,
                        raw_k,
                        o,
                        actual_max,
                        m,
                        l,
                        a.softmax_scale * log2e);
                }
            }
        }
    }
    if constexpr(SplitTail)
    if(tail)
    {
        // Match the HeadTile=64 partial layout consumed by the four-split reducer.
        float* base =
            a.partial + (int64_t(t - bulk) * (MultiTail ? a.num_splits : parts) + part) * 64 * 516;
        opus::static_for<16>([&](auto c) {
            constexpr int chunk = int(c), warp = chunk / 4;
            const int head_group = (wave + 4 - warp) % 4;
            opus::static_for<2>([&](auto half) {
                constexpr int offset = int(half) * 4;
                const int pack = head_group * 8 + (chunk % 4) * 2 + int(half);
                *reinterpret_cast<F4*>(base + pack * 1024 + (warp * 64 + lane) * 4) =
                    opus::slice(o[chunk], opus::number<offset>{}, opus::number<offset + 4>{});
            });
        });
        if(group == 0)
            *reinterpret_cast<F4*>(base + 64 * 512 + h * 4) = F4{m, l, actual_max, 0.f};
        return;
    }
    if constexpr(PVReuse == 1)
    {
        __syncthreads();
        auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
        if(h < a.heads)
        {
            const float sink    = a.sink ? a.sink[h] * log2e : -INFINITY;
            const float final_m = fmaxf(m, sink);
            const float rescale = __builtin_amdgcn_exp2f(m - final_m);
            const float denom   = l * rescale + __builtin_amdgcn_exp2f(sink - final_m);
            const float inv     = denom > 0 ? rescale / denom : 0;
            if(group == 0)
            {
                if(a.lse)
                    a.lse[int64_t(t) * a.heads + h] = l > 0 ? m / log2e + logf(l) : INFINITY;
                if(a.max_logits)
                    a.max_logits[int64_t(t) * a.heads + h] = actual_max / log2e;
            }
            opus::static_for<16>([&](auto chunk) {
                F4 x[2] = {opus::slice(o[int(chunk)], opus::number<0>{}, opus::number<4>{}),
                           opus::slice(o[int(chunk)], opus::number<4>{}, opus::number<8>{})};
                // ATOM's attention returns BF16 before inverse_rope_group_quant.
                opus::static_for<2>([&](auto n) {
                    opus::static_for<4>([&](auto i) {
                        x[int(n)][int(i)] = f32(static_cast<B>(x[int(n)][int(i)] * inv));
                    });
                    if constexpr(int(chunk) >= 14)
                    {
                        opus::static_for<2>([&](auto pair) {
                            int i   = int(pair) * 2,
                                ri  = (int(chunk) * 32 + int(n) * 16 + group * 4 + i - 448) / 2;
                            float c = f32(cs[ri]), s = f32(sn[ri]), x0 = x[int(n)][i],
                                  x1         = x[int(n)][i + 1];
                            x[int(n)][i]     = x0 * c + x1 * s;
                            x[int(n)][i + 1] = x1 * c - x0 * s;
                        });
                    }
                });
                float amax = 0;
                opus::static_for<2>([&](auto n) {
                    opus::static_for<4>(
                        [&](auto i) { amax = fmaxf(amax, fabsf(x[int(n)][int(i)])); });
                });
                amax          = fmaxf(packed_row_max(amax), 1e-8f);
                unsigned bits = __float_as_uint(amax / 448.0f);
                int exponent  = int((bits - 1) >> 23) + 1 - 127;
                float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
                if(group == 0)
                    a.scales[(int64_t(t) * a.heads + h) * 16 + int(chunk)] = exponent + 127;
                opus::static_for<2>([&](auto n) {
                    int d      = int(chunk) * 32 + int(n) * 16 + group * 4;
                    auto quant = opus::cast<opus::fp8_t>(x[int(n)] * mul);
                    *reinterpret_cast<uint32_t*>(staging + hl * 528 + d) =
                        __builtin_bit_cast(uint32_t, quant);
                    if(a.debug_out)
                        *reinterpret_cast<F4*>(a.debug_out + (int64_t(t) * a.heads + h) * 512 + d) =
                            x[int(n)];
                });
            });
        }
    }
    else
    {
        // Raw K is dead after the final PV barrier. Use it for normalization
        // factors while kv_tile becomes the packed-output staging buffer.
        auto* inv_lds       = reinterpret_cast<float*>(raw_k);
        const float sink    = a.sink ? a.sink[h] * log2e : -INFINITY;
        const float final_m = fmaxf(m, sink);
        const float rescale = __builtin_amdgcn_exp2f(m - final_m);
        const float denom   = l * rescale + __builtin_amdgcn_exp2f(sink - final_m);
        if(group == 0)
        {
            inv_lds[hl] = denom > 0 ? rescale / denom : 0;
            if(a.lse)
                a.lse[int64_t(t) * a.heads + h] = l > 0 ? m / log2e + logf(l) : INFINITY;
            if(a.max_logits)
                a.max_logits[int64_t(t) * a.heads + h] = actual_max / log2e;
        }
        __syncthreads();
        auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
        opus::static_for<PVReuse>([&](auto hg) {
            const int hl    = ((wave / PVReuse) * PVReuse + int(hg)) * 16 + lane % 16;
            const int h     = blockIdx.y * HeadTile + hl;
            const float inv = inv_lds[hl];
            opus::static_for<PVSlices>([&](auto ds) {
                constexpr int index = int(hg) * PVSlices + int(ds);
                const int chunk     = (wave % PVReuse) * PVSlices + int(ds);
                F4 x[2]             = {opus::slice(o[index], opus::number<0>{}, opus::number<4>{}),
                                       opus::slice(o[index], opus::number<4>{}, opus::number<8>{})};
                // ATOM's attention returns BF16 before inverse_rope_group_quant.
                opus::static_for<2>([&](auto n) {
                    opus::static_for<4>([&](auto i) {
                        x[int(n)][int(i)] = f32(static_cast<B>(x[int(n)][int(i)] * inv));
                    });
                    if(chunk >= 14)
                    {
                        opus::static_for<2>([&](auto pair) {
                            int i   = int(pair) * 2,
                                ri  = (int(chunk) * 32 + int(n) * 16 + group * 4 + i - 448) / 2;
                            float c = f32(cs[ri]), s = f32(sn[ri]), x0 = x[int(n)][i],
                                  x1         = x[int(n)][i + 1];
                            x[int(n)][i]     = x0 * c + x1 * s;
                            x[int(n)][i + 1] = x1 * c - x0 * s;
                        });
                    }
                });
                float amax = 0;
                opus::static_for<2>([&](auto n) {
                    opus::static_for<4>(
                        [&](auto i) { amax = fmaxf(amax, fabsf(x[int(n)][int(i)])); });
                });
                amax          = fmaxf(packed_row_max(amax), 1e-8f);
                unsigned bits = __float_as_uint(amax / 448.0f);
                int exponent  = int((bits - 1) >> 23) + 1 - 127;
                float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
                if(group == 0)
                    a.scales[(int64_t(t) * a.heads + h) * 16 + int(chunk)] = exponent + 127;
                opus::static_for<2>([&](auto n) {
                    int d      = int(chunk) * 32 + int(n) * 16 + group * 4;
                    auto quant = opus::cast<opus::fp8_t>(x[int(n)] * mul);
                    *reinterpret_cast<uint32_t*>(staging + hl * 528 + d) =
                        __builtin_bit_cast(uint32_t, quant);
                    if(a.debug_out)
                        *reinterpret_cast<F4*>(a.debug_out + (int64_t(t) * a.heads + h) * 512 + d) =
                            x[int(n)];
                });
            });
        });
    }
    auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
    __syncthreads();
    using U4 = opus::vector_t<uint32_t, 4>;
    for(int i = tid; i < min(HeadTile, a.heads - int(blockIdx.y) * HeadTile) * 32;
        i += HeadTile * 4)
        *reinterpret_cast<U4*>(a.out + (int64_t(t) * a.heads + blockIdx.y * HeadTile) * 512 +
                               i * 16) =
            *reinterpret_cast<const U4*>(staging + (i / 32) * 528 + (i % 32) * 16);
#endif
}

template <bool RotateQ,
          int KvLayout,
          bool H64Schedule     = false,
          bool QNorm           = false,
          bool TwoSources      = false,
          int HeadTile         = 64,
          bool SeparateH64Rows = false,
          bool WidePositions   = false,
          bool OrderGroups     = false,
          bool SplitTail       = false,
          int TailBulk         = 256,
          int TailSplits       = 4,
          VPrefetch PrefetchV  = VPrefetch::Off>
__global__ __launch_bounds__(
    HeadTile * 4,
    SplitTail
        ? 2
        : 1) void fused_norm_rope_attn_rope_cast_fp8_qk_decode_64(FusedNormRopeAttnRopeCastArgs a)
{
    const auto run = [](FusedNormRopeAttnRopeCastArgs args) {
        fp8_qk_decode_64_step<RotateQ,
                              KvLayout,
                              H64Schedule,
                              QNorm,
                              TwoSources,
                              HeadTile,
                              SeparateH64Rows,
                              WidePositions,
                              OrderGroups,
                              SplitTail,
                              TailBulk,
                              TailSplits,
                              false, // Scheduled
                              false, // RangePlan
                              false, // MultiTail
                              PrefetchV>(args, make_int4(0, 0, 0, 0));
    };
    if constexpr(HeadTile == 128 && QNorm && TwoSources)
    {
        const int t = blockIdx.x;
        if(a.prefix_indptr[t] == a.prefix_indptr[t + 1] &&
           a.extend_indptr[t] == a.extend_indptr[t + 1])
        {
            // Constant zero capacities let the compiler elide Q/KV work and
            // retain the normal inverse-RoPE, quantization and statistics.
            a.prefix_capacity = a.extend_capacity = 0;
            run(a);
            return;
        }
    }
    run(a);
}

namespace persistent_tail {
__device__ __forceinline__ int4 read_range(const int* p, const int* e, int q, int t)
{
    const int pb = max(0, min(t * 512, p[q])), eb = max(0, min(t * 128, e[q]));
    return make_int4(pb, max(pb, min(t * 512, p[q + 1])), eb, max(eb, min(t * 128, e[q + 1])));
}

__device__ __forceinline__ int tile_count(int4 r)
{
    return (r.y - r.x + 31) / 32 + (r.w - r.z + 31) / 32;
}

// Stable length buckets. Staged workers with a second job need short first
// jobs. Ordered workers pair opposite ends of the existing long-first list.
template <bool Staged>
__device__ __forceinline__ void order_queries(const int* p,
                                              const int* e,
                                              int t,
                                              int* items,
                                              int4* spans,
                                              int* balance)
{
    constexpr int passes = Staged ? 2 : 4;
    constexpr int bins   = Staged ? 8 : 4;
    constexpr int waves  = passes * 4;
    static_assert(bins * waves == 64 && h64_staged_workers == 2 * 256);
    __shared__ int offset[bins * waves];
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
    const int count = Staged ? h64_staged_workers : t;
    int query[passes], bin[passes], local_rank[passes];
    int4 ranges[passes];
#pragma unroll
    for(int pass = 0; pass < passes; pass++)
    {
        const int w = pass * 256 + tid;
        const int q = interleave_query_48(w, count);
        query[pass] = q;
        int4 r      = {0, 0, 0, 0};
        int b       = -1;
        if(w < count)
        {
            r           = read_range(p, e, q, t);
            const int n = tile_count(r);
            // Three 32-row tiles per bucket cover the common 0..20 tile range.
            b = Staged ? min(bins - 1, n / 3) : n >= 18 ? 0 : n >= 6 ? 1 : n ? 2 : 3;
            if constexpr(Staged)
                spans[q] = r;
        }
        ranges[pass] = r;
        bin[pass]    = b;
        int rank     = 0;
#pragma unroll
        for(int k = 0; k < bins; k++)
        {
            const auto mask = __ballot(b == k);
            if(!lane)
                offset[k * waves + pass * 4 + wave] = __popcll(mask);
            if(b == k)
                rank = __popcll(mask & ((1ull << lane) - 1));
        }
        local_rank[pass] = rank;
    }
    __syncthreads();
    if(!wave)
    {
        int v = offset[lane], sum = v;
#pragma unroll
        for(int d = 1; d < 64; d *= 2)
        {
            const int left = __shfl_up(sum, d);
            if(lane >= d)
                sum += left;
        }
        offset[lane] = sum - v;
        if constexpr(!Staged)
            if(lane % waves == 0 && sum - v != 0 && sum - v != t)
                atomicOr(balance, 1);
    }
    __syncthreads();
#pragma unroll
    for(int k = 0; k < passes; k++)
    {
        const int b = bin[k];
        if(b >= 0)
        {
            const int dest = offset[b * waves + k * 4 + wave] + local_rank[k];
            if constexpr(!Staged)
                spans[dest] = ranges[k];
            items[dest] = query[k];
        }
    }
}

__global__ void build_direct(const int* p, const int* e, int* work, int t)
{
    if(!threadIdx.x)
    {
        work[5 * t] = 0;
        work[-4]    = 0;
    }
    order_queries<false>(p, e, t, work + 4 * t, reinterpret_cast<int4*>(work), work + 5 * t);
}
} // namespace persistent_tail

namespace fixed_two {
// A fixed-tail plan stores one tile count per tail query.
__global__ void prepare(const int* p, const int* e, int* plan, int t, int base)
{
    int i = threadIdx.x;
    if(i >= t - base)
        return;
    const auto r    = persistent_tail::read_range(p, e, base + i, t);
    const int tiles = persistent_tail::tile_count(r);
    plan[i]         = tiles >= 6 ? tiles : 0;
}
template <bool Wide, int Base, int Parts>
__global__ __launch_bounds__(256, 2) void forward(FusedNormRopeAttnRopeCastArgs a, const int* plan)
{
#if defined(__gfx950__)
    int w = blockIdx.x, token = w, part = -1, lo = 0, hi = 0;
    int tiles = 0;
    if constexpr(Base == 256)
    {
        if(w >= Base)
        {
            const int tail = (w - Base) / Parts;
            tiles          = plan[tail];
            token          = Base + tail;
            if(!tiles && (w - Base) % Parts)
                return;
        }
    }
    if(w < Base || (Base == 256 && !tiles))
    {
        if(w < Base)
            token = interleave_query_48(w, Base);
        // Reuse the whole-query epilogue for unsplit T257-264 tails.
        constexpr auto prefetch = Base == 256 ? VPrefetch::BeforeLastQK : VPrefetch::Off;
        fp8_qk_decode_64_step<true,
                              fused_kv_layout::strided_fp8_rows,
                              true,
                              false,
                              true,
                              64,
                              true,
                              Wide,
                              false,
                              false,
                              Base,
                              Parts,
                              true,
                              false, // RangePlan
                              false, // MultiTail
                              prefetch>(a, make_int4(token, -1, 0, 0));
        return;
    }
    else
    {
        int tail = (w - Base) / Parts;
        part     = (w - Base) % Parts;
        token    = Base + tail;
        if constexpr(Base != 256)
            tiles = plan[tail];
        if(!tiles)
        {
            if(part)
                return;
            part = -1;
        }
        else
        {
            lo = tiles * part / Parts;
            hi = tiles * (part + 1) / Parts;
        }
    }
    fp8_qk_decode_64_step<true,
                          fused_kv_layout::strided_fp8_rows,
                          true,
                          false,
                          true,
                          64,
                          true,
                          Wide,
                          false,
                          true,
                          Base,
                          Parts,
                          true,
                          false,
                          true>(a, make_int4(token, part, lo, hi));
#endif
}
template <int Base, int Parts>
hipError_t launch(const FusedNormRopeAttnRopeCastArgs& a, const int* p, hipStream_t s)
{
    int n = Base + (a.tokens - Base) * Parts;
    if(a.positions64)
        forward<true, Base, Parts><<<n, 256, 0, s>>>(a, p);
    else
        forward<false, Base, Parts><<<n, 256, 0, s>>>(a, p);
    return hipGetLastError();
}
} // namespace fixed_two
namespace worklist {
__global__ void prepare(const int* p, const int* e, int* plan, int t, int base, int parts)
{
    const int thread = threadIdx.x, tail = t - base;
    int* count  = plan + tail;
    int* items  = count + 1;
    auto* spans = reinterpret_cast<int4*>(plan + worklist_range_offset(t, tail, parts));
    persistent_tail::order_queries<true>(p, e, t, items, spans, nullptr);

    // One record per tail query, plus (parts - 1) extra records per split.
    // Count preceding splits in the two waves instead of scanning on lane 0.
    static_assert(h64_worklist_tail_capacity == 2 * 64);
    __shared__ int splits[2];
    bool split = false;
    if(thread < tail)
    {
        const int q     = base + thread;
        const int4 r    = persistent_tail::read_range(p, e, q, t);
        const int tiles = persistent_tail::tile_count(r);
        spans[q]        = r;
        split           = tiles >= 6;
        plan[thread]    = split ? tiles : 0;
    }
    const int lane  = thread % 64;
    const auto mask = __ballot(split);
    if(!lane && thread < h64_worklist_tail_capacity)
        splits[thread / 64] = __popcll(mask);
    __syncthreads();
    if(thread == 0)
        *count = t + (splits[0] + splits[1]) * (parts - 1);
    if(thread < tail)
    {
        const int before = __popcll(mask & ((1ull << lane) - 1)) + (thread >= 64 ? splits[0] : 0);
        const int q = base + thread, start = q + before * (parts - 1);
        if(!split)
            items[start] = q;
        else
            for(int i = 0; i < parts; ++i)
                items[start + i] = ~(q * 8 + i);
    }
}
} // namespace worklist
hipError_t prepare_fixed_plan(const int* p, const int* e, int* plan, int t, hipStream_t s)
{
    const auto route = fixed_route(t);
    if(route.path == H64Path::short_tail)
    {
        fixed_two::prepare<<<1, 64, 0, s>>>(p, e, plan, t, route.base);
        return hipGetLastError();
    }
    if(route.path == H64Path::ordered)
    {
        persistent_tail::build_direct<<<1, 256, 0, s>>>(p, e, plan + 4, t);
        return hipGetLastError();
    }

    worklist::prepare<<<1, 256, 0, s>>>(p, e, plan, t, route.base, route.parts);
    return hipGetLastError();
}
template <bool Wide>
__global__ __launch_bounds__(256, 2) void persistent_length_ordered_forward(
    FusedNormRopeAttnRopeCastArgs a, const int* plan)
{
#if defined(__gfx950__)
    const int* work    = plan + 4;
    const auto* ranges = reinterpret_cast<const int4*>(work);
    const int worker = blockIdx.x, t = a.tokens;
    const bool balance = work[5 * t] != 0;
    // Homogeneous batches use at most one CU-wide round of second jobs.
    // Heterogeneous batches retain the length-balanced pairing from the work plan.
    const int workers = balance ? int(gridDim.x) : t - 256;
    if(worker >= workers)
        return;
    const int extra = t - workers;
    const int count = worker < extra ? 2 : 1;
    for(int job = 0; job < count; ++job)
    {
        const int i = balance ? (job              ? t - 1 - worker
                                 : worker < extra ? workers - extra + worker
                                                  : worker - extra)
                              : worker + job * workers;
        fp8_qk_decode_64_step<true,
                              fused_kv_layout::strided_fp8_rows,
                              true,
                              false,
                              true,
                              64,
                              true,
                              Wide,
                              false,
                              false,
                              512,
                              2,
                              true,
                              true,  // RangePlan
                              false, // MultiTail
                              VPrefetch::Off,
                              true /* SelectKScale */>(a, make_int4(work[4 * t + i], -1, 0, 0), ranges[i]);
        if(job + 1 < count)
            __syncthreads();
    }
#endif
}
// Each worker handles one of the first 512 whole queries, then at most one tail record.
// Even a fully split tail fits in a second round (tail queries * Parts <= 512).
template <bool Wide, int Parts>
__global__ __launch_bounds__(256, 2) void persistent_long_staged(FusedNormRopeAttnRopeCastArgs a,
                                                                 const int* plan)
{
#if defined(__gfx950__)
    // Both two- and four-way plans overlap V reads in the first job
    // and each split. Keep unsplit short second jobs on the original path.
    constexpr auto prefetch = VPrefetch::Always;
    const int worker = blockIdx.x, n = a.tokens - h64_staged_workers;
    const int* records = plan + n + 1;
    const int4* ranges = reinterpret_cast<const int4*>(plan + worklist_range_offset(a.tokens, n, Parts));
    const int first    = __builtin_amdgcn_readfirstlane(records[worker]);
    fp8_qk_decode_64_step<true,
                          fused_kv_layout::strided_fp8_rows,
                          true,
                          false,
                          true,
                          64,
                          true,
                          Wide,
                          false,
                          false,
                          h64_staged_workers,
                          1,
                          true,
                          true,
                          false, // MultiTail
                          prefetch>(a, make_int4(first, -1, 0, 0), ranges[first]);
    const int second = h64_staged_workers + worker;
    if(second >= plan[n])
        return;
    __syncthreads();
    const int code = __builtin_amdgcn_readfirstlane(records[second]);
    if(code >= 0)
    {
        fp8_qk_decode_64_step<true,
                              fused_kv_layout::strided_fp8_rows,
                              true,
                              false,
                              true,
                              64,
                              true,
                              Wide,
                              false,
                              false,
                              h64_staged_workers,
                              1,
                              true,
                              true>(a, make_int4(code, -1, 0, 0), ranges[code]);
    }
    else
    {
        const int token = (~code) / 8, part = (~code) & 7, tiles = plan[token - h64_staged_workers];
        fp8_qk_decode_64_step<true,
                              fused_kv_layout::strided_fp8_rows,
                              true,
                              false,
                              true,
                              64,
                              true,
                              Wide,
                              false,
                              true,
                              h64_staged_workers,
                              Parts,
                              true,
                              true,
                              true,
                              prefetch>(
            a,
            make_int4(token, part, tiles * part / Parts, tiles * (part + 1) / Parts),
            ranges[token]);
    }
#endif
}
template <int Parts>
hipError_t launch_staged_workers(const FusedNormRopeAttnRopeCastArgs& a, const int* p, hipStream_t s)
{
    if(a.positions64)
        persistent_long_staged<true, Parts><<<h64_staged_workers, 256, 0, s>>>(a, p);
    else
        persistent_long_staged<false, Parts><<<h64_staged_workers, 256, 0, s>>>(a, p);
    return hipGetLastError();
}
hipError_t
launch_workers32(const FusedNormRopeAttnRopeCastArgs& a, const int* p, hipStream_t s)
{
    const auto route = fixed_route(a.tokens);
    if(route.path == H64Path::ordered)
    {
        if(a.positions64)
            persistent_length_ordered_forward<true><<<512, 256, 0, s>>>(a, p);
        else
            persistent_length_ordered_forward<false><<<512, 256, 0, s>>>(a, p);
        return hipGetLastError();
    }

    if(route.path == H64Path::short_tail)
    {
        if(route.base == 256)
            return fixed_two::launch<256, 4>(a, p, s);
        return fixed_two::launch<512, 8>(a, p, s);
    }
    if(route.parts == 4)
        return launch_staged_workers<4>(a, p, s);
    return launch_staged_workers<2>(a, p, s);
}
template <bool RotateQ, bool LateLoad, int KvLayout>
__global__ __launch_bounds__(512, 1) void fused_norm_rope_attn_rope_cast_decode_128(
    FusedNormRopeAttnRopeCastArgs a)
{
#if defined(__gfx950__)
    using T = FusedMla32RowsTraits<16, 32, 512, 8>;
    using namespace fused_mla_32rows;
    const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64, group = lane / 16;
    const int hl = wave * 16 + lane % 16, h = blockIdx.y * 128 + hl, t = blockIdx.x;
    const int hload   = min(h, a.heads - 1);
    const float q_inv = fused_q_norm::inv_rms<4, 16>(
        a.q + (int64_t(t) * a.heads + hload) * 512, group, a.q_norm, a.norm_eps);
    __shared__ __align__(16) B kv_tile[2 * T::smem_kv_tile_elems];
    const int64_t pos = a.positions64 ? static_cast<const int64_t*>(a.positions)[t]
                                      : static_cast<const int*>(a.positions)[t];
    const B* cs       = a.cos + pos * 32;
    const B* sn       = a.sin + pos * 32;
    opus::vector_t<B, 128> q;
    opus::vector_t<float, 8> o[16];
    opus::static_for<16>([&](auto chunk) {
        opus::clear(o[int(chunk)]);
        int d = int(chunk) * 32 + group * 8;
        B8 x  = *reinterpret_cast<const B8*>(a.q + (int64_t(t) * a.heads + hload) * 512 + d);
        if(a.q_norm)
            fused_q_norm::apply(x, q_inv);
        if constexpr(RotateQ && int(chunk) >= 14)
        {
            opus::static_for<4>([&](auto pair) {
                int i = int(pair) * 2, ri = (d + i - 448) / 2;
                float x0 = f32(x[i]), x1 = f32(x[i + 1]), c = f32(cs[ri]), s = f32(sn[ri]);
                x[i]     = static_cast<B>(fmaf(x0, c, -x1 * s));
                x[i + 1] = static_cast<B>(fmaf(x0, s, x1 * c));
            });
        }
        opus::set_slice(q, x, opus::number<int(chunk) * 8>{}, opus::number<int(chunk) * 8 + 8>{});
    });
    constexpr float log2e = 1.4426950408889634f;
    float m = -__FLT_MAX__, actual_max = -INFINITY, l = 0;
    int begin = max(0, min(a.prefix_capacity, a.prefix_indptr[t]));
    int end   = max(begin, min(a.prefix_capacity, a.prefix_indptr[t + 1]));
    if(end > begin)
    {
        PackedDecodeSource128<(KvLayout != fused_kv_layout::contiguous_bf16_rows),
                              LateLoad,
                              KvLayout>
            src{a.pool, a.prefix_at(begin), end - begin, a.cache.num_rows, a.cache};
        packed_decode_accum128<T, LateLoad>(src,
                                            end - begin,
                                            (end - begin + 31) / 32,
                                            reinterpret_cast<char*>(kv_tile),
                                            q,
                                            o,
                                            actual_max,
                                            m,
                                            l,
                                            a.softmax_scale * log2e);
    }
    __syncthreads();
    if(a.extend_indptr)
    {
        begin = max(0, min(a.extend_capacity, a.extend_indptr[t]));
        end   = max(begin, min(a.extend_capacity, a.extend_indptr[t + 1]));
        if(end > begin)
        {
            PackedDecodeSource128<false, LateLoad> src{
                a.extend_kv, a.extend + begin, end - begin, a.extend_rows};
            packed_decode_accum128<T, LateLoad>(src,
                                                end - begin,
                                                (end - begin + 31) / 32,
                                                reinterpret_cast<char*>(kv_tile),
                                                q,
                                                o,
                                                actual_max,
                                                m,
                                                l,
                                                a.softmax_scale * log2e);
        }
    }
    __syncthreads();
    auto* staging = reinterpret_cast<uint8_t*>(kv_tile);
    if(h < a.heads)
    {
        const float sink    = a.sink ? a.sink[h] * log2e : -INFINITY;
        const float final_m = fmaxf(m, sink);
        const float rescale = __builtin_amdgcn_exp2f(m - final_m);
        const float denom   = l * rescale + __builtin_amdgcn_exp2f(sink - final_m);
        const float inv     = denom > 0 ? rescale / denom : 0;
        if(group == 0)
        {
            if(a.lse)
                a.lse[int64_t(t) * a.heads + h] = l > 0 ? m / log2e + logf(l) : INFINITY;
            if(a.max_logits)
                a.max_logits[int64_t(t) * a.heads + h] = actual_max / log2e;
        }
        opus::static_for<16>([&](auto chunk) {
            F4 x[2] = {opus::slice(o[int(chunk)], opus::number<0>{}, opus::number<4>{}),
                       opus::slice(o[int(chunk)], opus::number<4>{}, opus::number<8>{})};
            // ATOM's attention returns BF16 before inverse_rope_group_quant.
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) {
                    x[int(n)][int(i)] = f32(static_cast<B>(x[int(n)][int(i)] * inv));
                });
                if constexpr(int(chunk) >= 14)
                {
                    opus::static_for<2>([&](auto pair) {
                        int i   = int(pair) * 2,
                            ri  = (int(chunk) * 32 + int(n) * 16 + group * 4 + i - 448) / 2;
                        float c = f32(cs[ri]), s = f32(sn[ri]), x0 = x[int(n)][i],
                              x1         = x[int(n)][i + 1];
                        x[int(n)][i]     = x0 * c + x1 * s;
                        x[int(n)][i + 1] = x1 * c - x0 * s;
                    });
                }
            });
            float amax = 0;
            opus::static_for<2>([&](auto n) {
                opus::static_for<4>([&](auto i) { amax = fmaxf(amax, fabsf(x[int(n)][int(i)])); });
            });
            amax          = fmaxf(packed_row_max(amax), 1e-8f);
            unsigned bits = __float_as_uint(amax / 448.0f);
            int exponent  = int((bits - 1) >> 23) + 1 - 127;
            float mul     = __uint_as_float(uint32_t(127 - exponent) << 23);
            if(group == 0)
                a.scales[(int64_t(t) * a.heads + h) * 16 + int(chunk)] = exponent + 127;
            opus::static_for<2>([&](auto n) {
                int d      = int(chunk) * 32 + int(n) * 16 + group * 4;
                auto quant = opus::cast<opus::fp8_t>(x[int(n)] * mul);
                *reinterpret_cast<uint32_t*>(staging + hl * 528 + d) =
                    __builtin_bit_cast(uint32_t, quant);
                if(a.debug_out)
                    *reinterpret_cast<F4*>(a.debug_out + (int64_t(t) * a.heads + h) * 512 + d) =
                        x[int(n)];
            });
        });
    }
    __syncthreads();
    using U4 = opus::vector_t<uint32_t, 4>;
    for(int i = tid; i < min(128, a.heads - int(blockIdx.y) * 128) * 32; i += 512)
        *reinterpret_cast<U4*>(a.out + (int64_t(t) * a.heads + blockIdx.y * 128) * 512 + i * 16) =
            *reinterpret_cast<const U4*>(staging + (i / 32) * 528 + (i % 32) * 16);
#endif
}

// Launch fused attention after the caller has selected the KV layout.
// KvLayout is a fused_kv_layout storage tag.
// HasPrefixAndExtend refers to KV sources; apply_q_rope refers to forward Q RoPE.
template <int KvLayout, bool HasPrefixAndExtend = false>
hipError_t launch_attention_for_kv_layout(const FusedNormRopeAttnRopeCastArgs* args,
                                          int apply_q_rope,
                                          hipStream_t stream)
{
    namespace policy = fused_norm_rope_attn_rope_cast_policy;
    if(!args->tokens)
        return hipSuccess;
    if constexpr(KvLayout != fused_kv_layout::contiguous_bf16_rows)
    {
        {
            if constexpr(KvLayout == fused_kv_layout::strided_fp8_rows)
            {
                if(policy::prefer_h128_shared_kv(*args, apply_q_rope))
                {
                    auto launch = [&](auto q_norm) {
                        fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<
                            true, KvLayout, false, decltype(q_norm)::value, HasPrefixAndExtend, 128>
                            <<<args->tokens, 512, 0, stream>>>(*args);
                    };
                    // The Q-norm route requires both CSR sources.
                    if(HasPrefixAndExtend && args->q_norm)
                        launch(opus::number<1>{});
                    else
                        launch(opus::number<0>{});
                    return hipGetLastError();
                }
            }
            dim3 grid(args->tokens, args->heads / 64);
            // H64 benefits from overlapping V dequantization with the next raw
            // tile fetch. H128 retains the earlier commit to avoid its regression.
            if(args->heads == 64)
            {
                if(args->q_norm)
                    fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<true,
                                                                    KvLayout,
                                                                    true,
                                                                    true,
                                                                    HasPrefixAndExtend>
                        <<<grid, 256, 0, stream>>>(*args);
                else if(apply_q_rope)
                    fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<true,
                                                                    KvLayout,
                                                                    true,
                                                                    false,
                                                                    HasPrefixAndExtend>
                        <<<grid, 256, 0, stream>>>(*args);
                else
                    fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<false,
                                                                    KvLayout,
                                                                    true,
                                                                    false,
                                                                    HasPrefixAndExtend>
                        <<<grid, 256, 0, stream>>>(*args);
            }
            else
            {
                if(args->q_norm)
                    fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<true,
                                                                    KvLayout,
                                                                    false,
                                                                    true,
                                                                    HasPrefixAndExtend>
                        <<<grid, 256, 0, stream>>>(*args);
                else if(apply_q_rope)
                    fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<true,
                                                                    KvLayout,
                                                                    false,
                                                                    false,
                                                                    HasPrefixAndExtend>
                        <<<grid, 256, 0, stream>>>(*args);
                else
                    fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<false,
                                                                    KvLayout,
                                                                    false,
                                                                    false,
                                                                    HasPrefixAndExtend>
                        <<<grid, 256, 0, stream>>>(*args);
            }
            return hipGetLastError();
        }
    }
    else
    {
        // Pure-cache attention uses the specialized pipeline for decode and prefill.
        // FP8 prefetches raw bytes before QK; BF16 loads directly to LDS.
        // Commit/load is after QK (H64) or PV (H128). Mixed sources use the prefill pipeline.
        if(!args->extend_indptr && (args->heads == 64 || args->heads == 128))
        {
            dim3 grid(args->tokens,
                      KvLayout == fused_kv_layout::contiguous_bf16_rows ? 1 : args->heads / 64);
            if(args->heads == 64 ||
               (args->heads == 128 && KvLayout != fused_kv_layout::contiguous_bf16_rows))
            {
                if(apply_q_rope)
                    fused_norm_rope_attn_rope_cast_decode_64<true, KvLayout>
                        <<<grid, 256, 0, stream>>>(*args);
                else
                    fused_norm_rope_attn_rope_cast_decode_64<false, KvLayout>
                        <<<grid, 256, 0, stream>>>(*args);
            }
            else
            {
                if(apply_q_rope)
                    fused_norm_rope_attn_rope_cast_decode_128<true, false, KvLayout>
                        <<<grid, 512, 0, stream>>>(*args);
                else
                    fused_norm_rope_attn_rope_cast_decode_128<false, false, KvLayout>
                        <<<grid, 512, 0, stream>>>(*args);
            }
            return hipGetLastError();
        }
        if(args->heads <= 16)
        {
            dim3 grid(args->tokens);
            if(apply_q_rope)
                fused_norm_rope_attn_rope_cast_kernel_small<true, 4, KvLayout>
                    <<<grid, 256, 0, stream>>>(*args);
            else
                fused_norm_rope_attn_rope_cast_kernel_small<false, 4, KvLayout>
                    <<<grid, 256, 0, stream>>>(*args);
        }
        else if(args->heads == 32)
        {
            dim3 grid(args->tokens);
            if(apply_q_rope)
                fused_norm_rope_attn_rope_cast_kernel_small<true, 2, KvLayout>
                    <<<grid, 256, 0, stream>>>(*args);
            else
                fused_norm_rope_attn_rope_cast_kernel_small<false, 2, KvLayout>
                    <<<grid, 256, 0, stream>>>(*args);
        }
        else if(args->heads == 64)
        {
            dim3 grid(args->tokens);
            if(apply_q_rope)
                fused_norm_rope_attn_rope_cast_kernel_64<true, KvLayout>
                    <<<grid, 256, 0, stream>>>(*args);
            else
                fused_norm_rope_attn_rope_cast_kernel_64<false, KvLayout>
                    <<<grid, 256, 0, stream>>>(*args);
        }
        else
        {
            dim3 grid(args->tokens);
            if(policy::prefer_h128_late_bf16_load(args->tokens))
            {
                if(apply_q_rope)
                    fused_norm_rope_attn_rope_cast_kernel_128<true, true, KvLayout>
                        <<<grid, 512, 0, stream>>>(*args);
                else
                    fused_norm_rope_attn_rope_cast_kernel_128<false, true, KvLayout>
                        <<<grid, 512, 0, stream>>>(*args);
            }
            else
            {
                if(apply_q_rope)
                    fused_norm_rope_attn_rope_cast_kernel_128<true, false, KvLayout>
                        <<<grid, 512, 0, stream>>>(*args);
                else
                    fused_norm_rope_attn_rope_cast_kernel_128<false, false, KvLayout>
                        <<<grid, 512, 0, stream>>>(*args);
            }
        }
        return hipGetLastError();
    }
}

template <bool WidePositions>
static void launch_h64_separate(const FusedNormRopeAttnRopeCastArgs& args, hipStream_t stream)
{
    constexpr int layout = fused_kv_layout::strided_fp8_rows;
    auto launch = [&]<bool Ordered, VPrefetch Prefetch = VPrefetch::Off>() {
        fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<true,
                                                        layout,
                                                        true,
                                                        false,
                                                        true,
                                                        64,
                                                        true,
                                                        WidePositions,
                                                        Ordered,
                                                        false, // SplitTail
                                                        256,
                                                        4,
                                                        Prefetch>
            <<<args.tokens, 256, 0, stream>>>(args);
    };
    if(args.tokens == 768)
        launch.template operator()<true>();
    else if(args.tokens >= 265 && args.tokens <= 512)
        launch.template operator()<false, VPrefetch::Always>();
    else
        launch.template operator()<false>();
}

template <int Bulk, int Splits, bool WidePositions>
static void launch_h64_split_tail_main(const FusedNormRopeAttnRopeCastArgs& args, hipStream_t stream)
{
    constexpr int layout = fused_kv_layout::strided_fp8_rows;
    const int blocks = Bulk + (args.tokens - Bulk) * Splits;
    fused_norm_rope_attn_rope_cast_fp8_qk_decode_64<
        true, layout, true, false, true, 64, true, WidePositions, false, true, Bulk, Splits>
        <<<blocks, 256, 0, stream>>>(args);
}

template <int Bulk, int Splits>
static hipError_t launch_split_tail_for_bulk(const FusedNormRopeAttnRopeCastArgs& args,
                                             hipStream_t stream)
{
    if(args.positions64)
        launch_h64_split_tail_main<Bulk, Splits, true>(args, stream);
    else
        launch_h64_split_tail_main<Bulk, Splits, false>(args, stream);
    const auto status = hipGetLastError();
    return status == hipSuccess ? reduce_h64_split_tail(args, stream) : status;
}

hipError_t launch_h64_split_tail(const FusedNormRopeAttnRopeCastArgs& args, hipStream_t stream)
{
    if(args.tokens <= 264)
        return launch_split_tail_for_bulk<256, 4>(args, stream);
    switch(args.num_splits)
    {
    case 8: return launch_split_tail_for_bulk<512, 8>(args, stream);
    case 4: return launch_split_tail_for_bulk<512, 4>(args, stream);
    case 2: return launch_split_tail_for_bulk<512, 2>(args, stream);
    default: return hipErrorInvalidValue;
    }
}

hipError_t launch_h64_separate_kv32(const FusedNormRopeAttnRopeCastArgs& args, hipStream_t stream)
{
    if(args.positions64)
        launch_h64_separate<true>(args, stream);
    else
        launch_h64_separate<false>(args, stream);
    return hipGetLastError();
}

hipError_t launch_fused_norm_rope_attn_rope_cast(const FusedNormRopeAttnRopeCastArgs* args,
                                                 int apply_q_rope,
                                                 hipStream_t stream)
{
    switch(args->cache.layout)
    {
    case fused_kv_layout::strided_fp8_rows:
        // Capacities are host metadata; single-source requests keep their original
        // kernel.
        if(args->prefix_capacity > 0 && args->extend_capacity > 0)
            return launch_attention_for_kv_layout<fused_kv_layout::strided_fp8_rows, true>(
                args, apply_q_rope, stream);
        return launch_attention_for_kv_layout<fused_kv_layout::strided_fp8_rows>(
            args, apply_q_rope, stream);
    case fused_kv_layout::contiguous_bf16_rows:
        return launch_attention_for_kv_layout<fused_kv_layout::contiguous_bf16_rows>(
            args, apply_q_rope, stream); // Contiguous BF16 rows.
    default: return hipErrorInvalidValue;
    }
}
