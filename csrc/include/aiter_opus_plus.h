// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "hip_reduce.h"
#include "opus/opus.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

namespace aiter {
using namespace opus;
#define RT 0
#define GROUP_NT 3

using index_t = int;

/////////////////////////////////////////////////////////////////////////////////////////////////////////
// scaled type conversion: v_pk_mul_f32 + v_med3_f32 + v_cvt_pk_{fp8,bf8}_f32
// Identical ISA to ck_tile::vec_convert for performance parity

OPUS_D fp32x2_t pk_mul_f32(fp32x2_t a, fp32x2_t b)
{
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || \
    defined(__gfx950__)
    // CDNA-family archs have `v_pk_mul_f32`; keep the asm form so the
    // packed instruction is guaranteed (compiler auto-vectorization is
    // best-effort).
    fp32x2_t c;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(c) : "v"(a), "v"(b));
    return c;
#else
    // RDNA archs (gfx10xx and later) and host: no `v_pk_mul_f32` in the
    // ISA, so fall back to the portable element-wise form. Compiler
    // emits two `v_mul_f32` on RDNA.
    return fp32x2_t{a[0] * b[0], a[1] * b[1]};
#endif
}

// fp32x2 -> fp8x2 with scale + saturation clamp (E4M3)
// ISA: v_pk_mul_f32 + v_med3_f32 x2 + v_cvt_pk_fp8_f32
template <typename S, std::enable_if_t<std::is_same_v<S, fp32x2_t>, bool> = true>
OPUS_D decltype(auto) fp32_to_fp8_scaled_x2(const S& s, float inverted_scale)
{
    fp32x2_t tmp = pk_mul_f32(s, fp32x2_t{inverted_scale, inverted_scale});
#if defined(__gfx942__)
    constexpr float hi = 240.0f, lo = -240.0f;
#else
    constexpr float hi = 448.0f, lo = -448.0f;
#endif
    float a = tmp[0], b = tmp[1];
#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1200__) || \
    defined(__gfx1201__) || defined(__gfx1250__) || defined(__gfx1250_strict__)
    int w;
    asm volatile("v_med3_f32 %1, %1, %3, %4\n"
                 "v_med3_f32 %2, %2, %3, %4\n"
                 "v_cvt_pk_fp8_f32 %0, %1, %2"
                 : "=v"(w), "+v"(a), "+v"(b)
                 : "v"(lo), "v"(hi));
    return __builtin_bit_cast(fp8x2_t, static_cast<int16_t>(w));
#else
    // Arches without packed fp8-cvt (RDNA3/3.5, host): compile-only stub.
    // fp8 KV-cache is unused on these arches; never executed at runtime.
    (void)a; (void)b; (void)lo; (void)hi; return fp8x2_t{};
#endif
}

// The power of two that divides by `scale`, a normal power of two, as an ldexp exponent.
// Its reciprocal can be the fp32 denormal 2^-127 (scale 2^127, the MXFP8 Inf-group
// scale), which -fgpu-flush-denormals-to-zero turns into 0; ldexp has no such step.
OPUS_D int pow2_div_exponent(float scale)
{
    const uint32_t bits = __builtin_bit_cast(uint32_t, scale);
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    return 127 - static_cast<int>(exponent);
}

// fp32x2 / scale -> fp8x2, no clamp: NaN and anything past +-max convert to NaN.
// For MX scales, which are powers of two and keep finite values in range.
OPUS_D fp8x2_t fp32_to_fp8_div_x2_noclamp(fp32x2_t s, int div_exponent)
{
    const float a = __builtin_amdgcn_ldexpf(s[0], div_exponent);
    const float b = __builtin_amdgcn_ldexpf(s[1], div_exponent);
#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1200__) || \
    defined(__gfx1201__) || defined(__gfx1250__) || defined(__gfx1250_strict__)
    int w;
    asm volatile("v_cvt_pk_fp8_f32 %0, %1, %2" : "=v"(w) : "v"(a), "v"(b));
    return __builtin_bit_cast(fp8x2_t, static_cast<int16_t>(w));
#else
    (void)a; (void)b; return fp8x2_t{};
#endif
}

template <typename S, std::enable_if_t<std::is_same_v<S, fp32x4_t>, bool> = true>
OPUS_D decltype(auto) fp32_to_fp8_scaled_x4(const S& s, float inverted_scale)
{
    auto lo = fp32_to_fp8_scaled_x2(fp32x2_t{s[0], s[1]}, inverted_scale);
    auto hi = fp32_to_fp8_scaled_x2(fp32x2_t{s[2], s[3]}, inverted_scale);
    return fp8x4_t{lo[0], lo[1], hi[0], hi[1]};
}

// bf16x8 / fp16x8 -> fp8x8 with scalef32 (gfx1250: v_cvt_scalef32_pk8_fp8_{bf16,f16}, 1 instr)
// Scale semantics: result[i] = s[i] / scale. Finite overflow is not saturated.
// The caller's inverted_scale = 1/row_scale, so we pass 1/inverted_scale = row_scale.
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
template <typename S, std::enable_if_t<is_any_of_v<S, bf16x8_t, fp16x8_t>, bool> = true>
OPUS_D decltype(auto) to_fp8_scalef32_x8(const S& s, float scale)
{
    typedef unsigned int __attribute__((ext_vector_type(2))) u2;
    u2 r;
    if constexpr(std::is_same_v<S, bf16x8_t>)
        r = __builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(s, scale);
    else
        r = __builtin_amdgcn_cvt_scalef32_pk8_fp8_f16(s, scale);
    return __builtin_bit_cast(vector_t<fp8_t, 8>, r);
}

// bf16x8 / fp16x8 -> 8 packed fp4 (gfx1250: v_cvt_scalef32_pk8_fp4_{bf16,f16}, 1 instr),
// with the same scale operand as v_cvt_scalef32_pk8_fp4_f32.
template <typename S, std::enable_if_t<is_any_of_v<S, bf16x8_t, fp16x8_t>, bool> = true>
OPUS_D u32_t to_fp4_scalef32_x8(const S& s, float scale)
{
    if constexpr(std::is_same_v<S, bf16x8_t>)
        return __builtin_amdgcn_cvt_scalef32_pk8_fp4_bf16(s, scale);
    else
        return __builtin_amdgcn_cvt_scalef32_pk8_fp4_f16(s, scale);
}
#endif

// fp32x2 -> bf8x2 with scale + saturation clamp (E5M2)
// ISA: v_pk_mul_f32 + v_med3_f32 x2 + v_cvt_pk_bf8_f32
template <typename S, std::enable_if_t<std::is_same_v<S, fp32x2_t>, bool> = true>
OPUS_D decltype(auto) fp32_to_bf8_scaled_x2(const S& s, float inverted_scale)
{
    fp32x2_t tmp       = pk_mul_f32(s, fp32x2_t{inverted_scale, inverted_scale});
    constexpr float hi = 57344.0f, lo = -57344.0f;
    float a = tmp[0], b = tmp[1];
#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1200__) || \
    defined(__gfx1201__) || defined(__gfx1250__) || defined(__gfx1250_strict__)
    int w;
    asm volatile("v_med3_f32 %1, %1, %3, %4\n"
                 "v_med3_f32 %2, %2, %3, %4\n"
                 "v_cvt_pk_bf8_f32 %0, %1, %2"
                 : "=v"(w), "+v"(a), "+v"(b)
                 : "v"(lo), "v"(hi));
    return __builtin_bit_cast(bf8x2_t, static_cast<int16_t>(w));
#else
    (void)a; (void)b; (void)lo; (void)hi; return bf8x2_t{};
#endif
}

template <typename S, std::enable_if_t<std::is_same_v<S, fp32x4_t>, bool> = true>
OPUS_D decltype(auto) fp32_to_bf8_scaled_x4(const S& s, float inverted_scale)
{
    auto lo = fp32_to_bf8_scaled_x2(fp32x2_t{s[0], s[1]}, inverted_scale);
    auto hi = fp32_to_bf8_scaled_x2(fp32x2_t{s[2], s[3]}, inverted_scale);
    return bf8x4_t{lo[0], lo[1], hi[0], hi[1]};
}

// fp32x2 -> i8x2 with scale
// ISA: v_pk_mul_f32 + v_cvt_i32_f32 x2
template <typename S, std::enable_if_t<std::is_same_v<S, fp32x2_t>, bool> = true>
OPUS_D decltype(auto) fp32_to_i8_scaled_x2(const S& s, float inverted_scale)
{
    fp32x2_t tmp = pk_mul_f32(s, fp32x2_t{inverted_scale, inverted_scale});
    return i8x2_t{static_cast<i8_t>(tmp[0]), static_cast<i8_t>(tmp[1])};
}

template <typename S, std::enable_if_t<std::is_same_v<S, fp32x4_t>, bool> = true>
OPUS_D decltype(auto) fp32_to_i8_scaled_x4(const S& s, float inverted_scale)
{
    fp32x2_t tmp0 = pk_mul_f32(fp32x2_t{s[0], s[1]}, fp32x2_t{inverted_scale, inverted_scale});
    fp32x2_t tmp1 = pk_mul_f32(fp32x2_t{s[2], s[3]}, fp32x2_t{inverted_scale, inverted_scale});
    return i8x4_t{static_cast<i8_t>(tmp0[0]),
                  static_cast<i8_t>(tmp0[1]),
                  static_cast<i8_t>(tmp1[0]),
                  static_cast<i8_t>(tmp1[1])};
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////
// fp16x2 -> fp4 with scale (v_cvt_scalef32_pk_fp4_f16, gfx950 only)
// opus.hpp has fp32->fp4 and bf16->fp4 but NOT fp16->fp4
#if defined(__gfx950__)
template <typename S, index_t sel = 0, std::enable_if_t<std::is_same_v<S, fp16x2_t>, bool> = true>
OPUS_D constexpr decltype(auto) fp16_to_fp4_scaled_x2(const S& s, float scale, number<sel> = {})
{
    u32_t w;
    w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(w, s, scale, sel);
    return __builtin_bit_cast(array<fp4_t, 2>, static_cast<u8_t>(w));
}
template <typename S, std::enable_if_t<std::is_same_v<S, fp16x4_t>, bool> = true>
OPUS_D constexpr decltype(auto) fp16_to_fp4_scaled_x4(const S& s, float scale)
{
    u32_t w;
    w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(w, fp16x2_t{s[0], s[1]}, scale, 0);
    w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(w, fp16x2_t{s[2], s[3]}, scale, 1);
    return __builtin_bit_cast(array<fp4_t, 4>, static_cast<u16_t>(w));
}
template <typename S, std::enable_if_t<std::is_same_v<S, fp16x8_t>, bool> = true>
OPUS_D constexpr decltype(auto) fp16_to_fp4_scaled_x8(const S& s, float scale)
{
    u32_t w;
    w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(w, fp16x2_t{s[0], s[1]}, scale, 0);
    w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(w, fp16x2_t{s[2], s[3]}, scale, 1);
    w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(w, fp16x2_t{s[4], s[5]}, scale, 2);
    w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(w, fp16x2_t{s[6], s[7]}, scale, 3);
    return __builtin_bit_cast(array<fp4_t, 8>, w);
}
#else
template <typename S, std::enable_if_t<std::is_same_v<S, fp16x2_t>, bool> = true>
OPUS_D constexpr decltype(auto) fp16_to_fp4_scaled_x2(const S&, float)
{
    return array<fp4_t, 2>{};
}
template <typename S, std::enable_if_t<std::is_same_v<S, fp16x4_t>, bool> = true>
OPUS_D constexpr decltype(auto) fp16_to_fp4_scaled_x4(const S&, float)
{
    return array<fp4_t, 4>{};
}
template <typename S, std::enable_if_t<std::is_same_v<S, fp16x8_t>, bool> = true>
OPUS_D constexpr decltype(auto) fp16_to_fp4_scaled_x8(const S&, float)
{
    return array<fp4_t, 8>{};
}
#endif

// bf16 -> fp4 (bf16x4/x8): each bf16_to_fp4_packed_x2 yields array<fp4_t,2> (2 values / 1 byte); concat into the packed result.
template <typename S, std::enable_if_t<std::is_same_v<S, bf16x4_t>, bool> = true>
OPUS_D constexpr decltype(auto) bf16_to_fp4_scaled_x4(const S& s, float scale)
{
    auto lo = bf16_to_fp4_packed_x2(bf16x2_t{s[0], s[1]}, scale);
    auto hi = bf16_to_fp4_packed_x2(bf16x2_t{s[2], s[3]}, scale);
    return concat_array(lo, hi);   // array<fp4_t,4>
}
template <typename S, std::enable_if_t<std::is_same_v<S, bf16x8_t>, bool> = true>
OPUS_D constexpr decltype(auto) bf16_to_fp4_scaled_x8(const S& s, float scale)
{
    auto a = bf16_to_fp4_packed_x2(bf16x2_t{s[0], s[1]}, scale);
    auto b = bf16_to_fp4_packed_x2(bf16x2_t{s[2], s[3]}, scale);
    auto c = bf16_to_fp4_packed_x2(bf16x2_t{s[4], s[5]}, scale);
    auto d = bf16_to_fp4_packed_x2(bf16x2_t{s[6], s[7]}, scale);
    return concat_array(a, b, c, d);   // array<fp4_t,8>
}

// fp4 -> fp32/bf16/fp16 dequant helpers. Input array<fp4_t,K> holds K packed fp4 values (K/2 bytes).
template <typename S, std::enable_if_t<is_any_of_v<S, fp4_t, array<fp4_t, 2>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp32_scaled_x2(const S& s, float scale)
{
    return fp4_to_fp32_packed_x2(s, scale);
}

template <typename S, std::enable_if_t<std::is_same_v<S, array<fp4_t, 4>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp32_scaled_x4(const S& s, float scale)
{
    return fp4_to_fp32_packed_x4(s, scale);
}

template <typename S, std::enable_if_t<std::is_same_v<S, array<fp4_t, 8>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp32_scaled_x8(const S& s, float scale)
{
    return fp4_to_fp32_packed_x8(s, scale);
}

template <typename S, std::enable_if_t<is_any_of_v<S, fp4_t, array<fp4_t, 2>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_bf16_scaled_x2(const S& s, float scale)
{
#if defined(__gfx950__)
    // s is 1 byte (lone fp4_t or array<fp4_t,2>); bit-cast the whole object, not an indexed proxy.
    u32_t packed = static_cast<u32_t>(__builtin_bit_cast(u8_t, s));
    return __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(packed, scale, 0);
#else
    auto x = fp4_to_fp32_scaled_x2(s, scale);
    return bf16x2_t{static_cast<bf16_t>(x[0]), static_cast<bf16_t>(x[1])};
#endif
}

template <typename S, std::enable_if_t<std::is_same_v<S, array<fp4_t, 4>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_bf16_scaled_x4(const S& s, float scale)
{
    auto lo = fp4_to_bf16_scaled_x2(array<fp4_t, 2>{s[0], s[1]}, scale);
    auto hi = fp4_to_bf16_scaled_x2(array<fp4_t, 2>{s[2], s[3]}, scale);
    return bf16x4_t{lo[0], lo[1], hi[0], hi[1]};
}

template <typename S, std::enable_if_t<std::is_same_v<S, array<fp4_t, 8>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_bf16_scaled_x8(const S& s, float scale)
{
    auto a = fp4_to_bf16_scaled_x2(array<fp4_t, 2>{s[0], s[1]}, scale);
    auto b = fp4_to_bf16_scaled_x2(array<fp4_t, 2>{s[2], s[3]}, scale);
    auto c = fp4_to_bf16_scaled_x2(array<fp4_t, 2>{s[4], s[5]}, scale);
    auto d = fp4_to_bf16_scaled_x2(array<fp4_t, 2>{s[6], s[7]}, scale);
    return bf16x8_t{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

template <typename S, std::enable_if_t<is_any_of_v<S, fp4_t, array<fp4_t, 2>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp16_scaled_x2(const S& s, float scale)
{
    auto x = fp4_to_fp32_scaled_x2(s, scale);
    return fp16x2_t{static_cast<fp16_t>(x[0]), static_cast<fp16_t>(x[1])};
}

template <typename S, std::enable_if_t<std::is_same_v<S, array<fp4_t, 4>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp16_scaled_x4(const S& s, float scale)
{
    auto x = fp4_to_fp32_scaled_x4(s, scale);
    return fp16x4_t{static_cast<fp16_t>(x[0]),
                    static_cast<fp16_t>(x[1]),
                    static_cast<fp16_t>(x[2]),
                    static_cast<fp16_t>(x[3])};
}

template <typename S, std::enable_if_t<std::is_same_v<S, array<fp4_t, 8>>, bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp16_scaled_x8(const S& s, float scale)
{
    auto x = fp4_to_fp32_scaled_x8(s, scale);
    return fp16x8_t{static_cast<fp16_t>(x[0]),
                    static_cast<fp16_t>(x[1]),
                    static_cast<fp16_t>(x[2]),
                    static_cast<fp16_t>(x[3]),
                    static_cast<fp16_t>(x[4]),
                    static_cast<fp16_t>(x[5]),
                    static_cast<fp16_t>(x[6]),
                    static_cast<fp16_t>(x[7])};
}

template <typename S,
          std::enable_if_t<is_array_v<S> && std::is_same_v<get_value_t<S>, fp4_t> &&
                               !is_any_of_v<S, array<fp4_t, 2>, array<fp4_t, 4>, array<fp4_t, 8>>,
                           bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp32_scaled(const S& s, float scale)
{
    constexpr index_t N = size<S>();   // logical fp4 value count
    static_assert(N % 2 == 0, "fp4 dequant processes 2 values at a time");
    vector_t<fp32_t, N> out;
    static_for<N / 2>([&](auto i) {
        auto x = fp4_to_fp32_scaled_x2(array<fp4_t, 2>{s[i.value * 2], s[i.value * 2 + 1]}, scale);
        out[i.value * 2] = x[0];
        out[i.value * 2 + 1] = x[1];
    });
    return out;
}

template <typename S,
          std::enable_if_t<is_array_v<S> && std::is_same_v<get_value_t<S>, fp4_t> &&
                               !is_any_of_v<S, array<fp4_t, 2>, array<fp4_t, 4>, array<fp4_t, 8>>,
                           bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_bf16_scaled(const S& s, float scale)
{
    constexpr index_t N = size<S>();   // logical fp4 value count
    static_assert(N % 2 == 0, "fp4 dequant processes 2 values at a time");
    vector_t<bf16_t, N> out;
    static_for<N / 2>([&](auto i) {
        auto x = fp4_to_bf16_scaled_x2(array<fp4_t, 2>{s[i.value * 2], s[i.value * 2 + 1]}, scale);
        out[i.value * 2] = x[0];
        out[i.value * 2 + 1] = x[1];
    });
    return out;
}

template <typename S,
          std::enable_if_t<is_array_v<S> && std::is_same_v<get_value_t<S>, fp4_t> &&
                               !is_any_of_v<S, array<fp4_t, 2>, array<fp4_t, 4>, array<fp4_t, 8>>,
                           bool> = true>
OPUS_D constexpr decltype(auto) fp4_to_fp16_scaled(const S& s, float scale)
{
    constexpr index_t N = size<S>();   // logical fp4 value count
    static_assert(N % 2 == 0, "fp4 dequant processes 2 values at a time");
    vector_t<fp16_t, N> out;
    static_for<N / 2>([&](auto i) {
        auto x = fp4_to_fp16_scaled_x2(array<fp4_t, 2>{s[i.value * 2], s[i.value * 2 + 1]}, scale);
        out[i.value * 2] = x[0];
        out[i.value * 2 + 1] = x[1];
    });
    return out;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////
// scaled_cast: type conversion with scale multiplication (ck_tile::vec_convert equivalent)
// Usage: aiter::scaled_cast<fp8_t>(fp32_vec, inverted_scale)

// --- 8-bit targets (fp8, bf8, i8): fp32 source x2/x4 ---
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x2_t> && std::is_same_v<D, fp8_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_fp8_scaled_x2(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x2_t> && std::is_same_v<D, bf8_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_bf8_scaled_x2(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x2_t> && std::is_same_v<D, i8_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_i8_scaled_x2(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x4_t> && std::is_same_v<D, fp8_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_fp8_scaled_x4(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x4_t> && std::is_same_v<D, bf8_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_bf8_scaled_x4(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x4_t> && std::is_same_v<D, i8_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_i8_scaled_x4(s, inverted_scale);
}

// --- fp4 target: fp32 source (delegates to opus cast<fp4_t>) ---
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x2_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_fp4_packed_x2(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x4_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_fp4_packed_x4(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp32x8_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp32_to_fp4_packed_x8(s, inverted_scale);
}

// --- fp4 target: bf16 source ---
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, bf16x2_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return bf16_to_fp4_packed_x2(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, bf16x4_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return bf16_to_fp4_scaled_x4(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, bf16x8_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return bf16_to_fp4_scaled_x8(s, inverted_scale);
}

// --- fp4 target: fp16 source ---
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp16x2_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp16_to_fp4_scaled_x2(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp16x4_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp16_to_fp4_scaled_x4(s, inverted_scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, fp16x8_t> && std::is_same_v<D, fp4_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    return fp16_to_fp4_scaled_x8(s, inverted_scale);
}

// --- fp4 source: dequant to fp32 ---
template <typename D,
          typename S,
          std::enable_if_t<is_any_of_v<S, fp4_t, array<fp4_t, 2>> && std::is_same_v<D, fp32_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp32_scaled_x2(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, array<fp4_t, 4>> && std::is_same_v<D, fp32_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp32_scaled_x4(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, array<fp4_t, 8>> && std::is_same_v<D, fp32_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp32_scaled_x8(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<is_array_v<S> && std::is_same_v<get_value_t<S>, fp4_t> &&
                               !is_any_of_v<S, array<fp4_t, 2>, array<fp4_t, 4>, array<fp4_t, 8>> &&
                               std::is_same_v<D, fp32_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp32_scaled(s, scale);
}

// --- fp4 source: dequant to bf16 ---
template <typename D,
          typename S,
          std::enable_if_t<is_any_of_v<S, fp4_t, array<fp4_t, 2>> && std::is_same_v<D, bf16_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_bf16_scaled_x2(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, array<fp4_t, 4>> && std::is_same_v<D, bf16_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_bf16_scaled_x4(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, array<fp4_t, 8>> && std::is_same_v<D, bf16_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_bf16_scaled_x8(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<is_array_v<S> && std::is_same_v<get_value_t<S>, fp4_t> &&
                               !is_any_of_v<S, array<fp4_t, 2>, array<fp4_t, 4>, array<fp4_t, 8>> &&
                               std::is_same_v<D, bf16_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_bf16_scaled(s, scale);
}

// --- fp4 source: dequant to fp16 ---
template <typename D,
          typename S,
          std::enable_if_t<is_any_of_v<S, fp4_t, array<fp4_t, 2>> && std::is_same_v<D, fp16_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp16_scaled_x2(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, array<fp4_t, 4>> && std::is_same_v<D, fp16_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp16_scaled_x4(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<std::is_same_v<S, array<fp4_t, 8>> && std::is_same_v<D, fp16_t>, bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp16_scaled_x8(s, scale);
}
template <typename D,
          typename S,
          std::enable_if_t<is_array_v<S> && std::is_same_v<get_value_t<S>, fp4_t> &&
                               !is_any_of_v<S, array<fp4_t, 2>, array<fp4_t, 4>, array<fp4_t, 8>> &&
                               std::is_same_v<D, fp16_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float scale)
{
    return fp4_to_fp16_scaled(s, scale);
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////
// auto-fold: build flat output vector using x2 primitives in a loop

// 8-bit targets (fp8, bf8, i8): any fp32 vector size via x2 loop
template <typename D,
          typename S,
          std::enable_if_t<is_vector_v<S> && std::is_same_v<get_value_t<S>, fp32_t> &&
                               !is_any_of_v<S, fp32x2_t, fp32x4_t> &&
                               (std::is_same_v<D, fp8_t> || std::is_same_v<D, bf8_t> ||
                                std::is_same_v<D, i8_t>),
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    constexpr index_t N = size<S>();
    static_assert(N % 2 == 0);
    vector_t<D, N> out;
    static_for<N / 2>([&](auto i) {
        auto pair = scaled_cast<D>(fp32x2_t{s[i.value * 2], s[i.value * 2 + 1]}, inverted_scale);
        out[i.value * 2]     = pair[0];
        out[i.value * 2 + 1] = pair[1];
    });
    return out;
}

// two-hop: non-fp32 source -> convert to fp32 via static_cast -> scaled_cast to 8-bit target
// Uses static_cast<float> instead of opus::cast to handle _Float16/__fp16 mismatch
template <typename D,
          typename S,
          std::enable_if_t<is_vector_v<S> && !std::is_same_v<get_value_t<S>, fp32_t> &&
                               (std::is_same_v<D, fp8_t> || std::is_same_v<D, bf8_t> ||
                                std::is_same_v<D, i8_t>),
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    constexpr index_t N = size<S>();
    vector_t<fp32_t, N> fp32_vec;
    static_for<N>([&](auto i) { fp32_vec[i.value] = static_cast<float>(s[i.value]); });
    return scaled_cast<D>(fp32_vec, inverted_scale);
}

// scaled_cast_div: same conversion, but `scale` is the DIVISOR (row scale) rather than
// its reciprocal.
//
// CALLER CONTRACT: `scale` MUST be an exact power of two. On gfx1250 this lowers to
// v_cvt_scalef32_pk8_fp8_bf16, whose scale operand is an MX E8M0 factor: the hardware
// reads only the 8 exponent bits and DISCARDS the mantissa. Passing a general fp32 scale
// silently quantizes it down to the enclosing power of two -- e.g. 0.006975 is applied as
// 2^-8, a 1.79x error, which overflows the large codes to NaN. Only the e8m0 quant path
// (where the row scale is ceil_pow2 by construction) may use this.
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
template <typename D,
          typename S,
          std::enable_if_t<is_vector_v<S> && is_any_of_v<get_value_t<S>, bf16_t, fp16_t> &&
                               std::is_same_v<D, fp8_t> && (size<S>() % 8 == 0),
                           bool> = true>
OPUS_D decltype(auto) scaled_cast_div(const S& s, float scale)
{
    constexpr index_t N = size<S>();
    vector_t<fp8_t, N> out;
    static_for<N / 8>([&](auto i) {
        vector_t<get_value_t<S>, 8> chunk;
        static_for<8>([&](auto j) { chunk[j.value] = s[i.value * 8 + j.value]; });
        auto pk = to_fp8_scalef32_x8(chunk, scale);
        static_for<8>([&](auto j) { out[i.value * 8 + j.value] = pk[j.value]; });
    });
    return out;
}
#endif

// Fallback: no hardware divide-by-scale convert for this type/arch. The division is an
// ldexp, not a multiply by 1 / scale; see pow2_div_exponent.
template <typename D,
          typename S,
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
          std::enable_if_t<!(is_vector_v<S> && is_any_of_v<get_value_t<S>, bf16_t, fp16_t> &&
                             std::is_same_v<D, fp8_t> && (size<S>() % 8 == 0)),
                           bool> = true>
#else
          bool = true>
#endif
OPUS_D decltype(auto) scaled_cast_div(const S& s, float scale)
{
    constexpr index_t N = size<S>();
    const int e         = pow2_div_exponent(scale);
    vector_t<fp32_t, N> divided;
    static_for<N>([&](auto i) {
        divided[i.value] = __builtin_amdgcn_ldexpf(static_cast<float>(s[i.value]), e);
    });
    return scaled_cast<D>(divided, 1.0f);
}

// fp8 s / scale without the +-max clamp, `scale` a power of two; see
// fp32_to_fp8_div_x2_noclamp.
template <typename S>
OPUS_D decltype(auto) scaled_cast_fp8_noclamp_div(const S& s, float scale)
{
    constexpr index_t N = size<S>();
    static_assert(N % 2 == 0);
    const int e = pow2_div_exponent(scale);
    vector_t<fp8_t, N> out;
    static_for<N / 2>([&](auto i) {
        auto pair = fp32_to_fp8_div_x2_noclamp(
            fp32x2_t{static_cast<float>(s[i.value * 2]), static_cast<float>(s[i.value * 2 + 1])},
            e);
        out[i.value * 2]     = pair[0];
        out[i.value * 2 + 1] = pair[1];
    });
    return out;
}

// fp4 target: any fp32 vector size via x2 loop
template <
    typename D,
    typename S,
    std::enable_if_t<is_vector_v<S> && std::is_same_v<get_value_t<S>, fp32_t> &&
                         !is_any_of_v<S, fp32x2_t, fp32x4_t, fp32x8_t> && std::is_same_v<D, fp4_t>,
                     bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    constexpr index_t N = size<S>();   // fp32 count == produced fp4 value count
    static_assert(N % 2 == 0);
    array<fp4_t, N> out;   // packed: N values in N/2 bytes
    static_for<N / 2>([&](auto i) {
        auto packed          = scaled_cast<D>(fp32x2_t{s[i.value * 2], s[i.value * 2 + 1]}, inverted_scale); // array<fp4_t,2>
        out[i.value * 2]     = packed[0];
        out[i.value * 2 + 1] = packed[1];
    });
    return out;
}

// fp4 target: non-fp32 source -> convert to fp32 via static_cast -> scaled_cast to fp4
template <typename D,
          typename S,
          std::enable_if_t<
              is_vector_v<S> && !std::is_same_v<get_value_t<S>, fp32_t> &&
                  !is_any_of_v<S, bf16x2_t, bf16x4_t, bf16x8_t, fp16x2_t, fp16x4_t, fp16x8_t> &&
                  std::is_same_v<D, fp4_t>,
              bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    constexpr index_t N = size<S>();
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    // Eight values per convert straight from bf16/fp16, instead of widening to fp32 and
    // converting two at a time.
    if constexpr(is_any_of_v<get_value_t<S>, bf16_t, fp16_t> && N % 8 == 0)
    {
        vector_t<u32_t, N / 8> words;
        static_for<N / 8>([&](auto i) {
            vector_t<get_value_t<S>, 8> chunk;
            static_for<8>([&](auto j) { chunk[j.value] = s[i.value * 8 + j.value]; });
            words[i.value] = to_fp4_scalef32_x8(chunk, inverted_scale);
        });
        return __builtin_bit_cast(array<fp4_t, N>, words);
    }
    else
#endif
    {
        vector_t<fp32_t, N> fp32_vec;
        static_for<N>([&](auto i) { fp32_vec[i.value] = static_cast<float>(s[i.value]); });
        return scaled_cast<D>(fp32_vec, inverted_scale);
    }
}

// general fallback: fp32 source -> any non-quantized target with scale
template <typename D,
          typename S,
          std::enable_if_t<is_vector_v<S> && std::is_same_v<get_value_t<S>, fp32_t> &&
                               !is_any_of_v<D, fp8_t, bf8_t, i8_t, fp4_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    constexpr index_t N = size<S>();
    S tmp;
    static_for<N>([&](auto i) { tmp[i.value] = s[i.value] * inverted_scale; });
    if constexpr(std::is_same_v<D, fp32_t>)
    {
        return tmp;
    }
    else
    {
        return cast<D>(tmp);
    }
}

// general fallback: non-fp32 source -> any non-quantized target with scale (two-hop via fp32)
template <typename D,
          typename S,
          std::enable_if_t<is_vector_v<S> && !std::is_same_v<get_value_t<S>, fp32_t> &&
                               !is_any_of_v<D, fp8_t, bf8_t, i8_t, fp4_t>,
                           bool> = true>
OPUS_D decltype(auto) scaled_cast(const S& s, float inverted_scale)
{
    constexpr index_t N = size<S>();
    vector_t<fp32_t, N> fp32_vec;
    static_for<N>([&](auto i) { fp32_vec[i.value] = static_cast<float>(s[i.value]); });
    return scaled_cast<D>(fp32_vec, inverted_scale);
}

// Load a large vector (vec_size elements of type T) from gmem buffer in chunks.
// Each chunk issues one buffer_load instruction of chunk_bytes bytes (4/8/16 ->
// dword/dwordx2/dwordx4). Total loads = vec_size * sizeof(T) / chunk_bytes.
//
// interleave=false: chunks are contiguous in GMEM.
//   GMEM layout (per thread):
//     base + row_offset
//     |<-- chunk_bytes -->|<-- chunk_bytes -->|<-- chunk_bytes -->|<-- chunk_bytes -->|
//     [     chunk 0      ][     chunk 1      ][     chunk 2      ][     chunk 3      ]
//
// interleave=true: chunks are strided by interleave_thread_size * chunk_bytes in GMEM.
//   GMEM layout (thread 0 loads marked with *, other threads fill the gaps):
//     base + row_offset
//     |<- chunk_bytes ->|<- (interleave_thread_size-1)*chunk_bytes gap ->|<- chunk_bytes ->|...
//     [ *chunk 0 (t0)* ][ chunk 0 (t1) ]...[ chunk 0 (tN-1) ]         [ *chunk 1 (t0)* ]...
//
//   Each thread's chunks are interleaved with other threads' data,
//   stride = interleave_thread_size * chunk_bytes bytes between chunks.
//
// Example: T=bf16(2B), vec_size=32, chunk_bytes=16, interleave_thread_size=256
//   total = 64B -> 4x buffer_load_dwordx4, each loading 8 bf16 elements.
//   interleave stride = 256 * 16 = 4096 bytes between chunks.
template <typename T,
          int vec_size,
          int chunk_bytes,
          int aux                    = 0,
          bool interleave            = false,
          int interleave_thread_size = WARP_SIZE>
__device__ opus::vector_t<T, vec_size> load_vector_nbytes(opus::gmem<T>& buffer, int row_offset)
{
    static_assert(vec_size * sizeof(T) % chunk_bytes == 0,
                  "vec_size * sizeof(T) must be a multiple of chunk_bytes");
    static constexpr index_t num_chunks   = vec_size * sizeof(T) / chunk_bytes;
    constexpr index_t chunk_size_elements = chunk_bytes / sizeof(T);
    constexpr index_t interleave_bytes    = interleave_thread_size * chunk_bytes;

    opus::vector_t<T, vec_size> result;
    T* result_ptr = reinterpret_cast<T*>(&result);

    opus::static_for<num_chunks>([&](auto i) {
        constexpr index_t chunk_offset_bytes =
            interleave ? i.value * interleave_bytes : i.value * chunk_bytes;
        constexpr index_t chunk_offset_elements = chunk_offset_bytes / sizeof(T);

        opus::vector_t<T, chunk_size_elements>* chunk_ptr =
            reinterpret_cast<opus::vector_t<T, chunk_size_elements>*>(
                result_ptr + i.value * chunk_size_elements);
        *chunk_ptr =
            load<chunk_size_elements>(buffer, row_offset, chunk_offset_elements, opus::number<aux>{});
    });

    return result;
}

// Store a vector (vec_size elements of DTYPE_I) to gmem buffer in chunks, with optional type
// conversion. Mirror of load_vector_nbytes but for writing. Each chunk issues one buffer_store of
// chunk_bytes bytes.
//
// Template params:
//   T          : buffer element type (storage type in GMEM)
//   DTYPE_I    : input element type in registers (e.g. float)
//   vec_size   : number of input elements
//   chunk_bytes: bytes per buffer_store instruction (4/8/16 -> dword/dwordx2/dwordx4)
//   T_R        : target conversion type before storing (default = T)
//               if T_R != DTYPE_I, data is converted per-chunk before store.
//   interleave : same strided layout as load_vector_nbytes
//                (stride = interleave_thread_size * chunk_bytes)
//
// interleave=false: chunks are contiguous in GMEM.
//   GMEM layout (per thread):
//     base + row_offset
//     |<-- chunk_bytes -->|<-- chunk_bytes -->|<-- chunk_bytes -->|<-- chunk_bytes -->|
//     [     chunk 0      ][     chunk 1      ][     chunk 2      ][     chunk 3      ]
//
// interleave=true: chunks are strided by interleave_thread_size * chunk_bytes in GMEM.
//   GMEM layout (thread 0 stores marked with *, other threads fill the gaps):
//     base + row_offset
//     |<- chunk_bytes ->|<- (interleave_thread_size-1)*chunk_bytes gap ->|<- chunk_bytes ->|...
//     [ *chunk 0 (t0)* ][ chunk 0 (t1) ]...[ chunk 0 (tN-1) ]         [ *chunk 1 (t0)* ]...
//
//   Each thread's chunks are interleaved with other threads' data,
//   stride = interleave_thread_size * chunk_bytes bytes between chunks.
//
// Conversion paths (when T_R != DTYPE_I):
//   - T_R is bf16/fp16: per-element type_convert (scalar loop)
//   - otherwise:        vec_convert with inverted_scale (e.g. float -> fp8/fp4)
// When T_R == DTYPE_I: direct store, no conversion.
template <typename T,
          typename DTYPE_I,
          int vec_size,
          int chunk_bytes,
          int aux                    = 0,
          bool interleave            = false,
          int interleave_thread_size = WARP_SIZE,
          typename T_R               = T,
          bool scale_is_divisor      = false,
          bool fp8_noclamp           = false>
__device__ void store_vector_nbytes(opus::gmem<T>& buffer,
                                    const opus::vector_t<DTYPE_I, vec_size>& vec,
                                    int row_offset,
                                    float inverted_scale = 1.0f)
{
    // Byte accounting uses the logical converted type T_R (fp4 = 4 bits/value); the gmem type T may differ (fp4 stored via a uint8 buffer). sizeof_bits/8 == sizeof for non-packed types, so this is a no-op there.
    static constexpr index_t store_bytes               = vec_size * opus::sizeof_bits<T_R>::value / 8;   // total output bytes
    static_assert(store_bytes % chunk_bytes == 0,
                  "store byte size must be a multiple of chunk_bytes");
    static constexpr index_t num_chunks                = store_bytes / chunk_bytes;
    static constexpr index_t chunk_size_elements       = vec_size / num_chunks;                          // DTYPE_I / T_R values per chunk
    static constexpr index_t store_chunk_size_elements = chunk_bytes * 8 / opus::sizeof_bits<T>::value;  // T elements per chunk_bytes
    static constexpr index_t interleave_bytes          = interleave_thread_size * chunk_bytes;
    const DTYPE_I* vec_ptr                             = reinterpret_cast<const DTYPE_I*>(&vec);
    using chunk_type = opus::vector_t<DTYPE_I, chunk_size_elements>;
    using store_type = opus::vector_t<T, store_chunk_size_elements>;

    opus::static_for<num_chunks>([&](auto i) {
        constexpr index_t chunk_offset_bytes =
            interleave ? i.value * interleave_bytes : i.value * chunk_bytes;
        constexpr index_t chunk_offset_elements = chunk_offset_bytes / sizeof(T);

        const chunk_type* chunk_ptr =
            reinterpret_cast<const chunk_type*>(vec_ptr + i.value * chunk_size_elements);
        if constexpr(!std::is_same_v<T_R, DTYPE_I>)
        {
            if constexpr(std::is_same_v<T_R, opus::bf16_t> || std::is_same_v<T_R, opus::fp16_t>)
            {
                opus::vector_t<T_R, chunk_size_elements> chunk_convert;
                for(int j = 0; j < chunk_size_elements; j++)
                {
                    chunk_convert[j] = opus::cast<T_R>((*chunk_ptr)[j]);
                }
                store_type& chunk_store = reinterpret_cast<store_type&>(chunk_convert);
                store<store_chunk_size_elements>(
                    buffer, chunk_store, row_offset, chunk_offset_elements, opus::number<aux>{});
            }
            else if constexpr(std::is_same_v<T_R, opus::fp4_t>)
            {
                auto chunk_convert      = scaled_cast<T_R>(*chunk_ptr, inverted_scale);
                store_type& chunk_store = reinterpret_cast<store_type&>(chunk_convert);
                store<store_chunk_size_elements>(
                    buffer, chunk_store, row_offset, chunk_offset_elements, opus::number<aux>{});
            }
            else
            {
                opus::vector_t<T_R, chunk_size_elements> chunk_convert;
                if constexpr(fp8_noclamp)
                {
                    static_assert(std::is_same_v<T_R, opus::fp8_t> && scale_is_divisor);
                    chunk_convert = scaled_cast_fp8_noclamp_div(*chunk_ptr, inverted_scale);
                }
                else if constexpr(scale_is_divisor)
                    chunk_convert = scaled_cast_div<T_R>(*chunk_ptr, inverted_scale);
                else
                    chunk_convert = scaled_cast<T_R>(*chunk_ptr, inverted_scale);
                store_type& chunk_store = reinterpret_cast<store_type&>(chunk_convert);
                store<store_chunk_size_elements>(
                    buffer, chunk_store, row_offset, chunk_offset_elements, opus::number<aux>{});
            }
            // Workaround: compiler may not insert s_nop after the last buffer_store, causing a
            // WAR hazard where vdata VGPRs are overwritten before buffer_store finishes reading
            // them.
            asm volatile("s_nop 0");
        }
        else
        {
            const store_type* chunk_store_ptr = reinterpret_cast<const store_type*>(chunk_ptr);
            store<store_chunk_size_elements>(
                buffer, *chunk_store_ptr, row_offset, chunk_offset_elements, opus::number<aux>{});
        }
    });
}

// High-level store API: automatically selects the best chunk_bytes (16/8/4) for
// store_vector_nbytes. Picks the largest chunk size that evenly divides the total store bytes.
//
// When interleave=true, num_repeat controls how many interleaved repeats per thread,
// which affects the effective store size used to choose chunk_bytes.
template <typename T,
          typename DTYPE_I,
          int vec_size,
          int aux                    = 0,
          bool interleave            = false,
          int interleave_thread_size = WARP_SIZE,
          int num_repeat             = 1,
          typename T_R               = T,
          bool scale_is_divisor      = false,
          bool fp8_noclamp           = false>
__device__ void store_vector(opus::gmem<T>& buffer,
                             const opus::vector_t<DTYPE_I, vec_size>& vec,
                             int row_offset,
                             float inverted_scale = 1.0f)
{
    static constexpr int32_t num_store_repeat = interleave ? num_repeat : 1;
    static constexpr index_t store_bytes      = vec_size * opus::sizeof_bits<T_R>::value / 8;   // total output bytes (logical type T_R)
    if constexpr((store_bytes / num_store_repeat) % 16 == 0)
    {
        store_vector_nbytes<T, DTYPE_I, vec_size, 16, aux, interleave, interleave_thread_size, T_R, scale_is_divisor, fp8_noclamp>(
            buffer, vec, row_offset, inverted_scale);
    }
    else if constexpr((store_bytes / num_store_repeat) % 8 == 0)
    {
        store_vector_nbytes<T, DTYPE_I, vec_size, 8, aux, interleave, interleave_thread_size, T_R, scale_is_divisor, fp8_noclamp>(
            buffer, vec, row_offset, inverted_scale);
    }
    else if constexpr((store_bytes / num_store_repeat) % 4 == 0)
    {
        store_vector_nbytes<T, DTYPE_I, vec_size, 4, aux, interleave, interleave_thread_size, T_R, scale_is_divisor, fp8_noclamp>(
            buffer, vec, row_offset, inverted_scale);
    }
    else
    {
        static_assert(false, "vec_size * sizeof(T) must be a multiple of 16, 8, or 4");
    }
}

// Wait until both the regular load queue and the async-load queue have at most
// the given number of outstanding entries. A negative count means "don't wait"
// on that queue: on split-counter archs the corresponding instruction is not
// emitted, and on the combined-vmcnt arch it is treated as 0 in the sum.
// gfx9 only has the combined vmcnt, which covers both, so wait on the sum.
// Other archs (e.g. gfx1250) have split counters, so wait on loadcnt and asynccnt independently.
template <index_t load_cnt, index_t async_load_cnt>
OPUS_D void s_wait_all_loadcnt(number<load_cnt> = {}, number<async_load_cnt> = {})
{
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
    if constexpr(load_cnt >= 0)
        s_wait_loadcnt(number<load_cnt>{});
    if constexpr(async_load_cnt >= 0)
        s_wait_asynccnt(number<async_load_cnt>{});
#else
    constexpr index_t vmcnt = (load_cnt < 0 ? 0 : load_cnt) + (async_load_cnt < 0 ? 0 : async_load_cnt);
    s_waitcnt_vmcnt(number<vmcnt>{});
#endif
}

// Wait until the LDS (shared-memory) queue has at most the given number of
// outstanding entries. A negative count means "don't wait", so no instruction
// is emitted.
// gfx9 routes LDS waits through the combined lgkmcnt; other archs (e.g. gfx1250)
// have a dedicated dscnt counter.
template <index_t ds_cnt>
OPUS_D void s_wait_all_dscnt(number<ds_cnt> = {})
{
    if constexpr(ds_cnt >= 0)
    {
#if defined(__gfx1250__) || defined(__gfx1250_strict__)
        s_wait_dscnt(number<ds_cnt>{});
#else
        s_waitcnt_lgkmcnt(number<ds_cnt>{});
#endif
    }
}

// Helpers of the kernels that hold whole bf16 rows in registers as 16-byte chunks.
namespace row_utils {

using u8x16 = opus::vector_t<uint8_t, 16>;

// the two bf16 of a dword in fp32, and back with round-to-nearest-even on every arch (whatever
// OPUS_FP32_to_BF16_DEFAULT the build sets)
__device__ __forceinline__ opus::fp32x2_t bf16x2_to_f32(uint32_t v)
{
    return opus::cast<opus::fp32_t>(__builtin_bit_cast(opus::bf16x2_t, v));
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2(const opus::fp32x2_t& v)
{
    return __builtin_bit_cast(uint32_t, opus::cast<opus::bf16_t>(v, opus::number<5>{}));
}

#if defined(__gfx942__) || defined(__gfx950__)
// buffer cache-policy bits here: nt = 2, sc1 = 16
constexpr int kLoadNT   = 2;
constexpr int kStoreSC1 = 16;
#else
constexpr int kLoadNT   = RT;
constexpr int kStoreSC1 = RT;
#endif

__device__ __forceinline__ float add_f32(float a, float b) { return a + b; }

// Reductions over WS-lane waves (WS = WARP_SIZE; a smaller WS would split each hardware wave into logical ones).
// wave_sum_last: the sum is valid in the wave's last lane (wave_reduce without the broadcast, as block_reduce uses
// it); wave_bcast: that lane's value in every lane of the wave.
template <int WS>
__device__ __forceinline__ float wave_sum_last(float v)
{
    return wave_reduce<float, decltype(&add_f32), WS, false>(v, add_f32);
}

template <int WS>
__device__ __forceinline__ float wave_bcast(float v, int lane)
{
    if constexpr(WS == WARP_SIZE)
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), lane));
    else
        return aiter_dpp::shuffle(v, lane, WS);
}

// 16-byte buffer load / store at a byte offset: load_vector_nbytes / store_vector_nbytes on a byte gmem, so offsets
// stay in bytes and no scaling is added
__device__ __forceinline__ opus::gmem<uint8_t> make_buf(const void* base, uint32_t bytes)
{
    return opus::make_gmem(static_cast<const uint8_t*>(base), bytes);
}

template <int AUX>
__device__ __forceinline__ opus::u32x4_t load16(opus::gmem<uint8_t>& g, int byte_off)
{
    return __builtin_bit_cast(opus::u32x4_t, (load_vector_nbytes<uint8_t, 16, 16, AUX>(g, byte_off)));
}

template <int AUX>
__device__ __forceinline__ void store16(opus::gmem<uint8_t>& g, int byte_off, const opus::u32x4_t& v)
{
    store_vector_nbytes<uint8_t, uint8_t, 16, 16, AUX>(g, __builtin_bit_cast(u8x16, v), byte_off);
}

} // namespace row_utils

// HIP native type -> opus type mapping
template <typename T> struct hip2opus;
template <> struct hip2opus<float>         { using type = opus::fp32_t; };
template <> struct hip2opus<__half>        { using type = opus::fp16_t; };
template <> struct hip2opus<hip_bfloat16>  { using type = opus::bf16_t; };
template <> struct hip2opus<uint8_t>       { using type = opus::fp8_t; };
template <> struct hip2opus<int8_t>        { using type = opus::i8_t; };
template <> struct hip2opus<int32_t>       { using type = int32_t; };

} // namespace aiter
