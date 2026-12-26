// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// Group-32 MXFP8 store of BF16 values: E8M0 scale per 32 elements, E4M3 codes.
// Shared by the Mega-MHC MXFP8 epilogue (mega_mhc.cu) and the MXFP8 output of
// act_and_mul_kernel (activation_kernels.cu, silu_and_mul_mxfp8).
//
// Each lane holds eight consecutive BF16 values; a group of 32 is four lanes:
// adjacent lanes (LANE_STRIDE == 1) or lanes 16 apart (LANE_STRIDE == 16).
// All lanes of a group must call this together.
//
//   FLOOR_1E30 == false (default):
//     amax     = max(|v|, kAmaxFloor) over the group (read from the BF16 bits)
//     exponent = E8M0 of ceil_pow2(amax / 448), clamped to [1, 254]
//     code     = E4M3 RNE of v / 2^(exponent - 127) (cvt_scalef32_pk_fp8_bf16)
//   FLOOR_1E30 == true:
//     amax     = max(|v|, 1e-30f) over the group (read from the BF16 bits)
//     exponent = E8M0 of ceil_pow2(amax / 448), clamped to [0, 254]
//     code     = E4M3 RNE of clamp(v / 2^(exponent - 127), -448, 448)
//
// gfx950 only: other targets compile this to nothing, so the host side must
// check the arch before launching a kernel that relies on it.

#include "aiter_opus_plus.h"
#include "opus/opus.hpp"
#include "quant_amax_floor.h"

namespace aiter {

// Stores lane values `v` (columns i..i+7 of a row of `elements` columns) as
// codes[i..i+7] and, from the lane that owns the start of the group, the
// exponent at scales[i / 32]. The other lanes aim their exponent store at
// scales[elements / 32], which the buffer bounds discard without divergent EXEC.
template <int LANE_STRIDE = 1, bool FLOOR_1E30 = false>
__device__ __forceinline__ void store_mxfp8_group32(opus::gmem<uint8_t>& codes,
                                                    opus::gmem<uint8_t>& scales,
                                                    opus::vector_t<opus::bf16_t, 8> v,
                                                    int i,
                                                    int elements)
{
    static_assert(LANE_STRIDE == 1 || LANE_STRIDE == 16, "a group is 4 lanes, 1 or 16 apart");
#if defined(__gfx950__)
    // Quantize the rounded BF16 values, matching FlyDSL ue8m0_quant.
    // Reinterpret their bits so the compiler cannot bypass that rounding.
    using u32x4                = opus::vector_t<unsigned, 4>;
    const auto words           = __builtin_bit_cast(u32x4, v);
    constexpr float amax_floor = FLOOR_1E30 ? 1e-30f : kAmaxFloor;
    constexpr int min_exponent = FLOOR_1E30 ? 0 : 1;
    float amax                 = amax_floor;
#pragma unroll
    for(int k = 0; k < 4; ++k)
    {
        amax = fmaxf(amax, __uint_as_float((words[k] & 0x7fff) << 16));
        amax = fmaxf(amax, __uint_as_float(words[k] & 0x7fff0000));
    }
    if constexpr(LANE_STRIDE == 16)
    {
        amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
        amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
    }
    else
    {
        amax = fmaxf(
            amax,
            __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0xb1, 15, 15, false)));
        amax = fmaxf(
            amax,
            __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(amax), 0x4e, 15, 15, false)));
    }
    const unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
    const int exponent  = min(max(static_cast<int>((bits + 0x7fffff) >> 23), min_exponent), 254);
    opus::vector_t<unsigned, 2> packed;
    if constexpr(FLOOR_1E30)
    {
        // Match _mxfp8_quant_rows_kernel: clamp(x / scale, -448, 448).to(E4M3FN).
        // Explicit RN multiplies avoid -ffast-math reassociating (f * 0.5f) * 2^-126
        // into subnormal 2^-127, which FTZ would flush to zero.
        const bool is_max_exp = (exponent == 254);
        const float inv_scale =
            is_max_exp ? __uint_as_float(0x00800000u)
                       : __uint_as_float(static_cast<uint32_t>(254 - exponent) << 23);
        auto clamp_scaled = [&](unsigned bf16_shifted) -> float {
            const float f      = __uint_as_float(bf16_shifted);
            const float scaled = __fmul_rn(is_max_exp ? __fmul_rn(f, 0.5f) : f, inv_scale);
            // fmed3(-448, x, 448) maps +Inf->+448, -Inf->-448, NaN->-448 (matching Triton).
            return __builtin_amdgcn_fmed3f(-448.0f, scaled, 448.0f);
        };
#pragma unroll
        for(int d = 0; d < 2; ++d)
        {
            const unsigned lo   = words[2 * d], hi = words[2 * d + 1];
            const float a0      = clamp_scaled(lo << 16);
            const float a1      = clamp_scaled(lo & 0xffff0000u);
            const float b0      = clamp_scaled(hi << 16);
            const float b1      = clamp_scaled(hi & 0xffff0000u);
            const unsigned p_lo = __builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, 0, false) & 0xffffu;
            const unsigned p_hi = __builtin_amdgcn_cvt_pk_fp8_f32(b0, b1, 0, false) & 0xffffu;
            packed[d]           = p_lo | (p_hi << 16);
        }
    }
    else
    {
        const float scale = __uint_as_float(exponent << 23);
        using bf16x2      = __bf16 __attribute__((ext_vector_type(2)));
        using i16x2       = short __attribute__((ext_vector_type(2)));
#pragma unroll
        for(int d = 0; d < 2; ++d)
        {
            i16x2 pair{};
            // Materialize scalars: HIP Clang can miscompile bit_cast directly
            // on an ext_vector subscript by using the first element instead.
            const unsigned lo = words[2 * d], hi = words[2 * d + 1];
            pair = __builtin_amdgcn_cvt_scalef32_pk_fp8_bf16(
                pair, __builtin_bit_cast(bf16x2, lo), scale, false);
            pair = __builtin_amdgcn_cvt_scalef32_pk_fp8_bf16(
                pair, __builtin_bit_cast(bf16x2, hi), scale, true);
            packed[d] = __builtin_bit_cast(unsigned, pair);
        }
    }
    const auto bytes = __builtin_bit_cast(opus::vector_t<uint8_t, 8>, packed);
    // Temporal stores keep q/scale available to the following GEMM.
    store_vector_nbytes<uint8_t, uint8_t, 8, 8>(codes, bytes, i);
    opus::vector_t<uint8_t, 1> e;
    e[0] = exponent;
    store_vector_nbytes<uint8_t, uint8_t, 1, 1>(scales, e, i % 32 == 0 ? i / 32 : elements / 32);
#endif
}

} // namespace aiter
