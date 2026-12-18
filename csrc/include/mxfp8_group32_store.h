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
//   amax     = max(|v|, kAmaxFloor) over the group (read from the BF16 bits)
//   exponent = E8M0 of ceil_pow2(amax / 448), clamped to [1, 254]
//   code     = E4M3 RNE of v / 2^(exponent - 127)
//              (gfx950: cvt_scalef32_pk_fp8_bf16; gfx1250: cvt_scalef32_pk8_fp8_bf16)
//
// gfx950 and gfx1250 (LANE_STRIDE == 1 only on wave32): other targets compile
// this to nothing, so the host side must check the arch before launching a
// kernel that relies on it.

#include "aiter_opus_plus.h"
#include "opus/opus.hpp"
#include "quant_amax_floor.h"

namespace aiter {

// Stores lane values `v` (columns i..i+7 of a row of `elements` columns) as
// codes[i..i+7] and, from the lane that owns the start of the group, the
// exponent at scales[i / 32]. The other lanes aim their exponent store at
// scales[elements / 32], which the buffer bounds discard without divergent EXEC.
template <int LANE_STRIDE = 1>
__device__ __forceinline__ void store_mxfp8_group32(opus::gmem<uint8_t>& codes,
                                                    opus::gmem<uint8_t>& scales,
                                                    opus::vector_t<opus::bf16_t, 8> v,
                                                    int i,
                                                    int elements)
{
    static_assert(LANE_STRIDE == 1 || LANE_STRIDE == 16, "a group is 4 lanes, 1 or 16 apart");
#if defined(__gfx950__) || defined(__gfx1250__) || defined(__gfx1250_strict__)
#if defined(__gfx950__)
    constexpr bool kIsGfx950 = true;
#else
    constexpr bool kIsGfx950 = false;
#endif
    // Wave32 has only two lanes 16 apart, so LANE_STRIDE == 16 is gfx950-only
    // (mega_mhc.cu instantiates it for all build targets but never launches it on gfx1250).
    if constexpr(LANE_STRIDE == 16 && !kIsGfx950)
    {
        return;
    }
    else
    {
        // Quantize the rounded BF16 values, matching FlyDSL ue8m0_quant.
        // Reinterpret their bits so the compiler cannot bypass that rounding.
        using u32x4      = opus::vector_t<unsigned, 4>;
        const auto words = __builtin_bit_cast(u32x4, v);
        float amax       = kAmaxFloor;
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
            amax = fmaxf(amax,
                         __int_as_float(
                             __builtin_amdgcn_mov_dpp(__float_as_int(amax), 0xb1, 15, 15, false)));
            amax = fmaxf(amax,
                         __int_as_float(
                             __builtin_amdgcn_mov_dpp(__float_as_int(amax), 0x4e, 15, 15, false)));
        }
        const unsigned bits = __float_as_uint(amax * (1.0f / 448.0f));
        const int exponent  = min(max(static_cast<int>((bits + 0x7fffff) >> 23), 1), 254);
        const float scale   = __uint_as_float(exponent << 23);
        opus::vector_t<unsigned, 2> packed;
#if defined(__gfx950__)
        using bf16x2 = __bf16 __attribute__((ext_vector_type(2)));
        using i16x2  = short __attribute__((ext_vector_type(2)));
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
#else
        // gfx1250: convert all eight BF16 values in one v_cvt_scalef32_pk8_fp8_bf16.
        using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
        packed =
            __builtin_amdgcn_cvt_scalef32_pk8_fp8_bf16(__builtin_bit_cast(bf16x8, words), scale);
#endif
        const auto bytes = __builtin_bit_cast(opus::vector_t<uint8_t, 8>, packed);
        // Temporal stores keep q/scale available to the following GEMM.
        store_vector_nbytes<uint8_t, uint8_t, 8, 8>(codes, bytes, i);
        opus::vector_t<uint8_t, 1> e;
        e[0] = exponent;
        store_vector_nbytes<uint8_t, uint8_t, 1, 1>(
            scales, e, i % 32 == 0 ? i / 32 : elements / 32);
    }
#endif
}

} // namespace aiter
