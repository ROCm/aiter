// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include "opus/opus.hpp"

namespace opus_a8w4_nt {

enum class Swizzle { Fixed, Workbook, Linear };

// The four 16-lane aligned gfx950 ds_read_b128 phases are not consecutive.
// A uses 128-byte rows and B uses 64-byte rows. The same XOR is applied to
// the global chunk on ingress and the LDS chunk on egress.
template<int Chunks, Swizzle Layout>
__host__ __device__ constexpr int swizzle(int row) {
    static_assert(Chunks == 4 || Chunks == 8);
    if constexpr (Layout == Swizzle::Linear) return 0;
    if constexpr (Chunks == 8) return (row >> 1) & 7;
    return (row >> 2) & (Layout == Swizzle::Fixed ? 2 : 3);
}

constexpr int PhaseStarts[4][4] = {{0, 12, 20, 24}, {32, 44, 52, 56},
                                   {4, 8, 16, 28}, {36, 40, 48, 60}};

template<int Chunks, Swizzle Layout>
constexpr int max_bank_ways() {
    int peak = 0;
    for (const auto& phase : PhaseStarts) {
        for (int part = 0; part < Chunks / 4; ++part) {
            int count[16]{};
            for (int start : phase) {
                for (int lane = start; lane < start + 4; ++lane) {
                    const int row = lane % 16;
                    const int chunk = lane / 16 + 4 * part;
                    const int bank = (row * Chunks + (chunk ^ swizzle<Chunks, Layout>(row))) % 16;
                    if (++count[bank] > peak) peak = count[bank];
                }
            }
        }
    }
    return peak;
}

static_assert(max_bank_ways<8, Swizzle::Fixed>() == 1);
static_assert(max_bank_ways<4, Swizzle::Fixed>() == 1);
static_assert(max_bank_ways<8, Swizzle::Workbook>() == 1);
static_assert(max_bank_ways<4, Swizzle::Workbook>() == 2);
static_assert(max_bank_ways<8, Swizzle::Linear>() == 4);
static_assert(max_bank_ways<4, Swizzle::Linear>() == 2);

struct Args {
    const uint8_t* a;
    const uint8_t* b;
    const int32_t* a_scale;
    const int32_t* b_scale;
    hip_bfloat16* out;
    int32_t m;
    int32_t n;
    int32_t k;
};
static_assert(sizeof(Args) == 56);

// Split-K kernels run gridDim.z K ranges. With more than one, range z writes
// its FP32 partial sums to partials[z][M][N] instead of the output, and the
// split_reduce kernel launched after it adds them in split order.
struct SplitArgs {
    Args base;
    float* partials;
};
static_assert(sizeof(SplitArgs) == 64);

// Stream-K kernels run gridDim.x resident workgroups over the tile-major list
// of (output tile, K tile) iterations. A workgroup that continues a tile
// started by another one writes its FP32 partial tile to partials[blockIdx.x]
// and raises flags[blockIdx.x]; the workgroup holding the tile's first K tile
// adds those partials in K order, lowers the flags and stores the output.
// flags start zeroed and are zero again after every launch.
struct StreamKArgs {
    Args base;
    float* partials;
    int32_t* flags;
};
static_assert(sizeof(StreamKArgs) == 72);

struct SplitReduceArgs {
    const float* partials;
    hip_bfloat16* out;
    int32_t m;
    int32_t n;
    int32_t splits;
};
static_assert(sizeof(SplitReduceArgs) == 32);

#if defined(__gfx950__)
using I32x2 = int32_t __attribute__((ext_vector_type(2)));
using I32x4 = int32_t __attribute__((ext_vector_type(4)));
using I32x8 = int32_t __attribute__((ext_vector_type(8)));
using F32x4 = float __attribute__((ext_vector_type(4)));
#endif // __gfx950__

} // namespace opus_a8w4_nt
