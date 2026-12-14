// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "opus_gemm_a8w4_nt_gfx950.cuh"

// Decode GEMM for M <= 16 with a short K. A 16x32 tile, two waves along N and
// two along K. Every wave streams its own K tiles through a private two-stage
// LDS ring, so no workgroup barrier runs before the final K reduction. This
// avoids the stage-wide barrier and the 32-row A tile of the shared pipeline,
// which dominate when the whole GEMM takes a few microseconds.
namespace opus_a8w4_nt_decode {

#if defined(__gfx950__)

using opus_a8w4_nt::Args;
using opus_a8w4_nt::F32x4;
using opus_a8w4_nt::I32x4;
using opus_a8w4_nt::I32x8;
using opus_a8w4_nt::Swizzle;
using opus_a8w4_nt::swizzle;

constexpr int WaveSize = 64;
constexpr int WavesN = 2;
constexpr int WavesK = 2;
constexpr int TileM = 16;
constexpr int TileN = WavesN * 16;
constexpr int TileK = 128;
constexpr int ABytes = TileM * TileK;
constexpr int BBytes = 16 * TileK / 2;
constexpr int ScaleBytes = WaveSize * sizeof(uint32_t);
constexpr int StageBytes = ABytes + BBytes + 2 * ScaleBytes;
constexpr int DmaPerStage = 5;

using BF16x4 = __bf16 __attribute__((ext_vector_type(4)));

template<int Chunks, typename T>
OPUS_D T read_operand(const OPUS_LDS_ADDR char* stage, int row, int chunk) {
    const int offset = row * Chunks + (chunk ^ swizzle<Chunks, Swizzle::Fixed>(row));
    return *reinterpret_cast<const OPUS_LDS_ADDR T*>(stage + offset * 16);
}

OPUS_D F32x4 accumulate(I32x4 a0, I32x4 a1, I32x4 b, F32x4 c, uint32_t scale_a, uint32_t scale_b) {
    const I32x8 a{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
    const I32x8 packed_b{b[0], b[1], b[2], b[3], 0, 0, 0, 0};
    // Swap B and A in MFMA so each lane owns four consecutive output columns.
    return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
        packed_b, a, c, 4, 0, 0, scale_b, 0, scale_a);
}

OPUS_D void gemm(Args args) {
    // Stages are wave-private. A is duplicated across the N waves so no
    // workgroup barrier is needed until the two K partials are reduced.
    __shared__ __align__(16) uint8_t stages[WavesN * WavesK][2][StageBytes];
    __shared__ F32x4 partial[WavesN][WaveSize];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / WaveSize);
    const int lane = threadIdx.x % WaveSize;
    const int wave_n = wave % WavesN;
    const int wave_k = wave / WavesN;
    const int row = lane % 16;
    const int q = lane / 16;
    const int m0 = blockIdx.y * TileM;
    const int n0 = blockIdx.x * TileN + wave_n * 16;
    const int b_pitch = args.k / 2;
    const int tiles_k = args.k / TileK;
    const int64_t a_groups = (int64_t(args.m) + 63) / 64;
    const int64_t b_groups = (int64_t(args.n) + 63) / 64;
    const int rows_b = max(0, min(16, args.n - n0));
    auto ga = opus::make_gmem(args.a + int64_t(m0) * args.k, min(TileM, args.m - m0) * args.k);
    auto gb = opus::make_gmem(args.b + int64_t(rows_b ? n0 : 0) * b_pitch, rows_b * b_pitch);

    auto prefetch = [&](int slot, int kt) {
        auto* dst = stages[wave][slot];
        const int a_row = lane / 8;
        const int a_chunk = (lane % 8) ^ swizzle<8, Swizzle::Fixed>(a_row);
        const int a_chunk_hi = (lane % 8) ^ swizzle<8, Swizzle::Fixed>(a_row + 8);
        ga.template async_load<16>(dst, a_row * args.k + kt * TileK + a_chunk * 16);
        ga.template async_load<16>(dst + 1024, (a_row + 8) * args.k + kt * TileK + a_chunk_hi * 16);

        const int b_row = lane / 4;
        const int b_chunk = (lane % 4) ^ swizzle<4, Swizzle::Fixed>(b_row);
        gb.template async_load<16>(dst + ABytes, b_row * b_pitch + kt * (TileK / 2) + b_chunk * 16);

        auto sa = opus::make_gmem(args.a_scale + (kt * a_groups + m0 / 64) * WaveSize, ScaleBytes);
        auto sb = opus::make_gmem(args.b_scale + (kt * b_groups + (rows_b ? n0 / 64 : 0)) * WaveSize, ScaleBytes);
        sa.template async_load<1>(dst + ABytes + BBytes, lane);
        sb.template async_load<1>(dst + ABytes + BBytes + ScaleBytes, lane);
    };

    F32x4 acc{};
    if(wave_k < tiles_k) {
        int slot = 0;
        prefetch(slot, wave_k);
        __builtin_amdgcn_sched_barrier(0);
        for(int kt = wave_k; kt < tiles_k; kt += WavesK) {
            if(kt + WavesK < tiles_k) {
                prefetch(slot ^ 1, kt + WavesK);
                __builtin_amdgcn_sched_barrier(0);
                // The current tile is ready while the next five VMEM copies fly.
                asm volatile("s_waitcnt vmcnt(%0)" :: "n"(DmaPerStage) : "memory");
            } else {
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
            auto* tile = opus::make_smem(stages[wave][slot]).ptr;
            const auto a0 = read_operand<8, I32x4>(tile, row, q);
            const auto a1 = read_operand<8, I32x4>(tile, row, q + 4);
            const auto b = read_operand<4, I32x4>(tile + ABytes, row, q);
            const auto* scales = reinterpret_cast<const OPUS_LDS_ADDR uint32_t*>(tile + ABytes + BBytes);
            const uint32_t sa = scales[lane] >> ((m0 % 64) / 16 * 8);
            const uint32_t sb = scales[WaveSize + lane] >> ((n0 % 64) / 16 * 8);
            acc = accumulate(a0, a1, b, acc, sa, sb);
            __builtin_amdgcn_sched_barrier(0);
            slot ^= 1;
        }
    }

    if(wave_k != 0) partial[wave_n][lane] = acc;
    __syncthreads();
    if(wave_k == 0 && m0 + row < args.m && n0 < args.n) {
        acc += partial[wave_n][lane];
        auto* out = args.out + int64_t(m0 + row) * args.n + n0 + q * 4;
        const auto value = __builtin_bit_cast(opus::vector_t<uint16_t, 4>, __builtin_convertvector(acc, BF16x4));
        if((reinterpret_cast<uintptr_t>(out) & 7) == 0) {
            __builtin_memcpy(__builtin_assume_aligned(out, 8), &value, sizeof(value));
        } else {
            opus::static_for<4>([&](auto i) {
                constexpr int I = decltype(i)::value;
                out[I] = __builtin_bit_cast(hip_bfloat16, value[I]);
            });
        }
    }
}

#endif

} // namespace opus_a8w4_nt_decode
