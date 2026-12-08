// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "../../opus_moe_common.cuh"
#include "opus/opus.hpp"

template<int BlockM = opus_moe::kStage2A8W4DecodeDefaultBlockM,
         int BlockN = opus_moe::kStage2A8W4DecodeDefaultBlockN,
         bool DirectAtomicOut = true,
         bool PaceRouteBlocksToPow2 = false,
         int BlockThreadsOverride = 0,
         int MinBlocksPerCuOverride = 0,
         int CachectlBOverride = 0,
         int CachectlWScaleOverride = 0,
         int PairSlots = 1,
         int SteadyPairSlots = PairSlots,
         int NumXcd = 8,
         int SortBlockM = BlockM>
struct OpusMoeStage2A8W4DecodeShape
{
    // Atomic vs MXFP8 route-out is a structural compile-time choice.
    static constexpr bool DIRECT_ATOMIC_OUT = DirectAtomicOut;
    // Per-expert stage2 bias is a separate kernel instance, see
    // OpusMoeStage2A8W4DecodeWithBias2.
    static constexpr bool HAS_BIAS2 = false;
    static constexpr bool IS_BM16 = BlockM == opus_moe::kStage2A8W4DecodeBlockM16;
    static constexpr bool IS_BM32_BN256 =
        BlockM == opus_moe::kStage2A8W4DecodeBlockM32 && BlockN == opus_moe::kStage2A8W4DecodeBlockN256;
    static constexpr bool IS_BM64_BN256 =
        BlockM == opus_moe::kStage2A8W4DecodeBlockM64 && BlockN == opus_moe::kStage2A8W4DecodeBlockN256;
    static constexpr int B_M = BlockM, B_N = BlockN;
    static constexpr int B_K_LOGICAL = opus_moe::kStage2A8W4DecodeBKLogical;
    static constexpr int K_STEP_PACKED = B_K_LOGICAL / opus_moe::kStage2A8W4DecodeFp4ValuesPerByte;

    using D_A = uint8_t;

    static constexpr int BYTES_PER_VEC = opus_moe::kStage2A8W4DecodeVectorBytes;
    static constexpr int VEC_A = BYTES_PER_VEC / sizeof(D_A), B_BYTES_PER_VEC = BYTES_PER_VEC;

    static constexpr int CACHECTL_A = 0;
    static constexpr int CACHECTL_B = CachectlBOverride;
    static constexpr int CACHECTL_W_SCALE = CachectlWScaleOverride;

    static constexpr int MMA_M = opus_moe::kStage2A8W4DecodeMfmaM;
    static constexpr int MMA_N = opus_moe::kStage2A8W4DecodeMfmaN;
    static constexpr int MMA_K = opus_moe::kStage2A8W4DecodeMfmaK;
    static constexpr int THREADS_K = opus::get_warp_size() / MMA_M;
    static constexpr int T_M = IS_BM32_BN256 ? 2 : 1;

    // One tile must not combine sorted blocks belonging to different experts.
    static constexpr int ROUTE_M_STRIDE = SortBlockM < B_M ? SortBlockM : B_M;
    // route_out XCD swizzle.
    static constexpr int NUM_XCD = DIRECT_ATOMIC_OUT ? 1 : NumXcd;
    static constexpr int SWIZZLE_W = 2;
    static constexpr int SWIZZLE_C =
        (!DIRECT_ATOMIC_OUT && (IS_BM32_BN256 || IS_BM64_BN256))
            ? (IS_BM64_BN256 && BlockThreadsOverride != 256 ? 24 : 32)
            : 0;
    static constexpr bool DECODE_PACE_ROUTE_BLOCKS_TO_POW2 = PaceRouteBlocksToPow2;
    static constexpr int DEFAULT_BLOCK_SIZE =
        !DIRECT_ATOMIC_OUT && IS_BM64_BN256
            ? 128
            : opus_moe::kStage2A8W4DecodeDefaultCtaThreads;
    static constexpr int BLOCK_SIZE =
        BlockThreadsOverride > 0 ? BlockThreadsOverride : DEFAULT_BLOCK_SIZE;
    static constexpr int T_N = (BLOCK_SIZE / opus::get_warp_size()) / T_M;
    static constexpr int ROUTE_OUT_MAX_MIN_BLOCKS_PER_CU = 4;
    static constexpr int DEFAULT_ROUTE_OUT_MIN_BLOCKS_PER_CU =
        (!DIRECT_ATOMIC_OUT && IS_BM64_BN256)
            ? 2
            : ROUTE_OUT_MAX_MIN_BLOCKS_PER_CU;
    static constexpr int DEFAULT_MIN_BLOCKS_PER_CU =
        !DIRECT_ATOMIC_OUT ? DEFAULT_ROUTE_OUT_MIN_BLOCKS_PER_CU : (IS_BM16 ? 4 : 2);
    static constexpr int REQUESTED_MIN_BLOCKS_PER_CU =
        MinBlocksPerCuOverride > 0 ? MinBlocksPerCuOverride : DEFAULT_MIN_BLOCKS_PER_CU;
    static constexpr int MIN_BLOCKS_PER_CU =
        !DIRECT_ATOMIC_OUT && REQUESTED_MIN_BLOCKS_PER_CU > ROUTE_OUT_MAX_MIN_BLOCKS_PER_CU
            ? ROUTE_OUT_MAX_MIN_BLOCKS_PER_CU
            : REQUESTED_MIN_BLOCKS_PER_CU;
    static constexpr int A_LDS_STAGE_ELEMS = B_M * K_STEP_PACKED;
    // PairSlots is a static resource setting independent of runtime K.
    static constexpr int PAIR_SLOTS = PairSlots;
    static constexpr int A_LDS_STAGES = 2 * PAIR_SLOTS;
    // SteadyPairSlots is a static resource setting independent of runtime K.
    static constexpr int STEADY_PAIR_SLOTS = SteadyPairSlots;
    // The two-wave BM64 schedule may overlap unused A-ring stages with the first tile.
    static constexpr bool OVERLAP_SHORT_A_STAGES =
        IS_BM64_BN256 && BLOCK_SIZE == 128;
    static constexpr int SCALE_WORDS_PER_GROUP_PACK = opus_moe::kStage2A8W4DecodeScaleWordsPerGroupPack;
    static constexpr int SCALE_ROWS_PER_ROW_PACK = 2 * MMA_M;
    static constexpr int B_PAYLOAD_KLANE_STRIDE_BYTES = B_K_LOGICAL;
    static constexpr int B_PAYLOAD_K_STRIDE_BYTES = BYTES_PER_VEC / opus_moe::kStage2A8W4DecodeFp4ValuesPerByte;
    static constexpr int B_THREADGROUP_STRIDE_BYTES = THREADS_K * B_PAYLOAD_KLANE_STRIDE_BYTES;

    static constexpr int M_MFMA_PER_WAVE = B_M / (T_M * MMA_M);
    static constexpr int N_MFMA_PER_WAVE = B_N / (T_N * MMA_N);
    static constexpr int HALF_N_MFMA_PER_WAVE = N_MFMA_PER_WAVE / 2;
    static constexpr int C_LDS_N = B_N, VEC_C = opus_moe::kStage2A8W4DecodeCVec;
    static constexpr int ELEM_PER_ATOMIC = opus_moe::kStage2A8W4DecodeCValuesPerAtomic;

    using D_ACC = opus::fp32_t;
    using D_MFMA_A = opus::fp8_t;
    using D_MFMA_B = opus::fp4_t;

    static_assert(BYTES_PER_VEC == opus_moe::kStage2A8W4DecodeVectorBytes);
    static_assert(VEC_A * static_cast<int>(sizeof(D_A)) == BYTES_PER_VEC);
    static_assert(BLOCK_SIZE / opus::get_warp_size() == T_M * T_N);
    static_assert(THREADS_K == K_STEP_PACKED / (2 * VEC_A));
    static_assert(THREADS_K == K_STEP_PACKED / (2 * B_BYTES_PER_VEC));
    static_assert((B_PAYLOAD_KLANE_STRIDE_BYTES & (B_PAYLOAD_KLANE_STRIDE_BYTES - 1)) == 0);
    static_assert((B_THREADGROUP_STRIDE_BYTES & (B_THREADGROUP_STRIDE_BYTES - 1)) == 0);
    static_assert(B_M % (T_M * MMA_M) == 0);
    static_assert(B_N % (T_N * MMA_N) == 0);
    static_assert(PAIR_SLOTS == 1 || PAIR_SLOTS == 2);
    static_assert(STEADY_PAIR_SLOTS >= 1 && STEADY_PAIR_SLOTS <= PAIR_SLOTS);
    static_assert(SortBlockM > 0 && (SortBlockM & (SortBlockM - 1)) == 0);
    static_assert(B_M % ROUTE_M_STRIDE == 0);
};

// Same decode shape with the per-expert stage2 bias epilogue:
// out += (acc + bias2[expert, col]) * route_weight.
template<typename Shape>
struct OpusMoeStage2A8W4DecodeWithBias2 : Shape
{
    static constexpr bool HAS_BIAS2 = true;
};
