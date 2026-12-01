// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "gfx950/opus_gemm_pipeline_a16w16_grouped_gfx950.cuh"

using Full = opus_gemm_a16w16_grouped_traits_gfx950<256, 256, true>;
using Mid = opus_gemm_a16w16_grouped_traits_gfx950<192, 256, true>;
using Short = opus_gemm_a16w16_grouped_traits_gfx950<128, 256, true>;
using Args = opus_gemm_a16w16_grouped_kargs_gfx950;

static_assert(sizeof(Args) == 88);

extern "C" __global__ __launch_bounds__(Full::BLOCK_SIZE, Full::WG_PER_CU)
void opus_gemm_gfx950_bf16_m_grouped_256x256x256x64_2x2_16x16x32_0x0x0_nn_compact(Args args) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    gemm_a16w16_m_grouped_body<Full, Mid, Short, true>(args);
#else
    (void)args;
#endif
}
