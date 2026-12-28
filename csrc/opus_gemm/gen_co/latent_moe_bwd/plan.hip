// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include <hip/hip_runtime.h>

struct Record {
    int expert, first, rows, segments;
};

struct PlanArgs {
    const int* offsets;
    int* counts;
    Record* table;
    int experts;
};

extern "C" __global__ void opus_gemm_gfx950_bf16_latent_moe_bwd_plan(PlanArgs a) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= a.experts) {
        // The final workgroup pair may have no second expert.
        if (e == a.experts && (e & 1)) a.table[e] = {-1, 0, 0, 0};
        return;
    }
    const int first = a.offsets[e], rows = a.offsets[e+1] - first;
    a.counts[e] = rows;
    a.table[e] = {e, first, rows, 1 << 16};
}
