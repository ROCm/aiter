// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <hip/hip_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

// Q, K, V, and output are distinct FP16 contiguous BSHD GPU buffers with head dimension 64.
// All four pointers must be 16-byte aligned. Misaligned pointers return hipErrorInvalidValue.
// The caller keeps the buffers alive until work on stream completes.
// Enqueues unmasked self-attention on stream. A cache miss can start the compiler.
hipError_t aiter_whisper_jit_fwd(const void* q, const void* k, const void* v, void* output,
                                int batch, int sequence, int heads, float scale,
                                hipStream_t stream);

#ifdef __cplusplus
}
#endif
