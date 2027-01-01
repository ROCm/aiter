// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <hip/hip_runtime.h>

// On gfx9, synchronize LDS accesses across waves without draining vmcnt.
__device__ __forceinline__ void mla_block_sync_lds()
{
#if defined(__GFX9__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}
