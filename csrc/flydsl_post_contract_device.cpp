// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Host-only attributes used by the historical post/reduce grid policy.
#include <hip/hip_runtime_api.h>

extern "C" int mhc_post_contract_limits(int device, int* cu_count,
                                         int* max_threads, int* max_shared)
{
    hipDeviceProp_t properties{};
    const auto status = hipGetDeviceProperties(&properties, device);
    if(status != hipSuccess)
        return static_cast<int>(status);
    *cu_count = properties.multiProcessorCount;
    *max_threads = properties.maxThreadsPerMultiProcessor;
    *max_shared = properties.maxSharedMemoryPerMultiProcessor;
    return 0;
}
