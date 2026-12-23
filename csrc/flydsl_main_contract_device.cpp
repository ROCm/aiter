// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Host-only HIP attribute reader. No kernel, buffer or mathematical call.

#include <hip/hip_runtime_api.h>

extern "C" __attribute__((visibility("default")))
int rank1_read_native_mhc_dispatch_attributes(int logical_device,
                                            int* number_of_xccs,
                                            int* multiprocessor_count)
{
    if(number_of_xccs == nullptr || multiprocessor_count == nullptr || logical_device < 0)
        return static_cast<int>(hipErrorInvalidValue);
    *number_of_xccs = 0;
    *multiprocessor_count = 0;
    hipError_t status = hipDeviceGetAttribute(
        number_of_xccs, hipDeviceAttributeNumberOfXccs, logical_device);
    if(status != hipSuccess)
        return static_cast<int>(status);
    status = hipDeviceGetAttribute(
        multiprocessor_count, hipDeviceAttributeMultiprocessorCount, logical_device);
    return static_cast<int>(status);
}

extern "C" int rank4_post_device_limits(int device, int* cu_count, int* max_threads)
{
    hipDeviceProp_t properties{};
    const hipError_t status = hipGetDeviceProperties(&properties, device);
    if(status != hipSuccess)
        return static_cast<int>(status);
    *cu_count = properties.multiProcessorCount;
    *max_threads = properties.maxThreadsPerMultiProcessor;
    return 0;
}
