// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Runtime architecture probe shared by all opus dispatch shells. Per-arch
// dispatch lives in opus_gemm_arch_<arch>.cuh (included only by opus_gemm.cu).
#pragma once

#include "aiter_hip_common.h"  // AITER_CHECK + hip_runtime (torch-free)

#include <string>
#include <utility>
#include <vector>

enum class OpusGfxArch
{
    Unknown = 0,
    Gfx950,
    Gfx942,
    Gfx1250,
    // future: Gfx940, Gfx1100, ...
};

namespace opus_arch_detail
{
struct OpusArchInfo
{
    OpusGfxArch arch;
    std::string name;  // full gcnArchName, e.g. "gfx950:sramecc+:xnack-"
    int dev;
    int cu_num;
};
}  // namespace opus_arch_detail

// Probe each device once; return the entry of the current device.
inline const opus_arch_detail::OpusArchInfo &opus_get_arch_info()
{
    using namespace opus_arch_detail;
    static const std::vector<OpusArchInfo> infos = []() {
        int count = 0;
        AITER_CHECK(hipGetDeviceCount(&count) == hipSuccess,
                    "opus_gemm: hipGetDeviceCount failed");
        std::vector<OpusArchInfo> out;
        for (int dev = 0; dev < count; ++dev)
        {
            hipDeviceProp_t prop{};
            AITER_CHECK(hipGetDeviceProperties(&prop, dev) == hipSuccess,
                        "opus_gemm: hipGetDeviceProperties failed");
            std::string name(prop.gcnArchName);
            OpusGfxArch a = OpusGfxArch::Unknown;
            if (name.rfind("gfx950", 0) == 0)
            {
                a = OpusGfxArch::Gfx950;
            }
            else if (name.rfind("gfx942", 0) == 0)
            {
                a = OpusGfxArch::Gfx942;
            }
            else if (name.rfind("gfx1250", 0) == 0)
            {
                a = OpusGfxArch::Gfx1250;
            }
            out.push_back({a, std::move(name), dev, prop.multiProcessorCount});
        }
        return out;
    }();
    int dev = -1;
    AITER_CHECK(hipGetDevice(&dev) == hipSuccess, "opus_gemm: hipGetDevice failed");
    AITER_CHECK(dev >= 0 && dev < static_cast<int>(infos.size()),
                "opus_gemm: invalid device ", dev);
    return infos[dev];
}

inline OpusGfxArch opus_get_gfx_arch()
{
    return opus_get_arch_info().arch;
}

// Return the CU table that serves cu_num: its own table, else the largest one.
// table_cus is OPUS_TABLE_CUS_<ARCH> from opus_build_archs.h. opus_namespace_cu
// in opus_gemm_common.py applies the same rule to the same tables.
template <size_t N>
inline int opus_table_cu(int cu_num, const int (&table_cus)[N])
{
    for (int cu : table_cus)
    {
        if (cu == cu_num)
        {
            return cu_num;
        }
    }
    return table_cus[N - 1];
}
