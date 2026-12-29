// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"
#include <algorithm>
#include <cstdint>

namespace {

// Match _hip_output_rows_disjoint for paged out, dense out and LSE.
inline bool output_rows_disjoint(const aiter_tensor_t& out)
{
    if(out.is_contiguous())
        return true;
    int axes[] = {0, 1, 2, 3};
    if(out.dim() != 3 && out.dim() != 4)
        return false;
    std::sort(axes, axes + out.dim(), [&](int a, int b) { return out.stride(a) < out.stride(b); });
    size_t span = 1;
    for(int i = 0; i < out.dim(); ++i)
    {
        const int axis = axes[i];
        if(out.size(axis) <= 1)
            continue;
        if(out.stride(axis) <= 0 || static_cast<size_t>(out.stride(axis)) < span)
            return false;
        const size_t step = static_cast<size_t>(out.stride(axis));
        const size_t n    = static_cast<size_t>(out.size(axis) - 1);
        if(n > (SIZE_MAX - span) / step)
            return false;
        span += n * step;
    }
    return true;
}

} // namespace
