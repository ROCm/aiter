// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_stream.h"
#include "fused_ar_short_conv.h"
#include "rocm_ops.hpp"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND;
    m.def("fused_allreduce_short_conv",
          &aiter::fused_allreduce_short_conv,
          py::arg("_fa"),
          py::arg("inp"),
          py::arg("out"),
          py::arg("attention"),
          py::arg("weight"),
          py::arg("conv_state"),
          py::arg("conv_state_indices"),
          py::arg("has_state"),
          py::arg("scale"),
          py::arg("partial")       = std::nullopt,
          py::arg("track_mask")    = std::nullopt,
          py::arg("track_indices") = std::nullopt,
          py::arg("reg_ptr")       = static_cast<int64_t>(0),
          py::arg("reg_bytes")     = static_cast<int64_t>(0));
}
