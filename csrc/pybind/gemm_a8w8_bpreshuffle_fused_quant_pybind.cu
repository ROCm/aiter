// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"

#include "aiter_stream.h"
#include "gemm_a8w8_bpreshuffle_fused_quant.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("gemm_a8w8_bpreshuffle_fused_quant",
          &aiter::gemm_a8w8_bpreshuffle_fused_quant,
          py::arg("out"),
          py::arg("x"),
          py::arg("weight"),
          py::arg("w_scale"),
          py::arg("x_q")     = std::nullopt,
          py::arg("x_scale") = std::nullopt);
}
