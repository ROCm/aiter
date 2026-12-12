// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "gemm_a8w8_blockscale_verify_gfx942.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("gemm_a8w8_blockscale_verify_gfx942_out",
          &aiter::gemm_a8w8_blockscale_verify_gfx942_out,
          "gfx942: FP8 blockscale GEMM for M 33-192, every row of X per 128-row block of W, stream-K or split-K",
          py::arg("out"),
          py::arg("XQ"),
          py::arg("WQ"),
          py::arg("x_scale"),
          py::arg("w_scale"),
          py::arg("workspace"),
          py::arg("counters"),
          py::arg("splits"),
          py::arg("grid"));
}
