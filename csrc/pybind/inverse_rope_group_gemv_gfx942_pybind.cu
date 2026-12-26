// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"

#include "aiter_stream.h"
#include "inverse_rope_group_gemv_gfx942.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("inverse_rope_group_gemv_gfx942",
          &aiter::inverse_rope_group_gemv_gfx942,
          py::arg("out"),
          py::arg("o"),
          py::arg("weight"),
          py::arg("cos_cache"),
          py::arg("sin_cache"),
          py::arg("positions"));
}
