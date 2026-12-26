// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "ar_2shot_rms_gfx1250.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    m.def("_set_current_hip_stream",
          [](int64_t stream_ptr) { aiter::setCurrentHIPStream((hipStream_t)stream_ptr); },
          py::arg("stream_ptr"));
    m.def("init_ar2s_rms", &aiter::init_ar2s_rms,
          py::arg("rank"), py::arg("buf_ptrs"), py::arg("buffer_bytes"), py::arg("grid"));
    m.def("ar2s_rms_max_rows", &aiter::ar2s_rms_max_rows, py::arg("ctx"), py::arg("hidden"));
    m.def("ar2s_rms", &aiter::ar2s_rms,
          py::arg("ctx"), py::arg("inp"), py::arg("res_inp"), py::arg("w"),
          py::arg("out"), py::arg("res_out"), py::arg("rows"), py::arg("hidden"),
          py::arg("eps"), py::arg("gemma_norm"));
}
