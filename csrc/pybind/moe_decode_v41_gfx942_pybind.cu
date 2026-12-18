// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"

#include "aiter_stream.h"
#include "moe_decode_v41_gfx942.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("moe_batch1_gfx942_gateup",
          &aiter::moe_batch1_gfx942_gateup,
          py::arg("act"),
          py::arg("x"),
          py::arg("w1"),
          py::arg("w1_scale"),
          py::arg("topk_ids"),
          py::arg("limit"),
          py::arg("count"),
          py::arg("has_count"));
    m.def("moe_batch1_gfx942_down",
          &aiter::moe_batch1_gfx942_down,
          py::arg("out"),
          py::arg("act"),
          py::arg("w2"),
          py::arg("w2_scale"),
          py::arg("topk_ids"),
          py::arg("topk_weight"),
          py::arg("count"),
          py::arg("has_count"));
}
