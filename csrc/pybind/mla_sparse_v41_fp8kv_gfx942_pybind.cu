// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_stream.h"
#include "mla_sparse_v41_fp8kv_gfx942.h"
#include "rocm_ops.hpp"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND;
    m.def("mla_sparse_v41_fp8kv_split_partials_gfx942",
          &aiter::mla_sparse_v41_fp8kv_split_partials_gfx942,
          py::arg("query"),
          py::arg("prefix_data"),
          py::arg("prefix_scale"),
          py::arg("kv_indices_prefix"),
          py::arg("kv_indptr_prefix"),
          py::arg("extend_data"),
          py::arg("extend_scale"),
          py::arg("kv_indices_extend"),
          py::arg("kv_indptr_extend"),
          py::arg("part_acc"),
          py::arg("part_ml"),
          py::arg("softmax_scale"),
          py::arg("num_splits"));
}
