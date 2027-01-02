// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"

#include "aiter_stream.h"
#include "qsa_sparse_paged_mqa.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("qsa_sparse_paged_mqa",
          &aiter::qsa_sparse_paged_mqa,
          py::arg("out"),
          py::arg("q"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("logical_indices"),
          py::arg("block_table"),
          py::arg("token_to_request"),
          py::arg("softmax_scale"));
}
