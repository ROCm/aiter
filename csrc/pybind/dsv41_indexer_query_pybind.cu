// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"

#include "aiter_stream.h"
#include "dsv41_indexer_query.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("dsv41_indexer_query",
          &aiter::dsv41_indexer_query,
          py::arg("q_out"),
          py::arg("q_scale_out"),
          py::arg("scaled_out"),
          py::arg("qr"),
          py::arg("qr_scale"),
          py::arg("weight"),
          py::arg("w_scale"),
          py::arg("head_weights"),
          py::arg("weights_scale"),
          py::arg("cos"),
          py::arg("sin"),
          py::arg("positions"));
}
