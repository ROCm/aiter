// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_stream.h"
#include "rocm_ops.hpp"
#include "topk_per_row.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND;
    m.def("topk_ballot_workspace_size",
          &topk_ballot_workspace_size,
          py::arg("rows"),
          py::arg("parts"));
    m.def("top_k_per_row_decode_ballot",
          &top_k_per_row_decode_ballot,
          py::arg("logits"),
          py::arg("next_n"),
          py::arg("seq_lens"),
          py::arg("indices"),
          py::arg("values"),
          py::arg("parts"),
          py::arg("workspace"));
}
