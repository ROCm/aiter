// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "sliding_window_prefill_gfx942.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("sliding_window_prefill_gfx942",
          &aiter::sliding_window_prefill_gfx942,
          "gfx942: head-256 sliding-window prefill attention over a paged FP8 KV cache",
          py::arg("out"),
          py::arg("q"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("block_table"),
          py::arg("seq_lens"),
          py::arg("cu_seqlens_q"),
          py::arg("softmax_scale"),
          py::arg("k_descale"),
          py::arg("v_descale"),
          py::arg("num_seqs"),
          py::arg("window_left"));
}
