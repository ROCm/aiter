// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "unified_attention_long_prefill_gfx942.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("unified_attention_long_prefill_gfx942",
          &aiter::unified_attention_long_prefill_gfx942,
          "gfx942: long head-512 FP8 prefill attention on paged KV",
          py::arg("out"),
          py::arg("q"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("block_table"),
          py::arg("seqused_k"),
          py::arg("cu_seqlens_q"),
          py::arg("softmax_scale"),
          py::arg("q_descale"),
          py::arg("k_descale"),
          py::arg("v_descale"),
          py::arg("num_seqs"),
          py::arg("num_unsplit"),
          py::arg("num_segments"),
          py::arg("part"),
          py::arg("part_rows"));
}
