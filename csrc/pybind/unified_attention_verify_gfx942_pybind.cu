// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "unified_attention_verify_gfx942.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("unified_attention_verify_gfx942_split",
          &aiter::unified_attention_verify_gfx942_split,
          "gfx942: head-512 FP8 verify attention, split-KV partials for reduce_segments",
          py::arg("segm_output"),
          py::arg("segm_max"),
          py::arg("segm_expsum"),
          py::arg("q"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("block_table"),
          py::arg("seq_lens"),
          py::arg("cu_seqlens_q"),
          py::arg("softmax_scale"),
          py::arg("q_descale"),
          py::arg("k_descale"),
          py::arg("v_descale"),
          py::arg("num_seqs"),
          py::arg("max_seqlen_q"),
          py::arg("num_segments"),
          py::arg("k_as_v_rot_half"));
    m.def("unified_attention_verify_gfx942_balanced",
          &aiter::unified_attention_verify_gfx942_balanced,
          "gfx942: head-512 FP8 verify attention, balanced split and combine into out",
          py::arg("out"),
          py::arg("workspace"),
          py::arg("q"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("block_table"),
          py::arg("seq_lens"),
          py::arg("cu_seqlens_q"),
          py::arg("softmax_scale"),
          py::arg("q_descale"),
          py::arg("k_descale"),
          py::arg("v_descale"),
          py::arg("num_seqs"),
          py::arg("max_seqlen_q"),
          py::arg("num_workgroups"),
          py::arg("k_as_v_rot_half"));
}
