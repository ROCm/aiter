// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_stream.h"
#include "mega_mhc_rows_gfx942.h"
#include "rocm_ops.hpp"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND;
    m.def("mega_mhc_rows_gfx942_phase1",
          &aiter::mega_mhc_rows_gfx942_phase1,
          py::arg("residual_out"),
          py::arg("layer_input"),
          py::arg("sq"),
          py::arg("residual"),
          py::arg("sublayer_out"),
          py::arg("post_mix"),
          py::arg("comb_mix"),
          py::arg("pre_mix"),
          py::arg("norm_weight"),
          py::arg("norm_eps"),
          py::arg("has_post"),
          py::arg("identity_pre"));
    m.def("mega_mhc_rows_gfx942_gates",
          &aiter::mega_mhc_rows_gfx942_gates,
          py::arg("next_pre"),
          py::arg("post_out"),
          py::arg("comb_out"),
          py::arg("dots"),
          py::arg("sq"),
          py::arg("hc_scale"),
          py::arg("hc_base"),
          py::arg("hidden"),
          py::arg("rms_eps"),
          py::arg("hc_pre_eps"),
          py::arg("hc_sinkhorn_eps"),
          py::arg("hc_post_mult"),
          py::arg("sinkhorn_repeat"),
          py::arg("transposed"));
}
