// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

// gfx1250's fused_qknorm_idxrqknorm (wave32 tuning, split-K partials input, NVFP4 row-layout K/V and
// index with byte scale planes). aiter/ops/fused_qknorm_idxrqknorm.py routes gfx1250 here; the other
// arches keep module_fused_qknorm_idxrqknorm.
#include "aiter_stream.h"
#include "fused_qknorm_idxrqknorm_gfx1250.h"
#include "rocm_ops.hpp"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    AITER_SET_STREAM_PYBIND
    m.def("fused_qknorm_idxrqknorm_gfx1250",
          &aiter::fused_qknorm_idxrqknorm_gfx1250,
          py::arg("qkv"),
          py::arg("q_norm_weight"),
          py::arg("k_norm_weight"),
          py::arg("cos_sin_cache"),
          py::arg("positions"),
          py::arg("num_heads"),
          py::arg("num_kv_heads"),
          py::arg("rotary_dim"),
          py::arg("eps"),
          py::arg("index_q_norm_weight"),
          py::arg("index_k_norm_weight"),
          py::arg("num_index_heads"),
          py::arg("slot_mapping"),
          py::arg("kv_cache_k"),
          py::arg("kv_cache_v"),
          py::arg("index_cache"),
          py::arg("block_size"),
          py::arg("q_out"),
          py::arg("index_q_out"),
          py::arg("index_slot_mapping"),
          py::arg("kv_cache_dtype")    = "auto",
          py::arg("index_cache_dtype") = "auto",
          py::arg("k_scale")           = std::nullopt,
          py::arg("v_scale")           = std::nullopt,
          py::arg("asm_layout")        = false,
          py::arg("skip_index_branch") = false,
          py::arg("qkv_partials")      = std::nullopt,
          py::arg("index_scale")       = std::nullopt);
}
