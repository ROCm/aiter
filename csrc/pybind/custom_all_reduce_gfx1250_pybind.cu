// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "custom_all_reduce_gfx1250.h"

PYBIND11_MODULE(AITER_EXTENSION_NAME, m)
{
    m.def("_set_current_hip_stream",
          [](int64_t stream_ptr) { aiter::setCurrentHIPStream((hipStream_t)stream_ptr); },
          py::arg("stream_ptr"));
    m.def("init_custom_ar", &aiter::init_custom_ar,
          py::arg("meta_ptr"), py::arg("rank_data_ptr"), py::arg("rank_data_sz"),
          py::arg("all_meta_ptrs"), py::arg("rank"),
          py::arg("fully_connected"));
    m.def("init_custom_ar_ipc", &aiter::init_custom_ar_ipc,
          py::arg("meta_ptr"), py::arg("rank_data_ptr"), py::arg("rank_data_sz"),
          py::arg("ipc_handle_ptrs"), py::arg("offsets"), py::arg("rank"),
          py::arg("fully_connected"));
    m.def("all_reduce", &aiter::all_reduce,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("use_new"), py::arg("open_fp8_quant"),
          py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"));
    m.def("reduce_scatter", &aiter::reduce_scatter,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("split_dim"),
          py::arg("reg_ptr"), py::arg("reg_bytes"));
    m.def("all_gather", &aiter::all_gather,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("dim"), py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"));
    m.def("fused_allreduce_rmsnorm", &aiter::fused_allreduce_rmsnorm,
          py::arg("_fa"), py::arg("inp"), py::arg("res_inp"), py::arg("res_out"),
          py::arg("out"), py::arg("w"), py::arg("eps"),
          py::arg("reg_ptr"), py::arg("reg_bytes"),
          py::arg("use_1stage"), py::arg("gemma_norm") = false);
    m.def("fused_allreduce_rmsnorm_quant", &aiter::fused_allreduce_rmsnorm_quant,
          py::arg("_fa"), py::arg("inp"), py::arg("res_inp"), py::arg("res_out"),
          py::arg("out"), py::arg("scale_out"), py::arg("w"), py::arg("eps"),
          py::arg("reg_ptr"), py::arg("reg_bytes"),
          py::arg("use_1stage"), py::arg("gemma_norm") = false,
          py::arg("bf16_out_ptr") = 0);
    m.def("p2p_bw_test", &aiter::p2p_bw_test,
          py::arg("_fa"), py::arg("inp"), py::arg("out"),
          py::arg("unroll"), py::arg("threads"), py::arg("blocks"),
          py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"));
    m.def("lamport_ar_rms_buffer_size", &aiter::lamport_ar_rms_buffer_size,
          py::arg("world_size"), py::arg("max_bytes"));
    m.def("init_lamport_ar_rms", &aiter::init_lamport_ar_rms,
          py::arg("_fa"), py::arg("all_ptrs"), py::arg("max_bytes"));
    m.def("fused_allreduce_rmsnorm_lamport", &aiter::fused_allreduce_rmsnorm_lamport,
          py::arg("_fa"), py::arg("inp"), py::arg("res_inp"), py::arg("res_out"),
          py::arg("out"), py::arg("w"), py::arg("eps"), py::arg("gemma_norm") = false);
    m.def("fused_allreduce_rmsnorm_quant_lamport",
          &aiter::fused_allreduce_rmsnorm_quant_lamport,
          py::arg("_fa"), py::arg("inp"), py::arg("res_inp"), py::arg("res_out"),
          py::arg("out"), py::arg("scale_out"), py::arg("w"), py::arg("eps"),
          py::arg("gemma_norm") = false, py::arg("bf16_out_ptr") = 0);
    m.def("fused_allreduce_attn_res_lamport", &aiter::fused_allreduce_attn_res_lamport,
          py::arg("_fa"), py::arg("inp"), py::arg("blocks"), py::arg("norm_weight"),
          py::arg("qk_weight"), py::arg("out"), py::arg("prefix_ptr"), py::arg("ar_out_ptr"),
          py::arg("out_norm_weight_ptr"), py::arg("scale_ptr"), py::arg("num_blocks"),
          py::arg("block_write_idx"), py::arg("eps"), py::arg("out_eps"),
          py::arg("quant_max"), py::arg("packs_per_thread") = 0);
    m.def("allreduce_add_lamport", &aiter::allreduce_add_lamport,
          py::arg("_fa"), py::arg("inp"), py::arg("other"), py::arg("out"));
    m.def("allreduce_lamport", &aiter::allreduce_lamport,
          py::arg("_fa"), py::arg("inp"), py::arg("out"), py::arg("two_shot"),
          py::arg("split") = false);
    m.def("all_gather_lamport", &aiter::all_gather_lamport,
          py::arg("_fa"), py::arg("inp"), py::arg("out"), py::arg("dim"),
          py::arg("reg_inp_ptr"), py::arg("reg_inp_bytes"));
    m.def("dispose", &aiter::dispose, py::arg("_fa"));
    // Default is the max world size, so callers that omit it get a buffer safe
    // for every supported world size.
    m.def("meta_size", &aiter::meta_size, py::arg("world_size") = 8);
    m.def("ll_ar_max_bytes", &aiter::ll_ar_max_bytes, py::arg("world_size"));
    m.def("dcp_merge_max_rows", &aiter::dcp_merge_max_rows, py::arg("_fa"));
    m.def("dcp_merge", &aiter::dcp_merge,
          py::arg("_fa"), py::arg("o"), py::arg("lse"), py::arg("owned_ptr"),
          py::arg("out"), py::arg("out_lse_ptr"));
    m.def("register_input_buffer", &aiter::register_input_buffer,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("all_ptrs"));
    m.def("register_output_buffer", &aiter::register_output_buffer,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("all_ptrs"));
    m.def("register_input_buffer_ipc", &aiter::register_input_buffer_ipc,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("ipc_handle_ptrs"),
          py::arg("offsets"));
    m.def("register_output_buffer_ipc", &aiter::register_output_buffer_ipc,
          py::arg("_fa"), py::arg("self_ptr"), py::arg("ipc_handle_ptrs"),
          py::arg("offsets"));
    m.def("get_graph_buffer_count", &aiter::get_graph_buffer_count, py::arg("_fa"));
    m.def("get_graph_buffer_ptrs", &aiter::get_graph_buffer_ptrs,
          py::arg("_fa"), py::arg("ptrs_out"));
    m.def("register_graph_buffers", &aiter::register_graph_buffers,
          py::arg("_fa"), py::arg("ptrs_per_rank"));
    m.def("get_graph_buffer_ipc_meta", &aiter::get_graph_buffer_ipc_meta,
          py::arg("_fa"), py::arg("handle_out"), py::arg("offset_out"));
    m.def("register_graph_buffers_ipc", &aiter::register_graph_buffers_ipc,
          py::arg("_fa"), py::arg("handle_ptrs"), py::arg("offset_ptrs"));
    m.def("start_sync_latency", &aiter::start_sync_latency,
          py::arg("_fa"), py::arg("blocks"));
    m.def("end_sync_latency", &aiter::end_sync_latency,
          py::arg("_fa"), py::arg("blocks"));
    m.def("two_sync_latency", &aiter::two_sync_latency,
          py::arg("_fa"), py::arg("blocks"));
}
