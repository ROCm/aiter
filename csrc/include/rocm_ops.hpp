// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include "aiter_tensor.h"
#include "mx_quant_utils.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

#define AITER_SET_STREAM_PYBIND                                                          \
    m.def(                                                                               \
        "_set_current_hip_stream",                                                       \
        [](int64_t stream_ptr) { aiter::setCurrentHIPStream((hipStream_t)stream_ptr); }, \
        py::arg("stream_ptr"));

#define AITER_CORE_PYBIND                                                                   \
    pybind11::enum_<QuantType>(m, "QuantType")                                              \
        .value("No", QuantType::No)                                                         \
        .value("per_Tensor", QuantType::per_Tensor)                                         \
        .value("per_Token", QuantType::per_Token)                                           \
        .value("per_1x32", QuantType::per_1x32)                                             \
        .value("per_1x128", QuantType::per_1x128)                                           \
        .value("per_128x128", QuantType::per_128x128)                                       \
        .value("per_256x128", QuantType::per_256x128)                                       \
        .value("per_1024x128", QuantType::per_1024x128)                                     \
        .value("iq2r_2bit", QuantType::iq2r_2bit)                                           \
        .export_values();                                                                   \
    pybind11::enum_<ActivationType>(m, "ActivationType")                                    \
        .value("No", ActivationType::No)                                                    \
        .value("Silu", ActivationType::Silu)                                                \
        .value("Gelu", ActivationType::Gelu)                                                \
        .value("Swiglu", ActivationType::Swiglu)                                            \
        .value("Situv2", ActivationType::Situv2)                                            \
        .value("GeluTanh", ActivationType::GeluTanh)                                        \
        .value("Relu2", ActivationType::Relu2)                                              \
        .export_values();                                                                   \
    pybind11::enum_<MlaVersion>(m, "MlaVersion")                                            \
        .value("V32", MlaVersion::V32)                                                      \
        .value("V40", MlaVersion::V40)                                                      \
        .export_values();                                                                   \
    pybind11::enum_<aiter::MxScaleRoundMode>(m, "MxScaleRoundMode")                         \
        .value("RoundDown", aiter::MxScaleRoundMode::RoundDown)                             \
        .value("RoundUp", aiter::MxScaleRoundMode::RoundUp)                                 \
        .value("Even", aiter::MxScaleRoundMode::Even)                                       \
        .value("Ceil", aiter::MxScaleRoundMode::Ceil)                                       \
        .export_values();                                                                   \
    pybind11::enum_<aiter::MxDtype>(m, "MxDtype")                                           \
        .value("FP4_E2M1", aiter::MxDtype::FP4_E2M1)                                        \
        .value("FP8_E4M3", aiter::MxDtype::FP8_E4M3)                                        \
        .value("FP8_E4M3_FNUZ", aiter::MxDtype::FP8_E4M3_FNUZ)                              \
        .export_values();                                                                   \
    pybind11::implicitly_convertible<int, QuantType>();                                     \
    pybind11::implicitly_convertible<int, ActivationType>();                                \
    pybind11::implicitly_convertible<int, MlaVersion>();                                    \
    pybind11::implicitly_convertible<int, aiter::MxScaleRoundMode>();                       \
    pybind11::implicitly_convertible<int, aiter::MxDtype>();                                \
    m.attr("kDefaultMxScaleRoundMode") = static_cast<int>(aiter::kDefaultMxScaleRoundMode); \
    AITER_SET_STREAM_PYBIND                                                                 \
    pybind11::class_<aiter_tensor_t>(m, "aiter_tensor_t")                                   \
        .def(pybind11::init<>())                                                            \
        .def(pybind11::init([](int64_t data_ptr,                                            \
                               size_t numel,                                                \
                               int ndim,                                                    \
                               const std::vector<int64_t>& shape,                           \
                               const std::vector<int64_t>& strides,                         \
                               int dtype,                                                   \
                               int device_id) {                                             \
                 aiter_tensor_t at{};                                                       \
                 at.ptr    = (void*)data_ptr;                                               \
                 at.numel_ = numel;                                                         \
                 at.ndim   = ndim;                                                          \
                 for(int i = 0; i < ndim && i < 8; i++)                                     \
                 {                                                                          \
                     at.shape[i]   = shape[i];                                              \
                     at.strides[i] = strides[i];                                            \
                 }                                                                          \
                 at.dtype_    = (AiterDtype)dtype;                                          \
                 at.device_id = device_id;                                                  \
                 return at;                                                                 \
             }),                                                                            \
             pybind11::arg("data_ptr"),                                                     \
             pybind11::arg("numel"),                                                        \
             pybind11::arg("ndim"),                                                         \
             pybind11::arg("shape"),                                                        \
             pybind11::arg("strides"),                                                      \
             pybind11::arg("dtype"),                                                        \
             pybind11::arg("device_id"))                                                    \
        .def_readwrite("numel_", &aiter_tensor_t::numel_)                                   \
        .def_readwrite("ndim", &aiter_tensor_t::ndim)                                       \
        .def_readwrite("device_id", &aiter_tensor_t::device_id);

#define ACTIVATION_PYBIND                                \
    m.def("silu_and_mul",                                \
          &aiter::silu_and_mul,                          \
          "Activation function used in SwiGLU. "         \
          "When limit > 0, clamps x to max=limit "       \
          "and y to [-limit, limit] before computing.",  \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("limit") = 0.0f);                      \
    m.def("swiglu_and_mul",                              \
          &aiter::swiglu_and_mul,                        \
          "Activation function used in GPT-OSS SwiGLU.", \
          py::arg("out"),                                \
          py::arg("input"));                             \
    m.def("silu_and_mul_bias",                           \
          &aiter::silu_and_mul_bias,                     \
          "SiLU gating with per-expert bias.",           \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("expert_ids"),                         \
          py::arg("bias"));                              \
    m.def("swiglu_and_mul_bias",                         \
          &aiter::swiglu_and_mul_bias,                   \
          "SwiGLU gating with per-expert bias.",         \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("expert_ids"),                         \
          py::arg("bias"));                              \
    m.def("gelu_and_mul_bias",                           \
          &aiter::gelu_and_mul_bias,                     \
          "GELU gating with per-expert bias.",           \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("expert_ids"),                         \
          py::arg("bias"));                              \
    m.def("scaled_silu_and_mul",                         \
          &aiter::scaled_silu_and_mul,                   \
          "Activation function used in scaled SwiGLU.",  \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("scale"));                             \
    m.def("silu_and_mul_mxfp8",                          \
          &aiter::silu_and_mul_mxfp8,                    \
          "silu_and_mul with a group-32 MXFP8 output "   \
          "(E4M3 codes, E8M0 scales). gfx950 only.",     \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("scale"),                              \
          py::arg("limit") = 0.0f);                      \
    m.def("silu_and_mul_quant",                          \
          &aiter::silu_and_mul_quant,                    \
          "Fused silu_and_mul with per-group "           \
          "quantization to fp4 or fp8.",                 \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("scale"),                              \
          py::arg("group_size"),                         \
          py::arg("limit")         = 0.0f,               \
          py::arg("shuffle_scale") = false);             \
    m.def("situv2_and_mul_quant",                        \
          &aiter::situv2_and_mul_quant,                  \
          "Fused SiTUv2 and per-token FP8 quantization." \
          " Requires group_size == d.",                  \
          py::arg("out"),                                \
          py::arg("input"),                              \
          py::arg("scale"),                              \
          py::arg("group_size"),                         \
          py::arg("beta"),                               \
          py::arg("linear_beta"),                        \
          py::arg("shuffle_scale") = false);             \
    m.def("gelu_and_mul",                                \
          &aiter::gelu_and_mul,                          \
          "Activation function used in GELU.",           \
          py::arg("out"),                                \
          py::arg("input"));                             \
    m.def("gelu_fast",                                   \
          &aiter::gelu_fast,                             \
          "Activation function used in GELU fast.",      \
          py::arg("out"),                                \
          py::arg("input"));                             \
    m.def("relu2",                                       \
          &aiter::relu2,                                 \
          "Plain ReLU^2 activation (no gating multiply).",\
          py::arg("out"),                                 \
          py::arg("input"));                              \
    m.def("gelu_tanh_and_mul",                           \
          &aiter::gelu_tanh_and_mul,                     \
          "Activation function used in GELU tanh.",      \
          py::arg("out"),                                \
          py::arg("input"));

#define AITER_OPERATOR_PYBIND                                                   \
    m.def("add", &aiter_add, "apply for add with transpose and broadcast.");    \
    m.def("mul", &aiter_mul, "apply for mul with transpose and broadcast.");    \
    m.def("sub", &aiter_sub, "apply for sub with transpose and broadcast.");    \
    m.def("div", &aiter_div, "apply for div with transpose and broadcast.");    \
    m.def("add_", &aiter_add_, "apply for add_ with transpose and broadcast."); \
    m.def("mul_", &aiter_mul_, "apply for mul_ with transpose and broadcast."); \
    m.def("sub_", &aiter_sub_, "apply for sub_ with transpose and broadcast."); \
    m.def("div_", &aiter_div_, "apply for div_ with transpose and broadcast."); \
    m.def("binary_host_scalar", &binary_host_scalar, "apply add / sub / mul with a host scalar.");
#define AITER_UNARY_PYBIND                                                        \
    AITER_SET_STREAM_PYBIND;                                                      \
    m.def(                                                                        \
        "sigmoid", &aiter_sigmoid, "apply for sigmoid.", py::arg("out"), py::arg("input")); \
    m.def("tanh", &aiter_tanh, "apply for tanh.", py::arg("out"), py::arg("input"));

#define ATTENTION_ASM_PYBIND                        \
    m.def("pa_fwd_asm",                             \
          &pa_fwd,                                  \
          "pa_fwd",                                 \
          py::arg("Q"),                             \
          py::arg("K"),                             \
          py::arg("V"),                             \
          py::arg("block_tables"),                  \
          py::arg("context_lens"),                  \
          py::arg("block_tables_stride0"),          \
          py::arg("max_qlen")       = 1,            \
          py::arg("K_QScale")       = std::nullopt, \
          py::arg("V_QScale")       = std::nullopt, \
          py::arg("out_")           = std::nullopt, \
          py::arg("qo_indptr")      = std::nullopt, \
          py::arg("high_precision") = 1,            \
          py::arg("kernelName")     = std::nullopt);    \
    m.def("pa_ps_fwd_asm",                          \
          &pa_ps_fwd,                               \
          "pa_ps_fwd",                              \
          py::arg("Q"),                             \
          py::arg("K"),                             \
          py::arg("V"),                             \
          py::arg("kv_indptr"),                     \
          py::arg("kv_indices"),                    \
          py::arg("context_lens"),                  \
          py::arg("softmax_scale"),                 \
          py::arg("max_qlen")       = 1,            \
          py::arg("K_QScale")       = std::nullopt, \
          py::arg("V_QScale")       = std::nullopt, \
          py::arg("out_")           = std::nullopt, \
          py::arg("qo_indptr")      = std::nullopt, \
          py::arg("work_indptr")    = std::nullopt, \
          py::arg("work_info")      = std::nullopt, \
          py::arg("splitData")      = std::nullopt, \
          py::arg("splitLse")       = std::nullopt, \
          py::arg("mask")           = 0,            \
          py::arg("high_precision") = 1,            \
          py::arg("kernelName")     = std::nullopt, \
          py::arg("quant_type")     = QuantType::per_Token);

#define ATTENTION_CK_PYBIND            \
    m.def("pa_fwd_naive",              \
          &pa_fwd_naive,               \
          "pa_fwd_naive",              \
          py::arg("Q"),                \
          py::arg("K"),                \
          py::arg("V"),                \
          py::arg("block_tables"),     \
          py::arg("context_lens"),     \
          py::arg("k_dequant_scales"), \
          py::arg("v_dequant_scales"), \
          py::arg("max_seq_len"),      \
          py::arg("num_kv_heads"),     \
          py::arg("scale_s"),          \
          py::arg("scale_k"),          \
          py::arg("scale_v"),          \
          py::arg("block_size"),       \
          py::arg("quant_algo"),       \
          py::arg("out_") = std::nullopt);

#define ATTENTION_PYBIND m.def("paged_attention_rocm", &paged_attention);

#define BATCHED_GEMM_A8W8_PYBIND            \
    m.def("batched_gemm_a8w8",              \
          &batched_gemm_a8w8,               \
          "batched_gemm_a8w8",              \
          py::arg("XQ"),                    \
          py::arg("WQ"),                    \
          py::arg("x_scale"),               \
          py::arg("w_scale"),               \
          py::arg("Out"),                   \
          py::arg("bias")   = std::nullopt, \
          py::arg("splitK") = 0);

#define BATCHED_GEMM_BF16_PYBIND            \
    m.def("batched_gemm_bf16",              \
          &batched_gemm_bf16,               \
          "batched_gemm_bf16",              \
          py::arg("XQ"),                    \
          py::arg("WQ"),                    \
          py::arg("Out"),                   \
          py::arg("bias")   = std::nullopt, \
          py::arg("splitK") = 0);

#define BATCHED_GEMM_A8W8_TUNE_PYBIND \
    m.def("batched_gemm_a8w8_tune",   \
          &batched_gemm_a8w8_tune,    \
          "batched_gemm_a8w8_tune",   \
          py::arg("XQ"),              \
          py::arg("WQ"),              \
          py::arg("x_scale"),         \
          py::arg("w_scale"),         \
          py::arg("Out"),             \
          py::arg("kernelId") = 0,    \
          py::arg("splitK")   = 0);

#define DEEPGEMM_PYBIND                      \
    m.def("deepgemm",                        \
          &deepgemm,                         \
          "deepgemm",                        \
          py::arg("XQ"),                     \
          py::arg("WQ"),                     \
          py::arg("Y"),                      \
          py::arg("group_layout"),           \
          py::arg("x_scale") = std::nullopt, \
          py::arg("w_scale") = std::nullopt);

// OPUS exact-kid bindings; blockscale scale tensors are required.
#define OPUS_GEMM_A16W16_LAUNCH_PYBIND        \
    m.def("opus_gemm_a16w16_launch",          \
          &opus_gemm_a16w16_launch,            \
          "opus_gemm_a16w16_launch",          \
          py::arg("XQ"),                      \
          py::arg("WQ"),                      \
          py::arg("Y"),                       \
          py::arg("bias"),                    \
          py::arg("workspace"),               \
          py::arg("kid"),                     \
          py::arg("split_k"));

#define OPUS_GEMM_A16W16_GROUPED_LAUNCH_PYBIND \
    m.def("opus_gemm_a16w16_grouped_launch",   \
          &opus_gemm_a16w16_grouped_launch,    \
          "opus_gemm_a16w16_grouped_launch",   \
          py::arg("XQ"),                       \
          py::arg("WQ"),                       \
          py::arg("Y"),                        \
          py::arg("group"),                    \
          py::arg("workspace"),                \
          py::arg("kid"),                      \
          py::arg("masked"));

#define OPUS_GEMM_A16W16_K_GROUPED_LAUNCH_PYBIND \
    m.def("opus_gemm_a16w16_k_grouped_launch",   \
          &opus_gemm_a16w16_k_grouped_launch,    \
          "opus_gemm_a16w16_k_grouped_launch",   \
          py::arg("XQ"),                         \
          py::arg("WQ"),                         \
          py::arg("Y"),                          \
          py::arg("grouped_layout"),             \
          py::arg("C"),                          \
          py::arg("workspace"),                  \
          py::arg("kid"),                        \
          py::arg("seg_len"),                    \
          py::arg("pad") = true);

#define OPUS_GEMM_A8W8_BLOCKSCALE_GROUPED_LAUNCH_PYBIND \
    m.def("opus_gemm_a8w8_blockscale_grouped_launch",   \
          &opus_gemm_a8w8_blockscale_grouped_launch,    \
          "opus_gemm_a8w8_blockscale_grouped_launch",   \
          py::arg("XQ"),                                \
          py::arg("WQ"),                                \
          py::arg("Y"),                                 \
          py::arg("x_scale"),                           \
          py::arg("w_scale"),                           \
          py::arg("group"),                             \
          py::arg("workspace"),                         \
          py::arg("kid"),                               \
          py::arg("masked"),                            \
          py::arg("strict") = false);

#define OPUS_GEMM_A8W8_BLOCKSCALE_K_GROUPED_LAUNCH_PYBIND \
    m.def("opus_gemm_a8w8_blockscale_k_grouped_launch",   \
          &opus_gemm_a8w8_blockscale_k_grouped_launch,    \
          "opus_gemm_a8w8_blockscale_k_grouped_launch",   \
          py::arg("XQ"),                                  \
          py::arg("WQ"),                                  \
          py::arg("Y"),                                   \
          py::arg("x_scale"),                             \
          py::arg("w_scale"),                             \
          py::arg("grouped_layout"),                      \
          py::arg("C"),                                   \
          py::arg("workspace"),                           \
          py::arg("kid"),                                 \
          py::arg("seg_len"),                             \
          py::arg("pad") = true,                          \
          py::arg("strict") = false);

#define OPUS_GEMM_A8W8_LAUNCH_PYBIND     \
    m.def("opus_gemm_a8w8_launch",       \
          &opus_gemm_a8w8_launch,        \
          "opus_gemm_a8w8_launch",       \
          py::arg("XQ"),                 \
          py::arg("WQ"),                 \
          py::arg("Y"),                  \
          py::arg("kid"));

#define OPUS_GEMM_A8W8_BLOCKSCALE_LAUNCH_PYBIND \
    m.def("opus_gemm_a8w8_blockscale_launch",   \
          &opus_gemm_a8w8_blockscale_launch,    \
          "opus_gemm_a8w8_blockscale_launch",   \
          py::arg("XQ"),                        \
          py::arg("WQ"),                        \
          py::arg("Y"),                         \
          py::arg("x_scale"),                   \
          py::arg("w_scale"),                   \
          py::arg("kid"));

#define OPUS_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_LAUNCH_PYBIND \
    m.def("opus_gemm_a8w8_blockscale_bpreshuffle_launch",   \
          &opus_gemm_a8w8_blockscale_bpreshuffle_launch,    \
          "opus_gemm_a8w8_blockscale_bpreshuffle_launch",   \
          py::arg("XQ"),                                    \
          py::arg("WQ"),                                    \
          py::arg("x_scale"),                               \
          py::arg("w_scale"),                               \
          py::arg("Y"),                                     \
          py::arg("kid"),                                     \
          py::arg("workspace") = std::nullopt);

#define OPUS_GEMM_A8W8_BLOCKSCALE_MXFP8_LAUNCH_PYBIND \
    m.def("opus_gemm_a8w8_blockscale_mxfp8_launch",   \
          &opus_gemm_a8w8_blockscale_mxfp8_launch,    \
          "opus_gemm_a8w8_blockscale_mxfp8_launch",   \
          py::arg("XQ"),                              \
          py::arg("WQ"),                              \
          py::arg("x_scale"),                         \
          py::arg("w_scale"),                         \
          py::arg("Y"),                               \
          py::arg("kid"));

#define OPUS_GEMM_A8W8_MXFP8_LAUNCH_PYBIND               \
    m.def("opus_gemm_a8w8_mxfp8_launch",                 \
          &opus_gemm_a8w8_mxfp8_launch,                  \
          "opus_gemm_a8w8_mxfp8_launch",                 \
          py::arg("XQ"),                                 \
          py::arg("WQ"),                                 \
          py::arg("Y"),                                  \
          py::arg("x_scale"),                            \
          py::arg("w_scale"),                            \
          py::arg("workspace"),                          \
          py::arg("kid"),                                \
          py::arg("split_k"));                           \
    m.def("opus_gemm_a8w8_mxfp8_bpreshuffle_launch",     \
          &opus_gemm_a8w8_mxfp8_bpreshuffle_launch,      \
          "opus_gemm_a8w8_mxfp8_bpreshuffle_launch",     \
          py::arg("XQ"),                                 \
          py::arg("WQ"),                                 \
          py::arg("Y"),                                  \
          py::arg("x_scale"),                            \
          py::arg("w_scale"),                            \
          py::arg("workspace"),                          \
          py::arg("kid"),                                \
          py::arg("split_k"));

#define OPUS_GEMM_A4W4_LAUNCH_PYBIND     \
    m.def("opus_gemm_a4w4_launch",       \
          &opus_gemm_a4w4_launch,        \
          "opus_gemm_a4w4_launch",       \
          py::arg("XQ"),                 \
          py::arg("WQ"),                 \
          py::arg("Y"),                  \
          py::arg("x_scale"),            \
          py::arg("w_scale"),            \
          py::arg("workspace"),          \
          py::arg("kid"),                \
          py::arg("split_k"));

#define OPUS_GEMM_A4W4_BPRESHUFFLE_LAUNCH_PYBIND     \
    m.def("opus_gemm_a4w4_bpreshuffle_launch",       \
          &opus_gemm_a4w4_bpreshuffle_launch,        \
          "opus_gemm_a4w4_bpreshuffle_launch",       \
          py::arg("XQ"),                 \
          py::arg("WQ"),                 \
          py::arg("Y"),                  \
          py::arg("x_scale"),            \
          py::arg("w_scale"),            \
          py::arg("workspace"),          \
          py::arg("kid"),                \
          py::arg("split_k"));

#define OPUS_GEMM_A4W4_K_GROUPED_LAUNCH_PYBIND \
    m.def("opus_gemm_a4w4_k_grouped_launch",   \
          &opus_gemm_a4w4_k_grouped_launch,    \
          "opus_gemm_a4w4_k_grouped_launch",   \
          py::arg("XQ"),                       \
          py::arg("WQ"),                       \
          py::arg("Y"),                        \
          py::arg("x_scale"),                  \
          py::arg("w_scale"),                  \
          py::arg("grouped_layout"),           \
          py::arg("C"),                        \
          py::arg("workspace"),                \
          py::arg("kid"),                      \
          py::arg("seg_len"));

#define OPUS_GEMM_A8W8_MXSCALE_BMM_LAUNCH_PYBIND          \
    m.def("opus_gemm_a8w8_mxscale_bmm_launch",           \
          &opus_gemm_a8w8_mxscale_bmm_launch,             \
          "opus_gemm_a8w8_mxscale_bmm_launch",           \
          py::arg("XQ"),                                  \
          py::arg("WQ"),                                  \
          py::arg("Y"),                                   \
          py::arg("x_scale"),                             \
          py::arg("w_scale"),                             \
          py::arg("workspace"),                           \
          py::arg("kid"),                                 \
          py::arg("split_k"));

#define OPUS_MOE_PYBIND                                                            \
    m.def("opus_moe_stage2_a8w4_decode_fwd",                                        \
          &opus_moe_stage2_a8w4_decode_fwd,                                         \
          "A8W4 decode Opus MoE stage2 direct atomic output path",                  \
          py::arg("inter_states"),                                                  \
          py::arg("w2"),                                                            \
          py::arg("a2_scale"),                                                      \
          py::arg("w2_scale"),                                                      \
          py::arg("sorted_token_ids"),                                              \
          py::arg("sorted_weights"),                                                \
          py::arg("sorted_expert_ids"),                                             \
          py::arg("num_valid_ids"),                                                 \
          py::arg("out"),                                                           \
          py::arg("token_num"),                                                     \
          py::arg("topk"),                                                          \
          py::arg("block_m"),                                                       \
          py::arg("kernel_id"),                                                     \
          py::arg("inter_dim_pad"));                                                \
    m.def("opus_moe_stage2_reduce_token_slot_route_output_fwd",                     \
          &opus_moe_stage2_reduce_token_slot_route_output_fwd,                      \
          "Opus MoE route-output topk reduce",                                      \
          py::arg("route_out"),                                                     \
          py::arg("out"),                                                           \
          py::arg("topk"),                                                          \
          py::arg("block_n") = -1);                                                  \
    m.def("opus_moe_stage1_a8w4_fwd",                                                \
          &opus_moe_stage1_a8w4_fwd,                                                 \
          "A8W4 Opus MoE stage1 path",                                               \
          py::arg("hidden_states"),                                                  \
          py::arg("w1"),                                                             \
          py::arg("hidden_scale"),                                                   \
          py::arg("w1_scale"),                                                       \
          py::arg("bias"),                                                           \
          py::arg("sorted_token_ids"),                                               \
          py::arg("sorted_expert_ids"),                                              \
          py::arg("num_valid_ids"),                                                  \
          py::arg("out"),                                                            \
          py::arg("out_scale"),                                                      \
          py::arg("topk"),                                                           \
          py::arg("block_m"),                                                        \
          py::arg("kernelName"),                                                     \
          py::arg("inter_dim_pad"),                                                  \
          py::arg("activation"),                                                     \
          py::arg("swiglu_limit"),                                                   \
          py::arg("situ_beta"),                                                      \
          py::arg("situ_linear_beta"))

#define CACHE_PYBIND                                                                \
    m.def("swap_blocks",                                                            \
          &aiter::swap_blocks,                                                      \
          py::arg("src"),                                                           \
          py::arg("dst"),                                                           \
          py::arg("block_mapping"));                                                \
    m.def("copy_blocks",                                                            \
          &aiter::copy_blocks,                                                      \
          py::arg("key_caches"),                                                    \
          py::arg("value_caches"),                                                  \
          py::arg("block_mapping"));                                                \
    m.def("reshape_and_cache",                                                      \
          &aiter::reshape_and_cache,                                                \
          py::arg("key"),                                                           \
          py::arg("value"),                                                         \
          py::arg("key_cache"),                                                     \
          py::arg("value_cache"),                                                   \
          py::arg("slot_mapping"),                                                  \
          py::arg("kv_cache_dtype"),                                                \
          py::arg("k_scale")    = std::nullopt,                                     \
          py::arg("v_scale")    = std::nullopt,                                     \
          py::arg("asm_layout") = false);                                           \
    m.def("reshape_and_cache_flash",                                                \
          &aiter::reshape_and_cache_flash);                                         \
    m.def("reshape_and_cache_with_pertoken_quant",                                  \
          &aiter::reshape_and_cache_with_pertoken_quant,                            \
          py::arg("key"),                                                           \
          py::arg("value"),                                                         \
          py::arg("key_cache"),                                                     \
          py::arg("value_cache"),                                                   \
          py::arg("k_dequant_scales"),                                              \
          py::arg("v_dequant_scales"),                                              \
          py::arg("slot_mapping"),                                                  \
          py::arg("asm_layout"));                                                   \
    m.def("reshape_and_cache_with_block_quant",                                     \
          &aiter::reshape_and_cache_with_block_quant);                              \
    m.def("reshape_and_cache_with_block_quant_for_asm_pa",                          \
          &aiter::reshape_and_cache_with_block_quant_for_asm_pa,                    \
          py::arg("key"),                                                           \
          py::arg("value"),                                                         \
          py::arg("key_cache"),                                                     \
          py::arg("value_cache"),                                                   \
          py::arg("k_dequant_scales"),                                              \
          py::arg("v_dequant_scales"),                                              \
          py::arg("slot_mapping"),                                                  \
          py::arg("asm_layout"),                                                    \
          py::arg("ori_block_size") = 128);                                         \
    m.def("concat_and_cache_mla",                                                   \
          &aiter::concat_and_cache_mla,                                             \
          py::arg("kv_c"),                                                          \
          py::arg("k_pe"),                                                          \
          py::arg("kv_cache"),                                                      \
          py::arg("slot_mapping"),                                                  \
          py::arg("kv_cache_dtype"),                                                \
          py::arg("scale"));                                                        \
    m.def("concat_and_cache_mla_seg",                                               \
          &aiter::concat_and_cache_mla_seg,                                         \
          py::arg("kv_c"),                                                          \
          py::arg("k_pe"),                                                          \
          py::arg("kv_cache"),                                                      \
          py::arg("slot_mapping"),                                                  \
          py::arg("kv_cache_dtype"),                                                \
          py::arg("scale"));                                                        \
    m.def("indexer_k_quant_and_cache",                                              \
          &aiter::indexer_k_quant_and_cache,                                        \
          py::arg("k"),                                                             \
          py::arg("kv_cache"),                                                      \
          py::arg("slot_mapping"),                                                  \
          py::arg("quant_block_size"),                                              \
          py::arg("scale_fmt"),                                                     \
          py::arg("preshuffle") = false);                                           \
    m.def("indexer_qk_rope_quant_and_cache",                                        \
          &aiter::indexer_qk_rope_quant_and_cache,                                  \
          py::arg("q"),                                                             \
          py::arg("q_out"),                                                         \
          py::arg("weights"),                                                       \
          py::arg("weights_out"),                                                   \
          py::arg("k"),                                                             \
          py::arg("kv_cache"),                                                      \
          py::arg("slot_mapping"),                                                  \
          py::arg("norm_weight"),                                                   \
          py::arg("norm_bias"),                                                     \
          py::arg("positions"),                                                     \
          py::arg("cos_cache"),                                                     \
          py::arg("sin_cache"),                                                     \
          py::arg("epsilon"),                                                       \
          py::arg("quant_block_size"),                                              \
          py::arg("scale_fmt"),                                                     \
          py::arg("weights_scale"),                                                 \
          py::arg("preshuffle") = false,                                            \
          py::arg("is_neox") = true,                                                \
          py::arg("compute_all_q_rope") = false,                                    \
          py::arg("q_scale_out") = std::nullopt,                                    \
          py::arg("kv_cache_scale") = std::nullopt,                                 \
          py::arg("scale_layout") = "flydsl",                                     \
          py::arg("rope_dim") = 64);                                               \
    m.def("cp_gather_indexer_k_quant_cache",                                        \
          &aiter::cp_gather_indexer_k_quant_cache,                                  \
          py::arg("kv_cache"),                                                      \
          py::arg("dst_k"),                                                         \
          py::arg("dst_scale"),                                                     \
          py::arg("block_table"),                                                   \
          py::arg("cu_seq_lens"),                                                   \
          py::arg("preshuffle") = false);                                           \
    m.def("fused_qk_rope_concat_and_cache_mla",                                     \
          &aiter::fused_qk_rope_concat_and_cache_mla,                               \
          py::arg("q_nope"),                                                        \
          py::arg("q_pe"),                                                          \
          py::arg("kv_c"),                                                          \
          py::arg("k_pe"),                                                          \
          py::arg("kv_cache"),                                                      \
          py::arg("q_out"),                                                         \
          py::arg("slot_mapping"),                                                  \
          py::arg("k_scale"),                                                       \
          py::arg("q_scale"),                                                       \
          py::arg("positions"),                                                     \
          py::arg("cos_cache"),                                                     \
          py::arg("sin_cache"),                                                     \
          py::arg("is_neox"),                                                       \
          py::arg("is_nope_first"),                                                 \
          py::arg("compute_all_q_rope") = false);                                   \
    m.def("fused_qk_concat_and_cache_mla",                                          \
          &aiter::fused_qk_concat_and_cache_mla,                                    \
          py::arg("q_nope"),                                                        \
          py::arg("q_pe"),                                                          \
          py::arg("kv_c"),                                                          \
          py::arg("k_pe"),                                                          \
          py::arg("kv_cache"),                                                      \
          py::arg("q_out"),                                                         \
          py::arg("slot_mapping"),                                                  \
          py::arg("k_scale"),                                                       \
          py::arg("q_scale"),                                                       \
          py::arg("is_nope_first"),                                                 \
          py::arg("compute_all_q") = false);                                        \
    m.def("fused_qk_rope_concat_and_cache_mla_seg",                                 \
          &aiter::fused_qk_rope_concat_and_cache_mla_seg,                           \
          py::arg("q_nope"),                                                        \
          py::arg("q_pe"),                                                          \
          py::arg("kv_c"),                                                          \
          py::arg("k_pe"),                                                          \
          py::arg("kv_cache"),                                                      \
          py::arg("q_out"),                                                         \
          py::arg("slot_mapping"),                                                  \
          py::arg("k_scale"),                                                       \
          py::arg("q_scale"),                                                       \
          py::arg("positions"),                                                     \
          py::arg("cos_cache"),                                                     \
          py::arg("sin_cache"),                                                     \
          py::arg("is_neox"),                                                       \
          py::arg("is_nope_first") = true);

#define CUSTOM_ALL_REDUCE_PYBIND                                                     \
    AITER_SET_STREAM_PYBIND                                                          \
    m.def("init_custom_ar",                                                          \
          &aiter::init_custom_ar,                                                    \
          py::arg("meta_ptr"),                                                       \
          py::arg("rank_data_ptr"),                                                  \
          py::arg("rank_data_sz"),                                                   \
          py::arg("ipc_handle_ptrs"),                                                \
          py::arg("offsets"),                                                        \
          py::arg("rank"),                                                           \
          py::arg("fully_connected"));                                               \
    m.def("all_reduce",                                                              \
          &aiter::all_reduce,                                                        \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("out"),                                                            \
          py::arg("use_new"),                                                        \
          py::arg("open_fp8_quant"),                                                 \
          py::arg("reg_inp_ptr"),                                                    \
          py::arg("reg_inp_bytes"));                                                 \
    m.def("all_reduce_add",                                                          \
          &aiter::all_reduce_add,                                                    \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("addend"),                                                         \
          py::arg("out"),                                                            \
          py::arg("use_new"),                                                        \
          py::arg("open_fp8_quant"),                                                 \
          py::arg("reg_inp_ptr"),                                                    \
          py::arg("reg_inp_bytes"));                                                 \
    m.def("all_reduce_residual",                                                     \
          &aiter::all_reduce_residual,                                               \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("out"),                                                            \
          py::arg("residual"),                                                       \
          py::arg("reg_inp_ptr"),                                                    \
          py::arg("reg_inp_bytes"));                                                 \
    m.def("all_reduce_one_shot",                                                     \
          &aiter::all_reduce_one_shot,                                               \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("registered_input"));                                              \
    m.def("reduce_scatter",                                                          \
          &aiter::reduce_scatter,                                                    \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("out"),                                                            \
          py::arg("m"),                                                              \
          py::arg("n"),                                                              \
          py::arg("k"),                                                              \
          py::arg("split_dim"),                                                      \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"));                                                     \
    m.def("all_gather_reg",                                                          \
          &aiter::all_gather_reg,                                                    \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("out"),                                                            \
          py::arg("dim"));                                                           \
    m.def("all_gather_lastdim_add",                                                  \
          &aiter::all_gather_lastdim_add,                                            \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("out"),                                                            \
          py::arg("add_b"),                                                          \
          py::arg("add_c")     = std::nullopt,                                       \
          py::arg("reg_ptr")   = 0,                                                  \
          py::arg("reg_bytes") = 0);                                                 \
    m.def("all_gather_unreg",                                                        \
          &aiter::all_gather_unreg,                                                  \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("reg_buffer"),                                                     \
          py::arg("out"),                                                            \
          py::arg("reg_bytes"),                                                      \
          py::arg("dim"));                                                           \
    m.def("all_gatherv",                                                             \
          &aiter::all_gatherv,                                                       \
          py::arg("_fa"),                                                            \
          py::arg("inps"),                                                           \
          py::arg("outs"),                                                           \
          py::arg("sizes"),                                                          \
          py::arg("reg_buffer"),                                                     \
          py::arg("reg_bytes"));                                                     \
    m.def("fused_allreduce_rmsnorm",                                                 \
          &aiter::fused_allreduce_rmsnorm,                                           \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("res_inp"),                                                        \
          py::arg("res_out"),                                                        \
          py::arg("out"),                                                            \
          py::arg("w"),                                                              \
          py::arg("eps"),                                                            \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"),                                                      \
          py::arg("use_1stage"),                                                     \
          py::arg("gemma_norm")    = false,                                          \
          py::arg("num_norm_rows") = static_cast<int64_t>(-1),                       \
          py::arg("skip_residual") = false);                                         \
    m.def("fused_allreduce_rmsnorm_pad",                                             \
          &aiter::fused_allreduce_rmsnorm_pad,                                       \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("res_inp"),                                                        \
          py::arg("res_out"),                                                        \
          py::arg("out"),                                                            \
          py::arg("w"),                                                              \
          py::arg("eps"),                                                            \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"),                                                      \
          py::arg("use_1stage"),                                                     \
          py::arg("gemma_norm") = false);                                            \
    m.def("fused_allreduce_rmsnorm_quant",                                           \
          &aiter::fused_allreduce_rmsnorm_quant,                                     \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("res_inp"),                                                        \
          py::arg("res_out"),                                                        \
          py::arg("out"),                                                            \
          py::arg("scale_out"),                                                      \
          py::arg("w"),                                                              \
          py::arg("eps"),                                                            \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"),                                                      \
          py::arg("use_1stage"),                                                     \
          py::arg("gemma_norm")   = false,                                           \
          py::arg("bf16_out_ptr") = static_cast<int64_t>(0));                        \
    m.def("fused_allreduce_rmsnorm_quant_per_group",                                 \
          &aiter::fused_allreduce_rmsnorm_quant_per_group,                           \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("res_inp"),                                                        \
          py::arg("res_out"),                                                        \
          py::arg("out"),                                                            \
          py::arg("scale_out"),                                                      \
          py::arg("w"),                                                              \
          py::arg("eps"),                                                            \
          py::arg("group_size"),                                                     \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"),                                                      \
          py::arg("use_1stage"),                                                     \
          py::arg("bf16_out_ptr")    = static_cast<int64_t>(0),                      \
          py::arg("transpose_scale") = false,                                        \
          py::arg("gemma_norm")      = false);                                       \
    m.def("fused_allreduce_rmsnorm_mxfp4_quant",                                     \
          &aiter::fused_allreduce_rmsnorm_mxfp4_quant,                               \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("res_inp"),                                                        \
          py::arg("res_out"),                                                        \
          py::arg("out"),                                                            \
          py::arg("scale_out"),                                                      \
          py::arg("w"),                                                              \
          py::arg("eps"),                                                            \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"),                                                      \
          py::arg("use_1stage"),                                                     \
          py::arg("bf16_out_ptr")    = static_cast<int64_t>(0),                      \
          py::arg("gemma_norm")      = false,                                        \
          py::arg("hadamard_rotate") = false);                                       \
    m.def("fused_qknorm_allreduce",                                                  \
          &aiter::fused_qknorm_allreduce,                                            \
          py::arg("_fa"),                                                            \
          py::arg("qkv_in"),                                                         \
          py::arg("q_w"),                                                            \
          py::arg("k_w"),                                                            \
          py::arg("q_out"),                                                          \
          py::arg("k_out"),                                                          \
          py::arg("v_out"),                                                          \
          py::arg("eps"),                                                            \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"));                                                     \
    m.def("fused_qknorm_allreduce_rope",                                             \
          &aiter::fused_qknorm_allreduce_rope,                                       \
          py::arg("_fa"),                                                            \
          py::arg("qkv_in"),                                                         \
          py::arg("q_w"),                                                            \
          py::arg("k_w"),                                                            \
          py::arg("q_out"),                                                          \
          py::arg("k_out"),                                                          \
          py::arg("v_out"),                                                          \
          py::arg("cos_sin_cache"),                                                  \
          py::arg("position_ids"),                                                   \
          py::arg("head_dim"),                                                       \
          py::arg("rotary_dim"),                                                     \
          py::arg("eps"),                                                            \
          py::arg("reg_ptr"),                                                        \
          py::arg("reg_bytes"));                                                     \
    m.def("dispose", &aiter::dispose, py::arg("_fa"));                               \
    m.def("meta_size", &aiter::meta_size);                                           \
    m.def("lamportBufferSize", &aiter::lamportBufferSize, py::arg("world_size"));    \
    m.def("initLamport",                                                             \
          &aiter::initLamport,                                                       \
          py::arg("_fa"),                                                            \
          py::arg("self_ptr"),                                                       \
          py::arg("ipc_handle_ptrs"),                                                \
          py::arg("offsets"));                                                       \
    m.def("lamportKernel", &aiter::lamportKernel, py::arg("_fa"), py::arg("numel")); \
    m.def("lamportAllReduce",                                                        \
          &aiter::lamportAllReduce,                                                  \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("out"),                                                            \
          py::arg("kernel"));                                                        \
    m.def("lamportAllReduceAdd",                                                     \
          &aiter::lamportAllReduceAdd,                                               \
          py::arg("_fa"),                                                            \
          py::arg("inp"),                                                            \
          py::arg("other"),                                                          \
          py::arg("out"),                                                            \
          py::arg("kernel"));                                                        \
    m.def("register_input_buffer",                                                   \
          &aiter::register_input_buffer,                                             \
          py::arg("_fa"),                                                            \
          py::arg("self_ptr"),                                                       \
          py::arg("ipc_handle_ptrs"),                                                \
          py::arg("offsets"));                                                       \
    m.def("register_output_buffer",                                                  \
          &aiter::register_output_buffer,                                            \
          py::arg("_fa"),                                                            \
          py::arg("self_ptr"),                                                       \
          py::arg("ipc_handle_ptrs"),                                                \
          py::arg("offsets"));                                                       \
    m.def("get_graph_buffer_count", &aiter::get_graph_buffer_count, py::arg("_fa")); \
    m.def("get_graph_buffer_ipc_meta",                                               \
          &aiter::get_graph_buffer_ipc_meta,                                         \
          py::arg("_fa"),                                                            \
          py::arg("handle_out"),                                                     \
          py::arg("offset_out"));                                                    \
    m.def("register_graph_buffers",                                                  \
          &aiter::register_graph_buffers,                                            \
          py::arg("_fa"),                                                            \
          py::arg("handle_ptrs"),                                                    \
          py::arg("offset_ptrs"));                                                   \
    m.def("allocate_meta_buffer", &aiter::allocate_meta_buffer, py::arg("size"));    \
    m.def("allocate_data_buffer", &aiter::allocate_data_buffer, py::arg("size"));    \
    m.def("free_meta_buffer", &aiter::free_meta_buffer, py::arg("ptr"));             \
    m.def("get_meta_buffer_ipc_handle",                                              \
          &aiter::get_meta_buffer_ipc_handle,                                        \
          py::arg("inp_ptr"),                                                        \
          py::arg("out_handle_ptr"));

#define CUSTOM_PYBIND                                                                           \
    m.def("wvSpltK",                                                                            \
          &aiter::wvSpltK,                                                                      \
          "wvSpltK(Tensor in_a, Tensor in_b, Tensor! out_c, int N_in,"                          \
          "        int CuCount) -> ()");                                                        \
    m.def("wv_splitk_small_fp16_bf16",                                                          \
          &aiter::wv_splitk_small_fp16_bf16_wrapper,                                            \
          py::arg("in_a"),                                                                      \
          py::arg("in_b"),                                                                      \
          py::arg("out_c"),                                                                     \
          py::arg("N_in"),                                                                      \
          py::arg("CuCount"));                                                                  \
    m.def("LLMM1",                                                                              \
          &aiter::LLMM1,                                                                        \
          "LLMM1(Tensor in_a, Tensor in_b, Tensor! out_c, int rows_per_block) -> "              \
          "()");                                                                                \
    m.def("wvSplitKQ",                                                                          \
          &aiter::wvSplitKQ,                                                                    \
          "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor! out_c, Tensor scale_a, Tensor scale_b, " \
          "int CuCount) -> ()");

#define GEMM_A16W16_ASM_PYBIND                   \
    m.def("gemm_a16w16_asm",                     \
          &gemm_a16w16_asm,                      \
          "Asm gemm a16w16",                     \
          py::arg("A"),                          \
          py::arg("B"),                          \
          py::arg("out"),                        \
          py::arg("semaphore"),                  \
          py::arg("bias")        = std::nullopt, \
          py::arg("splitK")      = std::nullopt, \
          py::arg("kernelName")  = std::nullopt, \
          py::arg("bpreshuffle") = false);

#define GEMM_A4W4_BLOCKSCALE_PYBIND                 \
    m.def("gemm_a4w4_blockscale",                   \
          &aiter::torch_itfs::gemm_a4w4_blockscale, \
          "fp4 blockscale gemm",                    \
          py::arg("XQ"),                            \
          py::arg("WQ"),                            \
          py::arg("x_scale"),                       \
          py::arg("w_scale"),                       \
          py::arg("Out"),                           \
          py::arg("splitK")     = 0,                \
          py::arg("kernelName") = "");

#define GEMM_A8W8_BLOCKSCALE_PYBIND  \
    m.def("gemm_a8w8_blockscale",    \
          &gemm_a8w8_blockscale,     \
          "fp8 blockscale gemm",     \
          py::arg("XQ"),             \
          py::arg("WQ"),             \
          py::arg("x_scale"),        \
          py::arg("w_scale"),        \
          py::arg("Out"),            \
          py::arg("splitK")     = 0, \
          py::arg("kernelName") = "");

#define GEMM_A8W8_BLOCKSCALE_TUNE_PYBIND \
    m.def("gemm_a8w8_blockscale_tune",   \
          &gemm_a8w8_blockscale_tune,    \
          "gemm_a8w8_blockscale_tune",   \
          py::arg("XQ"),                 \
          py::arg("WQ"),                 \
          py::arg("x_scale"),            \
          py::arg("w_scale"),            \
          py::arg("Out"),                \
          py::arg("kernelId") = 0,       \
          py::arg("splitK")   = 0);

#define GEMM_A8W8_BLOCKSCALE_CKTILE_PYBIND \
    m.def("gemm_a8w8_blockscale_cktile",   \
          &gemm_a8w8_blockscale_cktile,    \
          "fp8 blockscale gemm cktile",    \
          py::arg("XQ"),                   \
          py::arg("WQ"),                   \
          py::arg("x_scale"),              \
          py::arg("w_scale"),              \
          py::arg("Out"),                  \
          py::arg("preshuffleB") = false,  \
          py::arg("splitK")      = 0,      \
          py::arg("kernelName")  = "");

#define GEMM_A8W8_BLOCKSCALE_CKTILE_TUNE_PYBIND \
    m.def("gemm_a8w8_blockscale_cktile_tune",   \
          &gemm_a8w8_blockscale_cktile_tune,    \
          "gemm_a8w8_blockscale_cktile_tune",   \
          py::arg("XQ"),                        \
          py::arg("WQ"),                        \
          py::arg("x_scale"),                   \
          py::arg("w_scale"),                   \
          py::arg("Out"),                       \
          py::arg("kernelId")    = 0,           \
          py::arg("splitK")      = 0,           \
          py::arg("preshuffleB") = false);

#define GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_PYBIND \
    m.def("gemm_a8w8_blockscale_bpreshuffle",   \
          &gemm_a8w8_blockscale_bpreshuffle,    \
          "fp8 blockscale bpreshuffle gemm",    \
          py::arg("XQ"),                        \
          py::arg("WQ"),                        \
          py::arg("x_scale"),                   \
          py::arg("w_scale"),                   \
          py::arg("Out"),                       \
          py::arg("kernelName") = "");

#define GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_TUNE_PYBIND \
    m.def("gemm_a8w8_blockscale_bpreshuffle_tune",   \
          &gemm_a8w8_blockscale_bpreshuffle_tune,    \
          "gemm_a8w8_blockscale_bpreshuffle_tune",   \
          py::arg("XQ"),                             \
          py::arg("WQ"),                             \
          py::arg("x_scale"),                        \
          py::arg("w_scale"),                        \
          py::arg("Out"),                            \
          py::arg("kernelId") = 0,                   \
          py::arg("splitK")   = 0);

#define GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_CKTILE_PYBIND \
    m.def("gemm_a8w8_blockscale_bpreshuffle_cktile",   \
          &gemm_a8w8_blockscale_bpreshuffle_cktile,    \
          "fp8 blockscale gemm cktile",                \
          py::arg("XQ"),                               \
          py::arg("WQ"),                               \
          py::arg("x_scale"),                          \
          py::arg("w_scale"),                          \
          py::arg("Out"),                              \
          py::arg("preshuffleB") = true,               \
          py::arg("kernelName")  = "");

#define GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_CKTILE_TUNE_PYBIND \
    m.def("gemm_a8w8_blockscale_bpreshuffle_cktile_tune",   \
          &gemm_a8w8_blockscale_bpreshuffle_cktile_tune,    \
          "gemm_a8w8_blockscale_bpreshuffle_cktile_tune",   \
          py::arg("XQ"),                                    \
          py::arg("WQ"),                                    \
          py::arg("x_scale"),                               \
          py::arg("w_scale"),                               \
          py::arg("Out"),                                   \
          py::arg("kernelId")    = 0,                       \
          py::arg("splitK")      = 0,                       \
          py::arg("preshuffleB") = true);

#define GEMM_A4W4_BLOCKSCALE_TUNE_PYBIND                 \
    m.def("gemm_a4w4_blockscale_tune",                   \
          &aiter::torch_itfs::gemm_a4w4_blockscale_tune, \
          "gemm_a4w4_blockscale_tune",                   \
          py::arg("XQ"),                                 \
          py::arg("WQ"),                                 \
          py::arg("x_scale"),                            \
          py::arg("w_scale"),                            \
          py::arg("Out"),                                \
          py::arg("kernelId") = 0,                       \
          py::arg("splitK")   = 0);

#define GEMM_A8W8_PYBIND                    \
    m.def("gemm_a8w8",                      \
          &gemm_a8w8,                       \
          "gemm_a8w8",                      \
          py::arg("XQ"),                    \
          py::arg("WQ"),                    \
          py::arg("x_scale"),               \
          py::arg("w_scale"),               \
          py::arg("Out"),                   \
          py::arg("bias")   = std::nullopt, \
          py::arg("splitK") = 0);

#define GEMM_A8W8_TUNE_PYBIND      \
    m.def("gemm_a8w8_tune",        \
          &gemm_a8w8_tune,         \
          "gemm_a8w8_tune",        \
          py::arg("XQ"),           \
          py::arg("WQ"),           \
          py::arg("x_scale"),      \
          py::arg("w_scale"),      \
          py::arg("Out"),          \
          py::arg("kernelId") = 0, \
          py::arg("splitK")   = 0);
#define GEMM_A8W8_BPRESHUFFLE_PYBIND \
    m.def("gemm_a8w8_bpreshuffle",   \
          &gemm_a8w8_bpreshuffle,    \
          "gemm_a8w8_bpreshuffle",   \
          py::arg("XQ"),             \
          py::arg("WQ"),             \
          py::arg("x_scale"),        \
          py::arg("w_scale"),        \
          py::arg("Out"),            \
          py::arg("splitK") = 0);

#define GEMM_A8W8_BPRESHUFFLE_TUNE_PYBIND \
    m.def("gemm_a8w8_bpreshuffle_tune",   \
          &gemm_a8w8_bpreshuffle_tune,    \
          "gemm_a8w8_bpreshuffle_tune",   \
          py::arg("XQ"),                  \
          py::arg("WQ"),                  \
          py::arg("x_scale"),             \
          py::arg("w_scale"),             \
          py::arg("Out"),                 \
          py::arg("kernelId") = 0,        \
          py::arg("splitK")   = 0);

#define GEMM_A8W8_BPRESHUFFLE_CKTILE_PYBIND \
    m.def("gemm_a8w8_bpreshuffle_cktile",   \
          &gemm_a8w8_bpreshuffle_cktile,    \
          "gemm_a8w8_bpreshuffle_cktile",   \
          py::arg("XQ"),                    \
          py::arg("WQ"),                    \
          py::arg("x_scale"),               \
          py::arg("w_scale"),               \
          py::arg("Out"),                   \
          py::arg("splitK") = 0);

#define GEMM_A8W8_BPRESHUFFLE_CKTILE_TUNE_PYBIND \
    m.def("gemm_a8w8_bpreshuffle_cktile_tune",   \
          &gemm_a8w8_bpreshuffle_cktile_tune,    \
          "gemm_a8w8_bpreshuffle_cktile_tune",   \
          py::arg("XQ"),                         \
          py::arg("WQ"),                         \
          py::arg("x_scale"),                    \
          py::arg("w_scale"),                    \
          py::arg("Out"),                        \
          py::arg("kernelId") = 0,               \
          py::arg("splitK")   = 0);

#define MHA_BWD_ASM_PYBIND                        \
    m.def("fmha_v3_bwd",                          \
          &aiter::torch_itfs::fmha_v3_bwd,        \
          py::arg("dout"),                        \
          py::arg("q"),                           \
          py::arg("k"),                           \
          py::arg("v"),                           \
          py::arg("out"),                         \
          py::arg("softmax_lse"),                 \
          py::arg("dropout_p"),                   \
          py::arg("softmax_scale"),               \
          py::arg("is_causal"),                   \
          py::arg("window_size_left"),            \
          py::arg("window_size_right"),           \
          py::arg("deterministic"),               \
          py::arg("is_v3_atomic_fp32"),           \
          py::arg("how_v3_bf16_cvt"),             \
          py::arg("dq")           = std::nullopt, \
          py::arg("dk")           = std::nullopt, \
          py::arg("dv")           = std::nullopt, \
          py::arg("alibi_slopes") = std::nullopt, \
          py::arg("rng_state")    = std::nullopt, \
          py::arg("gen")          = std::nullopt);

#define ROCSOLGEMM_PYBIND                                                          \
    m.def("rocb_create_extension", &rocb_create_extension, "create_extension");    \
    m.def("rocb_destroy_extension", &rocb_destroy_extension, "destroy_extension"); \
    m.def("rocb_mm", &RocSolIdxBlas, "mm");                                        \
    m.def("rocb_findallsols", &RocFindAllSolIdxBlas, "rocblas_find_all_sols");

#define HIPBSOLGEMM_PYBIND                                                         \
    m.def("hipb_create_extension", &hipb_create_extension, "create_extension");    \
    m.def("hipb_destroy_extension", &hipb_destroy_extension, "destroy_extension"); \
    m.def("hipb_mm",                                                               \
          &hipb_mm,                                                                \
          "hipb_mm",                                                               \
          py::arg("mat1"),                                                         \
          py::arg("mat2"),                                                         \
          py::arg("solution_index"),                                               \
          py::arg("bias")        = std::nullopt,                                   \
          py::arg("out_dtype")   = std::nullopt,                                   \
          py::arg("scaleA")      = std::nullopt,                                   \
          py::arg("scaleB")      = std::nullopt,                                   \
          py::arg("scaleOut")    = std::nullopt,                                   \
          py::arg("bpreshuffle") = std::nullopt,                                   \
          py::arg("use_gelu")    = std::nullopt);                                     \
    m.def("hipb_findallsols",                                                      \
          &hipb_findallsols,                                                       \
          "hipb_findallsols",                                                      \
          py::arg("mat1"),                                                         \
          py::arg("mat2"),                                                         \
          py::arg("bias")        = std::nullopt,                                   \
          py::arg("out_dtype")   = std::nullopt,                                   \
          py::arg("scaleA")      = std::nullopt,                                   \
          py::arg("scaleB")      = std::nullopt,                                   \
          py::arg("scaleC")      = std::nullopt,                                   \
          py::arg("bpreshuffle") = false,                                          \
          py::arg("use_gelu")    = false);                                            \
    m.def("getHipblasltKernelName", &getHipblasltKernelName);

#define LIBMHA_BWD_PYBIND                         \
    m.def("libmha_bwd",                           \
          &aiter::torch_itfs::mha_bwd,            \
          py::arg("dout"),                        \
          py::arg("q"),                           \
          py::arg("k"),                           \
          py::arg("v"),                           \
          py::arg("out"),                         \
          py::arg("softmax_lse"),                 \
          py::arg("dropout_p"),                   \
          py::arg("softmax_scale"),               \
          py::arg("is_causal"),                   \
          py::arg("window_size_left"),            \
          py::arg("window_size_right"),           \
          py::arg("deterministic"),               \
          py::arg("dq")           = std::nullopt, \
          py::arg("dk")           = std::nullopt, \
          py::arg("dv")           = std::nullopt, \
          py::arg("dbias")        = std::nullopt, \
          py::arg("bias")         = std::nullopt, \
          py::arg("alibi_slopes") = std::nullopt, \
          py::arg("rng_state")    = std::nullopt, \
          py::arg("gen")          = std::nullopt);

#define MHA_VARLEN_BWD_ASM_PYBIND                        \
    m.def("fmha_v3_varlen_bwd",                          \
          &aiter::torch_itfs::fmha_v3_varlen_bwd,        \
          py::arg("dout"),                               \
          py::arg("q"),                                  \
          py::arg("k"),                                  \
          py::arg("v"),                                  \
          py::arg("out"),                                \
          py::arg("softmax_lse"),                        \
          py::arg("cu_seqlens_q"),                       \
          py::arg("cu_seqlens_k"),                       \
          py::arg("max_seqlen_q"),                       \
          py::arg("max_seqlen_k"),                       \
          py::arg("dropout_p"),                          \
          py::arg("softmax_scale"),                      \
          py::arg("zero_tensors"),                       \
          py::arg("is_causal"),                          \
          py::arg("window_size_left"),                   \
          py::arg("window_size_right"),                  \
          py::arg("deterministic"),                      \
          py::arg("is_v3_atomic_fp32"),                  \
          py::arg("how_v3_bf16_cvt"),                    \
          py::arg("dq")                  = std::nullopt, \
          py::arg("dk")                  = std::nullopt, \
          py::arg("dv")                  = std::nullopt, \
          py::arg("alibi_slopes")        = std::nullopt, \
          py::arg("rng_state")           = std::nullopt, \
          py::arg("gen")                 = std::nullopt, \
          py::arg("cu_seqlens_q_padded") = std::nullopt, \
          py::arg("cu_seqlens_k_padded") = std::nullopt);

#define MHA_BWD_PYBIND                            \
    m.def("mha_bwd",                              \
          &aiter::torch_itfs::mha_bwd,            \
          py::arg("dout"),                        \
          py::arg("q"),                           \
          py::arg("k"),                           \
          py::arg("v"),                           \
          py::arg("out"),                         \
          py::arg("softmax_lse"),                 \
          py::arg("dropout_p"),                   \
          py::arg("softmax_scale"),               \
          py::arg("is_causal"),                   \
          py::arg("window_size_left"),            \
          py::arg("window_size_right"),           \
          py::arg("deterministic"),               \
          py::arg("dq")           = std::nullopt, \
          py::arg("dk")           = std::nullopt, \
          py::arg("dv")           = std::nullopt, \
          py::arg("dbias")        = std::nullopt, \
          py::arg("bias")         = std::nullopt, \
          py::arg("alibi_slopes") = std::nullopt, \
          py::arg("rng_state")    = std::nullopt, \
          py::arg("gen")          = std::nullopt, \
          py::arg("sink")         = std::nullopt, \
          py::arg("d_sink")       = std::nullopt);

#define MHA_FWD_ASM_PYBIND                        \
    m.def("fmha_v3_fwd",                          \
          &aiter::torch_itfs::fmha_v3_fwd,        \
          py::arg("q"),                           \
          py::arg("k"),                           \
          py::arg("v"),                           \
          py::arg("dropout_p"),                   \
          py::arg("softmax_scale"),               \
          py::arg("is_causal"),                   \
          py::arg("window_size_left"),            \
          py::arg("window_size_right"),           \
          py::arg("return_softmax_lse"),          \
          py::arg("return_dropout_randval"),      \
          py::arg("how_v3_bf16_cvt"),             \
          py::arg("out")          = std::nullopt, \
          py::arg("bias")         = std::nullopt, \
          py::arg("alibi_slopes") = std::nullopt, \
          py::arg("q_descale")    = std::nullopt, \
          py::arg("k_descale")    = std::nullopt, \
          py::arg("v_descale")    = std::nullopt, \
          py::arg("gen")          = std::nullopt);

#define MHA_FWD_PYBIND                             \
    m.def("mha_fwd",                               \
          &aiter::torch_itfs::mha_fwd,             \
          py::arg("q"),                            \
          py::arg("k"),                            \
          py::arg("v"),                            \
          py::arg("dropout_p"),                    \
          py::arg("softmax_scale"),                \
          py::arg("is_causal"),                    \
          py::arg("window_size_left"),             \
          py::arg("window_size_right"),            \
          py::arg("sink_size"),                    \
          py::arg("return_softmax_lse"),           \
          py::arg("return_dropout_randval"),       \
          py::arg("cu_seqlens_q")  = std::nullopt, \
          py::arg("cu_seqlens_kv") = std::nullopt, \
          py::arg("out")           = std::nullopt, \
          py::arg("bias")          = std::nullopt, \
          py::arg("alibi_slopes")  = std::nullopt, \
          py::arg("q_descale")     = std::nullopt, \
          py::arg("k_descale")     = std::nullopt, \
          py::arg("v_descale")     = std::nullopt, \
          py::arg("sink_ptr")      = std::nullopt, \
          py::arg("gen")           = std::nullopt);

#define LIBMHA_FWD_PYBIND                          \
    m.def("libmha_fwd",                            \
          &aiter::torch_itfs::mha_fwd,             \
          py::arg("q"),                            \
          py::arg("k"),                            \
          py::arg("v"),                            \
          py::arg("dropout_p"),                    \
          py::arg("softmax_scale"),                \
          py::arg("is_causal"),                    \
          py::arg("window_size_left"),             \
          py::arg("window_size_right"),            \
          py::arg("sink_size"),                    \
          py::arg("return_softmax_lse"),           \
          py::arg("return_dropout_randval"),       \
          py::arg("cu_seqlens_q")  = std::nullopt, \
          py::arg("cu_seqlens_kv") = std::nullopt, \
          py::arg("out")           = std::nullopt, \
          py::arg("bias")          = std::nullopt, \
          py::arg("alibi_slopes")  = std::nullopt, \
          py::arg("q_descale")     = std::nullopt, \
          py::arg("k_descale")     = std::nullopt, \
          py::arg("v_descale")     = std::nullopt, \
          py::arg("gen")           = std::nullopt);

#define MHA_VARLEN_FWD_ASM_PYBIND                        \
    m.def("fmha_v3_varlen_fwd",                          \
          &aiter::torch_itfs::fmha_v3_varlen_fwd,        \
          py::arg("q"),                                  \
          py::arg("k"),                                  \
          py::arg("v"),                                  \
          py::arg("cu_seqlens_q"),                       \
          py::arg("cu_seqlens_k"),                       \
          py::arg("max_seqlen_q"),                       \
          py::arg("max_seqlen_k"),                       \
          py::arg("min_seqlen_q"),                       \
          py::arg("dropout_p"),                          \
          py::arg("softmax_scale"),                      \
          py::arg("logits_soft_cap"),                    \
          py::arg("zero_tensors"),                       \
          py::arg("is_causal"),                          \
          py::arg("window_size_left"),                   \
          py::arg("window_size_right"),                  \
          py::arg("return_softmax_lse"),                 \
          py::arg("return_dropout_randval"),             \
          py::arg("how_v3_bf16_cvt"),                    \
          py::arg("out")                 = std::nullopt, \
          py::arg("block_table")         = std::nullopt, \
          py::arg("bias")                = std::nullopt, \
          py::arg("alibi_slopes")        = std::nullopt, \
          py::arg("q_descale")           = std::nullopt, \
          py::arg("k_descale")           = std::nullopt, \
          py::arg("v_descale")           = std::nullopt, \
          py::arg("gen")                 = std::nullopt, \
          py::arg("cu_seqlens_q_padded") = std::nullopt, \
          py::arg("cu_seqlens_k_padded") = std::nullopt);

#define MHA_VARLEN_BWD_PYBIND                            \
    m.def("mha_varlen_bwd",                              \
          &aiter::torch_itfs::mha_varlen_bwd,            \
          py::arg("dout"),                               \
          py::arg("q"),                                  \
          py::arg("k"),                                  \
          py::arg("v"),                                  \
          py::arg("out"),                                \
          py::arg("softmax_lse"),                        \
          py::arg("cu_seqlens_q"),                       \
          py::arg("cu_seqlens_k"),                       \
          py::arg("max_seqlen_q"),                       \
          py::arg("max_seqlen_k"),                       \
          py::arg("dropout_p"),                          \
          py::arg("softmax_scale"),                      \
          py::arg("zero_tensors"),                       \
          py::arg("is_causal"),                          \
          py::arg("window_size_left"),                   \
          py::arg("window_size_right"),                  \
          py::arg("deterministic"),                      \
          py::arg("dq")                  = std::nullopt, \
          py::arg("dk")                  = std::nullopt, \
          py::arg("dv")                  = std::nullopt, \
          py::arg("alibi_slopes")        = std::nullopt, \
          py::arg("rng_state")           = std::nullopt, \
          py::arg("gen")                 = std::nullopt, \
          py::arg("cu_seqlens_q_padded") = std::nullopt, \
          py::arg("cu_seqlens_k_padded") = std::nullopt, \
          py::arg("sink")                = std::nullopt, \
          py::arg("d_sink")              = std::nullopt);

#define MOE_CK_2STAGES_PYBIND                          \
    m.def("ck_moe_stage1",                             \
          &ck_moe_stage1,                              \
          py::arg("hidden_states"),                    \
          py::arg("w1"),                               \
          py::arg("w2"),                               \
          py::arg("sorted_token_ids"),                 \
          py::arg("sorted_expert_ids"),                \
          py::arg("num_valid_ids"),                    \
          py::arg("out"),                              \
          py::arg("topk"),                             \
          py::arg("kernelName")        = std::nullopt, \
          py::arg("w1_scale")          = std::nullopt, \
          py::arg("a1_scale")          = std::nullopt, \
          py::arg("block_m")           = 32,           \
          py::arg("sorted_weights")    = std::nullopt, \
          py::arg("quant_type")        = 0,            \
          py::arg("activation")        = 0,            \
          py::arg("splitk")            = 1,            \
          py::arg("non_temporal_load") = false,        \
          py::arg("dst_type")          = std::nullopt, \
          py::arg("is_shuffled")       = true,         \
          py::arg("swiglu_limit")      = 0.0);              \
                                                       \
    m.def("ck_moe_stage2",                             \
          &ck_moe_stage2,                              \
          py::arg("inter_states"),                     \
          py::arg("w1"),                               \
          py::arg("w2"),                               \
          py::arg("sorted_token_ids"),                 \
          py::arg("sorted_expert_ids"),                \
          py::arg("num_valid_ids"),                    \
          py::arg("out"),                              \
          py::arg("topk"),                             \
          py::arg("kernelName")        = std::nullopt, \
          py::arg("w2_scale")          = std::nullopt, \
          py::arg("a2_scale")          = std::nullopt, \
          py::arg("block_m")           = 32,           \
          py::arg("sorted_weights")    = std::nullopt, \
          py::arg("quant_type")        = 0,            \
          py::arg("activation")        = 0,            \
          py::arg("splitk")            = 1,            \
          py::arg("non_temporal_load") = false,        \
          py::arg("dst_type")          = std::nullopt, \
          py::arg("is_shuffled")       = true);

#define MOE_CKTILE_2STAGES_PYBIND                    \
    m.def("cktile_moe_gemm1",                        \
          &cktile_moe_gemm1,                         \
          "cktile_moe_gemm1",                        \
          py::arg("XQ"),                             \
          py::arg("WQ"),                             \
          py::arg("Y"),                              \
          py::arg("sorted_ids"),                     \
          py::arg("sorted_expert_ids"),              \
          py::arg("max_token_ids"),                  \
          py::arg("topk"),                           \
          py::arg("n_padded_zeros") = 0,             \
          py::arg("k_padded_zeros") = 0,             \
          py::arg("topk_weight")    = std::nullopt,  \
          py::arg("x_scale")        = std::nullopt,  \
          py::arg("w_scale")        = std::nullopt,  \
          py::arg("exp_bias")       = std::nullopt,  \
          py::arg("activation")     = 0,             \
          py::arg("block_m")        = 32,            \
          py::arg("split_k")        = 1,             \
          py::arg("kernel_name")    = std::string("")); \
                                                     \
    m.def("cktile_moe_gemm2",                        \
          &cktile_moe_gemm2,                         \
          "cktile_moe_gemm2",                        \
          py::arg("XQ"),                             \
          py::arg("WQ"),                             \
          py::arg("Y"),                              \
          py::arg("sorted_ids"),                     \
          py::arg("sorted_expert_ids"),              \
          py::arg("max_token_ids"),                  \
          py::arg("topk"),                           \
          py::arg("n_padded_zeros") = 0,             \
          py::arg("k_padded_zeros") = 0,             \
          py::arg("topk_weight")    = std::nullopt,  \
          py::arg("x_scale")        = std::nullopt,  \
          py::arg("w_scale")        = std::nullopt,  \
          py::arg("exp_bias")       = std::nullopt,  \
          py::arg("activation")     = 0,             \
          py::arg("block_m")        = 32,            \
          py::arg("split_k")        = 1,             \
          py::arg("kernel_name")    = std::string(""));

#define MHA_VARLEN_FWD_PYBIND                            \
    m.def("mha_varlen_fwd",                              \
          &aiter::torch_itfs::mha_varlen_fwd,            \
          py::arg("q"),                                  \
          py::arg("k"),                                  \
          py::arg("v"),                                  \
          py::arg("cu_seqlens_q"),                       \
          py::arg("cu_seqlens_k"),                       \
          py::arg("max_seqlen_q"),                       \
          py::arg("max_seqlen_k"),                       \
          py::arg("min_seqlen_q"),                       \
          py::arg("dropout_p"),                          \
          py::arg("softmax_scale"),                      \
          py::arg("logits_soft_cap"),                    \
          py::arg("zero_tensors"),                       \
          py::arg("is_causal"),                          \
          py::arg("window_size_left"),                   \
          py::arg("window_size_right"),                  \
          py::arg("sink_size"),                          \
          py::arg("return_softmax_lse"),                 \
          py::arg("return_dropout_randval"),             \
          py::arg("out")                 = std::nullopt, \
          py::arg("block_table")         = std::nullopt, \
          py::arg("bias")                = std::nullopt, \
          py::arg("alibi_slopes")        = std::nullopt, \
          py::arg("q_descale")           = std::nullopt, \
          py::arg("k_descale")           = std::nullopt, \
          py::arg("v_descale")           = std::nullopt, \
          py::arg("gen")                 = std::nullopt, \
          py::arg("cu_seqlens_q_padded") = std::nullopt, \
          py::arg("cu_seqlens_k_padded") = std::nullopt, \
          py::arg("sink_ptr")            = std::nullopt);

#define MHA_BATCH_PREFILL_PYBIND                       \
    m.def("mha_batch_prefill",                         \
          &aiter::torch_itfs::mha_batch_prefill,       \
          py::arg("q"),                                \
          py::arg("k"),                                \
          py::arg("v"),                                \
          py::arg("cu_seqlens_q"),                     \
          py::arg("kv_indptr"),                        \
          py::arg("kv_page_indices"),                  \
          py::arg("max_seqlen_q"),                     \
          py::arg("max_seqlen_k"),                     \
          py::arg("dropout_p"),                        \
          py::arg("softmax_scale"),                    \
          py::arg("logits_soft_cap"),                  \
          py::arg("zero_tensors"),                     \
          py::arg("is_causal"),                        \
          py::arg("window_size_left"),                 \
          py::arg("window_size_right"),                \
          py::arg("sink_size"),                        \
          py::arg("return_softmax_lse"),               \
          py::arg("return_dropout_randval"),           \
          py::arg("out")               = std::nullopt, \
          py::arg("bias")              = std::nullopt, \
          py::arg("alibi_slopes")      = std::nullopt, \
          py::arg("q_descale")         = std::nullopt, \
          py::arg("k_descale")         = std::nullopt, \
          py::arg("v_descale")         = std::nullopt, \
          py::arg("kv_block_descale")  = std::nullopt, \
          py::arg("kv_last_page_lens") = std::nullopt, \
          py::arg("block_table")       = std::nullopt, \
          py::arg("seqlen_k")          = std::nullopt, \
          py::arg("sink_ptr")          = std::nullopt, \
          py::arg("gen")               = std::nullopt);

#define MOE_OP_PYBIND                                                          \
    m.def("topk_softmax",                                                      \
          &aiter::topk_softmax,                                                \
          py::arg("topk_weights"),                                             \
          py::arg("topk_indices"),                                             \
          py::arg("token_expert_indices"),                                     \
          py::arg("gating_output"),                                            \
          py::arg("softmax_workspace"),                                        \
          py::arg("need_renorm"),                                              \
          py::arg("num_shared_experts")         = 0,                           \
          py::arg("shared_expert_scoring_func") = "",                          \
          py::arg("num_valid_rows")             = std::nullopt,                \
          "Apply topk softmax to the gating outputs.");                        \
    m.def("topk_softmax_fused_shared_gate",                                     \
          &aiter::topk_softmax_fused_shared_gate,                               \
          py::arg("topk_weights"),                                             \
          py::arg("topk_indices"),                                             \
          py::arg("token_expert_indices"),                                     \
          py::arg("gating_output"),                                            \
          py::arg("need_renorm"),                                              \
          py::arg("num_shared_experts"),                                       \
          py::arg("shared_expert_scoring_func"),                               \
          py::arg("hidden_states"),                                            \
          py::arg("gate_weight"),                                              \
          py::arg("shared_expert_scale")        = 1.0f,                        \
          py::arg("shared_expert_base")         = -1,                          \
          py::arg("num_valid_rows")             = std::nullopt,                \
          "Apply topk softmax with in-kernel shared-expert gate GEMV "         \
          "(Option A fuse-gate).");                                            \
    m.def("grouped_topk",                                                      \
          &grouped_topk,                                                       \
          py::arg("gating_output"),                                            \
          py::arg("topk_weights"),                                             \
          py::arg("topk_ids"),                                                 \
          py::arg("num_expert_group"),                                         \
          py::arg("topk_grp"),                                                 \
          py::arg("need_renorm"),                                              \
          py::arg("is_softmax")            = true,                             \
          py::arg("routed_scaling_factor") = 1.0f,                             \
          py::arg("num_valid_rows")        = std::nullopt,                     \
          "Apply grouped topk softmax/sigmodd to the gating outputs.");        \
    m.def("biased_grouped_topk",                                               \
          &biased_grouped_topk,                                                \
          py::arg("gating_output"),                                            \
          py::arg("correction_bias"),                                          \
          py::arg("topk_weights"),                                             \
          py::arg("topk_ids"),                                                 \
          py::arg("num_expert_group"),                                         \
          py::arg("topk_grp"),                                                 \
          py::arg("need_renorm"),                                              \
          py::arg("routed_scaling_factor") = 1.0f,                             \
          py::arg("num_valid_rows")        = std::nullopt,                     \
          "Apply biased grouped topk softmax to the gating outputs.");         \
    m.def("topk_reg_mw_supports",                                              \
          &topk_reg_mw_supports,                                               \
          py::arg("num_experts"),                                              \
          py::arg("topk"),                                                     \
          py::arg("gating_dtype"),                                             \
          py::arg("bias_dtype"),                                               \
          py::arg("device_id") = -1);                                          \
    m.def("moe_fused_gate",                                                    \
          &moe_fused_gate,                                                     \
          py::arg("input"),                                                    \
          py::arg("bias"),                                                     \
          py::arg("topk_weights"),                                             \
          py::arg("topk_ids"),                                                 \
          py::arg("num_expert_group"),                                         \
          py::arg("topk_group"),                                               \
          py::arg("topk"),                                                     \
          py::arg("n_share_experts_fusion"),                                   \
          py::arg("routed_scaling_factor") = 1.0,                              \
          py::arg("num_valid_rows")        = std::nullopt,                     \
          "Apply biased grouped topk softmax to the gating outputs.");         \
    m.def("moe_align_block_size",                                              \
          &aiter::moe_align_block_size,                                        \
          "Aligning the number of tokens to be processed by each expert such " \
          "that it is divisible by the block size.");                          \
    m.def("moe_sum", &aiter::moe_sum, "moe_sum(Tensor! input, Tensor output) -> ()");

#define MOE_TOPK_PYBIND                                      \
    m.def("topk_gating",                                     \
          &aiter::topk_gating,                               \
          py::arg("topk_weights"),                           \
          py::arg("topk_indices"),                           \
          py::arg("gating_output"),                          \
          py::arg("correction_bias"),                        \
          py::arg("need_renorm"),                            \
          py::arg("routed_scaling_factor") = 1.0,            \
          py::arg("score_func")            = "sqrtsoftplus", \
          py::arg("num_shared_experts")    = 0,              \
          py::arg("num_valid_rows")        = std::nullopt,   \
          "Fused topk gating: score_func='sqrtsoftplus'|'sigmoid'|'softmax'.");

#define FUSED_MOE_ROUTER_PYBIND                                                \
    m.def("fused_moe_router_impl",                                             \
          &aiter::fused_moe_router_impl,                                       \
          py::arg("gating"),                                                   \
          py::arg("bias"),                                                     \
          py::arg("hidden"),                                                   \
          py::arg("topk_ids"),                                                 \
          py::arg("topk_weights"),                                             \
          py::arg("sorted_ids"),                                               \
          py::arg("sorted_weights"),                                           \
          py::arg("sorted_expert_ids"),                                        \
          py::arg("num_valid_ids"),                                            \
          py::arg("out_fp4"),                                                  \
          py::arg("out_scale"),                                                \
          py::arg("num_experts"),                                              \
          py::arg("topk"),                                                     \
          py::arg("unit_size"),                                                \
          py::arg("group_size"),                                               \
          py::arg("need_renorm"),                                              \
          py::arg("routed_scaling_factor"),                                    \
          py::arg("workspace"),                                                \
          py::arg("expert_mask")              = std::nullopt,                  \
          py::arg("moe_buf")                  = std::nullopt,                  \
          py::arg("num_fused_shared_experts") = 0,                             \
          py::arg("shared_expert_weight")     = 1.0,                           \
          py::arg("ep_rank")                  = 0,                             \
          py::arg("ep_size")                  = 1,                             \
          "Fused MoE routing preamble: topk + moe_sort + MXFP4 quant.");       \
    m.def("fused_moe_router_workspace_size",                                   \
          &aiter::fused_moe_router_workspace_size,                             \
          py::arg("max_tokens"),                                               \
          "workspace bytes for up to max_tokens tokens");

#define MOE_TOPK_CK_PYBIND          \
    m.def("topk_sigmoid",           \
          &aiter::topk_sigmoid,     \
          py::arg("topk_weights"),  \
          py::arg("topk_indices"),  \
          py::arg("gating_output"), \
          "Apply topk sigmoid to the gating outputs.");

#define MOE_SORTING_PYBIND                             \
    m.def("moe_sorting_fwd",                           \
          &moe_sorting_fwd,                            \
          py::arg("topk_ids"),                         \
          py::arg("topk_weights"),                     \
          py::arg("sorted_token_ids"),                 \
          py::arg("sorted_weights"),                   \
          py::arg("sorted_expert_ids"),                \
          py::arg("num_valid_ids"),                    \
          py::arg("moe_buf"),                          \
          py::arg("num_experts"),                      \
          py::arg("unit_size"),                        \
          py::arg("local_expert_mask") = std::nullopt, \
          py::arg("num_local_tokens")  = std::nullopt, \
          py::arg("dispatch_policy")   = 0);

#define MOE_SORTING_OPUS_PYBIND                        \
    m.def("moe_sorting_opus_get_workspace_size",       \
          &moe_sorting_opus_get_workspace_size,        \
          py::arg("tokens"),                           \
          py::arg("num_experts"),                      \
          py::arg("topk"),                             \
          py::arg("dispatch_policy") = 0,              \
          py::arg("device_id")       = -1);            \
    m.def("moe_sorting_opus_fwd",                      \
          &moe_sorting_opus_fwd,                       \
          py::arg("topk_ids"),                         \
          py::arg("topk_weights"),                     \
          py::arg("sorted_token_ids"),                 \
          py::arg("sorted_weights"),                   \
          py::arg("sorted_expert_ids"),                \
          py::arg("num_valid_ids"),                    \
          py::arg("moe_buf"),                          \
          py::arg("num_experts"),                      \
          py::arg("unit_size"),                        \
          py::arg("local_expert_mask") = std::nullopt, \
          py::arg("num_local_tokens")  = std::nullopt, \
          py::arg("workspace")         = std::nullopt, \
          py::arg("dispatch_policy")   = 0,            \
          py::arg("local_topk_ids")    = std::nullopt, \
          py::arg("m_indices")         = std::nullopt, \
          py::arg("reverse_sorted")    = std::nullopt); \
    m.def("mxfp4_moe_sort_quant_fwd",                  \
          &mxfp4_moe_sort_quant_fwd,                   \
          py::arg("hidden_states"),                    \
          py::arg("topk_ids"),                         \
          py::arg("topk_weights"),                     \
          py::arg("sorted_token_ids"),                 \
          py::arg("sorted_weights"),                   \
          py::arg("sorted_expert_ids"),                \
          py::arg("num_valid_ids"),                    \
          py::arg("moe_buf"),                          \
          py::arg("activation_quant"),                 \
          py::arg("activation_scale_token"),           \
          py::arg("num_experts"),                      \
          py::arg("num_local_tokens") = std::nullopt); \
    m.def("fp8_1x128_moe_sort_quant_fwd",              \
          &fp8_1x128_moe_sort_quant_fwd,               \
          py::arg("hidden_states"),                    \
          py::arg("topk_ids"),                         \
          py::arg("topk_weights"),                     \
          py::arg("sorted_token_ids"),                 \
          py::arg("sorted_weights"),                   \
          py::arg("sorted_expert_ids"),                \
          py::arg("num_valid_ids"),                    \
          py::arg("moe_buf"),                          \
          py::arg("activation_quant"),                 \
          py::arg("activation_scale"),                 \
          py::arg("num_experts"),                      \
          py::arg("block_m"),                          \
          py::arg("num_local_tokens") = std::nullopt);

#define MQA_LOGITS_MXFP4_PYBIND                          \
    m.def("mqa_logits_mxfp4_instances",                  \
          &mqa_logits_mxfp4_instances,                   \
          py::arg("device_id"),                          \
          py::arg("out"));                               \
    m.def("mqa_logits_mxfp4_build_schedule",             \
          &mqa_logits_mxfp4_build_schedule,              \
          py::arg("query_start_loc"),                    \
          py::arg("row_ends"),                           \
          py::arg("cu_groups"),                          \
          py::arg("cta_info"),                           \
          py::arg("instance"),                           \
          py::arg("num_ctas"),                           \
          py::arg("cta_resident"));                      \
    m.def("mqa_logits_mxfp4_launch",                     \
          &mqa_logits_mxfp4_launch,                      \
          py::arg("q"),                                  \
          py::arg("q_scale"),                            \
          py::arg("kv_cache"),                           \
          py::arg("kv_scale"),                           \
          py::arg("weights"),                            \
          py::arg("block_tables"),                       \
          py::arg("query_start_loc"),                    \
          py::arg("row_ends"),                           \
          py::arg("cta_info"),                           \
          py::arg("out"),                                \
          py::arg("out_offsets"),                        \
          py::arg("kv_bytes"),                           \
          py::arg("rows"),                               \
          py::arg("num_seqs"),                           \
          py::arg("bt_stride"),                          \
          py::arg("out_stride"),                         \
          py::arg("instance"),                           \
          py::arg("schedule_mode"),                      \
          py::arg("weight_scale"),                       \
          py::arg("tpb_shift"),                          \
          py::arg("cta_target"),                         \
          py::arg("prefill_parts"),                      \
          py::arg("grid"),                               \
          py::arg("device"),                             \
          py::arg("stream"));

#define MQA_TOPK_BF16_PYBIND                             \
    m.def("mqa_topk_bf16_instances",                     \
          &mqa_topk_bf16_instances,                      \
          py::arg("device_id"),                          \
          py::arg("out"));                               \
    m.def("mqa_topk_bf16_workspace_bytes",               \
          &mqa_topk_bf16_workspace_bytes,                \
          py::arg("rows"),                               \
          py::arg("keys"),                               \
          py::arg("cap_row"),                            \
          py::arg("fb_slots"));                          \
    m.def("mqa_topk_bf16_launch",                        \
          &mqa_topk_bf16_launch,                         \
          py::arg("q"),                                  \
          py::arg("k"),                                  \
          py::arg("weights"),                            \
          py::arg("row_starts"),                         \
          py::arg("row_ends"),                           \
          py::arg("indices"),                            \
          py::arg("values"),                             \
          py::arg("workspace"),                          \
          py::arg("workspace_bytes"),                    \
          py::arg("rows"),                               \
          py::arg("keys"),                               \
          py::arg("topk"),                               \
          py::arg("cap_row"),                            \
          py::arg("chunk_keys"),                         \
          py::arg("fb_slots"),                           \
          py::arg("relu"),                               \
          py::arg("instance"),                           \
          py::arg("device"),                             \
          py::arg("stream"));                            \
    m.def("mqa_logits_bf16_launch",                      \
          &mqa_logits_bf16_launch,                       \
          py::arg("q"),                                  \
          py::arg("k"),                                  \
          py::arg("weights"),                            \
          py::arg("row_starts"),                         \
          py::arg("row_ends"),                           \
          py::arg("out"),                                \
          py::arg("rows"),                               \
          py::arg("keys"),                               \
          py::arg("chunk_keys"),                         \
          py::arg("relu"),                               \
          py::arg("instance"),                           \
          py::arg("device"),                             \
          py::arg("stream"));

#define FMHA_FWD_BF16_OPUS_PYBIND                     \
    m.def("fmha_fwd_bf16_opus_fwd",                   \
          &fmha_fwd_bf16_opus_fwd,                    \
          py::arg("q"),                               \
          py::arg("k"),                               \
          py::arg("v"),                               \
          py::arg("out"),                             \
          py::arg("causal"),                          \
          py::arg("softmax_scale"),                   \
          py::arg("lse")              = std::nullopt, \
          py::arg("seqstart_q")       = std::nullopt, \
          py::arg("seqstart_k")       = std::nullopt, \
          py::arg("seqstart_q_pad")   = std::nullopt, \
          py::arg("seqstart_k_pad")   = std::nullopt, \
          py::arg("max_seqlen_q")     = 0,            \
          py::arg("max_seqlen_k")     = 0,            \
          py::arg("window_size_left") = -1,           \
          py::arg("sink")             = std::nullopt);

#define POS_ENCODING_PYBIND                                               \
    m.def("rotary_embedding_fwd", &rotary_embedding, "rotary_embedding"); \
    m.def("batched_rotary_embedding", &batched_rotary_embedding, "batched_rotary_embedding");

#define QUANT_PYBIND                                                     \
    m.def("static_per_tensor_quant", &aiter::static_per_tensor_quant);   \
    m.def("dynamic_per_tensor_quant", &aiter::dynamic_per_tensor_quant); \
    m.def("dynamic_per_token_scaled_quant",                              \
          &aiter::dynamic_per_token_scaled_quant,                        \
          py::arg("out"),                                                \
          py::arg("input"),                                              \
          py::arg("scales"),                                             \
          py::arg("scale_ub")        = std::nullopt,                     \
          py::arg("shuffle_scale")   = false,                            \
          py::arg("num_rows")        = std::nullopt,                     \
          py::arg("num_rows_factor") = 1);                               \
    m.def("dynamic_per_group_scaled_quant",                              \
          &aiter::dynamic_per_group_scaled_quant,                        \
          py::arg("out"),                                                \
          py::arg("input"),                                              \
          py::arg("scales"),                                             \
          py::arg("group_size")      = 32,                               \
          py::arg("shuffle_scale")   = true,                             \
          py::arg("num_rows")        = std::nullopt,                     \
          py::arg("num_rows_factor") = 1,                                \
          py::arg("scale_layout_m32k4") = false,                         \
          py::arg("hadamard_rotate") = false);                           \
    m.def("dynamic_per_group_scaled_quant_fp4",                          \
          &aiter::dynamic_per_group_scaled_quant_fp4,                    \
          py::arg("out"),                                                \
          py::arg("input"),                                              \
          py::arg("scales"),                                             \
          py::arg("group_size")      = 32,                               \
          py::arg("shuffle_scale")   = true,                             \
          py::arg("num_rows")        = std::nullopt,                     \
          py::arg("num_rows_factor") = 1);                               \
    m.def("smooth_per_token_scaled_quant",                               \
          &aiter::smooth_per_token_scaled_quant,                         \
          py::arg("out"),                                                \
          py::arg("input"),                                              \
          py::arg("scales"),                                             \
          py::arg("smooth_scale"),                                       \
          py::arg("smooth_scale_map")      = std::nullopt,               \
          py::arg("shuffle_scale")         = false,                      \
          py::arg("num_rows")              = std::nullopt,               \
          py::arg("num_rows_factor")       = 1,                          \
          py::arg("smooth_scale_map_hash") = std::nullopt,               \
          py::arg("enable_ps")             = true);                                  \
    m.def("moe_smooth_per_token_scaled_quant_v1",                        \
          &aiter::moe_smooth_per_token_scaled_quant_v1,                  \
          py::arg("out"),                                                \
          py::arg("input"),                                              \
          py::arg("scales"),                                             \
          py::arg("smooth_scale"),                                       \
          py::arg("smooth_scale_map"),                                   \
          py::arg("shuffle_scale")         = false,                      \
          py::arg("smooth_scale_map_hash") = std::nullopt,               \
          py::arg("transpose_out")         = false);                             \
    m.def("moe_smooth_per_token_scaled_quant_v2",                        \
          &aiter::moe_smooth_per_token_scaled_quant_v2,                  \
          py::arg("out"),                                                \
          py::arg("input"),                                              \
          py::arg("scales"),                                             \
          py::arg("smooth_scale"),                                       \
          py::arg("sorted_token_ids"),                                   \
          py::arg("sorted_expert_ids"),                                  \
          py::arg("num_valid_ids"),                                      \
          py::arg("block_m"),                                            \
          py::arg("shuffle_scale") = false,                              \
          py::arg("transpose_out") = false);                             \
    m.def("fused_dynamic_mx_quant_moe_sort_hip",                         \
          &aiter::fused_dynamic_mx_quant_moe_sort_hip,                   \
          py::arg("out"),                                                \
          py::arg("scales"),                                             \
          py::arg("input"),                                              \
          py::arg("sorted_ids"),                                         \
          py::arg("num_valid_ids"),                                      \
          py::arg("token_num"),                                          \
          py::arg("block_m"),                                            \
          py::arg("total_routes"),                                       \
          py::arg("group_size")     = 32,                                \
          py::arg("sorted_weights") = py::none());                       \
    m.def("fused_dynamic_mx_quant_moe_sort_hip_bounded",                 \
          &aiter::fused_dynamic_mx_quant_moe_sort_hip_bounded,           \
          py::arg("out"),                                                \
          py::arg("scales"),                                             \
          py::arg("input"),                                              \
          py::arg("sorted_ids"),                                         \
          py::arg("num_valid_ids"),                                      \
          py::arg("token_num"),                                          \
          py::arg("block_m"),                                            \
          py::arg("total_routes"),                                       \
          py::arg("num_experts_upper_bound"),                            \
          py::arg("group_size")     = 32,                                \
          py::arg("sorted_weights") = py::none());                       \
    m.def("mxfp4_moe_sort_hip",                                          \
          &aiter::mxfp4_moe_sort_hip,                                    \
          py::arg("out_scale"),                                          \
          py::arg("scale"),                                              \
          py::arg("sorted_ids"),                                         \
          py::arg("num_valid_ids"),                                      \
          py::arg("token_num"),                                          \
          py::arg("cols"));                                              \
    m.def("partial_transpose",                                           \
          &aiter::partial_transpose,                                     \
          py::arg("out"),                                                \
          py::arg("input"),                                              \
          py::arg("num_rows"));                                          \
    m.def("quant_mxfp4",                                                 \
          &aiter::quant_mxfp4,                                           \
          py::arg("inp"),                                                \
          py::arg("out_packed"),                                         \
          py::arg("out_scale"),                                          \
          py::arg("group_size")     = 32,                                \
          py::arg("round_mode")     = 0,                                 \
          py::arg("e8m0_shuffle")   = false,                             \
          py::arg("a16w4_shuffle")  = false,                             \
          py::arg("gate_up")        = false,                             \
          py::arg("shuffle_weight") = false);                             \
    m.def("quant_mxfp6_gemm_hip",                                        \
          &aiter::quant_mxfp6_gemm_hip,                                  \
          py::arg("input"),                                              \
          py::arg("packed"),                                             \
          py::arg("packed_scale"));                                       \
    m.def("quant_mxfp4_gemm_hip_out",                                    \
          &aiter::quant_mxfp4_gemm_hip_out,                              \
          py::arg("input"),                                              \
          py::arg("packed"),                                             \
          py::arg("packed_scale"),                                       \
          py::arg("round_mode") = 1);

#define KDA_REPLAYSSM_DECODE_PYBIND          \
    m.def("kda_replayssm_decode",            \
          &aiter::kda_replayssm_decode,      \
          py::arg("o"),                      \
          py::arg("ckpt"),                   \
          py::arg("buf_k"),                  \
          py::arg("buf_u"),                  \
          py::arg("buf_g"),                  \
          py::arg("q"),                      \
          py::arg("k"),                      \
          py::arg("v"),                      \
          py::arg("a"),                      \
          py::arg("b"),                      \
          py::arg("A_log"),                  \
          py::arg("dt_bias"),                \
          py::arg("write_pos"),              \
          py::arg("slot_idx"),               \
          py::arg("cu_seqlens"),             \
          py::arg("max_query_len"),          \
          py::arg("scale"),                  \
          py::arg("use_qk_l2norm"),          \
          py::arg("use_lower_bound"),        \
          py::arg("lower_bound"));           \
    m.def("kda_replayssm_decode_conv",       \
          &aiter::kda_replayssm_decode_conv, \
          py::arg("o"),                      \
          py::arg("ckpt"),                   \
          py::arg("buf_k"),                  \
          py::arg("buf_u"),                  \
          py::arg("buf_g"),                  \
          py::arg("conv_state"),             \
          py::arg("x"),                      \
          py::arg("conv_weight"),            \
          py::arg("conv_state_indices"),     \
          py::arg("conv_state_indices_in"),  \
          py::arg("num_accepted_tokens"),    \
          py::arg("a"),                      \
          py::arg("b"),                      \
          py::arg("A_log"),                  \
          py::arg("dt_bias"),                \
          py::arg("write_pos"),              \
          py::arg("slot_idx"),               \
          py::arg("cu_seqlens"),             \
          py::arg("H"),                      \
          py::arg("HV"),                     \
          py::arg("max_query_len"),          \
          py::arg("scale"),                  \
          py::arg("use_qk_l2norm"),          \
          py::arg("use_lower_bound"),        \
          py::arg("lower_bound"));

#define DSV4_ROTATE_QUANT_PYBIND                                                             \
    m.def("rotate_activation_fp4quant",                                                      \
          &aiter::rotate_activation_fp4quant,                                                \
          py::arg("out"),                                                                    \
          py::arg("scale"),                                                                  \
          py::arg("input"),                                                                  \
          py::arg("group_size")    = 32,                                                     \
          py::arg("shuffle_scale") = true);                                                  \
    m.def("rotate_activation", &aiter::rotate_activation, py::arg("out"), py::arg("input")); \
    m.def("rope_rotate_activation_fp4quant",                                                 \
          &aiter::rope_rotate_activation_fp4quant,                                           \
          py::arg("out"),                                                                    \
          py::arg("scale"),                                                                  \
          py::arg("input"),                                                                  \
          py::arg("cos"),                                                                    \
          py::arg("sin"),                                                                    \
          py::arg("positions"),                                                              \
          py::arg("rope_dim"),                                                               \
          py::arg("group_size")    = 32,                                                     \
          py::arg("scale_layout") = "none",                                                   \
          py::arg("do_rotate_act") = true,                                                   \
          py::arg("round_rope")    = false);                                                 \
    m.def("rope_rotate_activation",                                                          \
          &aiter::rope_rotate_activation,                                                    \
          py::arg("out"),                                                                    \
          py::arg("input"),                                                                  \
          py::arg("cos"),                                                                    \
          py::arg("sin"),                                                                    \
          py::arg("positions"),                                                              \
          py::arg("rope_dim"),                                                               \
          py::arg("do_rotate_act") = true);                                                  \
    m.def("rope_rotate_activation_fp8quant",                                                 \
          &aiter::rope_rotate_activation_fp8quant,                                           \
          py::arg("out"),                                                                    \
          py::arg("scale"),                                                                  \
          py::arg("input"),                                                                  \
          py::arg("cos"),                                                                    \
          py::arg("sin"),                                                                    \
          py::arg("positions"),                                                              \
          py::arg("rope_dim"),                                                               \
          py::arg("group_size")    = 128,                                                    \
          py::arg("do_rotate_act") = true);                                                  \
    m.def("rmsnorm_rope_rotate_activation_fp4quant_kvcache",                                 \
          &aiter::rmsnorm_rope_rotate_activation_fp4quant_kvcache,                           \
          py::arg("kvcache"),                                                                \
          py::arg("scale"),                                                                  \
          py::arg("input"),                                                                  \
          py::arg("norm_weight"),                                                            \
          py::arg("cos"),                                                                    \
          py::arg("sin"),                                                                    \
          py::arg("positions"),                                                              \
          py::arg("slot_mapping"),                                                           \
          py::arg("epsilon"),                                                                \
          py::arg("rope_dim"),                                                               \
          py::arg("kv_block_size") = 16,                                                     \
          py::arg("group_size")    = 32,                                                     \
          py::arg("shuffle_scale") = true,                                                   \
          py::arg("do_rotate_act") = false);

#define DSV4_DEQUANT_GATHER_K_PYBIND                                                       \
    m.def("dsv4_dequantize_and_gather_k",                                                  \
          &aiter::dsv4_dequantize_and_gather_k,                                            \
          py::arg("out"),                                                                  \
          py::arg("k_cache"),                                                              \
          py::arg("seq_lens"),                                                             \
          py::arg("gather_lens"),                                                          \
          py::arg("block_table"),                                                          \
          py::arg("block_size"),                                                           \
          py::arg("offset")   = 0,                                                         \
          py::arg("use_fnuz") = false);

#define QUICK_ALL_REDUCE_PYBIND                                                            \
    AITER_SET_STREAM_PYBIND;                                                               \
    m.def("init_custom_qr",                                                                \
          &aiter::init_custom_qr,                                                          \
          py::arg("rank"),                                                                 \
          py::arg("world_size"),                                                           \
          py::arg("qr_max_size") = std::nullopt,                                           \
          py::arg("quant_level") = std::nullopt);                                          \
    m.def("qr_destroy", &aiter::qr_destroy, "qr_destroy(int fa) -> ()", py::arg("fa"));    \
    m.def("qr_uses_pull_q4",                                                               \
          &aiter::qr_uses_pull_q4,                                                         \
          "qr_uses_pull_q4(int fa) -> bool",                                               \
          py::arg("fa"));                                                                  \
    m.def("qr_all_reduce",                                                                 \
          &aiter::qr_all_reduce,                                                           \
          "qr_all_reduce(int fa, Tensor inp, Tensor out,"                                  \
          "int quant_level, bool cast_bf2half) -> ()",                                     \
          py::arg("fa"),                                                                   \
          py::arg("inp"),                                                                  \
          py::arg("out"),                                                                  \
          py::arg("quant_level"),                                                          \
          py::arg("cast_bf2half") = false);                                                \
    m.def("qr_all_reduce_rmsnorm",                                                         \
          &aiter::qr_all_reduce_rmsnorm,                                                   \
          "qr_all_reduce_rmsnorm(int fa, Tensor inp, Tensor residual_inp, "                \
          "Tensor residual_out, Tensor out, Tensor weight, float eps, int hidden_dim, "    \
          "int quant_level, bool cast_bf2half) -> ()",                                     \
          py::arg("fa"),                                                                   \
          py::arg("inp"),                                                                  \
          py::arg("residual_inp"),                                                         \
          py::arg("residual_out"),                                                         \
          py::arg("out"),                                                                  \
          py::arg("weight"),                                                               \
          py::arg("eps"),                                                                  \
          py::arg("hidden_dim"),                                                           \
          py::arg("quant_level"),                                                          \
          py::arg("cast_bf2half") = false);                                                \
    m.def("qr_get_handle",                                                                 \
          &aiter::qr_get_handle,                                                           \
          "qr_get_handle(int fa, int out_ptr) -> ()",                                      \
          py::arg("fa"),                                                                   \
          py::arg("out_ptr"));                                                             \
    m.def("qr_open_handles",                                                               \
          &aiter::qr_open_handles,                                                         \
          "qr_open_handles(int fa, int[] handle_ptrs) -> ()",                              \
          py::arg("fa"),                                                                   \
          py::arg("handle_ptrs"));                                                         \
    m.def("qr_max_size", &aiter::qr_max_size);

#define ROPE_1C_UNCACHED_FWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_fwd_impl", &rope_fwd_impl);
#define ROPE_2C_UNCACHED_FWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_2c_fwd_impl", &rope_2c_fwd_impl);
#define ROPE_1C_CACHED_FWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_cached_fwd_impl", &rope_cached_fwd_impl);
#define ROPE_2C_CACHED_FWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_cached_2c_fwd_impl", &rope_cached_2c_fwd_impl);
#define ROPE_1C_THD_FWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_thd_fwd_impl", &rope_thd_fwd_impl);
#define ROPE_1C_2D_FWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_2d_fwd_impl", &rope_2d_fwd_impl);

#define ROPE_1C_UNCACHED_BWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_bwd_impl", &rope_bwd_impl);
#define ROPE_2C_UNCACHED_BWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_2c_bwd_impl", &rope_2c_bwd_impl);
#define ROPE_1C_CACHED_BWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_cached_bwd_impl", &rope_cached_bwd_impl);
#define ROPE_2C_CACHED_BWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_cached_2c_bwd_impl", &rope_cached_2c_bwd_impl);
#define ROPE_1C_THD_BWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_thd_bwd_impl", &rope_thd_bwd_impl);
#define ROPE_1C_2D_BWD_PYBIND AITER_SET_STREAM_PYBIND; m.def("rope_2d_bwd_impl", &rope_2d_bwd_impl);

#define ROPE_1C_CACHED_POSITIONS_FWD_PYBIND  \
    AITER_SET_STREAM_PYBIND;                  \
    m.def("rope_cached_positions_fwd_impl",  \
          &rope_cached_positions_fwd_impl,   \
          py::arg("output"),                 \
          py::arg("input"),                  \
          py::arg("cos"),                    \
          py::arg("sin"),                    \
          py::arg("positions"),              \
          py::arg("rotate_style"),           \
          py::arg("reuse_freqs_front_part"), \
          py::arg("nope_first"))
#define ROPE_2C_CACHED_POSITIONS_FWD_PYBIND    \
    AITER_SET_STREAM_PYBIND;                    \
    m.def("rope_cached_positions_2c_fwd_impl", \
          &rope_cached_positions_2c_fwd_impl,  \
          py::arg("output_x"),                 \
          py::arg("output_y"),                 \
          py::arg("input_x"),                  \
          py::arg("input_y"),                  \
          py::arg("cos"),                      \
          py::arg("sin"),                      \
          py::arg("positions"),                \
          py::arg("rotate_style"),             \
          py::arg("reuse_freqs_front_part"),   \
          py::arg("nope_first"))
#define ROPE_1C_CACHED_POSITIONS_OFFSETS_FWD_PYBIND \
    AITER_SET_STREAM_PYBIND;                         \
    m.def("rope_cached_positions_offsets_fwd_impl", \
          &rope_cached_positions_offsets_fwd_impl,  \
          py::arg("output"),                        \
          py::arg("input"),                         \
          py::arg("cos"),                           \
          py::arg("sin"),                           \
          py::arg("positions"),                     \
          py::arg("offsets"),                       \
          py::arg("rotate_style"),                  \
          py::arg("reuse_freqs_front_part"),        \
          py::arg("nope_first"))
#define ROPE_2C_CACHED_POSITIONS_OFFSETS_FWD_PYBIND    \
    AITER_SET_STREAM_PYBIND;                            \
    m.def("rope_cached_positions_offsets_2c_fwd_impl", \
          &rope_cached_positions_offsets_2c_fwd_impl,  \
          py::arg("output_x"),                         \
          py::arg("output_y"),                         \
          py::arg("input_x"),                          \
          py::arg("input_y"),                          \
          py::arg("cos"),                              \
          py::arg("sin"),                              \
          py::arg("positions"),                        \
          py::arg("offsets"),                          \
          py::arg("rotate_style"),                     \
          py::arg("reuse_freqs_front_part"),           \
          py::arg("nope_first"))

#define FUSED_QKNORM_MROPE_CACHE_QUANT_PYBIND               \
    m.def("fused_qk_norm_mrope_3d_cache_pts_quant_shuffle", \
          &fused_qk_norm_mrope_3d_cache_pts_quant_shuffle,  \
          py::arg("qkv"),                                   \
          py::arg("qw"),                                    \
          py::arg("kw"),                                    \
          py::arg("cos_sin"),                               \
          py::arg("positions"),                             \
          py::arg("num_tokens"),                            \
          py::arg("num_heads_q"),                           \
          py::arg("num_heads_k"),                           \
          py::arg("num_heads_v"),                           \
          py::arg("head_size"),                             \
          py::arg("is_neox_style"),                         \
          py::arg("mrope_section_"),                        \
          py::arg("is_interleaved"),                        \
          py::arg("eps"),                                   \
          py::arg("q_out"),                                 \
          py::arg("k_cache"),                               \
          py::arg("v_cache"),                               \
          py::arg("slot_mapping"),                          \
          py::arg("per_tensor_k_scale"),                    \
          py::arg("per_tensor_v_scale"),                    \
          py::arg("k_out"),                                 \
          py::arg("v_out"),                                 \
          py::arg("return_kv"),                             \
          py::arg("use_shuffle_layout"),                    \
          py::arg("block_size"),                            \
          py::arg("x"),                                     \
          py::arg("rotary_dim") = 0,                        \
          py::arg("gemma_norm") = false)

#define FUSED_QKNORM_IDXRQKNORM_PYBIND                 \
    m.def("fused_qknorm_idxrqknorm",                   \
          &aiter::fused_qknorm_idxrqknorm,             \
          py::arg("qkv"),                              \
          py::arg("q_norm_weight"),                    \
          py::arg("k_norm_weight"),                    \
          py::arg("cos_sin_cache"),                    \
          py::arg("positions"),                        \
          py::arg("num_heads"),                        \
          py::arg("num_kv_heads"),                     \
          py::arg("rotary_dim"),                       \
          py::arg("eps"),                              \
          py::arg("index_q_norm_weight"),              \
          py::arg("index_k_norm_weight"),              \
          py::arg("num_index_heads"),                  \
          py::arg("slot_mapping"),                     \
          py::arg("kv_cache_k"),                       \
          py::arg("kv_cache_v"),                       \
          py::arg("index_cache"),                      \
          py::arg("block_size"),                       \
          py::arg("q_out"),                            \
          py::arg("index_q_out"),                      \
          py::arg("index_slot_mapping"),               \
          py::arg("kv_cache_dtype")    = "auto",       \
          py::arg("index_cache_dtype") = "auto",       \
          py::arg("k_scale")           = std::nullopt, \
          py::arg("v_scale")           = std::nullopt, \
          py::arg("asm_layout")        = false,        \
          py::arg("skip_index_branch") = false);        \
    m.def("fused_qknorm_nvfp4_raw",                   \
          &aiter::fused_qknorm_nvfp4_raw,             \
          py::arg("qkv"), \
          py::arg("q_out"), \
          py::arg("index_q_out"), \
          py::arg("q_norm_weight"), \
          py::arg("k_norm_weight"), \
          py::arg("index_q_norm_weight"), \
          py::arg("index_k_norm_weight"), \
          py::arg("cos_sin_cache"), \
          py::arg("positions"), \
          py::arg("slot_mapping"), \
          py::arg("index_slot_mapping"), \
          py::arg("kv_cache"), \
          py::arg("index_cache"), \
          py::arg("k_scale"), \
          py::arg("v_scale"), \
          py::arg("num_tokens"), \
          py::arg("kv_page_stride_bytes"), \
          py::arg("eps"), \
          py::arg("stream"))

#define FUSED_QKNORM_ROPE_CACHE_QUANT_PYBIND                           \
    m.def("fused_qk_norm_rope_cache_quant_shuffle",                    \
          &aiter::fused_qk_norm_rope_cache_quant_shuffle,              \
          py::arg("q"),                                                \
          py::arg("k"),                                                \
          py::arg("v"),                                                \
          py::arg("num_heads_q"),                                      \
          py::arg("num_heads_k"),                                      \
          py::arg("num_heads_v"),                                      \
          py::arg("head_dim"),                                         \
          py::arg("eps"),                                              \
          py::arg("qw"),                                               \
          py::arg("kw"),                                               \
          py::arg("cos_sin_cache"),                                    \
          py::arg("is_neox_style"),                                    \
          py::arg("pos_ids"),                                          \
          py::arg("k_cache"),                                          \
          py::arg("v_cache"),                                          \
          py::arg("slot_mapping"),                                     \
          py::arg("kv_cache_dtype"),                                   \
          py::arg("k_scale"),                                          \
          py::arg("v_scale"));                                         \
    m.def("fused_qk_rmsnorm",                                          \
          &aiter::fused_qk_rmsnorm,                                    \
          py::arg("q"),                                                \
          py::arg("q_weight"),                                         \
          py::arg("q_eps"),                                            \
          py::arg("k"),                                                \
          py::arg("k_weight"),                                         \
          py::arg("k_eps"),                                            \
          py::arg("q_out"),                                            \
          py::arg("k_out"));                                           \
    m.def("minimax_qk_norm_rope",                                      \
          &aiter::minimax_qk_norm_rope,                                \
          py::arg("qkv"),                                              \
          py::arg("q_weight"),                                         \
          py::arg("k_weight"),                                         \
          py::arg("cos_sin_cache"),                                    \
          py::arg("position_ids"),                                     \
          py::arg("num_heads_q"),                                      \
          py::arg("num_heads_k"),                                      \
          py::arg("head_dim"),                                         \
          py::arg("rotary_dim"),                                       \
          py::arg("eps"),                                              \
          py::arg("is_neox"),                                          \
          py::arg("q_out"),                                            \
          py::arg("k_out"),                                            \
          py::arg("v_out"));                                           \
    m.def("fused_qk_norm_rope_cache_pts_quant_shuffle",                \
          &aiter::fused_qk_norm_rope_cache_pts_quant_shuffle,          \
          py::arg("qkv"),                                              \
          py::arg("qw"),                                               \
          py::arg("kw"),                                               \
          py::arg("cos_sin"),                                          \
          py::arg("positions"),                                        \
          py::arg("num_tokens"),                                       \
          py::arg("num_heads_q"),                                      \
          py::arg("num_heads_k"),                                      \
          py::arg("num_heads_v"),                                      \
          py::arg("head_size"),                                        \
          py::arg("is_neox_style"),                                    \
          py::arg("eps"),                                              \
          py::arg("q_out"),                                            \
          py::arg("k_cache"),                                          \
          py::arg("v_cache"),                                          \
          py::arg("slot_mapping"),                                     \
          py::arg("per_tensor_k_scale"),                               \
          py::arg("per_tensor_v_scale"),                               \
          py::arg("k_out"),                                            \
          py::arg("v_out"),                                            \
          py::arg("return_kv"),                                        \
          py::arg("use_shuffle_layout"),                               \
          py::arg("block_size"),                                       \
          py::arg("x"),                                                \
          py::arg("rotary_dim") = 0,                                   \
          py::arg("v_norm")     = false,                              \
          py::arg("q_out_fp8")  = py::none(),                          \
          py::arg("per_tensor_q_scale") = py::none(),                  \
          py::arg("k_out_unquantized") = py::none());                  \
    m.def("fused_qk_norm_rope_cache_block_quant_shuffle",              \
          &aiter::fused_qk_norm_rope_cache_block_quant_shuffle,        \
          py::arg("qkv"),                                              \
          py::arg("num_heads_q"),                                      \
          py::arg("num_heads_k"),                                      \
          py::arg("num_heads_v"),                                      \
          py::arg("head_dim"),                                         \
          py::arg("eps"),                                              \
          py::arg("q_weight"),                                         \
          py::arg("k_weight"),                                         \
          py::arg("cos_sin_cache"),                                    \
          py::arg("is_neox"),                                          \
          py::arg("position_ids"),                                     \
          py::arg("k_cache"),                                          \
          py::arg("v_cache"),                                          \
          py::arg("slot_mapping"),                                     \
          py::arg("cu_q_len"),                                         \
          py::arg("kv_cache_dtype"),                                   \
          py::arg("k_scale"),                                          \
          py::arg("v_scale"),                                          \
          py::arg("max_tokens_per_batch") = 0);                        \
    m.def("fused_qk_norm_rope_group_quant",                            \
          &aiter::fused_qk_norm_rope_group_quant,                      \
          py::arg("q"),                                                \
          py::arg("kv"),                                               \
          py::arg("k_rope_buff"),                                      \
          py::arg("k_weight"),                                         \
          py::arg("k_nope_scale_buff"),                                \
          py::arg("q_nope_scale_buff"),                                \
          py::arg("positions"),                                        \
          py::arg("cos_cache"),                                        \
          py::arg("sin_cache"),                                        \
          py::arg("eps"),                                              \
          py::arg("is_neox"),                                          \
          py::arg("q_weight")            = std::nullopt,               \
          py::arg("q_scale")             = std::nullopt,               \
          py::arg("quant_group_size")    = 64,                         \
          py::arg("scale_dtype")         = std::string("e8m0"),        \
          py::arg("q_rope_buff")         = std::nullopt,               \
          py::arg("swa_nope_scale_buff") = std::nullopt,               \
          py::arg("swa_rope_buff")       = std::nullopt,               \
          py::arg("swa_block_tables")    = std::nullopt,               \
          py::arg("swa_dest_row")        = std::nullopt,               \
          py::arg("swa_block_size")      = 0,                          \
          py::arg("batch_id_per_token")  = std::nullopt);               \
    m.def("fused_kv_norm_rope_group_quant",                            \
          &aiter::fused_kv_norm_rope_group_quant,                      \
          py::arg("kv"),                                               \
          py::arg("k_rope_buff"),                                      \
          py::arg("k_weight"),                                         \
          py::arg("k_nope_scale_buff"),                                \
          py::arg("positions"),                                        \
          py::arg("slot_mapping"),                                     \
          py::arg("cos_cache"),                                        \
          py::arg("sin_cache"),                                        \
          py::arg("eps"),                                              \
          py::arg("is_neox"),                                          \
          py::arg("quant_group_size") = 64,                            \
          py::arg("scale_dtype")      = std::string("e8m0"));               \
    m.def("fused_qk_norm_rope_2way", &aiter::fused_qk_norm_rope_2way); \
    m.def("fused_qk_norm_rope_1way", &aiter::fused_qk_norm_rope_1way); \
    m.def("fused_qk_norm_rope_1way_fp8_perhead_quant",                 \
          &aiter::fused_qk_norm_rope_1way_fp8_perhead_quant,           \
          py::arg("q"),                                                \
          py::arg("k"),                                                \
          py::arg("w_q"),                                              \
          py::arg("w_k"),                                              \
          py::arg("cos_sin"),                                          \
          py::arg("batch_size"),                                       \
          py::arg("num_tokens"),                                       \
          py::arg("num_heads_q"),                                      \
          py::arg("num_heads_k"),                                      \
          py::arg("head_size"),                                        \
          py::arg("is_interleaved"),                                   \
          py::arg("eps"),                                              \
          py::arg("q_fp8"),                                            \
          py::arg("k_fp8"),                                            \
          py::arg("q_descale"),                                        \
          py::arg("k_descale"),                                        \
          py::arg("q_unquantized"),                                    \
          py::arg("k_unquantized"),                                    \
          py::arg("q_partial_amax"),                                   \
          py::arg("k_partial_amax"));                                  \
    m.def("fused_qk_norm_rope_2way_fp8_perhead_quant",                 \
          &aiter::fused_qk_norm_rope_2way_fp8_perhead_quant,           \
          py::arg("q0"),                                               \
          py::arg("k0"),                                               \
          py::arg("q1"),                                               \
          py::arg("k1"),                                               \
          py::arg("w_q0"),                                             \
          py::arg("w_k0"),                                             \
          py::arg("w_q1"),                                             \
          py::arg("w_k1"),                                             \
          py::arg("cos_sin0"),                                         \
          py::arg("cos_sin1"),                                         \
          py::arg("batch_size"),                                       \
          py::arg("num_tokens0"),                                      \
          py::arg("num_tokens1"),                                      \
          py::arg("num_heads_q"),                                      \
          py::arg("num_heads_k"),                                      \
          py::arg("head_size"),                                        \
          py::arg("is_interleaved"),                                   \
          py::arg("eps"),                                              \
          py::arg("q_fp8"),                                            \
          py::arg("k_fp8"),                                            \
          py::arg("q_descale"),                                        \
          py::arg("k_descale"),                                        \
          py::arg("q_unquantized"),                                    \
          py::arg("k_unquantized"),                                    \
          py::arg("q_partial_amax"),                                   \
          py::arg("k_partial_amax"));                                  \
    m.def("v_2way_per_head_fp8_quant",                                 \
          &aiter::v_2way_per_head_fp8_quant,                           \
          py::arg("v0"),                                               \
          py::arg("v1"),                                               \
          py::arg("v_fp8"),                                            \
          py::arg("v_descale"),                                        \
          py::arg("v_amax"));                                          \
    m.def("v_1way_per_head_fp8_quant",                                 \
          &aiter::v_1way_per_head_fp8_quant,                           \
          py::arg("v"),                                                \
          py::arg("v_fp8"),                                            \
          py::arg("v_descale"),                                        \
          py::arg("v_amax"));

#define INVERSE_ROPE_GROUP_QUANT_PYBIND                \
    m.def("inverse_rope_group_quant",                  \
          &aiter::inverse_rope_group_quant,            \
          py::arg("o"),                                \
          py::arg("x_fp8"),                            \
          py::arg("x_scale"),                          \
          py::arg("positions"),                        \
          py::arg("cos_cache"),                        \
          py::arg("sin_cache"),                        \
          py::arg("num_groups"),                       \
          py::arg("quant_group_size") = 128,           \
          py::arg("scale_layout")     = 0);

#define MLA_NVFP4_DECODE_PREP_PYBIND                 \
    m.def("mla_nvfp4_decode_prep",                   \
          &aiter::mla_nvfp4_decode_prep,             \
          py::arg("q_rope"),                         \
          py::arg("q_aux"),                          \
          py::arg("ring"),                           \
          py::arg("req_ids"),                        \
          py::arg("k_nope"),                         \
          py::arg("k_rope"),                         \
          py::arg("positions"),                      \
          py::arg("slots"),                          \
          py::arg("kv_nope"),                        \
          py::arg("kv_aux"),                         \
          py::arg("cos_cache") = std::nullopt,       \
          py::arg("sin_cache") = std::nullopt);      \
    m.def("mla_nvfp4_prefill_update_cache",          \
          &aiter::mla_nvfp4_prefill_update_cache,    \
          py::arg("k_nope"),                         \
          py::arg("k_rope"),                         \
          py::arg("gather"),                         \
          py::arg("page_ids"),                       \
          py::arg("tile_ids"),                       \
          py::arg("valid_tokens"),                   \
          py::arg("kv_nope"),                        \
          py::arg("kv_aux"));

#define SAMPLE_PYBIND                                                                \
    AITER_SET_STREAM_PYBIND;                                                         \
    m.def("greedy_sample", &aiter::greedy_sample, py::arg("out"), py::arg("input")); \
    m.def("random_sample_outer_exponential",                                         \
          &aiter::random_sample_outer_exponential,                                   \
          py::arg("out"),                                                            \
          py::arg("input"),                                                          \
          py::arg("exponentials"),                                                   \
          py::arg("temperature"),                                                    \
          py::arg("eps") = 1e-10);                                                   \
    m.def("random_sample",                                                           \
          &aiter::random_sample,                                                     \
          py::arg("out"),                                                            \
          py::arg("input"),                                                          \
          py::arg("temperature"),                                                    \
          py::arg("lambd")         = 1.0,                                            \
          py::arg("philox_seed")   = 0,                                              \
          py::arg("philox_offset") = 0,                                              \
          py::arg("eps")           = 1e-10);                                         \
    m.def("mixed_sample_outer_exponential",                                          \
          &aiter::mixed_sample_outer_exponential,                                    \
          py::arg("out"),                                                            \
          py::arg("input"),                                                          \
          py::arg("exponentials"),                                                   \
          py::arg("temperature"),                                                    \
          py::arg("eps") = 1e-10);                                                   \
    m.def("mixed_sample",                                                            \
          &aiter::mixed_sample,                                                      \
          py::arg("out"),                                                            \
          py::arg("input"),                                                          \
          py::arg("temperature"),                                                    \
          py::arg("lambd")         = 1.0,                                            \
          py::arg("philox_seed")   = 0,                                              \
          py::arg("philox_offset") = 0,                                              \
          py::arg("eps")           = 1e-10);                                         \
    m.def("exponential",                                                             \
          &aiter::exponential,                                                       \
          py::arg("out"),                                                            \
          py::arg("lambd")         = 1.0,                                            \
          py::arg("philox_seed")   = 0,                                              \
          py::arg("philox_offset") = 0,                                              \
          py::arg("eps")           = 1e-10);                                         \
    m.def("spec_verify_pick",                                                        \
          &aiter::spec_verify_pick,                                                  \
          py::arg("out_t"),                                                          \
          py::arg("out_b"),                                                          \
          py::arg("input"),                                                          \
          py::arg("expo_t"),                                                         \
          py::arg("expo_b"),                                                         \
          py::arg("temps"),                                                          \
          py::arg("target_idx"),                                                     \
          py::arg("bonus_idx"),                                                      \
          py::arg("cu_draft"),                                                       \
          py::arg("workspace"),                                                      \
          py::arg("split_rows") = false,                                             \
          py::arg("eps")        = 1e-10,                                             \
          py::arg("greedy_eps") = 1e-10);

#define HIPBSOLGEMM_PYBIND                                                         \
    m.def("hipb_create_extension", &hipb_create_extension, "create_extension");    \
    m.def("hipb_destroy_extension", &hipb_destroy_extension, "destroy_extension"); \
    m.def("hipb_mm",                                                               \
          &hipb_mm,                                                                \
          "hipb_mm",                                                               \
          py::arg("mat1"),                                                         \
          py::arg("mat2"),                                                         \
          py::arg("solution_index"),                                               \
          py::arg("bias")        = std::nullopt,                                   \
          py::arg("out_dtype")   = std::nullopt,                                   \
          py::arg("scaleA")      = std::nullopt,                                   \
          py::arg("scaleB")      = std::nullopt,                                   \
          py::arg("scaleOut")    = std::nullopt,                                   \
          py::arg("bpreshuffle") = std::nullopt,                                   \
          py::arg("use_gelu")    = std::nullopt);                                     \
    m.def("hipb_findallsols",                                                      \
          &hipb_findallsols,                                                       \
          "hipb_findallsols",                                                      \
          py::arg("mat1"),                                                         \
          py::arg("mat2"),                                                         \
          py::arg("bias")        = std::nullopt,                                   \
          py::arg("out_dtype")   = std::nullopt,                                   \
          py::arg("scaleA")      = std::nullopt,                                   \
          py::arg("scaleB")      = std::nullopt,                                   \
          py::arg("scaleC")      = std::nullopt,                                   \
          py::arg("bpreshuffle") = false,                                          \
          py::arg("use_gelu")    = false);                                            \
    m.def("getHipblasltKernelName", &getHipblasltKernelName);

#define ROCSOLGEMM_PYBIND                                                          \
    m.def("rocb_create_extension", &rocb_create_extension, "create_extension");    \
    m.def("rocb_destroy_extension", &rocb_destroy_extension, "destroy_extension"); \
    m.def("rocb_mm", &RocSolIdxBlas, "mm");                                        \
    m.def("rocb_findallsols", &RocFindAllSolIdxBlas, "rocblas_find_all_sols");

#define TOP_K_PER_ROW_PYBIND                     \
    AITER_SET_STREAM_PYBIND;                      \
    m.def("top_k_per_row_prefill",               \
          &top_k_per_row_prefill,                \
          py::arg("logits"),                     \
          py::arg("rowStarts"),                  \
          py::arg("rowEnds"),                    \
          py::arg("indices"),                    \
          py::arg("values"),                     \
          py::arg("numRows"),                    \
          py::arg("stride0"),                    \
          py::arg("stride1"),                    \
          py::arg("k")         = 2048,           \
          py::arg("workspace") = std::nullopt,   \
          py::arg("stable")    = false);         \
    m.def("top_k_per_row_decode",                \
          &top_k_per_row_decode,                 \
          py::arg("logits"),                     \
          py::arg("next_n"),                     \
          py::arg("seqLens"),                    \
          py::arg("indices"),                    \
          py::arg("numRows"),                    \
          py::arg("stride0"),                    \
          py::arg("stride1"),                    \
          py::arg("k")         = 2048,           \
          py::arg("workspace") = std::nullopt,   \
          py::arg("stable")    = false,          \
          py::arg("values")    = std::nullopt);  \
    m.def("topk_mb_workspace_size",              \
          &topk_mb_workspace_size,               \
          py::arg("numRows"),                    \
          py::arg("stride0"),                    \
          py::arg("k"),                          \
          py::arg("is_decode"));                 \
    m.def("topk_ob_workspace_size",              \
          &topk_ob_workspace_size,               \
          py::arg("numRows"),                    \
          py::arg("stride0"),                    \
          py::arg("k"),                          \
          py::arg("is_decode"));                 \
    m.def("topk_use_mulblocks", &topk_use_mulblocks, py::arg("numRows"), py::arg("stride0"));

#define TOP_K_PER_ROW_SAMPLED_PYBIND             \
    AITER_SET_STREAM_PYBIND;                      \
    m.def("top_k_per_row_prefill_sampled",       \
          &top_k_per_row_prefill_sampled,        \
          py::arg("logits"),                     \
          py::arg("rowStarts"),                  \
          py::arg("rowEnds"),                    \
          py::arg("indices"),                    \
          py::arg("values"),                     \
          py::arg("numRows"),                    \
          py::arg("stride0"),                    \
          py::arg("stride1"),                    \
          py::arg("k")         = 2048,           \
          py::arg("workspace") = std::nullopt,   \
          py::arg("ragged")    = true,           \
          py::arg("nan_high")  = false,          \
          py::arg("stable")    = false);         \
    m.def("topk_sampled_workspace_size",         \
          &topk_sampled_workspace_size,          \
          py::arg("numRows"),                    \
          py::arg("stride0"),                    \
          py::arg("k"));                         \
    m.def("topk_sampled_supports",               \
          &topk_sampled_supports,                \
          py::arg("numRows"),                    \
          py::arg("stride0"),                    \
          py::arg("k"),                          \
          py::arg("device_id") = -1);

#define MLA_METADATA_PYBIND                              \
    AITER_SET_STREAM_PYBIND;                             \
    m.def("get_mla_decode_head_plan_v1",                 \
          &get_mla_decode_head_plan_v1,                  \
          "get_mla_decode_head_plan_v1",                 \
          py::arg("num_heads_k"),                        \
          py::arg("num_heads_per_head_k"),               \
          py::arg("max_seqlen_qo"),                      \
          py::arg("uni_seqlen_qo"),                      \
          py::arg("dtype_q_nope"),                       \
          py::arg("dtype_kv_nope"),                      \
          py::arg("fast_mode"),                          \
          py::arg("intra_batch_mode"),                   \
          py::arg("arch"),                               \
          py::arg("enable_experimental"),                \
          py::arg("flydsl_ps1"),                         \
          py::arg("v_head_dim"),                         \
          py::arg("page_size"),                          \
          py::arg("cp_world_size"),                      \
          py::arg("cp_round_robin"),                     \
          py::arg("has_scales"),                         \
          py::arg("use_opus"),                           \
          py::arg("use_ps1_asm"));                       \
    m.def("mla_reduce_v1_supports",                      \
          &mla_reduce_v1_supports,                       \
          "mla_reduce_v1_supports",                      \
          py::arg("num_heads"),                          \
          py::arg("head_dim"));                          \
    m.def("mla_metadata_cluster_multiplier_v1",          \
          &mla_metadata_cluster_multiplier_v1,           \
          "mla_metadata_cluster_multiplier_v1",          \
          py::arg("arch"),                               \
          py::arg("enable_experimental"),                \
          py::arg("num_heads"),                          \
          py::arg("max_seqlen_qo"),                      \
          py::arg("mla_version"),                        \
          py::arg("dtype_q_nope"),                       \
          py::arg("dtype_q_rope"),                       \
          py::arg("dtype_kv_nope"),                      \
          py::arg("dtype_kv_rope"));                     \
    m.def("get_mla_metadata_v1",                         \
          &get_mla_metadata_v1,                          \
          "get_mla_metadata_v1",                         \
          py::arg("seqlens_qo_indptr"),                  \
          py::arg("seqlens_kv_indptr"),                  \
          py::arg("kv_last_page_lens"),                  \
          py::arg("num_heads_per_head_k"),               \
          py::arg("num_heads_k"),                        \
          py::arg("is_causal"),                          \
          py::arg("work_metadata_ptrs"),                 \
          py::arg("work_info_set"),                      \
          py::arg("work_indptr"),                        \
          py::arg("reduce_indptr"),                      \
          py::arg("reduce_final_map"),                   \
          py::arg("reduce_partial_map"),                 \
          py::arg("page_size")           = 1,            \
          py::arg("kv_granularity")      = 16,           \
          py::arg("max_seqlen_qo")       = -1,           \
          py::arg("uni_seqlen_qo")       = -1,           \
          py::arg("fast_mode")           = true,         \
          py::arg("topk")                = -1,           \
          py::arg("max_split_per_batch") = -1,           \
          py::arg("intra_batch_mode")    = false,        \
          py::arg("is_cp_round_robin")   = false,        \
          py::arg("mla_version")         = 0,            \
          py::arg("dtype_q_nope")        = std::nullopt, \
          py::arg("dtype_q_rope")        = std::nullopt, \
          py::arg("dtype_kv_nope")       = std::nullopt, \
          py::arg("dtype_kv_rope")       = std::nullopt);

#define PA_METADATA_PYBIND                       \
    AITER_SET_STREAM_PYBIND;                     \
    m.def("get_pa_metadata_v1",                  \
          &get_pa_metadata_v1,                   \
          "get_pa_metadata_v1",                  \
          py::arg("seqlens_qo_indptr"),          \
          py::arg("pages_kv_indptr"),            \
          py::arg("context_lens"),               \
          py::arg("num_heads_per_head_k"),       \
          py::arg("num_heads_k"),                \
          py::arg("is_causal"),                  \
          py::arg("work_metadata_ptrs"),         \
          py::arg("work_indptr"),                \
          py::arg("work_info"),                  \
          py::arg("reduce_indptr"),              \
          py::arg("reduce_final_map"),           \
          py::arg("reduce_partial_map"),         \
          py::arg("kv_granularity")      = 16,   \
          py::arg("block_size")          = 16,   \
          py::arg("max_seqlen_qo")       = -1,   \
          py::arg("uni_seqlen_qo")       = -1,   \
          py::arg("fast_mode")           = true, \
          py::arg("topk")                = -1,   \
          py::arg("max_split_per_batch") = -1);

#define PS_METADATA_PYBIND                     \
    AITER_SET_STREAM_PYBIND;                   \
    m.def("get_ps_metadata_v1",                \
          &get_ps_metadata_v1,                 \
          "get_ps_metadata_v1",                \
          py::arg("seqlens_qo_indptr"),        \
          py::arg("pages_kv_indptr"),          \
          py::arg("context_lens"),             \
          py::arg("gqa_ratio"),                \
          py::arg("num_heads_k"),              \
          py::arg("work_metadata_ptrs"),       \
          py::arg("work_indptr"),              \
          py::arg("work_info"),                \
          py::arg("reduce_indptr"),            \
          py::arg("reduce_final_map"),         \
          py::arg("reduce_partial_map"),       \
          py::arg("qhead_granularity") = 1,    \
          py::arg("qlen_granularity")  = 256,  \
          py::arg("kvlen_granularity") = 1,    \
          py::arg("block_size")        = 1,    \
          py::arg("is_causal")         = true, \
          py::arg("need_lse")          = false);

#define MLA_REDUCE_PYBIND                \
    m.def("mla_reduce_v1",               \
          &mla_reduce_v1,                \
          "mla_reduce_v1",               \
          py::arg("partial_output"),     \
          py::arg("partial_lse"),        \
          py::arg("reduce_indptr"),      \
          py::arg("reduce_final_map"),   \
          py::arg("reduce_partial_map"), \
          py::arg("max_seqlen_q"),       \
          py::arg("num_kv_splits"),      \
          py::arg("final_output"),       \
          py::arg("final_lse") = std::nullopt);

#define TOPK_PLAIN_PYBIND                         \
    AITER_SET_STREAM_PYBIND;                      \
    m.def("topk_plain",                           \
          &topk_plain,                            \
          py::arg("values"),                      \
          py::arg("topk_ids"),                    \
          py::arg("topk_out"),                    \
          py::arg("topk"),                        \
          py::arg("largest")   = true,            \
          py::arg("rowStarts") = std::nullopt,    \
          py::arg("rowEnds")   = std::nullopt,    \
          py::arg("stride0")   = -1,              \
          py::arg("stride1")   = 1,               \
          py::arg("workspace") = std::nullopt,    \
          py::arg("nan_high")  = false);          \
    m.def("topk_plain_use_mulblocks",             \
          &topk_plain_use_mulblocks,              \
          py::arg("numRows"),                     \
          py::arg("stride0"),                     \
          py::arg("k"),                           \
          py::arg("ragged"));                     \
    m.def("topk_plain_workspace_size",            \
          &topk_plain_workspace_size,             \
          py::arg("numRows"),                     \
          py::arg("stride0"),                     \
          py::arg("k"));                          \
    m.def("topk_plain_width",                     \
          &topk_plain_width,                      \
          py::arg("name"));                       \
    m.def("topk_plain_uses_radix",                \
          &topk_plain_uses_radix,                 \
          py::arg("width"),                       \
          py::arg("k"));                          \
    m.def("topk_plain_reads_pitch",               \
          &topk_plain_reads_pitch,                \
          py::arg("numRows"),                     \
          py::arg("width"),                       \
          py::arg("k"));                          \
    m.def("topk_plain_merge_workspace_size",      \
          &topk_plain_merge_workspace_size,       \
          py::arg("k"));

#define RMSNORM_QUANT_PYBIND                 \
    AITER_SET_STREAM_PYBIND;                 \
    m.def("add_rmsnorm_quant",               \
          &aiter::add_rmsnorm_quant,         \
          py::arg("out"),                    \
          py::arg("input"),                  \
          py::arg("residual_in"),            \
          py::arg("residual_out"),           \
          py::arg("scale"),                  \
          py::arg("weight"),                 \
          py::arg("epsilon"),                \
          py::arg("group_size")    = 0,      \
          py::arg("shuffle_scale") = false,  \
          py::arg("gemma_norm") = false,     \
          py::arg("scale_layout_m32k4") = false); \
    m.def("add_rmsnorm",                     \
          &aiter::add_rmsnorm,               \
          py::arg("out"),                    \
          py::arg("input"),                  \
          py::arg("residual_in"),            \
          py::arg("residual_out"),           \
          py::arg("weight"),                 \
          py::arg("epsilon"),                \
          py::arg("gemma_norm") = false,     \
          py::arg("model_sensitive") = false); \
    m.def("rmsnorm_quant",                   \
          &aiter::rmsnorm_quant,             \
          py::arg("out"),                    \
          py::arg("input"),                  \
          py::arg("scale"),                  \
          py::arg("weight"),                 \
          py::arg("epsilon"),                \
          py::arg("group_size")    = 0,      \
          py::arg("shuffle_scale") = false,  \
          py::arg("gemma_norm") = false,     \
          py::arg("scale_layout_m32k4") = false); \
    m.def("rmsnorm",                         \
          &aiter::rmsnorm,                   \
          py::arg("out"),                    \
          py::arg("input"),                  \
          py::arg("weight"),                 \
          py::arg("epsilon"),                \
          py::arg("gemma_norm") = false,     \
          py::arg("model_sensitive") = false); \
    m.def("qkv_a_rmsnorm_fp4",               \
          &aiter::qkv_a_rmsnorm_fp4,         \
          py::arg("q_out"),                  \
          py::arg("q_scale"),                \
          py::arg("kv_out"),                 \
          py::arg("q_in"),                   \
          py::arg("kv_in"),                  \
          py::arg("q_weight"),               \
          py::arg("kv_weight"),              \
          py::arg("q_eps"),                  \
          py::arg("kv_eps"),                 \
          py::arg("gemma_norm") = false);    \

#define GATED_RMSNORM_QUANT_PYBIND                         \
    m.def("gated_rmsnorm_fp8_group_quant",                 \
          &aiter::gated_rmsnorm_fp8_group_quant,           \
          py::arg("out"),                                  \
          py::arg("scale"),                                \
          py::arg("x"),                                    \
          py::arg("z"),                                    \
          py::arg("weight"),                               \
          py::arg("epsilon"),                              \
          py::arg("group_size"),                           \
          py::arg("transpose_scale") = false,              \
          "Fused Gated RMSNorm + FP8 Group Quantization"); \
    m.def("gated_rmsnorm_fp8_per_token_quant",             \
          &aiter::gated_rmsnorm_fp8_per_token_quant,       \
          py::arg("out"),                                  \
          py::arg("scale"),                                \
          py::arg("x"),                                    \
          py::arg("z"),                                    \
          py::arg("weight"),                               \
          py::arg("epsilon"),                              \
          py::arg("use_sigmoid") = false,                  \
          "Fused Gated RMSNorm + FP8 Per-Token Quantization");

#define MHC_PYBIND                                \
    AITER_SET_STREAM_PYBIND;                      \
    m.def("mhc_pre_gemm_sqrsum",                  \
          &aiter::mhc_pre_gemm_sqrsum,            \
          "mhc_pre_gemm_sqrsum",                  \
          py::arg("out"),                         \
          py::arg("sqrsum"),                      \
          py::arg("x"),                           \
          py::arg("fn"),                          \
          py::arg("tile_k")          = 128,       \
          py::arg("w_preshuffle_bf16") = 0);  \
    m.def("mhc_pre_big_fuse",                     \
          &aiter::mhc_pre_big_fuse,               \
          "mhc_pre_big_fuse",                     \
          py::arg("post_mix"),                    \
          py::arg("comb_mix"),                    \
          py::arg("layer_input"),                 \
          py::arg("gemm_out_mul"),                \
          py::arg("gemm_out_sqrsum"),             \
          py::arg("hc_scale"),                    \
          py::arg("hc_base"),                     \
          py::arg("residual"),                    \
          py::arg("rms_eps")            = 1e-6,   \
          py::arg("hc_pre_eps")         = 1e-6,   \
          py::arg("hc_sinkhorn_eps")    = 1e-6,   \
          py::arg("hc_post_mult_value") = 1.0,    \
          py::arg("sinkhorn_repeat")    = 20,      \
          py::arg("res_preshuffle")     = 0);     \
    m.def("mhc_pre_big_fuse_rmsnorm",             \
          &aiter::mhc_pre_big_fuse_rmsnorm,       \
          "mhc_pre_big_fuse_rmsnorm",             \
          py::arg("post_mix"),                    \
          py::arg("comb_mix"),                    \
          py::arg("out"),                         \
          py::arg("gemm_out_mul"),                \
          py::arg("gemm_out_sqrsum"),             \
          py::arg("hc_scale"),                    \
          py::arg("hc_base"),                     \
          py::arg("residual"),                    \
          py::arg("norm_weight"),                 \
          py::arg("rms_eps")            = 1e-6,   \
          py::arg("hc_pre_eps")         = 1e-6,   \
          py::arg("hc_sinkhorn_eps")    = 1e-6,   \
          py::arg("norm_eps")           = 1e-6,   \
          py::arg("hc_post_mult_value") = 1.0,    \
          py::arg("sinkhorn_repeat")    = 20,      \
          py::arg("res_preshuffle")     = 0);     \
    m.def("mhc_post",                             \
          &aiter::mhc_post,                       \
          "mhc_post",                             \
          py::arg("out"),                         \
          py::arg("x"),                           \
          py::arg("residual"),                    \
          py::arg("post_layer_mix"),              \
          py::arg("comb_res_mix"),                \
          py::arg("store_nt") = -1);              \
    m.def("mhc_post_reduce",                      \
          &aiter::mhc_post_reduce,                \
          "mhc_post_reduce",                      \
          py::arg("out"),                         \
          py::arg("x"),                           \
          py::arg("residual"),                    \
          py::arg("post_layer_mix"),              \
          py::arg("comb_res_mix"),                \
          py::arg("pre_mix")  = std::nullopt,     \
          py::arg("store_nt") = -1);              \
    m.def("mhc_fused_post_pre_gemm_sqrsum",       \
          &aiter::mhc_fused_post_pre_gemm_sqrsum, \
          "mhc_fused_post_pre_gemm_sqrsum",       \
          py::arg("gemm_out_mul"),                \
          py::arg("gemm_out_sqrsum"),             \
          py::arg("next_residual"),               \
          py::arg("layer_input"),                 \
          py::arg("residual_in"),                 \
          py::arg("post_layer_mix"),              \
          py::arg("comb_res_mix"),                \
          py::arg("fn"),                          \
          py::arg("tile_m")          = 16,        \
          py::arg("tile_n")          = 32,        \
          py::arg("tile_k")          = 32,        \
          py::arg("w_preshuffle_bf16") = 0,    \
          py::arg("res_preshuffle") = 0);
#define CAUSAL_CONV1D_UPDATE_PYBIND                                            \
    m.def("causal_conv1d_update",                                              \
          &aiter::causal_conv1d_update,                                        \
          "Causal 1D convolution update with state (for inference/decoding).", \
          py::arg("x"),                                                        \
          py::arg("conv_state"),                                               \
          py::arg("weight"),                                                   \
          py::arg("bias"),                                                     \
          py::arg("out"),                                                      \
          py::arg("use_silu"),                                                 \
          py::arg("cache_seqlens"),                                            \
          py::arg("conv_state_indices"),                                       \
          py::arg("pad_slot_id") = -1);

#define CHUNK_GDR_FWD_H_PYBIND                      \
    m.def("chunk_gated_delta_rule_fwd_h_hip",       \
          &aiter::chunk_gated_delta_rule_fwd_h_hip, \
          "chunk_gated_delta_rule_fwd_h (HIP)",     \
          py::arg("k"),                             \
          py::arg("w"),                             \
          py::arg("u"),                             \
          py::arg("g"),                             \
          py::arg("gk"),                            \
          py::arg("initial_state"),                 \
          py::arg("initial_state_indices"),         \
          py::arg("cu_seqlens"),                    \
          py::arg("chunk_offsets"),                 \
          py::arg("h"),                             \
          py::arg("v_new"),                         \
          py::arg("final_state"),                   \
          py::arg("selected_bv"),                   \
          py::arg("has_initial_state"),             \
          py::arg("output_final_state"),            \
          py::arg("save_new_value"),                \
          py::arg("use_exp2"),                      \
          py::arg("g_head_major") = false);

#define MHA_FWD_NATIVE_SPLITKV_PYBIND                                       \
    m.def("mha_fwd_native_splitkv",                                         \
          &aiter::mha_fwd_native_splitkv,                                   \
          "Native HIP D64 BF16 split-K FMHA forward (producer + combine).", \
          py::arg("q"),                                                     \
          py::arg("k"),                                                     \
          py::arg("v"),                                                     \
          py::arg("o"),                                                     \
          py::arg("lse"),                                                   \
          py::arg("scratch_o"),                                            \
          py::arg("scratch_lse"),                                          \
          py::arg("softmax_scale"),                                         \
          py::arg("causal"),                                                \
          py::arg("return_lse"),                                            \
          py::arg("num_splits"));

#define CAUSAL_CONV1D_FWD_SPLIT_QKV_PYBIND                 \
    m.def("causal_conv1d_fwd_split_qkv_hip",               \
          &aiter::causal_conv1d_fwd_split_qkv_hip,         \
          "causal_conv1d prefill fused split q/k/v (HIP)", \
          py::arg("x"),                                    \
          py::arg("weight"),                               \
          py::arg("bias"),                                 \
          py::arg("conv_states"),                          \
          py::arg("cache_indices"),                        \
          py::arg("has_initial_state"),                    \
          py::arg("query_start_loc"),                      \
          py::arg("batch_ptr"),                            \
          py::arg("token_chunk_offset_ptr"),               \
          py::arg("q"),                                    \
          py::arg("k"),                                    \
          py::arg("v"),                                    \
          py::arg("k_dim"),                                \
          py::arg("v_dim"),                                \
          py::arg("n_programs"),                           \
          py::arg("block_m"),                              \
          py::arg("has_bias"),                             \
          py::arg("silu"),                                 \
          py::arg("pad_slot_id"));

#define FUSED_SPLIT_GDR_UPDATE_PYBIND                                 \
    m.def("fused_split_gdr_update",                                   \
          &aiter::fused_split_gdr_update,                             \
          "Fused split GDR decode update (HIP, ksplit4_db backend).", \
          py::arg("mixed_qkv"),                                       \
          py::arg("A_log"),                                           \
          py::arg("a"),                                               \
          py::arg("dt_bias"),                                         \
          py::arg("b_gate"),                                          \
          py::arg("initial_state_source"),                            \
          py::arg("initial_state_indices"),                           \
          py::arg("key_dim"),                                         \
          py::arg("value_dim"),                                       \
          py::arg("num_heads_qk"),                                    \
          py::arg("num_heads_v"),                                     \
          py::arg("head_dim"),                                        \
          py::arg("softplus_beta"),                                   \
          py::arg("softplus_threshold"),                              \
          py::arg("scale"),                                           \
          py::arg("use_qk_l2norm_in_kernel"),                         \
          py::arg("output"));

#define PAGED_PREFILL_GFX1201_PYBIND                               \
    m.def("paged_prefill_gfx1201_fwd",                             \
          &aiter::paged_prefill_gfx1201_fwd,                       \
          "gfx1201 causal paged prefill attention (HIP).",         \
          py::arg("q"),                                            \
          py::arg("k_cache"),                                      \
          py::arg("v_cache"),                                      \
          py::arg("out"),                                          \
          py::arg("cu_seqlens_q"),                                 \
          py::arg("seqused_k"),                                    \
          py::arg("block_table"),                                  \
          py::arg("softmax_scale"),                                \
          py::arg("q_scale"));                                     \
    m.def("paged_prefill_gfx1201_dequant_kv",                      \
          &aiter::paged_prefill_gfx1201_dequant_kv,                \
          "gfx1201 INT8 KV cache to BF16 with per-channel scale.", \
          py::arg("k_cache"),                                      \
          py::arg("v_cache"),                                      \
          py::arg("k_scale"),                                      \
          py::arg("v_scale"),                                      \
          py::arg("k_out"),                                        \
          py::arg("v_out"));

#define FLASH_ATTN_FWD_GFX1201_PYBIND                                   \
    m.def("flash_attn_fwd_gfx1201",                                     \
          &aiter::flash_attn_fwd_gfx1201,                               \
          "gfx1201 dense flash-attention forward, BF16, head size 128.", \
          py::arg("q"),                                                 \
          py::arg("k"),                                                 \
          py::arg("v"),                                                 \
          py::arg("out"),                                               \
          py::arg("softmax_lse"),                                       \
          py::arg("softmax_scale"),                                     \
          py::arg("causal"));

#define GDR_DECODE_PACKED_BF16_PYBIND                  \
    m.def("gdr_decode_packed_bf16",                    \
          &aiter::gdr_decode_packed_bf16,               \
          "gfx950 packed BF16 GDR decode (HIP).",      \
          py::arg("mixed_qkv"),                        \
          py::arg("a"),                                \
          py::arg("b"),                                \
          py::arg("dt_bias"),                          \
          py::arg("A_log"),                            \
          py::arg("indices"),                          \
          py::arg("state"),                            \
          py::arg("out"),                              \
          py::arg("scale"));

#define MXFP4_MOE_AUX_PYBIND                  \
    m.def("mxfp4_moe_sort_quant",             \
          &mxfp4_moe_sort_quant_kernel,       \
          py::arg("a_input"),                 \
          py::arg("topk_ids"),                \
          py::arg("topk_weight"),             \
          py::arg("sorted_token_ids"),        \
          py::arg("sorted_expert_ids"),       \
          py::arg("cumsum_tensor"),           \
          py::arg("reverse_sorted"),          \
          py::arg("sorted_weights"),          \
          py::arg("a_quant"),                 \
          py::arg("a_scale"),                 \
          py::arg("m_indices"),               \
          py::arg("bf16_zero_out"),           \
          py::arg("NE"),                      \
          py::arg("TOPK"),                    \
          py::arg("D_HIDDEN"),                \
          py::arg("MB"));                     \
    m.def("mxfp4_moe_sort",                   \
          &mxfp4_moe_sort_kernel,             \
          py::arg("topk_ids"),                \
          py::arg("topk_weight"),             \
          py::arg("sorted_token_ids"),        \
          py::arg("sorted_expert_ids"),       \
          py::arg("cumsum_tensor"),           \
          py::arg("reverse_sorted"),          \
          py::arg("sorted_weights"),          \
          py::arg("m_indices"),               \
          py::arg("bf16_zero_out"),           \
          py::arg("bf16_zero_workspace"),     \
          py::arg("sort3stage_ws"),           \
          py::arg("M_logical"),               \
          py::arg("NE"),                      \
          py::arg("TOPK"),                    \
          py::arg("D_HIDDEN"),                \
          py::arg("D_INTER"),                 \
          py::arg("MB"),                      \
          py::arg("prologue"),                \
          py::arg("num_local_tokens") = std::nullopt); \
    m.def("mxfp4_moe_quant",                  \
          &mxfp4_moe_quant_kernel,            \
          py::arg("a_input"),                 \
          py::arg("a_quant"),                 \
          py::arg("a_scale"),                 \
          py::arg("bf16_zero_out"),           \
          py::arg("NE"),                      \
          py::arg("TOPK"),                    \
          py::arg("D_HIDDEN"),                \
          py::arg("MB"));                     \
    m.def("mxfp4_moe_sort_scales",            \
          &mxfp4_moe_sort_scales_kernel,      \
          py::arg("a_scale"),                 \
          py::arg("sorted_token_ids"),        \
          py::arg("cumsum_tensor"),           \
          py::arg("a_scale_sorted_shuffled"), \
          py::arg("NE"),                      \
          py::arg("TOPK"),                    \
          py::arg("D_HIDDEN"),                \
          py::arg("MB"),                      \
          py::arg("max_sorted"));             \
    m.def("mxfp4_moe_scatter_reduce",         \
          &mxfp4_moe_scatter_reduce_kernel,   \
          py::arg("flat_out"),                \
          py::arg("reverse_sorted"),          \
          py::arg("sorted_weights"),          \
          py::arg("out"),                     \
          py::arg("NE"),                      \
          py::arg("TOPK"),                    \
          py::arg("D_HIDDEN"),                \
          py::arg("MB"));                     \
    m.def("mxfp4_moe_scatter_reduce_q",       \
          &mxfp4_moe_scatter_reduce_q_kernel, \
          py::arg("flat_out_q"),              \
          py::arg("flat_out_scale"),          \
          py::arg("reverse_sorted"),          \
          py::arg("sorted_weights"),          \
          py::arg("out"),                     \
          py::arg("NE"),                      \
          py::arg("TOPK"),                    \
          py::arg("D_HIDDEN"),                \
          py::arg("MB"));                     \
    m.def("_mxfp4_moe_sort_internal_is_supported", \
          &mxfp4_moe_sort_internal_is_supported,   \
          py::arg("NE"),                           \
          py::arg("TOPK"),                         \
          py::arg("D_HIDDEN"),                     \
          py::arg("MB"),                           \
          py::arg("zero_init"));

#define MLA_HK_V32_PYBIND               \
    m.def("hk_mla_v32_decode_fwd",      \
          &hk_mla_v32_decode_fwd,       \
          "hk_mla_v32_decode_fwd",      \
          py::arg("query"),             \
          py::arg("kv_buffer"),         \
          py::arg("qo_indptr"),         \
          py::arg("kv_indptr"),         \
          py::arg("kv_page_indices"),   \
          py::arg("kv_last_page_lens"), \
          py::arg("work_indptr"),       \
          py::arg("work_info_set"),     \
          py::arg("max_seqlen_q"),      \
          py::arg("softmax_scale"),     \
          py::arg("split_output"),      \
          py::arg("split_lse"),         \
          py::arg("final_output"));

#define MLA_HK_V40_PYBIND               \
    m.def("hk_mla_v40_decode_fwd",      \
          &hk_mla_v40_decode_fwd,       \
          "hk_mla_v40_decode_fwd",      \
          py::arg("query"),             \
          py::arg("query_rope"),        \
          py::arg("kv_buffer"),         \
          py::arg("kv_buffer_rope"),    \
          py::arg("qo_indptr"),         \
          py::arg("kv_page_indices"),   \
          py::arg("kv_last_page_lens"), \
          py::arg("work_indptr"),       \
          py::arg("work_info_set"),     \
          py::arg("max_seqlen_q"),      \
          py::arg("softmax_scale"),     \
          py::arg("split_output"),      \
          py::arg("split_lse"),         \
          py::arg("final_output"),      \
          py::arg("attn_sink") = py::none());

#define FP8_MQA_LOGITS_PYBIND             \
    m.def("fp8_mqa_logits",               \
          &aiter::fp8_mqa_logits,         \
          py::arg("out"),                 \
          py::arg("q_fp8"),               \
          py::arg("k_fp8"),               \
          py::arg("kv_scale"),            \
          py::arg("weights"),             \
          py::arg("cu_seqlen_ks"),        \
          py::arg("cu_seqlen_ke"),        \
          py::arg("BlockM")       = 0,    \
          py::arg("SplitN")       = 0,    \
          py::arg("num_warps")    = 0,    \
          py::arg("TotalCuCount") = 256,  \
          py::arg("clean_logits") = true, \
          py::arg("reverse_rows") = -1);

#define KPOOL_COMPRESS_PYBIND                                                                 \
    m.def("kpool_compress_insert",                                                            \
          &aiter::kpool_compress_insert,                                                      \
          "GLM-5.3-Flash indexer kpool prefill insert (bit-exact with the vLLM Triton path)", \
          py::arg("kv_cache"),                                                                \
          py::arg("k"),                                                                       \
          py::arg("gate_score"),                                                              \
          py::arg("ape"),                                                                     \
          py::arg("slot_mapping"),                                                            \
          py::arg("pool_size"),                                                               \
          py::arg("round_scale")    = true,                                                   \
          py::arg("lanes_per_pool") = 0);                                                     \
    m.def("kpool_decode_update",                                                              \
          &aiter::kpool_decode_update,                                                        \
          "GLM-5.3-Flash indexer kpool decode update (tail ring stash + pool close)",         \
          py::arg("kv_cache"),                                                                \
          py::arg("tail_kv_cache"),                                                           \
          py::arg("tail_slot_mapping"),                                                       \
          py::arg("key"),                                                                     \
          py::arg("slot_score"),                                                              \
          py::arg("ape"),                                                                     \
          py::arg("slot_mapping"),                                                            \
          py::arg("positions"),                                                               \
          py::arg("pool_size"),                                                               \
          py::arg("round_scale") = true);                                                     \
    m.def("kpool_mixed_write",                                                                \
          &aiter::kpool_mixed_write,                                                          \
          "GLM-5.3-Flash indexer kpool insert + tail seed + decode in one launch",            \
          py::arg("kv_cache"),                                                                \
          py::arg("ape"),                                                                     \
          py::arg("pool_size"),                                                               \
          py::arg("round_scale")               = true,                                        \
          py::arg("lanes_per_pool")            = 0,                                           \
          py::arg("prefill_k")                 = py::none(),                                  \
          py::arg("prefill_gate")              = py::none(),                                  \
          py::arg("prefill_slot_mapping")      = py::none(),                                  \
          py::arg("prefill_tail_slot_mapping") = py::none(),                                  \
          py::arg("tail_kv_cache")             = py::none(),                                  \
          py::arg("decode_tail_slot_mapping")  = py::none(),                                  \
          py::arg("decode_key")                = py::none(),                                  \
          py::arg("decode_gate")               = py::none(),                                  \
          py::arg("decode_slot_mapping")       = py::none(),                                  \
          py::arg("decode_positions")          = py::none());

#define FUSED_INDEXED_GATED_RESIDUAL_PYBIND        \
    m.def("fused_indexed_gated_residual_hip",      \
          &fused_indexed_gated_residual,           \
          py::arg("residual"),                     \
          py::arg("x"),                            \
          py::arg("gate"),                         \
          py::arg("indices"),                      \
          py::arg("out"),                          \
          py::arg("round_intermediate"));
