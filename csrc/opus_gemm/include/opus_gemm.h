// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// Exact-kid OPUS entry points. aiter_tensor_t keeps this header torch-free.
#include "aiter_tensor.h"
#include <optional>

void opus_gemm_a16w16_launch(aiter_tensor_t& XQ,
                             aiter_tensor_t& WQ,
                             aiter_tensor_t& Y,
                             std::optional<aiter_tensor_t> bias,
                             std::optional<aiter_tensor_t> workspace,
                             int kid,
                             int split_k);

void opus_gemm_a8w8_launch(aiter_tensor_t& XQ,
                           aiter_tensor_t& WQ,
                           aiter_tensor_t& Y,
                           int kid);

// Blockscale interfaces require both scale tensors.
void opus_gemm_a8w8_blockscale_launch(aiter_tensor_t& XQ,
                                      aiter_tensor_t& WQ,
                                      aiter_tensor_t& Y,
                                      aiter_tensor_t& x_scale,
                                      aiter_tensor_t& w_scale,
                                      int kid);

void opus_gemm_a8w8_blockscale_bpreshuffle_launch(
    aiter_tensor_t& XQ,
    aiter_tensor_t& WQ,
    aiter_tensor_t& x_scale,
    aiter_tensor_t& w_scale,
    aiter_tensor_t& Y,
    int kid,
    std::optional<aiter_tensor_t> workspace = std::nullopt);

// gfx950 MXFP8 1x128 blockscale with plain A / B in the NT / NN / TT / TN layouts;
// the layout is read from the XQ / WQ strides. BF16 Y.
void opus_gemm_a8w8_blockscale_mxfp8_launch(aiter_tensor_t& XQ,
                                            aiter_tensor_t& WQ,
                                            aiter_tensor_t& x_scale,
                                            aiter_tensor_t& w_scale,
                                            aiter_tensor_t& Y,
                                            int kid);

// MXFP8 x MXFP8 (gfx950): fp8 XQ [B, M, K] and WQ [B, N, K] views, row-major
// [B * rows, K/32] e8m0 scales, bf16 Y [B, M, N]; split-K kids take a caller
// workspace. a8w8_mxfp8: plain NT / NN / TT / TN from the strides;
// a8w8_mxfp8_bpreshuffle: NT with WQ = shuffle_weight(w, (16, 16)).
void opus_gemm_a8w8_mxfp8_launch(aiter_tensor_t& XQ,
                                 aiter_tensor_t& WQ,
                                 aiter_tensor_t& Y,
                                 aiter_tensor_t& x_scale,
                                 aiter_tensor_t& w_scale,
                                 std::optional<aiter_tensor_t> workspace,
                                 int kid,
                                 int split_k);
void opus_gemm_a8w8_mxfp8_bpreshuffle_launch(aiter_tensor_t& XQ,
                                             aiter_tensor_t& WQ,
                                             aiter_tensor_t& Y,
                                             aiter_tensor_t& x_scale,
                                             aiter_tensor_t& w_scale,
                                             std::optional<aiter_tensor_t> workspace,
                                             int kid,
                                             int split_k);

// MXFP4 x MXFP4 (gfx950), row-major (Triton gemm_afp4wfp4 layout): fp4x2
// XQ [B, M, K/2], WQ [B, N, K/2], e8m0 scales [rows, K/32], bf16 Y [B, M, N];
// split-K kids take a caller workspace.
void opus_gemm_a4w4_launch(aiter_tensor_t& XQ,
                           aiter_tensor_t& WQ,
                           aiter_tensor_t& Y,
                           aiter_tensor_t& x_scale,
                           aiter_tensor_t& w_scale,
                           std::optional<aiter_tensor_t> workspace,
                           int kid,
                           int split_k);

// MXFP4 x MXFP4 (gfx950): fp4x2 XQ [B, M, K/2], shuffle_weight WQ [B, N, K/2],
// e8m0_shuffle scales, bf16 Y [B, M, N]; split-K kids take a caller workspace.
void opus_gemm_a4w4_bpreshuffle_launch(aiter_tensor_t& XQ,
                           aiter_tensor_t& WQ,
                           aiter_tensor_t& Y,
                           aiter_tensor_t& x_scale,
                           aiter_tensor_t& w_scale,
                           std::optional<aiter_tensor_t> workspace,
                           int kid,
                           int split_k);

// FP8 blockscale grouped GEMMs (gfx950, DeepGEMM interfaces), E8M0 scales, nothing shuffled.
//
// Status of the two launchers. An invalid request (dtypes, shapes that do not match, an output that overlaps
// itself) throws. A valid one the kernels do not take launches nothing and returns why, for the caller to run its
// backup (aiter/ops/opus/gemm_op_a8w8_blockscale_grouped.py mirrors the values); with strict it throws the reason
// instead, for a caller that has no backup (a forced OPUS call, a traced launch).
enum OpusA8W8BsGroupedStatus : int
{
  OPUS_A8W8_BS_GROUPED_LAUNCHED = 0,
  OPUS_A8W8_BS_GROUPED_UNSUPPORTED_DEVICE = 1,   // not gfx950, or built without it
  OPUS_A8W8_BS_GROUPED_UNSUPPORTED_SHAPE = 2,    // M-grouped: K = 0, no column to multiply
  OPUS_A8W8_BS_GROUPED_UNSUPPORTED_LAYOUT = 3,   // storage order or strides of an operand, a scale, C or the layout
  OPUS_A8W8_BS_GROUPED_UNSUPPORTED_BOUNDS = 4,   // past the kernels' 32-bit offsets, plan or grid limits
};

// M-grouped (fwd NT / dgrad NN): group = grouped_layout [M] (contiguous, workspace int32 [2 G]) or masked_m [G].
// x_scale [M, ceil(K/128)], w_scale [G, ceil(N/128), ceil(K/128)]. Returns an OpusA8W8BsGroupedStatus.
int opus_gemm_a8w8_blockscale_grouped_launch(aiter_tensor_t& XQ,
                                             aiter_tensor_t& WQ,
                                             aiter_tensor_t& Y,
                                             aiter_tensor_t& x_scale,
                                             aiter_tensor_t& w_scale,
                                             aiter_tensor_t& group,
                                             aiter_tensor_t& workspace,
                                             int kid,
                                             bool masked,
                                             bool strict = false);

// K-grouped (wgrad TN): Y[g] (+)= XQ[rows of g]^T WQ[rows of g], grouped_layout int32 [G] rows per group.
// Returns an OpusA8W8BsGroupedStatus.
int opus_gemm_a8w8_blockscale_k_grouped_launch(aiter_tensor_t& XQ,
                                               aiter_tensor_t& WQ,
                                               aiter_tensor_t& Y,
                                               aiter_tensor_t& x_scale,
                                               aiter_tensor_t& w_scale,
                                               aiter_tensor_t& grouped_layout,
                                               std::optional<aiter_tensor_t> C,
                                               aiter_tensor_t& workspace,
                                               int kid,
                                               int seg_len,
                                               bool pad = true,
                                               bool strict = false);
