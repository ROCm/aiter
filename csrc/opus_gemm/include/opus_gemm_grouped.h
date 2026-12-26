// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// gfx950 grouped GEMM entries (opus_gemm_grouped.cu). aiter_tensor_t keeps this header torch-free.
#include "aiter_tensor.h"
#include <optional>

// Status of the BF16 grouped launchers. An invalid request (dtypes, shapes that do not match, outputs that
// overlap) throws. A valid one the native kernels do not take launches nothing and returns why, for the
// caller to run its backup (aiter/ops/opus/gemm_op_a16w16_grouped.py mirrors the values).
enum OpusGroupedStatus : int
{
  OPUS_GROUPED_LAUNCHED = 0,
  OPUS_GROUPED_UNSUPPORTED_DEVICE = 1,   // not gfx950, or built without it
  OPUS_GROUPED_UNSUPPORTED_SHAPE = 2,    // M-grouped: K under 1
  OPUS_GROUPED_UNSUPPORTED_LAYOUT = 3,   // strides, base alignment, an odd-length operand that ends its allocation
  OPUS_GROUPED_UNSUPPORTED_BOUNDS = 4,   // past the kernels' 32-bit offsets, plan or grid limits
};

// M-grouped GEMM (DeepGEMM m_grouped interface); group = grouped_layout [M] or masked_m [G];
// workspace: int32 [2 G] (contiguous).
int opus_gemm_a16w16_grouped_launch(aiter_tensor_t& XQ,
                                    aiter_tensor_t& WQ,
                                    aiter_tensor_t& Y,
                                    aiter_tensor_t& group,
                                    aiter_tensor_t& workspace,
                                    int kid,
                                    bool masked);

// K-grouped GEMM (DeepGEMM k_grouped interface): Y[g] (+)= XQ[rows of g]^T WQ[rows of g]; grouped_layout:
// int32 [G], the rows (K) of each group; pad: every group but the last is padded to OPUS_A16W16_GROUP_ALIGN rows.
int opus_gemm_a16w16_k_grouped_launch(aiter_tensor_t& XQ,
                                      aiter_tensor_t& WQ,
                                      aiter_tensor_t& Y,
                                      aiter_tensor_t& grouped_layout,
                                      std::optional<aiter_tensor_t> C,
                                      aiter_tensor_t& workspace,
                                      int kid,
                                      int seg_len,
                                      bool pad);

// MXFP4 K-grouped GEMM (gfx950, wgrad TN): Y[g] = (C[g] +) XQ[rows of g]^T WQ[rows of g], fp32 Y [G, M, N].
// XQ [R, ceil(M/2)] / WQ [R, ceil(N/2)] fp4x2 by rows (column m in byte m / 2, even m in the low nibble), E8M0 scales 32x1
// along the rows: x_scale [R/32, M], w_scale [R/32, N]; grouped_layout int32 [G] rows per group.
void opus_gemm_a4w4_k_grouped_launch(aiter_tensor_t& XQ,
                                     aiter_tensor_t& WQ,
                                     aiter_tensor_t& Y,
                                     aiter_tensor_t& x_scale,
                                     aiter_tensor_t& w_scale,
                                     aiter_tensor_t& grouped_layout,
                                     std::optional<aiter_tensor_t> C,
                                     aiter_tensor_t& workspace,
                                     int kid,
                                     int seg_len);
