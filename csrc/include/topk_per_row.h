// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"
#include <cstdint>
#include <optional>

void top_k_per_row_prefill(const aiter_tensor_t& logits,
                           const aiter_tensor_t& rowStarts,
                           const aiter_tensor_t& rowEnds,
                           aiter_tensor_t& indices,
                           std::optional<aiter_tensor_t> values,
                           int64_t numRows,
                           int64_t stride0,
                           int64_t stride1,
                           int64_t k                               = 2048,
                           std::optional<aiter_tensor_t> workspace = std::nullopt,
                           bool stable                             = false);

void top_k_per_row_decode(const aiter_tensor_t& logits,
                          int64_t next_n,
                          const aiter_tensor_t& seqLens,
                          aiter_tensor_t& indices,
                          int64_t numRows,
                          int64_t stride0,
                          int64_t stride1,
                          int64_t k                               = 2048,
                          std::optional<aiter_tensor_t> workspace = std::nullopt,
                          bool stable                             = false,
                          std::optional<aiter_tensor_t> values    = std::nullopt);

// Stable FP32 decode selector, k=512. Split launches initialize the counters
// in caller-provided scratch on the current stream.
int64_t topk_ballot_workspace_size(int64_t rows, int64_t parts);
void top_k_per_row_decode_ballot(const aiter_tensor_t& logits,
                                 int64_t next_n,
                                 const aiter_tensor_t& seq_lens,
                                 aiter_tensor_t& indices,
                                 std::optional<aiter_tensor_t> values,
                                 int64_t parts,
                                 std::optional<aiter_tensor_t> workspace);

// Sampled fp32 prefill selector (csrc/kernels/topk_per_row_sampled_kernels.cu).
// Same call shape as top_k_per_row_prefill, so the two are interchangeable at
// the Python layer and directly comparable under one perftest. Ask
// topk_sampled_supports() before calling.
void top_k_per_row_prefill_sampled(const aiter_tensor_t& logits,
                                   const aiter_tensor_t& rowStarts,
                                   const aiter_tensor_t& rowEnds,
                                   aiter_tensor_t& indices,
                                   std::optional<aiter_tensor_t> values,
                                   int64_t numRows,
                                   int64_t stride0,
                                   int64_t stride1,
                                   int64_t k                               = 2048,
                                   std::optional<aiter_tensor_t> workspace = std::nullopt,
                                   // Whether the caller actually supplied per-row bounds.
                                   // False picks the kernels that do not bounds-check
                                   // every element; true keeps them.
                                   bool ragged = true,
                                   // NaN order: false ranks a negative NaN below -inf, as
                                   // top_k_per_row_prefill does; true ranks every NaN above
                                   // +inf, as topk_select does. Indices only.
                                   bool nan_high = false,
                                   // Ascending column order with ties to the smaller column,
                                   // as top_k_per_row_prefill's stable=True and topk_select's
                                   // tie='low' (with nan_high) give.
                                   bool stable = false);

int64_t topk_sampled_workspace_size(int64_t numRows, int64_t stride0, int64_t k);
// device_id < 0 asks about the current device.
bool topk_sampled_supports(int64_t numRows, int64_t stride0, int64_t k, int64_t device_id = -1);

// Workspace-management queries exposed to Python (see get_topk_mb_workspace).
int64_t topk_mb_workspace_size(int64_t numRows, int64_t stride0, int64_t k, bool is_decode);
int64_t topk_ob_workspace_size(int64_t numRows, int64_t stride0, int64_t k, bool is_decode);
bool topk_use_mulblocks(int64_t numRows, int64_t stride0);
