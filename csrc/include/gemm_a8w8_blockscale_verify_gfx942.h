#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"

namespace aiter {

// gfx942: out[M, N] = (XQ * x_scale) @ (WQ * w_scale)^T in BF16 for 33 <= M <= 192, XQ FP8 [M, K] contiguous, WQ
// FP8 [N, K] with contiguous rows (any row stride >= K), x_scale FP32 [M, K/128] with contiguous K blocks,
// w_scale FP32 [N/128, K/128], N and K multiples of 128. One workgroup per 128-row block of WQ holds every row of
// XQ. splits 0: stream-K over grid workgroups, counters at least N/128 zeroed int32 (left zero) and workspace at
// least grid x 2 x 32 ceil(M/32) x 128 FP32; splits > 1: that many K splits summed in order by a reduce kernel,
// workspace at least splits x M x N FP32; splits 1: one pass. Deterministic in every mode. Calls that share a
// stream-K workspace must not overlap.
void gemm_a8w8_blockscale_verify_gfx942_out(const aiter_tensor_t& out,
                                            const aiter_tensor_t& XQ,
                                            const aiter_tensor_t& WQ,
                                            const aiter_tensor_t& x_scale,
                                            const aiter_tensor_t& w_scale,
                                            const aiter_tensor_t& workspace,
                                            const aiter_tensor_t& counters,
                                            int splits,
                                            int grid);

}  // namespace aiter
