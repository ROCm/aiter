#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// MiniMax-M3.1 TP1 MoE kernels for gfx950 (aiter/ops/m3_tp1_moe.py).
// Torch-free: tensors cross as aiter_tensor_t, launches go to aiter::getCurrentHIPStream().
#include "aiter_tensor.h"
#include <cstdint>
#include <optional>

namespace aiter {

// MoE GEMM2 (H 6144, I 3072, sort block 128) on ragged 256-row expert tiles: the per-route bf16
// rows out[token, slot] of aiter's v2 "reduce" GEMM2. cnt / tiles / ntiles: tile-list scratch.
void m3_tp1_moe_g2(const aiter_tensor_t& a2,                // [sorted, 1536] MXFP4, GEMM1's output
                   const aiter_tensor_t& a2_scale,          // its sorted, shuffled e8m0 scales
                   const aiter_tensor_t& w2_b,              // relayout_w2 weight bytes
                   const aiter_tensor_t& w2_bs,             // relayout_w2 scale bytes
                   const aiter_tensor_t& sorted_ids,        // [sorted] int32, token | slot << 24
                   const aiter_tensor_t& sorted_weights,    // [sorted] fp32
                   const aiter_tensor_t& sorted_expert_ids, // [sorted / 128] int32
                   const aiter_tensor_t& num_valid_ids,     // [>= 1] int32
                   aiter_tensor_t& cnt,                     // [>= sorted / 128] int32
                   aiter_tensor_t& tiles,                   // [>= sorted / 128, 4] int32
                   aiter_tensor_t& ntiles,                  // [>= 1] int32
                   aiter_tensor_t& out,                     // [m, topk, 6144] bf16
                   int64_t m,
                   int64_t topk);

// The same route rows from 8 waves per CU (per-XCD work queues); ctl: [>= 10] int32 queue state.
// Route rows past its 32-bit store offsets (m * topk * 6144 * 2 > 0xFFFF0000) are refused.
void m3_tp1_moe_g2_w8(const aiter_tensor_t& a2,
                      const aiter_tensor_t& a2_scale,
                      const aiter_tensor_t& w2_b,
                      const aiter_tensor_t& w2_bs,
                      const aiter_tensor_t& sorted_ids,
                      const aiter_tensor_t& sorted_weights,
                      const aiter_tensor_t& sorted_expert_ids,
                      const aiter_tensor_t& num_valid_ids,
                      aiter_tensor_t& cnt,
                      aiter_tensor_t& tiles,
                      aiter_tensor_t& ctl,
                      aiter_tensor_t& out,
                      int64_t m,
                      int64_t topk);

// moe_g2_w8 on a tile list and work-queue state m3_tp1_moe_sort wrote (no tile prepass); the
// kernel re-zeroes the queues when done, so the list can be run again (not concurrently).
void m3_tp1_moe_g2_w8_tiles(const aiter_tensor_t& a2,
                            const aiter_tensor_t& a2_scale,
                            const aiter_tensor_t& w2_b,
                            const aiter_tensor_t& w2_bs,
                            const aiter_tensor_t& sorted_ids,
                            const aiter_tensor_t& sorted_weights,
                            const aiter_tensor_t& tiles,
                            aiter_tensor_t& ctl,
                            aiter_tensor_t& out,
                            int64_t m,
                            int64_t topk);

// One-launch MoE sort (128 experts, top-4, 128-row blocks): moe_sorting's arrays for the MXMOE
// pipeline, and moe_g2_w8's tiles and work-queue state (ctl). At most 32768 tokens.
void m3_tp1_moe_sort(const aiter_tensor_t& topk_ids,
                     const aiter_tensor_t& topk_weights,
                     std::optional<aiter_tensor_t> num_local_tokens,
                     aiter_tensor_t& sorted_ids,
                     aiter_tensor_t& sorted_weights,
                     aiter_tensor_t& sorted_expert_ids,
                     aiter_tensor_t& num_valid_ids,
                     aiter_tensor_t& m_indices,
                     aiter_tensor_t& reverse_sorted,
                     aiter_tensor_t& tiles,
                     aiter_tensor_t& ctl);

} // namespace aiter
