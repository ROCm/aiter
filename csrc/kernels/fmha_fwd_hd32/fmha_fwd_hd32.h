// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#include "aiter_tensor.h"

namespace aiter {

// Head-dim-32 bf16 FMHA forward for gfx942 (non-causal, no mask / bias / dropout).
//
// Torch-free entry; every buffer is allocated by the Python side (aiter/ops/mha_hd32.py).
//   q            [B, Sq, H, 32]  bf16, unit stride on the last dim (any other strides)
//   k, v         [B, Sk, H, 32]  bf16, unit last stride, k and v must have identical strides
//   o            [B, Sq, H, 32]  bf16, unit last stride
//   scratch_o    [G, B*H*Sq, 32] fp32 split-KV partial outputs   (only read when num_splits > 1)
//   scratch_lse  [G, B*H*Sq]     fp32 split-KV partial log2-lse  (only read when num_splits > 1)
//   rope_tab     [L, 16, 2]      fp32 (cos, sin) per rotary pair, or an empty tensor for "no RoPE"
//   kmax         [B*H, ceil(Sk/256)] fp32 per-block partial max_k |k|_2 from fmha_hd32_kmax
//   (enables the static softmax reference),
//                or an empty tensor (online max);
//                not usable together with rope_k > 0
//   rope_k       number of leading kv tokens rotated (K token t uses table row t % L); q token i
//   uses row i
// num_splits >= 1 is the number of kv ranges (grid.z); > 1 adds a merge kernel.
void fmha_fwd_hd32(aiter_tensor_t& q,
                   aiter_tensor_t& k,
                   aiter_tensor_t& v,
                   aiter_tensor_t& o,
                   aiter_tensor_t& scratch_o,
                   aiter_tensor_t& scratch_lse,
                   aiter_tensor_t& rope_tab,
                   aiter_tensor_t& kmax,
                   double softmax_scale,
                   int64_t num_splits,
                   int64_t rope_k);

// kmax[(b*H + h) * ceil(L/256) + blk] = max over the 256 tokens of block blk of |k[b, :, h]|_2
// (every entry is written; no initialisation needed).
void fmha_hd32_kmax(aiter_tensor_t& k, aiter_tensor_t& kmax);

// Standalone RoPE pass for K ([B, L, H, 32] view, any strides with unit last stride):
// out = rotate(k) for the first n_rope tokens (table row t % rope_tab.size(0)), plain copy
// otherwise.
void fmha_hd32_rope_k(aiter_tensor_t& k,
                      aiter_tensor_t& out,
                      aiter_tensor_t& rope_tab,
                      int64_t n_rope);

} // namespace aiter
