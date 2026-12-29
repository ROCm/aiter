// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#include "aiter_tensor.h"

namespace aiter {
// gfx942 prefill path of mega_mhc (H=5120, hc=4, BF16 output); see
// aiter/ops/mega_mhc.py. Three steps run on the current stream: this row pass, a
// hipBLASLt GEMM of the updated residual against the hi/lo pack of fn, and the
// gate pass below.
//
// Row pass, one wave per row. With has_post: residual_out = bf16(post * sublayer_out
// + comb^T residual). The collapse is layer_input = bf16(sum_s pre[s] * R'[s]),
// where R' is residual_out (residual without post) and pre is pre_mix, or stream
// 0 with identity_pre. sq[t] = (sum R'^2, sum layer_input^2) in FP32. layer_input
// is then normalized in place: bf16(x * rstd(norm_eps) * norm_weight).
// residual (T, 4, H), residual_out (T, 4, H), sublayer_out (T, H) and layer_input
// (T, H) are contiguous BF16 and 16-byte aligned; sq is (T, 2) FP32; post_mix is
// (T, 4) or (T, 4, 1) and comb_mix (T, 4, 4) FP32; pre_mix is (T, 4) FP32;
// norm_weight is (H) BF16 or FP32. Tensors the mode does not read (sublayer_out,
// post_mix, comb_mix, residual_out without has_post; pre_mix with identity_pre)
// are not touched and may be any placeholder.
void mega_mhc_rows_gfx942_phase1(aiter_tensor_t& residual_out,
                                 aiter_tensor_t& layer_input,
                                 aiter_tensor_t& sq,
                                 aiter_tensor_t& residual,
                                 aiter_tensor_t& sublayer_out,
                                 aiter_tensor_t& post_mix,
                                 aiter_tensor_t& comb_mix,
                                 aiter_tensor_t& pre_mix,
                                 aiter_tensor_t& norm_weight,
                                 float norm_eps,
                                 bool has_post,
                                 bool identity_pre);

// Gate pass, one thread per row. dots holds the GEMM of the updated residual
// against the pack: (T, 64) rows of [hi 24, lo 24, zero 16], or with transposed
// (48, T). Writes next_pre (T, 4), post_out (T, 4, 1) and comb_out (T, 4, 4), all
// contiguous FP32, from the hi + lo products, sq, hc_scale (3) and hc_base (24).
// sinkhorn_repeat >= 1 as in mega_mhc.
void mega_mhc_rows_gfx942_gates(aiter_tensor_t& next_pre,
                                aiter_tensor_t& post_out,
                                aiter_tensor_t& comb_out,
                                aiter_tensor_t& dots,
                                aiter_tensor_t& sq,
                                aiter_tensor_t& hc_scale,
                                aiter_tensor_t& hc_base,
                                int hidden,
                                float rms_eps,
                                float hc_pre_eps,
                                float hc_sinkhorn_eps,
                                float hc_post_mult,
                                int sinkhorn_repeat,
                                bool transposed);
} // namespace aiter
