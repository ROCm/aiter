#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_tensor.h"

namespace aiter {
namespace torch_itfs {

// Apply normalized Walsh-Hadamard rotation to contiguous hd128 rows. When `mean` is a valid
// (batch, heads, 128) fp32 tensor its per-(batch, head, channel) values are subtracted first,
// fusing K-smoothing into the rotation pass; pass an empty tensor to skip it.
void rotate_activation_hd128(aiter_tensor_t& out,
                             const aiter_tensor_t& input,
                             const aiter_tensor_t& mean,
                             aiter_tensor_t& partial_amax);

// Rotate hd128 rows and emit token-major MX data plus one E8M0 scale per 32 values. `mean` is
// the optional K mean documented above; pass an empty tensor for Q.
void rotate_activation_mxfp8_quant(aiter_tensor_t& out,
                                   aiter_tensor_t& scale,
                                   const aiter_tensor_t& input,
                                   double multiplier,
                                   const aiter_tensor_t& mean);

// As above on the [b, s, 2h, 128] half-head view of hd256 K, but the data goes straight into the
// hd256 MXFP8 code object's 64-token K records, E8M0 tail included; `scale` stays token-major.
void rotate_activation_mxfp8_quant_k_hd256(aiter_tensor_t& out,
                                           aiter_tensor_t& scale,
                                           const aiter_tensor_t& input,
                                           const aiter_tensor_t& mean);

void rotate_activation_mxfp6_quant(aiter_tensor_t& out,
                                   aiter_tensor_t& scale,
                                   const aiter_tensor_t& input,
                                   double multiplier);

// The K variants write the coalesced tile layouts consumed directly by MHA v4 code objects.
// `head_split` divides the head axis into (heads / head_split, head_split) and places the inner
// index inside the tile axis. hd128 passes 1; hd256 runs as 2h half-heads and passes 2 so the two
// halves of a head land adjacent per tile, which is the layout its code object reads.
void rotate_activation_mxfp6_quant_k(aiter_tensor_t& out,
                                     aiter_tensor_t& scale,
                                     const aiter_tensor_t& input,
                                     const aiter_tensor_t& mean,
                                     int64_t head_split = 1);

void quantize_v_mxfp6_fp6_p(aiter_tensor_t& out,
                            aiter_tensor_t& scale,
                            const aiter_tensor_t& input,
                            int64_t head_split = 1);

void rotate_activation_mxfp4_quant(aiter_tensor_t& out,
                                   aiter_tensor_t& scale,
                                   const aiter_tensor_t& input,
                                   double multiplier);

void rotate_activation_mxfp4_quant_k(aiter_tensor_t& out,
                                     aiter_tensor_t& scale,
                                     const aiter_tensor_t& input,
                                     const aiter_tensor_t& mean,
                                     int64_t head_split = 1);

void quantize_v_mxfp4_fp6_p(aiter_tensor_t& out,
                            aiter_tensor_t& scale,
                            const aiter_tensor_t& input,
                            int64_t head_split = 1);

void quantize_v_mxfp4(aiter_tensor_t& out,
                      aiter_tensor_t& scale,
                      const aiter_tensor_t& input,
                      int64_t head_split = 1);

// Gated per-(batch, head, channel) mean of BSHD K over every max(1, S / sample_rows)-th row, into
// fp32 `out` (batch, heads, dim): the mean where its squared norm exceeds min_common^2 times the
// mean squared row norm, zeros elsewhere. `partial` (batch * heads, chunks, dim + 1) fp32 is the
// workspace; its chunk count sets the parallelism.
void k_smooth_mean(aiter_tensor_t& out,
                   aiter_tensor_t& partial,
                   const aiter_tensor_t& input,
                   int64_t sample_rows,
                   double min_common);
// MHA v4's MXFP8 hd128 operands from contiguous BSHD q, k and v of one shape, in 3 launches on
// gfx950: what k_smooth_mean, the per-tensor FP8 quantization of v and
// rotate_activation_mxfp8_quant of q and of k (with the gated mean) write, bitwise for finite
// inputs whose largest |v| is above about 5.4e-33 (mha_v4_quant.cu). `q_scale` is the Q
// scales' padded storage: 4 bytes per row, then slack this zeroes. `k_partial` (batch * heads,
// chunks, 129) and `v_partial` (one fp32 per 8192 elements of v) are workspaces; `dtype_max` is the
// FP8 maximum v is scaled to.
void mha_v4_mxfp8_quant_chain(aiter_tensor_t& q_out,
                              aiter_tensor_t& q_scale,
                              aiter_tensor_t& k_out,
                              aiter_tensor_t& k_scale,
                              aiter_tensor_t& v_out,
                              aiter_tensor_t& v_scale,
                              aiter_tensor_t& k_mean,
                              aiter_tensor_t& k_partial,
                              aiter_tensor_t& v_partial,
                              const aiter_tensor_t& q,
                              const aiter_tensor_t& k,
                              const aiter_tensor_t& v,
                              double multiplier,
                              int64_t sample_rows,
                              double min_common,
                              double dtype_max);
// MHA v4's MXFP6 hd128 operands from contiguous BSHD q, k and v of one shape, in 2 launches on
// gfx950: what k_smooth_mean, rotate_activation_mxfp6_quant of q, rotate_activation_mxfp6_quant_k
// of k (with the gated mean) and quantize_v_mxfp6_fp6_p of v write, and the zeroed slack of
// their Q and V scale storage, bitwise for finite inputs (mha_v4_quant.cu). Each buffer is the
// stock one: `q_scale` and `v_scale` are the scales' padded storage, which this zeroes after the
// scales; `k_out`, `k_scale` and `v_out` the raw K data, K scale and V buffers. `k_partial`
// (batch * heads, chunks, 129) is the K-mean workspace.
void mha_v4_mxfp6_quant_chain(aiter_tensor_t& q_out,
                              aiter_tensor_t& q_scale,
                              aiter_tensor_t& k_out,
                              aiter_tensor_t& k_scale,
                              aiter_tensor_t& v_out,
                              aiter_tensor_t& v_scale,
                              aiter_tensor_t& k_mean,
                              aiter_tensor_t& k_partial,
                              const aiter_tensor_t& q,
                              const aiter_tensor_t& k,
                              const aiter_tensor_t& v,
                              double multiplier,
                              int64_t sample_rows,
                              double min_common);

} // namespace torch_itfs
} // namespace aiter
