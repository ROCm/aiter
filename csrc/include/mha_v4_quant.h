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

// Quantize contiguous `input` to `out` (int8 or native FP8) with one fp32 `scale`, the largest
// magnitude over `dtype_max`. `partial_amax` is the workspace, one slot per 8192 elements; with
// `has_amax` it already holds maxima that cover the input, as rotate_activation_hd128 writes them,
// and the scale is the maximum times fp32(1 / dtype_max): the FlyDSL attention all-to-all computes
// the same scale and must match it bit for bit.
// A one-element `fold` raises the scale by less than 2x until scale * fold * fold_slope is a power
// of two; pass an empty tensor to skip it.
void quantize_per_tensor(aiter_tensor_t& out,
                         aiter_tensor_t& scale,
                         aiter_tensor_t& partial_amax,
                         const aiter_tensor_t& input,
                         bool has_amax,
                         double dtype_max,
                         const aiter_tensor_t& fold,
                         double fold_slope);

// Quantize contiguous hd128 BSHD V to native FP8 with one fp32 scale per (batch, head, channel).
// `partial_amax` (batch * heads, ceil(S / 128), 128) fp32 is the workspace.
void quantize_v_fp8(aiter_tensor_t& out,
                    aiter_tensor_t& scale,
                    aiter_tensor_t& partial_amax,
                    const aiter_tensor_t& input,
                    double fp8_max);

// Rotate contiguous hd128 BF16/FP16 rows (optionally subtracting a (batch, heads, 128) fp32
// `mean`) and per-tensor FP8 quantize without materialising a full-size rotated buffer.
// `partial_amax` holds one fp32 slot per 32 rows; optional `fold` + `fold_slope` raise the scale
// until scale * fold * fold_slope is a power of two (same contract as quantize_per_tensor).
void quantize_fp8_rotated(aiter_tensor_t& out,
                          aiter_tensor_t& scale,
                          aiter_tensor_t& partial_amax,
                          const aiter_tensor_t& input,
                          const aiter_tensor_t& mean,
                          double fp8_max,
                          const aiter_tensor_t& fold,
                          double fold_slope);

} // namespace torch_itfs
} // namespace aiter
