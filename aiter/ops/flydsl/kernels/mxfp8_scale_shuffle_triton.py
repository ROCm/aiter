# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton scale shuffle of the 4-wave mxfp8 GEMM (``gemm_a8w8_mxfp8_4wave``); a separate module so that
Triton is imported only when a scale is really shuffled."""

import triton
import triton.language as tl


@triton.jit
def _shuffle_scale_rm_kernel(
    src_ptr, dst_ptr, rows, row_stride, batch_stride, kc, k1, groups, KB: tl.constexpr
):
    """``shuffle_scale_a16w4``'s order (one expert, not gate/up) for every batch of a
    row-major e8m0 scale [rows, batch, kc]: per 32-row group and 8-column (256-K) block,
    dst[groups, k1, 4 (k lane), 16 (n lane), 2 (k pack), 2 (n pack)] =
    src[groups, 2 (n pack), 16 (n lane), k1, 2 (k pack), 4 (k lane)], the batches' results
    stacked [batch, groups, k1, 256]. ``row_stride`` = batch * kc bytes, batch b's columns
    start at b * ``batch_stride``; rows >= ``rows`` read as 127 (2^0), the padding of the
    last 32-row group. A program loads a 32-row x 8 KB-column tile in source order
    (coalesced rows), permutes it in registers and stores KB contiguous 256-byte blocks.
    """
    g = tl.program_id(0)
    kc0 = tl.program_id(1) * KB
    b = tl.program_id(2)
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 8 * KB)[None, :]
    row = g * 32 + r
    col = kc0 * 8 + c
    v = tl.load(
        src_ptr + row.to(tl.int64) * row_stride + b * batch_stride + col,
        mask=(row < rows) & (col < kc),
        other=127,
    )
    # v[n_p * 16 + n_l, kkl * 8 + k_p * 4 + k_l] -> [kkl, k_l, n_l, k_p, n_p]
    v = tl.reshape(v, (2, 16, KB, 2, 4))
    v = tl.permute(v, (2, 4, 1, 3, 0))
    v = tl.reshape(v, (KB * 256,))
    o = tl.arange(0, KB * 256)
    kk = kc0 + o // 256
    out = ((b * groups + g).to(tl.int64) * k1 + kk) * 256 + o % 256
    tl.store(dst_ptr + out, v, mask=kk < k1)
