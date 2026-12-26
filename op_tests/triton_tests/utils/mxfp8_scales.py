# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Scale layouts of the gfx1250 Gluon MXFP8 GEMM, for its test and benchmark."""

from aiter.ops.triton.utils.shuffle import (
    expand_block_scales,
    shuffle_scale_gemm_gfx1250,
)


def shuffle_scales_for_gluon(x_scales, w_scales, M, N, K, scale_mode):
    """The (x_scales, w_scales) that a gfx1250 Gluon config with scale_mode takes.

    "block" takes the scales as they are. A shuffled mode takes one scale per 32 K:
    x_scales (M, K // 32), shuffled only for M >= 32, and the 128x128 w_scales
    expanded to (N, K // 32), then shuffled.
    """
    if scale_mode == "block":
        return x_scales, w_scales
    w_expanded = expand_block_scales(w_scales, N, K, 128, 128)
    if M >= 32:
        x_scales = shuffle_scale_gemm_gfx1250(x_scales, scale_mode)
    return x_scales, shuffle_scale_gemm_gfx1250(w_expanded, scale_mode)
