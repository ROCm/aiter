# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dense forward MFMA parameters and gfx942 tile selection."""

import torch

# Per-lane BF16 and FP8 MFMA input widths and log2 probability scale.
# E4M3 FNUZ tops out at 240, so scale by 128 instead of 256 on gfx942.
DENSE_MFMA = {
    "gfx942": (4, 8, 7.0),
    "gfx950": (8, 32, 8.0),
}

# Key: (input dtype, Dqk, Dv). Values: (block_n, QK reduction step, PV reduction step).
# Four waves each own 32 queries. Splitting both reductions at D256 lets two
# K and two V fragments fit in the CU's 64 KiB of LDS.
_REGISTER_TILES = {
    (torch.bfloat16, 64, 64): (64, 64, 64),
    (torch.bfloat16, 128, 64): (64, 128, 64),
    (torch.bfloat16, 128, 128): (64, 128, 64),
    (torch.bfloat16, 256, 256): (128, 64, 32),
    (torch.float8_e4m3fnuz, 128, 128): (64, 128, 64),
    (torch.float8_e4m3fnuz, 192, 128): (64, 192, 64),
}

# Dropout replay must use the same tile in forward and backward.
GFX942_SMALL_TILE = (64, 64, 4)
GFX942_REBASE_MIN_K = 1024
GFX942_REBASE_DELTA = 6.0  # log2 units


def gfx942_dense_tiles(q, k, v, dv, right, dropout, plain_bf16, allow_register):
    """Return (block_m, block_n, waves) and optional register pipeline steps."""
    _, sq, _, d = q.shape
    _, sk, hk, value_width = v.shape
    causal = right == 0
    fp8 = q.dtype == torch.float8_e4m3fnuz
    config = _REGISTER_TILES.get((q.dtype, d, value_width))
    # Paired loads assume full tiles and signed i32 offsets within each batch.
    # Short causal D64 grids need the extra workgroups of the 64-row tile.
    if (
        config
        and allow_register
        and sq == sk
        and sq >= 512
        and sq % 128 == 0
        and not (causal and d == 64 and sq < 1024)
        and sk * hk * max(d, value_width) < 2**31
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        bn, k_step, v_step = config
        return (128, bn, 4), (k_step, v_step)

    if (
        sq <= 128
        or min(d, dv) < 32
        or q.dtype == torch.float32
        or dropout
        or (plain_bf16 and d <= 64 and sq <= 2048)
    ):
        return GFX942_SMALL_TILE, None
    if fp8 and d == dv == 256 and min(sq, sk) >= 4096:
        return (256, 32, 8), None
    narrow = (fp8 and (d == 256 or (causal and d >= 128 and sk >= 1024))) or (
        plain_bf16 and causal and sk >= 2048 and value_width == 64
    )
    return (128, 32 if narrow else 64, 4), None
