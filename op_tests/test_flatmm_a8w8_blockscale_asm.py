# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""flatmm_a8w8_blockscale_ASM on gfx942 (flatmm_uk_gfx9_f16f8_128x256x128_1x4x1_16x16x32):
inputs, weights and block scales of ones, so every output is K whatever the weights'
preshuffled layout. A result register read too early drops the last 32 of a 128-K block's
products from some outputs of every tile."""

import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime

FP8 = torch.float8_e4m3fnuz
M, N, K = 2048, 2048, 7168


def main():
    if get_gfx_runtime() != "gfx942":
        aiter.logger.warning(
            "flatmm_a8w8_blockscale_ASM is a gfx942 kernel, skipping on %s",
            get_gfx_runtime(),
        )
        return
    xq = torch.ones(M, K, device="cuda").to(FP8)
    wq = torch.ones(N, K, device="cuda").to(FP8)
    x_scale = torch.ones(K // 128, M, device="cuda")
    w_scale = torch.ones(K // 128, N // 128, device="cuda")
    for i in range(10):
        y = aiter.flatmm_a8w8_blockscale_ASM(xq, wq, x_scale, w_scale)
        wrong = y.float() != K
        print(
            f"launch {i}: {int(wrong.sum())} of {M * N} outputs differ from {K}"
            + (f", for example {y[wrong][0].item()}" if wrong.any() else "")
        )
        assert not wrong.any(), f"flatmm_a8w8_blockscale_ASM differs from K = {K}"


if __name__ == "__main__":
    main()
