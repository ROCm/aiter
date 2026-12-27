# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Regression test for #8984: gemm_a8w4_mxfp8 must treat M=0 as a no-op,
# answered before the tuned-config lookup and the ASM kernel launch, not
# after. The function's own arch gate (require_gfx1250_asm) is a no-op on
# non-gfx1250 hardware, so this needs no real gfx1250 device to exercise the
# M=0 path with placeholder tensors.

import torch

from aiter.ops.gemm_op_a8w4 import gemm_a8w4_mxfp8


def test_a8w4_mxfp8_returns_empty_result_for_m_zero():
    N, K = 256, 128
    A = torch.empty(0, K, dtype=torch.float8_e4m3fn)
    B = torch.empty(N, K // 2, dtype=torch.uint8)
    scale_a = torch.empty(0, K // 32, dtype=torch.uint8)
    scale_b = torch.empty(N, K // 32, dtype=torch.uint8)

    out = gemm_a8w4_mxfp8(A, B, scale_a, scale_b)

    assert out.shape == (0, N)
    assert out.dtype == torch.bfloat16
