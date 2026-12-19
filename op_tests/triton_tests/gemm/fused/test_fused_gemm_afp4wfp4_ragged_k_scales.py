# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Ragged-K e8m0 scale reads of fused_gemm_afp4wfp4_mul_add and _split_cat.

With K not a multiple of BLOCK_SIZE_K, the last K block must not read the scale
bytes past K // 32: 0xFF there is the e8m0 NaN. K = 2112 = 33 * 64 leaves a
partial last block for every power-of-two BLOCK_SIZE_K from 128 up.
"""

import pytest
import torch

from aiter.ops.triton.gemm.fused.fused_gemm_afp4wfp4_mul_add import (
    fused_gemm_afp4wfp4_mul_add,
)
from aiter.ops.triton.utils._triton import arch_info
from op_tests.triton_tests.fusions.test_fused_mul_add import (
    generate_fused_mul_add_inputs,
)
from op_tests.triton_tests.fusions.test_fused_mul_add import (
    run_torch as run_torch_fused_mul_add,
)
from op_tests.triton_tests.gemm.basic.test_gemm_afp4wfp4 import (
    generate_gemm_afp4wfp4_inputs,
)
from op_tests.triton_tests.gemm.basic.test_gemm_afp4wfp4 import (
    run_torch as run_torch_gemm_afp4wfp4,
)
from op_tests.triton_tests.gemm.fused.test_fused_gemm_afp4wfp4_split_cat import (
    generate_fused_gemm_afp4wfp4_split_cat_inputs,
)
from op_tests.triton_tests.gemm.fused.test_fused_gemm_afp4wfp4_split_cat import (
    run_torch as run_torch_split_cat,
)
from op_tests.triton_tests.gemm.fused.test_fused_gemm_afp4wfp4_split_cat import (
    run_triton as run_triton_split_cat,
)

K_RAGGED = 2112


def _scales_with_tail(scales: torch.Tensor, tail: int) -> torch.Tensor:
    """The same [rows, K // 32] scales, followed in memory by another K // 32
    groups of `tail` bytes, so a read past K // 32 sees a known value. The
    wrappers keep BLOCK_SIZE_K below twice the unpacked K, so the last block
    reads fewer than K // 32 groups past the end."""
    rows, groups = scales.shape
    buf = torch.full((2 * groups, rows), tail, dtype=torch.uint8, device="cuda")
    buf[:groups, :] = scales.T
    return buf[:groups, :].T


@pytest.mark.parametrize("scale_tail", ["x", "w"])
def test_fused_gemm_afp4wfp4_mul_add_ragged_k_scales(scale_tail: str):
    if not (arch_info.is_fp4_avail()):
        pytest.skip("MXFP4 not supported on this architecture")

    M, N, K, dtype = 32, 64, K_RAGGED, torch.bfloat16
    x, w, w_triton, x_scales, w_scales, x_scales_triton, w_scales_triton, _, y = (
        generate_gemm_afp4wfp4_inputs(M, N, K, dtype, layout="TN", output=True)
    )
    _, a, b = generate_fused_mul_add_inputs(
        [M, N], (torch.Tensor, False), (torch.Tensor, False), dtype
    )
    torch_out = run_torch_fused_mul_add(
        run_torch_gemm_afp4wfp4(x, w, x_scales, w_scales, torch.float32), a, b
    ).to(dtype)
    if scale_tail == "x":
        x_scales_triton = _scales_with_tail(x_scales_triton, 255)
    else:
        w_scales_triton = _scales_with_tail(w_scales_triton, 255)
    triton_out = fused_gemm_afp4wfp4_mul_add(
        x, w_triton, x_scales_triton, w_scales_triton, a, b, dtype, y, fuse_type=0
    )

    torch.testing.assert_close(torch_out, triton_out, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("scale_tail", ["x", "w"])
def test_fused_gemm_afp4wfp4_split_cat_ragged_k_scales(scale_tail: str):
    if not (arch_info.is_fp4_avail()):
        pytest.skip("MXFP4 not supported on this architecture")

    M, D, S1, S2, S3, K, dtype = 32, 8, 16, 16, 64, K_RAGGED, torch.bfloat16
    N = D * (S1 + S2)
    x, w, _, y, x_scale, w_scale, _, _ = generate_fused_gemm_afp4wfp4_split_cat_inputs(
        M, N, K, S3, dtype=dtype, layout="TN"
    )
    c1_torch, c2_torch = run_torch_split_cat(
        x, w, y, x_scale, w_scale, S1, S2, D, dtype
    )
    if scale_tail == "x":
        x_scale = _scales_with_tail(x_scale, 255)
    else:
        w_scale = _scales_with_tail(w_scale, 255)
    c1_triton, c2_triton = run_triton_split_cat(
        x, w, y, x_scale, w_scale, S1, S2, D, dtype
    )

    torch.testing.assert_close(c1_torch, c1_triton, atol=0.01, rtol=1e-2)
    torch.testing.assert_close(c2_torch, c2_triton, atol=0.01, rtol=1e-2)
