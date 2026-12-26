# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os

import pytest
import torch
import torch.nn.functional as F
import triton

from aiter.ops.triton.gemm.fused.fused_gemm_afp4wfp4_a16w16 import (
    fused_gemm_afp4wfp4_a16w16,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.config_utils import resolve_config_dir
from op_tests.triton_tests.gemm.basic.test_gemm_a16w16 import (
    generate_gemm_a16w16_inputs,
)
from op_tests.triton_tests.gemm.basic.test_gemm_afp4wfp4 import (
    generate_gemm_afp4wfp4_inputs,
)
from op_tests.triton_tests.gemm.basic.test_gemm_afp4wfp4 import (
    run_torch as run_torch_fp4,
)
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes


def run_torch(
    x_fp4,
    w_fp4,
    x_fp4_scale,
    w_fp4_scale,
    x_bf16,
    w_bf16,
    bias_fp4,
    bias_bf16,
    dtype=torch.bfloat16,
):
    y_fp4 = run_torch_fp4(x_fp4, w_fp4, x_fp4_scale, w_fp4_scale, dtype)
    if bias_fp4 is not None:
        y_fp4 += bias_fp4
    y_bf16 = F.linear(x_bf16, w_bf16, bias=bias_bf16)
    return y_fp4.to(dtype), y_bf16.to(dtype)


def run_triton(
    x_fp4,
    w_fp4,
    x_fp4_scale,
    w_fp4_scale,
    x_bf16,
    w_bf16,
    bias_fp4,
    bias_bf16,
    dtype=torch.bfloat16,
    y_fp4=None,
    y_bf16=None,
    skip_reduce=False,
    is_fp4_preshuffled=True,
):
    return fused_gemm_afp4wfp4_a16w16(
        x_fp4,
        w_fp4,
        x_fp4_scale,
        w_fp4_scale,
        x_bf16,
        w_bf16,
        is_fp4_preshuffled=is_fp4_preshuffled,
        bias_fp4=bias_fp4,
        bias_bf16=bias_bf16,
        dtype=dtype,
        y_fp4=y_fp4,
        y_bf16=y_bf16,
        skip_reduce=skip_reduce,
    )


@pytest.mark.parametrize("M, N1, N2, K", get_shapes(k_mult=256, n2=[256, 512]))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("output", [True, False])
@pytest.mark.parametrize("skip_reduce", [True, False])
@pytest.mark.parametrize("fp4_shuffle", [True, False])
def test_gemm(dtype, M, N1, N2, K, output, skip_reduce, fp4_shuffle):

    if not arch_info.is_any_fp4_avail():
        pytest.skip("MXFP4 not supported on this architecture")

    config_name = (
        "FUSED-GEMM-AFP4WFP4_PRESHUFFLED-A16W16"
        if fp4_shuffle
        else "FUSED-GEMM-AFP4WFP4-A16W16"
    )
    # Software-emulated FP4 archs run this family only where it has a config.
    if arch_info.is_sw_emulated_fp4_avail() and not os.path.exists(
        os.path.join(resolve_config_dir("gemm", config_name), "DEFAULT.json")
    ):
        pytest.skip(f"No {config_name} config for {arch_info.get_arch()}.")

    if fp4_shuffle and N1 % 16 != 0:
        pytest.skip("Shuffled weight needs N1 % 16 == 0")
    # A software-emulated FP4 arch gets here only with its own table, and that
    # table gives M < 32 a BLOCK_SIZE_M of 16.
    if fp4_shuffle and 16 < M < 32 and not arch_info.is_sw_emulated_fp4_avail():
        pytest.skip(
            "Shuffled path needs BLOCK_SIZE_M <= 16 for M < 32, which the config does not give"
        )
    torch.manual_seed(0)

    (
        x_fp4,
        w_fp4,
        w_fp4_triton,
        x_fp4_scale,
        w_fp4_scale,
        x_fp4_scale_triton,
        w_fp4_scale_triton,
        _out_dtype,
        y_fp4,
    ) = generate_gemm_afp4wfp4_inputs(
        M,
        N1,
        K,
        dtype,
        layout="TN",
        output=output,
        shuffle_scales_fg=fp4_shuffle,
        shuffle_weight_fg=fp4_shuffle,
    )

    x_bf16, w_bf16, bias_bf16, _, y_bf16 = generate_gemm_a16w16_inputs(
        M, N2, K, dtype, output=output, bias=True
    )
    bias_bf16 = torch.randn((N2,), dtype=bias_bf16.dtype, device=bias_bf16.device)
    bias_fp4 = torch.randn((N1,), dtype=bias_bf16.dtype, device=bias_bf16.device)
    y_torch_fp4, y_torch_bf16 = run_torch(
        x_fp4,
        w_fp4,
        x_fp4_scale,
        w_fp4_scale,
        x_bf16,
        w_bf16,
        bias_fp4,
        bias_bf16,
        dtype,
    )
    y_triton_fp4, y_triton_bf16 = run_triton(
        x_fp4,
        w_fp4_triton,
        x_fp4_scale_triton,
        w_fp4_scale_triton,
        x_bf16,
        w_bf16,
        bias_fp4,
        bias_bf16,
        dtype,
        y_fp4,
        y_bf16,
        skip_reduce=skip_reduce,
        is_fp4_preshuffled=fp4_shuffle,
    )

    if y_triton_fp4.dim() == 3:
        y_triton_fp4 = y_triton_fp4.sum(axis=0).to(dtype=dtype)
        y_triton_bf16 = y_triton_bf16.sum(axis=0).to(dtype=dtype)

    triton.testing.assert_close(y_torch_bf16, y_triton_bf16, atol=0.1, rtol=1e-1)
    triton.testing.assert_close(y_torch_fp4, y_triton_fp4, atol=0.1, rtol=1e-1)
