# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import (
    _is_gluon_available,
    batched_gemm_bf16,
)
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config
from aiter.ops.triton.utils.types import get_fp8_dtypes, str_to_torch_dtype
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes


def is_gluon_supported():
    return _is_gluon_available()


def generate_batched_gemm_a16w16_inputs(
    B: int,
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype | str,
    output: bool,
    layout: str = "TN",
):
    torch.manual_seed(0)
    if isinstance(dtype, str):
        dtype = str_to_torch_dtype[dtype]
    # Scale input range so worst-case accumulation (val^2 * K) stays within bf16 max (~65504)
    hi = min(20, math.isqrt(65504 // max(K, 1)))
    hi = max(hi, 1)
    if layout[0] == "T":
        x = torch.randint(-hi, hi, (B, M, K), dtype=dtype, device="cuda")
    else:
        x = torch.randint(-hi, hi, (B, K, M), dtype=dtype, device="cuda").permute(
            0, 2, 1
        )

    if layout[1] == "N":
        weight = torch.randint(-hi, hi, (B, N, K), dtype=dtype, device="cuda")
    else:
        weight = torch.randint(-hi, hi, (B, K, N), dtype=dtype, device="cuda").permute(
            0, 2, 1
        )

    bias = torch.rand([B, 1, N], dtype=dtype, device="cuda") * 10

    y = None
    if output:
        y = torch.empty((B, M, N), dtype=dtype, device=x.device)

    return x, weight, bias, y


def run_torch(x, weight, bias=None, dtype=torch.bfloat16):
    B = x.size(0)
    M = x.size(1)
    N = weight.size(1)
    out = torch.empty(B, M, N, dtype=torch.bfloat16, device="cuda")
    for b in range(B):
        b_out = F.linear(
            x[b, :, :].to(torch.float32), weight[b, :, :].to(torch.float32)
        )
        if bias is not None:
            b_out = b_out.to(bias[b, :, :]) + bias[b, :, :]
        out[b, :, :] = b_out
    return out.to(dtype)


def run_triton(
    x,
    weight,
    bias=None,
    dtype=torch.bfloat16,
    y=None,
    backend=None,
    kernel_type="bandwidth_bound",
):
    return batched_gemm_bf16(
        x, weight, bias, dtype, YQ=y, backend=backend, kernel_type=kernel_type
    )


e5m2_type, e4m3_type = get_fp8_dtypes()


@pytest.mark.parametrize(
    "dtype, b, m, n, k, output",
    [
        (dtype, b, *shape, output)
        for dtype in ["bf16"]
        for b in [4, 8, 16]
        for shape in get_shapes(max_size=16384 * 1024 * 4096)
        for output in [True, False]
    ],
)
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("kernel_type", ["bandwidth_bound", "compute_bound"])
def test_batched_gemm_bf16(dtype, b, m, n, k, output, backend, kernel_type):
    if backend == "triton" and kernel_type != "bandwidth_bound":
        pytest.skip("kernel_type only applies to the gluon backend")
    if backend == "gluon" and kernel_type == "compute_bound":
        pytest.skip("gluon compute_bound has LDS race with batched multi-occupancy")
    if backend == "gluon" and not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")

    torch.cuda.empty_cache()

    x, weight, bias, y = generate_batched_gemm_a16w16_inputs(b, m, n, k, dtype, output)
    dtype = str_to_torch_dtype[dtype]
    a = run_torch(x, weight, bias, dtype)
    b = run_triton(x, weight, bias, dtype, y, backend=backend, kernel_type=kernel_type)

    torch.testing.assert_close(a, b, atol=0.01, rtol=1e-2)


@pytest.mark.parametrize(
    "dtype, b, m, n, k, layout, output",
    [
        (dtype, b, *shape, layout, output)
        for dtype in ["bf16"]
        for b in [4, 8, 16]
        for shape in get_shapes(max_size=16384 * 1024 * 4096)
        for output in [True, False]
        for layout in ["TT", "NN", "NT"]
    ],
)
@pytest.mark.parametrize("backend", ["triton", "gluon"])
@pytest.mark.parametrize("kernel_type", ["bandwidth_bound", "compute_bound"])
def test_batched_gemm_bf16_layout(
    dtype, b, m, n, k, layout, output, backend, kernel_type
):
    if backend == "triton" and kernel_type != "bandwidth_bound":
        pytest.skip("kernel_type only applies to the gluon backend")
    if backend == "gluon" and kernel_type == "compute_bound":
        pytest.skip("gluon compute_bound has LDS race with batched multi-occupancy")
    if backend == "gluon" and not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")

    torch.cuda.empty_cache()

    x, weight, bias, y = generate_batched_gemm_a16w16_inputs(
        b, m, n, k, dtype, output, layout
    )
    dtype = str_to_torch_dtype[dtype]
    a = run_torch(x, weight, bias, dtype)
    b = run_triton(x, weight, bias, dtype, y, backend=backend, kernel_type=kernel_type)

    torch.testing.assert_close(a, b, atol=0.01, rtol=1e-2)


@pytest.mark.parametrize("layout", ["TN", "TT"])
@pytest.mark.parametrize("m", [2561, 4096, 9000])
@pytest.mark.parametrize("n, k", [(512, 128), (128, 512)])
def test_batched_gemm_bf16_tdm_rows(m, n, k, layout):
    """The rows of the tuned table that select the FlyDSL kernel, with X and Y as views of [M, B, *] tensors."""
    if not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")
    config, _ = get_gemm_config("BATCHED_GEMM-A16W16", m, n, k, B=24, backend="gluon")
    assert "TDM_TILE" in config

    x, weight, _, _ = generate_batched_gemm_a16w16_inputs(
        24, m, n, k, "bf16", False, layout
    )
    x = x.transpose(0, 1).contiguous().transpose(0, 1)
    y = torch.full((m, 24, n), torch.nan, dtype=x.dtype, device=x.device)
    y = run_triton(x, weight, y=y.transpose(0, 1), backend="gluon")

    torch.testing.assert_close(run_torch(x, weight), y, atol=0.01, rtol=1e-2)
