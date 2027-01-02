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
    token_major: bool = False,
    add_bias: bool = True,
):
    torch.manual_seed(0)
    if isinstance(dtype, str):
        dtype = str_to_torch_dtype[dtype]
    # Scale input range so worst-case accumulation (val^2 * K) stays within bf16 max (~65504)
    hi = min(20, math.isqrt(65504 // max(K, 1)))
    hi = max(hi, 1)
    if token_major:
        if layout != "TN":
            raise ValueError("token-major inputs require layout TN")
        x = torch.randint(-hi, hi, (M, B, K), dtype=dtype, device="cuda").transpose(
            0, 1
        )
    elif layout[0] == "T":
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

    bias = torch.rand([B, 1, N], dtype=dtype, device="cuda") * 10 if add_bias else None

    y = None
    if output:
        if token_major:
            y = torch.empty((M, B, N), dtype=dtype, device=x.device).transpose(0, 1)
        else:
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
):
    return batched_gemm_bf16(x, weight, bias, dtype, YQ=y, backend=backend)


e5m2_type, e4m3_type = get_fp8_dtypes()


@pytest.mark.parametrize("n, k", [(512, 128), (128, 512)])
@pytest.mark.parametrize("m", [256, 257, 1])
def test_batched_gemm_bf16_mla(m, n, k):
    # The gfx1151 MLA configs select TILE_MAJOR. Cover a full tile, a
    # partial tile and single-token decode through the normal lookup.
    test_batched_gemm_bf16("bf16", 16, m, n, k, False, "triton")


@pytest.mark.parametrize("n, k, last_m", [(512, 128, 64), (128, 512, 256)])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_batched_gemm_bf16_mla_token_major(n, k, last_m, delta):
    # Exercise both sides of the gfx1151 interleaved grid boundary.
    x, weight, bias, y = generate_batched_gemm_a16w16_inputs(
        16,
        last_m + delta,
        n,
        k,
        torch.bfloat16,
        output=True,
        token_major=True,
        add_bias=False,
    )
    expected = run_torch(x, weight, bias)
    actual = run_triton(x, weight, bias, y=y, backend="triton")
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=1e-2)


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
def test_batched_gemm_bf16(dtype, b, m, n, k, output, backend):
    if backend == "gluon" and not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")

    torch.cuda.empty_cache()

    x, weight, bias, y = generate_batched_gemm_a16w16_inputs(b, m, n, k, dtype, output)
    dtype = str_to_torch_dtype[dtype]
    a = run_torch(x, weight, bias, dtype)
    b = run_triton(x, weight, bias, dtype, y, backend=backend)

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
def test_batched_gemm_bf16_layout(dtype, b, m, n, k, layout, output, backend):
    if backend == "gluon" and not is_gluon_supported():
        pytest.skip("Gluon not supported on this architecture")

    torch.cuda.empty_cache()

    x, weight, bias, y = generate_batched_gemm_a16w16_inputs(
        b, m, n, k, dtype, output, layout
    )
    dtype = str_to_torch_dtype[dtype]
    a = run_torch(x, weight, bias, dtype)
    b = run_triton(x, weight, bias, dtype, y, backend=backend)

    torch.testing.assert_close(a, b, atol=0.01, rtol=1e-2)


# One whole-cluster M per compute_bound bucket of the gfx1250 configs.
COMPUTE_BOUND_SHAPES = [
    (16, 512, 1024, 4096),
    (16, 1024, 1024, 4096),
    (16, 2048, 1024, 4096),
    (16, 4096, 1024, 4096),
    (16, 16384, 1024, 4096),
    (8, 2048, 1024, 4096),
    (8, 4096, 1024, 4096),
    (8, 8192, 1024, 4096),
    (8, 16384, 1024, 4096),
    (4, 4096, 1024, 4096),
    (4, 8192, 1024, 4096),
    (4, 16384, 1024, 4096),
    (128, 512, 128, 512),
    (128, 1024, 128, 512),
    (128, 1536, 128, 512),
    (128, 8192, 128, 512),
    (128, 1024, 512, 128),
    (128, 2048, 512, 128),
    (128, 4096, 512, 128),
]


def skip_unless_compute_bound(b, m, n, k):
    if not is_gluon_supported():
        pytest.skip("requires gfx1250 Gluon")
    config, _ = get_gemm_config("BATCHED_GEMM-A16W16", m, n, k, B=b, backend="gluon")
    if config["kernel_type"] != "compute_bound":
        pytest.skip(
            "the configs of this device do not route the shape to compute_bound"
        )
    return config


def test_batched_gemm_bf16_compute_bound_explicit_config():
    b, m, n, k = 128, 512, 128, 512
    config = skip_unless_compute_bound(b, m, n, k)
    original = config.copy()
    x, weight, _, _ = generate_batched_gemm_a16w16_inputs(
        b, m, n, k, torch.bfloat16, output=False, add_bias=False
    )
    expected = run_torch(x, weight)
    for _ in range(2):
        result = batched_gemm_bf16(x, weight, config=config, backend="gluon")
        assert config == original
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("b, m, n, k", COMPUTE_BOUND_SHAPES)
@pytest.mark.parametrize("token_major", [False, True])
@pytest.mark.parametrize("output", [True, False])
def test_batched_gemm_bf16_compute_bound(b, m, n, k, token_major, output):
    skip_unless_compute_bound(b, m, n, k)
    x, weight, _, y = generate_batched_gemm_a16w16_inputs(
        b, m, n, k, torch.bfloat16, output, token_major=token_major, add_bias=False
    )
    expected = run_torch(x, weight)
    result = batched_gemm_bf16(x, weight, YQ=y)
    if output:
        assert result is y
    # Integer inputs give exact fp32 sums.
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "case",
    [
        "bias",
        "partial_m",
        "small_m",
        "transposed_x",
        "fp16",
        "strided_y",
        "no_tdm_store",
    ],
)
def test_batched_gemm_bf16_compute_bound_fallback(case, monkeypatch):
    """On a compute_bound route, calls that use bandwidth_bound or direct stores are correct."""
    b, m, n, k = 16, 512, 1024, 4096
    config = skip_unless_compute_bound(b, m, n, k)
    if case == "partial_m":
        b, m = 128, 2048 - 64
        n, k = 512, 128
        skip_unless_compute_bound(b, m, n, k)
    if case == "small_m":
        m = config["CTAS_M"] * config["BLOCK_SIZE_M"] - 64
        skip_unless_compute_bound(b, m, n, k)
    if case == "no_tdm_store":
        monkeypatch.setenv("AITER_BATCHED_BF16_TDM_STORE", "0")
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    x, weight, bias, y = generate_batched_gemm_a16w16_inputs(
        b,
        m,
        n,
        k,
        dtype,
        output=True,
        layout="NN" if case == "transposed_x" else "TN",
        add_bias=case == "bias",
    )
    if case == "strided_y":
        # A row stride of N + 1 elements is not 16-byte aligned for TDM stores.
        y = torch.empty((b, m, n + 1), dtype=dtype, device="cuda")[:, :, :n]
    expected = run_torch(x, weight, bias, dtype)
    result = batched_gemm_bf16(x, weight, bias, dtype, YQ=y)
    torch.testing.assert_close(result, expected, atol=0.01, rtol=1e-2)
