# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import triton

from aiter.ops.triton.gemm.batched.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (
    batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import get_fp8_dtypes, str_to_torch_dtype
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes

e5m2_type, e4m3_type = get_fp8_dtypes()


def generate_batched_gemm_a16w8_inputs(
    B: int,
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype | str,
    has_bias: bool,
    output: bool,
    layout: str = "TN",
    transpose_bm: bool = False,
):
    """
    Returns:
        - x: shape (B, M, K)
        - weight: shape (B, N, K)
        - x_scale: shape (B, M, 1)
        - w_scale: shape (B, 1, N)
    """
    torch.manual_seed(0)
    if isinstance(dtype, str):
        dtype = str_to_torch_dtype[dtype]
    if layout[0] == "T":
        x = (torch.rand((B, M, K), dtype=torch.float16, device="cuda") / 10).to(
            torch.bfloat16
        )
    else:
        x = (
            (torch.rand((B, K, M), dtype=torch.float16, device="cuda") / 10)
            .to(torch.bfloat16)
            .permute(0, 2, 1)
        )

    if layout[1] == "N":
        weight = (torch.rand((B, N, K), dtype=torch.float16, device="cuda") / 10).to(
            e4m3_type
        )
    else:
        weight = (
            (torch.rand((B, N, K), dtype=torch.float16, device="cuda") / 10)
            .to(e4m3_type)
            .permute(0, 2, 1)
        )

    w_scale = torch.rand([1], dtype=torch.float32, device="cuda")[0]
    if has_bias:
        bias = torch.rand([B, 1, N], dtype=dtype, device="cuda") * 10
    else:
        bias = None

    y = None
    if output:
        if transpose_bm:
            y = torch.empty((M, B, N), dtype=dtype, device=x.device)
        else:
            y = torch.empty((B, M, N), dtype=dtype, device=x.device)

    return x, weight, w_scale, bias, y


def run_torch(x, weight, w_scale, bias=None, dtype=torch.bfloat16, transpose_bm=True):
    B = x.size(0)
    M = x.size(1)
    N = weight.size(1)
    out = torch.empty(B, M, N, dtype=torch.bfloat16, device="cuda")
    w_bf16 = weight.to(torch.bfloat16) * w_scale.to(torch.bfloat16)
    out = torch.bmm(x, w_bf16.transpose(1, 2))
    if bias is not None:
        out = out + bias
    if transpose_bm:
        out = out.transpose(0, 1)
    return out.to(dtype)


def run_triton(
    x,
    weight,
    w_scale,
    group_size=128,
    bias=None,
    dtype=torch.bfloat16,
    y=None,
    transpose_bm=False,
    transpose_bm_in=False,
    backend=None,
    y_scale_out=None,
):
    return batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
        x,
        weight,
        w_scale,
        group_size=group_size,
        bias=bias,
        dtype=dtype,
        YQ=y,
        transpose_bm=transpose_bm,
        transpose_bm_in=transpose_bm_in,
        backend=backend,
        y_scale_out=y_scale_out,
    )


def skip_if_gluon_unavailable(backend):
    if backend == "gluon" and arch_info.get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("gluon backend is gfx1250-only")


def skip_if_gluon_unsupported(backend, x, weight, bias):
    if backend != "gluon":
        return
    if bias is not None:
        pytest.skip("gluon backend does not support bias")
    from aiter.ops.triton.gemm.batched.batched_gemm_a16w8 import (
        is_batched_gemm_a16w8_supported,
    )

    if not is_batched_gemm_a16w8_supported(x, weight):
        pytest.skip("gluon backend needs bf16/fp16 X and fp8 WQ, both K-contiguous")


@pytest.mark.parametrize("y_per_token_quant", [False, True])
@pytest.mark.parametrize("backend", [None, "triton", "gluon"])
@pytest.mark.parametrize(
    "dtype, b, m, n, k, group_size, has_bias, output, transpose_bm",
    [
        (dtype, b, *shape, group_size, has_bias, output, transpose_bm)
        for output in [True, False]
        for dtype in ["bf16"]
        for b in [16]
        for shape in get_shapes(k_mult=32, max_size=8192 * 8192 * 8192)
        for group_size in [128]
        for has_bias in [True, False]
        for transpose_bm in [True, False]
    ],
)
def test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
    dtype,
    b,
    m,
    n,
    k,
    group_size,
    has_bias,
    output,
    transpose_bm,
    backend,
    y_per_token_quant,
):
    skip_if_gluon_unavailable(backend)
    if y_per_token_quant and (has_bias or not output or not transpose_bm):
        pytest.skip("y_scale_out needs a pre-allocated YQ, transpose_bm and no bias")
    if y_per_token_quant and backend == "gluon":
        pytest.skip("gluon backend does not support y_scale_out")
    torch.cuda.empty_cache()  # Helps avoid hangs in large tests

    dtype = str_to_torch_dtype[dtype]
    x, weight, w_scale, bias, y = generate_batched_gemm_a16w8_inputs(
        b, m, n, k, dtype, has_bias, output, transpose_bm=transpose_bm
    )
    skip_if_gluon_unsupported(backend, x, weight, bias)
    y_scale = None
    if y_per_token_quant:
        y = torch.empty((m, b, n), dtype=e4m3_type, device=x.device)
        y_scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    a = run_torch(x, weight, w_scale, bias, dtype, transpose_bm)
    b = run_triton(
        x,
        weight,
        w_scale,
        group_size=group_size,
        bias=bias,
        dtype=dtype,
        y=y,
        transpose_bm=transpose_bm,
        backend=backend,
        y_scale_out=y_scale,
    )
    if y_per_token_quant:
        b = b.float() * y_scale[:, :, None]

    triton.testing.assert_close(a, b, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("backend", [None, "triton", "gluon"])
@pytest.mark.parametrize("transpose_bm", [True, False])
@pytest.mark.parametrize("b, m, n, k", [(16, 64, 512, 128), (128, 1536, 128, 512)])
def test_batched_gemm_a8w8_prequant_transpose_bm_in(b, m, n, k, transpose_bm, backend):
    skip_if_gluon_unavailable(backend)
    torch.cuda.empty_cache()
    dtype = torch.bfloat16
    x, weight, w_scale, _, _ = generate_batched_gemm_a16w8_inputs(
        b, m, n, k, dtype, has_bias=False, output=False
    )
    skip_if_gluon_unsupported(backend, x, weight, None)
    a = run_torch(x, weight, w_scale, None, dtype, transpose_bm)
    # (M, B, K) storage handed over as transpose_bm_in=True
    x_mbk = x.transpose(0, 1).contiguous()
    b_out = run_triton(
        x_mbk,
        weight,
        w_scale,
        dtype=dtype,
        transpose_bm=transpose_bm,
        transpose_bm_in=True,
        backend=backend,
    )
    triton.testing.assert_close(a, b_out, atol=0.1, rtol=0.1)


# (m, n, k) of the two MLA absorb multiplies of a 16-head rank with FP8 weights
@pytest.mark.skipif(
    arch_info.get_arch() != "gfx950",
    reason="gfx950 large-M tuned config regression test",
)
@pytest.mark.parametrize("m, n, k", [(1201, 256, 512), (4096, 512, 192)])
def test_batched_gemm_a8w8_prequant_large_m_repeated_calls(m, n, k):
    """The tuned config must match a small-tile reference and stay bitwise repeatable.

    A miscompiled tile returns wrong values only in some calls and only for a few
    rows, so one call with a tolerance does not reliably see it.
    """
    torch.cuda.empty_cache()
    b = 16
    torch.manual_seed(0)
    # Heavy-tailed activations, and weights that fill the FP8 range, as in a
    # checkpoint with one scale per tensor.
    x = torch.randn((m, b, k), device="cuda") * torch.exp(
        1.5 * torch.randn((m, b, k), device="cuda")
    )
    x = (0.1 * x).to(torch.bfloat16)
    weight = torch.randn((b, n, k), device="cuda")
    w_scale = (weight.abs().amax() / torch.finfo(e4m3_type).max).reshape(1)
    weight = (weight / w_scale).to(e4m3_type)

    def run(config=None, out=None):
        return batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant(
            x,
            weight,
            w_scale,
            group_size=128,
            dtype=torch.bfloat16,
            YQ=out,
            transpose_bm=True,
            transpose_bm_in=True,
            config=config,
            backend="triton",
        )

    expected = run(
        {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 128,
            "GROUP_SIZE_M": 1,
            "num_warps": 4,
            "num_stages": 2,
            "waves_per_eu": 2,
            "matrix_instr_nonkdim": 16,
            "cache_modifier": ".cg",
        }
    )
    out = torch.empty((m, b, n), dtype=torch.bfloat16, device="cuda")
    first = run(out=out).clone()
    torch.testing.assert_close(first, expected, atol=1e-2, rtol=1e-2)
    # As few as 1 wrong call in 500 for (1201, 256, 512), hence the many repeats.
    calls = 3000
    wrong = sum(not torch.equal(run(out=out), first) for _ in range(calls))
    assert not wrong, f"{wrong} of {calls} calls differed from the first output"
