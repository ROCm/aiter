# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

import aiter
from aiter.ops.triton.normalization.rmsnorm import (
    _should_use_large_m_small_n,
    rms_norm,
    rmsnorm2d_fwd_with_add,
    rmsnorm2d_fwd_with_add_dynamicquant,
    rmsnorm2d_fwd_with_add_smoothquant,
    rmsnorm2d_fwd_with_dynamicquant,
    rmsnorm2d_fwd_with_smoothquant,
)
from aiter.ops.triton.utils.types import str_to_torch_dtype


def generate_rmsnorm_inputs(M, N, dtype):
    x = torch.randn((M, N), dtype=dtype, device="cuda")
    weight = torch.randn(N, dtype=dtype, device="cuda")

    return x, weight


def torch_rmsnorm(x, g, out_dtype=torch.float16, epsilon=1e-6):
    _M, N = x.shape
    # cast to float32 as the triton kernel
    x_f32 = x.float()
    g_f32 = g.float()
    rms = torch.sqrt(torch.sum(x_f32 * x_f32, dim=-1) * 1 / N)
    rsigma = 1.0 / rms
    rms_norm_f32 = x_f32 * rsigma.unsqueeze(1) * g_f32
    rms_norm = rms_norm_f32.to(out_dtype)
    return rms_norm


def run_torch(input, weight, eps, residual=None, x_scale=None, y_scale_dtype=None):
    if residual is None:
        residual_out = None
        output = torch_rmsnorm(input, weight, input.dtype, eps)
    else:
        residual_out = input + residual
        output = torch_rmsnorm(residual_out, weight, residual_out.dtype, eps)
    if y_scale_dtype is None:
        y_scale = None
        output_q = output
    else:
        output_q, y_scale = aiter.pertoken_quant(output, x_scale=x_scale)
    return output_q, residual_out, y_scale, output


def run_triton(input, weight, eps, residual=None, x_scale=None, y_scale_dtype=None):
    # out_before_quant = None
    if y_scale_dtype is None:
        y_scale = None
        if residual is None:
            residual_out = None
            output = rms_norm(input, weight, eps)
        else:
            residual_out = torch.empty_like(input)
            output = torch.empty_like(input)
            output = rmsnorm2d_fwd_with_add(
                output, input, residual, residual_out, weight, eps
            )
    elif x_scale is None:
        y_scale = torch.empty(input.shape[0], 1, dtype=y_scale_dtype, device="cuda")
        output = torch.empty(input.shape, dtype=torch.int8, device="cuda")
        if residual is None:
            residual_out = None
            rmsnorm2d_fwd_with_dynamicquant(output, input, y_scale, weight, eps)
        elif residual is not None:
            residual_out = torch.empty_like(input)
            rmsnorm2d_fwd_with_add_dynamicquant(
                output, input, residual, residual_out, y_scale, weight, eps
            )
    else:
        y_scale = torch.empty(input.shape[0], 1, dtype=y_scale_dtype, device="cuda")
        output = torch.empty(input.shape, dtype=torch.int8, device="cuda")
        if residual is None:
            residual_out = None
            rmsnorm2d_fwd_with_smoothquant(output, input, x_scale, y_scale, weight, eps)
        else:
            residual_out = torch.empty_like(input)
            # out_before_quant = torch.empty_like(input)
            rmsnorm2d_fwd_with_add_smoothquant(
                output,
                input,
                residual,
                residual_out,
                x_scale,
                y_scale,
                weight,
                eps,
                # out_before_quant=out_before_quant,
            )
    return output, residual_out, y_scale  # , out_before_quant


def get_vals():

    vals = [
        (1, 4),
        (2, 10),
        (256, 4096),
        (4096, 8192),
        (1, 31744),
        (8192, 65536),
        (873, 1245),
        (4096, 5120),
        (8192, 8192),
        (2048, 4096),
        (768, 2048),
        (256, 1024),
        (128, 768),
        (64, 512),
        (173, 409),
        (71, 3571),
        (364800, 128),
        (16380, 1536),
        # (29, 17389), // Temporarily disable this test due to abort issues on CI
        # Large-M / small-N shapes that dispatch to _rmsnorm_kernel_large_m_small_n
        # and _rmsnorm_bwd_kernel_large_m_small_n (M > 8192, N <= 1024).
        # Representative of Qwen3 per-head q/k norm (b*s*heads, head_dim).
        (16384, 128),
        (32768, 64),
        (16384, 512),
        (16384, 1024),
        (16385, 513),  # non-power-of-two N and M not divisible by BLOCK_M
    ]

    return vals


@pytest.mark.parametrize("in_dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_rmsnorm(M, N, in_dtype_str):

    in_dtype = str_to_torch_dtype[in_dtype_str]
    out_dtype = in_dtype
    torch.manual_seed(0)

    x, weight = generate_rmsnorm_inputs(M, N, in_dtype)

    dy = torch.randn_like(x)
    x.requires_grad_(True)
    weight.requires_grad_(True)

    # forward pass
    y_torch, *_ = run_torch(x, weight, 1e-5)
    y_triton, *_ = run_triton(x, weight, 1e-5)

    # backward pass (triton)
    y_triton.backward(dy, retain_graph=True)
    dx_triton, dg_triton = [_.grad.clone() for _ in [x, weight]]
    x.grad, weight.grad = None, None

    # backward pass (torch)
    y_torch.backward(dy, retain_graph=True)
    dx_torch, dg_torch = [_.grad.clone() for _ in [x, weight]]

    if out_dtype in (torch.float16, torch.bfloat16):
        atol, rtol = 1e-2, 1e-2
    else:
        if _should_use_large_m_small_n(M, N):
            # Large-M/small-N path uses tiled 2-D grid; looser tolerance matches
            # the per-block rounding accumulated over BLOCK_M rows.
            atol, rtol = 1e-2, 1e-2
        elif N >= 32768:
            # Large-N BLOCKED path: two-pass reduction (kernel partial sums +
            # _rmsnorm_bwd_dg_reduce) reorders fp32 additions vs PyTorch's
            # sequential sum, accumulating ~2e-4 error over N=65536 elements.
            atol, rtol = 5e-4, 5e-4
        else:
            # float32 typically can be tighter
            atol, rtol = 1e-4, 1e-4

    assert (
        y_triton.dtype == out_dtype
    ), f"y_triton has dtype={y_triton.dtype}, expected {out_dtype}"
    assert (
        y_torch.dtype == out_dtype
    ), f"y_torch has dtype={y_torch.dtype}, expected {out_dtype}"

    torch.testing.assert_close(y_triton, y_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx_triton, dx_torch, rtol=rtol, atol=atol)
    torch.testing.assert_close(dg_triton, dg_torch, rtol=rtol, atol=atol)


@pytest.mark.parametrize("in_dtype_str", ["fp16", "bf16"])
@pytest.mark.parametrize(
    "layout",
    [
        "padded_row_stride",  # row pitch > N, 16B aligned
        "unaligned_row_stride",  # row pitch not a multiple of 16B
        "x_offset",  # x base pointer not 16B aligned
        "weight_offset",  # weight base pointer not 16B aligned
    ],
)
def test_rmsnorm_non_default_layouts(layout, in_dtype_str):
    dtype = str_to_torch_dtype[in_dtype_str]
    M, N = 512, 1024
    torch.manual_seed(0)

    if layout == "padded_row_stride":
        x = torch.randn((M, N + 64), dtype=dtype, device="cuda")[:, :N]
    elif layout == "unaligned_row_stride":
        x = torch.randn((M, N + 1), dtype=dtype, device="cuda")[:, :N]
    elif layout == "x_offset":
        x = torch.randn(M * N + 1, dtype=dtype, device="cuda")[1:].view(M, N)
    else:
        x = torch.randn((M, N), dtype=dtype, device="cuda")
    if layout == "weight_offset":
        weight = torch.randn(N + 1, dtype=dtype, device="cuda")[1:]
    else:
        weight = torch.randn(N, dtype=dtype, device="cuda")

    dy = torch.randn((M, N), dtype=dtype, device="cuda")
    x.requires_grad_(True)
    weight.requires_grad_(True)

    y_torch, *_ = run_torch(x, weight, 1e-5)
    y_triton, *_ = run_triton(x, weight, 1e-5)
    y_triton.backward(dy, retain_graph=True)
    dx_triton, dg_triton = x.grad.clone(), weight.grad.clone()
    x.grad, weight.grad = None, None
    y_torch.backward(dy, retain_graph=True)
    dx_torch, dg_torch = x.grad.clone(), weight.grad.clone()

    torch.testing.assert_close(y_triton, y_torch, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dx_triton, dx_torch, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dg_triton, dg_torch, atol=1e-2, rtol=1e-2)


def test_rmsnorm_non_contiguous():
    # A transposed input has a column stride other than 1.
    dtype = torch.float32
    torch.manual_seed(0)
    x = torch.randn(64, 4, dtype=dtype, device="cuda").t()
    weight = torch.randn(x.shape[1], dtype=dtype, device="cuda")
    dy = torch.randn(x.shape, dtype=dtype, device="cuda")
    x.requires_grad_(True)
    weight.requires_grad_(True)

    y_torch, *_ = run_torch(x, weight, 1e-5)
    y_triton, *_ = run_triton(x, weight, 1e-5)
    y_triton.backward(dy, retain_graph=True)
    dx_triton, dg_triton = x.grad.clone(), weight.grad.clone()
    x.grad, weight.grad = None, None
    y_torch.backward(dy, retain_graph=True)
    dx_torch, dg_torch = x.grad.clone(), weight.grad.clone()

    torch.testing.assert_close(y_triton, y_torch, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dx_triton, dx_torch, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dg_triton, dg_torch, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("in_dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_fused_add_rmsnorm(M, N, in_dtype_str):

    in_dtype = str_to_torch_dtype[in_dtype_str]
    out_dtype = in_dtype
    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=in_dtype)
    weight = torch.randn(N, device="cuda", dtype=in_dtype)
    res = torch.randn(M, N, device="cuda", dtype=in_dtype)

    dy = torch.randn_like(x)
    x.requires_grad_(True)
    weight.requires_grad_(True)

    # forward pass
    y_torch, res_torch, *_ = run_torch(x, weight, 1e-5, residual=res)
    y_triton, res_triton, *_ = run_triton(x, weight, 1e-5, residual=res)

    # backward pass (triton)
    y_triton.backward(dy, retain_graph=True)
    dx_triton, dg_triton = [_.grad.clone() for _ in [x, weight]]
    x.grad, weight.grad = None, None

    # backward pass (torch)
    y_torch.backward(dy, retain_graph=True)
    dx_torch, dg_torch = [_.grad.clone() for _ in [x, weight]]

    if out_dtype in (torch.float16, torch.bfloat16):
        atol, rtol = 1e-2, 1e-2
    else:
        if _should_use_large_m_small_n(M, N, backward=True):
            # Large-M/small-N path uses tiled 2-D grid; looser tolerance matches
            # the per-block rounding accumulated over BLOCK_M rows.
            atol, rtol = 1e-2, 1e-2
        elif N >= 32768:
            # Large-N BLOCKED path: two-pass reduction (kernel partial sums +
            # _rmsnorm_bwd_dg_reduce) reorders fp32 additions vs PyTorch's
            # sequential sum, accumulating ~2e-4 error over N=65536 elements.
            atol, rtol = 5e-4, 5e-4
        else:
            # float32 typically can be tighter
            atol, rtol = 1e-4, 1e-4

    assert (
        y_triton.dtype == out_dtype
    ), f"y_triton has dtype={y_triton.dtype}, expected {out_dtype}"
    assert (
        y_torch.dtype == out_dtype
    ), f"y_torch has dtype={y_torch.dtype}, expected {out_dtype}"

    torch.testing.assert_close(y_triton, y_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(res_triton, res_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx_triton, dx_torch, rtol=rtol, atol=atol)
    torch.testing.assert_close(dg_triton, dg_torch, rtol=rtol, atol=atol)


def _row_strided_inputs(M, N, dtype):
    # input, residual_in and residual_out are column slices of buffers 2N, 3N and 4N
    # wide, so each has its own row stride and a kernel that addresses one tensor
    # with another's stride reads or writes the wrong rows.
    x = torch.randn(M, 2 * N, dtype=dtype, device="cuda")[:, :N]
    res_in = torch.randn(M, 3 * N, dtype=dtype, device="cuda")[:, :N]
    res_out = torch.empty(M, 4 * N, dtype=dtype, device="cuda")[:, :N]
    return x, res_in, res_out


# N = 40000 takes the kernel's blocked path, N = 64 the other one.
@pytest.mark.parametrize("M, N", [(4, 64), (2, 40000)])
def test_fused_add_rmsnorm_row_strides(M, N):
    dtype = torch.float32
    torch.manual_seed(0)
    x, res_in, res_out = _row_strided_inputs(M, N, dtype)
    weight = torch.randn(N, dtype=dtype, device="cuda")
    out = torch.empty(M, N, dtype=dtype, device="cuda")
    rmsnorm2d_fwd_with_add(out, x, res_in, res_out, weight, 1e-5)

    y_torch, res_torch, *_ = run_torch(x, weight, 1e-5, residual=res_in)
    # The fp32 tolerances of test_fused_add_rmsnorm.
    atol = rtol = 5e-4 if N >= 32768 else 1e-4
    torch.testing.assert_close(res_out, res_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(out, y_torch, atol=atol, rtol=rtol)


# Each quantized op once and each path of the shared kernel once: smoothquant on
# the N = 64 path, dynamicquant on the blocked N = 40000 path.
@pytest.mark.parametrize(
    "quant, M, N", [("smoothquant", 4, 64), ("dynamicquant", 2, 40000)]
)
def test_fused_add_rmsnorm_quant_row_strides(quant, M, N):
    # Same as test_fused_add_rmsnorm_row_strides, for the quantized kernel.
    dtype = torch.float32
    torch.manual_seed(0)
    x, res_in, res_out = _row_strided_inputs(M, N, dtype)
    weight = torch.randn(N, dtype=dtype, device="cuda")
    out = torch.empty(M, N, dtype=torch.int8, device="cuda")
    y_scale = torch.empty(M, 1, dtype=torch.float32, device="cuda")
    x_scale = None
    if quant == "smoothquant":
        x_scale = torch.randn(N, dtype=torch.float32, device="cuda")
        rmsnorm2d_fwd_with_add_smoothquant(
            out, x, res_in, res_out, x_scale, y_scale, weight, 1e-5
        )
    else:
        rmsnorm2d_fwd_with_add_dynamicquant(
            out, x, res_in, res_out, y_scale, weight, 1e-5
        )

    y_torch, res_torch, y_scale_torch, *_ = run_torch(
        x, weight, 1e-5, residual=res_in, x_scale=x_scale, y_scale_dtype=torch.float32
    )
    torch.testing.assert_close(res_out, res_torch, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(y_scale, y_scale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("in_dtype_str", ["fp16", "bf16"])
def test_fused_add_rmsnorm_gemma_norm(in_dtype_str):
    in_dtype = str_to_torch_dtype[in_dtype_str]
    torch.manual_seed(0)

    M, N = 4, 1024
    x = torch.randn(M, N, device="cuda", dtype=in_dtype)
    weight = torch.randn(N, device="cuda", dtype=in_dtype)
    res = torch.randn(M, N, device="cuda", dtype=in_dtype)
    residual_out = torch.empty_like(x)
    output = torch.empty_like(x)

    aiter.rmsnorm2d_fwd_with_add(
        output, x, res, residual_out, weight, 1e-5, gemma_norm=True
    )

    ref_residual = x + res
    ref_output = torch_rmsnorm(ref_residual, weight + 1, in_dtype, 1e-5)

    torch.testing.assert_close(residual_out, ref_residual, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(output, ref_output, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("in_dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_rmsnorm_smoothquant(M, N, in_dtype_str, scale_dtype_str):

    in_dtype = str_to_torch_dtype[in_dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]

    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=in_dtype)
    weight = torch.randn(N, device="cuda", dtype=in_dtype)
    x_scale = torch.randn(N, device="cuda", dtype=scale_dtype)

    y_torch, _, yscale_torch, *_ = run_torch(
        x, weight, 1e-5, x_scale=x_scale, y_scale_dtype=scale_dtype
    )
    y_triton, _, yscale_triton, *_ = run_triton(
        x, weight, 1e-5, x_scale=x_scale, y_scale_dtype=scale_dtype
    )

    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(yscale_triton, yscale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("in_dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_rmsnorm_dynamicquant(M, N, in_dtype_str, scale_dtype_str):

    in_dtype = str_to_torch_dtype[in_dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]

    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=in_dtype)
    weight = torch.randn(N, device="cuda", dtype=in_dtype)

    y_torch, _, yscale_torch, *_ = run_torch(x, weight, 1e-5, y_scale_dtype=scale_dtype)
    y_triton, _, yscale_triton, *_ = run_triton(
        x, weight, 1e-5, y_scale_dtype=scale_dtype
    )

    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(yscale_triton, yscale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("in_dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_rmsnorm_fused_add_smoothquant(M, N, in_dtype_str, scale_dtype_str):

    in_dtype = str_to_torch_dtype[in_dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]

    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=in_dtype)
    weight = torch.randn(N, device="cuda", dtype=in_dtype)
    res = torch.randn(M, N, device="cuda", dtype=in_dtype)
    x_scale = torch.randn(N, device="cuda", dtype=scale_dtype)

    y_torch, res_torch, yscale_torch, *_ = run_torch(
        x, weight, 1e-5, residual=res, x_scale=x_scale, y_scale_dtype=scale_dtype
    )
    y_triton, res_triton, yscale_triton, *_ = run_triton(
        x, weight, 1e-5, residual=res, x_scale=x_scale, y_scale_dtype=scale_dtype
    )

    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(res_triton, res_torch, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(yscale_triton, yscale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("in_dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_rmsnorm_fused_add_dynamicquant(M, N, in_dtype_str, scale_dtype_str):

    in_dtype = str_to_torch_dtype[in_dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]

    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=in_dtype)
    weight = torch.randn(N, device="cuda", dtype=in_dtype)
    res = torch.randn(M, N, device="cuda", dtype=in_dtype)

    y_torch, res_torch, yscale_torch, *_ = run_torch(
        x, weight, 1e-5, residual=res, y_scale_dtype=scale_dtype
    )
    y_triton, res_triton, yscale_triton, *_ = run_triton(
        x, weight, 1e-5, residual=res, y_scale_dtype=scale_dtype
    )

    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(res_triton, res_torch, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(yscale_triton, yscale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("B", [1, 4, 8])
@pytest.mark.parametrize("T", [128, 512, 2048])
@pytest.mark.parametrize("D", [64, 4096])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_dynamic_per_token_fp8_quant(
    B: int, T: int, D: int, dtype: torch.dtype
) -> None:
    B_T = B * T
    # Use integers to ensure consistent results across layouts,
    # avoiding discrepancies in floating-point reductions with varying data layouts
    x = torch.floor(
        torch.empty((B_T, D), device="cuda", dtype=torch.float32).uniform_(-3, 3)
    ).to(dtype)
    w = torch.floor(
        torch.empty((D,), device="cuda", dtype=torch.float32).uniform_(-3, 3)
    ).to(dtype)

    EPS = 1e-6
    quant_dtype = torch.float8_e4m3fnuz

    xq_fused_triton = torch.empty(x.shape, dtype=quant_dtype, device="cuda")
    x_scale_fused = torch.empty(x.shape[0], 1, dtype=torch.float32, device="cuda")

    x_normed = rmsnorm2d_fwd_with_dynamicquant(
        xq_fused_triton, x, x_scale_fused, w, EPS, dump_rms_norm=True
    )

    ref_x_normed = torch_rmsnorm(x, w, dtype, EPS)
    ref_xq, ref_x_scale = aiter.pertoken_quant(ref_x_normed, quant_dtype=quant_dtype)

    xq_dequant = xq_fused_triton.to(torch.float32) * x_scale_fused
    xq_dequant = xq_dequant.to(dtype)
    ref_xq_dequant = ref_xq.to(torch.float32) * ref_x_scale
    ref_xq_dequant = xq_dequant.to(dtype)

    if dtype == torch.float32:
        atol = 1e-5
        rtol = 1e-5
    else:
        atol = 1e-2
        rtol = 1e-2

    torch.testing.assert_close(xq_dequant, ref_xq_dequant, atol=atol, rtol=rtol)
    torch.testing.assert_close(x_normed, ref_x_normed, atol=atol, rtol=rtol)


def _quant_call(variant, x, residual, x_scale, y_scale, weight, eps=1e-5):
    output = torch.empty(x.shape, dtype=torch.int8, device="cuda")
    residual_out = torch.empty_like(x)
    if variant == "smoothquant":
        rmsnorm2d_fwd_with_smoothquant(output, x, x_scale, y_scale, weight, eps)
    elif variant == "dynamicquant":
        rmsnorm2d_fwd_with_dynamicquant(output, x, y_scale, weight, eps)
    elif variant == "add_smoothquant":
        rmsnorm2d_fwd_with_add_smoothquant(
            output, x, residual, residual_out, x_scale, y_scale, weight, eps
        )
    else:
        rmsnorm2d_fwd_with_add_dynamicquant(
            output, x, residual, residual_out, y_scale, weight, eps
        )
    return output


_QUANT_VARIANTS = ["smoothquant", "dynamicquant", "add_smoothquant", "add_dynamicquant"]
_SMOOTH_VARIANTS = ["smoothquant", "add_smoothquant"]
# 256 uses a single block per row. 40000 is wider than the largest block (64 KiB
# per row) for bf16, so it takes the blocked path.
_QUANT_SHAPES = [(4, 256), (3, 40000)]
_SENTINEL = 1e4


def _quant_inputs(M, N):
    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(N, dtype=torch.bfloat16, device="cuda")
    return x, residual, weight


def _quant_torch(variant, x, residual, x_scale, weight, eps=1e-5):
    """PyTorch reference: quantized output and the (M,) row scale."""
    out, _, y_scale, _ = run_torch(
        x,
        weight,
        eps,
        residual=residual if variant.startswith("add_") else None,
        x_scale=x_scale if variant.endswith("smoothquant") else None,
        y_scale_dtype=torch.float32,
    )
    return out, y_scale.reshape(-1)


@pytest.mark.parametrize("M, N", _QUANT_SHAPES)
@pytest.mark.parametrize("variant", _SMOOTH_VARIANTS)
@pytest.mark.parametrize("layout", ["strided_view", "scalar", "row_vector"])
def test_rmsnorm_smoothquant_x_scale_layouts(M, N, variant, layout):
    x, residual, weight = _quant_inputs(M, N)
    # The values next to a strided or scalar scale are large, so a kernel that
    # reads them gives a yscale that is off by orders of magnitude.
    buf = torch.full((N, 2), _SENTINEL, dtype=torch.float32, device="cuda")
    buf[:, 0] = torch.rand(N, dtype=torch.float32, device="cuda") + 0.5
    if layout == "strided_view":
        x_scale = buf[:, 0]
        x_scale_dense = x_scale.contiguous()
    elif layout == "scalar":
        flat = torch.full((N * 2,), _SENTINEL, dtype=torch.float32, device="cuda")
        flat[0] = 0.75
        x_scale = flat[:1]
        x_scale_dense = torch.full((N,), 0.75, dtype=torch.float32, device="cuda")
    else:
        x_scale_dense = buf[:, 0].contiguous()
        x_scale = x_scale_dense.reshape(1, N)

    y_scale = torch.empty(M, dtype=torch.float32, device="cuda")
    out = _quant_call(variant, x, residual, x_scale, y_scale, weight)
    out_torch, y_scale_torch = _quant_torch(
        variant, x, residual, x_scale_dense, weight=weight
    )

    torch.testing.assert_close(out, out_torch, atol=1, rtol=0)
    torch.testing.assert_close(y_scale, y_scale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("M, N", _QUANT_SHAPES)
@pytest.mark.parametrize("variant", _QUANT_VARIANTS)
@pytest.mark.parametrize("layout", ["flat", "column", "strided_view"])
def test_rmsnorm_quant_y_scale_layouts(M, N, variant, layout):
    x, residual, weight = _quant_inputs(M, N)
    x_scale = torch.rand(N, dtype=torch.float32, device="cuda") + 0.5

    # A (M, 2) buffer whose second column must not be touched.
    buf = torch.zeros((M, 2), dtype=torch.float32, device="cuda")
    if layout == "flat":
        y_scale = torch.empty(M, dtype=torch.float32, device="cuda")
    elif layout == "column":
        y_scale = torch.empty((M, 1), dtype=torch.float32, device="cuda")
    else:
        y_scale = buf[:, 0]
    out = _quant_call(variant, x, residual, x_scale, y_scale, weight)
    out_torch, y_scale_torch = _quant_torch(
        variant, x, residual, x_scale, weight=weight
    )

    torch.testing.assert_close(out, out_torch, atol=1, rtol=0)
    torch.testing.assert_close(y_scale.reshape(M), y_scale_torch, atol=1e-3, rtol=1e-3)
    if layout == "strided_view":
        assert torch.count_nonzero(buf[:, 1]) == 0
