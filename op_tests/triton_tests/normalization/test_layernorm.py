# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.ops.triton.normalization.norm import (
    layer_norm,
    layernorm2d_fwd_with_add,
    layernorm2d_fwd_with_add_dynamicquant,
    layernorm2d_fwd_with_add_smoothquant,
    layernorm2d_fwd_with_dynamicquant,
    layernorm2d_fwd_with_smoothquant,
)
from aiter.ops.triton.utils.types import str_to_torch_dtype


def run_torch(
    input, weight, bias, eps, residual=None, x_scale=None, y_scale_dtype=None
):
    if residual is None:
        residual_out = None
        output = F.layer_norm(
            input=input,
            normalized_shape=(input.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )
    else:
        residual_out = input + residual
        output = F.layer_norm(
            input=residual_out,
            normalized_shape=(input.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )
    if y_scale_dtype is None:
        y_scale = None
    else:
        output, y_scale = aiter.pertoken_quant(
            output, x_scale=x_scale, quant_dtype=torch.int8
        )
    return output, residual_out, y_scale


def run_triton(
    input,
    weight,
    bias,
    eps,
    residual=None,
    x_bias=None,
    x_scale=None,
    y_scale_dtype=None,
    y_scale=None,
):
    if y_scale is None and y_scale_dtype is not None:
        y_scale = torch.empty(input.shape[0], 1, dtype=y_scale_dtype, device="cuda")
    if y_scale is None:
        if residual is None:
            residual_out = None
            output = layer_norm(input, weight, bias, eps, x_bias)
        else:
            residual_out = torch.empty_like(input)
            output = torch.empty_like(input)
            output = layernorm2d_fwd_with_add(
                output, input, residual, residual_out, weight, bias, eps, x_bias
            )
    elif x_scale is None:
        output = torch.empty(input.shape, dtype=torch.int8, device="cuda")
        if residual is None:
            residual_out = None
            layernorm2d_fwd_with_dynamicquant(output, input, y_scale, weight, bias, eps)
        elif residual is not None:
            residual_out = torch.empty_like(input)
            layernorm2d_fwd_with_add_dynamicquant(
                output, input, residual, residual_out, y_scale, weight, bias, eps
            )
    else:
        output = torch.empty(input.shape, dtype=torch.int8, device="cuda")
        if residual is None:
            residual_out = None
            layernorm2d_fwd_with_smoothquant(
                output, input, x_scale, y_scale, weight, bias, eps
            )
        elif residual is not None:
            residual_out = torch.empty_like(input)
            layernorm2d_fwd_with_add_smoothquant(
                output,
                input,
                residual,
                residual_out,
                x_scale,
                y_scale,
                weight,
                bias,
                eps,
            )

    return output, residual_out, y_scale


# TODO: Enable the commented shapes once the bug
# discussed in this issue is solved:
# https://github.com/ROCm/triton-internal/issues/843
def get_vals():

    vals = [
        # (1823, 781),
        (2, 128),
        (1, 4),
        (128, 2),
        (1, 128),
        # (8192, 8192),
        # (4096, 8192),
        (359, 1),
        (1, 359),
        (1, 131072),
        (1, 89999),
    ]

    return vals


# pytest
@pytest.mark.parametrize("dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_layernorm(M, N, dtype_str, eps=1e-5):
    dtype = str_to_torch_dtype[dtype_str]
    torch.manual_seed(0)
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    w_shape = (N,)
    b = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)
    w = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)

    dy = 0.1 * torch.randn_like(x)
    x.requires_grad_(True)

    # forward pass
    y_torch, *_ = run_torch(x, w, b, eps)
    y_triton, *_ = run_triton(x, w, b, eps)

    # backward pass (triton)
    y_triton.backward(dy, retain_graph=True)
    dx_triton, dw_triton, db_triton = [_.grad.clone() for _ in [x, w, b]]
    x.grad, w.grad, b.grad = None, None, None

    # backward pass (torch)
    y_torch.backward(dy, retain_graph=True)
    dx_torch, dw_torch, db_torch = [_.grad.clone() for _ in [x, w, b]]

    if dtype in (torch.float16, torch.bfloat16):
        atol, rtol = 1e-2, 1e-2
    else:
        # float32 typically can be tighter
        atol, rtol = 1e-5, 1e-5

    torch.testing.assert_close(y_triton, y_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx_triton, dx_torch, rtol=rtol, atol=atol)
    torch.testing.assert_close(db_triton, db_torch, rtol=rtol, atol=atol)
    torch.testing.assert_close(dw_triton, dw_torch, rtol=rtol, atol=atol)


@pytest.mark.parametrize("M, N", [(4, 16), (4, 4097), (513, 33)])
@pytest.mark.parametrize("layout", ["expanded", "transposed", "sliced"])
def test_layernorm_backward_strides(M, N, layout):
    torch.manual_seed(0)
    dtype = torch.float32
    x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(N, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.zeros(N, device="cuda", dtype=dtype, requires_grad=True)
    if layout == "expanded":
        # Keep a full buffer so that a regression gives a deterministic mismatch.
        buffer = torch.zeros_like(x)
        buffer[0, 0] = 1
        dy = buffer[:1, :1].expand_as(x)
    elif layout == "transposed":
        dy = torch.randn(N, M, device="cuda", dtype=dtype).t()
    else:
        dy = torch.randn(M, 2 * N, device="cuda", dtype=dtype)[:, ::2]

    actual = torch.autograd.grad(layer_norm(x, w, b), (x, w, b), dy)
    expected = torch.autograd.grad(F.layer_norm(x, (N,), w, b), (x, w, b), dy)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_layernorm_non_contiguous(eps=1e-5):
    # A transposed input has a column stride other than 1.
    dtype = torch.float32
    torch.manual_seed(0)
    x = torch.randn(64, 4, dtype=dtype, device="cuda").t()
    w = torch.rand(x.shape[1], dtype=dtype, device="cuda", requires_grad=True)
    b = torch.rand(x.shape[1], dtype=dtype, device="cuda", requires_grad=True)
    dy = 0.1 * torch.randn(x.shape, dtype=dtype, device="cuda")
    x.requires_grad_(True)

    y_torch, *_ = run_torch(x, w, b, eps)
    y_triton, *_ = run_triton(x, w, b, eps)
    y_triton.backward(dy, retain_graph=True)
    dx_triton, dw_triton, db_triton = [_.grad.clone() for _ in [x, w, b]]
    x.grad, w.grad, b.grad = None, None, None
    y_torch.backward(dy, retain_graph=True)
    dx_torch, dw_torch, db_torch = [_.grad.clone() for _ in [x, w, b]]

    torch.testing.assert_close(y_triton, y_torch, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dx_triton, dx_torch, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw_triton, dw_torch, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(db_triton, db_torch, atol=1e-5, rtol=1e-5)


# pytest
@pytest.mark.parametrize("dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_fused_add_layernorm(M, N, dtype_str, eps=1e-5):
    dtype = str_to_torch_dtype[dtype_str]
    torch.manual_seed(0)
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    res = torch.randn(M, N, device="cuda", dtype=dtype)
    w_shape = (N,)
    b = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)
    w = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)

    dy = 0.1 * torch.randn_like(x)
    x.requires_grad_(True)

    # forward pass
    y_torch, res_torch, *_ = run_torch(x, w, b, eps, residual=res)
    y_triton, res_triton, *_ = run_triton(x, w, b, eps, residual=res)

    # backward pass (triton)
    y_triton.backward(dy, retain_graph=True)
    dx_triton, dw_triton, db_triton = [_.grad.clone() for _ in [x, w, b]]
    x.grad, w.grad, b.grad = None, None, None

    # backward pass (torch)
    y_torch.backward(dy, retain_graph=True)
    dx_torch, dw_torch, db_torch = [_.grad.clone() for _ in [x, w, b]]

    if dtype in (torch.float16, torch.bfloat16):
        atol, rtol = 1e-2, 1e-2
    else:
        # float32 typically can be tighter
        atol, rtol = 1e-5, 1e-5

    torch.testing.assert_close(y_triton, y_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(res_triton, res_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(dx_triton, dx_torch, rtol=rtol, atol=atol)
    torch.testing.assert_close(db_triton, db_torch, rtol=rtol, atol=atol)
    torch.testing.assert_close(dw_triton, dw_torch, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_layernorm_smoothquant(M, N, dtype_str, scale_dtype_str, eps=1e-5):
    dtype = str_to_torch_dtype[dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]
    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=dtype)
    w_shape = (N,)
    b = torch.rand(w_shape, device="cuda", dtype=dtype)
    w = torch.rand(w_shape, device="cuda", dtype=dtype)
    x_scale = torch.rand(w_shape, device="cuda", dtype=scale_dtype)

    y_torch, _, y_scale_torch = run_torch(
        x, w, b, eps, x_scale=x_scale, y_scale_dtype=scale_dtype
    )
    y_triton, _, y_scale_triton = run_triton(
        x, w, b, eps, x_scale=x_scale, y_scale_dtype=scale_dtype
    )

    xq_dequant = y_triton.to(torch.int32) * y_scale_triton
    xq_dequant = xq_dequant.to(dtype)
    ref_xq_dequant = y_torch.to(torch.int32) * y_scale_torch
    ref_xq_dequant = xq_dequant.to(dtype)

    if dtype == torch.float32:
        atol = 1e-5
        rtol = 1e-5
    else:
        atol = 1e-2
        rtol = 1e-2

    torch.testing.assert_close(xq_dequant, ref_xq_dequant, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(y_scale_triton, y_scale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_layernorm_dynamicquant(M, N, dtype_str, scale_dtype_str, eps=1e-3):
    dtype = str_to_torch_dtype[dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]
    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=dtype)
    w_shape = (N,)
    b = torch.rand(w_shape, device="cuda", dtype=dtype)
    w = torch.rand(w_shape, device="cuda", dtype=dtype)

    # forward pass
    y_torch, _, y_scale_torch = run_torch(x, w, b, eps, y_scale_dtype=scale_dtype)
    y_triton, _, y_scale_triton = run_triton(x, w, b, eps, y_scale_dtype=scale_dtype)

    xq_dequant = y_triton.to(torch.int32) * y_scale_triton
    xq_dequant = xq_dequant.to(dtype)
    ref_xq_dequant = y_torch.to(torch.int32) * y_scale_torch
    ref_xq_dequant = xq_dequant.to(dtype)

    if dtype == torch.float32:
        atol = 1e-5
        rtol = 1e-5
    else:
        atol = 1e-2
        rtol = 1e-2

    torch.testing.assert_close(xq_dequant, ref_xq_dequant, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(y_scale_triton, y_scale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_layernorm_fused_add_smoothquant(M, N, dtype_str, scale_dtype_str, eps=1e-5):
    dtype = str_to_torch_dtype[dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]
    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=dtype)
    res = torch.randn(M, N, device="cuda", dtype=dtype)
    w_shape = (N,)
    b = torch.rand(w_shape, device="cuda", dtype=dtype)
    w = torch.rand(w_shape, device="cuda", dtype=dtype)
    x_scale = torch.rand(w_shape, device="cuda", dtype=scale_dtype)

    y_torch, res_torch, y_scale_torch = run_torch(
        x, w, b, eps, residual=res, x_scale=x_scale, y_scale_dtype=scale_dtype
    )
    y_triton, res_triton, y_scale_triton = run_triton(
        x, w, b, eps, residual=res, x_scale=x_scale, y_scale_dtype=scale_dtype
    )

    xq_dequant = y_triton.to(torch.int32) * y_scale_triton
    xq_dequant = xq_dequant.to(dtype)
    ref_xq_dequant = y_torch.to(torch.int32) * y_scale_torch
    ref_xq_dequant = xq_dequant.to(dtype)

    if dtype == torch.float32:
        atol = 1e-5
        rtol = 1e-5
    else:
        atol = 1e-2
        rtol = 1e-2

    torch.testing.assert_close(xq_dequant, ref_xq_dequant, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(res_triton, res_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_scale_triton, y_scale_torch, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("dtype_str", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("scale_dtype_str", ["fp32"])
@pytest.mark.parametrize(
    "M, N",
    [(shape) for shape in get_vals()],
)
def test_layernorm_fused_add_dynamicquant(M, N, dtype_str, scale_dtype_str, eps=1e-3):
    dtype = str_to_torch_dtype[dtype_str]
    scale_dtype = str_to_torch_dtype[scale_dtype_str]
    torch.manual_seed(0)

    x = torch.randn(M, N, device="cuda", dtype=dtype)
    res = torch.randn(M, N, device="cuda", dtype=dtype)
    w_shape = (N,)
    b = torch.rand(w_shape, device="cuda", dtype=dtype)
    w = torch.rand(w_shape, device="cuda", dtype=dtype)

    # forward pass
    y_torch, res_torch, y_scale_torch = run_torch(
        x, w, b, eps, residual=res, y_scale_dtype=scale_dtype
    )
    y_triton, res_triton, y_scale_triton = run_triton(
        x, w, b, eps, residual=res, y_scale_dtype=scale_dtype
    )

    xq_dequant = y_triton.to(torch.int32) * y_scale_triton
    xq_dequant = xq_dequant.to(dtype)
    ref_xq_dequant = y_torch.to(torch.int32) * y_scale_torch
    ref_xq_dequant = xq_dequant.to(dtype)

    if dtype == torch.float32:
        atol = 1e-5
        rtol = 1e-5
    else:
        atol = 1e-2
        rtol = 1e-2

    torch.testing.assert_close(xq_dequant, ref_xq_dequant, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_triton, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(res_triton, res_torch, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_scale_triton, y_scale_torch, atol=1e-3, rtol=1e-3)


_QUANT_VARIANTS = ["smoothquant", "dynamicquant", "add_smoothquant", "add_dynamicquant"]
_SMOOTH_VARIANTS = ["smoothquant", "add_smoothquant"]
# 256 fits in one block. 40000 is wider than the largest block for bf16, so the
# kernel loops over several blocks.
_QUANT_SHAPES = [(4, 256), (3, 40000)]
_SENTINEL = 1e4


def _quant_inputs(M, N):
    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(N, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(N, dtype=torch.bfloat16, device="cuda")
    return x, residual, weight, bias


def _quant_run(run, variant, x, residual, x_scale, weight, bias, **kwargs):
    """Call run_triton or run_torch for one quant variant; return output and yscale."""
    out, _, y_scale, *_ = run(
        x,
        weight,
        bias,
        1e-5,
        residual=residual if variant.startswith("add_") else None,
        x_scale=x_scale if variant.endswith("smoothquant") else None,
        **kwargs,
    )
    return out, y_scale


@pytest.mark.parametrize("M, N", _QUANT_SHAPES)
@pytest.mark.parametrize("variant", _SMOOTH_VARIANTS)
@pytest.mark.parametrize("layout", ["strided_view", "scalar", "row_vector"])
def test_layernorm_smoothquant_x_scale_layouts(M, N, variant, layout):
    x, residual, weight, bias = _quant_inputs(M, N)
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
    out, _ = _quant_run(
        run_triton, variant, x, residual, x_scale, weight, bias, y_scale=y_scale
    )
    out_torch, y_scale_torch = _quant_run(
        run_torch,
        variant,
        x,
        residual,
        x_scale_dense,
        weight,
        bias,
        y_scale_dtype=torch.float32,
    )

    torch.testing.assert_close(out, out_torch, atol=1, rtol=0)
    torch.testing.assert_close(y_scale, y_scale_torch.reshape(M), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("M, N", _QUANT_SHAPES)
@pytest.mark.parametrize("variant", _QUANT_VARIANTS)
@pytest.mark.parametrize("layout", ["flat", "column", "strided_view"])
def test_layernorm_quant_y_scale_layouts(M, N, variant, layout):
    x, residual, weight, bias = _quant_inputs(M, N)
    x_scale = torch.rand(N, dtype=torch.float32, device="cuda") + 0.5

    # A (M, 2) buffer whose second column must not be touched.
    buf = torch.zeros((M, 2), dtype=torch.float32, device="cuda")
    if layout == "flat":
        y_scale = torch.empty(M, dtype=torch.float32, device="cuda")
    elif layout == "column":
        y_scale = torch.empty((M, 1), dtype=torch.float32, device="cuda")
    else:
        y_scale = buf[:, 0]
    out, _ = _quant_run(
        run_triton, variant, x, residual, x_scale, weight, bias, y_scale=y_scale
    )
    out_torch, y_scale_torch = _quant_run(
        run_torch,
        variant,
        x,
        residual,
        x_scale,
        weight,
        bias,
        y_scale_dtype=torch.float32,
    )

    torch.testing.assert_close(out, out_torch, atol=1, rtol=0)
    torch.testing.assert_close(
        y_scale.reshape(M), y_scale_torch.reshape(M), atol=1e-3, rtol=1e-3
    )
    if layout == "strided_view":
        assert torch.count_nonzero(buf[:, 1]) == 0


def _row_strided_inputs(M, N, dtype):
    # input, residual_in and residual_out are column slices of buffers 2N, 3N and 4N
    # wide, so each has its own row stride and a kernel that addresses one tensor
    # with another's stride reads or writes the wrong rows.
    x = torch.randn(M, 2 * N, dtype=dtype, device="cuda")[:, :N]
    res_in = torch.randn(M, 3 * N, dtype=dtype, device="cuda")[:, :N]
    res_out = torch.empty(M, 4 * N, dtype=dtype, device="cuda")[:, :N]
    return x, res_in, res_out


def test_fused_add_layernorm_row_strides(M=4, N=64, eps=1e-5):
    dtype = torch.float32
    torch.manual_seed(0)
    x, res_in, res_out = _row_strided_inputs(M, N, dtype)
    w = torch.rand(N, dtype=dtype, device="cuda")
    b = torch.rand(N, dtype=dtype, device="cuda")
    out = torch.empty(M, N, dtype=dtype, device="cuda")
    layernorm2d_fwd_with_add(out, x, res_in, res_out, w, b, eps)

    y_torch, res_torch, *_ = run_torch(x, w, b, eps, residual=res_in)
    torch.testing.assert_close(res_out, res_torch, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out, y_torch, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("quant", ["smoothquant", "dynamicquant"])
def test_fused_add_layernorm_quant_row_strides(quant, M=4, N=64, eps=1e-5):
    # Same as test_fused_add_layernorm_row_strides, for the quantized kernel.
    dtype = torch.float32
    torch.manual_seed(0)
    x, res_in, res_out = _row_strided_inputs(M, N, dtype)
    w = torch.rand(N, dtype=dtype, device="cuda")
    b = torch.rand(N, dtype=dtype, device="cuda")
    out = torch.empty(M, N, dtype=torch.int8, device="cuda")
    y_scale = torch.empty(M, 1, dtype=torch.float32, device="cuda")
    x_scale = None
    if quant == "smoothquant":
        x_scale = torch.rand(N, dtype=torch.float32, device="cuda")
        layernorm2d_fwd_with_add_smoothquant(
            out, x, res_in, res_out, x_scale, y_scale, w, b, eps
        )
    else:
        layernorm2d_fwd_with_add_dynamicquant(
            out, x, res_in, res_out, y_scale, w, b, eps
        )

    y_torch, res_torch, y_scale_torch = run_torch(
        x, w, b, eps, residual=res_in, x_scale=x_scale, y_scale_dtype=torch.float32
    )
    torch.testing.assert_close(res_out, res_torch, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out, y_torch, atol=1, rtol=0)
    torch.testing.assert_close(y_scale, y_scale_torch, atol=1e-3, rtol=1e-3)
