# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

# from op_tests.triton_tests.test_fused_fp8_quant import per_token_fp8_group_quant
import torch.nn.functional as F
import triton

from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import (
    gemm_a16w8_blockscale,
    gemm_a16w8_blockscale_preshuffle,
)
from aiter.ops.triton.utils.types import get_fp8_dtypes, str_to_torch_dtype
from op_tests.triton_tests.gemm.gemm_shapes import get_shapes

block_shape = (128, 128)


def run_torch(x, weight, w_scale, dtype=torch.bfloat16):
    block_shape_n, block_shape_k = block_shape
    _m, k = x.shape
    n = weight.shape[0]

    # the pre-quant version now has accuracy issues
    # x, x_scale = per_token_fp8_group_quant(x, weight.dtype, block_shape_k)
    # x_scale = x_scale.repeat_interleave(block_shape_k, dim=1)
    # x = x.to(x_scale.dtype) * x_scale[:m, :k]
    # x = x.view(m, k)

    w_scale = w_scale.repeat_interleave(block_shape_n, dim=0)
    w_scale = w_scale.repeat_interleave(block_shape_k, dim=1)
    weight = weight.to(w_scale.dtype) * w_scale[:n, :k]

    out = F.linear(x.to(torch.float32), weight.to(torch.float32))

    return out.to(dtype)


def run_triton(impl, x, weight, w_scale, prequant, dtype=torch.bfloat16, y=None):
    return impl(x, weight, w_scale, dtype, y, prequant=prequant)


e5m2_type, e4m3_type = get_fp8_dtypes()


def generate_gemm_a16w8_blockscale_inputs(
    M: int,
    N: int,
    K: int,
    block_shape_n: int,
    block_shape_k: int,
    dtype=torch.bfloat16,
    layout: str = "TN",
    output: bool = False,
    shuffle: bool = False,
):
    """
    The GEMM kernel expects:
    - x: (M, K) -> row-major format
    - w: (N, K) -> column-major format
    """
    torch.manual_seed(0)
    scale_n = (N + block_shape_n - 1) // block_shape_n
    scale_k = (K + block_shape_k - 1) // block_shape_k

    if layout[0] == "T":
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") / 10
    else:
        x = torch.randn((K, M), dtype=torch.bfloat16, device="cuda").T / 10

    if layout[1] == "N":
        weight = (torch.rand((N, K), dtype=torch.float16, device="cuda") / 10).to(
            e4m3_type
        )
    else:
        weight = (
            (torch.rand((K, N), dtype=torch.float16, device="cuda") / 10)
            .to(e4m3_type)
            .T
        )

    w_scale = torch.rand([scale_n, scale_k], dtype=torch.float32, device="cuda")

    if shuffle:
        weight_shuffle_layout = (16, 16)
        weight_shuffled = shuffle_weight(weight, weight_shuffle_layout).reshape(
            weight.shape[0] // weight_shuffle_layout[0],
            weight.shape[1] * weight_shuffle_layout[0],
        )
    else:
        weight_shuffled = weight

    y = None
    if output:
        y = torch.empty((M, N), dtype=dtype, device="cuda")

    return x, weight, weight_shuffled, w_scale, y


@pytest.mark.parametrize(
    "dtype, M, N, K, output",
    [
        (dtype, *shape, output)
        for output in [False]
        for dtype in ["bf16"]
        for shape in get_shapes()
    ],
)
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("prequant", [False, True])
def test_gemm(dtype, M, N, K, output, shuffle, prequant):
    block_shape_n, block_shape_k = block_shape

    if shuffle and (N % 16 > 0 or K % 128 > 0):
        pytest.skip(
            "N has to be multiple of 16 and K has to be multiple of 128 for preshuffle cases"
        )

    dtype = str_to_torch_dtype[dtype]
    x, weight, weight_triton, w_scale, y = generate_gemm_a16w8_blockscale_inputs(
        M,
        N,
        K,
        block_shape_n,
        block_shape_k,
        dtype=dtype,
        output=output,
        shuffle=shuffle,
    )

    a = run_torch(x, weight, w_scale, dtype)
    impl = gemm_a16w8_blockscale_preshuffle if shuffle else gemm_a16w8_blockscale
    b = run_triton(impl, x, weight_triton, w_scale, prequant, dtype, y)

    triton.testing.assert_close(a, b, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("shuffle", [False, True])
def test_gemm_skip_reduce(shuffle):
    # gfx950's default config asks for 8 splits here and normalizes to 3; the
    # returned partials must be exactly the ones the kernel wrote
    M, N, K = 16, 6144, 640
    x, weight, weight_triton, w_scale, _ = generate_gemm_a16w8_blockscale_inputs(
        M, N, K, *block_shape, shuffle=shuffle
    )
    impl = gemm_a16w8_blockscale_preshuffle if shuffle else gemm_a16w8_blockscale

    a = run_torch(x, weight, w_scale)
    b = impl(x, weight_triton, w_scale, torch.bfloat16, skip_reduce=True)
    if b.dim() == 3:
        b = b.sum(dim=0).to(torch.bfloat16)

    triton.testing.assert_close(a, b, atol=0.1, rtol=0.1)


def _run_torch_row_group(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    _, K = w_q.shape
    if w_scale.ndim == 1:
        w_deq = w_q.to(torch.float32) * w_scale[:, None].to(torch.float32)
    elif w_scale.shape[1] == 1:
        w_deq = w_q.to(torch.float32) * w_scale.to(torch.float32)
    else:
        group_size = K // w_scale.shape[1]
        w_deq = w_q.to(torch.float32) * w_scale.to(torch.float32).repeat_interleave(
            group_size, dim=1
        )
    out = F.linear(
        x.to(torch.float32),
        w_deq,
        bias.to(torch.float32) if bias is not None else None,
    )
    return out.to(dtype)


def _make_row_group_inputs(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype,
    w_dtype: torch.dtype,
    group_size: int | None,
    scale_2d: bool = False,
    with_bias: bool = False,
):
    torch.manual_seed(0)
    x = torch.randn((M, K), dtype=dtype, device="cuda") / 4.0
    w_ref = torch.randn((N, K), dtype=torch.float32, device="cuda") / 4.0
    qmax = (
        torch.finfo(w_dtype).max
        if torch.is_floating_point(torch.empty(0, dtype=w_dtype))
        else 127.0
    )
    if group_size is None:
        scale = (w_ref.abs().amax(dim=1) / qmax).clamp(min=1e-12)
        if torch.is_floating_point(torch.empty(0, dtype=w_dtype)):
            w_q = (w_ref / scale[:, None]).clamp(-qmax, qmax).to(w_dtype)
        else:
            w_q = torch.round(w_ref / scale[:, None]).clamp(-127, 127).to(w_dtype)
        w_scale = scale[:, None] if scale_2d else scale
    else:
        num_groups = K // group_size
        w_g = w_ref.view(N, num_groups, group_size)
        scale = (w_g.abs().amax(dim=2) / qmax).clamp(min=1e-12)
        if torch.is_floating_point(torch.empty(0, dtype=w_dtype)):
            w_q = (w_g / scale[:, :, None]).clamp(-qmax, qmax).to(w_dtype).view(N, K)
        else:
            w_q = (
                torch.round(w_g / scale[:, :, None])
                .clamp(-127, 127)
                .to(w_dtype)
                .view(N, K)
            )
        w_scale = scale
    bias = torch.randn((N,), dtype=dtype, device="cuda") / 4.0 if with_bias else None
    return x, w_q, w_scale, bias


@pytest.mark.parametrize("dtype_str", ["bf16", "fp16"])
@pytest.mark.parametrize("w_kind", ["int8", "fp8"])
@pytest.mark.parametrize("scale_2d", [False, True])
def test_gemm_per_channel_with_bias(dtype_str, w_kind, scale_2d):
    dtype = str_to_torch_dtype[dtype_str]
    w_dtype = torch.int8 if w_kind == "int8" else e4m3_type
    # M=64 hits NUM_KSPLIT=1 and exercises bias + per-channel 1D/2D scale.
    x, w_q, w_scale, bias = _make_row_group_inputs(
        64, 512, 512, dtype, w_dtype, group_size=None, scale_2d=scale_2d, with_bias=True
    )
    ref = _run_torch_row_group(x, w_q, w_scale, bias, dtype)
    out = gemm_a16w8_blockscale(x, w_q, w_scale, dtype=dtype, bias=bias)
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize(
    "M, N, K, group_size",
    [
        # Aligned groupwise-K with split-K (M=16) and N/K tails.
        (13, 300, 192, 64),
        # Unaligned GROUP_K=96 > BLOCK_SIZE_K=64 (non-multiple).
        (16, 256, 192, 96),
        # Sub-tile GROUP_K=16 < BLOCK_SIZE_K.
        (64, 256, 256, 16),
    ],
)
def test_gemm_groupwise_k_modes(M, N, K, group_size):
    dtype = torch.bfloat16
    x, w_q, w_scale, bias = _make_row_group_inputs(
        M, N, K, dtype, torch.int8, group_size=group_size, with_bias=True
    )
    ref = _run_torch_row_group(x, w_q, w_scale, bias, dtype)
    out = gemm_a16w8_blockscale(
        x, w_q, w_scale, dtype=dtype, bias=bias, group_k=group_size
    )
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


def test_gemm_fp16_large_group_scale_no_overflow():
    # Sub-tile GROUP_K=16 applies scales in FP32 so w * scale > 65504 does not overflow.
    M, N, K, group_size = 16, 64, 64, 16
    dtype = torch.float16
    x = torch.full((M, K), 1.0 / 1024.0, dtype=dtype, device="cuda")
    w_q = torch.full((N, K), 127, dtype=torch.int8, device="cuda")
    w_scale = torch.full(
        (N, K // group_size), 1024.0, dtype=torch.float32, device="cuda"
    )
    ref = _run_torch_row_group(x, w_q, w_scale, None, dtype)
    out = gemm_a16w8_blockscale(x, w_q, w_scale, dtype=dtype)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=1e-1, rtol=1e-2)


def test_gemm_skip_reduce_with_bias():
    # M=16 hits NUM_KSPLIT > 1 on default configs; bias must be added on split 0 only.
    M, N, K = 16, 512, 1024
    dtype = torch.bfloat16
    x, w_q, w_scale, bias = _make_row_group_inputs(
        M, N, K, dtype, torch.int8, group_size=64, with_bias=True
    )
    ref = _run_torch_row_group(x, w_q, w_scale, bias, dtype)
    out_pp = gemm_a16w8_blockscale(
        x, w_q, w_scale, dtype=dtype, skip_reduce=True, bias=bias
    )
    out = out_pp.sum(dim=0).to(dtype) if out_pp.dim() == 3 else out_pp
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


def test_gemm_empty_m():
    dtype = torch.bfloat16
    _, w_q, w_scale, bias = _make_row_group_inputs(
        1, 256, 512, dtype, torch.int8, group_size=64, with_bias=True
    )
    x_empty = torch.empty((0, 512), dtype=dtype, device="cuda")
    out = gemm_a16w8_blockscale(x_empty, w_q, w_scale, dtype=dtype, bias=bias)
    assert out.shape == (0, 256) and out.dtype == dtype
    out_pp = gemm_a16w8_blockscale(
        x_empty, w_q, w_scale, dtype=dtype, skip_reduce=True, bias=bias
    )
    if out_pp.dim() == 3:
        assert out_pp.shape[1:] == (0, 256) and out_pp.dtype == torch.float32
