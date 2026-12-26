# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest
import torch

from aiter.ops.triton.gemm.fused.fused_grouped_gemv_fp8 import fused_grouped_gemv_fp8
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_arch() != "gfx942", reason="requires gfx942"
)


def generate_grouped_gemv_inputs(generator=None, *, groups=2, n=1024, k=4096):
    return (
        torch.randn(
            (1, groups, k), dtype=torch.bfloat16, device="cuda", generator=generator
        ),
        torch.randn(
            (groups, n, k), dtype=torch.bfloat16, device="cuda", generator=generator
        ),
    )


def _torch_grouped_gemv(x, weight):
    return torch.bmm(
        x.double().transpose(0, 1), weight.double().transpose(1, 2)
    ).reshape(1, -1)


def _torch_quantize_row(projection):
    # Round once after the full reduction. All groups share one scale.
    row = projection.bfloat16().float()
    fp8_max = torch.finfo(torch.float8_e4m3fnuz).max
    scale = row.abs().amax(dim=1, keepdim=True) * (1.0 / fp8_max)
    inv_scale = torch.where(scale == 0, 0.0, scale.reciprocal())
    q = (row * inv_scale).clamp(-fp8_max, fp8_max)
    return q.to(torch.float8_e4m3fnuz), scale


@pytest.mark.parametrize("groups,n,k", [(2, 1024, 4096), (3, 128, 1536)])
def test_grouped_gemv_fp8_dense(groups, n, k):
    generator = torch.Generator(device="cuda").manual_seed(4385)
    x, weight = generate_grouped_gemv_inputs(generator, groups=groups, n=n, k=k)
    out, scale = fused_grouped_gemv_fp8(x, weight)
    assert out.shape == (1, groups * n) and out.dtype == torch.float8_e4m3fnuz
    assert scale.shape == (1, 1) and scale.dtype == torch.float32
    ref = _torch_grouped_gemv(x, weight)
    ref_scale = ref.abs().amax(dim=1, keepdim=True) / torch.finfo(out.dtype).max

    # Allow one BF16 rounding (2^-8) on the peak. The dequantized values
    # also include E4M3 rounding (2^-4). Near zero, allow two subnormal
    # steps for cancellation in the FP32 reduction and FP8 rounding.
    torch.testing.assert_close(scale.double(), ref_scale, rtol=0.004, atol=0)
    torch.testing.assert_close(
        out.double() * scale, ref, rtol=0.067, atol=2**-9 * ref_scale.item()
    )


@pytest.mark.parametrize("case", ["zero", "split", "rounding", "dense"])
@pytest.mark.parametrize("groups", [2, 3])
def test_grouped_gemv_fp8_exact(case, groups):
    generator = torch.Generator(device="cuda").manual_seed(42)
    x, weight = generate_grouped_gemv_inputs(generator, groups=groups)
    if case == "zero":
        x.zero_()
    elif case == "dense":
        # Small integers give exact FP32 sums with either reduction order.
        x.random_(-4, 5, generator=generator)
        weight.random_(-4, 5, generator=generator)
    else:
        weight.zero_()
        cols = torch.arange(1024, device="cuda")
        # A different coefficient in each quarter detects missing K ranges.
        for quarter, coefficient in enumerate((-1, 2, -4, 8)):
            weight[:, cols, cols + quarter * 1024] = coefficient
        if case == "split":
            x.copy_(torch.arange(x.numel(), device="cuda").view_as(x) % 19)
            x[:, 1].mul_(4)
        else:
            # FP32 partials of 257 and -256 must leave 1 in column 0.
            # Only the final BF16 rounding maps column 1's peak to 256.
            x.zero_()
            x[0, 0, :2] = -255
            x[0, 0, 1024:1026] = 1
            x[0, 0, 2048] = 64

    out, scale = fused_grouped_gemv_fp8(x, weight)
    ref_q, ref_scale = _torch_quantize_row(_torch_grouped_gemv(x, weight))
    torch.testing.assert_close(scale, ref_scale, atol=0, rtol=0)
    torch.testing.assert_close(out.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize("groups", [2, 3])
@pytest.mark.parametrize("amax", [2.0**-121, 2.0**-131])
def test_grouped_gemv_fp8_tiny_row(groups, amax):
    # The scale fits in FP32, but its reciprocal overflows.
    x = torch.zeros((1, groups, 4096), dtype=torch.bfloat16, device="cuda")
    weight = x.new_zeros((groups, 1024, 4096))
    x[0, 0, 0] = amax
    weight[0, :3, 0] = x.new_tensor([1.0, -0.5, 0.25])

    out, scale = fused_grouped_gemv_fp8(x, weight)
    expected = torch.zeros_like(out, dtype=torch.float32)
    expected[0, :3] = expected.new_tensor([240.0, -120.0, 60.0])
    ref_scale = torch.tensor([[amax / 240.0]], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(out.float(), expected, atol=0, rtol=0)
    torch.testing.assert_close(scale, ref_scale, atol=0, rtol=0)
