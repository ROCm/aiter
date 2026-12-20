# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import pytest
import torch

from aiter.ops.triton.gemm.fused.fused_grouped_gemv_fp8 import fused_grouped_gemv_fp8
from aiter.ops.triton.utils._triton.arch_info import get_arch

_gfx942 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_arch() != "gfx942", reason="requires gfx942"
)


def generate_grouped_gemv_inputs(generator=None):
    return (
        torch.randn(
            (1, 2, 4096), dtype=torch.bfloat16, device="cuda", generator=generator
        ),
        torch.randn(
            (2, 1024, 4096), dtype=torch.bfloat16, device="cuda", generator=generator
        ),
    )


def test_reject_cpu():
    x = torch.empty((1, 2, 4096), dtype=torch.bfloat16, device="cpu")
    weight = torch.empty((2, 1024, 4096), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="same GPU"):
        fused_grouped_gemv_fp8(x, weight)


@_gfx942
def test_reject_invalid_inputs():
    x, weight = generate_grouped_gemv_inputs()
    with pytest.raises(ValueError, match="Expected x"):
        fused_grouped_gemv_fp8(x[:, :1], weight)
    with pytest.raises(ValueError, match="Expected x"):
        fused_grouped_gemv_fp8(x, weight[:, :512])
    with pytest.raises(TypeError, match="BF16"):
        fused_grouped_gemv_fp8(x.float(), weight)
    with pytest.raises(ValueError, match="contiguous"):
        fused_grouped_gemv_fp8(x, weight.transpose(1, 2).contiguous().transpose(1, 2))


@_gfx942
def test_reject_device_arch_mismatch(monkeypatch):
    x, weight = generate_grouped_gemv_inputs()
    # A process can cache the config for a different GPU.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(gcnArchName="gfx950"),
    )
    with pytest.raises(ValueError, match="gfx942"):
        fused_grouped_gemv_fp8(x, weight)


@_gfx942
def test_grouped_gemv_fp8_dense():
    generator = torch.Generator(device="cuda").manual_seed(4385)
    x, weight = generate_grouped_gemv_inputs(generator)
    out, scale = fused_grouped_gemv_fp8(x, weight)
    ref = torch.bmm(x.double().transpose(0, 1), weight.double().transpose(1, 2))
    ref = ref.reshape(1, 2048)
    ref_scale = ref.abs().amax(dim=1, keepdim=True) / torch.finfo(out.dtype).max

    # Allow one BF16 rounding (2^-8) on the peak. The dequantized values
    # also include E4M3 rounding (2^-4). Near zero, allow two subnormal
    # steps for cancellation in the FP32 reduction and FP8 rounding.
    torch.testing.assert_close(scale.double(), ref_scale, rtol=0.004, atol=0)
    torch.testing.assert_close(
        out.double() * scale, ref, rtol=0.067, atol=2**-9 * ref_scale.item()
    )


@_gfx942
def test_grouped_gemv_fp8_graph():
    from aiter.ops.quant import dynamic_per_token_scaled_quant

    x, weight = generate_grouped_gemv_inputs()
    weight.zero_()
    cols = torch.arange(1024, device="cuda")
    # A different coefficient in each quarter detects missing or swapped K ranges.
    for quarter, coefficient in enumerate((-1, 2, -4, 8)):
        weight[:, cols, cols + quarter * 1024] = coefficient
    fused_grouped_gemv_fp8(x, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, scale = fused_grouped_gemv_fp8(x, weight)

    assert out.shape == (1, 2048) and out.dtype == torch.float8_e4m3fnuz
    assert scale.shape == (1, 1) and scale.dtype == torch.float32
    generator = torch.Generator(device=x.device).manual_seed(42)
    for case in ("zero", "split", "rounding", "dense"):
        if case == "zero":
            x.zero_()
        elif case == "split":
            x.copy_(torch.arange(x.numel(), device="cuda").view_as(x) % 19)
            x[:, 1].mul_(4)
        elif case == "rounding":
            # FP32 partials of 257 and -256 must leave 1 in column 0.
            # Only the final BF16 rounding maps column 1's peak to 256.
            x.zero_()
            x[0, 0, :2] = -255
            x[0, 0, 1024:1026] = 1
            x[0, 0, 2048] = 64
        else:
            # Small integers give exact FP32 sums with either reduction order.
            x.random_(-4, 5, generator=generator)
            weight.random_(-4, 5, generator=generator)
        graph.replay()
        ref = torch.bmm(x.transpose(0, 1), weight.transpose(1, 2)).reshape(1, 2048)
        ref_q, ref_s = torch.empty_like(out), torch.empty_like(scale)
        dynamic_per_token_scaled_quant(ref_q, ref, ref_s)
        torch.testing.assert_close(scale, ref_s, atol=0, rtol=0)
        if case == "zero":
            assert not out.float().count_nonzero()
        else:
            assert torch.equal(out.view(torch.uint8), ref_q.view(torch.uint8))
