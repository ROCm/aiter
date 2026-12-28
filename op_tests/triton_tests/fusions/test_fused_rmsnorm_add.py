# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.fusions import fused_rmsnorm_add as fused_rmsnorm_add_module
from aiter.ops.triton.fusions.fused_rmsnorm_add import fused_rmsnorm_add
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.types import str_to_torch_dtype


def generate_fused_rmsnorm_add_inputs(M, N, dtype, has_res):
    x = torch.randn((M, N), dtype=dtype, device="cuda")
    weight = torch.randn(N, dtype=dtype, device="cuda")
    res1 = torch.randn((M, N), dtype=dtype, device="cuda") if has_res else None
    return x, weight, res1


def torch_rmsnorm(x_f32, weight, epsilon, gemma_norm):
    # compute in float32 like the triton/gluon kernel
    w_f32 = weight.float() + 1.0 if gemma_norm else weight.float()
    N = x_f32.shape[-1]
    var = torch.sum(x_f32 * x_f32, dim=-1, keepdim=True) / N
    rsigma = torch.rsqrt(var + epsilon)
    out = x_f32 * rsigma * w_f32
    return out.to(weight.dtype)


def run_torch(x, weight, epsilon, res1, gemma_norm):
    if res1 is None:
        return torch_rmsnorm(x.float(), weight, epsilon, gemma_norm), None
    # The kernels normalize the float32 sum: only the two outputs are rounded.
    sum_f32 = x.float() + res1.float()
    out = torch_rmsnorm(sum_f32, weight, epsilon, gemma_norm)
    return out, sum_f32.to(x.dtype)


def run_triton(x, weight, epsilon, res1, gemma_norm):
    if res1 is None:
        out = fused_rmsnorm_add(x, weight, epsilon, res1=None, gemma_norm=gemma_norm)
        return out, None
    out, out_res1 = fused_rmsnorm_add(
        x, weight, epsilon, res1=res1, gemma_norm=gemma_norm
    )
    return out, out_res1


def get_vals():
    vals = [
        (1, 4),
        (2, 10),
        (256, 4096),
        (4096, 8192),
        (1, 31744),
        (873, 1245),
        (4096, 5120),
        (8192, 8192),
        (2048, 4096),
        (768, 2048),
        (769, 2048),
        (3001, 2048),
        (8, 2880),
        (64, 12288),
        (2051, 1024),
        (256, 1024),
        (128, 768),
        (64, 512),
        (173, 409),
        (71, 3571),
        (16380, 1536),
        # TDM configs that must run the register kernel: row stride, LDS size
        (9, 2881),
        (1, 65536),
    ]
    return vals


def check_fused_rmsnorm_add(M, N, has_res, gemma_norm, in_dtype_str):
    in_dtype = str_to_torch_dtype[in_dtype_str]
    out_dtype = in_dtype
    torch.manual_seed(0)

    x, weight, res1 = generate_fused_rmsnorm_add_inputs(M, N, in_dtype, has_res)
    epsilon = 1e-5

    y_torch, res_torch = run_torch(x, weight, epsilon, res1, gemma_norm)
    y_triton, res_triton = run_triton(x, weight, epsilon, res1, gemma_norm)

    atol, rtol = 1e-2, 1e-2

    assert (
        y_triton.dtype == out_dtype
    ), f"y_triton has dtype={y_triton.dtype}, expected {out_dtype}"

    torch.testing.assert_close(y_triton, y_torch, atol=atol, rtol=rtol)
    # A sum that is rounded before the norm stays in the tolerance, but changes many outputs.
    assert (y_triton != y_torch).float().mean() < 0.01
    if has_res:
        torch.testing.assert_close(res_triton, res_torch, atol=atol, rtol=rtol)


@pytest.mark.parametrize("has_res", [True, False])
@pytest.mark.parametrize("M, N", get_vals())
def test_fused_rmsnorm_add(M, N, has_res):
    check_fused_rmsnorm_add(M, N, has_res, False, "bf16")


# One shape of the register kernel and one of the TDM kernel.
KERNEL_SHAPES = [(769, 2048), (2048, 4096)]


@pytest.mark.parametrize("has_res", [True, False])
@pytest.mark.parametrize("M, N", KERNEL_SHAPES)
def test_fused_rmsnorm_add_fp16(M, N, has_res):
    check_fused_rmsnorm_add(M, N, has_res, False, "fp16")


# gemma_norm only adds 1 to the weight.
@pytest.mark.parametrize("has_res", [True, False])
@pytest.mark.parametrize("M, N", KERNEL_SHAPES)
def test_fused_rmsnorm_add_gemma(M, N, has_res):
    check_fused_rmsnorm_add(M, N, has_res, True, "bf16")


# The register kernel also runs for a config with TDM when the row stride is not a multiple of
# 16 bytes (N=2881), the tiles do not fit in LDS (N=65536) or a base pointer is not aligned.
@pytest.mark.parametrize(
    "M, N, weight_offset, use_tdm",
    [
        (2048, 4096, 0, True),
        (769, 2048, 0, False),
        (9, 2881, 0, False),
        (1, 65536, 0, False),
        (2048, 4096, 1, False),
    ],
)
def test_fused_rmsnorm_add_kernel(monkeypatch, M, N, weight_offset, use_tdm):
    if get_arch() not in ("gfx1250", "gfx1250-strict"):
        pytest.skip("Only gfx1250 has the TDM and the register kernel.")
    # A launch of the other kernel fails.
    other = "_gluon_fused_rms_kernel" if use_tdm else "_gluon_fused_rms_tdm_kernel"
    monkeypatch.setattr(fused_rmsnorm_add_module, other, None)
    x, weight, res1 = generate_fused_rmsnorm_add_inputs(M, N, torch.bfloat16, True)
    weight = torch.cat([weight, weight])[weight_offset : weight_offset + N]
    out, _ = run_triton(x, weight, 1e-5, res1, False)
    expected, _ = run_torch(x, weight, 1e-5, res1, False)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("has_res", [True, False])
def test_fused_rmsnorm_add_compile(has_res):
    # The compiler must see contiguous outputs, also for an x with transposed strides.
    x, weight, res1 = generate_fused_rmsnorm_add_inputs(
        768, 2048, torch.bfloat16, has_res
    )
    x = x.t().contiguous().t()

    def flat_outputs(x, weight, res1):
        out = fused_rmsnorm_add(x, weight, 1e-5, res1=res1, gemma_norm=True)
        return [t.view(-1) for t in (out if has_res else (out,))]

    ref = [t for t in run_torch(x, weight, 1e-5, res1, True) if t is not None]
    outs = torch.compile(flat_outputs, fullgraph=True)(x, weight, res1)
    for out, expected in zip(outs, ref, strict=True):
        torch.testing.assert_close(out, expected.reshape(-1), atol=1e-2, rtol=1e-2)
