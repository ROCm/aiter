# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.gemm.fused.fused_gemm_lowrank_add import fused_gemm_lowrank_add
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = pytest.mark.skipif(
    get_arch() != "gfx950", reason="fused_gemm_lowrank_add configs are gfx950-only"
)

SCALE = 2.0


def generate_fused_gemm_lowrank_add_inputs(
    M, N, K, rank, mxfp8, groups=1, out_dtype=torch.bfloat16
):
    """Make x, x_scale, a, b and out. The added product has a deviation of 1 to 2."""
    x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    x_scale = None
    if mxfp8:
        x = x.to(torch.float8_e4m3fn)
        x_scale = torch.randint(125, 128, (M, K // 32), device="cuda").to(torch.uint8)
        x_scale = x_scale.view(torch.float8_e8m0fnu)
    a = torch.randn((rank, K), dtype=torch.bfloat16, device="cuda") / K**0.5
    b = torch.randn((groups * N, rank), dtype=torch.bfloat16, device="cuda")
    b /= rank**0.5
    out = torch.randn((M, N), dtype=out_dtype, device="cuda")
    return x, x_scale, a, b, out


def run_torch(x, a, b, out, scale, x_scale=None, groups=1):
    """The torch path: dequantize x, then two matmuls in the dtype of a."""
    if x_scale is not None:
        block_scale = torch.exp2(x_scale.view(torch.uint8).float() - 127)
        x = (x.float().unflatten(1, (-1, 32)) * block_scale[..., None]).flatten(1)
    t = x.to(a.dtype) @ a.T
    if groups == 1:
        return out.addmm_(t, b.T, alpha=scale)
    N, rank = out.shape[1], a.shape[0]
    grouped_out = out.view(-1, groups, N).transpose(0, 1)
    t = t.view(-1, groups, rank).transpose(0, 1)
    grouped_out.baddbmm_(t, b.view(groups, N, rank).transpose(1, 2), alpha=scale)
    return out


def check(x, x_scale, a, b, out, groups=1):
    expected = out.to(torch.float32, copy=True)
    run_torch(x, a.float(), b.float(), expected, SCALE, x_scale, groups)
    result = fused_gemm_lowrank_add(x, a, b, out, SCALE, x_scale, groups)
    assert result is out
    torch.testing.assert_close(out, expected.to(out.dtype), atol=5e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "M, N, K, rank",
    [
        (1, 256, 320, 16),  # one K split
        (7, 200, 1280, 32),  # tails in M and N
        (64, 1000, 5120, 64),  # full M blocks, ten K splits
        (300, 200, 1280, 128),  # the config of a large M, with tails
        (16, 1792, 5120, 64),  # a tuned config, above the rank it was tuned with
        (32, 640, 5120, 128),  # the same, at the largest rank
    ],
)
@pytest.mark.parametrize("mxfp8", [False, True])
def test_fused_gemm_lowrank_add(M, N, K, rank, mxfp8):
    """Each rank, both configs, tails, and one or more K splits."""
    torch.manual_seed(0)
    check(*generate_fused_gemm_lowrank_add_inputs(M, N, K, rank, mxfp8))


@pytest.mark.parametrize("M, groups", [(56, 8), (600, 8)])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_fused_gemm_lowrank_add_groups(M, groups, mxfp8):
    """Each head group uses its own rows of b."""
    torch.manual_seed(0)
    inputs = generate_fused_gemm_lowrank_add_inputs(M, 1000, 4096, 16, mxfp8, groups)
    check(*inputs, groups=groups)


@pytest.mark.parametrize("mxfp8", [False, True])
def test_fused_gemm_lowrank_add_strided_rows_fp32_out(mxfp8):
    """x and x_scale are column slices, as on a tensor-parallel rank."""
    torch.manual_seed(0)
    x, x_scale, a, b, out = generate_fused_gemm_lowrank_add_inputs(
        70, 100, 1024, 32, mxfp8, out_dtype=torch.float32
    )
    x, a = x[:, 256:896], a[:, 256:896].contiguous()
    x_scale = x_scale[:, 8:28] if mxfp8 else None
    check(x, x_scale, a, b, out)


def test_fused_gemm_lowrank_add_zero_b():
    """A new adapter has b = 0 and must not change the output."""
    torch.manual_seed(0)
    x, x_scale, a, b, out = generate_fused_gemm_lowrank_add_inputs(
        7, 200, 1280, 16, True
    )
    before = out.clone()
    fused_gemm_lowrank_add(x, a, torch.zeros_like(b), out, SCALE, x_scale)
    assert torch.equal(out, before)
