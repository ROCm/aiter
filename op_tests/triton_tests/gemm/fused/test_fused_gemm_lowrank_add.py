# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.gemm.fused.fused_gemm_lowrank_add import (
    fused_gemm_lowrank_add,
    fused_gemm_lowrank_add_supported,
)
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


@pytest.mark.parametrize("M", [1, 7, 64, 300])
@pytest.mark.parametrize("N, K", [(256, 320), (200, 1280), (1000, 5120)])
@pytest.mark.parametrize("rank", [16, 32, 64, 128])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_fused_gemm_lowrank_add(M, N, K, rank, mxfp8):
    torch.manual_seed(0)
    check(*generate_fused_gemm_lowrank_add_inputs(M, N, K, rank, mxfp8))


@pytest.mark.parametrize("M, groups", [(2, 2), (56, 8), (600, 8)])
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


def test_fused_gemm_lowrank_add_compile():
    torch.manual_seed(0)
    x, x_scale, a, b, out = generate_fused_gemm_lowrank_add_inputs(
        7, 200, 1280, 16, True
    )
    expected = fused_gemm_lowrank_add(x, a, b, out.clone(), SCALE, x_scale)
    compiled = torch.compile(fused_gemm_lowrank_add, fullgraph=True)
    assert torch.equal(compiled(x, a, b, out, SCALE, x_scale), expected)


@pytest.mark.parametrize(
    "change",
    [
        {"rank": 8},
        {"rank": 48},
        {"K": 96},
        {"groups": 3},
        {"x_scale": "per_token"},
        {"x_scale": "missing"},
        {"b": "transposed"},
        {"a": "fp32"},
        {"x": "strided"},
        {"out": "strided"},
        {"x": "cpu"},
    ],
    ids=str,
)
def test_fused_gemm_lowrank_add_rejects(change):
    """Inputs outside the limits raise, and out does not change."""
    shape = {"M": 8, "N": 64, "K": 128, "rank": 16}
    shape.update({k: v for k, v in change.items() if k in shape})
    x, x_scale, a, b, out = generate_fused_gemm_lowrank_add_inputs(**shape, mxfp8=True)
    if change.get("x_scale") == "per_token":
        x_scale = torch.ones((8, 1), dtype=torch.float32, device="cuda")
    elif change.get("x_scale") == "missing":
        x_scale = None
    if "b" in change:
        b = b.T
    if "a" in change:
        a = a.float()
    if change.get("x") == "strided":
        x = torch.zeros((8, 256), dtype=x.dtype, device="cuda")[:, ::2]
    elif change.get("x") == "cpu":
        x = torch.zeros(x.shape, dtype=x.dtype, device="cpu")
    if "out" in change:
        out = out.repeat(1, 2)[:, ::2]
    before = out.clone()
    with pytest.raises(ValueError):
        fused_gemm_lowrank_add(
            x, a, b, out, SCALE, x_scale, groups=change.get("groups", 1)
        )
    assert torch.equal(out, before)


@pytest.mark.parametrize(
    "rank, K, dtype, reason",
    [
        (16, 128, torch.bfloat16, ""),
        (128, 5120, torch.float8_e4m3fn, ""),
        (48, 128, torch.bfloat16, "rank"),
        (16, 96, torch.bfloat16, "multiple of 64"),
        (16, 128, torch.float32, "bf16 or MXFP8"),
    ],
)
def test_fused_gemm_lowrank_add_supported(rank, K, dtype, reason):
    """A caller asks this before it chooses the op or another path."""
    ok, why = fused_gemm_lowrank_add_supported(rank, K, dtype)
    assert ok == (not reason) and reason in why
