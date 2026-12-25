# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Independent references for legacy BF16 reduction and K-statistics loads.

Run on both compiler generations; FP16 cases control the unaffected dtype path.
No model, third-party benchmark backend or private input is required.
"""

import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.mha_v4_quant import k_smooth_mean

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() not in ("gfx942", "gfx950"),
    reason="HIP MHC reduction and K smoothing require gfx942/gfx950",
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 32, 65])
@pytest.mark.parametrize("width", [1024, 2560])
@pytest.mark.parametrize("weighted", [False, True])
def test_mhc_post_reduce_independent_reference(dtype, rows, width, weighted):
    # Powers of two make each staged stream exactly representable, isolating
    # its BF16 load from the upstream stream-store rounding policy.
    values = torch.tensor([0.3984375, 1.0, -1.0, -0.5], dtype=dtype, device="cuda")
    x = values.repeat(rows, width // values.numel())
    residual = torch.zeros((rows, 4, width), dtype=dtype, device="cuda")
    post = torch.tensor([1.0, 2.0, 0.5, 0.0], device="cuda").repeat(rows, 1)
    comb = torch.zeros((rows, 4, 4), dtype=torch.float32, device="cuda")
    pre = (
        torch.tensor([1.0, -0.5, 0.25, 0.5], device="cuda").repeat(rows, 1)
        if weighted
        else None
    )
    streams = (x.float().unsqueeze(1) * post.unsqueeze(-1)).to(dtype).float()
    expected = torch.zeros_like(x, dtype=torch.float32)
    for h in range(4):
        expected = expected + (
            streams[:, h] if pre is None else pre[:, h : h + 1] * streams[:, h]
        )
    if pre is None:
        expected = expected / 4
    actual = torch.empty_like(x)
    aiter.mhc_post_reduce(actual, x, residual, post.unsqueeze(-1), comb, pre)
    torch.testing.assert_close(
        actual.view(torch.int16), expected.to(dtype).view(torch.int16), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [128, 2048])
@pytest.mark.parametrize("width", [64, 128, 256])
@pytest.mark.parametrize("misaligned", [False, True])
def test_k_smooth_statistics_independent_reference(dtype, rows, width, misaligned):
    sample_rows, min_common = 512, 0.1
    stride = max(1, rows // sample_rows)
    sign = ((torch.arange(rows, device="cuda") // stride) % 2 * 2 - 1).float()
    wide = torch.zeros((1, rows, 5, width), device="cuda", dtype=dtype)
    wide[:, :, 1] = sign[:, None]
    wide[:, :, 2] = 0.3984375 + sign[:, None] / 16
    wide[:, :, 3] = -0.3984375 + sign[:, None] / 16
    if misaligned:
        storage = torch.empty(wide.numel() + 1, device="cuda", dtype=dtype)
        storage[1:].view(wide.shape).copy_(wide)
        wide = storage[1:].view(wide.shape)
    # Keep noncontiguous head/sequence strides while the last dimension is contiguous.
    k = wide[:, :, 1:4]
    sample = k[:, ::stride].float()
    mean = sample.mean(1)
    row_sq = sample.square().sum(-1).mean(1)
    gate = mean.square().sum(-1) > min_common**2 * row_sq
    assert torch.equal(gate, torch.tensor([[False, True, True]], device="cuda"))
    expected = mean * gate.unsqueeze(-1)
    actual = k_smooth_mean(k, sample_rows, min_common)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 193])
@pytest.mark.parametrize("heads", [4, 32])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("nope_first", [False, True])
def test_mla_cache_without_rope_independent_reference(
    dtype, rows, heads, quantized, nope_first
):
    # Include signs and a non-integer BF16 value; raw integer casts cannot pass.
    pattern = torch.tensor([0.3984375, -0.5, 1.0, -1.0], device="cuda", dtype=dtype)
    q_nope = pattern.repeat(rows, heads, 128)
    q_pe = pattern.flip(0).repeat(rows, heads, 16)
    kv_c = pattern.repeat(rows, 1, 128)
    k_pe = pattern.flip(0).repeat(rows, 1, 16)
    out_dtype = aiter.dtypes.fp8 if quantized else dtype
    page, width = 16, 576
    cache = torch.zeros(
        ((rows + page - 1) // page, page, width), device="cuda", dtype=out_dtype
    )
    out = torch.zeros((rows, heads, width), device="cuda", dtype=out_dtype)
    slots = torch.arange(rows, device="cuda", dtype=torch.int64)
    if rows > 1:
        slots[-1] = -1
    k_scale = torch.tensor(0.5, device="cuda", dtype=torch.float32)
    q_scale = torch.tensor(1.0, device="cuda", dtype=torch.float32)
    aiter.fused_qk_concat_and_cache_mla(
        q_nope,
        q_pe,
        kv_c,
        k_pe,
        cache,
        out,
        slots,
        k_scale,
        q_scale,
        nope_first,
        compute_all_q=True,
    )
    q_parts = (q_nope, q_pe) if nope_first else (q_pe, q_nope)
    k_parts = (kv_c, k_pe) if nope_first else (k_pe, kv_c)
    q_ref = torch.cat(q_parts, -1).float()
    k_ref = torch.cat(k_parts, -1).float().squeeze(1)
    if quantized:
        limit = torch.finfo(out_dtype).max
        q_ref = (q_ref / q_scale).clamp(-limit, limit)
        k_ref = (k_ref / k_scale).clamp(-limit, limit)
    cache_ref = torch.zeros_like(cache)
    valid = slots >= 0
    cache_ref.view(-1, width)[slots[valid]] = k_ref[valid].to(out_dtype)
    torch.testing.assert_close(
        out.view(torch.uint8), q_ref.to(out_dtype).view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        cache.view(torch.uint8), cache_ref.view(torch.uint8), rtol=0, atol=0
    )
