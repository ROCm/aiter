# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Explicit GPU correctness tests for the private experimental paged MHA backend."""

import pytest
import torch

from aiter import dtypes
from aiter.jit.core import is_experimental_enabled
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.mha import _muse_mha_fp8_paged


def _reference(q_bhsd, k, v, page_table, kv_len, scales, window_size):
    q_scale, k_scale, v_scale, softmax_scale = scales
    q_len = q_bhsd.shape[2]
    q_positions = torch.arange(kv_len - q_len, kv_len, device=q_bhsd.device)
    k_positions = torch.arange(kv_len, device=q_bhsd.device)
    valid = k_positions[None, :] <= q_positions[:, None]
    if window_size:
        valid &= k_positions[None, :] > q_positions[:, None] - window_size
    outs, lses = [], []
    for b in range(q_bhsd.shape[0]):
        pages = page_table[b].long()
        logical_k = k.float()[pages].permute(1, 0, 2, 3).reshape(16, -1, 64)
        logical_v = v.float()[pages].permute(1, 0, 2, 3).reshape(16, -1, 64)
        keys = logical_k[:, :kv_len].repeat_interleave(8, dim=0)
        values = logical_v[:, :kv_len].repeat_interleave(8, dim=0)
        scores = torch.matmul(q_bhsd[b].float(), keys.transpose(-1, -2))
        scores *= q_scale * k_scale * softmax_scale
        scores = scores.masked_fill(~valid, -float("inf"))
        lses.append(torch.logsumexp(scores, dim=-1))
        outs.append(torch.matmul(torch.softmax(scores, dim=-1), values) * v_scale)
    return torch.stack(outs).transpose(1, 2), torch.stack(lses)


# Every row of these shapes sees at least 65 keys. Rows with only a few keys
# (the first positions of a first prefill) exceed the strict output tolerance
# because P is quantized to FP8 before the PV product.
@pytest.mark.parametrize(
    "batch,q_len,kv_len,window_size",
    [
        (1, 2, 129, 0),
        (1, 256, 2048, 0),
        (1, 256, 2048, 2048),
        (1, 256, 2304, 2048),
        (1, 2, 2049, 2048),
        (1, 63, 2304, 2048),
        (1, 129, 2304, 2048),
        (2, 256, 2304, 2048),
        (1, 512, 8192, 2048),
        (1, 512, 1024, 0),
        (1, 1000, 3000, 0),
        (1, 300, 4400, 1000),
        (2, 1300, 5000, 2048),
        (4, 1024, 4096, 2048),
    ],
)
def test_muse_paged_mha(batch, q_len, kv_len, window_size):
    if not is_experimental_enabled():
        pytest.skip("set AITER_ENABLE_EXPERIMENTAL=1 to test this path")
    if not torch.cuda.is_available() or get_gfx() != "gfx1250":
        pytest.skip("requires a supported gfx1250 GPU")

    generator = torch.Generator(device="cuda").manual_seed(20261210)
    pages = (kv_len + 255) // 256
    pool = batch * pages
    q_bhsd = (
        torch.randn((batch, 128, q_len, 64), device="cuda", generator=generator) * 0.5
    ).to(dtypes.fp8)
    q = q_bhsd.transpose(1, 2)
    k = (
        torch.randn((pool, 16, 256, 64), device="cuda", generator=generator) * 0.5
    ).to(dtypes.fp8)
    v = (
        torch.randn((pool, 16, 256, 64), device="cuda", generator=generator) * 0.5
    ).to(dtypes.fp8)
    page_table = (
        torch.randperm(pool, device="cuda", generator=generator)
        .to(torch.int32)
        .view(batch, pages)
    )
    scales = (0.5, 2.0, 1.5, 0.125)

    out, lse = _muse_mha_fp8_paged(
        q, k, v, page_table, kv_len, *scales, window_size=window_size
    )
    expected, expected_lse = _reference(
        q_bhsd, k, v, page_table, kv_len, scales, window_size
    )

    torch.testing.assert_close(out.float(), expected, rtol=0.03, atol=0.025)
    torch.testing.assert_close(lse, expected_lse, rtol=0.005, atol=0.01)

    # Relaunches must be bitwise stable.
    for _ in range(20):
        out2, lse2 = _muse_mha_fp8_paged(
            q, k, v, page_table, kv_len, *scales, window_size=window_size
        )
        assert torch.equal(out2.view(torch.int16), out.view(torch.int16))
        assert torch.equal(lse2, lse)
