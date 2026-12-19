# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.mha_v4 import AttentionFormat, AttentionScaleMode, mha_v4, mha_v4_packed
from aiter.ops.triton.utils._triton import arch_info

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_info.get_arch() != "gfx1201",
    reason="gfx1201 dense MHA v4",
)
_FORMATS = (AttentionFormat.BF16,) * 3
_MODES = (AttentionScaleMode.NONE,) * 3


def make_inputs(batch, m, n, heads, kv_heads):
    def rand(seq, h):
        return torch.randn((batch, seq, h, 128), dtype=torch.bfloat16, device="cuda")

    return rand(m, heads), rand(n, kv_heads), rand(n, kv_heads)


@pytest.mark.parametrize(
    "batch,m,n,hq,hk",
    [
        (1, 1, 1, 1, 1),
        (2, 129, 137, 4, 2),
        (1, 64, 256, 16, 1),
        (1, 128, 1024, 8, 8),
        (1, 95, 1025, 4, 2),
        (1, 7, 1000, 2, 2),
    ],
)
def test_mha_v4_bf16_dense(batch, m, n, hq, hk):
    torch.manual_seed(17)
    q, k, v = make_inputs(batch, m, n, hq, hk)
    dst = torch.empty_like(q)
    lse_dst = torch.empty((batch, hq, m), device=q.device, dtype=torch.float32)
    scale = 0.125
    out, lse = mha_v4(q, k, v, *_FORMATS, softmax_scale=scale, out=dst, return_lse=True)
    assert out is dst
    packed, plse = mha_v4_packed(
        q,
        k,
        v,
        q,
        k,
        v,
        *_FORMATS,
        *_MODES,
        softmax_scale=scale,
        lse=lse_dst,
        return_lse=True,
    )
    assert plse is lse_dst
    torch.testing.assert_close(packed, out, atol=0, rtol=0)
    torch.testing.assert_close(plse, lse, atol=0, rtol=0)

    def kv(t):
        return t.float().transpose(1, 2).repeat_interleave(hq // hk, 1)

    scores = q.float().transpose(1, 2) @ kv(k).transpose(-1, -2) * scale
    ref = (scores.softmax(-1) @ kv(v)).transpose(1, 2)
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(mha_v4(q, k, v, *_FORMATS, softmax_scale=scale), out)


def test_mha_v4_bf16_compile():
    q, k, v = make_inputs(1, 95, 139, 4, 2)

    def forward(q, k, v):
        return mha_v4(q, k, v, *_FORMATS, return_lse=True)

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(q, k, v), forward(q, k, v))


def test_mha_v4_bf16_unsupported():
    q, k, v = make_inputs(1, 9, 11, 2, 1)
    with pytest.raises(NotImplementedError, match="dense noncausal"):
        mha_v4(q, k, v, *_FORMATS, causal=True)
    with pytest.raises(NotImplementedError, match="dense noncausal"):
        mha_v4(q, k, v, *_FORMATS, kv_splits=2)
    with pytest.raises(NotImplementedError, match="dense noncausal"):
        mha_v4(
            q,
            k,
            v,
            AttentionFormat.INT8,
            AttentionFormat.INT8,
            AttentionFormat.FP8_E4M3,
        )
    with pytest.raises(ValueError, match="LSE"):
        mha_v4_packed(
            q,
            k,
            v,
            q,
            k,
            v,
            *_FORMATS,
            *_MODES,
            return_lse=True,
            lse=torch.empty_like(q),
        )
