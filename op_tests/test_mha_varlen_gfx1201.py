# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1201 HIP forward behind flash_attn_varlen_func: packed BF16, head size 128."""

from itertools import accumulate
from unittest.mock import patch

import pytest
import torch

from aiter.ops import mha as mha_ops
from aiter.ops.mha import flash_attn_varlen_func

HEAD_SIZE = 128

pytestmark = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or mha_ops._FMHA_ARCH != "gfx1201",
    reason="gfx1201 HIP kernel",
)

# (query lengths, key lengths, query heads, KV heads): single tokens, lengths on both
# sides of the 16-key step, the 32-key tile and the 128-row workgroup, group ratios that
# do not divide a tile, sequences without queries or keys, and more queries than keys.
SHAPES = [
    ([1], [1], 8, 1),
    ([1, 2, 8, 1], [64, 2, 40, 1], 8, 8),
    ([16], [7], 16, 16),
    ([25, 26, 12, 16], [9, 7, 15, 4], 48, 8),
    ([17, 31, 129], [15, 33, 127], 4, 2),
    ([33], [47], 5, 1),
    ([128, 96, 300], [256, 0, 128], 8, 8),
    ([256, 0, 256], [256, 256, 256], 8, 2),
    ([1024, 8], [1, 8], 2, 1),
    ([1, 5, 150, 13], [129, 500, 348, 137], 10, 2),
]
# 0: chosen by the launcher; 1: eight-wave workgroups; 2-5: 16-row workgroups whose
# 1, 2, 4 or 8 waves split the keys
KERNELS = [0, 1, 2, 3, 4, 5]


def _inputs(q_lens, k_lens, hq, hkv, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(tokens, heads):
        return torch.randn(
            tokens, heads, HEAD_SIZE, generator=g, device="cuda", dtype=torch.float32
        ).bfloat16()

    def offsets(lengths):
        return torch.tensor(
            list(accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda"
        )

    q = rnd(sum(q_lens), hq)
    k = rnd(sum(k_lens), hkv)
    v = rnd(sum(k_lens), hkv)
    return q, k, v, offsets(q_lens), offsets(k_lens)


def _reference(q, k, v, q_lens, k_lens, causal, scale, upcast):
    """attention_ref per sequence: FP32 (upcast) or all-BF16 with the scale applied to K.

    The causal mask is aligned to the bottom right; rows that see no key are zero."""
    hq, hkv = q.shape[1], k.shape[1]
    out = torch.zeros_like(q)
    q0 = k0 = 0
    for sq, sk in zip(q_lens, k_lens):
        if sq and sk:
            qb = q[q0 : q0 + sq].transpose(0, 1)
            kb = k[k0 : k0 + sk].transpose(0, 1).repeat_interleave(hq // hkv, 0)
            vb = v[k0 : k0 + sk].transpose(0, 1).repeat_interleave(hq // hkv, 0)
            if upcast:
                scores = torch.einsum("htd,hsd->hts", qb.float() * scale, kb.float())
                vb = vb.float()
            else:
                scores = torch.einsum("htd,hsd->hts", qb, kb * scale)
            if causal:
                row = torch.arange(sq, device=q.device).view(-1, 1)
                col = torch.arange(sk, device=q.device).view(1, -1)
                mask = col > row + (sk - sq)
                scores.masked_fill_(mask, float("-inf"))
            attention = torch.softmax(scores, dim=-1)
            if causal:
                attention = attention.masked_fill(mask.all(-1, keepdim=True), 0.0)
            y = torch.einsum("hts,hsd->htd", attention, vb)
            out[q0 : q0 + sq] = y.transpose(0, 1).to(q.dtype)
        q0 += sq
        k0 += sk
    return out


def _assert_matches(out, q, k, v, q_lens, k_lens, causal, scale=HEAD_SIZE**-0.5):
    """The forward assertion of test_mha_varlen.py::test_flash_attn_varlen_func."""
    out_ref = _reference(q, k, v, q_lens, k_lens, causal, scale, upcast=True)
    out_pt = _reference(q, k, v, q_lens, k_lens, causal, scale, upcast=False)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    diff = (out.float() - out_ref.float()).abs()
    ref_diff = (out_pt.float() - out_ref.float()).abs()
    if not diff.numel():
        return
    tol = max(4 * ref_diff.max().item(), 0.01)
    assert diff.max().item() <= tol, f"forward diff {diff.max().item()} exceeds {tol}"
    assert diff.double().mean().item() <= ref_diff.double().mean().item()


def _forward(q, k, v, cu_q, cu_k, q_lens, k_lens, kernel, **options):
    with patch.object(mha_ops, "_GFX1201_VARLEN_KERNEL", kernel):
        return flash_attn_varlen_func(
            q, k, v, cu_q, cu_k, max(q_lens), max(k_lens), **options
        )


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"q{s[0]}k{s[1]}h{s[2]}_{s[3]}")
def test_varlen_fwd_gfx1201(shape, causal, kernel):
    q_lens, k_lens, hq, hkv = shape
    q, k, v, cu_q, cu_k = _inputs(q_lens, k_lens, hq, hkv)
    with patch.object(
        mha_ops, "_mha_varlen_fwd_gfx1201", wraps=mha_ops._mha_varlen_fwd_gfx1201
    ) as hip:
        out = _forward(q, k, v, cu_q, cu_k, q_lens, k_lens, kernel, causal=causal)
    assert hip.call_count == 1
    _assert_matches(out, q, k, v, q_lens, k_lens, causal)


@pytest.mark.parametrize("kernel", [1, 2, 5])
@pytest.mark.parametrize("causal", [False, True])
def test_varlen_fwd_gfx1201_scale_and_out(causal, kernel):
    q_lens, k_lens, hq, hkv = [70, 129], [200, 65], 6, 3
    q, k, v, cu_q, cu_k = _inputs(q_lens, k_lens, hq, hkv, seed=1)
    out = torch.full_like(q, float("nan"))
    result = _forward(
        q,
        k,
        v,
        cu_q,
        cu_k,
        q_lens,
        k_lens,
        kernel,
        causal=causal,
        softmax_scale=0.05,
        out=out,
    )
    assert result is out
    _assert_matches(out, q, k, v, q_lens, k_lens, causal, scale=0.05)


def test_varlen_fwd_gfx1201_keeps_other_calls():
    """Calls outside the packed BF16 head-size-128 inference subset keep their dispatch."""
    q_lens, k_lens = [9, 20], [31, 17]
    q, k, v, cu_q, cu_k = _inputs(q_lens, k_lens, 4, 2)
    supported = mha_ops._gfx1201_varlen_fwd_supported
    assert supported(q, k, v, cu_q, cu_k, None)
    assert not supported(q.half(), k.half(), v.half(), cu_q, cu_k, None)
    assert not supported(q[..., :64], k[..., :64], v[..., :64], cu_q, cu_k, None)
    assert not supported(q, k, v, cu_q.long(), cu_k.long(), None)
    assert not supported(q, k[:, :1], v, cu_q, cu_k, None)
    assert not supported(q, k, v, cu_q, cu_k, torch.empty_like(q)[:, :, ::2])
    strided = torch.randn(
        q.shape[0], 8, HEAD_SIZE, device="cuda", dtype=torch.bfloat16
    )[:, ::2]
    assert not supported(strided, k, v, cu_q, cu_k, None)

    out = flash_attn_varlen_func(q, k, v, cu_q, cu_k, max(q_lens), max(k_lens))
    with patch.object(
        mha_ops, "_mha_varlen_fwd_gfx1201", wraps=mha_ops._mha_varlen_fwd_gfx1201
    ) as hip:
        out_lse, lse = flash_attn_varlen_func(
            q, k, v, cu_q, cu_k, max(q_lens), max(k_lens), return_lse=True
        )
    assert hip.call_count == 0
    assert lse.shape[-1] == sum(q_lens)
    torch.testing.assert_close(out, out_lse, atol=2e-2, rtol=2e-2)
