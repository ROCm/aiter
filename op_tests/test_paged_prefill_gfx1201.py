# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import pytest
import torch

from aiter.ops.paged_prefill_gfx1201 import (
    paged_prefill_gfx1201,
    paged_prefill_gfx1201_supported,
)
from aiter.ops.unified_attention import unified_attention

HEAD_SIZE = 128


def _arch() -> str:
    if not torch.cuda.is_available():
        return ""
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


pytestmark = pytest.mark.skipif(_arch() != "gfx1201", reason="gfx1201 HIP kernel")


def _make(seqs, num_heads, page, layout, q_dtype, kv_dtype, seed=0):
    torch.manual_seed(seed)
    hq, hkv = num_heads
    qlens = [a for a, _ in seqs]
    klens = [b for _, b in seqs]
    pages = [math.ceil(k / page) for k in klens]
    total = sum(pages) + 2
    perm = torch.randperm(total, device="cuda").int()
    table = torch.zeros(len(seqs), max(pages), dtype=torch.int32, device="cuda")
    start = 0
    for s, n in enumerate(pages):
        table[s, :n] = perm[start : start + n]
        start += n

    def cache():
        if kv_dtype == torch.int8:
            x = torch.randint(
                -32, 32, (total, hkv, page, HEAD_SIZE), device="cuda", dtype=torch.int8
            )
        else:
            x = torch.randn(
                total, hkv, page, HEAD_SIZE, device="cuda", dtype=torch.bfloat16
            )
        if layout == "nhd":
            x = x.transpose(1, 2).contiguous().transpose(1, 2)
        return x.transpose(1, 2)  # [blocks, page, kv_heads, 128] view

    k, v = cache(), cache()
    if q_dtype == torch.int8:
        q = torch.randint(
            -32, 32, (sum(qlens), hq, HEAD_SIZE), device="cuda", dtype=torch.int8
        )
    else:
        q = torch.randn(sum(qlens), hq, HEAD_SIZE, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0] + qlens, dtype=torch.int32, device="cuda").cumsum(
        0, dtype=torch.int32
    )
    lens = torch.tensor(klens, dtype=torch.int32, device="cuda")
    return q, k, v, cu, lens, table, qlens, klens


def _ref(q, k, v, qlens, klens, table, scale):
    """FP32 causal attention (bottom-right aligned) of BF16 inputs, rounded to BF16."""
    page, hkv = k.shape[1], k.shape[2]
    outs, start = [], 0
    for s, (ql, kl) in enumerate(zip(qlens, klens)):
        n = math.ceil(kl / page)
        kk = k[table[s, :n].long()].reshape(-1, hkv, HEAD_SIZE)[:kl].float()
        vv = v[table[s, :n].long()].reshape(-1, hkv, HEAD_SIZE)[:kl].float()
        qq = q[start : start + ql].float()
        rep = qq.shape[1] // hkv
        kk, vv = kk.repeat_interleave(rep, 1), vv.repeat_interleave(rep, 1)
        att = torch.einsum("qhd,khd->hqk", qq, kk) * scale
        mask = torch.triu(
            torch.ones(ql, kl, device="cuda"), diagonal=kl - ql + 1
        ).bool()
        att.masked_fill_(mask, float("-inf"))
        outs.append(torch.einsum("hqk,khd->qhd", torch.softmax(att, -1), vv))
        start += ql
    return torch.cat(outs).to(torch.bfloat16)


@pytest.mark.parametrize(
    "seqs",
    [
        [(300, 500)],
        [(128, 128)],
        [(1, 700)],
        [(200, 1000), (77, 77), (513, 2048)],
        [(1000, 1000)],
    ],
)
@pytest.mark.parametrize("num_heads", [(80, 8), (16, 16)])
@pytest.mark.parametrize("page", [64, 512])
@pytest.mark.parametrize("layout", ["hnd", "nhd"])
@torch.inference_mode()
def test_paged_prefill_gfx1201_bf16(seqs, num_heads, page, layout):
    q, k, v, cu, lens, table, qlens, klens = _make(
        seqs, num_heads, page, layout, torch.bfloat16, torch.bfloat16
    )
    scale = HEAD_SIZE**-0.5
    out = torch.full_like(q, float("nan"))
    paged_prefill_gfx1201(q, k, v, cu, lens, table, out)
    ref = _ref(q, k, v, qlens, klens, table, scale)
    torch.testing.assert_close(out.float(), ref.float(), atol=1.5e-2, rtol=1e-2)
    # the router's hip backend runs the same kernel
    out2 = torch.empty_like(q)
    unified_attention(
        q,
        k,
        v,
        out2,
        cu,
        max(qlens),
        lens,
        max(klens),
        scale,
        True,
        (-1, -1),
        table,
        0.0,
        None,
        None,
        None,
        backend="hip",
    )
    assert torch.equal(out, out2)


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.int8])
@pytest.mark.parametrize("seqs", [[(300, 500)], [(129, 4000)], [(77, 77), (333, 1000)]])
@torch.inference_mode()
def test_paged_prefill_gfx1201_int8(q_dtype, seqs):
    q, k, v, cu, lens, table, qlens, klens = _make(
        seqs, (80, 8), 512, "hnd", q_dtype, torch.int8
    )
    k_scale = torch.rand(8, HEAD_SIZE, device="cuda") + 0.5
    v_scale = torch.rand(8, HEAD_SIZE, device="cuda") + 0.5
    q_scale = 0.035 if q_dtype == torch.int8 else None
    out = paged_prefill_gfx1201(
        q, k, v, cu, lens, table, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
    )
    # the adapter's conversion: bf16(x * scale), q: bf16(q * q_scale)
    kb = (k * k_scale[None, None]).bfloat16()
    vb = (v * v_scale[None, None]).bfloat16()
    qb = (q * q_scale).bfloat16() if q_dtype == torch.int8 else q
    ref = _ref(qb, kb, vb, qlens, klens, table, HEAD_SIZE**-0.5)
    # 1-byte inputs: the tolerance branch of test_unified_attention for 1-byte q/kv
    torch.testing.assert_close(out.float(), ref.float(), atol=1.5e-1, rtol=1.5e-1)
    out_bf16 = paged_prefill_gfx1201(qb, kb, vb, cu, lens, table)
    assert torch.equal(out, out_bf16)


def test_paged_prefill_gfx1201_rejects_unsupported():
    q = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.bfloat16)
    assert not paged_prefill_gfx1201_supported(q, k, k)
    q = torch.randn(4, 8, HEAD_SIZE, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 48, 8, HEAD_SIZE, device="cuda", dtype=torch.bfloat16)
    assert not paged_prefill_gfx1201_supported(q, k, k)
    assert not paged_prefill_gfx1201_supported(q, k, k, window_size=(16, 0))
