# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from unittest.mock import patch

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime_for_device
from aiter.ops.paged_prefill_gfx1201 import (
    paged_prefill_gfx1201,
    paged_prefill_gfx1201_supported,
)
from aiter.ops.unified_attention import unified_attention

HEAD_SIZE = 128

pytestmark = pytest.mark.skipif(
    torch.version.hip is None
    or not torch.cuda.is_available()
    or get_gfx_runtime_for_device() != "gfx1201",
    reason="gfx1201 HIP kernel",
)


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
@pytest.mark.parametrize("page", [32, 64, 512])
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
@pytest.mark.parametrize("page", [32, 512])
@torch.inference_mode()
def test_paged_prefill_gfx1201_int8(q_dtype, seqs, page):
    q, k, v, cu, lens, table, qlens, klens = _make(
        seqs, (80, 8), page, "hnd", q_dtype, torch.int8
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


@pytest.mark.parametrize(
    "layout", ["nhd", "mixed", "gapped", "different_gaps", "padded"]
)
@torch.inference_mode()
def test_paged_prefill_gfx1201_int8_layout(layout):
    query, key, value, cu, lens, table, _, _ = _make(
        [(17, 130), (3, 65)], (8, 2), 64, "hnd", torch.bfloat16, torch.int8
    )
    if layout == "nhd":
        key, value = key.contiguous(), value.contiguous()
    elif layout == "mixed":
        key = key.contiguous()
    elif layout in ("gapped", "different_gaps"):
        key = key.repeat_interleave(2, dim=0)[::2]
        step = 2 if layout == "gapped" else 3
        value = value.repeat_interleave(step, dim=0)[1::step]
    else:
        value = torch.nn.functional.pad(value, (1, 2))[..., 1:-2]
    k_scale = torch.rand(2, HEAD_SIZE, device="cuda") + 0.5
    v_scale = torch.rand_like(k_scale) + 0.5
    assert paged_prefill_gfx1201_supported(query, key, value)
    actual = paged_prefill_gfx1201(
        query, key, value, cu, lens, table, k_scale=k_scale, v_scale=v_scale
    )
    expected = paged_prefill_gfx1201(
        query, (key * k_scale).bfloat16(), (value * v_scale).bfloat16(), cu, lens, table
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("misaligned", ["key", "value"])
def test_paged_prefill_gfx1201_page_alignment(misaligned, monkeypatch):
    query, key, value, cu, lens, table, _, _ = _make(
        [(2, 65)], (8, 1), 64, "nhd", torch.bfloat16, torch.bfloat16
    )
    page = key.stride(0)
    aligned = key.new_empty_strided(key.shape, (page + 8, *key.stride()[1:]))
    assert paged_prefill_gfx1201_supported(query, aligned, value)
    odd = key.new_empty_strided(key.shape, (page + 1, *key.stride()[1:]))
    if misaligned == "key":
        key = odd
    else:
        value = odd
    assert not paged_prefill_gfx1201_supported(query, key, value)
    with pytest.raises(ValueError, match="layout"):
        paged_prefill_gfx1201(query, key, value, cu, lens, table)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_HIP", "1")
    args = (query, key, value, torch.empty_like(query), cu, 2, lens, 65)
    with patch(
        "aiter.ops.triton.attention.unified_attention.unified_attention"
    ) as fallback:
        result = unified_attention(
            *args, HEAD_SIZE**-0.5, True, (-1, -1), table, 0.0, None, None, None
        )
        assert result is fallback.return_value
        fallback.assert_called_once()


@pytest.mark.parametrize("index", range(4), ids=["q", "k", "v", "out"])
@pytest.mark.parametrize(
    "width,offset,step", [(136, 0, 1), (129, 0, 1), (136, 1, 1), (256, 0, 2)]
)
def test_paged_prefill_gfx1201_layout_routing(index, width, offset, step, monkeypatch):
    query, key, value, cu, lens, table, _, _ = _make(
        [(1, 1)], (8, 8), 64, "nhd", torch.bfloat16, torch.bfloat16
    )
    tensors = [query, key, value, torch.empty_like(query)]
    original = tensors[index]
    padded = original.new_empty((*original.shape[:-1], width))
    tensors[index] = padded[..., offset : offset + HEAD_SIZE * step : step]
    query, key, value, out = tensors
    args = (*tensors, cu, 1, lens, 1, HEAD_SIZE**-0.5, True, (-1, -1), table)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_HIP", "1")
    monkeypatch.setenv("AITER_UNIFIED_ATTN_PA_DECODE", "0")
    supported = paged_prefill_gfx1201_supported(query, key, value, out=out)
    module = "aiter.ops.paged_prefill_gfx1201"
    with patch(f"{module}._paged_prefill_gfx1201_fwd") as launch, patch(
        "aiter.ops.triton.attention.unified_attention.unified_attention"
    ) as fallback:
        result = unified_attention(*args, 0.0, None, None, None)
        if (width, offset, step) == (136, 0, 1):
            assert supported and result is out
            launch.assert_called_once()
            fallback.assert_not_called()
        else:
            assert not supported and result is fallback.return_value
            fallback.assert_called_once()
            with pytest.raises(RuntimeError, match="HIP"):
                unified_attention(*args, 0.0, None, None, None, backend="hip")
            with pytest.raises(ValueError, match="layout"):
                paged_prefill_gfx1201(query, key, value, cu, lens, table, out)
            launch.assert_not_called()


def test_paged_prefill_gfx1201_bidirectional_query_block(monkeypatch):
    query, key, value, cu, lens, table, _, _ = _make(
        [(2, 2)], (8, 8), 64, "nhd", torch.bfloat16, torch.bfloat16
    )
    query.zero_()
    key.zero_()
    value.zero_()
    value[:, 1] = 2
    out = torch.empty_like(query)
    scale = HEAD_SIZE**-0.5
    args = (query, key, value, out, cu, 2, lens, 2, scale, True, (-1, -1), table)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_HIP", "1")
    unified_attention(*args, 0.0, None, None, None, bidirectional_query_block=True)
    assert torch.equal(out, torch.ones_like(out))
    with pytest.raises(RuntimeError, match="HIP"):
        unified_attention(
            *args, 0.0, None, None, None, backend="hip", bidirectional_query_block=True
        )


@pytest.mark.parametrize("scale", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_paged_prefill_gfx1201_invalid_scale(scale, monkeypatch):
    q, k, v, cu, lens, table, _, _ = _make(
        [(1, 1)], (8, 8), 64, "hnd", torch.bfloat16, torch.bfloat16
    )
    assert paged_prefill_gfx1201_supported(q, k, v)
    with pytest.raises(ValueError, match="scale"):
        paged_prefill_gfx1201(q, k, v, cu, lens, table, softmax_scale=scale)
    assert not paged_prefill_gfx1201_supported(q, k, v, softmax_scale=scale)

    options = {
        "softmax_scale": scale,
        "causal": True,
        "window_size": (-1, -1),
        "block_table": table,
        "softcap": 0.0,
        "q_descale": None,
        "k_descale": None,
        "v_descale": None,
    }
    args = (q, k, v, torch.empty_like(q), cu, 1, lens, 1)
    with pytest.raises(RuntimeError, match="softmax_scale"):
        unified_attention(*args, backend="hip", **options)

    monkeypatch.setenv("AITER_UNIFIED_ATTN_HIP", "1")
    monkeypatch.setenv("AITER_UNIFIED_ATTN_PA_DECODE", "0")
    with patch(
        "aiter.ops.triton.attention.unified_attention.unified_attention"
    ) as fallback:
        assert unified_attention(*args, **options) is fallback.return_value
        fallback.assert_called_once()


@pytest.mark.parametrize(
    "name",
    [
        "cu_seqlens_q",
        "seqused_k",
        "block_table",
        "out",
        "k_cache",
        "v_cache",
        "k_scale",
        "v_scale",
    ],
)
@pytest.mark.parametrize("other_gpu", [False, True], ids=["cpu", "other_gpu"])
def test_paged_prefill_gfx1201_wrong_device(name, other_gpu):
    if other_gpu and torch.cuda.device_count() < 2:
        pytest.skip("requires a second GPU")
    q, k, v, cu, lens, table, _, _ = _make(
        [(1, 1)], (8, 8), 64, "hnd", torch.bfloat16, torch.int8
    )
    tensors = {
        "k_cache": k,
        "v_cache": v,
        "cu_seqlens_q": cu,
        "seqused_k": lens,
        "block_table": table,
        "out": torch.empty_like(q),
        "k_scale": torch.ones(8, HEAD_SIZE, device=q.device),
        "v_scale": torch.ones(8, HEAD_SIZE, device=q.device),
    }
    device = (
        torch.device("cuda", 1 if q.device.index == 0 else 0) if other_gpu else "cpu"
    )
    tensors[name] = tensors[name].to(device)
    if name in ("k_cache", "v_cache"):
        assert not paged_prefill_gfx1201_supported(
            q, tensors["k_cache"], tensors["v_cache"]
        )
    module = "aiter.ops.paged_prefill_gfx1201"
    with patch(f"{module}._paged_prefill_gfx1201_dequant_kv") as dequant, patch(
        f"{module}._paged_prefill_gfx1201_fwd"
    ) as forward:
        with pytest.raises(ValueError, match="device"):
            paged_prefill_gfx1201(q, **tensors)
        dequant.assert_not_called()
        forward.assert_not_called()


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.int8])
def test_paged_prefill_gfx1201_int64_offsets(q_dtype, monkeypatch):
    query, key, value, cu, lens, table, qlens, klens = _make(
        [(129, 201), (3, 130), (129, 180)], (8, 2), 64, "hnd", q_dtype, torch.bfloat16
    )
    options = {"q_scale": 0.035} if q_dtype == torch.int8 else {}
    expected = paged_prefill_gfx1201(query, key, value, cu, lens, table, **options)
    padded = torch.nn.functional.pad(table, (0, 1))[:, :-1]
    wide = cu.long()
    actual = paged_prefill_gfx1201(query, key, value, wide, lens, padded, **options)
    assert torch.equal(actual, expected)
    if q_dtype == torch.bfloat16:
        monkeypatch.setenv("AITER_UNIFIED_ATTN_HIP", "1")
        out = torch.empty_like(query)
        args = (query, key, value, out, wide, max(qlens), lens, max(klens))
        with patch(
            "aiter.ops.triton.attention.unified_attention.unified_attention"
        ) as fallback:
            for backend in (None, "hip"):
                out.fill_(float("nan"))
                result = unified_attention(
                    *args,
                    HEAD_SIZE**-0.5,
                    True,
                    (-1, -1),
                    padded,
                    0.0,
                    None,
                    None,
                    None,
                    backend=backend,
                )
                assert result is out and torch.equal(out, expected)
            fallback.assert_not_called()


@pytest.mark.parametrize(
    "name,layout",
    [
        ("cu_seqlens_q", "strided"),
        ("seqused_k", "strided"),
        ("cu_seqlens_q", "rank2"),
        ("seqused_k", "rank2"),
        ("cu_seqlens_q", "short"),
        ("cu_seqlens_q", "float"),
        ("cu_seqlens_q", "cpu"),
        ("seqused_k", "int64"),
        ("block_table", "int64"),
        ("block_table", "rank1"),
        ("block_table", "short"),
        ("block_table", "strided"),
    ],
)
def test_paged_prefill_gfx1201_invalid_metadata(name, layout, monkeypatch):
    q, k, v, cu, lens, table, _, _ = _make(
        [(3, 130), (2, 100)], (8, 8), 64, "hnd", torch.bfloat16, torch.int8
    )
    metadata = {"cu_seqlens_q": cu, "seqused_k": lens, "block_table": table}
    tensor = metadata[name]
    if layout == "strided":
        metadata[name] = torch.stack((tensor, tensor), dim=-1)[..., 0]
        assert not metadata[name].is_contiguous()
    elif layout == "rank2":
        metadata[name] = tensor.unsqueeze(1)
    elif layout == "rank1":
        metadata[name] = tensor.flatten()
    elif layout == "float":
        metadata[name] = tensor.float()
    elif layout == "int64":
        metadata[name] = tensor.long()
    elif layout == "cpu":
        metadata[name] = tensor.cpu()
    else:
        metadata[name] = tensor[:-1]
    scale = torch.ones(8, HEAD_SIZE, device=q.device)
    module = "aiter.ops.paged_prefill_gfx1201"
    with patch(f"{module}._paged_prefill_gfx1201_dequant_kv") as dequant, patch(
        f"{module}._paged_prefill_gfx1201_fwd"
    ) as forward:
        with pytest.raises(ValueError, match=name):
            paged_prefill_gfx1201(q, k, v, **metadata, k_scale=scale, v_scale=scale)
        monkeypatch.setenv("AITER_UNIFIED_ATTN_HIP", "1")
        args = (q, k.bfloat16(), v.bfloat16(), torch.empty_like(q))
        lengths = (metadata["cu_seqlens_q"], 3, metadata["seqused_k"], 130)
        mask = (HEAD_SIZE**-0.5, True, (-1, -1), metadata["block_table"])
        with patch(
            "aiter.ops.triton.attention.unified_attention.unified_attention"
        ) as fallback:
            result = unified_attention(*args, *lengths, *mask, 0.0, None, None, None)
            assert result is fallback.return_value
            with pytest.raises(RuntimeError, match="HIP"):
                unified_attention(
                    *args, *lengths, *mask, 0.0, None, None, None, backend="hip"
                )
            fallback.assert_called_once()
        dequant.assert_not_called()
        forward.assert_not_called()


def test_paged_prefill_gfx1201_rejects_unsupported():
    q = torch.randn(4, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.bfloat16)
    assert not paged_prefill_gfx1201_supported(q, k, k)
    q = torch.randn(4, 8, HEAD_SIZE, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 48, 8, HEAD_SIZE, device="cuda", dtype=torch.bfloat16)
    assert not paged_prefill_gfx1201_supported(q, k, k)
    assert not paged_prefill_gfx1201_supported(q, k[:, :16], k[:, :16])
    assert not paged_prefill_gfx1201_supported(q, k, k, window_size=(16, 0))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
