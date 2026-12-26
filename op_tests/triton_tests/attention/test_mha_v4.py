# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import itertools

import pytest
import torch

from aiter.ops.mha_v4 import AttentionFormat, AttentionScaleMode, mha_v4, mha_v4_packed
from aiter.ops.mha_v4_quant import quantize_fp8, quantize_fp8_rotated, quantize_int8
from aiter.ops.triton.utils._triton import arch_info

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_info.get_arch() != "gfx1201",
    reason="gfx1201 dense MHA v4",
)
_FORMATS = (AttentionFormat.BF16,) * 3
_MODES = (AttentionScaleMode.NONE,) * 3


def make_inputs(batch, m, n, heads, kv_heads, head_dim=128):
    def rand(seq, h):
        return torch.randn(
            (batch, seq, h, head_dim), dtype=torch.bfloat16, device="cuda"
        )

    return rand(m, heads), rand(n, kv_heads), rand(n, kv_heads)


def test_mha_v4_gfx1201_fused_bf16_long_rows():
    from unittest.mock import patch

    # One key in the final tile. Check both sides of a query tile boundary
    # and the last row against FP32 without building a full score matrix.
    torch.manual_seed(137)
    q, k, v = [
        torch.randn(1, 8193, 1, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]
    v = v.to(torch.float8_e4m3fn)
    rows = [0, 63, 64, 127, 128, 8192]
    scores = (q[0, rows, 0].float() @ k[0, :, 0].float().T) * 128**-0.5
    ref = scores.softmax(-1) @ v[0, :, 0].float()
    unit = torch.ones(1, device="cuda")
    with patch.dict("os.environ", AITER_MHA_V4_FUSED_SOFTMAX="1"):
        out, lse = mha_v4_packed(
            q,
            k,
            v,
            unit,
            unit,
            unit,
            AttentionFormat.BF16,
            AttentionFormat.BF16,
            AttentionFormat.FP8_E4M3,
            AttentionScaleMode.NONE,
            AttentionScaleMode.NONE,
            AttentionScaleMode.F32_PER_TENSOR,
            return_lse=True,
        )
    err = (out[0, rows, 0].float() - ref).norm(dim=-1)
    assert torch.all(err < 0.05 * ref.norm(dim=-1))
    torch.testing.assert_close(lse[0, 0, rows], scores.logsumexp(-1), atol=0.06, rtol=0)


@pytest.mark.parametrize("qk_dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("group", [1, 2])
def test_mha_v4_gfx1201_fused_rollback(qk_dtype, group):
    from unittest.mock import patch

    # With scale 1/D the first query sees logits 0, 20, 24, 44, 48.
    # The peaks at 24 and 48 each cross the 32-bit log2 gate. The last
    # key competes with 64 keys from the preceding tile, so stale sums
    # or unmasked padding have a visible effect on the answer.
    q = torch.ones((1, 3, 2 * group, 128), device="cuda", dtype=torch.float32)
    q[:, 1].zero_()
    q[:, 2].neg_()
    k = torch.zeros((1, 257, 2, 128), device="cuda", dtype=torch.float32)
    for i, level in enumerate((0, 20, 24, 44, 48)):
        k[:, 64 * i : 64 * (i + 1)].fill_(level)
    v = torch.ones_like(k)
    v[:, -1].neg_()
    # Distinct KV heads expose an incorrect GQA head index.
    k[:, :, 1].neg_()
    v[:, :, 1].neg_()
    keys = k.transpose(1, 2).repeat_interleave(group, dim=1)
    values = v.transpose(1, 2).repeat_interleave(group, dim=1)
    score = (q.transpose(1, 2) @ keys.transpose(-2, -1)) / 128
    ref = (score.softmax(-1) @ values).transpose(1, 2)
    unit = torch.ones(1, device="cuda")
    fp8 = AttentionFormat.FP8_E4M3
    fmt = {
        torch.bfloat16: AttentionFormat.BF16,
        torch.float8_e4m3fn: fp8,
        torch.int8: AttentionFormat.INT8,
    }[qk_dtype]
    per_tensor = AttentionScaleMode.F32_PER_TENSOR
    mode = AttentionScaleMode.NONE if qk_dtype == torch.bfloat16 else per_tensor
    with patch.dict("os.environ", AITER_MHA_V4_FUSED_SOFTMAX="1"):
        out, lse = mha_v4_packed(
            q.to(qk_dtype),
            k.to(qk_dtype),
            v.to(torch.float8_e4m3fn),
            unit,
            unit,
            unit,
            fmt,
            fmt,
            fp8,
            mode,
            mode,
            per_tensor,
            softmax_scale=1 / 128,
            return_lse=True,
        )
    torch.testing.assert_close(out.float(), ref, atol=0.04, rtol=0)
    torch.testing.assert_close(lse, score.logsumexp(-1), atol=0.06, rtol=0)


@pytest.mark.parametrize(
    "batch,m,n,hq,hk,head_dim",
    [
        (1, 1, 1, 1, 1, 128),
        (2, 129, 137, 4, 2, 128),
        (1, 64, 256, 16, 1, 128),
        (1, 128, 1024, 8, 8, 128),
        (1, 95, 1025, 4, 2, 128),
        (1, 7, 1000, 2, 2, 128),
        (1, 1, 1, 1, 1, 256),
        (1, 192, 192, 16, 4, 256),
        (2, 129, 137, 4, 2, 256),
        (1, 64, 256, 16, 1, 256),
        (1, 128, 1024, 8, 8, 256),
    ],
)
def test_mha_v4_bf16_dense(batch, m, n, hq, hk, head_dim):
    torch.manual_seed(17)
    q, k, v = make_inputs(batch, m, n, hq, hk, head_dim)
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


@pytest.mark.parametrize("head_dim", [128, 256])
def test_mha_v4_bf16_seqlens_k(head_dim):
    torch.manual_seed(41)
    lengths = [-2, 0, 1, 31, 64, 127, 128, 200]
    q, k, v = make_inputs(len(lengths), 37, 128, 4, 2, head_dim)
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    for b, length in enumerate(lengths):
        k[b, max(length, 0) :] = torch.nan
        v[b, max(length, 0) :] = torch.nan

    def forward(lens):
        return mha_v4(q, k, v, *_FORMATS, seqlens_k=lens, return_lse=True)

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    out, lse = compiled(lens)
    packed = mha_v4_packed(q, k, v, q, k, v, *_FORMATS, *_MODES, seqlens_k=lens)
    torch.testing.assert_close(packed, out, rtol=0, atol=0)
    for b, length in enumerate(lengths):
        if length <= 0:
            assert (out[b] == 0).all()
            assert torch.isneginf(lse[b]).all()
            continue
        keys = k[b, :length].float().transpose(0, 1).repeat_interleave(2, 0)
        values = v[b, :length].float().transpose(0, 1).repeat_interleave(2, 0)
        scores = q[b].float().transpose(0, 1) @ keys.transpose(1, 2) / head_dim**0.5
        ref = (scores.softmax(-1) @ values).transpose(0, 1)
        torch.testing.assert_close(out[b].float(), ref, atol=0.01, rtol=0.01)
        torch.testing.assert_close(lse[b], scores.logsumexp(-1), atol=2e-5, rtol=2e-5)
    empty, logsum = compiled(torch.zeros_like(lens))
    assert (empty == 0).all()
    assert torch.isneginf(logsum).all()


@pytest.mark.parametrize("block", [1, 100, 512])
@pytest.mark.parametrize("dim", [128, 256])
def test_mha_v4_gfx1201_block_causal(block, dim):
    torch.manual_seed(61)
    m, n = 139, 217
    lens = torch.tensor([n, 106, 1, 0], device="cuda", dtype=torch.int32)
    q, k, v = make_inputs(4, m, n, 4, 2, dim)
    kw = {"causal": True, "causal_block": block, "seqlens_k": lens, "return_lse": True}
    out, lse = mha_v4(q, k, v, *_FORMATS, **kw)
    packed, packed_lse = mha_v4_packed(q, k, v, q, k, v, *_FORMATS, *_MODES, **kw)
    torch.testing.assert_close(packed, out)
    torch.testing.assert_close(packed_lse, lse)
    # Compare block numbers directly, including negative query positions.
    pos = torch.arange(m, device=q.device, dtype=torch.int32) + lens[:, None] - m
    col = torch.arange(n, device=q.device, dtype=torch.int32)
    visible = (col // block <= pos[:, :, None] // block) & (col < lens[:, None, None])
    keys = k.float().repeat_interleave(2, dim=2)
    values = v.float().repeat_interleave(2, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), keys) * q.shape[-1] ** -0.5
    scores.masked_fill_(~visible[:, None], -torch.inf)
    weights = scores.softmax(-1).nan_to_num(0.0)
    expected = torch.einsum("bhqk,bkhd->bqhd", weights, values)
    torch.testing.assert_close(out.float(), expected, atol=0.02, rtol=0.01)
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=2e-4, rtol=2e-4)
    assert torch.count_nonzero(out[pos < 0]) == 0


def test_mha_v4_gfx1201_rotation_tail_scale():
    # An impulse in column zero rotates to a constant row. The last
    # partial block sets the scale for every row, including the first.
    x = torch.zeros((1, 17, 1, 128), device="cuda", dtype=torch.bfloat16)
    x[:, 0, :, 0] = 1
    x[:, -1, :, 0] = -4
    codes, scale = quantize_fp8_rotated(x)
    expected = torch.zeros_like(x, dtype=torch.float32)
    expected[:, 0] = 112
    expected[:, -1] = -448
    peak = x[:, -1, 0, 0].abs().float().div(128**0.5).bfloat16()
    torch.testing.assert_close(scale, peak.float() / 448, atol=0, rtol=2e-7)
    torch.testing.assert_close(codes.float(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("splits,causal", [(1, False), (3, False), (3, True)])
@pytest.mark.parametrize("fp8_qk", [False, True])
def test_mha_v4_gfx1201_quantized_qk(splits, causal, fp8_qk):
    torch.manual_seed(356)
    q, k, v = make_inputs(3, 71, 257, 4, 2)
    # Only the first batch has a large common component. The others retain K.
    k[0] += 4
    mean = torch.zeros_like(k[:, 0], dtype=torch.float32)
    mean[0] = k[0].float().mean(0)
    if fp8_qk:
        qi, qs = quantize_fp8_rotated(q)
        ki, ks = quantize_fp8_rotated(k, mean)
        formats = (AttentionFormat.FP8_E4M3,) * 3
    else:
        qi, qs = quantize_int8(q)
        ki, ks = quantize_int8((k.float() - mean[:, None]).bfloat16())
        formats = (AttentionFormat.INT8, AttentionFormat.INT8, AttentionFormat.FP8_E4M3)
    vi, vs = quantize_fp8(v)
    modes = (AttentionScaleMode.F32_PER_TENSOR,) * 3
    lengths = torch.tensor([257, 103, 0], dtype=torch.int32, device=q.device)
    kwargs = {
        "return_lse": True,
        "seqlens_k": lengths,
        "kv_splits": splits,
        "causal": causal,
    }
    out, lse = mha_v4(q, k, v, *formats, **kwargs)

    def packed(qscale, kscale):
        return mha_v4_packed(qi, ki, vi, qscale, kscale, vs, *formats, *modes, **kwargs)

    pre, plse = packed(qs, ks)
    torch.testing.assert_close(out, pre, atol=0, rtol=0)
    scores = torch.einsum(
        "bmhd,bnhd->bhmn", qi.float(), ki.float().repeat_interleave(2, 2)
    ) * (qs * ks * 128**-0.5)
    cols = torch.arange(257, device=q.device, dtype=torch.int32)
    limit = lengths[:, None]
    if causal:
        rows = torch.arange(q.shape[1], device=q.device, dtype=torch.int32)
        limit = limit - q.shape[1] + rows + 1
    scores.masked_fill_(cols >= limit[:, None, :, None], -torch.inf)
    ref = torch.einsum(
        "bhmn,bnhd->bmhd",
        scores.softmax(-1).nan_to_num(0.0),
        vi.float().repeat_interleave(2, 2) * vs,
    )
    correction = (
        torch.einsum(
            "bshd,bhd->bhs", q, mean.bfloat16().repeat_interleave(2, 1)
        ).float()
        * 128**-0.5
    )
    torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(plse, scores.logsumexp(-1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse, plse + correction, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="descale"):
        packed(qs.repeat(2), ks)
    with pytest.raises(ValueError, match="descale"):
        packed(qs, ks.bfloat16())


@pytest.mark.parametrize("splits", [1, 3])
def test_mha_v4_gfx1201_fp8_v(splits):
    torch.manual_seed(26)
    q, k, v = make_inputs(4, 73, 257, 4, 2)
    lengths = torch.tensor([257, 113, 1, 0], dtype=torch.int32, device=q.device)
    formats = (*_FORMATS[:2], AttentionFormat.FP8_E4M3)
    modes = (*_MODES[:2], AttentionScaleMode.F32_PER_TENSOR)
    v8, descale = quantize_fp8(v)
    kwargs = {"return_lse": True, "seqlens_k": lengths, "kv_splits": splits}
    out, lse = mha_v4(q, k, v, *formats, **kwargs)

    def packed(values, scale):
        return mha_v4_packed(q, k, values, q, k, scale, *formats, *modes, **kwargs)

    torch.testing.assert_close(packed(v8, descale), (out, lse), atol=0, rtol=0)
    keys = k.float().repeat_interleave(2, 2)
    scores = torch.einsum("bmhd,bnhd->bhmn", q.float(), keys) * 128**-0.5
    cols = torch.arange(257, device=q.device, dtype=torch.int32)
    scores.masked_fill_(cols >= lengths[:, None, None, None], -torch.inf)
    weights = scores.softmax(-1).nan_to_num(0.0)
    values = (v8.float() * descale).repeat_interleave(2, 2)
    ref = torch.einsum("bhmn,bnhd->bmhd", weights, values)
    torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse, scores.logsumexp(-1), atol=2e-5, rtol=2e-5)
    scaled, unchanged = packed(v8, descale * 2)
    torch.testing.assert_close(scaled, out * 2, atol=0, rtol=0)
    torch.testing.assert_close(unchanged, lse, atol=0, rtol=0)
    with pytest.raises(ValueError, match="descale"):
        packed(v8, descale.repeat(2))
    with pytest.raises(ValueError, match="contiguous V"):
        packed(v, descale)


@pytest.mark.parametrize("dim", [128, 256])
def test_mha_v4_gfx1201_kv_splits(dim):
    torch.manual_seed(13)
    q, k, v = make_inputs(4, 137, 521, 4, 2, dim)
    lens = torch.tensor([521, 93, 1, 0], dtype=torch.int32, device=q.device)
    for causal in (False, True):
        kw = {
            "seqlens_k": lens,
            "causal": causal,
            "causal_block": 100 if causal else 1,
            "return_lse": True,
        }
        expected, ref_lse = mha_v4(q, k, v, *_FORMATS, **kw)
        out, lse = mha_v4(q, k, v, *_FORMATS, kv_splits=3, **kw)
        torch.testing.assert_close(out, expected, atol=0.016, rtol=0.01)
        torch.testing.assert_close(lse, ref_lse, atol=2e-5, rtol=2e-5)
        packed = mha_v4_packed(q, k, v, q, k, v, *_FORMATS, *_MODES, kv_splits=3, **kw)
        torch.testing.assert_close(packed, (out, lse), atol=0, rtol=0)


@pytest.mark.parametrize("causal", [False, True])
def test_mha_v4_gfx1201_thd_splits(causal):
    torch.manual_seed(15)
    q, k, v = (x[0] for x in make_inputs(1, 783, 783, 6, 2, 256))
    cu = torch.tensor([0, 1, 1, 769, 783], dtype=torch.int32, device=q.device)
    kw = {"cu_seqlens": cu, "max_seqlen": 768, "causal": causal, "return_lse": True}
    expected, ref_lse = mha_v4(q, k, v, *_FORMATS, **kw)
    out, lse = mha_v4(q, k, v, *_FORMATS, kv_splits=3, **kw)
    torch.testing.assert_close(out, expected, atol=0.016, rtol=0.01)
    torch.testing.assert_close(lse, ref_lse, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("causal", [False, True])
def test_mha_v4_bf16_thd(causal):
    torch.manual_seed(89)
    q, k, v = (x[0] for x in make_inputs(1, 321, 321, 6, 2, 256))

    def forward(offsets):
        return mha_v4(
            q,
            k,
            v,
            *_FORMATS,
            causal=causal,
            cu_seqlens=offsets,
            max_seqlen=257,
            return_lse=True,
        )

    compiled = torch.compile(forward, fullgraph=True, backend="eager")
    # Keep the same tensors and move only the document boundaries.
    for bounds in ([0, 1, 1, 258, 321], [0, 0, 128, 321, 321]):
        offsets = torch.tensor(bounds, device=q.device, dtype=torch.int32)
        out, lse = compiled(offsets)
        assert out.shape == q.shape and lse.shape == (6, 321)
        dst = torch.empty_like(q)
        assert (
            mha_v4(
                q,
                k,
                v,
                *_FORMATS,
                causal=causal,
                cu_seqlens=offsets,
                max_seqlen=257,
                out=dst,
            )
            is dst
        )
        torch.testing.assert_close(dst, out, atol=0, rtol=0)
        for start, stop in itertools.pairwise(bounds):
            if stop == start:
                continue
            qd, kd, vd = [x[start:stop].transpose(0, 1).float() for x in (q, k, v)]
            scores = qd @ kd.repeat_interleave(3, 0).transpose(1, 2) / 16
            if causal:
                torch.testing.assert_close(
                    out[start], v[start].repeat_interleave(3, 0), atol=0, rtol=0
                )
                future = torch.ones_like(scores, dtype=torch.bool).triu(1)
                scores.masked_fill_(future, -torch.inf)
            ref = scores.softmax(-1) @ vd.repeat_interleave(3, 0)
            torch.testing.assert_close(
                out[start:stop].float(), ref.transpose(0, 1), atol=0.01, rtol=0.01
            )
            torch.testing.assert_close(
                lse[:, start:stop], scores.logsumexp(-1), atol=2e-5, rtol=2e-5
            )


def test_mha_v4_bf16_thd_rejects_invalid_inputs():
    q, k, v = (x[0] for x in make_inputs(1, 16, 16, 6, 2, 256))
    offsets = torch.tensor([0, 16], device=q.device, dtype=torch.int32)

    def run(cu=offsets, **kwargs):
        return mha_v4(q, k, v, *_FORMATS, cu_seqlens=cu, max_seqlen=16, **kwargs)

    with pytest.raises(ValueError, match="cu_seqlens"):
        run(offsets.long())
    with pytest.raises(ValueError, match="cu_seqlens"):
        run(offsets.view(1, 2))
    with pytest.raises(NotImplementedError, match="causal_block"):
        run(causal=True, causal_block=2)
    with pytest.raises(ValueError, match="kv_splits"):
        run(kv_splits=2)
    with pytest.raises(ValueError, match="head dimension 256"):
        mha_v4(
            q[..., :128],
            k[..., :128],
            v[..., :128],
            *_FORMATS,
            cu_seqlens=offsets,
            max_seqlen=16,
        )


def test_mha_v4_bf16_unsupported():
    q, k, v = make_inputs(1, 9, 11, 2, 1)
    with pytest.raises(ValueError, match="kv_splits"):
        mha_v4(q, k, v, *_FORMATS, kv_splits=2)
    with pytest.raises(NotImplementedError, match="gfx1201"):
        mha_v4(
            q,
            k,
            v,
            AttentionFormat.INT8,
            AttentionFormat.INT8,
            AttentionFormat.FP8_E4M3_FNUZ,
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
