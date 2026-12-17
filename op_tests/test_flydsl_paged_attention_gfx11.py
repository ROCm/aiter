# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx11 paged attention (the vLLM unified_attention form) on the FlyDSL kernels:
``flydsl_unified_attention_gfx11`` against an fp32 reference that gathers the
keys through the block table, over prefills, chunks over a longer prefix, mixed
prefill + decode batches, speculative decode and pure decode batches (the
decode rows take the segmented path and the FlyDSL merge)."""

import pytest
import torch

try:
    from aiter.ops.flydsl import paged_attention_gfx11 as pa
except Exception:  # noqa: BLE001  FlyDSL / aiter import problems surface as skips
    pa = None


def _arch() -> str:
    if not torch.cuda.is_available():
        return ""
    return torch.cuda.get_device_properties(0).gcnArchName.lower().split(":")[0]


_gfx11_only = pytest.mark.skipif(
    pa is None or not _arch().startswith(("gfx110", "gfx115")),
    reason="FlyDSL gfx11 paged attention runs on gfx110x / gfx115x",
)


def _ref_paged(query, k_cache, v_cache, cu, sk, bt, scale, v_scale=1.0):
    """fp32 reference: per sequence, gather the cache rows through the block
    table, bottom-right causal mask, softmax, PV; a row without keys gives 0."""
    total, H, D = query.shape
    HKV = k_cache.shape[2]
    page = k_cache.shape[1]
    G = H // HKV
    k_rows = k_cache.reshape(-1, HKV, D)  # copies a strided cache
    v_rows = v_cache.reshape(-1, HKV, D)
    out = torch.zeros(total, H, D, dtype=torch.float32, device=query.device)
    for b in range(sk.numel()):
        q0, q1 = cu[b].item(), cu[b + 1].item()
        kv = sk[b].item()
        if q1 == q0 or kv == 0:
            continue
        t = torch.arange(kv, device=query.device)
        rows = bt[b, t // page].long() * page + (t % page)
        k = k_rows[rows].float().repeat_interleave(G, dim=1)
        v = v_rows[rows].float().repeat_interleave(G, dim=1)
        q = query[q0:q1].float()
        lq = q1 - q0
        s = torch.einsum("qhd,khd->hqk", q, k) * scale
        qi = torch.arange(lq, device=query.device)[:, None]
        ki = torch.arange(kv, device=query.device)[None, :]
        s = s.masked_fill((ki > qi + (kv - lq))[None], float("-inf"))
        p = torch.softmax(s, dim=-1).nan_to_num(0.0)
        out[q0:q1] = torch.einsum("hqk,khd->qhd", p, v) * v_scale
    return out


def _make(seq_lens, H, HKV, D, page, dtype, layout="dense"):
    """Random q and a paged cache whose block table maps every sequence's pages
    to distinct blocks in a shuffled order. layout "interleaved": the vLLM
    gfx1151 backend's view, K and V side by side in one [blocks, kv_heads,
    page, 2 * head_dim] buffer, presented as [blocks, page, kv_heads, head_dim]
    views with strides (kv_heads * page * 2D, 2D, page * 2D, 1)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    total_q = sum(a for a, _ in seq_lens)
    pages = [-(-kv // page) for _, kv in seq_lens]
    max_pages = max(max(pages), 1)
    nblk = sum(pages) + 4
    q = torch.randn(total_q, H, D, device="cuda", dtype=dtype, generator=g)
    k_cache = torch.randn(nblk, page, HKV, D, device="cuda", dtype=dtype, generator=g)
    v_cache = torch.randn(nblk, page, HKV, D, device="cuda", dtype=dtype, generator=g)
    if layout == "interleaved":
        kv = torch.empty(nblk, HKV, page, 2 * D, device="cuda", dtype=dtype)
        k_view = kv[..., :D].permute(0, 2, 1, 3)
        v_view = kv[..., D:].permute(0, 2, 1, 3)
        k_view.copy_(k_cache)
        v_view.copy_(v_cache)
        k_cache, v_cache = k_view, v_view
        assert not k_cache.is_contiguous() and k_cache.stride(1) == 2 * D
    perm = torch.randperm(nblk, generator=torch.Generator().manual_seed(1)).tolist()
    bt = torch.zeros(len(seq_lens), max_pages, dtype=torch.int32)
    nxt = 0
    for b, n in enumerate(pages):
        for p in range(n):
            bt[b, p] = perm[nxt]
            nxt += 1
    bt = bt.cuda()
    cu = torch.tensor(
        [0] + [a for a, _ in seq_lens], dtype=torch.int32, device="cuda"
    ).cumsum(0, dtype=torch.int32)
    sk = torch.tensor([kv for _, kv in seq_lens], dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, cu, sk, bt


def _check(seq_lens, H, HKV, D, page, dtype, layout="dense", descale=None):
    """descale: None or (k, v) floats passed as the fp32 descale tensors; the
    softmax scale is multiplied by k's, the output by v's."""
    q, k_cache, v_cache, cu, sk, bt = _make(seq_lens, H, HKV, D, page, dtype, layout)
    out = torch.zeros_like(q)
    scale = D**-0.5
    kd = vd = None
    if descale is not None:
        kd = torch.tensor([descale[0]], dtype=torch.float32, device="cuda")
        vd = torch.tensor([descale[1]], dtype=torch.float32, device="cuda")
    why = pa.gfx11_paged_unsupported_reason(
        q, k_cache, v_cache, out, cu, sk, bt, k_descale=kd, v_descale=vd
    )
    assert why is None, why
    max_q = max(a for a, _ in seq_lens)
    max_k = max(kv for _, kv in seq_lens)
    # the public entry point, as an attention backend calls it
    res = pa.flydsl_unified_attention(
        q,
        k_cache,
        v_cache,
        out,
        cu,
        max_q,
        sk,
        max_k,
        scale,
        True,
        (-1, -1),
        bt,
        0,
        None,
        kd,
        vd,
    )
    assert res is out
    torch.cuda.synchronize()
    k_mul, v_mul = (1.0, 1.0) if descale is None else descale
    ref = _ref_paged(q, k_cache, v_cache, cu, sk, bt, scale * k_mul, v_mul)
    got = out.float()
    assert not torch.isnan(got).any()
    # bf16 output of a bf16 kernel against fp32 math: 1.5e-2 absolute, as the
    # Triton unified_attention test's tolerance, plus 1e-2 relative.
    err = (got - ref).abs()
    bad = err > 1.5e-2 + 1e-2 * ref.abs()
    assert (
        not bad.any()
    ), f"{bad.float().mean().item():.3%} of the outputs off; max abs {err.max().item():.3g}"


@_gfx11_only
@pytest.mark.parametrize(
    "seq_lens, H, HKV, D, page, dtype_str",
    [
        # prefills and chunks over a longer prefix (prefill kernel)
        ([(512, 512)], 8, 2, 256, 16, "bf16"),
        ([(1280, 1280)], 8, 2, 256, 32, "bf16"),
        ([(1024, 2048)], 8, 2, 256, 32, "bf16"),
        ([(129, 2049), (37, 1000), (200, 200), (5, 5)], 8, 2, 256, 16, "bf16"),
        ([(300, 300), (700, 1500)], 32, 8, 128, 16, "bf16"),
        ([(200, 200), (16, 16)], 16, 16, 64, 16, "f16"),
        ([(100, 100), (33, 77)], 4, 4, 40, 16, "bf16"),  # head_dim % 16 == 8
        # mixed: the prefill kernel takes the long sequences, the decode kernel
        # the short ones (segments + merge, the prefill rows left alone)
        ([(1280, 1280)] + [(1, 1536)] * 31, 8, 2, 256, 32, "bf16"),
        ([(2048, 2048)] + [(1, 2048)] * 15, 8, 2, 256, 16, "bf16"),
        (
            [(37, 1000), (3, 17), (200, 200), (1, 1), (129, 2049), (5, 5)],
            8,
            2,
            256,
            16,
            "bf16",
        ),
        ([(600, 600), (2, 900), (1, 1), (4, 4)], 32, 8, 128, 16, "bf16"),
        # speculative decode and pure decode (segments + merge)
        ([(4, 2048)] * 32, 8, 2, 256, 16, "bf16"),
        ([(4, 512)] * 8, 8, 2, 256, 32, "bf16"),
        ([(3, 100), (4, 100), (2, 2), (4, 4), (3, 17)], 8, 2, 256, 16, "bf16"),
        ([(1, 1536)], 8, 2, 256, 16, "bf16"),
        ([(1, 2048)] * 8, 8, 2, 256, 32, "bf16"),
        ([(1, 1536)] * 32, 8, 2, 256, 16, "bf16"),
        ([(1, 6400)] * 4, 8, 2, 256, 32, "bf16"),
        (
            [
                (1, 1),
                (1, 7),
                (1, 16),
                (1, 17),
                (1, 33),
                (1, 1000),
                (1, 1023),
                (1, 1025),
            ],
            8,
            2,
            256,
            16,
            "bf16",
        ),
        ([(1, 4096)] * 2, 32, 8, 128, 16, "bf16"),
        ([(1, 1500)] * 16, 16, 16, 64, 32, "f16"),
        ([(1, 300)] * 4, 16, 1, 128, 16, "bf16"),  # MQA: 16 heads on one KV head
    ],
)
def test_flydsl_paged_attention_gfx11(seq_lens, H, HKV, D, page, dtype_str):
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    _check(seq_lens, H, HKV, D, page, dtype)


@_gfx11_only
@pytest.mark.parametrize(
    "seq_lens, H, HKV, D, page",
    [
        # the vLLM gfx1151 backend's interleaved K / V view: prefill, mixed, decode
        ([(300, 300), (37, 1000)], 8, 2, 256, 32),
        ([(700, 700)] + [(1, 1500)] * 7 + [(3, 17)], 8, 2, 256, 32),
        ([(1, 2048)] * 8 + [(4, 512)] * 4, 32, 8, 128, 16),
    ],
)
def test_flydsl_paged_attention_gfx11_interleaved_cache(seq_lens, H, HKV, D, page):
    _check(seq_lens, H, HKV, D, page, torch.bfloat16, layout="interleaved")


@_gfx11_only
@pytest.mark.parametrize(
    "seq_lens, H, HKV, D, page, descale",
    [
        # k / v descales as vLLM passes them (1.0 for bf16) and off 1.0 to see
        # them land: k's on the softmax scale, v's on the output
        ([(300, 300), (37, 1000), (1, 1536)], 8, 2, 256, 32, (1.0, 1.0)),
        ([(129, 2049), (3, 17), (1, 1)] + [(1, 1000)] * 5, 8, 2, 256, 16, (0.5, 2.0)),
        ([(1, 4096)] * 4 + [(4, 300)] * 4, 32, 8, 128, 16, (1.25, 0.75)),
    ],
)
def test_flydsl_paged_attention_gfx11_descale(seq_lens, H, HKV, D, page, descale):
    _check(seq_lens, H, HKV, D, page, torch.bfloat16, descale=descale)


@_gfx11_only
def test_flydsl_paged_attention_gfx11_softmax_scale_floor():
    """The prefill and decode kernels mask causal / tail keys at -1e30 in raw
    score units and apply the scale afterwards: at the smallest accepted scale
    they still get no probability (q = k = 0 and one constant v per sequence:
    every row is its sequence's constant), and a smaller scale is refused. The
    K descale multiplies into the scale on the device, where the kernels clamp
    the product to the floor."""
    floor = pa._MIN_SOFTMAX_SCALE
    seq_lens = [(100, 100), (1, 77), (3, 17), (37, 100)]  # prefill and decode
    H, HKV, D, page = 8, 2, 256, 16
    q, k_cache, v_cache, cu, sk, bt = _make(seq_lens, H, HKV, D, page, torch.bfloat16)
    q.zero_()
    k_cache.zero_()
    ref = torch.empty_like(q)
    for b, (_, kv) in enumerate(seq_lens):
        v_cache[bt[b, : -(-kv // page)].long()] = 1.0 + b
        ref[cu[b] : cu[b + 1]] = 1.0 + b
    args = (cu, 100, sk, 100)
    tail = (True, (-1, -1), bt, 0, None, None, None)
    for scale in (1e-3, floor):
        out = torch.zeros_like(q)
        pa.flydsl_unified_attention(q, k_cache, v_cache, out, *args, scale, *tail)
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= 1e-2, f"scale {scale}: max abs err {err}"
    one = torch.ones(1, dtype=torch.float32, device="cuda")
    for scale, kd in ((1e-20, 1e-10), (floor, 1e-30), (1e-3, 0.0)):
        out = torch.zeros_like(q)
        desc = (None, one * kd, one)
        pa.flydsl_unified_attention(
            q, k_cache, v_cache, out, *args, scale, *tail[:-3], *desc
        )
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= 1e-2, f"scale {scale} x k_descale {kd}: max abs err {err}"
    out = torch.zeros_like(q)
    with pytest.raises(ValueError, match="softmax_scale must be finite and at least"):
        pa.flydsl_unified_attention(q, k_cache, v_cache, out, *args, floor / 100, *tail)
    for bad in (0.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="softmax_scale"):
            pa.flydsl_unified_attention(q, k_cache, v_cache, out, *args, bad, *tail)


@_gfx11_only
def test_flydsl_paged_attention_gfx11_gate():
    """The gate takes bf16 / f16 caches of any stride with int32 tables and
    unit descales, refuses what the kernels have no code for, and names it."""
    q, k_cache, v_cache, cu, sk, bt = _make([(16, 64)], 8, 2, 128, 16, torch.bfloat16)
    out = torch.empty_like(q)
    why = lambda **kw: pa.gfx11_paged_unsupported_reason(  # noqa: E731
        kw.get("q", q),
        kw.get("k", k_cache),
        kw.get("v", v_cache),
        kw.get("out", out),
        kw.get("cu", cu),
        kw.get("sk", sk),
        kw.get("bt", bt),
        kw.get("causal", True),
        kw.get("window", (-1, -1)),
        kw.get("softcap", 0),
        kw.get("qd", None),
        kw.get("kd", None),
        kw.get("vd", None),
        kw.get("alibi", None),
        kw.get("sinks", None),
        kw.get("qq", None),
        kw.get("oscale", None),
        kw.get("scale", None),
    )
    ok = lambda **kw: why(**kw) is None  # noqa: E731
    assert ok()
    assert ok(scale=128**-0.5) and ok(scale=pa._MIN_SOFTMAX_SCALE)
    assert not ok(scale=pa._MIN_SOFTMAX_SCALE / 100)
    assert why(causal=False) == "not causal"
    assert why(window=(64, -1)) == "sliding window"
    assert why(softcap=30.0) == "softcap"
    assert why(sinks=torch.ones(8, device="cuda")) == "sinks"
    assert ok(kd=torch.ones(1, device="cuda"), vd=torch.ones((), device="cuda"))
    assert not ok(kd=torch.ones(2, device="cuda"))  # one scalar each
    assert not ok(kd=torch.ones(1, device="cuda", dtype=torch.bfloat16))
    assert not ok(qd=torch.ones(1, device="cuda"))
    assert not ok(
        k=(
            k_cache.to(torch.float8_e4m3fnuz)
            if hasattr(torch, "float8_e4m3fnuz")
            else k_cache.float()
        )
    )
    assert not ok(cu=cu.to(torch.int64))
    assert not ok(bt=bt.t().contiguous())  # wrong shape
    assert not ok(q=q.transpose(0, 1))  # not packed
    k24 = torch.randn(k_cache.shape[0], 24, 2, 128, device="cuda", dtype=torch.bfloat16)
    assert ok(k=k24, v=k24)  # any page size that is a multiple of 8
    # strided caches: the interleaved view is fine, a head-dim stride is not
    _, ki, vi, *_ = _make([(16, 64)], 8, 2, 128, 16, torch.bfloat16, "interleaved")
    assert ok(k=ki, v=vi)
    wide = torch.randn(
        k_cache.shape[0], 16, 2, 256, device="cuda", dtype=torch.bfloat16
    )
    assert not ok(k=wide[..., ::2], v=wide[..., ::2])
    with pytest.raises(ValueError, match="not causal"):
        pa.flydsl_unified_attention(
            q,
            k_cache,
            v_cache,
            out,
            cu,
            16,
            sk,
            64,
            0.1,
            False,
            (-1, -1),
            bt,
            0,
            None,
            None,
            None,
        )
    k20 = torch.randn(k_cache.shape[0], 20, 2, 128, device="cuda", dtype=torch.bfloat16)
    assert not ok(k=k20, v=k20)
