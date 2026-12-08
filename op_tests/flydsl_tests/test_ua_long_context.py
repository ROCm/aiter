# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Packed BN64 unified attention past 131072 KV tokens (no 2048-page block-table cap).

The default body stages the block table in a 2048-entry LDS window and is still capped there; the packed
BN64 body reads page ids directly. Covers extend/decode/mixed at 160k..512k with shuffled page ids, the
131072 boundary, a peaked-logit numerics case (fp8 P against a long low-weight tail) and the route gate.
Reference: fp32 online softmax chunked over KV, so no S x S matrix. Pass -s to see the error table.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "op_benchmarks", "flydsl"))

import bench_ua_qwen38 as B

from aiter.ops.flydsl import unified_attention_kernels as K

D = 256
SCALE = 0.0625
KV_CHUNK = 8192


def _ref(case, ql, kl, scale):
    """fp32 causal paged attention, bottom-right aligned, online softmax over KV chunks."""
    k, v = B.kv_views(case)
    page, hkv = k.shape[1], k.shape[2]
    hq, d = case["q"].shape[1], case["q"].shape[2]
    g = hq // hkv
    qd, kd, vd = (case[n].float() for n in ("q_descale", "k_descale", "v_descale"))
    bt = case["block_table"]
    outs, start = [], 0
    ppc = KV_CHUNK // page
    for i, (q_len, kv_len) in enumerate(zip(ql, kl)):
        qq = case["q"][start : start + q_len].float() * qd * scale  # [q, hq, d]
        # Row r sees kv_len - q_len + r + 1 keys.
        lim = kv_len - q_len + torch.arange(q_len, device=qq.device) + 1
        m = torch.full((hq, q_len), float("-inf"), device=qq.device)
        l = torch.zeros((hq, q_len), device=qq.device)
        acc = torch.zeros((hq, q_len, d), device=qq.device)
        npg = -(-kv_len // page)
        for p0 in range(0, npg, ppc):
            idx = bt[i, p0 : min(p0 + ppc, npg)].long()
            t0 = p0 * page
            n = min(kv_len - t0, idx.numel() * page)
            kk = (k[idx].float() * kd).reshape(-1, hkv, d)[:n].repeat_interleave(g, 1)
            vv = (v[idx].float() * vd).reshape(-1, hkv, d)[:n].repeat_interleave(g, 1)
            s = torch.einsum("qhd,khd->hqk", qq, kk)
            if t0 + n > int(lim.min()):
                pos = t0 + torch.arange(n, device=s.device)
                s.masked_fill_(pos[None, :] >= lim[:, None], float("-inf"))
            m_new = torch.maximum(m, s.amax(-1))
            m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
            p = torch.exp(s - m_safe[..., None])
            corr = torch.exp(m - m_safe)
            l = l * corr + p.sum(-1)
            acc = acc * corr[..., None] + torch.einsum("hqk,khd->hqd", p, vv)
            m = m_new
        outs.append((acc / l[..., None]).permute(1, 0, 2))
        start += q_len
    return torch.cat(outs, 0)


def _check(case, ql, kl, label=None):
    ref = _ref(case, ql, kl, SCALE)
    case["out"].fill_(float("nan"))
    B.call_ua(case, "flydsl", ql, kl, SCALE)
    torch.cuda.synchronize()
    out = case["out"].float()
    assert not torch.isnan(out).any()
    err = (out - ref).abs().max().item()
    peak = ref.abs().max().item()
    if label:
        print(f"[long-ctx] {label}: max_abs={err:.4g} rel={err / peak:.4g}")
    assert err <= B.FP8_REL_ERR * peak
    return err, peak


def _need_gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs GPU")


CTX = [160000, 262144, 524288]


@pytest.mark.parametrize("hq,hkv", [(16, 1), (24, 4)])
@pytest.mark.parametrize("page", [64, 16])
@pytest.mark.parametrize("ctx", CTX)
def test_ua_long_extend(ctx, page, hq, hkv):
    _need_gpu()
    ql, kl = [2048], [ctx]
    case = B.make_case(ql, kl, hq, hkv, D, page)  # random page permutation
    _check(case, ql, kl)


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("ctx", [160000, 524288])
def test_ua_long_decode(ctx, batch):
    _need_gpu()
    ql, kl = [1] * batch, [ctx] * batch
    case = B.make_case(ql, kl, 16, 1, D, 64)
    _check(case, ql, kl)


def test_ua_long_mixed():
    _need_gpu()
    ql, kl = [2048, 1, 1], [262144, 262144, 131079]
    case = B.make_case(ql, kl, 16, 1, D, 64)
    _check(case, ql, kl)


@pytest.mark.parametrize("ctx", [131072, 131136, 133120])
def test_ua_boundary_131072(ctx):
    _need_gpu()
    ql, kl = [2048], [ctx]
    case = B.make_case(ql, kl, 16, 1, D, 64)
    _check(case, ql, kl)


PEAK_DELTA = 8.0
PEAK_ERRS = {}


def _peaked_case(ctx, ql_n, peak_pos, delta):
    """All logits 0 except one key at peak_pos with logit `delta`; V positive-biased so the flat tail
    carries real weight (tail p = exp(-delta) of the peak, below fp8 P resolution if P is scaled to the max).
    """
    ql, kl = [ql_n], [ctx]
    case = B.make_case(ql, kl, 16, 1, D, 64)
    kv = case["kv"]  # [pages, Hkv, page, 2D] fp8
    u8 = kv.view(torch.uint8)
    g = torch.Generator(device="cuda").manual_seed(11)
    u8[..., :D].zero_()
    for p0 in range(0, kv.shape[0], 1024):
        vs = torch.randn(
            kv[p0 : p0 + 1024, ..., D:].shape,
            device="cuda",
            dtype=torch.bfloat16,
            generator=g,
        )
        kv[p0 : p0 + 1024, ..., D:] = (vs * 0.5 + 1.0).to(kv.dtype)
    qval = 448.0
    case["q"].view(torch.uint8).copy_(
        torch.full_like(case["q"], qval, dtype=torch.float32)
        .to(kv.dtype)
        .view(torch.uint8)
    )
    qd, kd = case["q_descale"].item(), case["k_descale"].item()
    kval = delta / (SCALE * D * qd * kd * qval)
    assert kval <= 448, kval
    pg = int(case["block_table"][0, peak_pos // 64])
    kv[pg, :, peak_pos % 64, :D] = torch.tensor(kval, device="cuda").to(kv.dtype)
    return case, ql, kl


@pytest.mark.parametrize("ctx", [262144, 524288])
@pytest.mark.parametrize("q", [2048, 1])
def test_ua_peaked_scores(ctx, q):
    _need_gpu()
    case, ql, kl = _peaked_case(ctx, q, 140001, PEAK_DELTA)
    err, peak = _check(case, ql, kl, f"peaked ctx={ctx} q={q}")
    PEAK_ERRS[(ctx, q)] = (err, err / peak)


def test_ua_route_packed_not_declined_at_160k():
    assert K._page_geometry_ok(64, 160000, True)
    assert K._page_geometry_ok(16, 524288, True)
    assert not K._page_geometry_ok(64, 160000, False)
    assert K._page_geometry_ok(64, 131072, False)


def test_ua_route_unpacked_declines_cleanly():
    _need_gpu()
    # Group 1 at D128 is the unpacked body; above 131072 KV tokens it must decline, not raise from the launcher.
    ql, kl = [64], [160000]
    case = B.make_case(ql, kl, 4, 4, 128, 64)
    assert not K._page_geometry_ok(64, 160000, False)
    with pytest.raises(RuntimeError, match="does not support this configuration"):
        B.call_ua(case, "flydsl", ql, kl, SCALE)
