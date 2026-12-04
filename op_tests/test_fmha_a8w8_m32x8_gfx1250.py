# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Softmax-denominator accuracy of the gfx1250 FP8 prefill FMHA (flash_attn_varlen_a8w8_m32x8).

The cases that matter are rows whose attention is dominated by one key while thousands of
other keys still carry mass: a denominator built from FP8-rounded P loses that mass, the
LSE comes out low, and every merge of context chunks (carry_state or a host-side LSE merge)
weights the parts wrongly. Random data does not show it (no row is dominated), so the
queries here copy one visible key.

    pytest op_tests/test_fmha_a8w8_m32x8_gfx1250.py -q
"""

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx1250",
    reason="gfx1250 FP8 prefill FMHA",
)

FP8 = torch.float8_e4m3fn
H, DQK, DV = 16, 192, 128
SCALE = DQK**-0.5


def _fmha():
    from aiter.ops.flydsl.kernels.fmha_gfx1250.fmha_fwd_prefill_a8w8_m32x8 import (
        flash_attn_varlen_a8w8_m32x8,
    )

    return flash_attn_varlen_a8w8_m32x8


def _cu(lens):
    out = torch.zeros(len(lens) + 1, dtype=torch.int32)
    out[1:] = torch.tensor(lens, dtype=torch.int32).cumsum(0)
    return out.cuda()


def _call(q, k, v, lq, lk, causal, **kw):
    one = torch.ones(1, device="cuda")
    return _fmha()(
        q,
        k,
        v,
        _cu(lq),
        _cu(lk),
        max(lq),
        max(max(lk), 1),
        softmax_scale=SCALE,
        causal=causal,
        return_lse=True,
        q_descale=one,
        k_descale=one,
        v_descale=one,
        **kw,
    )


def _ref(q, k, v, offset):
    """fp32 attention of one sequence; row i sees keys [0, offset + i] (offset None: all)."""
    n, L = q.shape[0], k.shape[0]
    o = torch.empty(n, H, DV, device="cuda")
    lse = torch.empty(H, n, device="cuda")
    keys = torch.arange(L, device="cuda")
    rows = torch.arange(n, device="cuda")
    for h in range(H):
        s = (q[:, h].float() @ k[:, h].float().t()) * SCALE
        if offset is not None:
            s.masked_fill_(keys[None, :] > rows[:, None] + offset, float("-inf"))
        lse[h] = torch.logsumexp(s, -1)
        o[:, h] = torch.softmax(s, -1) @ v[:, h].float()
    return o, lse


def _planted(n, keys, visible, gen):
    """FP8 Q whose (row, head) pairs mostly copy one key among the first ``visible(row)``."""
    q = torch.randn(n, H, DQK, device="cuda", generator=gen)
    lim = torch.tensor([visible(i) for i in range(n)], device="cuda").float()
    j = (torch.rand(n, H, device="cuda", generator=gen) * lim[:, None]).long()
    hit = keys.float()[j, torch.arange(H, device="cuda")[None, :]]
    plant = torch.rand(n, H, device="cuda", generator=gen) < 0.75
    return torch.where(plant[..., None], hit + q, q).to(FP8)


def _rel(a, b):
    return float((a.float() - b).norm() / b.norm())


@pytest.mark.parametrize("nk,j0", [(4096, 0), (26000, 100), (26000, 13000)])
def test_dominant_key_unmasked(nk, j0):
    """One key ~14 nats above thousands of others: LSE and O match fp32."""
    gen = torch.Generator(device="cuda").manual_seed(nk + j0)
    k = torch.randn(nk, H, DQK, device="cuda", generator=gen).to(FP8)
    v = torch.randn(nk, H, DV, device="cuda", generator=gen).to(FP8)
    q = k[j0 : j0 + 1].expand(37, H, DQK).contiguous()
    o, lse = _call(q, k, v, [37], [nk], causal=False)
    ref_o, ref_lse = _ref(q, k, v, None)
    assert float((lse - ref_lse).abs().max()) < 2e-3
    assert _rel(o, ref_o) < 1e-2


@pytest.mark.parametrize(
    "cached,new", [([26000], [37]), ([60000, 100, 40000], [2000, 50, 900])]
)
def test_cached_prefix_chunks_carry(cached, new):
    """New-token causal call, then 32K global-axis context chunks merged with carry_state
    (the MLA cached-prefix prefill), against attention over the whole context."""
    gen = torch.Generator(device="cuda").manual_seed(sum(cached) + sum(new))
    ks = [
        torch.randn(c + n, H, DQK, device="cuda", generator=gen).to(FP8)
        for c, n in zip(cached, new)
    ]
    vs = [
        torch.randn(c + n, H, DV, device="cuda", generator=gen).to(FP8)
        for c, n in zip(cached, new)
    ]
    qs = [
        _planted(n, k, lambda i, c=c: (c if i % 2 else c + i + 1), gen)
        for k, c, n in zip(ks, cached, new)
    ]
    q = torch.cat(qs)
    o, lse = _call(
        q,
        torch.cat([k[c:] for k, c in zip(ks, cached)]),
        torch.cat([v[c:] for v, c in zip(vs, cached)]),
        new,
        new,
        causal=True,
    )
    o, lse = o.clone(), lse.clone()
    offs = [0]
    for c in cached:
        offs.append(offs[-1] + c)
    chunk = 32768
    for g0 in range(0, offs[-1], chunk):
        g1 = min(g0 + chunk, offs[-1])
        span = [
            (
                max(offs[i], g0) - offs[i],
                max(min(offs[i + 1], g1) - max(offs[i], g0), 0),
            )
            for i in range(len(cached))
        ]
        kc = torch.cat([k[s : s + n] for k, (s, n) in zip(ks, span)])
        vc = torch.cat([v[s : s + n] for v, (s, n) in zip(vs, span)])
        _call(
            q,
            kc,
            vc,
            new,
            [n for _, n in span],
            False,
            out=o,
            lse=lse,
            carry_state=True,
        )
    row = 0
    for qq, k, v, c, n in zip(qs, ks, vs, cached, new):
        ref_o, ref_lse = _ref(qq, k, v, c)
        assert _rel(o[row : row + n], ref_o) < 1e-2
        assert float((lse[:, row : row + n] - ref_lse).abs().max()) < 1e-2
        row += n


@pytest.mark.parametrize("persistent", ["1", "0"])
def test_carry_state_far_above_chunk(persistent, monkeypatch):
    """carry_state when the running LSE sits 60..120 nats above the chunk's (large logits,
    e.g. a QK-clipped model, earlier chunks hold the row's real match): the result is the
    running state, with no NaN. The 4096-row sequence makes the launch pick the 256-row
    m-tile (the persistent kernel's), and the 300-row one with 32K keys has few enough
    units that the persistent launch cuts its keys into parts."""
    monkeypatch.setenv("AITER_FMHA_A8W8_PERSISTENT", persistent)
    gen = torch.Generator(device="cuda").manual_seed(11)
    lq, lk = [4096, 300], [512, 32768]
    k = torch.randn(sum(lk), H, DQK, device="cuda", generator=gen).to(FP8)
    v = torch.randn(sum(lk), H, DV, device="cuda", generator=gen).to(FP8)
    q = torch.randn(sum(lq), H, DQK, device="cuda", generator=gen).to(FP8)
    _, chunk_lse = _call(q, k, v, lq, lk, causal=False)
    gap = torch.cat([torch.linspace(60.0, 120.0, n, device="cuda") for n in lq])[None]
    o_old = torch.randn(sum(lq), H, DV, device="cuda", generator=gen).to(torch.bfloat16)
    lse_old = (chunk_lse + gap).contiguous()
    o, lse = o_old.clone(), lse_old.clone()
    _call(q, k, v, lq, lk, False, out=o, lse=lse, carry_state=True)
    assert not torch.isnan(o).any() and not torch.isnan(lse).any()
    assert _rel(o, o_old.float()) < 1e-2
    assert float((lse - lse_old).abs().max()) < 1e-3


def test_cached_prefix_single_pass_causal():
    """One bottom-right causal call over cached + new keys (the single-pass path)."""
    gen = torch.Generator(device="cuda").manual_seed(5)
    c, n = 26000, 1500
    k = torch.randn(c + n, H, DQK, device="cuda", generator=gen).to(FP8)
    v = torch.randn(c + n, H, DV, device="cuda", generator=gen).to(FP8)
    q = _planted(n, k, lambda i: (c if i % 2 else c + i + 1), gen)
    o, lse = _call(q, k, v, [n], [c + n], causal=True)
    ref_o, ref_lse = _ref(q, k, v, c)
    assert _rel(o, ref_o) < 1e-2
    assert float((lse - ref_lse).abs().max()) < 2e-3
