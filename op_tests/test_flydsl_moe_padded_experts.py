# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Experts stored wider than they are (``intermediate_pad``) in the grouped MoE of
gfx1250: Qwen3.8-Flash-Next's 640 channels, which a framework pads to 768. The call must
give the bytes of the unpadded weights, whatever the padding holds, and launch the GEMMs
at the experts' own width."""

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_gemm_mxfp4 as gemm
from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

E, TOPK, DIM, WIDTH, PAD = 513, 11, 2560, 640, 128

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="gfx1250 only",
)


def _bytes(g, lo, hi, *shape):
    return torch.empty(shape, dtype=torch.uint8, device="cuda").random_(
        lo, hi, generator=g
    )


@pytest.fixture(scope="module")
def layers():
    """(w1, w2, s1, s2) of the same experts as they are and with random padding."""
    g = torch.Generator(device="cuda").manual_seed(0)
    w1 = _bytes(g, 0, 256, E, 2, WIDTH, DIM // 2)
    w2 = _bytes(g, 0, 256, E, DIM, WIDTH // 2)
    s1 = _bytes(g, 118, 123, E, 2, WIDTH, DIM // 32)
    s2 = _bytes(g, 118, 123, E, DIM, WIDTH // 32)
    out = {}
    for pad in (0, PAD):
        rows = [
            torch.cat([t, _bytes(g, lo, hi, E, 2, pad, t.shape[-1])], 2).flatten(1, 2)
            for t, lo, hi in ((w1, 0, 256), (s1, 118, 123))
        ]
        cols = [
            torch.cat([t, _bytes(g, lo, hi, E, DIM, pad // per)], 2)
            for t, lo, hi, per in ((w2, 0, 256, 2), (s2, 118, 123, 32))
        ]
        gugu = dict(is_guinterleave=True, gate_up=True)
        out[pad] = (
            moe_shuffle_weight(rows[0], **gugu),
            moe_shuffle_weight(cols[0]),
            moe_shuffle_scale(rows[1], experts_cnt=E, **gugu),
            moe_shuffle_scale(cols[1], experts_cnt=E),
        )
    return out


def _inputs(tokens, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, DIM, device="cuda", generator=g).to(torch.bfloat16)
    score = torch.randn(1, 512, device="cuda", generator=g)
    score = score + torch.randn(tokens, 512, device="cuda", generator=g)
    top, ids = score.topk(TOPK - 1, dim=1)
    ids = torch.cat([ids, torch.full((tokens, 1), 512, device="cuda")], 1).int()
    top = torch.cat([top.softmax(1), torch.ones(tokens, 1, device="cuda")], 1)
    return x, top, ids


def _run(layer, inputs, width, pad, bias1=None):
    x, top, ids = inputs
    w1, w2, s1, s2 = layer
    return grouped.grouped_gemm_gfx1250_a8w4(
        x,
        w1,
        w2,
        top,
        ids,
        E=E,
        model_dim=DIM,
        inter_dim=width,
        dtype=torch.bfloat16,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        isG1U1=True,
        doweight_stage1=False,
        w1_scale=s1,
        w2_scale=s2,
        expert_mask=None,
        hidden_pad=0,
        intermediate_pad=pad,
        bias1=bias1,
        bias2=None,
    )


@pytest.fixture
def launched(monkeypatch):
    """(N, K, weight rows past N, weight columns past K) of every GEMM, newest last."""
    calls = []
    two, one = gemm.flydsl_grouped_gemm_a8w4_masked, grouped._qwen38_s12

    def spy_two(*args, **kw):
        pads = kw.get("w_pad_n", 0), kw.get("w_pad_k", 0)
        calls.append((kw["N"], kw["K"], *pads))
        return two(*args, **kw)

    def spy_one(**kw):
        out = one(**kw)
        if out is not None:
            width, pad = kw["inter_dim"], kw["w_pad"]
            calls.append((2 * width, kw["model_dim"], 2 * pad, 0))
            calls.append((kw["model_dim"], width, 0, pad))
        return out

    monkeypatch.setattr(gemm, "flydsl_grouped_gemm_a8w4_masked", spy_two)
    monkeypatch.setattr(grouped, "_qwen38_s12", spy_one)
    return calls


OWN_WIDTH = [(2 * WIDTH, DIM, 2 * PAD, 0), (DIM, WIDTH, 0, PAD)]


# One launch for both GEMMs, the decode table's tiles, no table row, the prefill table's.
@pytest.mark.parametrize(
    "tokens", [1, 4, 8, 20, 48, 96, 187, 400, 768, 1000, 1025, 2048, 5001, 16384]
)
def test_padded_experts_give_the_unpadded_bytes(launched, layers, tokens):
    inputs = _inputs(tokens, tokens)
    want = _run(layers[0], inputs, WIDTH, 0).clone()
    assert [c[2:] for c in launched] == [(0, 0), (0, 0)]
    launched.clear()
    got = _run(layers[PAD], inputs, WIDTH + PAD, PAD)
    assert launched == OWN_WIDTH
    assert torch.equal(got, want) and want.isfinite().all() and want.any()


@pytest.mark.parametrize("tokens", [4, 48, 400, 2048])
def test_in_a_replayed_graph(launched, layers, tokens):
    x, top, ids = _inputs(tokens, 1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run(layers[PAD], (x, top, ids), WIDTH + PAD, PAD)
    assert launched == OWN_WIDTH
    for seed in (2, 3):
        other = _inputs(tokens, seed)
        want = _run(layers[0], other, WIDTH, 0)
        for dst, src in zip((x, top, ids), other):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, want)


@pytest.mark.parametrize("tokens", [48, 2048])
def test_the_models_call(monkeypatch, launched, layers, tokens):
    """fused_moe with the arguments SGLang passes for this model."""
    from aiter.fused_moe import fused_moe

    x, top, ids = _inputs(tokens, 5)
    want = _run(layers[0], (x, top, ids), WIDTH, 0).clone()
    launched.clear()
    w1, w2, s1, s2 = layers[PAD]
    got = fused_moe(
        hidden_states=x,
        w1=w1.view(dtypes.fp4x2),
        w2=w2.view(dtypes.fp4x2),
        topk_weight=top,
        topk_ids=ids,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
        w1_scale=s1,
        w2_scale=s2,
        intermediate_pad=PAD,
        gate_mode=GateMode.INTERLEAVE.value,
        quant_dtype_a=dtypes.fp8,
    )
    assert launched == OWN_WIDTH and torch.equal(got, want)


def test_padding_that_cannot_be_stepped_over_is_computed(launched, layers):
    """No whole tile fits the width without it, or a bias is stored with it."""
    inputs = _inputs(48)
    _run(layers[PAD], inputs, WIDTH + PAD, 32)
    bias = torch.zeros(E, 2 * (WIDTH + PAD), device="cuda")
    _run(layers[PAD], inputs, WIDTH + PAD, PAD, bias1=bias)
    assert launched == 2 * [(2 * (WIDTH + PAD), DIM, 0, 0), (DIM, WIDTH + PAD, 0, 0)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
