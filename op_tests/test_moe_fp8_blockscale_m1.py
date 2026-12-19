# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

import aiter
import aiter.fused_moe as fused_moe_mod
import aiter.ops.asm.fmoe_fp8_bs_m1 as fmoe_m1_mod
from aiter import ActivationType, QuantType, dtypes, get_hip_quant
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.shuffle import shuffle_weight

pytestmark = pytest.mark.skipif(
    get_gfx() != "gfx942", reason="gfx942 one-token fp8 block-scale MoE"
)

MODEL_DIM, INTER_DIM, TOPK, EXPERTS = 7168, 256, 9, 33


def _fp8_codes(shape, gen):
    n = 1
    for d in shape:
        n *= d
    b = torch.randint(0, 64, (n,), dtype=torch.uint8, device="cuda", generator=gen)
    b |= torch.randint(0, 2, (n,), dtype=torch.uint8, device="cuda", generator=gen) << 7
    b[b == 0x80] = 0
    return b.view(dtypes.fp8).view(*shape)


@pytest.fixture(scope="module")
def weights():
    gen = torch.Generator(device="cuda")
    gen.manual_seed(1234)
    w1 = _fp8_codes((EXPERTS, 2 * INTER_DIM, MODEL_DIM), gen)
    w2 = _fp8_codes((EXPERTS, MODEL_DIM, INTER_DIM), gen)
    s1 = torch.rand(
        EXPERTS, 2 * INTER_DIM // 128, MODEL_DIM // 128, device="cuda", generator=gen
    )
    s2 = torch.rand(
        EXPERTS, MODEL_DIM // 128, INTER_DIM // 128, device="cuda", generator=gen
    )
    s1 = (s1 * 0.01 + 0.005).float()
    s2 = (s2 * 0.01 + 0.005).float()
    return (
        w1,
        w2,
        shuffle_weight(w1, (16, 16)).contiguous(),
        shuffle_weight(w2, (16, 16)).contiguous(),
        s1,
        s2,
    )


def _inputs(seed, m=1):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    scale = 0.5 if seed % 2 else 2.0
    x = (torch.randn(m, MODEL_DIM, device="cuda", generator=gen) * scale).to(
        dtypes.bf16
    )
    r = torch.rand(m, EXPERTS - 1, device="cuda", generator=gen)
    shared = torch.full((m, 1), EXPERTS - 1, dtype=torch.int32, device="cuda")
    ids = torch.cat([r.topk(TOPK - 1, dim=1).indices.int(), shared], 1).contiguous()
    w = torch.rand(m, TOPK - 1, device="cuda", generator=gen) * 0.3
    w = torch.cat([w, torch.ones(m, 1, device="cuda")], 1).float().contiguous()
    return x, ids, w


def _run(weights, x, ids, w, direct, monkeypatch, **kw):
    monkeypatch.setattr(fused_moe_mod, "_FP8_BS_M1_DIRECT_ENABLED", direct)
    _, _, w1s, w2s, s1, s2 = weights
    return fused_moe_mod.fused_moe(
        x,
        w1s,
        w2s,
        w,
        ids,
        quant_type=QuantType.per_1x128,
        activation=ActivationType.Silu,
        w1_scale=s1,
        w2_scale=s2,
        **kw,
    )


def _truth(weights, x, ids, w):
    w1, w2, _, _, s1, s2 = weights
    xq, xs = get_hip_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)
    xd = xq.view(dtypes.fp8)[0].double().view(-1, 128) * xs[0].double()[:, None]
    xd = xd.view(MODEL_DIM)
    out = torch.zeros(MODEL_DIM, dtype=torch.float64, device="cuda")
    for p, e in enumerate(ids[0].tolist()):
        g1 = s1[e].double().repeat_interleave(128, 0)[:, :, None]
        y = (w1[e].double().view(2 * INTER_DIM, -1, 128) * g1).view(2 * INTER_DIM, -1)
        y = y @ xd
        a = y[:INTER_DIM] * torch.sigmoid(y[:INTER_DIM]) * y[INTER_DIM:]
        g2 = s2[e].double().repeat_interleave(128, 0)[:, :, None]
        d = (w2[e].double().view(MODEL_DIM, -1, 128) * g2).view(MODEL_DIM, -1)
        out += w[0, p].double() * (d @ a)
    return out


def _count_direct(monkeypatch):
    calls = [0]
    direct = fused_moe_mod._fused_moe_fp8_blockscale_m1_direct

    def counted(*a, **k):
        calls[0] += 1
        return direct(*a, **k)

    monkeypatch.setattr(fused_moe_mod, "_fused_moe_fp8_blockscale_m1_direct", counted)
    return calls


def test_routing(weights, monkeypatch):
    calls = _count_direct(monkeypatch)
    x, ids, w = _inputs(11)
    _run(weights, x, ids, w, True, monkeypatch)
    assert calls[0] == 1
    _run(weights, x, ids, w, False, monkeypatch)
    x2, ids2, w2 = _inputs(11, m=2)
    _run(weights, x2, ids2, w2, True, monkeypatch)
    mask = torch.ones(EXPERTS, dtype=torch.int32, device="cuda")
    _run(weights, x, ids, w, True, monkeypatch, expert_mask=mask)
    assert calls[0] == 1


@pytest.mark.parametrize("seed", [11, 12, 13, 14, 15, 16])
def test_bitwise_run_to_run_and_accuracy(weights, seed, monkeypatch):
    x, ids, w = _inputs(seed)
    ours = [_run(weights, x, ids, w, True, monkeypatch).clone() for _ in range(4)]
    for o in ours[1:]:
        assert torch.equal(o.view(torch.int16), ours[0].view(torch.int16))
    truth = _truth(weights, x, ids, w)
    err = (ours[0][0].double() - truth).abs().max().item()
    base = [_run(weights, x, ids, w, False, monkeypatch) for _ in range(8)]
    base_err = max((b[0].double() - truth).abs().max().item() for b in base)
    assert err <= base_err, (err, base_err)


def test_fast_run_to_run_and_accuracy(weights, monkeypatch):
    monkeypatch.setattr(fmoe_m1_mod, "_FAST", True)
    err, base_err = 0.0, 0.0
    for seed in range(11, 27):
        x, ids, w = _inputs(seed)
        ours = [_run(weights, x, ids, w, True, monkeypatch).clone() for _ in range(4)]
        for o in ours[1:]:
            assert torch.equal(o.view(torch.int16), ours[0].view(torch.int16))
        truth = _truth(weights, x, ids, w)
        err = max(err, (ours[0][0].double() - truth).abs().max().item())
        for _ in range(8):
            b = _run(weights, x, ids, w, False, monkeypatch)
            base_err = max(base_err, (b[0].double() - truth).abs().max().item())
    assert err <= base_err, (err, base_err)


@pytest.mark.parametrize("fast", [False, True])
def test_two_streams(weights, fast, monkeypatch):
    """Two streams running at once give the bits of the serial runs."""
    monkeypatch.setattr(fmoe_m1_mod, "_FAST", fast)
    ins = [_inputs(41), _inputs(42)]
    st = [torch.cuda.Stream(), torch.cuda.Stream()]
    ref = []
    for i, s in zip(ins, st):
        with torch.cuda.stream(s):
            ref.append(_run(weights, *i, True, monkeypatch).clone())
        s.synchronize()
    outs = [None, None]
    for _ in range(3):
        for k in (0, 1):
            with torch.cuda.stream(st[k]):
                outs[k] = _run(weights, *ins[k], True, monkeypatch)
        torch.cuda.synchronize()
        for k in (0, 1):
            assert torch.equal(outs[k].view(torch.int16), ref[k].view(torch.int16)), k
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    for k in (0, 1):
        with torch.cuda.stream(st[k]):
            _run(weights, *ins[k], True, monkeypatch)
            with torch.cuda.graph(graphs[k], stream=st[k]):
                outs[k] = _run(weights, *ins[k], True, monkeypatch)
    torch.cuda.synchronize()
    for _ in range(5):
        for k in (0, 1):
            with torch.cuda.stream(st[k]):
                graphs[k].replay()
        torch.cuda.synchronize()
        for k in (0, 1):
            assert torch.equal(outs[k].view(torch.int16), ref[k].view(torch.int16)), k
