# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode block-FP8 MoE layer vs an fp64 reference, bounded per element by its RMS scale."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from aiter.fused_moe_registry import FusedMoeRequest
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import moe_blockscale_decode as bsd
from aiter.ops.flydsl.kernels.moe_blockscale_decode import (
    compile_decode_stage1,
    compile_decode_stage2,
    compile_moe_blockscale,
)
from aiter.ops.shuffle import shuffle_weight

if not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available. Skipping GPU tests.", allow_module_level=True)

_requires_gfx95 = pytest.mark.skipif(
    not get_gfx_runtime().startswith("gfx95"),
    reason="the decode layer targets gfx95* (bf16 fp8 conversion)",
)
FP8 = torch.float8_e4m3fn
BF16_ULP = 2.0**-7
ATOL = 2e-3  # of the RMS scale


def _quant_weights(w):
    """128x128 block quantization of [E, N, K] weights: fp8 and [E, N/128, K/128] f32 scales."""
    e, n, k = w.shape
    blocks = w.view(e, n // 128, 128, k // 128, 128)
    scale = blocks.abs().amax(dim=(2, 4)).clamp(min=1e-10) / 448.0
    return (blocks / scale[:, :, None, :, None]).to(FP8).view(
        e, n, k
    ), scale.contiguous()


def _dequant_weights(q, scale):
    e, n, k = q.shape
    return (
        q.double().view(e, n // 128, 128, k // 128, 128)
        * scale.double()[:, :, None, :, None]
    ).view(e, n, k)


def _sort_routes(topk_ids, topk_weights, experts, block):
    """moe_sorting's buffers: experts ascending, tokens ascending, blocks of `block` rows, sentinel padding."""
    tokens, topk = topk_ids.shape
    device = topk_ids.device
    flat = topk_ids.reshape(-1).long()
    token = torch.arange(tokens, device=device).repeat_interleave(topk)
    slot = torch.arange(topk, device=device).repeat(tokens)
    counts = torch.bincount(flat, minlength=experts)
    padded = (counts + block - 1) // block * block
    start = torch.cumsum(padded, 0) - padded
    order = torch.argsort(flat * tokens + token, stable=True)
    expert = flat[order]
    dest = (
        start[expert]
        + torch.arange(expert.numel(), device=device)
        - (torch.cumsum(counts, 0) - counts)[expert]
    )
    size = tokens * topk + experts * block - topk
    ids = torch.full((size,), (topk << 24) | tokens, dtype=torch.int32, device=device)
    ids[dest] = ((slot[order] << 24) | token[order]).to(torch.int32)
    weights = torch.zeros(size, dtype=torch.float32, device=device)
    weights[dest] = topk_weights.reshape(-1)[order].float()
    expert_ids = torch.full((-(-size // block),), -1, dtype=torch.int32, device=device)
    owners = torch.repeat_interleave(
        torch.arange(experts, device=device), padded // block
    )
    expert_ids[: owners.numel()] = owners.to(torch.int32)
    return ids, weights, expert_ids, padded.sum().reshape(1).to(torch.int32)


def _problem(tokens, model, inter, experts, topk, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((tokens, model), generator=g, device="cuda").to(torch.bfloat16)
    # rows of very different size, so a token or K block read from the wrong place is visible
    x = x * torch.exp2(
        torch.randint(-4, 5, (tokens, model // 128), generator=g, device="cuda").float()
    ).repeat_interleave(128, 1).to(torch.bfloat16)
    w1, s1 = _quant_weights(
        torch.randn((experts, 2 * inter, model), generator=g, device="cuda")
        / model**0.5
    )
    w2, s2 = _quant_weights(
        torch.randn((experts, model, inter), generator=g, device="cuda") / inter**0.5
    )
    s1 = s1 * torch.exp2(
        torch.randint(-3, 4, s1.shape, generator=g, device="cuda").float()
    )
    s2 = s2 * torch.exp2(
        torch.randint(-3, 4, s2.shape, generator=g, device="cuda").float()
    )
    score = torch.rand((tokens, experts), generator=g, device="cuda")
    values, ids = torch.sort(score, dim=1, descending=True, stable=True)
    return (
        x,
        w1,
        s1,
        w2,
        s2,
        ids[:, :topk].to(torch.int32).contiguous(),
        torch.softmax(values[:, :topk], dim=1),
    )


def _reference(x, w1, s1, w2, s2, ids, weights):
    """fp64 layer output and RMS scale, with the intermediate rounded to bf16 as stored."""
    tokens, model = x.shape
    inter = w2.shape[2]
    xd = x.double()
    ref = torch.zeros((tokens, model), dtype=torch.float64, device=x.device)
    scale = torch.zeros_like(ref)
    for expert in torch.unique(ids).tolist():
        token, slot = torch.where(ids == expert)
        w1f = _dequant_weights(w1[expert : expert + 1], s1[expert : expert + 1])[0]
        w2f = _dequant_weights(w2[expert : expert + 1], s2[expert : expert + 1])[0]
        y = xd[token] @ w1f.T
        h = (F.silu(y[:, :inter]) * y[:, inter:]).to(torch.bfloat16).double()
        route = weights[token, slot].double()[:, None]
        ref.index_add_(0, token, route * (h @ w2f.T))
        scale.index_add_(0, token, route**2 * ((h**2) @ (w2f**2).T))
    return ref, scale.sqrt()


def _layer_bound(ref, scale, topk):
    # bf16 atomics round once per route added: topk roundings of the running sum
    return topk * BF16_ULP * ref.abs() + 0.1 * scale + 1e-30


# tokens, model_dim, inter_dim, experts, topk: covers every launch-rule branch.
SHAPES = [
    (1, 6144, 256, 33, 9),
    (16, 6144, 256, 33, 9),
    (6, 6144, 512, 33, 9),
    (12, 4096, 512, 33, 9),
    (4, 4096, 2048, 9, 8),
    (2, 2560, 128, 65, 11),
    (13, 1152, 640, 16, 4),
    (5, 2304, 384, 8, 2),
]


@_requires_gfx95
@pytest.mark.parametrize("tokens,model,inter,experts,topk", SHAPES)
def test_decode_stage1(tokens, model, inter, experts, topk):
    x, w1, s1, _, _, ids, weights = _problem(
        tokens, model, inter, experts, topk, seed=tokens
    )
    sorted_ids, _, sorted_experts, valid = _sort_routes(ids, weights, experts, 16)
    h = torch.full(
        (tokens, topk, inter), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    out = torch.full((tokens, model), float("nan"), dtype=torch.bfloat16, device="cuda")
    compile_decode_stage1(model_dim=model, inter_dim=inter, topk=topk)(
        h,
        out,
        x,
        shuffle_weight(w1).view(-1),
        s1.view(-1),
        sorted_ids,
        sorted_experts,
        valid,
        tokens,
        sorted_experts.numel(),
        torch.cuda.current_stream(),
    )
    torch.cuda.synchronize()
    assert torch.all(out == 0)
    ref = torch.zeros((tokens, topk, inter), dtype=torch.float64, device="cuda")
    scale = torch.zeros_like(ref)
    for expert in torch.unique(ids).tolist():
        token, slot = torch.where(ids == expert)
        w = _dequant_weights(w1[expert : expert + 1], s1[expert : expert + 1])[0]
        xd = x[token].double()
        y, sq = xd @ w.T, (xd**2) @ (w**2).T
        g, u, sg, su = (
            y[:, :inter],
            y[:, inter:],
            sq[:, :inter].sqrt(),
            sq[:, inter:].sqrt(),
        )
        gate = torch.sigmoid(g)
        ref[token, slot] = F.silu(g) * u
        scale[token, slot] = (gate * (1 + g * (1 - gate)) * u).abs() * sg + (
            g * gate
        ).abs() * su
    assert not torch.isnan(h).any()
    assert torch.all(
        (h.double() - ref).abs() <= BF16_ULP * ref.abs() + ATOL * scale + 1e-30
    )


@_requires_gfx95
@pytest.mark.parametrize("tokens,model,inter,experts,topk", SHAPES)
def test_decode_stage2(tokens, model, inter, experts, topk):
    _, _, _, w2, s2, ids, weights = _problem(
        tokens, model, inter, experts, topk, seed=7 * tokens + 1
    )
    h = torch.randn((tokens, topk, inter), device="cuda").to(torch.bfloat16)
    sorted_ids, sorted_weights, sorted_experts, valid = _sort_routes(
        ids, weights, experts, 16
    )
    out = torch.zeros((tokens, model), dtype=torch.bfloat16, device="cuda")
    compile_decode_stage2(model_dim=model, inter_dim=inter, topk=topk)(
        out,
        h,
        shuffle_weight(w2).view(-1),
        s2.view(-1),
        sorted_ids,
        sorted_experts,
        sorted_weights,
        valid,
        tokens,
        sorted_experts.numel(),
        torch.cuda.current_stream(),
    )
    torch.cuda.synchronize()
    ref = torch.zeros((tokens, model), dtype=torch.float64, device="cuda")
    scale = torch.zeros_like(ref)
    for expert in torch.unique(ids).tolist():
        token, slot = torch.where(ids == expert)
        w = _dequant_weights(w2[expert : expert + 1], s2[expert : expert + 1])[0]
        a = h[token, slot].double()
        route = weights[token, slot].double()[:, None]
        ref.index_add_(0, token, route * (a @ w.T))
        scale.index_add_(0, token, route**2 * ((a**2) @ (w**2).T))
    bound = topk * BF16_ULP * ref.abs() + 0.05 * scale.sqrt() + 1e-30
    assert torch.all((out.double() - ref).abs() <= bound)


def _run_layer(x, w1, s1, w2, s2, ids, weights, out):
    experts, topk = w1.shape[0], ids.shape[1]
    sorted_ids, sorted_weights, sorted_experts, valid = _sort_routes(
        ids, weights, experts, 16
    )
    compile_moe_blockscale(
        model_dim=x.shape[1], inter_dim=w2.shape[2], experts=experts, topk=topk
    )(
        out,
        x,
        shuffle_weight(w1).view(-1),
        s1.view(-1),
        shuffle_weight(w2).view(-1),
        s2.view(-1),
        sorted_ids,
        sorted_weights,
        sorted_experts,
        valid,
        x.shape[0],
        stream=torch.cuda.current_stream(),
    )


@_requires_gfx95
@pytest.mark.parametrize("tokens,model,inter,experts,topk", SHAPES)
def test_decode_layer(tokens, model, inter, experts, topk):
    """Both stages against an fp64 reference; ``out`` starts as NaN, so every element is written."""
    x, w1, s1, w2, s2, ids, weights = _problem(
        tokens, model, inter, experts, topk, seed=3 + tokens
    )
    out = torch.full((tokens, model), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run_layer(x, w1, s1, w2, s2, ids, weights, out)
    torch.cuda.synchronize()
    ref, scale = _reference(x, w1, s1, w2, s2, ids, weights)
    assert not torch.isnan(out).any()
    assert torch.all((out.double() - ref).abs() <= _layer_bound(ref, scale, topk))


@_requires_gfx95
def test_decode_layer_expert_with_two_blocks():
    """An expert routed by more than 16 (token, slot) pairs fills two sorted blocks."""
    tokens, model, inter, experts, topk = 16, 1024, 256, 4, 2
    x, w1, s1, w2, s2, _, weights = _problem(
        tokens, model, inter, experts, topk, seed=11
    )
    ids = torch.zeros((tokens, topk), dtype=torch.int32, device="cuda")
    ids[:, 1] = torch.arange(tokens, device="cuda") % experts
    out = torch.full((tokens, model), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run_layer(x, w1, s1, w2, s2, ids, weights, out)
    torch.cuda.synchronize()
    ref, scale = _reference(x, w1, s1, w2, s2, ids, weights)
    assert not torch.isnan(out).any()
    assert torch.all((out.double() - ref).abs() <= _layer_bound(ref, scale, topk))


@_requires_gfx95
def test_decode_forward_graph_replay():
    """One captured forward, replayed with new tokens and routes each time."""
    tokens, model, inter, experts, topk = 6, 2048, 512, 33, 9
    x, w1, s1, w2, s2, ids, weights = _problem(
        tokens, model, inter, experts, topk, seed=21
    )
    w1s = shuffle_weight(w1)
    w2s = shuffle_weight(w2)
    out = torch.empty((tokens, model), dtype=torch.bfloat16, device="cuda")

    def forward():
        bsd.moe_bs_decode_forward(x, ids, weights, w1s, s1, w2s, s2, out=out)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for seed in (22, 23, 24):
        nx, _, _, _, _, nids, nweights = _problem(
            tokens, model, inter, experts, topk, seed=seed
        )
        x.copy_(nx)
        ids.copy_(nids)
        weights.copy_(nweights)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ref, scale = _reference(x, w1, s1, w2, s2, ids, weights)
        assert not torch.isnan(out).any()
        assert torch.all((out.double() - ref).abs() <= _layer_bound(ref, scale, topk))


def test_registered_whole_forward_impl():
    from aiter.fused_moe_registry import resolve_fused_moe_impl

    bound = resolve_fused_moe_impl("impl__flydsl_bsdecode__default")
    assert bound is not None
    assert bound.config == "default"
    assert bound.implementation.__name__ == "run_moe_bs_decode_impl"


def _whole_forward_request(**overrides):
    """A minimal valid FusedMoeRequest; reject tests replace one field at a time."""
    from aiter import ActivationType, QuantType

    experts, model, inter, topk = 2, 256, 128, 2
    w1 = torch.empty((experts, 2 * inter, model), dtype=FP8)
    w2 = torch.empty((experts, model, inter), dtype=FP8)
    w1.is_shuffled = True
    w2.is_shuffled = True
    fields = {
        "hidden_states": torch.empty((1, model), dtype=torch.bfloat16),
        "w1": w1,
        "w2": w2,
        "topk_weight": torch.ones((1, topk), dtype=torch.float32),
        "topk_ids": torch.zeros((1, topk), dtype=torch.int32),
        "activation": ActivationType.Silu,
        "quant_type": QuantType.per_1x128,
        "w1_scale": torch.empty((experts, 2 * inter // 128, model // 128)),
        "w2_scale": torch.empty((experts, model // 128, inter // 128)),
        "dtype": torch.bfloat16,
    }
    fields.update(overrides)
    return FusedMoeRequest(**fields)


@_requires_gfx95
@pytest.mark.parametrize(
    "field,value",
    [
        ("w1", torch.empty((2, 256, 256), dtype=torch.float16)),
        ("expert_mask", torch.ones(1, dtype=torch.int32)),
        ("bias1", torch.ones(1)),
        ("a1_scale", torch.ones(1)),
        ("swiglu_limit", 1.0),
    ],
)
def test_whole_forward_rejects_unsupported_requests(field, value):
    with pytest.raises(NotImplementedError):
        bsd.run_moe_bs_decode_impl(_whole_forward_request(**{field: value}), "default")


@_requires_gfx95
def test_whole_forward_rejects_other_arch(monkeypatch):
    monkeypatch.setattr("aiter.jit.utils.chip_info.get_gfx_runtime", lambda: "gfx942")
    with pytest.raises(NotImplementedError):
        bsd.run_moe_bs_decode_impl(_whole_forward_request(), "default")


@_requires_gfx95
def test_whole_forward_rejects_unshuffled_weights():
    request = _whole_forward_request()
    w1 = request.w1.clone()
    request = replace(request, w1=w1)
    with pytest.raises(NotImplementedError):
        bsd.run_moe_bs_decode_impl(request, "default")


@_requires_gfx95
def test_whole_forward_passes_output_and_sort_policy(monkeypatch):
    """The caller's output buffer and sort policy reach the layer (no copy, no policy 0)."""
    seen = {}
    output = torch.empty((1, 256), dtype=torch.bfloat16)

    def fake(*args, **kwargs):
        seen["kwargs"] = kwargs
        return kwargs["out"]

    monkeypatch.setattr(bsd, "moe_bs_decode_forward", fake)
    request = replace(
        _whole_forward_request(), output=output, moe_sorting_dispatch_policy=1
    )
    assert bsd.run_moe_bs_decode_impl(request, "default") is output
    assert seen["kwargs"]["out"] is output
    assert seen["kwargs"]["dispatch_policy"] == 1


@_requires_gfx95
def test_fused_moe_numeric_selects_the_whole_forward():
    """The shipped GLM-5.3 token-8 row end to end: ``fused_moe`` -> registry -> kernels."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe, get_2stage_cfgs

    torch.manual_seed(0)
    tokens, experts, model, inter, topk = 8, 257, 6144, 256, 9
    cfg = get_2stage_cfgs(
        tokens,
        model,
        inter,
        experts,
        topk,
        torch.bfloat16,
        FP8,
        FP8,
        QuantType.per_1x128,
        True,
        ActivationType.Silu,
        False,
        0,
        0,
        True,
    )
    assert cfg.full_impl is not None, "the token-8 GLM-5.3 row did not select"
    assert cfg.full_impl.config == "default"

    x = (torch.randn(tokens, model, device="cuda") * 0.2).to(torch.bfloat16)
    scores = torch.rand(tokens, experts, device="cuda")
    topk_weights, topk_ids = torch.topk(scores, topk, dim=1)
    topk_weights = torch.softmax(topk_weights, dim=1)
    topk_ids = topk_ids.to(torch.int32)
    w1 = torch.randn(experts, 2 * inter, model, device="cuda") * 0.05
    w2 = torch.randn(experts, model, inter, device="cuda") * 0.05
    w1q, s1 = _quant_weights(w1)
    w2q, s2 = _quant_weights(w2)
    del w1, w2
    w1s = shuffle_weight(w1q)
    w2s = shuffle_weight(w2q)
    out = torch.empty((tokens, model), dtype=torch.bfloat16, device="cuda")
    returned = fused_moe(
        x,
        w1s,
        w2s,
        topk_weights,
        topk_ids,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x128,
        w1_scale=s1,
        w2_scale=s2,
        dtype=torch.bfloat16,
        output=out,
    )
    torch.cuda.synchronize()
    assert returned is out
    assert not torch.isnan(out).any()

    ref, scale = _reference(x, w1q, s1, w2q, s2, topk_ids, topk_weights)
    err = (out.double() - ref).abs()
    bound = _layer_bound(ref, scale, topk)
    assert not (err > bound).any(), float((err / bound).max())

    # EP keeps the row out of the whole-forward backend (dispatch only).
    ep = get_2stage_cfgs(
        tokens,
        model,
        inter,
        experts,
        topk,
        torch.bfloat16,
        FP8,
        FP8,
        QuantType.per_1x128,
        True,
        ActivationType.Silu,
        False,
        0,
        0,
        True,
        is_ep=True,
    )
    assert ep.full_impl is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
