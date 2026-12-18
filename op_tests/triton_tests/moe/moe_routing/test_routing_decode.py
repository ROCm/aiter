# SPDX-License-Identifier: MIT
"""Stable decode routing checks, including concentrated multi-tile experts."""

import importlib

import pytest
import torch

from aiter.ops.triton.utils._triton.arch_info import get_arch


def make_logits(batch, pattern, dtype=torch.float32):
    gen = torch.Generator(device="cuda").manual_seed(1205 + batch)
    logits = torch.randn((batch, 128), dtype=dtype, device="cuda", generator=gen)
    if pattern == "tied":
        logits.zero_()
    elif pattern == "concentrated":
        logits[:, :4] += 100
    elif pattern == "skewed":
        logits[:, :16] += 4
    elif pattern == "uniform":
        ids = torch.arange(batch * 4, device="cuda").reshape(batch, 4) % 128
        logits.fill_(-100)
        logits.scatter_(1, ids, 1)
    else:
        assert pattern == "random"
    return logits


def tensors(result):
    rd, gather, scatter = result
    return (
        rd.gate_scal,
        rd.expt_hist,
        rd.expt_data.hist,
        rd.expt_data.token_offs_raw,
        rd.expt_data.token_offs_pad,
        rd.expt_data.block_pid_map,
        gather,
        scatter,
        rd.topk_ids,
    )


def assert_exact(a, b):
    assert a[0].block_m == b[0].block_m
    for actual, expected in zip(tensors(a), tensors(b)):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("batch", [16, 17, 168, 256, 257])
@pytest.mark.parametrize(
    "pattern", ["random", "uniform", "tied", "skewed", "concentrated"]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_routing_decode_exact(monkeypatch, batch, pattern, dtype):
    if get_arch() != "gfx1250":
        pytest.skip("Decode routing is opt-in for gfx1250.")
    mod = importlib.import_module("aiter.ops.triton.moe.moe_routing.routing")
    monkeypatch.setattr(mod, "_USE_HERD", False)
    logits = make_logits(batch, pattern, dtype)
    monkeypatch.setattr(mod, "_FUSED_ROUTING_DECODE", False)
    stock = mod.routing(logits, 4, sm_first=False)
    reference = mod.routing_torch(logits, 4, sm_first=False)
    monkeypatch.setattr(mod, "_FUSED_ROUTING_DECODE", True)
    candidate = mod.routing(logits, 4, sm_first=False)
    assert_exact(candidate, stock)
    for actual, expected in zip(tensors(candidate)[1:8], tensors(reference)[1:8]):
        assert torch.equal(actual.to(torch.int32), expected.to(torch.int32))
    torch.testing.assert_close(
        candidate[0].gate_scal, reference[0].gate_scal, rtol=0.01, atol=0.001
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay_result = mod.routing(logits, 4, sm_first=False)
    for value in tensors(replay_result):
        value.fill_(float("nan") if value.is_floating_point() else 0x5A5A)
    logits.copy_(
        make_logits(
            batch, "concentrated" if pattern != "concentrated" else "random", dtype
        )
    )
    monkeypatch.setattr(mod, "_FUSED_ROUTING_DECODE", False)
    changed_stock = mod.routing(logits, 4, sm_first=False)
    graph.replay()
    torch.cuda.synchronize()
    assert_exact(replay_result, changed_stock)
