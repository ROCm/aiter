# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import pytest
import torch

from aiter.fused_moe import moe_sorting
from aiter.ops.triton.moe.moe_lora import (
    moe_lora_expand,
    moe_lora_shrink,
    moe_lora_supported,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = pytest.mark.skipif(
    get_arch() != "gfx950", reason="moe_lora configs are gfx950-only"
)

LIMIT = 4.0


def generate_moe_lora_inputs(M, E, topk, inter, rank, ranks=1):
    """Make the inputs of both ops. With ranks > 1, the last E // ranks experts are
    local and the routes to the others are not in the sort."""
    weights, topk_ids = torch.rand((M, E), dtype=torch.float32, device="cuda").topk(
        topk
    )
    mask = None
    local = E // ranks
    if ranks > 1:
        mask = (torch.arange(E, device="cuda") >= E - local).int()
    block_m = 32 if M <= 2048 else 64
    ids, sorted_weights, expert_ids, num_valid_ids, _ = moe_sorting(
        topk_ids.int(), weights, E, 16, torch.bfloat16, block_m, mask
    )

    def randn(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    return {
        "t": randn(M, rank),
        "b": randn(local, 2 * inter, rank) / rank**0.5,
        "gate_up": randn(M, topk, 2 * inter) * 2,
        "a": randn(local, rank, inter) / inter**0.5,
        "u": torch.zeros((M, topk, rank), dtype=torch.float32, device="cuda"),
        "sorted_token_ids": ids,
        "sorted_expert_ids": expert_ids,
        "num_valid_ids": num_valid_ids,
        "sorted_weights": sorted_weights,
        "block_m": block_m,
    }


def _torch_routes(ids, expert_ids, num_valid_ids, block_m, M, topk):
    """Mask, token and (token, slot) row of each sorted row, and expert of each block.
    Rows without a route have index 0."""
    token = ids & 0xFFFFFF
    live = (torch.arange(ids.numel(), device=ids.device) < num_valid_ids[0]) & (
        token < M
    )
    token = torch.where(live, token, 0)
    row = torch.where(live, token * topk + (ids >> 24), 0)
    return live, token, row, expert_ids * live.view(-1, block_m).any(1)


def expand_torch(
    t, b, gate_up, sorted_token_ids, sorted_expert_ids, num_valid_ids, block_m
):
    """The torch path of moe_lora_expand: one bmm with a batch for each block."""
    M, topk, N = gate_up.shape
    live, token, row, expert = _torch_routes(
        sorted_token_ids, sorted_expert_ids, num_valid_ids, block_m, M, topk
    )
    t = (t[token] * live[:, None]).view(-1, block_m, t.shape[1])
    delta = torch.bmm(t, b[expert].transpose(1, 2))
    gate_up.view(-1, N).index_add_(0, row, delta.flatten(0, 1))
    return gate_up


def shrink_torch(
    gate_up,
    a,
    u,
    sorted_token_ids,
    sorted_expert_ids,
    num_valid_ids,
    sorted_weights,
    block_m,
    swiglu_limit,
):
    """The torch path of moe_lora_shrink. u must be zero."""
    M, topk, _ = gate_up.shape
    rank, inter = a.shape[1:]
    live, _, row, expert = _torch_routes(
        sorted_token_ids, sorted_expert_ids, num_valid_ids, block_m, M, topk
    )
    limit = swiglu_limit or math.inf
    pairs = gate_up.view(M * topk, -1)[row].float().view(-1, inter // 16, 2, 16)
    gate = pairs[:, :, 0].clamp(max=limit)
    up = pairs[:, :, 1].clamp(-limit, limit)
    act = (torch.nn.functional.silu(gate) * up).to(a.dtype).view(-1, block_m, inter)
    low = torch.bmm(act, a[expert].transpose(1, 2)).flatten(0, 1).float()
    weight = torch.where(live, sorted_weights, 0.0)
    u.view(-1, rank).index_add_(0, row, low * weight[:, None])
    return u


def _split(inputs):
    """The five tensors, the route arguments of both ops, and the route weights."""
    routes = {k: v for k, v in inputs.items() if "sorted" in k or k == "num_valid_ids"}
    routes["block_m"] = inputs["block_m"]
    weights = routes.pop("sorted_weights")
    return (inputs[k] for k in ("t", "b", "gate_up", "a", "u")), routes, weights


def _check(inputs, limit=LIMIT):
    (t, b, gate_up, a, u), routes, weights = _split(inputs)
    expected = expand_torch(
        t.float(), b.float(), gate_up.to(torch.float32, copy=True), **routes
    ).to(gate_up.dtype)
    assert not torch.equal(expected, gate_up)
    assert moe_lora_expand(t, b, gate_up, **routes) is gate_up
    torch.testing.assert_close(gate_up, expected, atol=4e-2, rtol=1e-2)

    expected = shrink_torch(
        gate_up, a.float(), u, **routes, sorted_weights=weights, swiglu_limit=limit
    )
    # Rows without a route keep their value.
    routed = expected.any(-1, keepdim=True)
    assert routed.any()
    result = torch.full_like(u, 7.0)
    assert (
        moe_lora_shrink(
            gate_up, a, result, **routes, sorted_weights=weights, swiglu_limit=limit
        )
        is result
    )
    expected = torch.where(routed, expected, 7.0)
    torch.testing.assert_close(result, expected, atol=4e-2, rtol=1e-2)


@pytest.mark.parametrize("M", [2, 40, 2100])
@pytest.mark.parametrize("rank", [16, 32, 64, 128])
@pytest.mark.parametrize("ranks", [1, 2])
def test_moe_lora(M, rank, ranks):
    """Both block sizes of the sort, all experts local or one half of them."""
    torch.manual_seed(0)
    _check(generate_moe_lora_inputs(M, 8, 3, 256, rank, ranks))


@pytest.mark.parametrize("limit", [0.0, math.inf, 1.0])
def test_moe_lora_wide(limit):
    """The width of DeepSeek-V4.1, with and without the clamp."""
    torch.manual_seed(0)
    _check(generate_moe_lora_inputs(40, 48, 6, 2304, 16), limit)


@pytest.mark.parametrize(
    "change",
    ["rank", "inter", "block_m", "wrong_block_m", "dtype", "strided", "cpu", "limit"],
)
def test_moe_lora_rejects(change):
    """Inputs outside the limits raise, and the outputs do not change."""
    torch.manual_seed(0)
    inputs = generate_moe_lora_inputs(
        8, 8, 3, 192 if change == "inter" else 256, 8 if change == "rank" else 16
    )
    (t, b, gate_up, a, u), routes, weights = _split(inputs)
    if change == "block_m":
        routes["block_m"] = 48
    elif change == "wrong_block_m":
        routes["block_m"] = 64
    elif change == "dtype":
        gate_up = gate_up.float()
    elif change == "strided":
        gate_up = gate_up.repeat(1, 2, 1)[:, ::2]
    elif change == "cpu":
        t = torch.zeros(t.shape, dtype=t.dtype, device="cpu")
        a = torch.zeros(a.shape, dtype=a.dtype, device="cpu")
    before = gate_up.clone()
    # The expand has no limit, and 2 * 192 columns are a multiple of 128.
    if change not in ("limit", "inter"):
        with pytest.raises(ValueError):
            moe_lora_expand(t, b, gate_up, **routes)
    with pytest.raises(ValueError):
        moe_lora_shrink(
            gate_up,
            a,
            u,
            **routes,
            sorted_weights=weights,
            swiglu_limit=-1.0 if change == "limit" else 0.0,
        )
    assert torch.equal(gate_up, before) and not u.any()


def test_moe_lora_supported(monkeypatch):
    """A caller asks this at startup, before it has inputs."""
    assert moe_lora_supported(16) == (True, "")
    ok, why = moe_lora_supported(48)
    assert not ok and "rank" in why
    monkeypatch.setattr(arch_info, "_CACHED_ARCH", "gfx942")
    ok, why = moe_lora_supported(16)
    assert not ok and "gfx942" in why
