# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Regression tests for fused route sorting, compact quantization and zeroing.

Run on gfx950 with: pytest -q op_tests/test_mxfp4_moe_sort_quant.py
No latency assertions: performance is measured separately on pinned revisions.
"""

import pytest
import torch

import aiter
import aiter.fused_moe as fm
from aiter import dtypes
from aiter.ops.quant import (
    fused_dynamic_mxfp4_quant_moe_sort,
    mxfp4_moe_sort_fwd,
    per_1x32_f4_quant,
)

ROUTES = [(513, 11, 2560), (513, 11, 4096), (512, 10, 4096)]
BLOCK_M = 32


@pytest.fixture(autouse=True)
def require_gfx950():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("fused MXFP4 sort/quant requires gfx950")


def inputs(tokens, experts, topk, hidden, concentrated=False):
    torch.manual_seed(1234 + tokens)
    x = torch.randn(tokens, hidden, dtype=dtypes.bf16, device="cuda")
    # Distinct magnitudes per group catch hidden-stride and scale-row mistakes.
    gains = 2.0 ** (torch.arange(hidden // 32, device="cuda") % 9 - 4)
    x = (x.float().view(tokens, -1, 32) * gains[None, :, None]).to(dtypes.bf16)
    x = x.view(tokens, hidden)
    slots = topk - 1 if experts == 513 else topk
    if concentrated:
        ids = torch.arange(slots, device="cuda").expand(tokens, -1).clone()
    else:
        ids = torch.stack(
            [torch.randperm(512, device="cuda")[:slots] for _ in range(tokens)]
        )
    if experts == 513:
        ids = torch.cat((ids, torch.full((tokens, 1), 512, device="cuda")), dim=1)
    weights = torch.rand(tokens, topk, dtype=dtypes.fp32, device="cuda")
    weights[:, 0] = (
        0  # A zero route weight must not suppress shared token quantization.
    )
    if experts == 513:
        weights[:, -1] = 1
    return x, ids.to(dtypes.i32), weights


def outputs(tokens, experts, topk, hidden, empty_moe=False):
    pairs = tokens * topk
    capacity = ((pairs + min(experts, pairs) * 31 + 31) // 32) * 32

    def guarded(size, dtype):
        storage = torch.full((size + 32,), 77, dtype=dtype, device="cuda")
        return storage[:size], storage[size:]

    buffers, guards = zip(
        *[
            guarded(capacity, dtypes.i32),
            guarded(capacity, dtypes.fp32),
            guarded(capacity // 32, dtypes.i32),
            guarded(2, dtypes.i32),
            guarded(0 if empty_moe else tokens * hidden, dtypes.bf16),
            guarded(tokens * hidden // 2, torch.uint8),
            guarded(tokens * hidden // 32, torch.uint8),
        ]
    )
    return list(buffers), guards


def invoke(x, ids, weights, buffers, experts, local=None):
    aiter.mxfp4_moe_sort_quant_fwd(x, ids, weights, *buffers, experts, local)


def check_result(x, ids, weights, buffers, guards, experts, local=None):
    tokens, hidden = x.shape
    count = tokens if local is None else min(tokens, local)
    sorted_ids, sorted_weights, sorted_experts, valid, moe, quant, scale = buffers
    valid_rows, local_rows = valid.cpu().tolist()
    assert local_rows == count
    source_ids = ids[:count].cpu()
    source_weights = weights[:count].cpu()
    expected = {
        (expert, token, slot): source_weights[token, slot].item()
        for token in range(count)
        for slot in range(ids.shape[1])
        if 0 <= (expert := source_ids[token, slot].item()) < experts
    }
    counts = torch.bincount(
        source_ids[(source_ids >= 0) & (source_ids < experts)].long(),
        minlength=experts,
    )
    assert valid_rows == sum(((n + 31) // 32) * 32 for n in counts.tolist())
    assert valid_rows <= sorted_ids.numel()
    route_ids = sorted_ids[:valid_rows].cpu().tolist()
    route_weights = sorted_weights[:valid_rows].cpu().tolist()
    block_experts = sorted_experts[: valid_rows // BLOCK_M].cpu().tolist()
    assert block_experts == sorted(block_experts)
    observed = {}
    for row, packed in enumerate(route_ids):
        token, slot = packed & 0xFFFFFF, packed >> 24
        if token == count:
            assert packed == count  # Padding uses slot zero and zero weight.
            assert route_weights[row] == 0
            continue
        assert 0 <= token < count and 0 <= slot < ids.shape[1]
        key = (block_experts[row // BLOCK_M], token, slot)
        assert key not in observed
        observed[key] = route_weights[row]
    assert observed == expected  # Canonical comparison tolerates atomic route order.
    if count:
        ref_quant, ref_scale = per_1x32_f4_quant(x[:count])
        torch.testing.assert_close(
            quant[: count * hidden // 2],
            ref_quant.view(torch.uint8).flatten(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            scale[: count * hidden // 32],
            ref_scale.view(torch.uint8).flatten(),
            rtol=0,
            atol=0,
        )
    if count == tokens:
        # Feed exactly the same route metadata to both scale-layout paths.
        _, generic_scale = fused_dynamic_mxfp4_quant_moe_sort(
            x,
            sorted_ids=sorted_ids,
            num_valid_ids=valid,
            token_num=tokens,
            topk=ids.shape[1],
            block_size=BLOCK_M,
            sorted_weights=sorted_weights,
            num_experts_upper_bound=experts,
        )
        expanded = mxfp4_moe_sort_fwd(
            scale.view(tokens, hidden // 32).view(dtypes.fp8_e8m0),
            sorted_ids,
            valid,
            tokens,
            hidden,
        )
        size = valid_rows * (hidden // 32)
        torch.testing.assert_close(
            expanded.view(torch.uint8).flatten()[:size],
            generic_scale.view(torch.uint8).flatten()[:size],
            rtol=0,
            atol=0,
        )
    assert torch.all(moe == 0)
    assert torch.all(quant[count * hidden // 2 :] == 77)
    assert torch.all(scale[count * hidden // 32 :] == 77)
    for guard in guards:
        assert torch.all(guard == 77)


@pytest.mark.parametrize("experts,topk,hidden", ROUTES)
@pytest.mark.parametrize("tokens", [1, 16, 64, 128])
@pytest.mark.parametrize("concentrated", [False, True])
def test_fused_sort_quant(experts, topk, hidden, tokens, concentrated):
    x, ids, weights = inputs(tokens, experts, topk, hidden, concentrated)
    # Invalid expert IDs are ignored, matching the existing sorting contract.
    ids[0, 0] = -1
    ids[0, 1] = experts
    buffers, guards = outputs(tokens, experts, topk, hidden)
    invoke(x, ids, weights, buffers, experts)
    check_result(x, ids, weights, buffers, guards, experts)


@pytest.mark.parametrize("hidden", [2560, 4096])
@pytest.mark.parametrize("local", [0, 1, 7, 16, 20])
@pytest.mark.parametrize("empty_moe", [False, True])
def test_local_tokens(hidden, local, empty_moe):
    x, ids, weights = inputs(16, 513, 11, hidden)
    buffers, guards = outputs(16, 513, 11, hidden, empty_moe)
    local_tensor = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    invoke(x, ids, weights, buffers, 513, local_tensor)
    check_result(x, ids, weights, buffers, guards, 513, local)


def test_graph_replay_changes_inputs_and_local_count():
    x, ids, weights = inputs(16, 513, 11, 2560)
    buffers, guards = outputs(16, 513, 11, 2560)
    local = torch.tensor([16], dtype=dtypes.i32, device="cuda")
    invoke(x, ids, weights, buffers, 513, local)  # Compile before capture.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke(x, ids, weights, buffers, 513, local)
    for seed, count in enumerate([16, 3, 0, 12]):
        new_x, new_ids, new_weights = inputs(16, 513, 11, 2560, seed % 2 == 0)
        x.copy_(new_x * (seed + 1))
        ids.copy_(new_ids)
        weights.copy_(new_weights * (seed + 1))
        local.fill_(count)
        for buffer in buffers:
            buffer.fill_(77)
        graph.replay()
        check_result(x, ids, weights, buffers, guards, 513, count)


@pytest.mark.parametrize(
    "case,message",
    [
        ("hidden", "hidden_states must be BF16"),
        ("noncontiguous", "all tensors must be contiguous"),
        ("quant", "incompatible fused sort/quant tensor sizes"),
        ("scale", "incompatible fused sort/quant tensor sizes"),
        ("moe", "moe_buf must be empty"),
        ("routing", "output routing buffers are too small"),
    ],
)
def test_reject_invalid_buffers(case, message):
    x, ids, weights = inputs(16, 513, 11, 2560)
    buffers, _ = outputs(16, 513, 11, 2560)
    if case == "hidden":
        x = x.float()
    elif case == "noncontiguous":
        x = x.T.contiguous().T
    else:
        index = {"quant": 5, "scale": 6, "moe": 4, "routing": 0}[case]
        buffers[index] = buffers[index][:-1]
    with pytest.raises(RuntimeError, match=message):
        invoke(x, ids, weights, buffers, 513)


@pytest.mark.parametrize(
    "experts,topk,hidden,tokens",
    [(512, 10, 2560, 16), (513, 11, 2048, 16), (513, 11, 2560, 129)],
)
def test_reject_unsupported_shapes(experts, topk, hidden, tokens):
    x, ids, weights = inputs(tokens, experts, topk, hidden)
    buffers, _ = outputs(tokens, experts, topk, hidden)
    with pytest.raises(RuntimeError, match="only"):
        invoke(x, ids, weights, buffers, experts)


def test_python_gate_preserves_fallback(monkeypatch):
    monkeypatch.setattr(fm, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(fm, "_fused_decode_sort_quant_disabled", False)
    x, ids, weights = inputs(16, 513, 11, 2560)
    kwargs = {
        "global_experts": 513,
        "block_m": 32,
        "quant_type": fm.QuantType.per_1x32,
        "q_dtype_a": dtypes.fp4x2,
        "q_dtype_w": dtypes.fp4x2,
        "activation": fm.ActivationType.Silu,
        "is_g1u1": True,
        "expert_mask": None,
        "need_local_topk_ids": False,
        "run_1stage": False,
        "stage1_is_flydsl": True,
        "hidden_pad": 0,
        "ksplit": 1,
    }
    assert fm._is_fused_decode_sort_quant_enabled(x, ids, weights, **kwargs)
    for key, value in [
        ("block_m", 16),
        ("run_1stage", True),
        ("stage1_is_flydsl", False),
        ("hidden_pad", 32),
        ("ksplit", 2),
        ("need_local_topk_ids", True),
    ]:
        assert not fm._is_fused_decode_sort_quant_enabled(
            x, ids, weights, **{**kwargs, key: value}
        )
    monkeypatch.setattr(fm, "get_gfx_runtime", lambda: "gfx942")
    assert not fm._is_fused_decode_sort_quant_enabled(x, ids, weights, **kwargs)
