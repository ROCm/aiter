# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Token-once MX quant of the gfx1250 grouped MoE above topk 8.

From 1025 tokens at wmma_rep >= 2, a model_dim 2560 topk 11 MoE (Qwen3.8-Flash-
Next) quantizes each token once: the token-multidest kernel writes the payload to
every routed row and one compact e8m0 row per token, and the scale rebuild lays
them out as gemm1 reads them. The route kernel it replaces quantizes every route;
both must give the same bytes, eagerly, in a CUDA graph replay, and through
fused_moe.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from aiter import ActivationType
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import moe_kernels
from aiter.ops.flydsl.grouped_moe_gfx1250 import (
    _use_fused_quant_preshuffle,
    flydsl_moe_scatter_preshuffle_scale,
)
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an AMD GPU"
)


def _require_gfx1250():
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("the token-multidest quant is gfx1250 only")


def _counted(monkeypatch, getter):
    original = getattr(moe_kernels, getter)
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(moe_kernels, getter, counted)
    return calls


def _routing(tokens, topk, experts, tile, valid, seed):
    """A route -> grouped row map as the contiguous grouped MoE lays it out: rows
    grouped by expert, each expert padded to the tile. Tokens past ``valid`` are
    routed to expert -1 and get DROPPED_ROUTE_ROW."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(tokens, experts, device="cuda", generator=g)
    expert = scores.topk(topk, dim=1).indices.flatten()
    n = expert.numel()
    keep = torch.arange(n, device="cuda") < valid * topk
    key = torch.where(keep, expert, experts)
    counts = torch.bincount(key, minlength=experts + 1)[:experts]
    padded = (counts + tile - 1) // tile * tile
    starts = torch.cumsum(padded, 0) - padded
    order = torch.sort(key * n + torch.arange(n, device="cuda")).indices
    sorted_key = key[order]
    rank = torch.arange(n, device="cuda") - torch.searchsorted(sorted_key, sorted_key)
    rows = torch.full((n,), DROPPED_ROUTE_ROW, dtype=torch.int32, device="cuda")
    kept = sorted_key < experts
    rows[order[kept]] = (starts[sorted_key[kept]] + rank[kept]).to(torch.int32)
    return rows, max(int(padded.sum()), tile)


def _hidden(tokens, dim, seed):
    """bf16 rows whose 32-wide blocks span 2^-40..2^40, with some all-zero blocks."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, dim // 32, 32, device="cuda", generator=g)
    exp = torch.randint(-40, 41, (tokens, dim // 32, 1), device="cuda", generator=g)
    x = x * torch.exp2(exp.float())
    x[torch.rand(tokens, dim // 32, device="cuda", generator=g) < 0.02] = 0
    return x.reshape(tokens, dim).to(torch.bfloat16)


def _route_quant(hidden, rows, topk, cm, wmma_rep, mode):
    """The per-route reference, into zeroed outputs so unrouted rows compare."""
    tokens, dim = hidden.shape
    pay = torch.zeros(
        (1, cm, dim if mode == "fp8" else dim // 2), dtype=torch.uint8, device="cuda"
    )
    scale = torch.zeros(
        (1, cm // wmma_rep, dim // 32 * wmma_rep), dtype=torch.uint8, device="cuda"
    )
    return moe_kernels.flydsl_moe_fused_quant_preshuffle(
        hidden.reshape(1, tokens, dim),
        1,
        cm,
        wmma_rep=wmma_rep,
        quant_mode=mode,
        masked_m=None,
        topids_to_rows=rows,
        source_topk=topk,
        out_payload=pay,
        out_scale=scale,
    )


def _compact_quant(hidden, rows, topk, cm, wmma_rep, mode, tile_k):
    """The grouped MoE's compact pair: token-once quant, then the scale rebuild."""
    tokens, dim = hidden.shape
    pay = torch.zeros(
        (1, cm, dim if mode == "fp8" else dim // 2), dtype=torch.uint8, device="cuda"
    )
    compact = torch.empty((tokens, dim // 32), dtype=torch.uint8, device="cuda")
    row_to_token = torch.full((cm,), -1, dtype=torch.int32, device="cuda")
    moe_kernels.flydsl_moe_fused_quant_preshuffle(
        hidden.reshape(1, tokens, dim),
        1,
        cm,
        wmma_rep=wmma_rep,
        quant_mode=mode,
        masked_m=None,
        topids_to_rows=rows,
        source_topk=topk,
        out_payload=pay,
        out_scale=compact,
        row_to_token=row_to_token,
    )
    scale = flydsl_moe_scatter_preshuffle_scale(
        compact, row_to_token, 1, cm, wmma_rep=wmma_rep, scale_k_per_tile=tile_k // 32
    )
    return pay, scale, row_to_token


@pytest.mark.parametrize(
    "dim,tokens,topk,wmma_rep,taken",
    [
        (2560, 1024, 11, 4, False),
        (2560, 1025, 11, 4, True),
        (2560, 2048, 11, 2, True),
        (2560, 16384, 11, 8, True),
        (2560, 4096, 11, 1, False),
        # Other MoEs past topk 8 keep the route kernel.
        (2560, 4096, 10, 4, False),
        (2560, 4096, 16, 8, False),
        (3584, 4096, 11, 4, False),
        (7168, 4096, 11, 4, False),
        # topk <= 8 keeps its own threshold.
        (2560, 512, 8, 4, False),
        (2560, 1023, 8, 4, False),
        (2560, 1024, 8, 4, True),
        (2560, 2048, 8, 1, True),
        (2560, 4096, 1, 4, False),
    ],
)
def test_gate(monkeypatch, dim, tokens, topk, wmma_rep, taken):
    _require_gfx1250()
    monkeypatch.delenv("AITER_FLYDSL_COMPACT_SCALE_MIN_TOKENS", raising=False)
    assert _use_fused_quant_preshuffle(dim, wmma_rep, "fp8", tokens, topk) is taken
    assert moe_kernels.compact_multidest_eligible(tokens, topk, wmma_rep, dim) is (
        taken or 1 < topk <= 8 and tokens >= 64
    )


def test_gate_follows_multidest_switch(monkeypatch):
    """With the token-multidest quant off the launch takes the route kernel, which
    needs grouped-size scales: the compact path must not be chosen."""
    _require_gfx1250()
    monkeypatch.setenv("AITER_FLYDSL_TOKEN_MULTIDEST_QUANT", "0")
    assert not _use_fused_quant_preshuffle(2560, 4, "fp8", 4096, 11)
    assert not _use_fused_quant_preshuffle(2560, 4, "fp8", 4096, 8)


@pytest.mark.parametrize(
    "tokens,valid,topk,dim,mode,wmma_rep,tile_k",
    [
        (1025, 1025, 11, 2560, "fp8", 4, 128),
        (1500, 1477, 11, 2560, "fp8", 4, 256),
        (2048, 2048, 11, 2560, "fp8", 4, 128),
        (2100, 2077, 11, 2560, "fp8", 4, 256),
        (2049, 2000, 11, 2560, "fp8", 2, 128),
        (4100, 4000, 11, 2560, "fp8", 8, 256),
        (2200, 2150, 11, 2560, "fp4", 4, 256),
        (2300, 2200, 11, 2560, "fp4", 2, 128),
        (4096, 4096, 11, 2560, "fp4", 8, 256),
    ],
)
def test_compact_matches_route_kernel(
    monkeypatch, tokens, valid, topk, dim, mode, wmma_rep, tile_k
):
    """Payload, scales and row map of the compact pair against the route kernel,
    with routes to expert -1 (dropped) and rows of tile padding in between."""
    _require_gfx1250()
    route_calls = _counted(
        monkeypatch, "_get_compiled_fused_quant_preshuffle_route_ksplit"
    )
    compact_calls = _counted(monkeypatch, "_get_compiled_token_multidest_compact_quant")
    rows, cm = _routing(tokens, topk, 128, max(64, 16 * wmma_rep), valid, seed=tokens)
    hidden = _hidden(tokens, dim, seed=topk)

    ref_pay, ref_scale = _route_quant(hidden, rows, topk, cm, wmma_rep, mode)
    assert route_calls and not compact_calls
    pay, scale, row_to_token = _compact_quant(
        hidden, rows, topk, cm, wmma_rep, mode, tile_k
    )
    assert compact_calls and compact_calls[-1]["topk"] == topk
    torch.cuda.synchronize()

    assert torch.equal(pay, ref_pay), "payload differs from the route kernel"
    assert torch.equal(scale, ref_scale), "scales differ from the route kernel"
    expect = torch.full((cm,), -1, dtype=torch.int32, device="cuda")
    live = rows >= 0
    token = torch.arange(rows.numel(), device="cuda", dtype=torch.int32) // topk
    expect[rows[live].long()] = token[live]
    assert torch.equal(row_to_token, expect)


def test_cuda_graph_replay(monkeypatch):
    """Captured once, the compact pair follows new hidden states on replay."""
    _require_gfx1250()
    compact_calls = _counted(monkeypatch, "_get_compiled_token_multidest_compact_quant")
    tokens, topk, dim, wmma_rep = 2048, 11, 2560, 4
    rows, cm = _routing(tokens, topk, 128, 64, tokens - 5, seed=3)
    hidden = _hidden(tokens, dim, seed=4)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _compact_quant(hidden, rows, topk, cm, wmma_rep, "fp8", 128)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = _compact_quant(hidden, rows, topk, cm, wmma_rep, "fp8", 128)
    torch.cuda.current_stream().wait_stream(stream)
    assert compact_calls

    for seed in (5, 6):
        hidden.copy_(_hidden(tokens, dim, seed=seed))
        graph.replay()
        ref_pay, ref_scale = _route_quant(hidden, rows, topk, cm, wmma_rep, "fp8")
        torch.cuda.synchronize()
        assert torch.equal(out[0], ref_pay)
        assert torch.equal(out[1], ref_scale)


def _grouped_moe_runner():
    path = Path(__file__).parent / "flydsl_tests" / "test_flydsl_grouped_gemm.py"
    spec = importlib.util.spec_from_file_location("_compact_quant_grouped_moe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "tokens,data_format",
    [(1024, "a8w4"), (1025, "a8w4"), (3000, "a8w4"), (2048, "a4w4")],
)
def test_fused_moe_matches_route_quant(monkeypatch, tokens, data_format):
    """Qwen3.8-Flash-Next's MoE (512 routed experts and the shared one, topk 11)
    through fused_moe: from 1025 tokens the grouped MoE quantizes each token once,
    and its output is bitwise that of the per-route quant, which
    AITER_FLYDSL_TOKEN_MULTIDEST_QUANT=0 selects."""
    _require_gfx1250()
    default_device = torch.get_default_device()
    try:
        runner = _grouped_moe_runner()
        compact_calls = _counted(
            monkeypatch, "_get_compiled_token_multidest_compact_quant"
        )
        inputs = []
        fused_moe = runner.fused_moe

        def capture(*args, **kwargs):
            inputs.append((args, kwargs))
            return fused_moe(*args, **kwargs)

        monkeypatch.setattr(runner, "fused_moe", capture)
        # Only the two quant paths are compared; the grouped GEMM tests check the
        # MoE against torch.
        monkeypatch.setattr(
            runner, "_torch_moe_ref", lambda hidden, *a, **k: torch.zeros_like(hidden)
        )
        if data_format == "a8w4":
            monkeypatch.setenv("AITER_FORCE_A8W4", "1")
        out, _, _, _ = runner._run_grouped_via_fused_moe(
            experts=513,
            tokens=tokens,
            topk=11,
            model_dim=2560,
            inter_dim=640,
            data_format=data_format,
            activation=ActivationType.Silu,
            use_bias=False,
            shared_experts=1,
        )
        assert bool(compact_calls) is (tokens > 1024)

        compact_calls.clear()
        monkeypatch.setenv("AITER_FLYDSL_TOKEN_MULTIDEST_QUANT", "0")
        args, kwargs = inputs[-1]
        route = fused_moe(*args, **kwargs)
        assert not compact_calls
        assert torch.equal(out, route), "fused_moe output differs from route quant"
    finally:
        torch.set_default_device(default_device)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
