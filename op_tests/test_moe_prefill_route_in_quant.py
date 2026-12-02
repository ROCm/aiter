# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 TP prefill MoE route: one route launch, rows placed by the quant.

End to end: ``fused_moe`` on this route is bitwise equal to the launches it
replaces (counter fill, moe_route_lds, psum remap), eager and in graph replay.
"""

import argparse
import contextlib
import importlib.util
import os
import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, run_perftest
from aiter.utility.graph_alloc import ROUTES_INSIDE_CAPTURE

gm = importlib.import_module("aiter.ops.flydsl.grouped_moe_gfx1250")
fm = importlib.import_module("aiter.fused_moe")
# No batch passes the gate, so the grouped MoE takes the split route.
SPLIT_ROUTE = mock.patch.object(gm, "tp_route_rows_fit", lambda *_: False)

# tokens, experts, topk, model_dim, inter_dim, format. MiniMax-M3 TP4 (128
# routed + the shared expert) where the quant splits K and where it does not
# (9000 tokens), its fp8 activations, and the smallest and largest expert bits.
MOE_CASES = [
    (4536, 129, 5, 6144, 768, "a4w4"),
    (9000, 129, 5, 6144, 768, "a4w4"),
    (2048, 129, 5, 6144, 768, "a8w4"),
    (1024, 64, 8, 7168, 2048, "a4w4"),
    (700, 256, 6, 4096, 2048, "a8w4"),
]
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="gfx1250 prefill route",
)


def make_ids(tokens, experts, topk, seed, pad_from=None):
    """Top-(topk - 1) of the routed experts plus the last (shared) expert.
    With pad_from, rows from there on and every 7th token's second route are
    -1 (dropped)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(tokens, experts - 1, generator=g, device="cuda")
    w, ids = torch.topk(torch.softmax(logits, -1), topk - 1, dim=-1)
    ids = torch.cat([ids, torch.full((tokens, 1), experts - 1, device="cuda")], 1)
    w = torch.cat([w, torch.ones(tokens, 1, device="cuda")], 1)
    ids, w = ids.to(torch.int32).contiguous(), w.float().contiguous()
    if pad_from is not None:
        ids[pad_from:], w[pad_from:] = -1, 0
        ids[:pad_from:7, 1], w[:pad_from:7, 1] = -1, 0
    return ids, w


def state_is_zero(experts):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = gm.current_raw_stream(device)
    buf = gm._tp_route_state.eager_cached(experts, device, stream)
    return buf is not None and not bool(buf.any())


@contextlib.contextmanager
def token_multidest_a1_quant():
    """The route needs the token-multidest A1 quant: no A-preshuffle, which a
    tuned row may ask for (a MiniMax-M3 table does at 4097-8192 tokens), and
    not the compact-scale pair, which main picks from 1024 tokens on."""
    find = gm._find_grouped_config
    no_apre = lambda **k: (r := find(**k)) and {**r, "a_preshuffle": "0"}
    env = {"AITER_FLYDSL_COMPACT_SCALE_MIN_TOKENS": str(1 << 30)}
    find_patch = mock.patch.object(gm, "_find_grouped_config", no_apre)
    with mock.patch.dict(os.environ, env), find_patch:
        yield


def moe_case(tokens, experts=129, topk=5, dim=6144, inter=768, fmt="a4w4"):
    """fused_moe(x, ids, w) with the grouped-GEMM reference test's weights,
    and a hidden state for it."""
    path = Path(__file__).parent / "flydsl_tests/test_flydsl_grouped_gemm.py"
    spec = importlib.util.spec_from_file_location("_route_in_quant_ref", path)
    ref = importlib.util.module_from_spec(spec)
    default = torch.get_default_device()  # the module sets cuda when it loads
    spec.loader.exec_module(ref)
    captured = []
    ref.fused_moe = lambda *a, **k: captured.append((a, k)) or torch.zeros_like(a[0])
    ref._torch_moe_ref = lambda hidden, *a, **k: torch.zeros_like(hidden)
    torch.set_default_device("cuda")
    try:
        ref._run_grouped_via_fused_moe(
            experts=experts, tokens=tokens, topk=topk, model_dim=dim,
            inter_dim=inter, data_format=fmt, activation=fm.ActivationType.Swiglu,
            use_bias=False, seed=0,
        )  # fmt: skip
    finally:
        torch.set_default_device(default)
    args, kwargs = captured[-1]
    hidden = (torch.randn(tokens, dim, device="cuda") * 0.5).bfloat16()
    moe = lambda x, ids, w: fm.fused_moe(x, *args[1:3], w, ids, *args[5:], **kwargs)
    return moe, hidden


def _capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def _kernels(fn, *args):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        fn(*args)
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type.name == "CUDA"]


def check_moe(tokens, experts=129, topk=5, *shape):
    """fused_moe on this route equals the split route, bitwise, with two fewer
    kernels: eager, with dropped routes, and in a two-layer graph whose routes
    change between replays."""
    moe, hidden = moe_case(tokens, experts, topk, *shape)
    ids, w = make_ids(tokens, experts, topk, 4, tokens - 7)
    with SPLIT_ROUTE:
        base, base_names = moe(hidden, ids, w), _kernels(moe, hidden, ids, w)
    out = [moe(hidden, ids, w) for _ in range(3)]
    names = _kernels(moe, hidden, ids, w)
    assert all(torch.equal(o, base) for o in out) and state_is_zero(experts)
    assert "moe_route_lds_psum_sc" in names and len(names) == len(base_names) - 2
    assert not any("psum_remap" in n or "FillFunctor" in n for n in names)

    def two_layers():
        return (g1 := moe(hidden, ids, w)), moe(g1, ids, w)

    graph, graph_out = _capture(two_layers)
    for seed, pad_from in ((6, None), (7, tokens // 2)):
        for dst, src in zip((ids, w), make_ids(tokens, experts, topk, seed, pad_from)):
            dst.copy_(src)
        graph.replay()
        with SPLIT_ROUTE:
            eager = two_layers()
        assert all(map(torch.equal, graph_out, eager)) and state_is_zero(experts)


@pytest.mark.parametrize("case", MOE_CASES, ids=str)
def test_moe_matches_split_route(case):
    with token_multidest_a1_quant():
        check_moe(*case)


def test_moe_default_config_takes_route():
    """MiniMax-M3 as shipped: 410 tokens (2050 routes, just past the
    single-workgroup route) take this route. A retune that moves that row to
    A-preshuffle or the compact-scale pair fails here on purpose."""
    check_moe(410)


@pytest.mark.parametrize(
    "eager_first",
    [
        pytest.param(
            False,
            marks=pytest.mark.skipif(not ROUTES_INSIDE_CAPTURE, reason="torch < 2.10"),
        ),
        True,
    ],
)
def test_capture_route_state(eager_first):
    """A capture shares the eager counter, or, with none yet, builds its own
    that every replay zeroes; either way replays match the eager result."""
    with token_multidest_a1_quant():
        moe, hidden = moe_case(2048)
        ids, w = make_ids(2048, 129, 5, 11)
        expect = moe(hidden, ids, w)
        if not eager_first:
            gm._tp_route_state.cache_clear()
        graph, out = _capture(lambda: moe(hidden, ids, w))
        assert state_is_zero(129) == eager_first
        for _ in range(2):
            graph.replay()
            assert torch.equal(out, expect)
        assert torch.equal(moe(hidden, ids, w), expect) and state_is_zero(129)


@benchmark()
def bench(tokens, experts, topk, dim, inter, fmt):
    """The whole fused_moe call on the split route and on this one."""
    moe, hidden = moe_case(tokens, experts, topk, dim, inter, fmt)
    ids, w = make_ids(tokens, experts, topk, 3)
    with SPLIT_ROUTE:
        base, split_us = run_perftest(moe, hidden, ids, w)
    out, us = run_perftest(moe, hidden, ids, w)
    err = int((out != base).sum())
    assert err == 0, f"{err} elements differ from the split route"
    assert state_is_zero(experts), "the one-launch route did not run"
    ret, numel = {"gfx": get_gfx_runtime()}, ids.numel()
    for name, t in (("split", split_us), ("one_launch", us)):
        ret[f"{name} us"], ret[f"{name} err"] = t, err
        # gemm1 (dim x 2 inter) and gemm2 (inter x dim) per route; bf16 rows in
        # and out plus both gemms' quantized activations (a byte per element).
        ret[f"{name} TFLOPS"] = 6 * numel * dim * inter / t / 1e6
        ret[f"{name} TB/s"] = (2 * hidden.nbytes + numel * (dim + inter)) / t / 1e6
    return ret


def main():
    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning("prefill route: unsupported on %s", get_gfx_runtime())
        return 0
    parser = argparse.ArgumentParser(description="gfx1250 TP prefill MoE route")
    parser.add_argument("-t", "--tokens", type=int, nargs="*", default=None)
    tokens = parser.parse_args().tokens
    cases = [(t,) + c[1:] for c in MOE_CASES for t in tokens or [c[0]]]
    with token_multidest_a1_quant():
        df = pd.DataFrame([bench(*c) for c in cases]).to_markdown(index=False)
    aiter.logger.info("fused_moe, split route vs one launch (markdown):\n%s", df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
