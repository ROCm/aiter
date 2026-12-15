# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import functools
import statistics
import sys

import pandas as pd
import pytest
import torch

from aiter import ActivationType, QuantType, dtypes, get_gfx
from aiter.ops.flydsl import fused_moe_gfx942
from aiter.ops.moe_decode_v41_gfx942 import (
    MOE_BATCH1_GFX942_SHAPE,
    MOE_SMALLBATCH_GFX942_MAX_TOKENS,
    _gateup,
    moe_batch1_gfx942,
    moe_batch1_gfx942_supported,
    moe_smallbatch_gfx942,
    moe_smallbatch_gfx942_supported,
)
from aiter.ops.shuffle import shuffle_weight

EXPERTS, TOPK, HIDDEN, INTER = MOE_BATCH1_GFX942_SHAPE
LIMIT = 10.0

requires_gfx942 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx942",
    reason="moe_batch1_gfx942 runs on gfx942 only",
)


def _quant_rows(w):
    scale = w.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 240.0
    return (w / scale).to(dtypes.fp8), scale


@functools.lru_cache(maxsize=1)
def weights():
    """DeepSeek-V4.1-Flash TP4's expert weights: per-channel FP8, preshuffled as
    the FlyDSL kernels read them, and the unshuffled values for the reference."""
    torch.manual_seed(0)
    w1q = torch.empty(EXPERTS, 2 * INTER, HIDDEN, dtype=dtypes.fp8, device="cuda")
    w1s = torch.empty(EXPERTS, 2 * INTER, 1, dtype=dtypes.fp32, device="cuda")
    w2q = torch.empty(EXPERTS, HIDDEN, INTER, dtype=dtypes.fp8, device="cuda")
    w2s = torch.empty(EXPERTS, HIDDEN, 1, dtype=dtypes.fp32, device="cuda")
    for e in range(EXPERTS):
        w1q[e], w1s[e] = _quant_rows(
            torch.randn(2 * INTER, HIDDEN, device="cuda") * 0.02
        )
        w2q[e], w2s[e] = _quant_rows(torch.randn(HIDDEN, INTER, device="cuda") * 0.02)
    shuffled = (
        shuffle_weight(w1q, layout=(16, 16)),
        shuffle_weight(w2q, layout=(16, 16)),
    )
    return shuffled, (w1q, w1s, w2q, w2s)


def make_case(seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randperm(EXPERTS - 1, generator=g)[: TOPK - 1].tolist() + [EXPERTS - 1]
    tw = torch.rand(TOPK - 1, generator=g).tolist() + [1.0]
    x = torch.randn(1, HIDDEN, generator=g).to(dtypes.bf16)
    return (
        x.cuda(),
        torch.tensor([ids], dtype=dtypes.i32, device="cuda"),
        torch.tensor([tw], dtype=dtypes.fp32, device="cuda"),
    )


def run(x, ids, tw, count=None):
    (w1, w2), (_, w1s, _, w2s) = weights()
    return moe_batch1_gfx942(x, w1, w2, tw, ids, w1s, w2s, LIMIT, count)


def run_fused_moe(x, ids, tw, flydsl_only=False):
    """The gfx942 FlyDSL MoE entry; flydsl_only keeps its batch-1 FlyDSL kernels."""
    (w1, w2), (_, w1s, _, w2s) = weights()
    supported = fused_moe_gfx942.moe_batch1_gfx942_supported
    if flydsl_only:
        fused_moe_gfx942.moe_batch1_gfx942_supported = lambda *args: False
    try:
        return fused_moe_gfx942.run_flydsl_moe_gfx942(
            x,
            w1,
            w2,
            tw,
            ids,
            ActivationType.Silu,
            QuantType.per_Token,
            w1s,
            w2s,
            None,
            None,
            0,
            fused_moe_gfx942.default_config(1),
            LIMIT,
        )
    finally:
        fused_moe_gfx942.moe_batch1_gfx942_supported = supported


def reference(x, ids, tw):
    """fp64: each route's clamped SiLU activation and the weighted sum of the
    routes' Down rows."""
    _, (w1q, w1s, w2q, w2s) = weights()
    out, acts = torch.zeros(HIDDEN, dtype=torch.float64, device="cuda"), []
    for s, e in enumerate(ids[0].tolist()):
        g, u = ((w1q[e].double() * w1s[e].double()) @ x[0].double()).split(INTER)
        g, u = g.clamp(max=LIMIT), u.clamp(-LIMIT, LIMIT)
        act = g * torch.sigmoid(g) * u
        acts.append(act)
        out += tw[0, s].double() * ((w2q[e].double() * w2s[e].double()) @ act)
    return out, torch.stack(acts)


def run_case(seed):
    x, ids, tw = make_case(seed)
    new = run(x, ids, tw)
    flydsl = run_fused_moe(x, ids, tw, flydsl_only=True)
    ref, exact_act = reference(x, ids, tw)
    (w1, _), (_, w1s, _, _) = weights()
    act = torch.empty(TOPK, INTER, dtype=dtypes.bf16, device="cuda")
    _gateup(act, x, w1, w1s, ids, LIMIT, ids, False)
    flydsl_runs = [run_fused_moe(x, ids, tw, flydsl_only=True) for _ in range(5)]
    return {
        "seed": seed,
        "dispatch_runs_it": torch.equal(run_fused_moe(x, ids, tw), new),
        "max |ref|": ref.abs().max().item(),
        "max err": (new.double()[0] - ref).abs().max().item(),
        "FlyDSL max err": (flydsl.double()[0] - ref).abs().max().item(),
        "act off the rounded exact": int((act != exact_act.to(dtypes.bf16)).sum()),
        "same bits over 5 runs": all(
            torch.equal(run(x, ids, tw), new) for _ in range(5)
        ),
        "FlyDSL bits moving over 5 runs": sum(
            int((r != flydsl).sum()) for r in flydsl_runs
        ),
    }


@requires_gfx942
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_one_token_moe(seed):
    row = run_case(seed)
    assert row["dispatch_runs_it"], row
    assert row["max err"] <= 2**-6 * row["max |ref|"], row
    assert row["act off the rounded exact"] <= TOPK * INTER // 1000, row
    assert row["same bits over 5 runs"], row


@requires_gfx942
def test_count_pad_routes_and_graph_replay():
    x, ids, tw = make_case(4)
    out = run(x, ids, tw)
    one, zero = (torch.tensor([n], dtype=dtypes.i32, device="cuda") for n in (1, 0))
    assert torch.equal(run(x, ids, tw, one), out)
    assert not run(x, ids, tw, zero).any()
    pad_ids, zero_tw = ids.clone(), tw.clone()
    pad_ids[0, 2], zero_tw[0, 2] = -1, 0.0
    assert torch.equal(run(x, pad_ids, tw), run(x, ids, zero_tw))
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run(x, ids, tw)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        captured = run(x, ids, tw)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, out)


def _backed(t):
    """`t` as a view of the first EXPERTS rows of a buffer one expert longer: a
    read past the last expert lands in that buffer instead of faulting."""
    buf = torch.empty((EXPERTS + 1, *t.shape[1:]), dtype=t.dtype, device=t.device)
    buf[:EXPERTS].copy_(t)
    buf[EXPERTS:].copy_(t[:1])
    return buf[:EXPERTS]


@requires_gfx942
def test_an_inactive_token_reads_no_weight():
    """A padded token's ids are unspecified and may lie past the last expert."""
    x, ids, tw = make_case(5)
    (w1, w2), (_, w1s, _, w2s) = weights()
    w1, w1s = _backed(w1), _backed(w1s)
    one, zero = (torch.tensor([n], dtype=dtypes.i32, device="cuda") for n in (1, 0))
    past = torch.full_like(ids, EXPERTS)
    for route_ids, count in ((ids, zero), (past, zero), (past, one)):
        act = torch.full((TOPK, INTER), 7.0, dtype=dtypes.bf16, device="cuda")
        _gateup(act, x, w1, w1s, route_ids, LIMIT, count, True)
        assert (act == 7.0).all(), (route_ids, count)
    out = moe_batch1_gfx942(x, w1, w2, tw, past, w1s, w2s, LIMIT, zero)
    assert not out.any()


@requires_gfx942
def test_refuses_what_it_cannot_run():
    x, ids, tw = make_case(5)
    (w1, w2), (_, w1s, _, w2s) = weights()

    def supported(**change):
        args = {
            "hidden_states": x,
            "w1": w1,
            "w2": w2,
            "w1_scale": w1s,
            "w2_scale": w2s,
            "topk_ids": ids,
            "topk_weight": tw,
            "swiglu_limit": LIMIT,
        }
        return moe_batch1_gfx942_supported(**{**args, **change})

    assert supported()
    assert not supported(w1=w1[:-1])
    assert not supported(hidden_states=torch.cat((x, x)))
    assert not supported(hidden_states=x.half())
    assert not supported(topk_ids=ids[:, :6].contiguous())
    assert not supported(topk_weight=tw.to(dtypes.bf16))
    assert not supported(w2_scale=None)
    assert not supported(swiglu_limit=None)


def make_tokens(seed, tokens, pool=EXPERTS - 1):
    """`tokens` decode tokens routed to 6 of the first `pool` experts each, plus
    the shared one."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = [
        torch.randperm(pool, generator=g)[: TOPK - 1].tolist() + [EXPERTS - 1]
        for _ in range(tokens)
    ]
    tw = torch.cat(
        (torch.rand(tokens, TOPK - 1, generator=g), torch.ones(tokens, 1)), 1
    )
    x = (torch.randn(tokens, HIDDEN, generator=g) * 2).to(dtypes.bf16)
    return (
        x.cuda(),
        torch.tensor(ids, dtype=dtypes.i32, device="cuda"),
        tw.to(dtypes.fp32).cuda(),
    )


def run_small(x, ids, tw, count=None):
    (w1, w2), (_, w1s, _, w2s) = weights()
    return moe_smallbatch_gfx942(x, w1, w2, tw, ids, w1s, w2s, LIMIT, count)


def run_each(x, ids, tw):
    """Each token through the one-token kernels."""
    return torch.cat(
        [run(x[t : t + 1], ids[t : t + 1], tw[t : t + 1]) for t in range(x.shape[0])]
    )


@requires_gfx942
@pytest.mark.parametrize("tokens", [2, 5, 16])
@pytest.mark.parametrize("pool", [EXPERTS - 1, 16])
def test_small_batch_rows_have_the_batch1_bits(tokens, pool):
    """2 to 16 tokens: every row has the bits the one-token kernels give that
    token, so a token's output does not depend on the batch around it. A pool of
    16 experts gives experts with more than one item."""
    x, ids, tw = make_tokens(10 + tokens, tokens, pool)
    (w1, w2), (_, w1s, _, w2s) = weights()
    out = run_small(x, ids, tw)
    assert torch.equal(out, run_each(x, ids, tw))
    assert all(torch.equal(run_small(x, ids, tw), out) for _ in range(3))
    dispatched = fused_moe_gfx942.run_flydsl_moe_gfx942(
        x,
        w1,
        w2,
        tw,
        ids,
        ActivationType.Silu,
        QuantType.per_Token,
        w1s,
        w2s,
        None,
        None,
        0,
        fused_moe_gfx942.default_config(tokens),
        LIMIT,
    )
    assert torch.equal(dispatched, out)


@requires_gfx942
def test_small_batch_count_pads_and_graph_replay():
    """Rows at and past the count come out zero and read no weight; a -1 route
    is a zero weight; a captured graph replays the eager result."""
    x, ids, tw = make_tokens(20, 8)
    out = run_small(x, ids, tw)
    five = torch.tensor([5], dtype=dtypes.i32, device="cuda")
    ids_past = ids.clone()
    ids_past[5:] = EXPERTS
    counted = run_small(x, ids_past, tw, five)
    assert torch.equal(counted[:5], out[:5]) and not counted[5:].any()
    pad_ids, zero_tw = ids.clone(), tw.clone()
    pad_ids[3, 1], zero_tw[3, 1] = -1, 0.0
    assert torch.equal(run_small(x, pad_ids, tw), run_small(x, ids, zero_tw))
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run_small(x, ids, tw)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        captured = run_small(x, ids, tw)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, out)


@requires_gfx942
def test_small_batch_refuses_what_it_cannot_run():
    x, ids, tw = make_tokens(30, 4)
    (w1, w2), (_, w1s, _, w2s) = weights()

    def supported(**change):
        args = {
            "hidden_states": x,
            "w1": w1,
            "w2": w2,
            "w1_scale": w1s,
            "w2_scale": w2s,
            "topk_ids": ids,
            "topk_weight": tw,
            "swiglu_limit": LIMIT,
        }
        return moe_smallbatch_gfx942_supported(**{**args, **change})

    big = MOE_SMALLBATCH_GFX942_MAX_TOKENS + 1
    assert supported()
    assert not supported(hidden_states=x[:1], topk_ids=ids[:1], topk_weight=tw[:1])
    assert not supported(
        hidden_states=x[:1].expand(big, -1).contiguous(),
        topk_ids=ids[:1].expand(big, -1).contiguous(),
        topk_weight=tw[:1].expand(big, -1).contiguous(),
    )
    assert not supported(hidden_states=x.half())
    assert not supported(topk_ids=ids[:, :6].contiguous())
    assert not supported(topk_weight=tw[:3])
    assert not supported(w1=w1[:-1])
    assert not supported(swiglu_limit=None)


def cold_us_per_call(routings=40, passes=5, replays=20):
    """One CUDA graph per path over `routings` routings (their experts do not fit
    in MALL together), passes interleaved; median microseconds a call."""
    cases = [make_case(100 + i) for i in range(routings)]

    def graph_of(fn):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for case in cases:
                fn(*case)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for case in cases:
                fn(*case)
        return graph

    graphs = {
        "FlyDSL batch-1": graph_of(lambda *c: run_fused_moe(*c, flydsl_only=True)),
        "moe_batch1_gfx942": graph_of(run),
    }
    times = {name: [] for name in graphs}
    for p in range(passes):
        for name in graphs if p % 2 == 0 else reversed(list(graphs)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            end.record()
            torch.cuda.synchronize()
            times[name].append(start.elapsed_time(end) * 1000 / replays / routings)
    return {name: round(statistics.median(t), 2) for name, t in times.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DeepSeek-V4.1-Flash TP4 one-token MoE on gfx942 vs the FlyDSL batch-1 kernels"
    )
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx() != "gfx942":
        print("[skip] moe_batch1_gfx942 runs on gfx942 only")
        sys.exit(0)
    print(
        pd.DataFrame([run_case(seed) for seed in range(args.seeds)]).to_markdown(
            index=False
        )
    )
    print(cold_us_per_call())
