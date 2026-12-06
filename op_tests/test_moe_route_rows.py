# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ordinary TP MoE route rows: integer contracts and public-wrapper timing."""

import argparse
import itertools

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx, get_gfx_runtime
from aiter.ops.flydsl.moe_kernels import flydsl_moe_topids_to_rows
from aiter.test_common import benchmark, checkAllclose, run_perftest


def make_ids(tokens, topk, experts, distribution):
    ids = torch.randint(experts, (tokens, topk), dtype=torch.int32, device="cuda")
    if distribution == "shared":
        ids[:, -1] = experts - 1
    elif distribution == "hot":
        ids.fill_(experts - 1)
    elif distribution == "dropped":
        ids.view(-1)[::3] = -1
    return ids


def route_reference(ids, experts, max_m, initial=None):
    ids = ids.to(device="cpu", dtype=torch.int64).flatten()
    counts = torch.bincount(ids[ids >= 0], minlength=experts)
    start = (
        torch.zeros(experts, dtype=torch.int64, device="cpu")
        if initial is None
        else initial.cpu().long()
    )
    expected = [
        torch.full((int((ids < 0).sum()),), -1, dtype=torch.int64, device="cpu")
    ]
    for e in range(experts):
        expected.append(
            e * max_m + torch.arange(start[e], start[e] + counts[e], device="cpu")
        )
    return (counts + start).int(), torch.cat(expected).sort().values


def check_routes(ids, counter, rows, experts, max_m, initial=None):
    counts, expected_rows = route_reference(ids, experts, max_m, initial)
    torch.testing.assert_close(counter.cpu(), counts, rtol=0, atol=0)
    actual = rows.cpu().long().flatten()
    torch.testing.assert_close(actual.sort().values, expected_rows, rtol=0, atol=0)
    flat_ids = ids.cpu().long().flatten()
    assert torch.equal(actual[flat_ids < 0], torch.full_like(actual[flat_ids < 0], -1))
    keep = flat_ids >= 0
    assert torch.equal(actual[keep] // max_m, flat_ids[keep])


@benchmark()
def test_route_rows(tokens, topk, experts, distribution):
    torch.manual_seed(123)
    ids = make_ids(tokens, topk, experts, distribution)
    max_m = max(1, ids.numel())
    ref_counts, _ = route_reference(ids, experts, max_m)
    candidates = {"flydsl": lambda: flydsl_moe_topids_to_rows(ids, experts, max_m)}
    ret = {"gfx": get_gfx()}
    for name, fn in candidates.items():
        (counts, rows), us = run_perftest(fn)
        check_routes(ids, counts, rows, experts, max_m)
        err = checkAllclose(
            ref_counts.to(device=counts.device, dtype=dtypes.fp32),
            counts.to(dtypes.fp32),
            rtol=0,
            atol=0,
            msg=f"{name}: route counts",
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = 0.0  # Integer routing, no floating-point operations.
        ret[f"{name} TB/s"] = (8 * ids.numel() + 8 * experts) / us / 1e6
        ret[f"{name} err"] = err
    return ret


# The benchmark wrapper accepts CLI sweep arguments, not pytest fixtures.
test_route_rows.__test__ = False


@pytest.mark.parametrize("experts", [1, 17, 129, 512, 513])
@pytest.mark.parametrize("tokens,topk", [(1, 1), (255, 1), (205, 5), (2517, 5)])
@pytest.mark.parametrize("distribution", ["uniform", "shared", "hot", "dropped"])
def test_route_rows_graph_and_counter(experts, tokens, topk, distribution):
    if not torch.cuda.is_available() or get_gfx() not in (
        "gfx942",
        "gfx950",
        "gfx1250",
    ):
        pytest.skip("supported ROCm GPU required")
    torch.manual_seed(456)
    ids = make_ids(tokens, topk, experts, distribution)
    initial = torch.arange(experts, dtype=torch.int32, device="cuda") % 4
    max_m = max(1, ids.numel() + 4)
    counter = initial.clone()

    def launch():
        counter.copy_(initial)
        return flydsl_moe_topids_to_rows(ids, experts, max_m, counter=counter)

    counts, rows = launch()
    assert counts.data_ptr() == counter.data_ptr()
    check_routes(ids, counts, rows, experts, max_m, initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counts, rows = launch()
    for i in range(8):
        ids.copy_(make_ids(tokens, topk, experts, distribution))
        initial.fill_(i % 4)
        rows.fill_(-987654)
        graph.replay()
        torch.cuda.synchronize()
        check_routes(ids, counts, rows, experts, max_m, initial)


@pytest.mark.parametrize(
    "experts", [1, 129, 512, 513, 768, 896, 1024, 1536, 2048, 4096]
)
def test_tp_route_capacity_and_boundary(experts, monkeypatch):
    """Exercise both sides of the capacity-dependent public dispatch gate."""
    if not torch.cuda.is_available() or get_gfx() != "gfx1250":
        pytest.skip("gfx1250 TP histogram dispatch required")
    from aiter.ops.flydsl import moe_kernels
    from aiter.ops.flydsl.kernels.moe_route_maps import (
        MAX_ROUTE_BUCKETS,
        tp_route_bucket_capacity,
        tp_route_min_routes,
    )

    capacity = tp_route_bucket_capacity(experts)
    assert experts <= capacity <= 4096 and capacity % 256 == 0
    assert MAX_ROUTE_BUCKETS == 512  # EP scratch remains unchanged.
    boundary = tp_route_min_routes(experts)
    selected = []
    getter = moe_kernels._get_compiled_topids_to_rows_lds

    def record(n):
        selected.append(n)
        return getter(n)

    monkeypatch.setattr(moe_kernels, "_get_compiled_topids_to_rows_lds", record)
    for routes in (boundary - 1, boundary, boundary + 1):
        ids = make_ids(routes, 1, experts, "dropped")
        initial = torch.arange(experts, dtype=torch.int32, device="cuda") % 4
        counter = initial.clone()
        selected.clear()
        counts, rows = moe_kernels.flydsl_moe_topids_to_rows(
            ids, experts, routes + 4, counter=counter
        )
        check_routes(ids, counts, rows, experts, routes + 4, initial)
        assert bool(selected) == (routes >= boundary)


@pytest.mark.parametrize("experts", [513, 896, 1024, 1536, 2048, 4096, 4097])
def test_wide_tp_route_changed_graph_inputs(experts):
    """Real top-16 IDs, then all dropped/hot inputs and changed preset offsets."""
    if not torch.cuda.is_available() or get_gfx() != "gfx1250":
        pytest.skip("gfx1250 TP routing required")
    from aiter.ops.flydsl.kernels.moe_route_maps import tp_route_min_routes

    routes = tp_route_min_routes(experts) if experts <= 4096 else 4096
    tokens = (routes + 15) // 16
    ids = torch.rand(tokens, experts, device="cuda").topk(16, dim=1).indices.int()
    initial = torch.zeros(experts, dtype=torch.int32, device="cuda")
    counter = initial.clone()
    max_m = ids.numel() + 4

    def call():
        counter.copy_(initial)
        return flydsl_moe_topids_to_rows(ids, experts, max_m, counter=counter)

    counts, out = call()
    check_routes(ids, counts, out, experts, max_m, initial)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counts, out = call()
    for value in (-7, experts - 1, -1, 0):
        ids.fill_(value)
        initial.fill_(3)
        out.fill_(-98765)
        graph.replay()
        torch.cuda.synchronize()
        check_routes(ids, counts, out, experts, max_m, initial)


def test_tp_route_capacity_rejects_invalid_experts():
    from aiter.ops.flydsl.kernels.moe_route_maps import tp_route_bucket_capacity

    for experts in (-1, 0, 4097):
        with pytest.raises(ValueError, match="bucket count out of range"):
            tp_route_bucket_capacity(experts)


def _exact_experts(experts, hidden, intermediate):
    """MXFP4 experts whose slot output is exact: (w1, w2, s1, s2, pattern).

    With ``_exact_input`` rows, expert e's output is
    ``32 * x[:, 32] * pattern[e]`` in BF16.
    """
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    device = "cuda"
    expert = torch.arange(experts, device=device)[:, None]
    column = torch.arange(hidden, device=device)[None, :]
    # In E2M1, low nibble 2 represents +1 and 10 represents -1.
    # Only X[:, 0], X[:, 32] and intermediate[:, 0] enter the contractions.
    # Those two input columns have independent MX blocks and exact powers of two.
    gate_up = torch.zeros(
        (experts, 2 * intermediate, hidden // 2), device=device, dtype=torch.uint8
    )
    gate_up[:, :intermediate, 0] = 2
    gate_up[:, intermediate:, 16] = 2
    down = torch.zeros(
        (experts, hidden, intermediate // 2), device=device, dtype=torch.uint8
    )
    positive = ((column >> expert) & 1) == 0
    down[:, :, 0] = torch.where(positive, 2, 10).to(torch.uint8)
    exponent = (expert + column // 8) % 3 - 1
    scale1 = torch.full(
        (experts * 2 * intermediate, hidden // 32),
        127,
        dtype=torch.uint8,
        device=device,
    )
    scale2 = (
        (127 + exponent)
        .to(torch.uint8)
        .reshape(-1, 1)
        .expand(-1, intermediate // 32)
        .contiguous()
    )
    w1 = moe_shuffle_weight(gate_up, experts, is_guinterleave=True, gate_up=True)
    w2 = moe_shuffle_weight(down, experts, is_guinterleave=True, gate_up=False)
    s1 = moe_shuffle_scale(scale1, experts, is_guinterleave=True, gate_up=True)
    s2 = moe_shuffle_scale(scale2, experts, is_guinterleave=True, gate_up=False)

    # SiLU(32) rounds to exactly 32 in BF16. Each expert's down projection
    # signs and scales its first intermediate channel differently.
    pattern = torch.where(positive, 1.0, -1.0) * torch.exp2(exponent.float())
    return w1, w2, s1, s2, pattern


def _exact_input(tokens, hidden):
    token = torch.arange(tokens, device="cuda")
    x = torch.zeros((tokens, hidden), device="cuda", dtype=dtypes.bf16)
    x[:, 0] = 32
    x[:, 32] = torch.exp2((token % 4).float() - 1)
    return x


@benchmark()
def test_grouped_tp_slot_outputs(tokens):
    """Exercise the public unweighted-slot mode and the default weighted sum.

    TP4 Muse uses H=4096, I=1024 and top-8. Eight distinct local experts
    suffice to check every slot in every permutation without a full checkpoint.
    """
    from aiter import ActivationType, QuantType
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_gemm_gfx1250_a8w4

    device = "cuda"
    experts, hidden, intermediate, topk = 8, 4096, 1024, 8
    token = torch.arange(tokens, device=device)
    w1, w2, s1, s2, pattern = _exact_experts(experts, hidden, intermediate)
    x = _exact_input(tokens, hidden)
    ids = (
        (3 * torch.arange(topk, device=device)[None, :] + token[:, None]) % experts
    ).int()
    weights = (
        (2.0 ** torch.arange(topk, device=device).float() / 256)
        .expand(tokens, -1)
        .contiguous()
    )
    expected = (32 * x[:, 32].float()[:, None, None] * pattern[ids.long()]).to(
        dtypes.bf16
    )
    options = {
        "E": experts,
        "model_dim": hidden,
        "inter_dim": intermediate,
        "dtype": dtypes.bf16,
        "activation": ActivationType.Silu,
        "quant_type": QuantType.per_1x32,
        "q_dtype_a": dtypes.fp4x2,
        "q_dtype_w": dtypes.fp4x2,
        "isG1U1": True,
        "doweight_stage1": False,
        "w1_scale": s1,
        "w2_scale": s2,
        "expert_mask": None,
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "bias1": None,
        "bias2": None,
    }

    def launch(**kwargs):
        return grouped_gemm_gfx1250_a8w4(x, w1, w2, weights, ids, **options, **kwargs)

    refs = {
        "slots": expected.reshape(-1, hidden),
        "default": (expected.float() * weights[:, :, None]).sum(1).to(dtypes.bf16),
    }
    candidates = {"slots": lambda: launch(return_slots=True), "default": launch}
    flops = 6 * tokens * topk * hidden * intermediate
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        output, us = run_perftest(fn, num_warmup=2, num_iters=5)
        assert output.shape == refs[name].shape
        err = checkAllclose(
            refs[name].float(), output.float(), rtol=0, atol=0, msg=name
        )
        assert err == 0, (name, err)
        nbytes = sum(
            t.numel() * t.element_size()
            for t in (w1, w2, s1, s2, x, ids, weights, output)
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err

    # A token count needs the EP route remapper, which drops the padded tail.
    count = torch.tensor([tokens], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="ordinary TP dispatch"):
        launch(return_slots=True, num_local_tokens=count)
    return ret


test_grouped_tp_slot_outputs.__test__ = False


@pytest.mark.parametrize("tokens", [1, 17, 64])
def test_grouped_tp_slot_contract(tokens):
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250":
        pytest.skip("requires the gfx1250 grouped MoE backend")
    test_grouped_tp_slot_outputs(tokens)


@pytest.mark.parametrize("tokens", [1, 17, 300, 2500])
@pytest.mark.parametrize("rank", [0, 3])
def test_grouped_ep_slot_contract(tokens, rank):
    """Plain EP: global ids, this rank's experts, zero slots for the others."""
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250":
        pytest.skip("requires the gfx1250 grouped MoE backend")
    from aiter import ActivationType, QuantType
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_gemm_gfx1250_a8w4

    device = "cuda"
    ranks, local, hidden, intermediate, topk = 4, 8, 4096, 1024, 8
    w1, w2, s1, s2, pattern = _exact_experts(local, hidden, intermediate)
    x = _exact_input(tokens, hidden)
    token = torch.arange(tokens, device=device)
    ids = (
        (3 * torch.arange(topk, device=device)[None, :] + 5 * token[:, None])
        % (ranks * local)
    ).int()
    mask = torch.zeros(ranks * local, dtype=torch.int32, device=device)
    mask[rank * local : (rank + 1) * local] = 1
    owned = mask[ids.long()].bool()
    local_ids = (ids - rank * local).clamp(0, local - 1).long()
    expected = (32 * x[:, 32].float()[:, None, None] * pattern[local_ids]).to(
        dtypes.bf16
    ) * owned[:, :, None]
    expected = expected.reshape(-1, hidden)

    def launch(expert_mask=mask, **kwargs):
        # The route weights are ignored: slots are unweighted.
        junk = torch.full((tokens, topk), 3.0, device=device)
        return grouped_gemm_gfx1250_a8w4(
            x, w1, w2, junk, ids, E=local, model_dim=hidden,
            inter_dim=intermediate, dtype=dtypes.bf16,
            activation=ActivationType.Silu, quant_type=QuantType.per_1x32,
            q_dtype_a=dtypes.fp4x2, q_dtype_w=dtypes.fp4x2, isG1U1=True,
            doweight_stage1=False, w1_scale=s1, w2_scale=s2, expert_mask=expert_mask,
            hidden_pad=0, intermediate_pad=0, bias1=None, bias2=None,
            return_slots=True, **kwargs,
        )  # fmt: skip

    slots = launch()
    assert torch.equal(slots, expected)

    rows, route_rows = launch(return_slot_rows=True)
    assert route_rows.shape == (tokens * topk,) and route_rows.dtype == torch.int32
    assert torch.equal(route_rows < 0, ~owned.reshape(-1))
    # A remote route's index is -1: its slot is zero, whatever row 0 holds.
    gathered = torch.where(
        owned.reshape(-1, 1), rows[route_rows.clamp_min(0).long()], 0
    )
    assert torch.equal(gathered, expected)

    # Past num_local_tokens nothing is written; the rows before it are exact.
    valid = max(1, tokens - tokens // 5)
    count = torch.tensor([valid], dtype=torch.int32, device=device)
    tail = launch(num_local_tokens=count)
    assert torch.equal(tail[: valid * topk], expected[: valid * topk])
    rows, route_rows = launch(return_slot_rows=True, num_local_tokens=count)
    route_rows = route_rows[: valid * topk]
    keep = owned.reshape(-1)[: valid * topk]
    assert torch.equal(route_rows < 0, ~keep)
    gathered = torch.where(keep.reshape(-1, 1), rows[route_rows.clamp_min(0).long()], 0)
    assert torch.equal(gathered, expected[: valid * topk])

    with pytest.raises(ValueError, match="plain EP"):
        launch(return_slot_rows=True, expert_mask=None)


@pytest.mark.parametrize("tokens", [1, 75, 9000])
@pytest.mark.parametrize("limited", [False, True])
def test_ep_route_fills_row_to_token(tokens, limited):
    """The plain-EP route kernel -1-fills row_to_token and routes as without it."""
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250":
        pytest.skip("requires the gfx1250 FlyDSL route kernels")
    from aiter.ops.flydsl.grouped_moe_gfx1250 import _build_g2l_lut, _token_count

    experts_global, experts, topk = 256, 64, 8
    ids = (
        torch.rand((tokens, experts_global), device="cuda").topk(topk, 1).indices.int()
    )
    mask = torch.zeros(experts_global, dtype=torch.int32, device="cuda")
    mask[experts : 2 * experts] = 1
    valid = max(1, tokens - tokens // 7) if limited else tokens
    nvt = (
        torch.tensor([valid], dtype=torch.int32, device="cuda")
        if limited
        else _token_count(tokens, "cuda")
    )
    weights = torch.ones((tokens, topk), dtype=torch.float32, device="cuda")
    outs = []
    for fill in (False, True):
        lut, counter, nvr = _build_g2l_lut(mask, experts, "cuda", nvt=nvt, topk=topk)
        gather_w = torch.empty((tokens, topk), dtype=torch.bfloat16, device="cuda")
        r2t = torch.full(
            (tokens * topk + 4096,), 12345, dtype=torch.int32, device="cuda"
        )
        counts, rows = flydsl_moe_topids_to_rows(
            ids, experts, tokens * topk, g2l_lut=lut, gather_w=gather_w,
            weight_in=weights, counter=counter, num_valid_routes=nvr,
            row_to_token=r2t if fill else None,
        )  # fmt: skip
        n = valid * topk
        outs.append((counts, rows.reshape(-1)[:n], gather_w.reshape(-1)[:n], r2t))
    (c0, r0, w0, _), (c1, r1, w1, r2t) = outs
    assert (r2t == -1).all()
    assert torch.equal(c0, c1) and torch.equal(w0, w1)
    # Within an expert, atomics order the rows: compare each route's expert
    # and the set of rows.
    assert torch.equal(r0 < 0, r1 < 0)
    assert torch.equal(r0 // (tokens * topk), r1 // (tokens * topk))
    assert torch.equal(r0.sort().values, r1.sort().values)


def main():
    if get_gfx() not in ("gfx942", "gfx950", "gfx1250"):
        aiter.logger.warning("MoE route rows unsupported on %s; skipping", get_gfx())
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-b", "--batch", nargs="+", type=int, default=[1, 64, 205, 2517]
    )
    parser.add_argument("--topk", nargs="+", type=int, default=[5])
    parser.add_argument("--experts", nargs="+", type=int, default=[129])
    parser.add_argument(
        "--distribution",
        nargs="+",
        choices=["uniform", "shared", "hot", "dropped"],
        default=["uniform", "shared", "hot", "dropped"],
    )
    args = parser.parse_args()
    rows = [
        test_route_rows(*shape)
        for shape in itertools.product(
            args.batch, args.topk, args.experts, args.distribution
        )
    ]
    aiter.logger.info(
        "MoE route rows:\n%s", pd.DataFrame(rows).to_markdown(index=False)
    )

    if get_gfx_runtime() == "gfx1250":
        slot_results = [test_grouped_tp_slot_outputs(tokens) for tokens in args.batch]
        aiter.logger.info(
            "Grouped TP expert slots:\n%s",
            pd.DataFrame(slot_results).to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
