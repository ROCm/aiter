# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL KDA decode step with external replay records, against torch in fp64."""

import argparse
import itertools
import random

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kda_replay_decode_gfx1250 import (
    kda_replay_decode,
    preload_kda_replay_decode,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
K = 128  # channels of a head
LOWER_BOUND, NORM_EPS = -5.0, 1e-5
CHANGED = "conv_state", "state", "out", "records"
BF16 = torch.bfloat16


def make_case(requests, cols, heads, paged=False, seed=0):
    """The arguments of a call. Some requests have fewer tokens than *cols*, some have no
    slot, and some tokens have no record. *paged*: history and state of a slot share a
    page."""
    r = random.Random(seed)
    torch.manual_seed(seed)
    width, slots = heads * K, requests + 3
    lengths = [cols, *(r.randint(0, cols) for _ in range(requests - 1))]
    starts = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32)
    tokens = int(starts[-1])
    row = (4 * width + K + heads + 15) // 16 * 16
    if paged:
        history_bytes = (2 + cols) * 6 * width
        page = -(-(history_bytes + 4 * width * K) // 2048) * 2048
        cache = torch.zeros(slots * page // 4)
        shape, strides = (slots, 2 + cols, 3 * width), (page // 2, 3 * width, 1)
        history = cache.view(BF16).as_strided(shape, strides)
        shape, strides = (slots, heads, K, K), (page // 4, K * K, K, 1)
        state = cache.as_strided(shape, strides, history_bytes // 4)
    else:
        history = torch.empty(slots, 2 + cols, 3 * width, dtype=BF16)
        state = torch.empty(slots, heads, K, K)
    history.normal_()
    state.normal_(std=0.05)
    table = (torch.randperm(slots - 1)[:requests] + 1).int()[:, None].repeat(1, cols)
    if requests > 4:
        table[2::7] = 0
        table[3::5, 1:] = 0
    records = torch.randn(requests + 2, heads, max(cols - 1, 1), 3 * K) * 0.05
    records[..., :K].uniform_(0.1, 1.0)
    return {
        "proj": torch.randn(tokens, row, dtype=BF16),
        "w_fb": torch.randn(width, K, dtype=BF16) * 0.05,
        "a_log": torch.randn(heads) * 0.1,
        "dt_bias": torch.randn(width) * 0.5,
        "conv_w": torch.randn(3, 4, width) * 0.5,
        "conv_state": history.transpose(1, 2),
        "state": state,
        "slots": table,
        "starts": starts,
        "accepted": torch.randint(1, cols + 1, (requests,), dtype=torch.int32),
        "norm_w": torch.randn(K, dtype=BF16) * 0.2 + 1,
        "out": torch.full((tokens, width), 3.0, dtype=BF16),
        "num_seqs": requests,
        "cols": cols,
        "lower_bound": LOWER_BOUND,
        "norm_eps": NORM_EPS,
        "cache_updates": True,
        "records": records,
        "record_rows": torch.randperm(requests + 2)[:requests].int(),
    }


def run_torch(case):
    """Reference in fp64 with the bf16 roundings of the kernel: the changed tensors."""
    heads = case["a_log"].numel()
    width = heads * K
    history, state, records = (
        case[n].double() for n in ("conv_state", "state", "records")
    )
    proj, taps, norm = (case[n].double() for n in ("proj", "conv_w", "norm_w"))
    weights = case["w_fb"].double().view(heads, K, K)
    bias = case["dt_bias"].double().view(heads, K)
    slope = case["a_log"].double().exp()[:, None]
    out = torch.zeros(len(proj), width, dtype=torch.float64)
    starts, slots = case["starts"].tolist(), case["slots"].tolist()
    accepted, record_rows = case["accepted"].tolist(), case["record_rows"].tolist()

    def unit(x):
        return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()

    def times(s, x):
        return torch.einsum("hrc,hc->hr", s, x)

    for n in range(case["num_seqs"]):
        first, tokens = starts[n], starts[n + 1] - starts[n]
        slot, replays = slots[n][0], accepted[n] - 1
        if slot <= 0 or slots[n][replays] <= 0 or tokens == 0:
            continue
        x = proj[first : first + tokens]
        old = history[slot, :, replays : replays + 3].t()
        rows = torch.cat([old, x[:, : 3 * width]])
        y = sum(rows[i : i + tokens] * taps[:, i].flatten() for i in range(4))
        q, k, v = (y * y.sigmoid()).view(tokens, 3, heads, K).unbind(1)
        q, k = unit(q) / K**0.5, unit(k)
        gate = x[:, 3 * width : 4 * width].view(tokens, heads, K).sigmoid()
        f_a, beta = x[:, 4 * width : 4 * width + K + heads].split([K, heads], 1)
        speed = torch.einsum("tk,hck->thc", f_a, weights).float().to(BF16).double()
        decay = (LOWER_BOUND * (slope * (speed + bias)).sigmoid()).exp()
        beta = beta.sigmoid()[..., None]
        s, record = state[slot], records[record_rows[n]]
        for j in range(replays):
            a, key, error = record[:, j].split(K, -1)
            s = s * a[:, None] + error[..., None] * key[:, None]
        for t in range(tokens):
            s = s * decay[t][:, None]
            error = beta[t] * (v[t] - times(s, k[t]))
            s = s + error[..., None] * k[t][:, None]
            if t == 0:
                state[slot] = s
            elif slots[n][t] > 0:
                record[:, t - 1] = torch.cat([decay[t], k[t], error], -1)
            o = times(s, q[t]).float().to(BF16).double()
            o = o / (o.square().mean(-1, keepdim=True) + NORM_EPS).sqrt()
            out[first + t] = (o * norm * gate[t]).flatten()
        history[slot, :, : tokens + 2] = rows[1 : tokens + 3].t()
    return history, state, out, records


def copy_of(case):
    """The case with its own changed tensors. History and state keep their places in a
    page."""
    new = dict(case)
    if case["state"].untyped_storage().data_ptr() == (
        case["conv_state"].untyped_storage().data_ptr()
    ):
        cache = case["state"].untyped_storage().clone()
        for name in ("conv_state", "state"):
            t = case[name]
            place = t.storage_offset(), t.shape, t.stride()
            new[name] = torch.empty(0, dtype=t.dtype).set_(cache, *place)
        names = ("out", "records")
    else:
        names = CHANGED
    for name in names:
        t = case[name]
        new[name] = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype).copy_(t)
    return new


def run(case, variant=None):
    """The changed tensors after a call."""
    case = copy_of(case)
    assert kda_replay_decode(**case, variant=variant), "refused"
    return [case[n] for n in CHANGED]


def same(a, b):
    """Whether two results have the same bits."""
    return all(torch.equal(x, y) for x, y in zip(a, b))


@benchmark()
def test_kda_replay_decode(requests, cols, heads, paged):
    case = make_case(requests, cols, heads, paged, seed=requests + cols)
    want, err = run_torch(case), 0
    for variant in (None, "direct", "many", "lds")[: 4 if cols > 2 else 3]:
        for name, a, b in zip(CHANGED, want, run(case, variant)):
            # The history is a copy. A decay is one step of bf16 off where its rounding
            # is a near tie, and an output two steps.
            rtol, atol = (0, 0) if name == "conv_state" else (2**-7, 1e-3)
            if name == "out":
                rtol = 2**-6
            wrong = checkAllclose(a, b.double(), rtol=rtol, atol=atol, msg=name)
            assert wrong == 0, f"{variant} {name}: {wrong:.2%} of elements differ"
            err = max(err, wrong)
    _, us = run_perftest(kda_replay_decode, **copy_of(case))
    nbytes = 2 * requests * heads * K * K * 4
    return {
        "gfx": get_gfx_runtime(),
        "us": us,
        "state TB/s": nbytes / us / 1e6,
        "err": err,
    }


def check_graph(heads):
    """After the preload the first launch can be in a graph capture, and replays in any
    order have the bits of a direct call. Before any other test."""
    preload_kda_replay_decode(heads)
    graphs = []
    for requests, cols in ((1, 1), (40, 1), (5, 2), (12, 4), (20, 6), (64, 8), (70, 3)):
        case = make_case(requests, cols, heads, seed=requests)
        now, graph = copy_of(case), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            assert kda_replay_decode(**now)
        graphs.append((graph, case, now))
    direct = [run(case) for _, case, _ in graphs]
    for i in random.Random(0).choices(range(len(graphs)), k=30):
        graph, case, now = graphs[i]
        for name in CHANGED:
            now[name].copy_(case[name])
        graph.replay()
        assert same([now[n] for n in CHANGED], direct[i]), f"replay of graph {i}"


def check_gate(requests=5, cols=4, heads=24):
    """What the kernel must not get is refused, and nothing changes."""
    case = make_case(requests, cols, heads)
    before = copy_of(case)
    width = heads * K

    def takes(**new):
        return kda_replay_decode(**{**case, **new})

    def shifted(t, by=1):
        """The same shape and strides, *by* elements behind an aligned address."""
        size = 1 + sum((n - 1) * step for n, step in zip(t.shape, t.stride()))
        return torch.empty(size + by, dtype=t.dtype).as_strided(t.shape, t.stride(), by)

    def refused(why, **new):
        assert not takes(**new), why

    refused("no records", records=None, record_rows=None)
    refused("the records stay in the slots", cache_updates=False)
    refused("another bound", lower_bound=-4.0)
    refused("another epsilon", norm_eps=1e-6)
    refused("no request", num_seqs=0)
    refused("too many requests", num_seqs=129)
    refused("no table for a request", num_seqs=requests + 1)
    refused("fewer columns than the table", cols=cols - 1)
    for name in ("proj", "w_fb", "conv_w", "conv_state", "state", "norm_w", "records"):
        refused(f"{name}: address", **{name: shifted(case[name])})
        refused(f"{name}: type", **{name: case[name].half()})
    for name in ("slots", "starts", "accepted", "record_rows"):
        refused(f"{name}: type", **{name: case[name].long()})
    used = 4 * width + K + heads
    refused("proj: narrow", proj=case["proj"][:, : used - 1])
    refused("rows of proj without padding", proj=case["proj"][:, :used].contiguous())
    for name in ("proj", "out", "starts", "accepted", "record_rows"):
        refused(f"{name}: too short", **{name: case[name][:-1]})
    refused("few records of a head", records=case["records"][:, :, : cols - 2])
    refused("records of fewer rows", records=case["records"][: requests - 1])
    refused("one state for all slots", state=case["state"][:1].expand_as(case["state"]))
    refused("short history", conv_state=case["conv_state"][:, :, : cols + 1])
    refused("the output in the rows", out=case["proj"].view(-1)[:1])
    inside = case["records"].view(-1).view(BF16)[: case["out"].numel()]
    refused("the output in the records", out=inside.view_as(case["out"]))
    assert same([case[n] for n in CHANGED], [before[n] for n in CHANGED]), "changed"
    assert takes()
    # Requests, from the first to the last, that stay with the caller's HIP kernel.
    for columns, first, last in ((5, 33, 42), (1, 43, 128)):
        for n in (first - 1, first, last, min(last + 1, 128)):
            took = kda_replay_decode(**make_case(n, columns, heads))
            assert took != (first <= n <= last), f"{n} requests, {columns} columns"


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL KDA replay decode unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            *((1, 1), (16, 1), (33, 1), (42, 1), (5, 2), (48, 2), (11, 3), (100, 3)),
            *((16, 4), (64, 4), (22, 5), (1, 6), (16, 6), (48, 6), (21, 7), (32, 8)),
            (128, 8),
        ],
        help="requests,tokens of a request",
    )
    parser.add_argument("--heads", type=int, nargs="*", default=[24, 12])
    args = parser.parse_args()

    for heads in args.heads:
        check_graph(heads)
    check_gate()

    df = pd.DataFrame(
        [
            test_kda_replay_decode(requests, cols, heads, paged)
            for heads, paged, (requests, cols) in itertools.product(
                args.heads, (False, True), args.shape
            )
        ]
    )
    aiter.logger.info(
        "FlyDSL KDA replay decode summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
