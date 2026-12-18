# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and timing of the plain exact Lamport two-shot all-reduce,
``TwoShotExactAllReduce`` from ``aiter.ops.flydsl.two_shot_exact_allreduce``.

``--scenario verify`` (the default) runs, per world size, ladder, hidden size
and token count, ``STEPS`` all-reduces with fresh inputs and checks after
each:

1. ``out`` is **bit-exact** against the fp32 rank-order sum rounded to bf16
   (``NaN`` equal to any ``NaN``), which is ``cross_device_reduce``'s and the
   one-shot's result.
2. Every rank holds the **same** ``out`` bits.

Each case also replays a CUDA graph of the same steps. The ladders are the
shipped one and a narrow one (two atoms, a grid of ``NARROW_GRID``) that makes
every workgroup run several rounds per call. Special cases put ``-0.0`` sums,
NaN and Inf inputs, an overflowing sum and the inbox sentinel in the payload.

``--scenario stress`` makes ``STRESS_CALLS`` back-to-back calls on the narrow
ladder, each with fresh inputs and a random device-side delay on random ranks,
and checks every call bit for bit and across ranks.

``--scenario bench`` times the two-shot against the FlyDSL plain one-shot and
production's ``cross_device_reduce`` on a CUDA graph, slowest rank, with
``flydsl_allreduce_bench``'s method.
"""

import argparse
import itertools
import os
import sys
from multiprocessing import set_start_method

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _path in (_REPO_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd
import torch
from test_flydsl_allreduce_sconv import (
    _agree,
    _init,
    _spawn,
    _teardown,
    rank_order_sum,
    same_bits,
)

import aiter

STEPS = 3
NARROW_GRID = 4
STRESS_CALLS = 200
# Ladder names -> rungs, ``None`` for the shipped one.
LADDERS = {"shipped": None, "narrow": ((0, 2, NARROW_GRID, 1),)}


def make_parts(rows, hidden, tp, *, special, seed, n_steps=STEPS):
    """Per-step lists of every rank's bf16 input, on the CPU."""
    g = torch.Generator().manual_seed(seed)
    steps = []
    for _ in range(n_steps):
        parts = [torch.randn(rows, hidden, generator=g) * 2 for _ in range(tp)]
        if special:
            for p in parts:
                p[0, :4] = -0.0  # a -0.0 sum
            parts[0][0, 4] = float("nan")
            parts[-1][0, 5] = float("inf")
            parts[0][0, 6] = 3e38
            parts[1][0, 6] = 3e38  # overflows to inf in the sum
        parts = [p.to(torch.bfloat16) for p in parts]
        if special:
            # The inbox sentinel itself, a 0xFFFF half-word, in one rank's input
            # and both halves of a dword in another's.
            parts[-1].view(torch.int16)[0, 7] = -1
            parts[0].view(torch.int16)[-1, -2:] = -1
        steps.append(parts)
    return steps


def _engine(ladder, **kw):
    from aiter.ops.flydsl.two_shot_exact_allreduce import TwoShotExactAllReduce

    eng = TwoShotExactAllReduce(ladder=LADDERS[ladder], **kw)
    eng.preload()
    return eng


def _verify_case(eng, c, rank, tp, dev, group):
    """One case: ``STEPS`` all-reduces eager, checked after each, then all of
    them replayed from a CUDA graph. Returns the failures."""
    import torch.distributed as dist

    rows, hidden = c["rows"], c["hidden"]
    steps = make_parts(rows, hidden, tp, special=c["special"], seed=c["seed"])
    refs = [rank_order_sum(parts).to(torch.bfloat16) for parts in steps]
    bufs = [
        (
            parts[rank].to(dev),
            torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev),
        )
        for parts in steps
    ]
    fails = []
    for k, (inp, out) in enumerate(bufs):
        eng.allreduce(inp, out)
        torch.cuda.synchronize()
        if not same_bits(out.cpu(), refs[k]):
            bad = (out.cpu().float() != refs[k].float()).sum().item()
            fails.append(f"eager step {k}: out differs ({bad} elems)")
        if not _agree(out, group):
            fails.append(f"eager step {k}: ranks disagree")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for inp, out in bufs:
            eng.allreduce(inp, out)
    for _, out in bufs:
        out.fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph.replay()
    torch.cuda.synchronize()
    for k, (_, out) in enumerate(bufs):
        if not same_bits(out.cpu(), refs[k]):
            fails.append(f"graph replay step {k} differs")
        if not _agree(out, group):
            fails.append(f"graph replay step {k}: ranks disagree")
    del graph
    return fails


def _verify_rank(rank, tp, init_method, cases):
    group = _init(rank, tp, init_method, stock=False).cpu_group
    dev = torch.device(f"cuda:{rank}")
    engines = {
        ladder: _engine(ladder, group=group, device=dev, rank=rank, world_size=tp)
        for ladder in sorted({c["ladder"] for c in cases})
    }
    rows_out = []
    try:
        for c in cases:
            eng = engines[c["ladder"]]
            rows_out.append(
                {
                    **{k: c[k] for k in ("ladder", "hidden", "rows", "special")},
                    "variant": eng.variant(c["rows"] * c["hidden"] * 2),
                    "fails": _verify_case(eng, c, rank, tp, dev, group),
                }
            )
    finally:
        _teardown(engines.values(), group)
    return rows_out


def verify_cases(ladders, hiddens, tokens):
    return [
        {
            "ladder": ladder,
            "hidden": hidden,
            "rows": rows,
            "special": special,
            "seed": seed,
        }
        for seed, (ladder, hidden, rows, special) in enumerate(
            itertools.product(ladders, hiddens, tokens, (False, True)), start=1
        )
    ]


def test_two_shot_exact_allreduce(tp, ladders, hiddens, tokens):
    per_rank = _spawn(_verify_rank, tp, cases=verify_cases(ladders, hiddens, tokens))
    df = []
    for i, row in enumerate(per_rank[0]):
        fails = sorted({f for pr in per_rank for f in pr[i]["fails"]})
        df.append(
            {
                "tp": tp,
                **{k: v for k, v in row.items() if k != "fails"},
                "result": "ok" if not fails else "; ".join(fails),
            }
        )
    return pd.DataFrame(df)


def _stress_rank(rank, tp, init_method, hidden, rows):
    """One rank of a stress run (see the module docstring). Returns failures."""
    import numpy as np
    import torch.distributed as dist

    group = _init(rank, tp, init_method, stock=False).cpu_group
    dev = torch.device(f"cuda:{rank}")
    eng = _engine("narrow", group=group, device=dev, rank=rank, world_size=tp)
    steps = make_parts(rows, hidden, tp, special=False, seed=17, n_steps=STRESS_CALLS)
    refs = [rank_order_sum(parts).to(torch.bfloat16) for parts in steps]
    inputs = [parts[rank].to(dev) for parts in steps]
    outs = torch.empty(STRESS_CALLS, rows, hidden, dtype=torch.bfloat16, device=dev)
    rng = np.random.default_rng(1000 + rank)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    for k, inp in enumerate(inputs):
        if rng.random() < 0.5:
            torch.cuda._sleep(int(rng.integers(1, 200_000)))
        eng.allreduce(inp, outs[k])
    torch.cuda.synchronize()
    fails = []
    bad = [k for k in range(STRESS_CALLS) if not same_bits(outs[k].cpu(), refs[k])]
    if bad:
        fails.append(f"{len(bad)} calls differ, first {bad[0]}")
    if not _agree(outs, group):
        fails.append("ranks disagree")
    _teardown([eng], group)
    return fails


def stress_two_shot_exact_allreduce(tp, hidden, rows):
    per_rank = _spawn(_stress_rank, tp, hidden=hidden, rows=rows)
    fails = sorted({f for pr in per_rank for f in pr})
    return pd.DataFrame(
        [
            {
                "tp": tp,
                "hidden": hidden,
                "rows": rows,
                "calls": STRESS_CALLS,
                "result": "ok" if not fails else "; ".join(fails),
            }
        ]
    )


def _bench_rank(rank, tp, init_method, hidden, tokens, reps, rounds):
    import flydsl_allreduce_bench as fab

    from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduce

    tp_group = _init(rank, tp, init_method, stock=True)
    group = tp_group.cpu_group
    ca = tp_group.device_communicator.ca_comm
    dev = torch.device(f"cuda:{rank}")
    two = _engine("shipped", group=group, device=dev, rank=rank, world_size=tp)
    one = OneShotAllReduce(
        group=group, device=dev, rank=rank, world_size=tp, max_bytes=1 << 30
    )
    one.preload()
    tmax = max(tokens)
    bufs = {
        n: torch.empty(tmax, hidden, dtype=torch.bfloat16, device=dev)
        for n in ("inp", "two", "one", "cdr")
    }
    bufs["inp"].copy_(torch.randn(tmax, hidden) * 2)
    rows = []
    try:
        for t in tokens:
            x = bufs["inp"][:t]

            def cdr(x=x, t=t):
                reg = (
                    ca.enable_register_for_capturing
                    and torch.cuda.is_current_stream_capturing()
                )
                ca.all_reduce(
                    x, out=bufs["cdr"][:t], use_new=True, registered_input=reg
                )

            thunks = {
                "twoshot": lambda x=x, t=t: two.allreduce(x, bufs["two"][:t]),
                "oneshot": lambda x=x, t=t: one.allreduce(x, bufs["one"][:t]),
                "cdr": cdr,
            }
            graphs = {n: fab.capture(th) for n, th in thunks.items()}
            times = fab.time_graphs(graphs, group, reps=reps, rounds=rounds)
            torch.cuda.synchronize()
            exact = same_bits(bufs["two"][:t].cpu(), bufs["cdr"][:t].cpu())
            rows.append(
                {
                    "T": t,
                    "bytes": t * hidden * 2,
                    "us": times,
                    "twoshot == cdr": exact,
                    "variant": two.variant(t * hidden * 2),
                }
            )
            del graphs
    finally:
        _teardown([two, one], group)
    return rows


def bench_two_shot_exact_allreduce(tp, hidden, tokens, reps=20, rounds=5):
    per_rank = _spawn(
        _bench_rank, tp, hidden=hidden, tokens=tokens, reps=reps, rounds=rounds
    )
    df = []
    for i, row in enumerate(per_rank[0]):
        us = {f"{n} us": max(pr[i]["us"][n] for pr in per_rank) for n in row["us"]}
        df.append(
            {
                "tp": tp,
                "hidden": hidden,
                "T": row["T"],
                "bytes": row["bytes"],
                **us,
                "twoshot == cdr": all(pr[i]["twoshot == cdr"] for pr in per_rank),
                "variant": row["variant"],
            }
        )
    return pd.DataFrame(df)


def main():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() not in ("gfx942", "gfx950"):
        aiter.logger.warning(
            "exact two-shot all-reduce unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--scenario", choices=("verify", "stress", "bench"), default="verify"
    )
    parser.add_argument(
        "--tp",
        type=int,
        nargs="*",
        default=None,
        help="world sizes (default: 2, 4, 8 that fit the GPUs)",
    )
    parser.add_argument("--ladder", nargs="*", choices=LADDERS, default=list(LADDERS))
    parser.add_argument("--hidden", type=int, nargs="*", default=None)
    parser.add_argument("-m", "--tokens", type=int, nargs="*", default=None)
    args = parser.parse_args()
    set_start_method("spawn", force=True)
    tps = args.tp or [w for w in (2, 4, 8) if w <= torch.cuda.device_count()]
    failed = False
    for tp in tps:
        if args.scenario == "verify":
            df = test_two_shot_exact_allreduce(
                tp,
                args.ladder,
                args.hidden or [4608],
                args.tokens or [1, 3, 17, 64],
            )
            failed |= bool((df["result"] != "ok").any())
            aiter.logger.info(
                "two_shot_exact_allreduce verify TP%d:\n%s",
                tp,
                df.to_markdown(index=False),
            )
        elif args.scenario == "stress":
            for hidden in args.hidden or [4608]:
                for rows in args.tokens or [17]:
                    df = stress_two_shot_exact_allreduce(tp, hidden, rows)
                    failed |= bool((df["result"] != "ok").any())
                    aiter.logger.info(
                        "two_shot_exact_allreduce stress TP%d:\n%s",
                        tp,
                        df.to_markdown(index=False),
                    )
        else:
            for hidden in args.hidden or [4096]:
                df = bench_two_shot_exact_allreduce(
                    tp, hidden, args.tokens or [8, 16, 32, 64, 128, 256, 512]
                )
                aiter.logger.info(
                    "two_shot_exact_allreduce bench TP%d H=%d:\n%s",
                    tp,
                    hidden,
                    df.to_markdown(index=False, floatfmt=".2f"),
                )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
