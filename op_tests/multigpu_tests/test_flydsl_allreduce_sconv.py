# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and timing of the all-reduce fused with Inkling-2's decode short
convolution (and, at the MoE site, its residual update): ``OneShotAllReduceSconv``
and ``TwoShotAllReduceSconv`` from ``aiter.ops.flydsl.allreduce_sconv``.

``--scenario verify`` (the default) runs, per world size, schedule, hidden size,
site and token count, a sequence of ``STEPS`` decode steps with fresh inputs, so the conv
state each step reads is the one the previous step wrote, and checks after
every step:

1. ``out`` and the whole conv-state tensor are **bit-exact** against
   ``short_conv_reference`` applied to the fp32 rank-order sum (``NaN`` equal to
   any ``NaN``). That is the arithmetic of SGLang's Triton kernel after
   production's all-reduce, whose sums are rank-ordered too.
2. Every rank holds the **same** ``out`` and conv-state bits. The state is
   replicated, so a rank-dependent sum would make the ranks diverge silently.

Each case also replays a CUDA graph of the same steps and checks the result
again. The cases include CUDA-graph padding rows (slot 0), rows without a
cache, the track copy, a block boundary (no ``partial``), ``-0.0`` sums, NaN
and Inf inputs, and inputs equal to the inbox sentinel.

``--scenario stress`` makes ``STRESS_CALLS`` back-to-back calls per schedule
and site, each with fresh inputs, on a grid capped at ``STRESS_GRID`` so every
workgroup runs several rounds per call, and with a random device-side delay
before each call on random ranks. The inbox rotates through three buffers per
round, and both schedules rely on no peer getting more than one round ahead
of a slow one; skew is what tests that. Every call's output and the final
conv state are checked bit for bit and across ranks.

``--scenario bench`` times both fused schedules against the all-reduces they
replace (the FlyDSL plain one-shot and production's ``cross_device_reduce``) on
a CUDA graph, slowest rank, with ``flydsl_allreduce_bench``'s method. The
unfused SGLang chain (all-reduce + Triton sconv) is measured out of tree.
"""

import argparse
import itertools
import os
import sys
from multiprocessing import Pool, set_start_method

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _path in (_REPO_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd
import torch
from short_conv_reference import short_conv_decode_ref

import aiter

WIDTH = 4
STEPS = 3
SPAWN_TIMEOUT_S = float(os.environ.get("FLYDSL_QR_TIMEOUT", "900"))


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equal, any NaN equal to any NaN."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    view = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(((a.view(view) == b.view(view)) | (a.isnan() & b.isnan())).all())


def make_case(
    site, rows, hidden, tp, *, boundary, track, special, seed, dtype=None, n_steps=STEPS
):
    """Everything one case needs, on the CPU, the same on every rank: per-rank
    inputs for each step, and the shared state and metadata. *dtype* is the
    all-reduce's input: bf16 at the attention site; fp32 (NVFP4 experts) or
    bf16 (MXFP8 experts) at the MoE site."""
    g = torch.Generator().manual_seed(seed)
    if dtype is None:
        dtype = torch.bfloat16 if site == "attn" else torch.float32
    slots = 2 * rows + 3
    weight = (torch.randn(hidden, WIDTH, generator=g) * 0.5).to(torch.bfloat16)
    cache = torch.randn(slots, WIDTH - 1, hidden, generator=g).to(torch.bfloat16)
    safe_idx = (torch.randperm(slots - 1, generator=g)[:rows] + 1).to(torch.int64)
    if rows > 2:
        safe_idx[rows // 2] = 0  # a CUDA-graph padding row
    cache_mask = torch.rand(rows, generator=g) > 0.2
    if rows == 1:
        cache_mask[0] = True
    trk = None
    if track:
        dests = torch.arange(rows, dtype=torch.int64) + slots
        cache = torch.cat(
            [cache, torch.zeros(rows, WIDTH - 1, hidden, dtype=cache.dtype)]
        )
        trk = (torch.rand(rows, generator=g) > 0.5, dests)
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
        parts = [p.to(dtype) for p in parts]
        if special:
            # The inbox sentinel itself: a bf16 0xFFFF half-word, an fp32 0xFFFFFFFF.
            word = torch.int16 if dtype == torch.bfloat16 else torch.int32
            parts[-1].view(word)[0, 7] = -1
        attention = partial = None
        if site == "moe":
            attention = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
            if not boundary:
                partial = (torch.randn(rows, hidden, generator=g) * 4).to(
                    torch.bfloat16
                )
                if special:
                    partial[0, :2] = -0.0
                    attention[0, :2] = -0.0
        steps.append((parts, attention, partial))
    return {
        "dtype": dtype,
        "weight": weight,
        "cache": cache,
        "safe_idx": safe_idx,
        "cache_mask": cache_mask,
        "track": trk,
        "steps": steps,
    }


def rank_order_sum(parts):
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc


def reference_steps(case, site):
    """``(outs, caches)`` after each step, from the rank-order sum."""
    cache = case["cache"]
    trk = case["track"]
    outs, caches = [], []
    for parts, attention, partial in case["steps"]:
        s = rank_order_sum(parts)
        # What the unfused path hands the conv: the fp32 sum itself (fp32 expert
        # sums) or the all-reduce's bf16 output.
        x = s if case["dtype"] == torch.float32 else s.to(torch.bfloat16)
        out, cache = short_conv_decode_ref(
            x,
            case["weight"],
            cache,
            case["safe_idx"],
            case["cache_mask"],
            track_mask=None if trk is None else trk[0],
            track_indices=None if trk is None else trk[1],
            attention=attention,
            partial=partial,
        )
        outs.append(out)
        caches.append(cache)
    return outs, caches


def _init(rank, tp, init_method, stock):
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    os.environ["AITER_FLY_AR"] = "0"
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = "NONE"
    torch.cuda.set_device(rank)
    set_custom_all_reduce(stock)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    return get_tp_group()


def _teardown(engines, group):
    import torch.distributed as dist

    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )

    torch.cuda.synchronize()
    dist.barrier(group=group)
    for e in engines:
        e.close()
    destroy_model_parallel()
    destroy_distributed_environment()


def _agree(t: torch.Tensor, group) -> bool:
    """Whether every rank holds the same bits of *t*."""
    import torch.distributed as dist

    flat = t.contiguous().view(torch.uint8).flatten().cpu()
    words = flat[: flat.numel() // 8 * 8].view(torch.int64)
    digest = torch.tensor(
        [int(words.sum()), int((words * torch.arange(words.numel()) % 1000003).sum())],
        dtype=torch.int64,
    )
    got = [torch.empty_like(digest) for _ in range(dist.get_world_size(group))]
    dist.all_gather(got, digest, group=group)
    return all(torch.equal(got[0], x) for x in got)


SCHEDULES = ("oneshot", "twoshot")


def _engine(schedule, **kw):
    from aiter.ops.flydsl.allreduce_sconv import (
        OneShotAllReduceSconv,
        TwoShotAllReduceSconv,
    )

    cls = OneShotAllReduceSconv if schedule == "oneshot" else TwoShotAllReduceSconv
    eng = cls(**kw)
    eng.preload()
    return eng


def _verify_case(eng, c, rank, tp, dev, group):
    """One case of ``_verify_rank``: ``STEPS`` decode steps eager, checked after
    each, then all of them replayed from a CUDA graph. Returns the failures."""
    import torch.distributed as dist

    site, hidden, rows = c["site"], c["hidden"], c["rows"]
    case = make_case(
        site,
        rows,
        hidden,
        tp,
        boundary=c["boundary"],
        track=c["track"],
        special=c["special"],
        seed=c["seed"],
        dtype=getattr(torch, c["dtype"]),
    )
    ref_outs, ref_caches = reference_steps(case, site)

    def gpu(t):
        return None if t is None else t.to(dev)

    trk = case["track"]
    shared = {
        "weight": gpu(case["weight"]),
        "safe_idx": gpu(case["safe_idx"]),
        "cache_mask": gpu(case["cache_mask"]),
        "track_mask": None if trk is None else gpu(trk[0]),
        "track_indices": None if trk is None else gpu(trk[1]),
    }
    bufs = [
        (
            gpu(parts[rank]),
            gpu(att),
            gpu(par),
            torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev),
        )
        for parts, att, par in case["steps"]
    ]

    def step(cache, inp, att, par, out):
        eng.allreduce_sconv(
            inp,
            shared["weight"],
            cache,
            shared["safe_idx"],
            shared["cache_mask"],
            track_mask=shared["track_mask"],
            track_indices=shared["track_indices"],
            attention=att,
            partial=par,
            out=out,
        )

    fails = []
    # Eager: one step at a time, checked after each.
    cache = gpu(case["cache"])
    for k, buf in enumerate(bufs):
        step(cache, *buf)
        torch.cuda.synchronize()
        out = buf[3]
        if not same_bits(out.cpu(), ref_outs[k]):
            bad = (out.cpu().float() != ref_outs[k].float()).sum().item()
            fails.append(f"eager step {k}: out differs ({bad} elems)")
        if not same_bits(cache.cpu(), ref_caches[k]):
            fails.append(f"eager step {k}: cache differs")
        if not (_agree(out, group) and _agree(cache, group)):
            fails.append(f"eager step {k}: ranks disagree")
    # Graph: every step in one capture, replayed from the initial state.
    cache = gpu(case["cache"])
    for buf in bufs:  # warm-up outside the capture
        step(cache, *buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for buf in bufs:
            step(cache, *buf)
    cache.copy_(gpu(case["cache"]))
    for buf in bufs:
        buf[3].fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph.replay()
    torch.cuda.synchronize()
    last = bufs[-1][3]
    if not same_bits(last.cpu(), ref_outs[-1]) or not same_bits(
        cache.cpu(), ref_caches[-1]
    ):
        fails.append("graph replay differs")
    if not (_agree(last, group) and _agree(cache, group)):
        fails.append("graph replay: ranks disagree")
    del graph
    return fails


def _verify_rank(rank, tp, init_method, cases):
    group = _init(rank, tp, init_method, stock=False).cpu_group
    dev = torch.device(f"cuda:{rank}")
    engines = {}
    for schedule, site, hidden, dtype in sorted(
        {(c["schedule"], c["site"], c["hidden"], c["dtype"]) for c in cases}
    ):
        engines[schedule, site, hidden, dtype] = _engine(
            schedule,
            group=group,
            device=dev,
            rank=rank,
            world_size=tp,
            hidden=hidden,
            site=site,
            width=WIDTH,
            dtype=getattr(torch, dtype),
        )
    rows_out = []
    try:
        for c in cases:
            eng = engines[c["schedule"], c["site"], c["hidden"], c["dtype"]]
            esz = torch.tensor([], dtype=getattr(torch, c["dtype"])).element_size()
            rows_out.append(
                {
                    **{
                        k: c[k]
                        for k in (
                            "schedule",
                            "site",
                            "dtype",
                            "hidden",
                            "rows",
                            "boundary",
                            "track",
                            "special",
                        )
                    },
                    "variant": eng.variant(c["rows"] * c["hidden"] * esz),
                    "fails": _verify_case(eng, c, rank, tp, dev, group),
                }
            )
    finally:
        _teardown(engines.values(), group)
    return rows_out


def _bench_rank(rank, tp, init_method, hidden, tokens, reps, rounds):
    import flydsl_allreduce_bench as fab

    from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduce

    tp_group = _init(rank, tp, init_method, stock=True)
    group = tp_group.cpu_group
    ca = tp_group.device_communicator.ca_comm
    dev = torch.device(f"cuda:{rank}")
    fused = {
        (schedule, site): _engine(
            schedule,
            group=group,
            device=dev,
            rank=rank,
            world_size=tp,
            hidden=hidden,
            site=site,
        )
        for schedule in SCHEDULES
        for site in ("attn", "moe")
    }
    plain = OneShotAllReduce(
        group=group, device=dev, rank=rank, world_size=tp, max_bytes=1 << 30
    )
    plain.preload()
    tmax = max(tokens)
    case = make_case(
        "moe", tmax, hidden, 1, boundary=False, track=False, special=False, seed=5
    )
    weight = case["weight"].to(dev)
    cache = case["cache"].to(dev)
    safe_idx, cache_mask = case["safe_idx"].to(dev), case["cache_mask"].to(dev)
    attention, partial = case["steps"][0][1].to(dev), case["steps"][0][2].to(dev)
    bufs = {
        n: torch.empty(tmax * hidden * 4, dtype=torch.uint8, device=dev)
        for n in ("inp", "out", "ar", "fly")
    }
    rows = []
    try:
        for site, t in itertools.product(("attn", "moe"), tokens):
            dt = torch.bfloat16 if site == "attn" else torch.float32
            esz = torch.tensor([], dtype=dt).element_size()

            def view(n, d=dt, t=t):
                return (
                    bufs[n][: t * hidden * torch.tensor([], dtype=d).element_size()]
                    .view(d)
                    .view(t, hidden)
                )

            x = view("inp")
            x.copy_((torch.randn(t, hidden) * 2).to(dt))
            out = view("out", torch.bfloat16)
            kw = (
                {"attention": attention[:t], "partial": partial[:t]}
                if site == "moe"
                else {}
            )

            def fused_call(schedule, site=site, x=x, out=out, t=t, kw=kw):
                fused[schedule, site].allreduce_sconv(
                    x, weight, cache, safe_idx[:t], cache_mask[:t], out=out, **kw
                )

            def cdr(x=x):
                reg = (
                    ca.enable_register_for_capturing
                    and torch.cuda.is_current_stream_capturing()
                )
                ca.all_reduce(x, out=view("ar"), use_new=True, registered_input=reg)

            thunks = {
                "oneshot": lambda: fused_call("oneshot"),
                "twoshot": lambda: fused_call("twoshot"),
                "cdr_ar": cdr,
            }
            if site == "attn":
                thunks["fly_ar"] = lambda x=x: plain.allreduce(x, view("fly"))
            graphs = {n: fab.capture(th) for n, th in thunks.items()}
            times = fab.time_graphs(graphs, group, reps=reps, rounds=rounds)
            rows.append(
                {
                    "site": site,
                    "T": t,
                    "bytes": t * hidden * esz,
                    "us": times,
                    "variant": fused["twoshot", site].variant(t * hidden * esz),
                }
            )
            del graphs
    finally:
        _teardown([*fused.values(), plain], group)
    return rows


def _spawn(target, tp, **kw):
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init = get_distributed_init_method(get_ip(), get_open_port())
    pool = Pool(tp)
    try:
        futs = [pool.apply_async(target, (r, tp, init), kw) for r in range(tp)]
        res = [f.get(timeout=SPAWN_TIMEOUT_S) for f in futs]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return res


def verify_cases(schedules, hiddens, tokens):
    cases = []
    sites = (
        ("attn", "bfloat16", False),
        ("moe", "float32", False),
        ("moe", "float32", True),
        ("moe", "bfloat16", False),
    )
    for seed, (
        schedule,
        hidden,
        rows,
        (site, dtype, boundary),
        track,
        special,
    ) in enumerate(
        itertools.product(
            schedules,
            hiddens,
            tokens,
            sites,
            (False, True),
            (False, True),
        ),
        start=1,
    ):
        cases.append(
            {
                "schedule": schedule,
                "site": site,
                "dtype": dtype,
                "hidden": hidden,
                "rows": rows,
                "boundary": boundary,
                "track": track,
                "special": special,
                "seed": seed,
            }
        )
    return cases


STRESS_CALLS = 200
STRESS_GRID = 4


def _stress_rank(rank, tp, init_method, schedule, site, dtype, hidden, rows):
    """One rank of a stress run (see the module docstring). Returns failures."""
    import numpy as np
    import torch.distributed as dist

    from aiter.ops.flydsl.allreduce_policy import OneShotRung

    group = _init(rank, tp, init_method, stock=False).cpu_group
    dev = torch.device(f"cuda:{rank}")
    ladder = (
        (
            OneShotRung(
                min_bytes=0, atoms=1, grid_cap=STRESS_GRID, fanout="peer", block=64
            ),
        )
        if schedule == "oneshot"
        else ((0, 1, STRESS_GRID, 1),)
    )
    eng = _engine(
        schedule,
        group=group,
        device=dev,
        rank=rank,
        world_size=tp,
        hidden=hidden,
        site=site,
        width=WIDTH,
        dtype=getattr(torch, dtype),
        ladder=ladder,
    )
    case = make_case(
        site,
        rows,
        hidden,
        tp,
        boundary=False,
        track=True,
        special=False,
        seed=17,
        dtype=getattr(torch, dtype),
        n_steps=STRESS_CALLS,
    )
    ref_outs, ref_caches = reference_steps(case, site)
    trk = case["track"]
    weight, safe_idx, cache_mask = (
        case[k].to(dev) for k in ("weight", "safe_idx", "cache_mask")
    )
    tmask, tidx = trk[0].to(dev), trk[1].to(dev)
    inputs = [
        (
            parts[rank].to(dev),
            None if att is None else att.to(dev),
            None if par is None else par.to(dev),
        )
        for parts, att, par in case["steps"]
    ]
    outs = torch.empty(STRESS_CALLS, rows, hidden, dtype=torch.bfloat16, device=dev)
    cache = case["cache"].to(dev)
    rng = np.random.default_rng(1000 + rank)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    for k, (inp, att, par) in enumerate(inputs):
        if rng.random() < 0.5:
            torch.cuda._sleep(int(rng.integers(1, 200_000)))
        eng.allreduce_sconv(
            inp,
            weight,
            cache,
            safe_idx,
            cache_mask,
            track_mask=tmask,
            track_indices=tidx,
            attention=att,
            partial=par,
            out=outs[k],
        )
    torch.cuda.synchronize()
    fails = []
    bad = [k for k in range(STRESS_CALLS) if not same_bits(outs[k].cpu(), ref_outs[k])]
    if bad:
        fails.append(f"{len(bad)} calls differ, first {bad[0]}")
    if not same_bits(cache.cpu(), ref_caches[-1]):
        fails.append("final cache differs")
    if not (_agree(outs, group) and _agree(cache, group)):
        fails.append("ranks disagree")
    _teardown([eng], group)
    return fails


def stress_allreduce_sconv(tp, schedules, hidden, rows):
    df = []
    for schedule, (site, dtype) in itertools.product(
        schedules, (("attn", "bfloat16"), ("moe", "float32"))
    ):
        per_rank = _spawn(
            _stress_rank,
            tp,
            schedule=schedule,
            site=site,
            dtype=dtype,
            hidden=hidden,
            rows=rows,
        )
        fails = sorted({f for pr in per_rank for f in pr})
        df.append(
            {
                "tp": tp,
                "schedule": schedule,
                "site": site,
                "hidden": hidden,
                "rows": rows,
                "calls": STRESS_CALLS,
                "result": "ok" if not fails else "; ".join(fails),
            }
        )
    return pd.DataFrame(df)


def test_allreduce_sconv(tp, schedules, hiddens, tokens):
    per_rank = _spawn(_verify_rank, tp, cases=verify_cases(schedules, hiddens, tokens))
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


def bench_allreduce_sconv(tp, hidden, tokens, reps=20, rounds=5):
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
                "site": row["site"],
                "T": row["T"],
                "bytes": row["bytes"],
                **us,
                "variant": row["variant"],
            }
        )
    return pd.DataFrame(df)


def main():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() not in ("gfx942", "gfx950"):
        aiter.logger.warning(
            "one-shot sconv unsupported on %s; skipping", get_gfx_runtime()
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
    parser.add_argument(
        "--schedule", nargs="*", choices=SCHEDULES, default=list(SCHEDULES)
    )
    parser.add_argument("--hidden", type=int, nargs="*", default=[2304, 4608])
    parser.add_argument("-m", "--tokens", type=int, nargs="*", default=None)
    args = parser.parse_args()
    set_start_method("spawn", force=True)
    tps = args.tp or [w for w in (2, 4, 8) if w <= torch.cuda.device_count()]
    failed = False
    for tp in tps:
        if args.scenario == "verify":
            df = test_allreduce_sconv(
                tp, args.schedule, args.hidden, args.tokens or [1, 3, 8, 17]
            )
            failed |= bool((df["result"] != "ok").any())
            aiter.logger.info(
                "allreduce_sconv verify TP%d:\n%s", tp, df.to_markdown(index=False)
            )
        elif args.scenario == "stress":
            for hidden in args.hidden:
                for rows in args.tokens or [17]:
                    df = stress_allreduce_sconv(tp, args.schedule, hidden, rows)
                    failed |= bool((df["result"] != "ok").any())
                    aiter.logger.info(
                        "allreduce_sconv stress TP%d:\n%s",
                        tp,
                        df.to_markdown(index=False),
                    )
        else:
            for hidden in args.hidden:
                df = bench_allreduce_sconv(
                    tp, hidden, args.tokens or [1, 2, 4, 8, 16, 32, 64]
                )
                aiter.logger.info(
                    "allreduce_sconv bench TP%d H=%d:\n%s",
                    tp,
                    hidden,
                    df.to_markdown(index=False, floatfmt=".2f"),
                )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
