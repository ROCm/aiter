# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx942's MoE time in sglang's steps (default DeepSeek-V4-Flash, EP8): the calls
sglang makes per step (43 MoE layers, the MTP layer's MoE three times per decode step,
at max_tok_per_rank 8192), replayed from ``--trace DIR`` (a recorded run) or
``--cases`` (synthetic, uniform or ``--routing dist:FILE``). sglang passes no counts:
its decode steps run small_M at its capacity (``--decode-mtpr``), its extend steps the
hybrid path with every large_M task its split takes (``CONFIGS["sglang"]``); the
"sglang+counts" config passes every rank's rows, so that route_policy (or ``--policy``)
picks small_M, main tasks only or the hybrid path.
Each call is timed alone as in sglang: caches flushed, experts rotated over ``--copies``,
ranks aligned, the slowest rank's time (median of ``--rounds``); the ``CONFIGS`` run
back to back, alternating. ``--tune`` times small_M, main and the hybrid path on every
case and fits a RoutePolicy for ``routes.py`` (small_M within 2% of the fastest path,
the main-only rule that loses the least time).

To record a trace (with EAGLE, its per-token gatherer must skip the MTP layer):

    SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/edr sglang serve ... \\
        --moe-a2a-backend megamoe --expert-distribution-recorder-mode per_token \\
        --admin-api-key KEY
    curl -X POST -H "Authorization: Bearer KEY" $URL/start_expert_distribution_record
    (the workload)
    curl -X POST -H "Authorization: Bearer KEY" $URL/stop_expert_distribution_record
    curl -X POST -H "Authorization: Bearer KEY" $URL/dump_expert_distribution_record
    python3 op_tests/multigpu_tests/bench_mega_moe_gfx942.py --trace /tmp/edr
"""

import argparse
import gc
import glob
import logging
import math
import os

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "8G")

import pandas as pd
import test_mega_moe_gfx942 as tm
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_mega_moe_gfx942 import _free_port, _make_weights, _markdown, _skip_reason

import aiter
from aiter import dtypes

H, I, E, TOPK, WORLD = tm.H, tm.I, tm.E, tm.TOPK, tm.WORLD
LAYERS = 43
MTPR = 8192  # sglang's max_tok_per_rank (chunked prefill 16384 fits on every rank)
DRAFT_TOKENS = 4  # --speculative-num-draft-tokens: rows per request of a verify step
EXTEND, MIXED = 1, 3  # sglang ForwardMode values of steps with extending ranks
# (path of decode steps, path of extend steps); main128: main at the decode capacity
CONFIGS = {
    "sglang": ("small_cap", "full_hybrid"),  # what sglang runs (no counts)
    "sglang+counts": ("small", "auto"),  # the same calls with every rank's rows
    "main128+hybrid": ("main128", "hybrid"),
    "small+main": ("small", "main"),
    "main": ("main", "main"),
    "hybrid": ("small", "hybrid"),  # extend steps on the hybrid path
    "auto": ("auto", "auto"),  # the path route_policy (or --policy) picks
    "sglang#2": ("small_cap", "full_hybrid"),  # sglang again: the measurement's noise
}
# --policy's values, in order
POLICY_FIELDS = ("small_max", "hybrid", "hybrid_main_pct", "hybrid_main_max")
SPIN = 2_000_000  # GPU cycles each rank spins before the aligning all-reduce


def _use_model(args):
    """Point this bench (and the test module it takes the weights from) at --model's
    layer over --world ranks."""
    global H, I, E, TOPK, WORLD
    tm._use_model(args.model, args.world, args.redundant)
    H, I, E, TOPK, WORLD = tm.H, tm.I, tm.E, tm.TOPK, tm.WORLD


def _dist_ids(routing):
    """dist:FILE[:PLACE]: top-k ids of n rows of a layer, sampled without replacement in
    proportion to the layer's expert distribution that sglang recorded (stat mode:
    logical_count [steps, layers, experts]), the experts placed on the ranks as a static
    EPLB placement balances them (PLACE lpt, the default: by count, each to the least
    loaded rank with room) or in order (trivial)."""
    _, path, *place = routing.split(":")
    place = place[0] if place else "lpt"
    counts = torch.load(path, weights_only=True, map_location="cpu")
    counts = counts["logical_count"].double()
    counts = counts.sum(0) if counts.dim() == 3 else counts
    if counts.shape[-1] != E or place not in ("lpt", "trivial"):
        raise SystemExit(
            f"--routing {routing}: {counts.shape[-1]} experts recorded, the layer has "
            f"{E}; PLACE lpt or trivial"
        )
    phys = []
    for layer in counts:
        p = torch.arange(E)
        if place == "lpt":
            per_rank, loads, used = E // WORLD, [0.0] * WORLD, [0] * WORLD
            for e in layer.argsort(descending=True).tolist():
                r = min(
                    (r for r in range(WORLD) if used[r] < per_rank),
                    key=lambda r: loads[r],
                )
                p[e] = r * per_rank + used[r]
                loads[r] += float(layer[e])
                used[r] += 1
        phys.append(p.cuda())
    probs = (counts + 1e-9).float().cuda()

    def ids(layer, n, gen):
        layer %= len(phys)
        logical = torch.multinomial(
            probs[layer].expand(n, E), TOPK, replacement=False, generator=gen
        )
        return phys[layer][logical]

    return ids


def _trace_steps(path, rank):
    """This rank's recorded steps: {forward_pass_id: (mode, ids [layers, T, TOPK])}."""
    files = glob.glob(os.path.join(path, f"expert_distribution_recorder_*_{rank}.pt"))
    if len(files) != 1:
        raise SystemExit(f"{path}: expected one dump of rank {rank}, found {files}")
    records = torch.load(files[0], weights_only=True)["records"]
    return {
        r["forward_pass_id"]: (r["forward_mode"], r["topk_ids_of_layer"][:, :, :TOPK])
        for r in records
    }


def _steps(args, rank):
    """The steps in the same order on every rank: (kind, tokens of each rank, this
    rank's ids of a layer)."""
    if args.trace:
        local = _trace_steps(args.trace, rank)
        meta = [None] * WORLD
        dist.all_gather_object(
            meta, {p: (m, ids.shape[1]) for p, (m, ids) in local.items()}
        )
        steps = []
        for p in sorted(set.intersection(*(set(m) for m in meta))):
            tokens = [m[p][1] for m in meta]
            if not any(tokens):
                continue
            kind = (
                "extend" if any(m[p][0] in (EXTEND, MIXED) for m in meta) else "decode"
            )
            steps.append((kind, tokens, lambda layer, ids=local[p][1]: ids[layer]))
    else:
        sample = _dist_ids(args.routing) if args.routing != "uniform" else None
        steps = []
        for c, case in enumerate(args.cases):
            kind, counts = case.split(":")
            counts = [int(n) for n in counts.split(",")]
            tokens = counts * WORLD if len(counts) == 1 else counts
            if kind not in ("decode", "extend") or len(tokens) != WORLD:
                raise SystemExit(f"--cases {case}: decode|extend:N or {WORLD} counts")

            def ids(layer, n=tokens[rank], c=c):
                gen = torch.Generator(device="cuda").manual_seed(
                    (c * LAYERS + layer) * WORLD + rank
                )
                if sample is not None:
                    return sample(layer, n, gen)
                scores = torch.randn((n, E), device="cuda", generator=gen)
                return scores.topk(TOPK, dim=-1).indices

            steps.append((kind, tokens, ids))
    if args.steps and args.steps < len(steps):
        stride = len(steps) / args.steps
        steps = [steps[int(i * stride)] for i in range(args.steps)]
    return steps


def _calls(steps, mtp, layers):
    """(step, kind, part, layer, rows of each rank, row stride) of every call."""
    calls = []
    for s, (kind, tokens, _) in enumerate(steps):
        for layer in range(layers):
            calls.append((s, kind, "target", layer, tokens, 1))
        if not mtp:
            continue
        calls.append((s, kind, "mtp", layers - 1, tokens, 1))
        if kind == "decode":
            rows = [-(-n // DRAFT_TOKENS) for n in tokens]
            calls += [(s, kind, "mtp", layers - 1, rows, DRAFT_TOKENS)] * 2
    return calls


def _worker(rank, port, args):
    _use_model(args)
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "localhost", str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", rank=rank, world_size=WORLD, device_id=device
    )
    import mori.shmem as ms

    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    if rank:
        aiter.logger.setLevel(logging.WARNING)
    try:
        _bench(rank, args)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        ms.shmem_finalize()
        dist.destroy_process_group()


def _bench(rank, args):
    from aiter.ops.flydsl.kernels.moe.mega_moe.gfx942 import MegaMoEGfx942, RoutePolicy

    steps = _steps(args, rank)
    calls = _calls(steps, args.mtp, args.layers)
    tm._STATE["x_quant"] = args.x_quant  # the layers' x quant (tm._layer)
    weights, _ = _make_weights(rank)
    weights = MegaMoEGfx942.prepare_weights(*weights)
    copies = [weights] + [
        tuple(t.clone() for t in weights) for _ in range(args.copies - 1)
    ]
    policy = None
    if args.policy is not None:
        policy = RoutePolicy(**dict(zip(POLICY_FIELDS, args.policy)))
    if args.hybrid_tail_min is not None:
        from aiter.ops.flydsl.kernels.moe.mega_moe.gfx942 import host

        tail_min = args.hybrid_tail_min
        if isinstance(tail_min, int):
            tail_min = (tail_min, tail_min)
        host.HYBRID_TAIL_MIN = dict.fromkeys(host.HYBRID_TAIL_MIN, tuple(tail_min))

    def layer(mtpr, small_mtpr):
        return tm._layer(rank, weights, mtpr, small_mtpr, policy)

    # path: (instance, call). small_M, the main path and the hybrid path on one
    # instance; main128 on another.
    paths = {p for c in args.configs for p in CONFIGS[c]}
    if args.tune:
        paths = {"small", "main", "full_hybrid"}
    on_sl = {"small", "small_cap", "main", "auto", "hybrid", "full_hybrid"}
    sl = layer(MTPR, args.decode_mtpr) if paths & on_sl else None

    small = (
        sl,
        lambda m, x, w, i, rows: m.forward_small_m(
            x, w, i, max_tokens=max(max(rows), 1)
        ),
    )
    run_path = {
        "small": small,
        # sglang's decode call: max_tokens its capacity (on MI308X the variant)
        "small_cap": (
            sl,
            lambda m, x, w, i, rows: m.forward_small_m(
                x, w, i, max_tokens=args.decode_mtpr
            ),
        ),
        "main": (sl, lambda m, x, w, i, rows: m.forward(x, w, i, route="main")),
        "auto": (sl, lambda m, x, w, i, rows: m.forward(x, w, i, counts=rows)),
        # with the rows: the policy may run main tasks only (hybrid_main_only)
        "hybrid": (
            sl,
            lambda m, x, w, i, rows: m.forward(x, w, i, counts=rows, route="hybrid"),
        ),
        # without them: large_M tasks wherever the experts' rows take them (--tune;
        # sglang's extend call, which passes no counts)
        "full_hybrid": (
            sl,
            lambda m, x, w, i, rows: m.forward(x, w, i, route="hybrid"),
        ),
    }
    if "main128" in paths:
        run_path["main128"] = (
            layer(args.decode_mtpr, 0),
            lambda m, x, w, i, rows: m.forward(x, w, i, route="main"),
        )
    gen = torch.Generator(device="cuda").manual_seed(rank)
    x_all = torch.randn((MTPR, H), dtype=dtypes.bf16, device="cuda", generator=gen)
    w_all = torch.randn((MTPR, TOPK), device="cuda", generator=gen).softmax(dim=-1)
    pad = (
        torch.zeros((1, H), dtype=dtypes.bf16, device="cuda"),
        torch.zeros((1, TOPK), device="cuda"),
        torch.full((1, TOPK), E, dtype=torch.int32, device="cuda"),
    )

    def inputs(call):
        s, _, _, lay, rows, stride = call
        n = rows[rank]
        if not n:
            return pad
        ids = steps[s][2](lay)[::stride][:n]
        return x_all[:n], w_all[:n], ids.to(device="cuda", dtype=torch.int32)

    def run(path, copy, x, w, ids, rows):
        mega, call = run_path[path]
        mega.bind_weights(*copies[copy])
        return call(mega, x, w, ids, rows)

    for _, kind, _, _, rows, _ in calls:
        if kind == "decode" and max(rows) > args.decode_mtpr and not args.tune:
            raise SystemExit(f"a decode step has {max(rows)} rows > --decode-mtpr")

    flush = torch.ones(1 << 29, dtype=torch.uint8, device="cuda")
    bar = torch.zeros(1, device="cuda")
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    def timed(path, copy, x, w, ids, rows):
        flush.max()
        dist.barrier()
        torch.cuda._sleep(SPIN)
        dist.all_reduce(bar)
        ev0.record()
        run(path, copy, x, w, ids, rows)
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1e3

    if args.tune:
        return _tune(rank, args, steps, inputs, timed, sl.route_policy)

    def path_of(cfg, kind):
        return CONFIGS[cfg][kind == "extend"]

    # Compile and warm every path once per kind of step.
    for kind in ("decode", "extend"):
        first = next((c for c in calls if c[1] == kind), None)
        for cfg in args.configs if first else ():
            for copy in range(min(2, args.copies)):
                timed(path_of(cfg, kind), copy, *inputs(first), first[4])

    times = torch.zeros((len(calls), len(args.configs)), device="cuda")
    rounds = torch.zeros((args.rounds, len(args.configs)), device="cuda")
    order = list(enumerate(args.configs))
    gc.collect()
    gc.disable()
    for i, call in enumerate(calls):
        x, w, ids = inputs(call)
        path = {cfg: path_of(cfg, call[1]) for cfg in args.configs}
        for r in range(args.rounds):
            for j, cfg in order if (i + r) % 2 == 0 else reversed(order):
                copy = (i + r) % args.copies
                rounds[r, j] = timed(path[cfg], copy, x, w, ids, call[4])
        # The slowest rank of each round, then the median round: a host stall on any
        # rank (all of them wait for it) spoils one round, not the call.
        dist.all_reduce(rounds, op=dist.ReduceOp.MAX)
        times[i] = rounds.median(dim=0).values
    gc.enable()
    if rank == 0:
        _report(args, steps, calls, times.cpu())


def _bucket(kind, rows):
    t = max(rows)
    return t if kind == "decode" else min(MTPR, 1 << max(8, (t - 1).bit_length()))


def _tune_cases(world):
    """--tune's default cases: every rank alike, one rank prefilling while the others
    decode, half of them or all but one prefilling."""
    alike = [
        [n] * world for n in (8, 32, 128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192)
    ]
    one = [
        [n] + [k] * (world - 1) for n in (512, 1024, 2048, 4096, 8192) for k in (2, 32)
    ]
    half = [
        [n] * (world // 2) + [2] * (world // 2)
        for n in (1024, 2048, 3072, 4096, 6144, 8192)
    ]
    most = [[n] * (world - 1) + [2] for n in (2048, 3072, 4096)]
    return ["extend:" + ",".join(map(str, c)) for c in alike + one + half + most]


def _tune(rank, args, steps, inputs, timed, policy):
    """Time small_M (within --decode-mtpr), the main path and the hybrid path (no
    main-only calls) alone on every case: --layers layers, each the slowest rank's
    median of --rounds; rank 0 fits and prints the RoutePolicy."""
    paths = ("small", "main", "full_hybrid")
    cases = [tokens for _, tokens, _ in steps]

    def fits(path, rows):
        return path != "small" or max(rows) <= args.decode_mtpr

    for path in paths:
        c = next((c for c, rows in enumerate(cases) if fits(path, rows)), None)
        if c is not None:
            call = (c, "extend", "target", 0, cases[c], 1)
            timed(path, 0, *inputs(call), cases[c])
    times = torch.full((len(cases), len(paths)), float("nan"))
    rounds = torch.zeros((args.rounds, len(paths)), device="cuda")
    order = list(enumerate(paths))
    gc.collect()
    gc.disable()
    for c, rows in enumerate(cases):
        total = torch.zeros(len(paths))
        for layer in range(args.layers):
            # layers spread over the model's (their expert distributions differ)
            lay = layer * max(LAYERS // args.layers, 1)
            x, w, ids = inputs((c, "extend", "target", lay, rows, 1))
            for r in range(args.rounds):
                for j, path in order if (layer + r) % 2 == 0 else reversed(order):
                    copy = (layer + r) % args.copies
                    if fits(path, rows):
                        rounds[r, j] = timed(path, copy, x, w, ids, rows)
            dist.all_reduce(rounds, op=dist.ReduceOp.MAX)
            total += rounds.median(dim=0).values.cpu()
        for j, path in order:
            if fits(path, rows):
                times[c, j] = total[j] / args.layers
    gc.enable()
    if rank == 0:
        _tune_report(args, cases, times, paths, policy)


def _timed_paths(times, paths):
    """Each case's {path: us}, without the paths it did not run."""
    return [
        {p: v for p, v in zip(paths, row) if not math.isnan(v)}
        for row in times.tolist()
    ]


def _fit(cases, times, paths, tol=0.02):
    """(small_max, hybrid_main_pct, hybrid_main_max) from the timed cases: small_M up to
    the most rows on the busiest rank where it stays within ``tol`` of the fastest path
    on every case up to them; then the main-only rule (main where the busiest rank has
    at least hybrid_main_pct percent of the rows or at most hybrid_main_max, else the
    hybrid path) whose picks lose the least time over the other cases, hybrid_main_max
    halfway between the nearest cases it splits."""
    from aiter.ops.flydsl.kernels.moe.mega_moe.gfx942.routes import UNBOUNDED

    t = _timed_paths(times, paths)
    hybrid = paths[-1]
    busy = [max(max(n, 1) for n in rows) for rows in cases]
    tot = [sum(max(n, 1) for n in rows) for rows in cases]
    small_max = 0
    for b in sorted({b for b, ti in zip(busy, t) if "small" in ti}):
        if any(
            "small" not in ti or ti["small"] > min(ti.values()) * (1 + tol)
            for bb, ti in zip(busy, t)
            if bb <= b
        ):
            break
        small_max = b
    rest = [c for c, b in enumerate(busy) if b > small_max]

    def share(c, pct):  # the busiest rank holds at least pct percent of the rows
        return 0 < pct and 100 * busy[c] >= pct * tot[c]

    best = None
    for mx in sorted({0} | {busy[c] for c in rest}):
        for pct in sorted({0} | {-(-100 * busy[c] // tot[c]) for c in rest}):
            picks = ["main" if busy[c] <= mx or share(c, pct) else hybrid for c in rest]
            cost = sum(t[c][p] for c, p in zip(rest, picks))
            if best is None or cost < best[0] - 1e-6:
                best = (cost, mx, pct)
    _, mx, pct = best
    by_rows = [busy[c] for c in rest if busy[c] <= mx]
    above = [busy[c] for c in rest if busy[c] > mx and not share(c, pct)]
    if by_rows and above:
        mx = (max(by_rows) + min(above)) // 2
    elif by_rows:
        mx = UNBOUNDED
    return small_max, pct, mx


def _tune_report(args, cases, times, paths, policy):
    from aiter.ops.flydsl.kernels.moe.mega_moe.gfx942 import RoutePolicy
    from aiter.ops.flydsl.kernels.moe.mega_moe.gfx942.mega_moe import device_cus

    small_max, pct, mx = _fit(cases, times, paths)
    fitted = RoutePolicy(small_max, hybrid_main_pct=pct, hybrid_main_max=mx)
    names = {"small_M": "small", "main": "main", "hybrid": paths[-1]}
    df = pd.DataFrame(times.numpy(), columns=[f"{p} us" for p in paths])
    df.insert(0, "rows", [",".join(map(str, c)) for c in cases])
    best = [p for p in df[[f"{p} us" for p in paths]].idxmin(axis=1).str[:-3]]
    df["best"] = best
    timed = _timed_paths(times, paths)
    cost = {"best": [min(ti.values()) for ti in timed]}
    for name, pol in (("fitted", fitted), ("measured", policy)):
        picks = [names[pol.pick(c, small_rows=args.decode_mtpr)] for c in cases]
        df[name] = picks
        cost[name] = [ti[p] for ti, p in zip(timed, picks)]
    log = aiter.logger.info
    log(
        "MegaMoEGfx942 %s over %d ranks, %s routing, us per layer (markdown):\n%s",
        args.model,
        WORLD,
        args.routing,
        _markdown(df, index=False, floatfmt=".0f"),
    )
    totals = {k: sum(v) for k, v in cost.items()}
    log(
        "over the cases: best %.0f us, fitted %+.1f%%, measured %s %+.1f%%",
        totals["best"],
        100 * (totals["fitted"] / totals["best"] - 1),
        policy,
        100 * (totals["measured"] / totals["best"] - 1),
    )
    key = (device_cus(), WORLD, H, I, E // WORLD, TOPK)
    log("routes.py _TUNED row:\n    %s: %s,", key, fitted)


def _report(args, steps, calls, times):
    cfgs = args.configs
    df = pd.DataFrame(
        [(kind, part, _bucket(kind, rows)) for _, kind, part, _, rows, _ in calls],
        columns=["step", "part", "rows/rank <="],
    )
    df[cfgs] = times.numpy()
    if args.csv:
        df.to_csv(args.csv, index=False)
    kinds = pd.Series([k for k, _, _ in steps]).value_counts()
    log = aiter.logger.info
    title = (
        "MegaMoEGfx942 in sglang's steps "
        + (f"(trace {args.trace})" if args.trace else "(synthetic)")
        + (", x quantized per token" if args.x_quant == "per_token" else "")
    )
    log(
        "%s: %d decode and %d extend steps, %d calls, slowest rank, cold",
        title,
        kinds.get("decode", 0),
        kinds.get("extend", 0),
        len(calls),
    )
    total = df.groupby(["step", "part"])[cfgs].sum() / 1e3
    total.loc[("all", ""), :] = total.sum()
    for cfg in cfgs[1:]:
        total[f"{cfg} vs {cfgs[0]}"] = (total[cfg] / total[cfgs[0]] - 1).map(
            "{:+.1%}".format
        )
    log("MoE ms over the steps (markdown):\n%s", _markdown(total, floatfmt=".1f"))
    per_step = df.groupby("step")[cfgs].sum().div(kinds, axis=0) / 1e3
    log("MoE ms per step (markdown):\n%s", _markdown(per_step, floatfmt=".2f"))
    target = df[df.part == "target"]
    calls_by = target.groupby(["step", "rows/rank <="])[cfgs]
    table = calls_by.mean().join(calls_by.size().rename("calls"))
    log("us per target call (markdown):\n%s", _markdown(table, floatfmt=".0f"))


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MegaMoEGfx942 in sglang's steps on 8 GPUs",
    )
    parser.add_argument(
        "-w", "--world", type=int, choices=[4, 8], default=8, help="EP ranks (GPUs)"
    )
    parser.add_argument(
        "--model",
        choices=list(tm.MODELS),
        default="DeepSeek-V4-Flash",
        help="whose MoE layer, split over the ranks",
    )
    parser.add_argument(
        "--redundant",
        type=int,
        default=0,
        help="experts added to the layer, as redundant copies of experts are",
    )
    parser.add_argument(
        "--trace",
        help="directory of an sglang per-token expert recorder dump (one file per "
        "rank); without it, --cases",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="synthetic steps: decode|extend:N (every rank) or one count per rank "
        "(default: decode:4 decode:16 decode:24 extend:512 extend:2048 and one rank "
        "of four idle; with --tune, its cases)",
    )
    parser.add_argument(
        "--routing",
        default="uniform",
        help="of the synthetic steps: uniform, or dist:FILE[:lpt|trivial] (top-k "
        "sampled from an expert distribution sglang recorded, logical_count)",
    )
    parser.add_argument(
        "--layers", type=int, default=LAYERS, help="MoE layers per step"
    )
    parser.add_argument(
        "--steps", type=int, default=0, help="replay this many steps, evenly spaced"
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        choices=list(CONFIGS),
        default=list(CONFIGS),
        help="the first one is the reference of the comparison",
    )
    parser.add_argument(
        "--decode-mtpr",
        type=int,
        default=128,
        help="small_M capacity (sglang's SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR)",
    )
    parser.add_argument(
        "--mtp",
        type=dtypes.str2bool,
        default=True,
        help="add the MTP layer's MoE calls (1) or not (0)",
    )
    parser.add_argument(
        "--copies", type=int, default=8, help="copies of the experts, rotated"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="time each call this many times and keep the median (a host stall on "
        "any rank makes a round ms long)",
    )
    parser.add_argument("--csv", help="save the time of every call to this file")
    parser.add_argument(
        "--policy",
        type=dtypes.str2tuple,
        default=None,
        help="small_max[,hybrid[,hybrid_main_pct[,hybrid_main_max]]] of the "
        "RoutePolicy of the configs that pass counts (sglang+counts, auto) and of the "
        "hybrid config's main-only rule (default: the measured one, routes.py)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="time each path on every case and fit a RoutePolicy",
    )
    parser.add_argument(
        "--hybrid-tail-min",
        type=dtypes.str2tuple,
        default=None,
        help="rows of an expert's tail past which the hybrid path runs it as a "
        "large_M task: N, or N,M (an expert below 256 rows, past them; default: "
        "host.HYBRID_TAIL_MIN)",
    )
    parser.add_argument(
        "--x-quant",
        choices=["per_1x128", "per_token"],
        default="per_1x128",
        help="x's (GEMM1 activation's) FP8 scales: per 1x128 or per token",
    )
    args = parser.parse_args()
    _use_model(args)
    if args.redundant < 0 or E % WORLD:
        parser.error(f"--redundant {args.redundant}: {E} experts over {WORLD} ranks")
    if isinstance(args.policy, int):
        args.policy = (args.policy,)
    if args.policy is not None and len(args.policy) > len(POLICY_FIELDS):
        parser.error(f"--policy {args.policy}: {','.join(POLICY_FIELDS)} at most")
    if args.cases is None:
        idle = [2048] * WORLD
        idle[1] = idle[WORLD // 2 + 1] = 0
        args.cases = (
            _tune_cases(WORLD)
            if args.tune
            else ["decode:4", "decode:16", "decode:24", "extend:512", "extend:2048"]
            + ["extend:" + ",".join(map(str, idle))]
        )
    if args.tune and args.trace:
        parser.error("--tune times synthetic --cases, not a --trace")
    reason = _skip_reason(args.model)
    if reason:
        aiter.logger.warning("bench_mega_moe_gfx942 skipped: %s", reason)
        return
    mp.spawn(_worker, args=(_free_port(), args), nprocs=WORLD, join=True)


if __name__ == "__main__":
    main()
