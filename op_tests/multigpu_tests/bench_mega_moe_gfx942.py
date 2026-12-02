# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx942's MoE time in sglang's steps: DeepSeek-V4-Flash, EP8 on 8 x MI300X.

sglang (``--moe-a2a-backend megamoe``, 8 DP attention ranks, EAGLE with 4 draft tokens)
calls the layer once per MoE layer (43) of every step, and its MTP layer's MoE three
times per decode step (draft extend on 4 rows per request, two draft steps on one) and
once per extend step. When every rank decodes (or idles), the step runs small_M at the
decode capacity (``forward_small_m``), otherwise large_M (``forward``) at
max_tok_per_rank 8192; a rank without tokens brings one padding row (id == experts).
This bench replays those calls:

- ``--trace DIR``: the steps of a recorded sglang run, with each rank's token count and
  real top-6 ids per layer (the routing skew included). The MTP layer's ids are not
  recorded: its calls take layer 42's ids of the same rows.
- otherwise ``--cases``: synthetic steps, with uniform routing or (``--routing
  dist:FILE``) top-k ids sampled from an expert distribution sglang recorded.

``--world 4`` / ``--model`` (``--redundant``) bench another layer over 4 or 8 ranks, as
test_mega_moe_gfx942.py does.

Each call is timed alone, as in sglang, where attention runs between two MoE layers:
L2 and MALL flushed by a 512 MiB read, the experts one of ``--copies`` copies (rotated;
a layer's experts are 384 MiB per rank, more than the MALL), the ranks aligned by a GPU
spin and an all-reduce, CUDA events around the call, the slowest rank's time (the
median of ``--rounds``). The configurations run each call back to back, in alternating
order:

- sglang: decode steps on small_M, extend steps on large_M (what sglang runs)
- main128+large: decode steps on the main path at the decode capacity (sglang before
  the small kernel; what a8w8's small_M runs), extend steps on large_M
- small+main: decode steps on small_M, extend steps on the main path
- main: every step on the main path (neither small_M nor large_M)
- large: every step on large_M (sglang without a decode capacity)
- auto: every step on the path the instance's route_policy picks for the ranks' rows
  (``forward(..., counts=)``; ``--policy`` overrides the measured one)
- sglang#2: sglang again, the noise of the measurement

``--tune`` times small_M (within ``--decode-mtpr``), the main path and large_M alone on
every case (default: every rank alike, one rank prefilling while the others decode, half
of them or all but one prefilling) and fits a RoutePolicy: small_max, the most rows on
the busiest rank up to which small_M stays within 2% of the fastest path, and main_max /
main_total, the thresholds whose picks lose the least time over the other cases, each
halfway between the nearest cases it splits. It prints the
policy for ``routes.py`` with what its picks, the measured policy's and the best path of
every case cost.

To record a trace, serve with the recorder and an admin key (the recorder copies every
step's ids to the host, which slows the server down; with EAGLE, its per-token gatherer
must skip the MTP layer, which has no layer index):

    SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/edr sglang serve ... \\
        --moe-a2a-backend megamoe --expert-distribution-recorder-mode per_token \\
        --admin-api-key KEY
    curl -X POST -H "Authorization: Bearer KEY" $URL/start_expert_distribution_record
    (the workload)
    curl -X POST -H "Authorization: Bearer KEY" $URL/stop_expert_distribution_record
    curl -X POST -H "Authorization: Bearer KEY" $URL/dump_expert_distribution_record

then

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
from test_mega_moe_gfx942 import _free_port, _make_weights, _skip_reason

import aiter
from aiter import dtypes

H, I, E, TOPK, SWIGLU_LIMIT, WORLD = (
    tm.H,
    tm.I,
    tm.E,
    tm.TOPK,
    tm.SWIGLU_LIMIT,
    tm.WORLD,
)
LAYERS = 43
MTPR = 8192  # sglang's max_tok_per_rank (chunked prefill 16384 fits on every rank)
DRAFT_TOKENS = 4  # --speculative-num-draft-tokens: rows per request of a verify step
EXTEND, MIXED = 1, 3  # sglang ForwardMode values of steps with extending ranks
# (path of decode steps, path of extend steps)
CONFIGS = {
    "sglang": ("small", "large"),
    "main128+large": ("main128", "large"),
    "small+main": ("small", "main"),
    "main": ("main", "main"),
    "large": ("large", "large"),
    "auto": ("auto", "auto"),
    "sglang#2": ("small", "large"),
}
SPIN = 2_000_000  # GPU cycles each rank spins before the aligning all-reduce


def _use_model(args):
    """Point this bench (and the test module it takes the weights from) at --model's
    layer over --world ranks."""
    global H, I, E, TOPK, SWIGLU_LIMIT, WORLD
    tm._use_model(args.model, args.world, args.redundant)
    H, I, E, TOPK = tm.H, tm.I, tm.E, tm.TOPK
    SWIGLU_LIMIT, WORLD = tm.SWIGLU_LIMIT, tm.WORLD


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
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import MegaMoEGfx942, RoutePolicy

    steps = _steps(args, rank)
    calls = _calls(steps, args.mtp, args.layers)
    weights, _ = _make_weights(rank, args.quant)
    weights = MegaMoEGfx942.prepare_weights(
        *weights, w1_gate_up_interleaved=False, quant=args.quant
    )
    copies = [weights] + [
        tuple(t.clone() for t in weights) for _ in range(args.copies - 1)
    ]
    policy = RoutePolicy(*args.policy) if args.policy else None

    def layer(mtpr, small, large):
        return MegaMoEGfx942(
            rank=rank,
            world_size=WORLD,
            model_dim=H,
            inter_dim=I,
            experts=E,
            topk=TOPK,
            w1=weights[0],
            w1_scale=weights[1],
            w2=weights[2],
            w2_scale=weights[3],
            max_tok_per_rank=mtpr,
            quant=args.quant,
            swiglu_limit=SWIGLU_LIMIT,
            small_m_mtprs=(args.decode_mtpr,),
            small_m_enabled=small,
            large_m_enabled=large,
            route_policy=policy,
        )

    # path: (instance, call). small_M, large_M and the main path (on large_M's buffers,
    # picked per call by set_large_m_enabled) on one instance; main128 on another.
    paths = {p for c in args.configs for p in CONFIGS[c]}
    if args.tune:
        paths = {"small", "main", "large"}
    sl = layer(MTPR, True, True) if paths & {"small", "large", "main", "auto"} else None

    def extend(large):
        def call(m, x, w, i, rows):
            m.set_large_m_enabled(large)
            return m.forward(x, w, i)

        return call

    def auto(m, x, w, i, rows):
        # large_M back among the paths that the rows may pick
        m.set_large_m_enabled(True)
        return m.forward(x, w, i, counts=rows)

    small = (
        sl,
        lambda m, x, w, i, rows: m.forward_small_m(
            x, w, i, max_tokens=max(max(rows), 1)
        ),
    )
    run_path = {
        "small": small,
        "large": (sl, extend(True)),
        "main": (sl, extend(False)),
        "auto": (sl, auto),
    }
    if "main128" in paths:
        run_path["main128"] = (
            layer(args.decode_mtpr, False, False),
            lambda m, x, w, i, rows: m.forward(x, w, i),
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
    """Time small_M (within --decode-mtpr), the main path and large_M alone on every
    case: --layers layers, each the slowest rank's median of --rounds; rank 0 fits and
    prints the RoutePolicy."""
    paths = ("small", "main", "large")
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
    """(small_max, main_max, main_total) from the timed cases: small_M up to the most
    rows on the busiest rank where it stays within ``tol`` of the fastest path on every
    case up to them; then the main / large_M thresholds whose picks lose the least time
    over the other cases, each halfway between the nearest cases it splits (no bound
    where no large_M pick needs it)."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx942.routes import UNBOUNDED

    t = _timed_paths(times, paths)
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
    best = None
    for m in sorted({0, UNBOUNDED} | {busy[c] for c in rest}):
        for s in sorted({UNBOUNDED} | {tot[c] for c in rest}):
            picks = ["main" if busy[c] <= m and tot[c] <= s else "large" for c in rest]
            cost = sum(t[c][p] for c, p in zip(rest, picks))
            if best is None or cost < best[0] - 1e-6:
                best = (cost, m, s)
    _, m, s = best
    main = [c for c in rest if busy[c] <= m and tot[c] <= s]
    large = [c for c in rest if c not in main]
    if not main:
        return small_max, 0, UNBOUNDED

    def halfway(lo, hi):
        return UNBOUNDED if not hi else (max(lo) + min(hi)) // 2

    s = halfway([tot[c] for c in main], [tot[c] for c in large if busy[c] <= m])
    m = halfway([busy[c] for c in main], [busy[c] for c in large if tot[c] <= s])
    return small_max, m, s


def _tune_report(args, cases, times, paths, policy):
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl.kernels.mega_moe_gfx942 import RoutePolicy

    fitted = RoutePolicy(*_fit(cases, times, paths))
    names = {"small_M": "small", "main": "main", "large_M": "large"}
    df = pd.DataFrame(times.numpy(), columns=[f"{p} us" for p in paths])
    df.insert(0, "rows", [",".join(map(str, c)) for c in cases])
    best = [p for p in df[[f"{p} us" for p in paths]].idxmin(axis=1).str[:-3]]
    df["best"] = best
    timed = _timed_paths(times, paths)
    cost = {"best": [min(ti.values()) for ti in timed]}
    for name, pol in (("fitted", fitted), ("measured", policy)):
        picks = [
            names[pol.pick(c, small_rows=args.decode_mtpr, large=True)] for c in cases
        ]
        df[name] = picks
        cost[name] = [ti[p] for ti, p in zip(timed, picks)]
    log = aiter.logger.info
    log(
        "MegaMoEGfx942 %s %s over %d ranks, %s routing, us per layer (markdown):\n%s",
        args.quant,
        args.model,
        WORLD,
        args.routing,
        df.to_markdown(index=False, floatfmt=".0f"),
    )
    totals = {k: sum(v) for k, v in cost.items()}
    log(
        "over the cases: best %.0f us, fitted %+.1f%%, measured %s %+.1f%%",
        totals["best"],
        100 * (totals["fitted"] / totals["best"] - 1),
        policy,
        100 * (totals["measured"] / totals["best"] - 1),
    )
    key = (get_cu_num(), WORLD, H, I, E // WORLD, TOPK, args.quant)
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
    title = f"MegaMoEGfx942 {args.quant} in sglang's steps " + (
        f"(trace {args.trace})" if args.trace else "(synthetic)"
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
    log("MoE ms over the steps (markdown):\n%s", total.to_markdown(floatfmt=".1f"))
    per_step = df.groupby("step")[cfgs].sum().div(kinds, axis=0) / 1e3
    log("MoE ms per step (markdown):\n%s", per_step.to_markdown(floatfmt=".2f"))
    target = df[df.part == "target"]
    calls_by = target.groupby(["step", "rows/rank <="])[cfgs]
    table = calls_by.mean().join(calls_by.size().rename("calls"))
    log("us per target call (markdown):\n%s", table.to_markdown(floatfmt=".0f"))


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MegaMoEGfx942 in sglang's steps on 8 GPUs",
    )
    parser.add_argument(
        "-q", "--quant", choices=["a8w4", "a8w8"], default="a8w4", help="experts"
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
        help="small_max,main_max,main_total of the auto config's RoutePolicy "
        "(default: the measured one, routes.py)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="time each path on every case and fit a RoutePolicy",
    )
    args = parser.parse_args()
    _use_model(args)
    if args.redundant < 0 or E % WORLD:
        parser.error(f"--redundant {args.redundant}: {E} experts over {WORLD} ranks")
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
    reason = _skip_reason(args.quant, args.model)
    if reason:
        aiter.logger.warning("bench_mega_moe_gfx942 skipped: %s", reason)
        return
    mp.spawn(_worker, args=(_free_port(), args), nprocs=WORLD, join=True)


if __name__ == "__main__":
    main()
