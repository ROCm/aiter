# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernel time of MiMo production attention shapes, BF16 and FP8 KV caches.

Times ``aiter.ops.unified_attention`` for the decode shapes (batches of
8-query MTP sequences at ~54k context) and the mixed steps (prefill chunks plus
decodes, ~32k query tokens) of a MiMo serving trace, for a global (full causal)
layer and a sliding-window layer (window 128, FP32 sinks), on FlyDSL and
Triton with a BF16 cache and with an FP8 (e4m3, per-tensor descale) cache.

Each measurement replays a CUDA graph of one call per layer over ``--layers``
distinct KV caches and reports the median round's per call in microseconds,
so one hiccup inside a timed run does not move the cell. Rotating distinct KV
buffers across the graph's calls is meant to reduce cross-call reuse, but it
does not prove that: whether it works depends on the shape, the KV dtype and
the device's cache, and SWA touches only a fraction of each cache. The reported
number is warmed steady-state latency, which is one metric and not a cold-start
or HBM-bound one. ``--working-set-sweep`` times a shape at a range of
``--layers`` so a reader can see where it stops moving; the JSON records the
per-cache bytes next to the device's L2 size for the same reason. The B200
column is a fixed reference measured on the same shapes, not a same-run or
matched-precision comparison.

Usage:
    python op_tests/op_benchmarks/flydsl/bench_unified_attention_mimo_shapes.py
    python ... --suite decode --kv bf16,fp8 --backends flydsl --page 64
    python ... --suite decode --shapes bs16 --backends flydsl --working-set-sweep
"""

from __future__ import annotations

import argparse
import json

import torch

HEAD_DIM, VALUE_DIM, GQA = 192, 128, 16
MTP_QUERIES = 8
WINDOW = 127

# (name, steps in the trace, batch, context, B200 full us, B200 SWA us)
DECODE = [
    ("bs9 x 8q @ 52.9k", 1, 9, 52900, 69.3, 11.3),
    ("bs14 x 8q @ 54.2k", 3, 14, 54200, 95.7, 14.2),
    ("bs15 x 8q @ 53.9k", 54, 15, 53900, 103.1, 12.5),
    ("bs16 x 8q @ 54.1k", 45, 16, 54100, 106.0, 13.1),
]

# (step, [(chunk query tokens, chunk context)], decodes, decode context,
#  B200 full us, B200 SWA us)
MIXED = [
    (204, [(32600, 32600)], 12, 55100, 4272.5, 176.7),
    (205, [(19400, 52000), (13200, 13200)], 12, 55100, 6602.9, 183.9),
    (206, [(32800, 45900)], 12, 54700, 6811.5, 189.4),
    (207, [(19700, 19700), (12900, 58900)], 12, 54700, 6395.5, 187.7),
    (208, [(28700, 48400), (3800, 3800)], 13, 55100, 7046.4, 184.9),
    (209, [(32800, 36600)], 14, 54600, 5071.7, 186.0),
    (210, [(19300, 19300), (13300, 49900)], 14, 54600, 5702.3, 186.3),
    (211, [(31900, 51200)], 15, 54300, 7801.7, 179.4),
    (219, [(32600, 32600)], 8, 52300, 4279.8, 178.8),
    (220, [(24300, 56900), (8300, 8300)], 7, 51800, 7883.7, 188.4),
    (221, [(32800, 41100)], 8, 52500, 5887.3, 181.4),
    (222, [(17400, 58500), (15100, 15100)], 8, 52500, 7034.0, 188.4),
    (223, [(32800, 47900)], 9, 53100, 7194.0, 187.3),
    (224, [(32000, 32000), (580, 48400)], 9, 53100, 4350.8, 180.5),
    (225, [(27900, 59900), (4600, 4600)], 10, 52700, 8878.5, 181.2),
    (226, [(32800, 37400)], 11, 53300, 5212.6, 185.4),
    (227, [(19800, 19800), (12700, 50100)], 11, 53300, 5706.1, 190.4),
    (228, [(31500, 51400), (1000, 1000)], 12, 53100, 7855.1, 186.5),
    (229, [(32800, 33800)], 13, 52900, 4514.0, 179.9),
    (230, [(18000, 51800), (14600, 14600)], 12, 53100, 6404.1, 185.5),
    (231, [(32800, 47300)], 13, 53000, 7061.9, 176.8),
    (232, [(29200, 29200), (3400, 50800)], 13, 53000, 4667.4, 175.8),
    (233, [(30600, 59800), (2000, 2000)], 14, 52800, 9270.0, 186.5),
    (234, [(32800, 34800)], 15, 53300, 4712.2, 184.0),
    (235, [(19100, 53900)], 15, 53300, 6164.0, 123.8),
]


def batch_of(chunks, decodes, decode_ctx):
    """(query lengths, contexts): decodes first, as vLLM schedules them."""
    queries = [MTP_QUERIES] * decodes + [q for q, _ in chunks]
    contexts = [decode_ctx] * decodes + [c for _, c in chunks]
    return queries, contexts


class Case:
    """Device inputs of one batch: Q/out, offsets and ``layers`` KV caches."""

    def __init__(self, queries, contexts, page, layers, kv_dtypes, seed=0):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        dev = "cuda"
        self.queries, self.contexts = queries, contexts
        tokens = sum(queries)
        pages_per_seq = [-(-c // page) for c in contexts]
        width = max(pages_per_seq)
        num_pages = sum(pages_per_seq) + 1
        self.q = torch.randn(
            tokens, GQA, HEAD_DIM, device=dev, generator=gen
        ).bfloat16()
        self.out = torch.empty(tokens, GQA, VALUE_DIM, device=dev, dtype=torch.bfloat16)
        cu = torch.tensor([0] + queries, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        self.cu = cu.to(dev)
        self.used = torch.tensor(contexts, dtype=torch.int32, device=dev)
        self.max_q, self.max_k = max(queries), max(contexts)
        self.layers = []
        for _ in range(layers):
            # Each sequence's pages scattered over the pool; page 0 unused.
            perm = 1 + torch.randperm(num_pages - 1, device=dev, generator=gen)
            table = torch.zeros(len(contexts), width, dtype=torch.int32, device=dev)
            start = 0
            for s, n in enumerate(pages_per_seq):
                table[s, :n] = perm[start : start + n]
                start += n
            k = torch.randn(num_pages, page, 1, HEAD_DIM, device=dev, generator=gen)
            v = torch.randn(num_pages, page, 1, VALUE_DIM, device=dev, generator=gen)
            caches = {}
            if "bf16" in kv_dtypes:
                caches["bf16"] = (k.bfloat16(), v.bfloat16(), None, None)
            if "fp8" in kv_dtypes:
                k_scale, v_scale = 0.25, 0.25
                # Exercise broadcast views of per-tensor FP8 descales, the shape
                # a serving adapter reaches the kernel with when it expands one
                # scale to [num_seqs, kv_heads].
                shape = (len(contexts), 1)
                caches["fp8"] = (
                    (k / k_scale).to(torch.float8_e4m3fn),
                    (v / v_scale).to(torch.float8_e4m3fn),
                    torch.full((1,), k_scale, device=dev).expand(shape),
                    torch.full((1,), v_scale, device=dev).expand(shape),
                )
            del k, v
            self.layers.append((table, caches))
        # One layer's K+V, which is the working set a single call reads from
        # (SWA reads less). Reported against the device's L2 so a reader can
        # judge the rotation rather than take it on faith.
        self.kv_bytes = {
            kv: sum(t.numel() * t.element_size() for t in caches[kv][:2])
            for kv in kv_dtypes
        }


def run(case, layer, kv, backend, window, sinks):
    from aiter.ops.unified_attention import unified_attention

    table, caches = case.layers[layer]
    k, v, k_descale, v_descale = caches[kv]
    unified_attention(
        case.q,
        k,
        v,
        case.out,
        case.cu,
        case.max_q,
        case.used,
        case.max_k,
        HEAD_DIM**-0.5,
        True,
        (window, 0) if window else (-1, -1),
        table,
        0,
        None,
        k_descale,
        v_descale,
        sinks=sinks,
        backend=backend,
    )


def time_us(case, kv, backend, window, sinks, replays, rounds=5):
    """Median per-call time of a graph of one call per layer, in us.

    Aiter's ``run_perftest`` times one call and drops abnormal samples. The
    first half would replace what this harness measures, since the point here
    is a chain of layers sharing a working set rather than a call in
    isolation, but the second half applies: a single scheduling hiccup inside
    one timed run moves a mean by more than the differences being looked for.
    The replays are split into rounds and the median round is reported.
    """
    stream = torch.cuda.Stream()
    # The inputs were built on the default stream.
    stream.wait_stream(torch.cuda.current_stream())
    calls = range(len(case.layers))
    with torch.cuda.stream(stream):
        # Uncaptured warmup: compiles and sizes FlyDSL's workspaces.
        for layer in calls:
            run(case, layer, kv, backend, window, sinks)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for layer in calls:
            run(case, layer, kv, backend, window, sinks)
    graph.replay()
    torch.cuda.synchronize()
    # Keep the replay budget the caller asked for; a prefill cell only gets a
    # few, so there it is one replay per round rather than fewer rounds.
    per_round = max(1, replays // rounds)
    samples = []
    for _ in range(max(1, replays // per_round)):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(per_round):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3 / (per_round * len(case.layers)))
    del graph
    return sorted(samples)[len(samples) // 2]


def working_set_sweep(shapes, args, kv_dtypes, backends, sinks, counts):
    """Time one shape at several ``--layers``, to show where rotation stops paying.

    Rotating KV caches is only worth what it buys. If a time keeps falling as
    caches are added and then flattens, the flat part is the regime where the
    reads are not being served by a cache that one buffer would have fit in;
    if it never moves, the rotation was not doing anything for that shape and
    the single-cache number was already representative.
    """
    out = []
    for suite, name, _weight, queries, contexts, b_full, b_swa in shapes:
        for layer_type in args.layer_types.split(","):
            window = WINDOW if layer_type == "swa" else 0
            layer_sinks = sinks if window else None
            print(f"\n{name}  {layer_type}  (us per call by KV caches in the graph)")
            series = {}
            for layers in counts:
                case = Case(queries, contexts, args.page, layers, kv_dtypes)
                replays = args.replays or (20 if suite == "decode" else 3)
                row = {}
                for backend in backends:
                    for kv in kv_dtypes:
                        try:
                            row[f"{backend}/{kv}"] = time_us(
                                case, kv, backend, window, layer_sinks, replays
                            )
                        except RuntimeError as error:
                            print(f"  {backend}/{kv} failed: {str(error)[:120]}")
                mib = {k: v / 2**20 for k, v in case.kv_bytes.items()}
                print(
                    f"  {layers} cache(s), "
                    + ", ".join(f"{k} {v:.0f} MiB each" for k, v in sorted(mib.items()))
                    + ": "
                    + "  ".join(f"{k} {v:9.1f}" for k, v in sorted(row.items()))
                )
                series[layers] = row
                del case
                torch.cuda.empty_cache()
            out.append(
                {
                    "suite": suite,
                    "shape": name,
                    "layer": layer_type,
                    "b200_us": b_swa if window else b_full,
                    "by_layers": series,
                }
            )
    return out


def provenance():
    """What a number has to be read against: device, versions, math mode.

    A time is only comparable to another one taken on the same device, clocks,
    build and compute mode, so the JSON carries all of them rather than leaving
    a later reader to reconstruct them from the run's surroundings.
    """
    import importlib.metadata as md
    import os
    import subprocess

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    def sha():
        try:
            return subprocess.run(
                ["git", "-C", os.path.dirname(__file__), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    p = torch.cuda.get_device_properties(0)
    return {
        "device": p.name,
        "arch": getattr(p, "gcnArchName", None),
        "num_cu": p.multi_processor_count,
        # Peak clocks, not what the run sustained; a thermally limited run and
        # a cold one report the same pair.
        "clock_khz": p.clock_rate,
        "memory_clock_khz": p.memory_clock_rate,
        "l2_bytes": p.L2_cache_size,
        "total_memory": p.total_memory,
        "visible_devices": os.environ.get("HIP_VISIBLE_DEVICES")
        or os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "aiter_sha": sha(),
        # The opt-in E4M3-MFMA compute mode changes which kernel runs for an
        # FP8 cache, so an fp8 time means different things with it on and off.
        "fp8_mfma": os.environ.get("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA"),
    }


def install_route_spy():
    """Names the FlyDSL route of the last call (None: none ran)."""
    from aiter.ops.flydsl import unified_attention_bf16 as fly

    state = {"route": None}
    for name, tag in (
        ("_unified_attention_varlen", "varlen"),
        ("_unified_attention_uniform", "uniform"),
        ("_unified_attention_window", "window"),
        ("_unified_attention_varlen_optimized", "optimized"),
    ):
        original = getattr(fly, name)

        def spy(*a, _original=original, _tag=tag, **kw):
            state["route"] = "uniform_varlen" if kw.get("uniform") else _tag
            return _original(*a, **kw)

        setattr(fly, name, spy)

    def take():
        route, state["route"] = state["route"], None
        return route

    return take


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--suite", default="decode,mixed", help="decode and/or mixed")
    p.add_argument("--layer-types", default="full,swa")
    p.add_argument("--kv", default="bf16,fp8")
    p.add_argument("--backends", default="flydsl,triton")
    p.add_argument("--page", type=int, default=128, choices=[64, 128])
    p.add_argument(
        "--layers", type=int, default=0, help="KV caches per graph (0: auto)"
    )
    p.add_argument("--replays", type=int, default=0, help="graph replays (0: auto)")
    p.add_argument(
        "--steps", default="", help="comma list of mixed steps (default all)"
    )
    p.add_argument("--shapes", default="", help="comma list of decode shapes")
    p.add_argument("--json", help="write the measurements here")
    p.add_argument(
        "--working-set-sweep",
        default="",
        nargs="?",
        const="1,2,3,4,6",
        help="instead of the suite, time the selected shapes at this comma list "
        "of --layers values (default 1,2,3,4,6)",
    )
    args = p.parse_args()

    take_route = install_route_spy()
    kv_dtypes = args.kv.split(",")
    backends = args.backends.split(",")
    layer_types = args.layer_types.split(",")
    sinks = torch.randn(GQA, device="cuda")
    shapes = []
    if "decode" in args.suite:
        for name, weight, bs, ctx, b_full, b_swa in DECODE:
            if args.shapes and name.split()[0] not in args.shapes.split(","):
                continue
            shapes.append(
                ("decode", name, weight, [MTP_QUERIES] * bs, [ctx] * bs, b_full, b_swa)
            )
    if "mixed" in args.suite:
        wanted = {int(s) for s in args.steps.split(",") if s}
        for step, chunks, dec, dctx, b_full, b_swa in MIXED:
            if wanted and step not in wanted:
                continue
            queries, contexts = batch_of(chunks, dec, dctx)
            label = " + ".join(f"{q / 1000:.1f}k@{c / 1000:.1f}k" for q, c in chunks)
            shapes.append(
                (
                    "mixed",
                    f"{step}: {label} + {dec} dec @ ~{dctx / 1000:.1f}k",
                    1,
                    queries,
                    contexts,
                    b_full,
                    b_swa,
                )
            )

    where = provenance()
    print(
        f"{where['device']} ({where['arch']}, {where['num_cu']} CU, "
        f"L2 {where['l2_bytes'] / 2**20:.0f} MiB), torch {where['torch']}, "
        f"hip {where['hip']}, flydsl {where['flydsl']}, "
        f"fp8_mfma={where['fp8_mfma']}"
    )

    if args.working_set_sweep:
        counts = [int(c) for c in args.working_set_sweep.split(",")]
        sweep = working_set_sweep(shapes, args, kv_dtypes, backends, sinks, counts)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(
                    {"args": vars(args), "where": where, "working_set": sweep},
                    f,
                    indent=1,
                )
        return

    records = []
    variants = [(b, kv) for b in backends for kv in kv_dtypes]
    header = "".join(f"{b[:3]}/{kv:>4} " for b, kv in variants)
    for suite, name, weight, queries, contexts, b_full, b_swa in shapes:
        decode = suite == "decode"
        layers = args.layers or (3 if decode else 2)
        replays = args.replays or (20 if decode else 3)
        case = Case(queries, contexts, args.page, layers, kv_dtypes)
        for layer_type in layer_types:
            window = WINDOW if layer_type == "swa" else 0
            layer_sinks = sinks if window else None
            result = {}
            routes = {}
            errors = {}
            for backend, kv in variants:
                try:
                    result[(backend, kv)] = time_us(
                        case, kv, backend, window, layer_sinks, replays
                    )
                except RuntimeError as error:
                    # Named, not a NaN: a NaN in ``us`` reaches the step totals
                    # and turns every aggregate it touches into a NaN, which
                    # reads as a broken benchmark rather than one failed cell.
                    print(f"  {backend}/{kv} failed: {str(error)[:120]}")
                    errors[(backend, kv)] = str(error)
                routes[(backend, kv)] = take_route() if backend == "flydsl" else "-"
            b200 = b_swa if window else b_full
            line = f"{name:<55} {layer_type:<4} " + "".join(
                f"{result[v]:9.1f} " if v in result else f"{'failed':>9} "
                for v in variants
            )
            fly8, fly16 = result.get(("flydsl", "fp8")), result.get(("flydsl", "bf16"))
            tri8 = result.get(("triton", "fp8"))
            if fly8 and fly16:
                line += f" fp8/bf16 {fly8 / fly16:4.2f}"
            if fly8 and tri8:
                line += f" fly/tri8 {fly8 / tri8:4.2f}"
            if fly8:
                line += f" fly8/B200 {fly8 / b200:4.2f} (B200 {b200})"
            line += "  routes " + ",".join(
                f"{kv}:{routes[('flydsl', kv)]}"
                for kv in kv_dtypes
                if "flydsl" in backends
            )
            if not records:
                print(f"{'shape':<55} {'type':<4} {header}")
            print(line, flush=True)
            records.append(
                {
                    "suite": suite,
                    "shape": name,
                    "weight": weight,
                    "layer": layer_type,
                    "b200_us": b200,
                    "us": {f"{b}/{kv}": t for (b, kv), t in result.items()},
                    "routes": {f"{b}/{kv}": r for (b, kv), r in routes.items()},
                    "errors": {f"{b}/{kv}": e for (b, kv), e in errors.items()},
                    "kv_bytes": case.kv_bytes,
                    "layers": layers,
                }
            )
        del case
        torch.cuda.empty_cache()

    summarize(records, variants)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(
                {"args": vars(args), "where": where, "records": records}, f, indent=1
            )


def layer_total(sel, key, count):
    """``count`` layers of the step-weighted mean time of ``key`` over ``sel``.

    ``None`` if any row is missing ``key``: a total over the cells that
    happened to run is not the total it is printed under, and silently
    averaging the survivors would hide that a variant failed.
    """
    if key != "b200" and any(key not in r["us"] for r in sel):
        return None
    vals = [r["b200_us"] if key == "b200" else r["us"][key] for r in sel]
    weights = [r["weight"] for r in sel]
    return count * sum(w * x for w, x in zip(weights, vals)) / sum(weights)


def summarize(records, variants):
    """Per-step totals as in the trace: 10 full + 60 SWA layers, step-weighted."""
    for suite in ("decode", "mixed"):
        rows = [r for r in records if r["suite"] == suite]
        if not rows:
            continue
        print(f"\n{suite}: per step (10 full + 60 SWA layers, step-weighted), us")
        keys = [f"{b}/{kv}" for b, kv in variants] + ["b200"]
        for layer, count in (("full", 10), ("swa", 60)):
            sel = [r for r in rows if r["layer"] == layer]
            if sel:
                totals = {k: layer_total(sel, k, count) for k in keys}
                print(
                    f"  {layer} x{count:<3} "
                    + "  ".join(
                        f"{k} {t:9.1f}" if t is not None else f"{k} {'incomplete':>9}"
                        for k, t in totals.items()
                    )
                )


if __name__ == "__main__":
    main()
