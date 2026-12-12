# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Speed of the FlyDSL FP8 blockscale GEMM across aiter revisions (gfx950).

Each arm is a git revision of this repository (``.`` for the working tree),
optionally with files replaced. The blockscale modules of every arm are loaded
side by side in one process and called through ``run_gemm_a8w8_blockscale``, the
entry the tuned dispatch uses, so arms run interleaved on the same GPU: every
round times each arm once, in a new random order. An arm that is a copy of the
reference (an A/A arm) gives the noise band.

Modes (each launch in a CUDA graph, replayed back to back):
  warm    the same A, B and C every launch; operands stay in cache.
  insitu  before every GEMM a copy rewrites A, as the quantization kernel does in
          a model, and B rotates over enough copies (512 MiB in all) that the
          weights never stay cached. GEMM time = (graph time - time of the same
          graph without the GEMMs) / launches.

Shape sets: pr63 (63 shapes: MiMo QKV prefill plus small square, small and
large rectangular shapes), mimo_prefill, mimo_4k (MiMo's other two FP8 GEMMs at
M = 4074 and 4096), decode (MiMo's three N x K at small M), mimo (the last
three together). Every arm's output is checked against an fp32 reference and
against the reference arm.

Run (one process per GPU, each on a GPU of its own):
    python op_tests/op_benchmarks/flydsl/bench_flydsl_gemm_a8w8_blockscale.py \\
        --arm ref=HEAD --arm aa=HEAD --arm new=. --sets pr63,mimo -o run1.csv
    python op_tests/op_benchmarks/flydsl/bench_flydsl_gemm_a8w8_blockscale.py \\
        --report run1.csv run2.csv --ref ref --aa aa
An override replaces files of an arm's tree:
    --arm other=HEAD+aiter/ops/flydsl/kernels/blockscale_8wave/tile.py=/path/k.py
"""

import argparse
import csv
import importlib
import importlib.abc
import importlib.util
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile

import torch

# The AOT cache names its entries by the working tree's sources, not by the
# arm's, so an arm of another revision would load or store under the wrong
# name: every arm compiles through the JIT.
os.environ["AITER_FLYDSL_AOT_CACHE"] = "0"

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
# Modules each arm brings itself; the rest of aiter is shared by all arms.
# kernels.gemm_a8w8_blockscale_8wave is the kernel module of revisions before
# kernels/blockscale_8wave, so older arms can still be timed.
SWAPPED = (
    "aiter.ops.flydsl.gemm_a8w8_blockscale",
    "aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common",
    "aiter.ops.flydsl.kernels.gemm_a8w8_blockscale_8wave",
    "aiter.ops.flydsl.kernels.blockscale_8wave",
    "aiter.ops.flydsl.kernels.tensor_shim",
    "aiter.ops.flydsl.kernels.kernels_common",
)
ADAPTER, COMMON = SWAPPED[0], SWAPPED[1]

_SQ, _SR, _LR = "Small square", "Small rectangular", "Large rectangular"
PR63 = [
    ("MiMo QKV", 20464, 3392, 6144, ("ps", "plain")),
    ("MiMo QKV", 22928, 3392, 6144, ("ps",)),
    ("MiMo QKV", 26984, 3392, 6144, ("ps",)),
    ("MiMo QKV", 31944, 3392, 6144, ("ps",)),
    ("MiMo QKV", 32768, 3392, 6144, ("ps", "plain")),
    (_SQ, 256, 256, 256, ("plain", "ps")),
    (_SQ, 512, 512, 512, ("plain", "ps")),
    (_SQ, 1024, 1024, 1024, ("plain", "ps")),
    (_SQ, 2048, 2048, 2048, ("plain", "ps")),
    ("Large square", 4096, 4096, 4096, ("plain", "ps")),
    ("Large square", 8192, 8192, 8192, ("plain", "ps")),
    ("Large square", 16384, 16384, 16384, ("plain", "ps")),
    (_SR, 512, 2048, 1024, ("plain", "ps")),
    (_SR, 2048, 512, 1024, ("plain", "ps")),
    (_SR, 1024, 1536, 2048, ("plain", "ps")),
    (_SR, 768, 3072, 512, ("plain", "ps")),
    (_LR, 8192, 4096, 4096, ("plain", "ps")),
    (_LR, 4096, 16384, 4096, ("plain", "ps")),
    (_LR, 16384, 4096, 8192, ("plain", "ps")),
    (_LR, 16384, 7168, 2048, ("plain", "ps")),
    (_LR, 8192, 2048, 16384, ("plain", "ps")),
    ("Short K (K=256)", 32768, 7168, 256, ("plain", "ps")),
    ("Short K (K=256)", 16384, 1024, 256, ("plain", "ps")),
    ("Short K (K=256)", 4096, 4096, 256, ("plain", "ps")),
    ("Tall and skinny", 65536, 256, 2048, ("plain", "ps")),
    ("Tall and skinny", 32768, 512, 4096, ("plain", "ps")),
    ("Tall and skinny", 131072, 128, 1024, ("plain", "ps")),
    ("Tall and skinny", 65536, 1024, 7168, ("plain", "ps")),
    ("Short and wide", 1, 7168, 7168, ("plain", "ps")),
    ("Short and wide", 16, 4096, 4096, ("plain", "ps")),
    ("Short and wide", 64, 8192, 8192, ("plain", "ps")),
    ("Short and wide", 256, 16384, 4096, ("plain", "ps")),
    ("Short and wide", 128, 28672, 4096, ("plain", "ps")),
]
_BOTH = ("ps", "plain")
_MIMO_NK = ((3392, 6144), (32768, 6144), (6144, 16384))
SETS = {
    "pr63": PR63,
    "mimo_prefill": [
        ("MiMo QKV prefill", m, 3392, 6144, _BOTH)
        for m in (19104, 20464, 22928, 26984, 31896, 31944, 32536, 32768)
    ],
    "mimo_4k": [
        (f"MiMo {n}x{k}", m, n, k, _BOTH) for n, k in _MIMO_NK[1:] for m in (4074, 4096)
    ],
    "decode": [
        (f"MiMo decode {n}x{k}", m, n, k, _BOTH)
        for n, k in _MIMO_NK
        for m in (1, 2, 4, 8, 16, 32, 64, 128, 256)
    ],
    # The 12 shapes of the CKTile tuning of aiter PR 7932, whose times that PR
    # reports stand in for a CKTile arm this tree cannot build (no 3rdparty).
    "pr7932": [
        (f"MiMo V2.6 {n}x{k}", m, n, k, _BOTH)
        for n, k, ms in (
            (3392, 6144, (11784, 17976, 24600, 32768)),
            (32768, 6144, (1473, 2247, 3075, 4096)),
            (6144, 16384, (1473, 2247, 3075, 4096)),
        )
        for m in ms
    ],
}
SETS["mimo"] = SETS["mimo_prefill"] + SETS["mimo_4k"] + SETS["decode"]


def _swapped(name):
    return any(name == p or name.startswith(p + ".") for p in SWAPPED)


class _ArmFinder(importlib.abc.MetaPathFinder):
    """Resolves the swapped modules from the active arm's tree."""

    root = None

    def find_spec(self, name, path=None, target=None):
        if self.root is None or not _swapped(name):
            return None
        base = os.path.join(self.root, *name.split("."))
        if os.path.isfile(os.path.join(base, "__init__.py")):
            return importlib.util.spec_from_file_location(
                name,
                os.path.join(base, "__init__.py"),
                submodule_search_locations=[base],
            )
        if os.path.isfile(base + ".py"):
            return importlib.util.spec_from_file_location(name, base + ".py")
        return None


_FINDER = _ArmFinder()
sys.meta_path.insert(0, _FINDER)


class Arm:
    def __init__(self, spec, workdir):
        spec, _, out_dtype = spec.partition("@")
        self.out_dtype = getattr(torch, out_dtype or "bfloat16")
        self.name, _, rest = spec.partition("=")
        rev, *overrides = rest.split("+")
        self.label = rest
        if rev == "." and not overrides:
            self.root = REPO
        else:
            self.root = os.path.join(workdir, self.name)
            os.makedirs(self.root)
            if rev == ".":
                shutil.copytree(
                    os.path.join(REPO, "aiter", "ops", "flydsl"),
                    os.path.join(self.root, "aiter", "ops", "flydsl"),
                )
            else:
                archive = subprocess.run(
                    ["git", "-C", REPO, "archive", rev, "aiter/ops/flydsl"],
                    check=True,
                    capture_output=True,
                ).stdout
                subprocess.run(
                    ["tar", "-x", "-C", self.root], input=archive, check=True
                )
            for item in overrides:
                rel, _, src = item.partition("=")
                shutil.copyfile(src, os.path.join(self.root, rel))
        self.modules = {}

    def activate(self):
        # Importing aiter.ops.flydsl puts its own finder
        # (source_snapshot._Recorder) ahead of every other, which would load
        # the working tree's modules: import it first, then go ahead of it.
        importlib.import_module("aiter.ops.flydsl")
        for name in [n for n in sys.modules if _swapped(n)]:
            del sys.modules[name]
        if sys.meta_path[0] is not _FINDER:
            sys.meta_path.remove(_FINDER)
            sys.meta_path.insert(0, _FINDER)
        _FINDER.root = self.root
        importlib.invalidate_caches()
        if self.modules:
            sys.modules.update(self.modules)
            for name, mod in self.modules.items():
                parent, _, child = name.rpartition(".")
                setattr(sys.modules[parent], child, mod)
        else:
            # Each arm's adapter creates the AOT cache of the same name, which
            # aot_cache refuses from a second file.
            aot_cache = sys.modules.get("aiter.ops.flydsl.aot_cache")
            getattr(aot_cache, "_NAMES", {}).pop("gemm_a8w8_blockscale", None)
        adapter = importlib.import_module(ADAPTER)
        common = importlib.import_module(COMMON)
        return adapter.run_gemm_a8w8_blockscale, common.kernelInstance

    def keep(self):
        # Lazy imports inside the adapter land here after its first call.
        self.modules = {n: m for n, m in sys.modules.items() if _swapped(n)}


def make_inputs(M, N, K, ps):
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight

    KB = K // 128
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(M, K, device="cuda", generator=g) / 4).to(dtypes.fp8)
    w = (torch.randn(N, K, device="cuda", generator=g) / 4).to(dtypes.fp8)
    x_scale = torch.rand(M, KB, device="cuda", generator=g) / 64 + 1e-3
    w_scale = torch.rand((N + 127) // 128, KB, device="cuda", generator=g) / 64 + 1e-3
    xd = (x.float().view(M, KB, 128) * x_scale.unsqueeze(-1)).view(M, K)
    wd = w.float() * w_scale.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)
    ref = xd @ wd.t()
    del xd, wd
    if ps:
        # Preshuffled B takes x_scale as (M, K/128) bytes of a [K/128, M] tensor.
        return (
            x,
            shuffle_weight(w, layout=(16, 16)),
            x_scale.t().contiguous().view(M, KB),
            w_scale,
            ref,
        )
    return x, w, x_scale, w_scale, ref


def launches_for(M, N, K):
    # About 2 ms of GEMM work per replay, between 5 and 200 launches.
    est_us = max(2 * M * N * K / 2.5e15 * 1e6, 8.0)
    return int(min(200, max(5, 2000 / est_us)))


def capture(body):
    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    return graph


def replay_us(graph):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000


def bench_case(arms, case, modes, rounds, rng, launches=0):
    family, M, N, K, layout = case
    ps = layout == "ps"
    x, wq, xs, w_scale, ref = make_inputs(M, N, K, ps)
    n_launch = launches or launches_for(M, N, K)
    b_bytes = wq.numel()
    n_b = max(2, min(32, math.ceil((512 << 20) / b_bytes)))
    b_copies = (
        [wq] + [wq.clone() for _ in range(n_b - 1)] if "insitu" in modes else [wq]
    )
    x_src = x.clone() if "insitu" in modes else None
    graphs, outs = {}, {}
    for arm in arms:
        run, kernel_instance = arm.activate()
        name = kernel_instance(ps).name
        out = torch.empty(M, N, dtype=arm.out_dtype, device="cuda")
        outs[arm.name] = out
        graphs[arm.name] = {}
        if "warm" in modes:

            def warm(run=run, out=out, name=name):
                for _ in range(n_launch):
                    run(x, wq, xs, w_scale, out, name, ps)

            graphs[arm.name]["warm"] = capture(warm)
        if "insitu" in modes:

            def insitu(run=run, out=out, name=name):
                for i in range(n_launch):
                    x.copy_(x_src)
                    run(x, b_copies[i % n_b], xs, w_scale, out, name, ps)

            graphs[arm.name]["insitu"] = capture(insitu)
        arm.keep()
    if "insitu" in modes:

        def producer():
            for _ in range(n_launch):
                x.copy_(x_src)

        graphs["_producer"] = {"insitu": capture(producer)}

    scale = ref.abs().max().item() or 1.0
    first = None
    check = {}
    for arm in arms:
        outs[arm.name].fill_(float("nan"))
        g = graphs[arm.name].get("warm") or graphs[arm.name]["insitu"]
        g.replay()
        torch.cuda.synchronize()
        o = outs[arm.name]
        rel = (o.float() - ref).abs().max().item() / scale
        same = True if first is None else torch.equal(o, first)
        first = o if first is None else first
        check[arm.name] = (rel, same)
    del ref

    rows = []
    for mode in modes:
        names = [a.name for a in arms] + (["_producer"] if mode == "insitu" else [])
        for name in names:
            for _ in range(2):
                graphs[name][mode].replay()
        torch.cuda.synchronize()
        samples = {n: [] for n in names}
        for _ in range(rounds):
            order = names[:]
            rng.shuffle(order)
            for name in order:
                samples[name].append(replay_us(graphs[name][mode]))
        base = samples["_producer"] if mode == "insitu" else [0.0] * rounds
        for arm in arms:
            # Rounds pair each arm with the producer graph timed in the same round.
            per = sorted((t - b) / n_launch for t, b in zip(samples[arm.name], base))
            med = statistics.median(per)
            rel, same = check[arm.name]
            rows.append(
                {
                    "family": family,
                    "M": M,
                    "N": N,
                    "K": K,
                    "layout": layout,
                    "mode": mode,
                    "arm": arm.name,
                    "us": f"{med:.3f}",
                    "us_min": f"{per[0]:.3f}",
                    "us_max": f"{per[-1]:.3f}",
                    "tflops": f"{2 * M * N * K / med / 1e6:.0f}",
                    "relerr": f"{rel:.3e}",
                    "same_as_first_arm": int(same),
                    "launches": n_launch,
                }
            )
    graphs.clear()
    outs.clear()
    b_copies.clear()
    torch.cuda.empty_cache()
    return rows


def run_bench(args):
    sys.path.insert(0, REPO)
    cases = []
    for s in args.sets.split(","):
        for family, M, N, K, layouts in SETS[s]:
            cases += [(family, M, N, K, lay) for lay in layouts if lay in args.layouts]
    if args.filter:
        cases = [c for c in cases if args.filter in c[0]]
    modes = args.modes.split(",")
    rng = random.Random(args.seed)
    fields = "family M N K layout mode arm us us_min us_max tflops relerr same_as_first_arm launches"
    fields = fields.split()
    with tempfile.TemporaryDirectory() as workdir:
        arms = [Arm(spec, workdir) for spec in args.arm]
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for case in cases:
                try:
                    rows = bench_case(
                        arms, case, modes, args.rounds, rng, args.launches
                    )
                except (RuntimeError, ValueError, AssertionError) as exc:
                    print(
                        f"{case}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    torch.cuda.empty_cache()
                    continue
                writer.writerows(rows)
                f.flush()
                print(
                    " ".join(f"{r['mode']}:{r['arm']}={r['us']}" for r in rows),
                    case,
                    flush=True,
                )


def _geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def report(args):
    runs = []
    for path in args.report:
        t = {}
        with open(path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            key = (
                r["family"],
                int(r["M"]),
                int(r["N"]),
                int(r["K"]),
                r["layout"],
                r["mode"],
            )
            t.setdefault(key, {})[r["arm"]] = r
        runs.append(t)
    keys = [k for k in runs[0] if all(k in t for t in runs)]
    arms = [a for a in runs[0][keys[0]] if a not in (args.ref, args.aa)]
    print(f"Runs: {', '.join(args.report)}. Speed-up = {args.ref} time / arm time.\n")
    for mode in sorted({k[5] for k in keys}):
        mk = [k for k in keys if k[5] == mode]
        band = []
        if args.aa:
            for t in runs:
                aa = [
                    float(t[k][args.ref]["us"]) / float(t[k][args.aa]["us"]) for k in mk
                ]
                band.append(max(abs(math.log(r)) for r in aa))
        for arm in arms:
            ratio = {
                k: [float(t[k][args.ref]["us"]) / float(t[k][arm]["us"]) for t in runs]
                for k in mk
            }
            print(f"## {arm} vs {args.ref}, {mode}\n")
            if band:
                print(
                    "A/A band per run: "
                    + ", ".join(f"±{math.expm1(b) * 100:.2f}%" for b in band)
                    + "\n"
                )
            print(
                "| Shape family | Shapes | Speedup (geomean) | Range |\n|---|---|---|---|"
            )
            fams = {}
            for k in mk:
                fams.setdefault(k[0], []).append(_geomean(ratio[k]))
            for fam, v in list(fams.items()) + [
                ("All", [x for fv in fams.values() for x in fv])
            ]:
                print(
                    f"| {fam} | {len(v)} | {_geomean(v):.3f}x | {min(v):.3f}x to {max(v):.3f}x |"
                )
            slower = [
                k
                for k in mk
                if band and all(r < math.exp(-b) for r, b in zip(ratio[k], band))
            ]
            bad = [
                k
                for k in mk
                for t in runs
                if int(t[k][arm]["same_as_first_arm"]) == 0
                and float(t[k][arm]["relerr"]) > 1.01 * float(t[k][args.ref]["relerr"])
            ]
            print(
                "\nSlower than the A/A band in every run: "
                + (", ".join(f"{k[1]}x{k[2]}x{k[3]} {k[4]}" for k in slower) or "none")
            )
            print(
                "Larger error than the reference: "
                + (
                    ", ".join(sorted({f"{k[1]}x{k[2]}x{k[3]} {k[4]}" for k in bad}))
                    or "none"
                )
            )
            print(
                f"\n| Family | M | N | K | B | {args.ref} (us) | {arm} (us) | {arm} TFLOPS | Speedup per run |"
            )
            print("|---|---|---|---|---|---|---|---|---|")
            for k in mk:
                tr = statistics.mean(float(t[k][args.ref]["us"]) for t in runs)
                ta = statistics.mean(float(t[k][arm]["us"]) for t in runs)
                sp = " / ".join(f"{r:.3f}" for r in ratio[k])
                tf = 2 * k[1] * k[2] * k[3] / ta / 1e6
                print(
                    f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {tr:.2f} | {ta:.2f} | {tf:.0f} | {sp} |"
                )
            print()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--arm",
        action="append",
        default=[],
        help="NAME=REV[+RELPATH=FILE...][@OUT_DTYPE], e.g. fp16=.@float16",
    )
    p.add_argument(
        "--sets", default="pr63,mimo", help=f"comma list of {', '.join(SETS)}"
    )
    p.add_argument("--layouts", default="ps,plain")
    p.add_argument("--modes", default="warm,insitu")
    p.add_argument("--filter", default="", help="substring of the family name")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--launches",
        type=int,
        default=0,
        help="launches per graph (default: about 2 ms of work, 5 to 200)",
    )
    p.add_argument("-o", "--output", default="bench_flydsl_gemm_a8w8_blockscale.csv")
    p.add_argument("--report", nargs="+", help="print tables from CSVs of earlier runs")
    p.add_argument("--ref", default="ref", help="reference arm of the report")
    p.add_argument("--aa", default="aa", help="A/A arm of the report ('' for none)")
    args = p.parse_args()
    if args.report:
        report(args)
    elif not args.arm:
        p.error("give at least one --arm")
    else:
        run_bench(args)


if __name__ == "__main__":
    main()
