# SPDX-License-Identifier: MIT
"""Single-GPU rocprofv3 driver for bench_kimi_iod.py --bw."""

import argparse
import csv
from collections import defaultdict
from functools import partial
import importlib.util
import inspect
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

COUNTERS = [
    f"TCC_EA0_{op}_DRAM_32B_sum" for op in ("RDREQ", "WRREQ_WRITE", "WRREQ_ATOMIC")
]


def measure(fn, layout, tokens, rounds):
    """Replay the actual tuned stage calls, with live inputs from a fused warmup."""
    import torch

    calls = {}

    def record(frame, event, arg):
        if event != "call":
            return
        name = frame.f_code.co_name
        if name not in ("flydsl_moe_stage1", "flydsl_mxfp4_gemm1", "mxfp4_moe_gemm2"):
            return
        target = frame.f_globals[name]
        stage = 2 if name == "mxfp4_moe_gemm2" else 1
        kwargs = {k: frame.f_locals[k] for k in inspect.signature(target).parameters}
        calls[stage] = partial(target, **kwargs)

    # Observe one eager call only. Never include sorting, output clears,
    # profile hooks or reductions in the labelled GPU dispatches.
    previous = sys.getprofile()
    sys.setprofile(record)
    try:
        fn()
    finally:
        sys.setprofile(previous)
    if set(calls) != {1, 2}:
        raise RuntimeError(f"expected two FlyDSL stages; got {list(calls)}")
    for stage in (1, 2):
        kernel = calls[stage]
        for i in range(rounds + 3):
            if stage == 2:
                kernel.keywords["out"].zero_()
            if i < 3:
                kernel()
                continue
            with torch.cuda.nvtx.range(f"BW_{tokens}_{layout}_{stage}"):
                kernel()
    torch.cuda.synchronize()


def summarize(path, args):
    # rocprofv3 emits a separate row per counter per dispatch, timestamps in ns.
    values = defaultdict(dict)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            name = row["Kernel_Name"]
            if not name.startswith("BW_"):
                continue
            ns = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            key = (name, row["Dispatch_Id"], ns)
            values[key][row["Counter_Name"]] = float(row["Counter_Value"])
    samples = defaultdict(list)
    for (label, _, ns), counts in values.items():
        if ns <= 0 or set(counts) != set(COUNTERS) or not counts[COUNTERS[0]] > 0:
            raise RuntimeError(f"invalid counters: {label} {ns} ns {counts}")
        samples[label].append((ns / 1000, 32 * sum(counts.values()) / ns / 1000))

    failures = []
    for m in args.tokens:
        for stage in (1, 2):
            for layout in ("stock", "iod"):
                label = f"BW_{m}_{layout}_{stage}"
                data = samples[label]
                if len(data) != args.rounds:
                    raise RuntimeError(
                        f"{label}: expected {args.rounds} dispatches, got {len(data)}"
                    )
                us, bw = map(median, zip(*data))
                print(
                    f"inter={args.inter} tokens={m} hot GEMM{stage} {layout:5} "
                    f"{us:.3f} us  DRAM requests {bw:.4f} TB/s (n={len(data)})"
                )
                if layout == "iod" and bw < args.min_tbps:
                    failures.append(label)
    if failures:
        raise SystemExit(f"Below {args.min_tbps} TB/s: {', '.join(failures)}")


def profile():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bw", action="store_true")
    parser.add_argument("--inter", type=int, choices=(384, 3072), default=384)
    parser.add_argument("--tokens", type=int, nargs="+", default=[128])
    parser.add_argument("--seed", type=int, default=2399)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--min-tbps", type=float, default=0)
    args = parser.parse_args()
    if (
        args.rounds < 1
        or min(args.tokens) < 1
        or len(set(args.tokens)) != len(args.tokens)
    ):
        parser.error("use positive rounds and distinct positive token counts")
    exe = shutil.which("rocprofv3")
    if not exe:
        parser.error("rocprofv3 required for BW; use --fused for timing only")
    cmd = [exe]
    # Prefer a matching profiler SDK for TheRock wheels instead of loading
    # both system and wheel copies of the ROCm runtime.
    core = importlib.util.find_spec("_rocm_sdk_core")
    if core and core.origin:
        root = Path(core.origin).parent
        if (root / "lib/librocprofiler-sdk.so.1").exists():
            cmd.extend(["--rocm-root", str(root), "--sdk-soversion=1"])
    script = Path(__file__).resolve().with_name("bench_kimi_iod.py")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(script.parents[2]), env.get("PYTHONPATH")))
    )
    with TemporaryDirectory(prefix="kimi-iod-") as out:
        cmd.extend(
            [
                "--pmc",
                *COUNTERS,
                "--kernel-rename",
                "-f",
                "csv",
                "-d",
                out,
                "--",
                sys.executable,
                str(script),
                "--profile-stages",
                "--fused",
                "--inter",
                str(args.inter),
                "--rounds",
                str(args.rounds),
                "--seed",
                str(args.seed),
                "--tokens",
                *map(str, args.tokens),
            ]
        )
        subprocess.run(cmd, check=True, env=env)
        files = list(Path(out).rglob("*counter_collection.csv"))
        if len(files) != 1:
            raise RuntimeError(f"expected one rocprofv3 counter file, got {len(files)}")
        summarize(files[0], args)
