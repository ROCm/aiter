#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Does the runtime's warm-up of a tuned MoE shape leave nothing to JIT?

Unless ``AITER_FLYDSL_AOT_WARM_UP=0``, the first tuned fused-MoE lookup of a
shape runs the MoE replay of that shape on the device
(``aiter/ops/flydsl/moe_warm_up.py``). This script checks, without a GPU of
the arch, that such a warm-up builds every AOT entry the runtime then asks
for:

1. **Select.** For every shape of the table for the device (``--arch``,
   ``--cu-num``), with the cells formatted as the lookups' hook passes them
   (the runtime's values, as the replay compares them), the jobs ``--only`` selects must add
   up to the device's job list: a cell that compared unequal would lose rows.
2. **Warm up** each checked shape, for each activation it has rows of (a
   lookup names its caller's), into an empty cache directory with the
   replay process the runtime starts (``aot_warm_up._replay``).
   ``--other-activation`` also warms it up for an activation it has no row
   of, which the runtime serves with the rows of another, and
   ``--other-layout`` for a caller of a gate mode none of its rows is
   replayed with (gate/up-interleaved weights, or separated ones), and
   ``--pads`` for one that passes pads, with the cells its lookup names
   (``moe.replay_cells``).
3. **Probe** the shape as a caller does, not as the replay does: the
   runtime's ``_fused_moe_impl`` on FakeTensors with the activation dtype
   left to the runtime, for each weight layout the shape's rows are tuned
   for (activation dtype and gate/up layout) or the one warmed up for, with
   each bias the activation's caller passes, at every tuned token count and
   at counts between and beyond them, with and without
   ``num_local_tokens``. The AOT entries each call requests are named, not
   built (``aot_cache.requested_entries``). A call is

   * ``hit``: every entry it requests is on disk: a launch loads it;
   * ``miss``: an entry it requests is not on disk, or it compiled a kernel
     that goes through no AOT cache: a launch would build it;
   * ``traced``: it launched a kernel that goes through no AOT cache, which
     the replay left in FlyDSL's own cache: every process traces it, and
     compiles nothing (a kernel still to be converted to the AOT cache);
   * ``unreached``: it requests no entry (another backend serves it);
   * ``refused``: the runtime does not take the call (``NotImplementedError``,
     or a ``ValueError`` for choices it does not take together: a weight
     layout probed here that the activation has no kernel for);
   * ``error``: anything else.

Exit status 1 if a selection loses a row, a replay fails, or a call is a
miss or an error. That a serving process finds the entries on a device is
what a run on the device shows (the entries' keys are the same there).

Usage (from the repo root; the GPUs are hidden from the replays)::

    python op_tests/flydsl_moe_warm_up_coverage.py --arch gfx950 --cu-num 256
    python op_tests/flydsl_moe_warm_up_coverage.py --arch gfx942 --cu-num 80 \\
        --shapes 4 --report out.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_MODULE = "aiter.aot.flydsl.moe"
_VERDICTS = ("hit", "miss", "traced", "unreached", "refused", "error")


def _hook_cells(job: dict) -> dict:
    """The shape of ``job`` as ``get_2stage_cfgs`` hands it to the hook, in
    the form the hook passes on (``moe_warm_up.warm_up_tuned_shape``)."""
    import torch

    from aiter import QuantType
    from aiter.aot.flydsl import moe

    cells = {
        "model_dim": int(job["model_dim"]),
        "inter_dim": int(job["inter_dim"]),
        "expert": int(job["expert"]),
        "topk": int(job["topk"]),
        "dtype": getattr(torch, moe._name(job["dtype"])),
        "q_dtype_w": getattr(torch, moe._name(job["q_dtype_w"])),
        "q_type": getattr(QuantType, moe._name(job["q_type"])),
        "use_g1u1": moe._flag(job["use_g1u1"]),
        "doweight_stage1": moe._flag(job["doweight_stage1"]),
    }
    return {name: moe._SHAPE_CELLS[name](value) for name, value in cells.items()}


def _shapes(csv_path: str, arch: str, cu: int):
    """The device's jobs, and its two-stage shapes as ``--only`` items."""
    from aiter.aot.flydsl import moe

    jobs = moe.parse_csv(csv_path, edges=False)
    mine = moe.arch_jobs(jobs, arch, cu)
    shapes: dict[tuple, list] = collections.OrderedDict()
    for job in mine:
        if moe._is_grouped(job) or moe._int(job["shared_expert_id"], -1) >= 0:
            continue
        only = tuple(sorted(f"{k}={v}" for k, v in _hook_cells(job).items()))
        activations = shapes.setdefault(only, [])
        if moe._name(job["act_type"]) not in activations:
            activations.append(moe._name(job["act_type"]))
    return jobs, mine, shapes


def _select(csv_path: str, arch: str, cu: int) -> dict:
    """Step 1: the jobs each shape's ``--only`` selects, against the device's."""
    from aiter.aot.flydsl import moe
    from aiter.aot.flydsl.common import job_identity

    jobs, mine, shapes = _shapes(csv_path, arch, cu)
    whole = collections.Counter(
        job_identity(job)
        for job in mine
        if not moe._is_grouped(job) and moe._int(job["shared_expert_id"], -1) < 0
    )
    selected: collections.Counter = collections.Counter()
    for only in shapes:
        cells = moe.shape_cells(list(only))
        selected.update(job_identity(j) for j in moe.arch_jobs(jobs, arch, cu, cells))
    return {
        "jobs": sum(whole.values()),
        "shapes": len(shapes),
        "lost": sum((whole - selected).values()),
        "twice": sum((selected - whole).values()),
    }


def _pick(shapes: list, count: int) -> list:
    """``count`` shapes, one of every weight dtype and quant type first."""
    families: dict[tuple, list] = collections.OrderedDict()
    for only in shapes:
        cells = dict(item.split("=", 1) for item in only)
        families.setdefault((cells["q_dtype_w"], cells["q_type"]), []).append(only)
    picked: list = []
    while len(picked) < min(count, len(shapes)):
        for members in families.values():
            if members and len(picked) < count:
                picked.append(members.pop(len(members) // 2))
    return picked


def _other_layout(csv_path: str, arch: str, cu: int, only, activation: str):
    """A gate mode none of the shape's rows is replayed with, and the
    ``--only`` items the lookup of a caller of it names; None if the rows
    have both."""
    from aiter.aot.flydsl import moe

    cells = moe.shape_cells([*only, f"act_type={activation}"])
    rows = moe.arch_jobs(moe.parse_csv(csv_path, edges=False), arch, cu, cells)
    tuned = {job["gate_mode"] for job in moe._activation_callers(rows, activation)}
    for gate_mode in ("interleave", "separated"):
        if gate_mode not in tuned:
            named = moe.replay_cells(rows, {**cells, "gate_mode": gate_mode})
            del named["act_type"]
            return gate_mode, tuple(f"{key}={value}" for key, value in named.items())
    return None


def _check_shape(
    csv_path, arch, cu, only, activation, gate_mode, directory: Path, workers: int
) -> dict:
    """Steps 2 and 3 for one shape and caller (its activation; the cells
    ``only`` ends with, if its lookup names any; ``gate_mode`` for a caller
    of another weight layout than the rows'), in a cache directory of their
    own."""
    from aiter.aot.flydsl.common import replay_env
    from aiter.ops.flydsl import aot_warm_up

    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "aot"
    # The replay as the runtime starts it, in a process that owns the cache.
    warm = (
        "import json, os, sys, time\n"
        f"os.environ['AITER_FLYDSL_AOT_CACHE_DIR'] = {str(cache)!r}\n"
        # FlyDSL's own cache too: a kernel outside the AOT cache is left there.
        f"os.environ['FLYDSL_RUNTIME_CACHE_DIR'] = {str(directory / 'flydsl')!r}\n"
        "from pathlib import Path\n"
        "from aiter.ops.flydsl import aot_warm_up\n"
        f"stamp = Path({str(cache / 'coverage.done')!r})\n"
        "stamp.parent.mkdir(parents=True, exist_ok=True)\n"
        "started = time.time()\n"
        f"outcome = aot_warm_up._replay({_MODULE!r}, ({csv_path!r},), {arch!r}, "
        f"{cu}, stamp, {(*only, 'act_type=' + activation)!r}, {workers})\n"
        "print(json.dumps({'outcome': outcome, "
        "'seconds': round(time.time() - started, 1)}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", warm], capture_output=True, text=True, check=False
    )
    try:
        result = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        result = {"outcome": f"no result: {done.stderr[-300:]}", "seconds": 0}
    result.update(only=list(only), activation=activation, gate_mode=gate_mode)
    if result["outcome"] != aot_warm_up.WARMED_UP:
        return result
    env = replay_env(arch, 1)
    env.update(
        {
            "FLYDSL_RUNTIME_CACHE_DIR": str(directory / "flydsl"),
            "AITER_FLYDSL_AOT_CACHE_DIR": str(cache),
            aot_warm_up.ENV: "0",
            "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        }
    )
    out = directory / "probe.json"
    command = [sys.executable, __file__, "--probe", str(out)]
    command += ["--arch", arch, "--cu-num", str(cu), "--csv", csv_path]
    command += ["--activation", activation, "--only", *only]
    if gate_mode:
        command += ["--gate-mode", gate_mode]
    with open(directory / "probe.log", "w") as log:
        subprocess.run(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    try:
        result.update(json.loads(out.read_text()))
    except (OSError, ValueError):
        result["outcome"] = f"the probe left no result, see {directory}/probe.log"
    return result


def _probe(
    csv_path, arch: str, cu: int, only: list, activation: str, other_gate, out
) -> None:
    """Step 3, in a replay process of ``arch`` whose cache a warm-up filled."""
    from flydsl.compiler import jit_function

    from aiter import ActivationType, QuantType, dtypes
    from aiter.aot.flydsl import moe
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.fused_moe import _fused_moe_impl
    from aiter.ops.flydsl import aot_cache

    # Launches that go through no AOT cache: [traced, compiled].
    outside = [0, 0]
    trace = jit_function.JitFunction._trace
    compile_ = jit_function.MlirCompiler.compile.__func__

    def traced(self, *args, **kwargs):
        outside[0] += 1
        return trace(self, *args, **kwargs)

    def compiled(cls, *args, **kwargs):
        outside[1] += 1
        return compile_(cls, *args, **kwargs)

    jit_function.JitFunction._trace = traced
    jit_function.MlirCompiler.compile = classmethod(compiled)
    rows = moe.arch_jobs(
        moe.parse_csv(csv_path, edges=False), arch, cu, moe.shape_cells(only)
    )
    moe._load_host_helpers(arch, cu)
    on_disk = {
        sidecar.name.split("-")[0]
        for sidecar in aot_cache.cache_root().rglob("*.json")
        if sidecar.with_suffix(".o").exists()
    }
    # A caller: the weight layout a row is tuned for and a bias the
    # activation's caller passes. Those of the activation's own rows, or of
    # every row where it has none; or those rows as a caller of
    # ``other_gate`` has them: MXFP4 weights interleaved for FP8 activations,
    # separated for FP4 ones.
    cells = moe.shape_cells(only)
    of_callers = moe._activation_callers(rows, activation)
    if other_gate:
        layout = {}
        if cells["q_dtype_w"] == moe._FP4:
            interleaved = other_gate == "interleave"
            layout["q_dtype_a"] = moe._name(dtypes.fp8) if interleaved else moe._FP4
        of_callers = moe._as_caller(of_callers, other_gate, **layout)
    pads = {name: int(cells.get(name, 0)) for name in moe._PAD_CELLS}
    callers: dict[tuple, list] = collections.OrderedDict()
    for job in of_callers:
        caller = (job["q_dtype_a"], job["gate_mode"], job["bias"])
        callers.setdefault(caller, []).append(job)
    counts: collections.Counter = collections.Counter()
    not_hit = []
    for (q_dtype_a, gate_mode, bias), jobs in callers.items():
        tuned = sorted({int(job["token"]) for job in jobs})
        around = {max(1, m) for t in tuned for m in (t // 2 + 1, 3 * t // 4, t + 1)}
        beyond = {2 * tuned[-1] + 1, 131072, 200000, 262145, 1000000}
        template = max(jobs, key=lambda job: int(job["token"]))
        for local_tokens in (False, True):
            for m in sorted(set(tuned) | around | beyond):
                job = {**template, "m": m, "local_tokens": local_tokens}
                before, verdict, detail = list(outside), "hit", ""
                try:
                    with (
                        aot_cache.requested_entries() as entries,
                        moe._runtime_reads(job),
                        dry_run(arch, cu),
                        moe._without_device_queries(),
                    ):
                        _fused_moe_impl(
                            **moe._caller_inputs(job),
                            activation=getattr(ActivationType, activation).value,
                            quant_type=getattr(
                                QuantType, moe._name(job["q_type"])
                            ).value,
                            doweight_stage1=moe._flag(job["doweight_stage1"]),
                            gate_mode=gate_mode,
                            **pads,
                        )
                    missing = sorted(
                        f"{name}:{digest[:12]}"
                        for name, digest in entries
                        if digest not in on_disk
                    )
                    if not entries:
                        verdict = "unreached"
                    elif missing:
                        verdict, detail = "miss", " ".join(missing)
                except (NotImplementedError, ValueError) as error:
                    verdict, detail = "refused", str(error)[:200]
                except Exception as error:  # noqa: BLE001  a verdict, not a crash
                    verdict = "error"
                    detail = f"{type(error).__name__}: {str(error)[:300]}"
                if outside != before and verdict in ("hit", "unreached"):
                    kernels = [now - then for now, then in zip(outside, before)]
                    verdict = "miss" if kernels[1] else "traced"
                    detail = (
                        f"outside the AOT cache: {kernels[0]} kernels traced, "
                        f"{kernels[1]} compiled"
                    )
                counts[verdict] += 1
                if verdict not in ("hit", "unreached"):
                    not_hit.append(
                        {
                            "caller": f"{moe._name(q_dtype_a)} {gate_mode} bias={bias}",
                            "m": m,
                            "num_local_tokens": local_tokens,
                            "verdict": verdict,
                            "detail": detail,
                        }
                    )
    report = {"rows": len(rows), "entries": len(on_disk), "calls": dict(counts)}
    Path(out).write_text(json.dumps({**report, "not_hit": not_hit}, indent=1))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--arch", required=True)
    parser.add_argument("--cu-num", type=int, required=True)
    parser.add_argument("--csv", help="default: the runtime's tuned fused-MoE table")
    parser.add_argument("--shapes", type=int, help="check this many shapes (all)")
    parser.add_argument("--workers", type=int, default=8, help="of a shape's replay")
    parser.add_argument("--jobs", type=int, default=2, help="shapes side by side")
    parser.add_argument("--report", help="write the results as JSON")
    parser.add_argument("--keep", help="keep the caches under this directory")
    parser.add_argument(
        "--other-activation",
        action="store_true",
        help="also check each shape for an activation it has no row of",
    )
    parser.add_argument(
        "--other-layout",
        action="store_true",
        help="also check each shape for a weight layout it has no row of",
    )
    parser.add_argument(
        "--pads",
        nargs=2,
        type=int,
        metavar=("HIDDEN", "INTERMEDIATE"),
        help="check each shape for a caller with this hidden_pad and intermediate_pad",
    )
    parser.add_argument("--activation", help=argparse.SUPPRESS)
    parser.add_argument("--gate-mode", help=argparse.SUPPRESS)
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        metavar="KEY=VALUE",
        help="check only the shapes with these cells (model_dim=7168 ...)",
    )
    parser.add_argument("--probe", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.csv is None:
        from aiter.jit.core import AITER_CONFIGS

        args.csv = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    csv_path = os.path.abspath(args.csv)
    if args.probe:
        only, caller = args.only, (args.activation, args.gate_mode)
        _probe(csv_path, args.arch, args.cu_num, only, *caller, args.probe)
        return 0

    selection = _select(csv_path, args.arch, args.cu_num)
    print(
        f"{args.arch} cu_num={args.cu_num}: {selection['jobs']} jobs in "
        f"{selection['shapes']} shapes; --only loses {selection['lost']}, "
        f"selects {selection['twice']} twice",
        flush=True,
    )
    shapes = _shapes(csv_path, args.arch, args.cu_num)[2]
    named = [only for only in shapes if set(args.only) <= set(only)]
    picked = _pick(named, len(named) if args.shapes is None else args.shapes)
    pads = [
        f"{name}={pad}"
        for name, pad in zip(("hidden_pad", "intermediate_pad"), args.pads or ())
        if pad
    ]
    checks = []
    for index, only in enumerate(picked):
        activations = list(shapes[only])
        if args.other_activation:
            others = [a for a in ("Silu", "Swiglu", "Gelu") if a not in activations]
            activations += others[:1]
        for activation in activations:
            checks.append((index, (*only, *pads), activation, None))
            if args.other_layout:
                other = _other_layout(
                    csv_path, args.arch, args.cu_num, (*only, *pads), activation
                )
                if other:
                    checks.append((index, other[1], activation, other[0]))
    root = Path(args.keep or tempfile.mkdtemp(prefix="moe_warm_up_coverage_"))
    started = time.time()

    def check(indexed):
        index, only, activation, gate_mode = indexed
        directory = root / f"shape{index}_{activation}_{gate_mode or 'tuned'}"
        caller = (only, activation, gate_mode)
        return _check_shape(
            csv_path, args.arch, args.cu_num, *caller, directory, args.workers
        )

    totals: collections.Counter = collections.Counter()
    results, failed = [], 0
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        for result in pool.map(check, checks):
            results.append(result)
            calls = result.get("calls", {})
            totals.update(calls)
            bad = result["outcome"] != "warmed up" or any(
                calls.get(verdict) for verdict in ("miss", "error")
            )
            failed += bad
            print(
                f"{'[FAIL]' if bad else '[ok]  '} {result['activation']} "
                f"{result['gate_mode'] or ''} {' '.join(result['only'])}\n"
                f"       replay: {result['outcome']} in {result['seconds']} s, "
                f"{result.get('entries', 0)} entries; calls: {calls}",
                flush=True,
            )
            shown = [c for c in result.get("not_hit", []) if c["verdict"] != "refused"]
            for call in shown[:4]:
                print(f"       {call}", flush=True)
    print(
        f"{len(picked)} shapes, {len(results)} with their activations, in "
        f"{time.time() - started:.0f} s: "
        + ", ".join(f"{totals.get(v, 0)} {v}" for v in _VERDICTS)
        + f"; {failed} failed. Caches under {root}",
        flush=True,
    )
    if args.report:
        report = {"selection": selection, "shapes": results, "calls": dict(totals)}
        Path(args.report).write_text(json.dumps(report, indent=1))
    return 1 if failed or selection["lost"] else 0


if __name__ == "__main__":
    sys.exit(main())
