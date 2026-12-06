#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Does the runtime's warm-up of a tuned GEMM shape leave nothing to JIT?

No build prebuilds the FlyDSL kernels of the tuned GEMM tables: the first
lookup of a shape runs the GEMM replay of its rows on the device
(``aiter/ops/flydsl/aot_warm_up.py``). This script checks, without a GPU,
that such a warm-up builds every AOT entry the runtime then asks for, for
every tuned GEMM table of the repo (``aiter/configs`` and its
``model_configs``) and every arch asked for:

1. **List** the tuned GEMM CSVs, and for each the replay table
   (``aiter.aot.flydsl.gemm.TABLES``) its name holds. A CSV of a table
   without one has no FlyDSL kernel to build; it is listed with its rows.
2. **Warm up** each CSV for each arch and CU count it has rows for, into an
   empty cache directory, with the replay process the runtime starts
   (``aot_warm_up._replay``: ``python -m aiter.aot.flydsl.gemm --arch <gfx>
   --csv <table> --entries-only --cu-num <cu>``, compile-only on FakeTensors).
   By default one replay per CSV: the runtime's ``--only n=<N> k=<K> ...`` of
   a shape selects a subset of those jobs. ``--per-shape N`` also warms N
   shapes of each CSV up one by one, each into a cache of its own, as the
   runtime does, and checks them against that cache alone.
3. **Check** every row: the replay's caller of the table (the public entry,
   or for ``gemm_a8w8_blockscale`` the body of the routed op) is called on
   FakeTensors at the row's M and at sizes below it that the row serves, and
   the AOT entries the runtime requests are named, not built
   (``aot_cache.requested_entries``). A row is

   * ``hit``: it requests entries at its M, and every entry requested at
     its M and below is on disk: a launch loads it, and traces nothing;
   * ``miss``: an entry it requests is not on disk: the launch would build
     it (a JIT) at run time;
   * ``unreached``: a FlyDSL row whose call requests no entry (another
     backend serves it, or the replay does not reach the kernel);
   * ``refused``: the runtime refuses the call at that M (a limit the
     replay module names in ``REFUSALS``, or ``NotImplementedError``);
   * ``error``: anything else (also at a size below its M), and a launch
     that traced a kernel outside the AOT cache (which every process would
     trace again).

   Rows of other backends are probed below their M, where the runtime may
   fall back to a FlyDSL kernel: an entry requested there must be on disk
   too (``fallback miss``).

Exit status 1 if any row is a miss, an error or unreached, or a replay
failed; ``refused`` rows are listed with their reasons, and
``--allow-unreached`` only lists the unreached ones too (a row the runtime
serves with another backend, e.g. a duplicate shape a faster row won).

This checks the replay against the cache it fills. That a serving process
finds those entries is what ``op_tests/flydsl_gemm_warm_up_first_call.py``
measures on a device.

Usage (from the repo root; no GPU needed, the GPUs are hidden)::

    python op_tests/flydsl_gemm_warm_up_coverage.py --arch gfx950 gfx942
    python op_tests/flydsl_gemm_warm_up_coverage.py --arch gfx950 \\
        --tables a8w8_blockscale_tuned_gemm --per-shape 3 --report out.json
    # the merged tables the runtime's lookups read, not each CSV on its own
    python op_tests/flydsl_gemm_warm_up_coverage.py --arch gfx950 --merged
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

_MODULE = "aiter.aot.flydsl.gemm"
_VERDICTS = ("hit", "miss", "unreached", "refused", "error")
_MAX_EXAMPLES = 3


def _rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def _configs() -> Path:
    """The tables of the aiter that is imported, whose replay is checked."""
    import aiter

    return Path(aiter.__file__).resolve().parent / "configs"


def _tuned_gemm_csvs() -> list[str]:
    """Every tuned GEMM table of the package: the merged-table sources under
    ``aiter/configs`` and the per-model ones."""
    configs = _configs()
    found = []
    for path in sorted(
        glob.glob(str(configs / "*.csv")) + glob.glob(str(configs / "model_configs/*"))
    ):
        base = os.path.basename(path)
        if not base.endswith(".csv") or "untuned" in base or "tuned" not in base:
            continue
        # A GEMM table; not an MoE one of a model whose name holds "gemm".
        if "gemm" in base and "moe" not in base:
            found.append(path)
    return found


def _replay_table(path: str):
    """As the runtime's hook names it (``gemm_op_common._replay_table``)."""
    from aiter.aot.flydsl import gemm

    base = os.path.basename(path)
    named = [table for table in gemm.TABLES if table.name in base]
    return max(named, key=lambda table: len(table.name), default=None)


def _arch_rows(rows: list[dict], arch: str) -> list[dict]:
    from aiter.jit.utils.build_targets import base_gfx_arch

    return [
        row
        for row in rows
        if base_gfx_arch((row.get("gfx") or "").strip() or "gfx950")
        == base_gfx_arch(arch)
    ]


def _cu_nums(jobs: list[dict]) -> list[int]:
    return sorted({int(job.get("cu_num") or 0) for job in jobs})


def _jobs_of(path: str, arch: str) -> list[dict]:
    """The jobs a warm-up of ``path`` replays for ``arch``: a build's, and
    the rows of other backends it probes below (``--entries-only``)."""
    from aiter.aot.flydsl import gemm
    from aiter.aot.flydsl.common import resolve_target_arch
    from aiter.aot.flydsl.replay import job_arch

    jobs = gemm.parse_csv(path) + gemm.probe_jobs(path)
    return [
        job
        for job in jobs
        if resolve_target_arch(job_arch(job, gemm.AOT_ARCH_DEFAULT), {arch}) == arch
    ]


def _warm_up(path: str, arch: str, cu: int, cache: Path, only: tuple, workers) -> dict:
    """Run the replay process the runtime's warm-up runs, into ``cache``."""
    from aiter.aot.flydsl import gemm
    from aiter.ops.flydsl import aot_warm_up

    os.environ["AITER_FLYDSL_AOT_CACHE_DIR"] = str(cache / "aot")
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(cache)
    stamps = cache / "stamps"
    stamps.mkdir(parents=True, exist_ok=True)
    name = "-".join([Path(path).stem, arch, str(cu), *only]).replace("=", "_")
    stamp = stamps / f"{name[:150]}.done"
    started = time.time()
    outcome = aot_warm_up._replay(
        _MODULE, (path,), arch, cu, stamp, only, workers, gemm.config_env([path])
    )
    log = stamp.with_suffix(".log")
    text = log.read_text(errors="replace") if log.exists() else ""
    return {
        "outcome": outcome,
        "seconds": round(time.time() - started, 1),
        "log": str(log),
        "replay_unreached": [
            line.strip() for line in text.splitlines() if "[UNREACHED]" in line
        ][:_MAX_EXAMPLES],
        "replay_summary": [
            line.strip()
            for line in text.splitlines()
            if "replay " in line and " ok, " in line
        ],
    }


# --------------------------------------------------------------------------
# The check, in a replay process of the arch (``--_check``).
# --------------------------------------------------------------------------
def _sizes(job: dict) -> list[int]:
    """The job's M and sizes below it that its row serves: the smallest, the
    middle and the one under M."""
    m, low = job["m"], job.get("m_low") or job["m"]
    below = {low, (low + m) // 2, m - 1}
    return [m, *sorted(size for size in below if low <= size < m)]


_trace_count = [0]


def _count_traces() -> None:
    from flydsl.compiler import jit_function

    if getattr(jit_function.JitFunction, "_coverage_counted", False):
        return
    trace = jit_function.JitFunction._trace

    def counted(self, *args, **kwargs):
        _trace_count[0] += 1
        return trace(self, *args, **kwargs)

    jit_function.JitFunction._trace = counted
    jit_function.JitFunction._coverage_counted = True


def _check_batch(jobs: list[dict], kernel_name: str) -> dict:
    """Verdict of each job of a worker's batch (one CU count)."""
    import importlib

    from aiter.aot.flydsl import replay
    from aiter.ops.flydsl import aot_cache

    module = importlib.import_module(_MODULE)
    _count_traces()
    on_disk: dict = {}

    def have(directory: Path, name: str, digest: str) -> bool:
        if name not in on_disk:
            try:
                files = os.listdir(directory / name)
            except OSError:
                files = []
            on_disk[name] = {f.split("-", 1)[0] for f in files if f.endswith(".o")}
        return digest in on_disk[name]

    results = []
    for job in jobs:
        result = {
            "table": job["table"],
            "shape": module.describe(job),
            "probe_only": bool(job.get("probe_only")),
        }
        missing, notes, failed_below = [], [], []
        own = None
        traces = _trace_count[0]
        with replay._entry_identifier(module, job) as identify:
            directory = aot_cache.cache_root() / aot_cache.fingerprint()
            for size in _sizes(job):
                found = identify(size)
                if size == job["m"]:
                    own = found
                if not isinstance(found, frozenset):
                    if size != job["m"]:
                        reason = ": ".join(found)
                        refused = found[0] == "NotImplementedError"
                        if not (refused or replay._refused(module, reason)):
                            failed_below.append(f"M={size}: {reason}")
                        notes.append(f"M={size}: {reason}")
                    continue
                missing += [
                    f"M={size} {name}/{digest}"
                    for name, digest in sorted(found)
                    if not have(directory, name, digest)
                ]
        traced = _trace_count[0] - traces
        if traced:
            verdict = "error"
            notes.append(f"{traced} trace(s) of a kernel outside the AOT cache")
        elif failed_below:
            # As in a replay: a size the runtime does not refuse must not fail.
            verdict = "error"
        elif missing:
            verdict = "miss"
        elif result["probe_only"]:
            verdict = "hit"  # nothing requested below it is missing
        elif not isinstance(own, frozenset):
            reason = ": ".join(own)
            refused = own[0] == "NotImplementedError" or replay._refused(module, reason)
            verdict = "refused" if refused else "error"
            notes.insert(0, reason)
        elif not own:
            verdict = "unreached"
        else:
            verdict = "hit"
        result.update(verdict=verdict, missing=missing[:4], notes=notes[:4])
        results.append(result)
    return {"kernel_name": kernel_name, "compile_time": 0.0, "results": results}


def _check(path: str, arch: str, cu: int, only: list[str], out: str) -> None:
    """Runs under ``replay_env(arch)``: check the jobs of one CSV."""
    from aiter.aot.flydsl import replay
    from aiter.aot.flydsl.common import check_replay_process, run_jobs_parallel

    check_replay_process(arch)
    jobs = [job for job in _jobs_of(path, arch) if int(job.get("cu_num") or 0) == cu]
    jobs = [{**job, "gfx": arch} for job in replay._only(jobs, only)]
    batches = replay._batches(jobs)
    outcomes = run_jobs_parallel(
        lambda **kwargs: _check_batch(**kwargs),
        [{"jobs": batch, "kernel_name": batch[0]["kernel_name"]} for batch in batches],
    )
    results = []
    for batch, outcome in zip(batches, outcomes):
        died = [
            {
                "table": job["table"],
                "shape": job["kernel_name"],
                "probe_only": bool(job.get("probe_only")),
                "verdict": "error",
                "missing": [],
                "notes": ["the worker that checked it died"],
            }
            for job in batch
        ]
        results += outcome.get("results") or died
    with open(out, "w") as f:
        json.dump(results, f)


def _run_check(
    path: str, arch: str, cu: int, cache: Path, only: tuple, workers
) -> list[dict]:
    from aiter.aot.flydsl import gemm
    from aiter.aot.flydsl.common import replay_env

    env = replay_env(arch, workers)
    env.update(gemm.config_env([path]))
    env.update(
        AITER_FLYDSL_AOT_CACHE_DIR=str(cache / "aot"),
        FLYDSL_RUNTIME_CACHE_DIR=str(cache),
        AITER_FLYDSL_AOT_WARM_UP="0",
        PYTHONPATH=os.pathsep.join(p for p in sys.path if isinstance(p, str) and p),
    )
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out = f.name
    command = [sys.executable, __file__, "--_check", path, arch, str(cu), out, *only]
    try:
        done = subprocess.run(
            command, env=env, capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            tail = (done.stdout + done.stderr)[-1500:]
            return [
                {
                    "table": "",
                    "shape": f"check of {os.path.basename(path)}",
                    "probe_only": False,
                    "verdict": "error",
                    "missing": [],
                    "notes": [f"the check process failed: {tail}"],
                }
            ]
        with open(out) as f:
            return json.load(f)
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


def _summary(results: list[dict]) -> dict:
    rows = [r for r in results if not r["probe_only"]]
    probes = [r for r in results if r["probe_only"]]
    count = Counter(r["verdict"] for r in rows)
    examples = {}
    for verdict in _VERDICTS[1:]:
        shown = [r for r in rows if r["verdict"] == verdict][:_MAX_EXAMPLES]
        if shown:
            examples[verdict] = [
                {"shape": r["shape"], "missing": r["missing"], "notes": r["notes"]}
                for r in shown
            ]
    bad_probes = [r for r in probes if r["verdict"] != "hit"]
    return {
        "jobs": len(rows),
        **{verdict: count.get(verdict, 0) for verdict in _VERDICTS},
        "other_backend_rows_probed": len(probes),
        "fallback_miss": len(bad_probes),
        "fallback_examples": [
            {"shape": r["shape"], "missing": r["missing"], "notes": r["notes"]}
            for r in bad_probes[:_MAX_EXAMPLES]
        ],
        "examples": examples,
    }


def _shapes(jobs: list[dict], table) -> list[tuple]:
    """The ``--only`` cells of each tuned shape with a FlyDSL job, as a
    lookup's hook names them: N, K and the table's other key columns."""
    keys = [key for key in table.keys if key not in ("gfx", "cu_num")]
    # A job has N and K as ``n`` and ``k``, the names the hook passes too.
    names = {key: key.lower() if key in ("N", "K") else key for key in keys}
    seen = []
    for job in jobs:
        if job.get("probe_only"):
            continue
        cells = tuple(
            f"{names[key]}={job[names[key]]}"
            for key in keys
            if str(job.get(names[key], "")) != ""
        )
        if cells not in seen:
            seen.append(cells)
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arch", nargs="+", default=["gfx950", "gfx942"])
    parser.add_argument(
        "--tables",
        nargs="+",
        default=[],
        help="only CSVs whose name holds one of these",
    )
    parser.add_argument(
        "--cache-dir", help="where to build (default: a temporary directory)"
    )
    parser.add_argument(
        "--keep", action="store_true", help="keep the cache directory afterwards"
    )
    parser.add_argument(
        "--per-shape",
        type=int,
        default=0,
        metavar="N",
        help="also warm N shapes of each CSV up one by one, as the runtime does",
    )
    parser.add_argument("--jobs", type=int, help="worker processes of a replay")
    parser.add_argument(
        "--merged",
        action="store_true",
        help="check the merged tables the runtime's lookups read "
        "(gemm.DEFAULT_CSVS), instead of each CSV of the package on its own",
    )
    parser.add_argument(
        "--allow-unreached",
        action="store_true",
        help="list the FlyDSL rows that request no entry without failing",
    )
    parser.add_argument("--report", help="write the results here as JSON")
    parser.add_argument("--_check", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._check:
        path, arch, cu, out, *only = args._check
        _check(path, arch, int(cu), only, out)
        return 0

    # The lists and the replay commands need no device: import aiter light.
    os.environ.setdefault("AITER_AOT_IMPORT", "1")
    import logging

    from aiter.aot.flydsl import gemm

    logging.getLogger("aiter").setLevel(logging.WARNING)

    root = Path(args.cache_dir or tempfile.mkdtemp(prefix="gemm_warm_up_coverage_"))
    report: dict = {"cache_dir": str(root), "tables": [], "no_replay": []}
    failed = False
    repo = _configs().parents[1]
    csvs = [
        path
        for path in (gemm.DEFAULT_CSVS if args.merged else _tuned_gemm_csvs())
        if os.path.isfile(path)
        and (
            not args.tables
            or any(name in os.path.basename(path) for name in args.tables)
        )
    ]
    print(f"{len(csvs)} tuned GEMM CSVs; cache directory {root}\n")
    if not csvs:
        print("FAILED: no table to check")
        return 1
    for path in csvs:
        rel = path if args.merged else os.path.relpath(path, repo)
        rows = _rows(path)
        table = _replay_table(path)
        if table is None:
            flydsl = sum(
                1
                for row in rows
                if (row.get("libtype") or "") == "flydsl"
                or "flydsl" in (row.get("kernelName") or "")
            )
            report["no_replay"].append(
                {"csv": rel, "rows": len(rows), "flydsl_rows": flydsl}
            )
            flag = "  [FAIL: FlyDSL rows without a replay]" if flydsl else ""
            failed |= bool(flydsl)
            print(
                f"-- {rel}: {len(rows)} rows, no FlyDSL replay table "
                f"(FlyDSL rows: {flydsl}){flag}"
            )
            continue
        for arch in args.arch:
            entry = {
                "csv": rel,
                "table": table.name,
                "arch": arch,
                "rows": len(rows),
                "arch_rows": len(_arch_rows(rows, arch)),
            }
            jobs = _jobs_of(path, arch)
            if not jobs:
                entry["note"] = "no row for this arch"
                report["tables"].append(entry)
                print(f"-- {rel} [{arch}]: {len(rows)} rows, none for {arch}")
                continue
            cache = root / arch / Path(path).stem
            shutil.rmtree(cache, ignore_errors=True)
            results, builds = [], []
            for cu in _cu_nums(jobs):
                build = _warm_up(path, arch, cu, cache, (), args.jobs)
                build["cu_num"] = cu
                builds.append(build)
                results += _run_check(path, arch, cu, cache, (), args.jobs)
            entry.update(_summary(results), warm_up=builds)
            entry["aot_entries"] = len(
                glob.glob(str(cache / "aot" / "*" / "*" / "*.o"))
            )
            if args.per_shape:
                entry["per_shape"] = _per_shape(
                    path, arch, table, jobs, root, args.per_shape, args.jobs
                )
            bad = (
                entry["miss"]
                or entry["error"]
                or (entry["unreached"] and not args.allow_unreached)
                or entry["fallback_miss"]
                or any(build["outcome"] != "warmed up" for build in builds)
                or any(
                    shape["miss"]
                    or shape["error"]
                    or (shape["unreached"] and not args.allow_unreached)
                    or shape["fallback_miss"]
                    or shape["outcome"] != "warmed up"
                    for shape in entry.get("per_shape", ())
                )
            )
            failed |= bool(bad)
            report["tables"].append(entry)
            _print(entry, bad)
    totals: Counter = Counter()
    for entry in report["tables"]:
        for key in ("jobs", *_VERDICTS, "fallback_miss"):
            totals[key] += entry.get(key, 0)
    report["totals"] = dict(totals)
    report["failed"] = failed
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)
    if not args.keep and not args.cache_dir:
        shutil.rmtree(root, ignore_errors=True)
    print(
        f"\n{'FAILED' if failed else 'OK'}: "
        + " ".join(f"{key}={totals[key]}" for key in ("jobs", *_VERDICTS))
        + f" fallback_miss={totals['fallback_miss']}"
    )
    return 1 if failed else 0


def _per_shape(path, arch, table, jobs, root: Path, count: int, workers) -> list[dict]:
    """Warm ``count`` shapes up one by one, each into its own cache, with the
    ``--only`` the runtime's hook passes, and check the shape against it."""
    found = []
    by_cu: dict = {}
    for job in jobs:
        by_cu.setdefault(int(job.get("cu_num") or 0), []).append(job)
    for cu, cu_jobs in sorted(by_cu.items()):
        shapes = _shapes(cu_jobs, table)
        step = max(1, len(shapes) // count)
        for index, only in enumerate(shapes[::step][:count]):
            cache = root / arch / f"{Path(path).stem}-shape{cu}-{index}"
            shutil.rmtree(cache, ignore_errors=True)
            build = _warm_up(path, arch, cu, cache, only, workers)
            summary = _summary(_run_check(path, arch, cu, cache, only, workers))
            found.append(
                {
                    "cu_num": cu,
                    "only": " ".join(only),
                    "outcome": build["outcome"],
                    "seconds": build["seconds"],
                    **{key: summary[key] for key in ("jobs", *_VERDICTS)},
                    "fallback_miss": summary["fallback_miss"],
                    "examples": summary["examples"],
                }
            )
    return found


def _print(entry: dict, bad: bool) -> None:
    seconds = sum(build["seconds"] for build in entry["warm_up"])
    outcomes = sorted({build["outcome"] for build in entry["warm_up"]})
    print(
        f"{'!!' if bad else 'ok'} {entry['csv']} [{entry['arch']}] table="
        f"{entry['table']}: rows={entry['rows']} arch_rows={entry['arch_rows']} "
        f"jobs={entry['jobs']} hit={entry['hit']} miss={entry['miss']} "
        f"unreached={entry['unreached']} refused={entry['refused']} "
        f"error={entry['error']} | other-backend rows probed="
        f"{entry['other_backend_rows_probed']} fallback_miss={entry['fallback_miss']}"
        f" | entries={entry['aot_entries']} warm-up {'/'.join(outcomes)} {seconds:.0f}s",
        flush=True,
    )
    for verdict, examples in entry["examples"].items():
        for example in examples:
            detail = "; ".join(example["notes"] + example["missing"])[:300]
            print(f"     [{verdict}] {example['shape']}  {detail}")
    for example in entry["fallback_examples"]:
        detail = "; ".join(example["notes"] + example["missing"])[:300]
        print(f"     [fallback miss] {example['shape']}  {detail}")
    for shape in entry.get("per_shape", ()):
        print(
            f"     per-shape cu={shape['cu_num']} {shape['only']}: {shape['outcome']} "
            f"{shape['seconds']}s jobs={shape['jobs']} hit={shape['hit']} "
            f"miss={shape['miss']} unreached={shape['unreached']} "
            f"refused={shape['refused']} error={shape['error']} "
            f"fallback_miss={shape['fallback_miss']}"
        )


if __name__ == "__main__":
    sys.exit(main())
