#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the first call of a tuned GEMM shape costs on this GPU, and whether
any later call of the shape traces or compiles a FlyDSL kernel.

No build prebuilds the FlyDSL kernels of the tuned GEMM tables: the first
lookup of a shape warms it up (``aiter/ops/flydsl/aot_warm_up.py``). For some
tuned shapes of each GEMM table that have FlyDSL rows for this device, this
runs the table's entry at every tuned M of the shape and at sizes between
them, in three fresh processes, and counts in the calling process the FlyDSL
traces (``JitFunction._trace``), LLVM compiles (``MlirCompiler.compile``) and
AOT exports (``CompiledFunction.export_to_c``):

* ``warm-up``: an empty cache directory, the default environment. The first
  call pays for the shape's warm-up; no call may trace or compile here.
* ``2nd process``: the same cache directory again. Nothing may be built.
* ``control``: an empty cache directory with ``AITER_FLYDSL_AOT_WARM_UP=0``.
  Each kernel is built at its first launch, so the counters must not be 0:
  that is what shows they count.

The tensors are uninitialized (the replay's own callers, on the device): the
results are not checked here, only what is built and how long it takes.

Usage, on the device (one idle GPU)::

    HIP_VISIBLE_DEVICES=0 python op_tests/flydsl_gemm_warm_up_first_call.py
    python op_tests/flydsl_gemm_warm_up_first_call.py --shapes 2 \\
        --tables a8w8_blockscale_tuned_gemm bf16_tuned_gemm

Exit status 1 if a warmed-up shape traced or compiled anything, the control
built nothing, or a call failed other than at a size the runtime refuses.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

_COUNTS = {"trace": 0, "llvm_compile": 0, "export_to_c": 0}


def _count_flydsl() -> None:
    from flydsl.compiler import jit_function as jf

    def counted(function, key):
        def wrapper(*args, **kwargs):
            _COUNTS[key] += 1
            return function(*args, **kwargs)

        return wrapper

    jf.JitFunction._trace = counted(jf.JitFunction._trace, "trace")
    compile_ = jf.MlirCompiler.__dict__["compile"].__func__
    jf.MlirCompiler.compile = classmethod(counted(compile_, "llvm_compile"))
    jf.CompiledFunction.export_to_c = counted(
        jf.CompiledFunction.export_to_c, "export_to_c"
    )


def _device() -> tuple[str, int]:
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx

    return get_gfx(), get_cu_num()


def _shape_of(table, job: dict) -> dict:
    """The cells that make a job's tuned shape: the table's keys, less M."""
    names = [key.lower() if key in ("N", "K") else key for key in table.keys]
    return {name: job[name] for name in names if name in job}


def _device_jobs(table) -> list[dict]:
    """The FlyDSL jobs of a table's runtime file for this device."""
    from aiter.aot.flydsl import gemm
    from aiter.jit.utils.build_targets import base_gfx_arch

    gfx, cu = _device()
    path = gemm._runtime_file(table)
    if not os.path.isfile(path):
        return []
    return [
        job
        for job in gemm.parse_csv(path)
        if base_gfx_arch(job["gfx"] or gemm.AOT_ARCH_DEFAULT) == base_gfx_arch(gfx)
        and int(job["cu_num"]) == cu
    ]


def _call(job: dict) -> None:
    """The table's entry as serving calls it; the replay's own caller,
    except for the blockscale GEMM, whose replay calls the op's body."""
    import torch

    from aiter.aot.flydsl import gemm

    if job["table"] == "a8w8_blockscale_tuned_gemm":
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale
        from aiter.utility import dtypes

        m, n, k = job["m"], job["n"], job["k"]
        empty = gemm._empty
        gemm_a8w8_blockscale(
            empty(m, k, dtype=dtypes.fp8),
            empty(n, k, dtype=dtypes.fp8),
            empty(m, k // 128, dtype=dtypes.fp32),
            empty(-(-n // 128), k // 128, dtype=dtypes.fp32),
            dtype=gemm._dtype(job["outdtype"]),
        )
    else:
        gemm.replay(job)
    torch.cuda.synchronize()


def _child(table_name: str, shape: dict) -> None:
    _count_flydsl()
    import aiter  # noqa: F401  the runtime, as a serving process has it
    from aiter.aot.flydsl import gemm
    from aiter.aot.flydsl.replay import _refused

    table = gemm._TABLES[table_name]
    jobs = [job for job in _device_jobs(table) if _shape_of(table, job) == shape]
    # One variant of the caller: the first of each M; and the sizes between.
    by_m: dict = {}
    for job in jobs:
        by_m.setdefault(job["m"], job)
    calls = []
    for m in sorted(by_m):
        job = by_m[m]
        calls.append(job)
        if m - 1 >= job["m_low"] and m - 1 not in by_m:
            calls.append({**job, "m": m - 1})
    calls.sort(key=lambda job: job["m"])
    started = time.perf_counter()
    _call(calls[0])
    first = time.perf_counter() - started
    after_first = dict(_COUNTS)
    slowest, errors, refused = 0.0, [], []
    started = time.perf_counter()
    for job in calls[1:]:
        at = time.perf_counter()
        try:
            _call(job)
        except Exception as error:  # noqa: BLE001  reported, see below
            reason = f"{type(error).__name__}: {error}"
            # A size the runtime refuses (``gemm.REFUSALS``) is no failure.
            limit = isinstance(error, NotImplementedError) or _refused(gemm, reason)
            (refused if limit else errors).append(f"M={job['m']}: {reason}"[:200])
        slowest = max(slowest, time.perf_counter() - at)
    result = {
        "sizes": len(calls),
        "first_call_s": round(first, 3),
        "other_calls_s": round(time.perf_counter() - started, 3),
        "slowest_other_call_s": round(slowest, 4),
        "first_call": after_first,
        "total": dict(_COUNTS),
        "errors": errors[:3],
        "refused": len(refused),
    }
    print("RESULT " + json.dumps(result), flush=True)


def _run(table_name: str, shape: dict, cache: str, warm_up: bool) -> dict:
    env = dict(os.environ)
    env["FLYDSL_RUNTIME_CACHE_DIR"] = cache
    # The defaults of a serving process: ``verify`` re-traces every entry it
    # loads, which would count here.
    for name in (
        "AITER_FLYDSL_AOT_CACHE_DIR",
        "AITER_FLYDSL_AOT_CACHE",
        "AITER_FLYDSL_AOT_RUNTIME_BUILD",
        "AITER_FLYDSL_AOT_WARM_UP",
        "AITER_FLYDSL_AOT_WARM_UP_SHAPES",
        "COMPILE_ONLY",
    ):
        env.pop(name, None)
    if not warm_up:
        env["AITER_FLYDSL_AOT_WARM_UP"] = "0"
    command = [sys.executable, __file__, "--_child", table_name, json.dumps(shape)]
    done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    return {"failed": (done.stdout + done.stderr)[-600:]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tables", nargs="+", default=[], help="table names")
    parser.add_argument("--shapes", type=int, default=1, help="shapes per table")
    parser.add_argument("--report", help="write the results here as JSON")
    parser.add_argument("--_child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._child:
        _child(args._child[0], json.loads(args._child[1]))
        return 0

    from aiter.aot.flydsl import gemm

    gfx, cu = _device()
    print(f"device: {gfx}, {cu} CUs\n")
    failed, report = False, []
    for table in gemm.TABLES:
        if args.tables and table.name not in args.tables:
            continue
        shapes: list = []
        for job in _device_jobs(table):
            if not job.get("fused_quant") and _shape_of(table, job) not in shapes:
                shapes.append(_shape_of(table, job))
        if not shapes:
            print(f"{table.name}: no FlyDSL row for this device\n")
            continue
        step = max(1, len(shapes) // args.shapes)
        for shape in shapes[::step][: args.shapes]:
            what = " ".join(f"{name}={value}" for name, value in shape.items())
            print(f"{table.name}  {what}")
            root = tempfile.mkdtemp(prefix="gemm_first_call_")
            try:
                runs = {
                    "warm-up": _run(table.name, shape, f"{root}/a", True),
                    "2nd process": _run(table.name, shape, f"{root}/a", True),
                    "control": _run(table.name, shape, f"{root}/b", False),
                }
            finally:
                shutil.rmtree(root, ignore_errors=True)
            for name, run in runs.items():
                if "failed" in run:
                    failed = True
                    print(f"  {name:12} FAILED: {run['failed']}")
                    continue
                total = run["total"]
                built = sum(total.values())
                bad = bool(built) if name != "control" else not built
                bad |= bool(run["errors"])  # a call that failed
                failed |= bad
                print(
                    f"  {name:12} sizes={run['sizes']} first call "
                    f"{run['first_call_s']:.2f} s, the others "
                    f"{run['other_calls_s']:.2f} s (slowest "
                    f"{run['slowest_other_call_s']:.3f} s); traces="
                    f"{total['trace']} llvm={total['llvm_compile']} "
                    f"exports={total['export_to_c']}{'  <-- UNEXPECTED' if bad else ''}"
                )
                for error in run["errors"]:
                    print(f"               {error}")
            report.append({"table": table.name, "shape": shape, "runs": runs})
            print()
    if args.report:
        with open(args.report, "w") as f:
            json.dump({"gfx": gfx, "cu_num": cu, "shapes": report}, f, indent=1)
    print("FAILED" if failed else "OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
