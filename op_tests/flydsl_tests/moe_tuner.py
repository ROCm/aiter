# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Greedy tuning for test_flydsl_grouped_gemm's validated kernel benchmark.

Use --scenario tune [--csv-path input.csv]; tuned parameters are optional.
Use --tune-from-scratch to build the starting config from CLI workload options.
SUPPORTED_PARAMS defines the candidates and search order. Change one parameter
group at a time, optimizing GEMM1+GEMM2 latency for uniform random inputs.
Both GEMMs share tile M; each stage searches that M with its own N/K pairs.
Tuning uses only uniform random data with auto scales for correctness and timing.
Each trial reuses the benchmark in a fresh subprocess, bounded by --tune-timeout.
Results: best.csv, summary.json, per-trial logs and failures.json. Failed
workloads do not stop the remaining rows, but make the command report failure.
"""

from __future__ import annotations

import csv
import datetime
import itertools
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

# Stage 1 / stage 2 CSV columns. These pairs are not separate search axes.
STAGE_AXES = {
    "tile": (
        ("tile_m", "tile_m2", "tile_n", "tile_k"),
        ("tile_m", "tile_m2", "tile_n2", "tile_k2"),
    ),
    "wave_grid": (("m_warp", "n_warp"), ("m_warp2", "n_warp2")),
    "num_buffers": (("num_buffers",), ("num_buffer_stage2",)),
    "cluster": (("cluster_m", "cluster_n"), ("cluster_m2", "cluster_n2")),
    "waves_per_tensor": (("waves_per_tensor_tdm",), ("waves_per_tensor_tdm2",)),
    "split_k": (("split_k1",), ("split_k2",)),
}
# Curated from existing grouped-MoE CSV settings; edit this table to tune.
SUPPORTED_PARAMS = {
    "tile": tuple(
        (tile_m, tile_m, *tile_nk)
        for tile_m, tile_nk in itertools.product(
            (16, 32, 64, 128, 256),
            ((128, 128), (128, 256), (256, 128), (256, 256), (384, 128), (512, 128)),
        )
    ),
    "wave_grid": ((1, 4), (2, 2)),
    "num_buffers": (2, 3, 4),
    "cluster": ((1, 1), (1, 4), (2, 4), (4, 2), (4, 4)),
    "waves_per_tensor": (1, 2),
    "split_k": (1, 2, 4),
    "tdm_b_th": (0, 1),
    "tdm_as_in_prologue": (0, 1),
    "next_stage_prefetch": (0, 1),
    "rolled_drain": (0, 1),
    "lds_soa_load_interleave": (0, 1),
    "a_preshuffle": (0, 1),
}
MIN_GAIN = 0.01
DEFAULT_TIMEOUT_SECONDS = 30.0


class _TuningError(RuntimeError):
    """No candidate produced a confirmed valid result for a workload."""


def candidate_axes() -> list[tuple]:
    """Expand stage-specific candidates, updating both M tiles together."""
    axes = []
    for name, candidates in SUPPORTED_PARAMS.items():
        values = [
            value if isinstance(value, tuple) else (value,) for value in candidates
        ]
        for fields in STAGE_AXES.get(name, ((name,),)):
            axes.append((fields, values))
    return axes


def is_valid(row: dict, model_dim: int, inter_dim: int) -> tuple[bool, str | None]:
    """Check basic parameter compatibility; compilation decides resource limits."""
    if int(row["tile_m"]) != int(row["tile_m2"]):
        return False, "GEMM1 and GEMM2 must use the same tile_m when tuning"
    for stage, n_dim in enumerate((2 * inter_dim, model_dim)):

        def values(axis, stage=stage):
            return tuple(int(row[field]) for field in STAGE_AXES[axis][stage])

        tile_m, _, tile_n, tile_k = values("tile")
        wave_m, wave_n = values("wave_grid")
        (buffers,) = values("num_buffers")
        (split_k,) = values("split_k")
        cluster_m, cluster_n = values("cluster")
        (wpt,) = values("waves_per_tensor")
        if tile_m not in (16, 32, 64, 128, 256):
            return False, "tile_m must be 16, 32, 64, 128 or 256"
        if min(tile_n, tile_k, wave_m, wave_n, buffers, split_k) <= 0:
            return False, "tile, wave, buffer and split-K dimensions must be positive"
        if tile_m % (16 * wave_m) or tile_n % (32 * wave_n):
            return False, "tile does not fit the wave grid"
        if tile_k % 128 or n_dim % tile_n:
            return False, "K tile must be k128 aligned and N tile must divide N"
        if wpt not in (-1, 0, 1, 2, 4) or wpt > wave_m * wave_n:
            return False, "waves_per_tensor does not fit the wave grid"
        if cluster_m not in (-1, 0, 1, 2, 4) or cluster_n not in (-1, 0, 1, 2, 3, 4):
            return False, "unsupported cluster dimensions"
        if max(1, cluster_m) * max(1, cluster_n) > 16:
            return False, "cluster exceeds 16 workgroups"
    return True, None


def score(metrics: list[dict]) -> float:
    """GEMM1+GEMM2 latency of the single random-input correctness check."""
    if len(metrics) != 1 or not metrics[0].get("pass"):
        return math.inf
    times = [metrics[0].get(f"gemm{stage}_us") for stage in (1, 2)]
    if any(value is None or not math.isfinite(value) or value <= 0 for value in times):
        return math.inf
    return sum(times)


def greedy_search(
    start: dict, axes: list[tuple], evaluate, fallback: dict | None = None
) -> tuple[dict, list[dict]]:
    """Try one parameter group at a time; a valid starting point is optional."""
    best = dict(start)
    best_metrics = evaluate(best, "initial")
    cache = {tuple(sorted(best.items())): best_metrics}
    if not math.isfinite(score(best_metrics)) and fallback is not None:
        best = dict(fallback)
        key = tuple(sorted(best.items()))
        if key not in cache:
            cache[key] = evaluate(best, "default-start")
        best_metrics = cache[key]
    for fields, candidates in axes:
        winner, winner_metrics = best, best_metrics
        for values in candidates:
            trial = dict(best, **dict(zip(fields, map(str, values))))
            key = tuple(sorted(trial.items()))
            if key not in cache:
                label = f"{'-'.join(fields)}-{'x'.join(map(str, values))}"
                cache[key] = evaluate(trial, label)
            metrics = cache[key]
            if score(metrics) < score(winner_metrics) * (1 - MIN_GAIN):
                winner, winner_metrics = trial, metrics
        best, best_metrics = winner, winner_metrics
    if not math.isfinite(score(best_metrics)):
        raise _TuningError("No valid candidate found; see trials.jsonl")
    return best, best_metrics


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _default_config(args, tokens: int) -> dict:
    """Build a complete starting row from a workload, without a tuned CSV."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
    from aiter.ops.flydsl import grouped_moe_gfx1250
    from aiter.utility import dtypes

    row = {
        "gfx": get_gfx_runtime(),
        "cu_num": str(get_cu_num()),
        "token": str(grouped_moe_gfx1250._get_padded_m(tokens)),
        "model_dim": str(args.model_dim),
        "inter_dim": str(args.inter_dim),
        "expert": str(args.experts),
        "topk": str(args.topk),
        "act_type": f"ActivationType.{(args.act or 'swiglu').capitalize()}",
        "dtype": str(dtypes.bf16),
        "q_dtype_a": str(dtypes.fp4x2 if args.data_format == "a4w4" else dtypes.fp8),
        "q_dtype_w": str(dtypes.fp4x2),
        "q_type": "QuantType.per_1x32",
        "ep_fused": "0",
        "use_g1u1": "1",
        "doweight_stage1": "0",
        "us": "0",
        "tflops": "0",
        "bw": "0",
    }
    for fields, candidates in candidate_axes():
        row.update(zip(fields, map(str, candidates[0])))
    return row


def _baseline(args, tokens: int) -> dict:
    if getattr(args, "tune_from_scratch", False):
        return _default_config(args, tokens)
    # Use the real lookup, including token bucketing and CU fallback. Do not
    # duplicate dispatch policy in the tuner.
    from aiter import ActivationType, QuantType
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl import grouped_moe_gfx1250
    from aiter.utility import dtypes

    tiles = grouped_moe_gfx1250.resolve_grouped_tiles(
        q_dtype_a=dtypes.fp4x2 if args.data_format == "a4w4" else dtypes.fp8,
        is_grouped_a4w4=args.data_format == "a4w4",
        gfx=get_gfx_runtime(),
        a1_scale_given=False,
        csv_token_count=tokens,
        split_m=None,
        model_dim=args.model_dim,
        inter_dim=args.inter_dim,
        experts=args.experts,
        topk=args.topk,
        activation=getattr(ActivationType, (args.act or "swiglu").capitalize()),
        dtype=dtypes.bf16,
        q_dtype_w=dtypes.fp4x2,
        quant_type=QuantType.per_1x32,
        ep_fused=False,
    )
    row = _default_config(args, tokens)
    row["q_dtype_a"] = str(tiles.q_dtype_a)
    if tiles.cfg_row is None:
        return row
    row.update(
        {key: value for key, value in tiles.cfg_row.items() if value not in (None, "")}
    )
    # Freeze inherited stage-2 defaults before varying stage 1.
    rename = {
        "num_buffers2": "num_buffer_stage2",
        "k_waves1": "split_k1",
        "k_waves2": "split_k2",
        "ds_first_n": "ds_first_n1",
        "mma_prio": "mma_prio1",
    }
    for name, value in tiles.tdm_kw.items():
        if name != "tiles_configured":
            row[rename.get(name, name)] = str(value)
    row.update(
        token=str(grouped_moe_gfx1250._get_padded_m(tokens)),
        topk=str(args.topk),
        model_dim=str(args.model_dim),
        inter_dim=str(args.inter_dim),
        expert=str(args.experts),
        q_dtype_a=str(tiles.q_dtype_a),
        us="0",
        tflops="0",
        bw="0",
    )
    return row


@contextmanager
def candidate_config(grouped_moe_gfx1250, row: dict):
    """Temporarily use one row, invalidating lookup results on entry and exit."""
    grouped_moe_gfx1250._find_grouped_config.cache_clear()
    grouped_moe_gfx1250._widest_grouped_tile.cache_clear()
    try:
        with mock.patch.object(
            grouped_moe_gfx1250, "_load_grouped_config_rows", return_value=[row]
        ), mock.patch.dict(os.environ, {"FLYDSL_RUNTIME_RUN_ONLY": "0"}):
            yield
    finally:
        grouped_moe_gfx1250._find_grouped_config.cache_clear()
        grouped_moe_gfx1250._widest_grouped_tile.cache_clear()
        # run_moe creates fresh weights; do not retain every trial's allocations.
        grouped_moe_gfx1250._GROUPED_WEIGHT_CACHE.clear()


def _run_process(command, directory: Path, timeout: float, env: dict):
    """Wait for a trial and reap it, including compiler subprocesses, on exit."""
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
        timed_out = False
        try:
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            # Kill descendants even if the worker already exited. Never signal
            # the parent's process group, which may hold the outer GPU lock.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Cannot reap trial PID {process.pid}; stopping tuning"
                ) from exc
    return process.returncode, timed_out


def run_candidate(case, tokens, row, directory: Path, cache: Path, timeout: float):
    """Isolate a candidate; retain diagnostics and discard failed trial state."""
    directory.mkdir()
    request = directory / "request.json"
    result = directory / "result.json"
    request.write_text(
        json.dumps({"args": vars(case), "tokens": tokens, "row": row}, indent=2)
    )
    command = [sys.executable, "-u", str(Path(__file__).resolve()), str(request)]
    passed = False
    try:
        with tempfile.TemporaryDirectory(prefix="scratch-", dir=directory) as scratch:
            env = dict(
                os.environ,
                TMPDIR=scratch,
                FLYDSL_RUNTIME_CACHE_DIR=str(cache / "flydsl"),
                AITER_FLYDSL_AOT_CACHE_DIR=str(cache / "aot"),
                PYTHONPATH=os.pathsep.join(
                    (
                        str(Path(__file__).resolve().parents[2]),
                        os.environ.get("PYTHONPATH", ""),
                    )
                ),
            )
            code, timed_out = _run_process(command, directory, timeout, env)
        if timed_out:
            return [], f"timeout after {timeout:g}s; see {directory / 'worker.log'}"
        if code:
            return [], f"worker exit {code}; see {directory / 'worker.log'}"
        try:
            metrics = json.loads(result.read_text())
        except (OSError, ValueError) as exc:
            return [], f"invalid worker result: {exc}"
        if (
            not isinstance(metrics, list)
            or len(metrics) != len(case.init_pairs)
            or not all(isinstance(entry, dict) for entry in metrics)
            or not math.isfinite(score(metrics))
        ):
            return [], "worker failed correctness or timing checks"
        passed = True
        return metrics, None
    finally:
        if not passed:
            # Only this tuning run owns these caches. Do not delete the user's
            # shared cache or reuse artifacts left by a crashed compiler.
            if cache.exists():
                shutil.rmtree(cache)
            result.unlink(missing_ok=True)


def _worker(request: Path) -> None:
    """Run the original benchmark in the disposable trial process."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    payload = json.loads(request.read_text())
    case = types.SimpleNamespace(**payload["args"])
    case.iters = 32
    os.environ["AITER_FORCE_A8W4"] = "1" if case.data_format == "a8w4" else "0"
    os.environ["FLYDSL_RUNTIME_RUN_ONLY"] = "0"
    from aiter.ops.flydsl import grouped_moe_gfx1250
    from op_tests.flydsl_tests import test_flydsl_grouped_gemm

    if case.balanced_routing:
        test_flydsl_grouped_gemm.AITER_MOE_EXPERT_BALANCE = True
    with candidate_config(grouped_moe_gfx1250, payload["row"]):
        metrics = [
            test_flydsl_grouped_gemm.run_case(case, payload["tokens"], data, scale)
            for data, scale in case.init_pairs
        ]
    test_flydsl_grouped_gemm.torch.cuda.synchronize()
    request.with_name("result.json").write_text(json.dumps(metrics))


def _validate_tuning_setup(args) -> float:
    """Reject invalid timeouts and environment overrides of candidate parameters."""
    timeout = getattr(args, "tune_timeout", DEFAULT_TIMEOUT_SECONDS)
    if not 0 < timeout <= DEFAULT_TIMEOUT_SECONDS:
        raise ValueError("--tune-timeout must be greater than 0 and at most 30 seconds")
    # These overrides would make the candidate CSV misrepresent the launched
    # kernel. Other experiment settings (e.g. fused activation) are preserved.
    overrides = [
        key
        for key in os.environ
        if key.startswith(("AITER_TDM_", "AITER_FLYDSL_PERSISTENT_WORKERS"))
        or key
        in (
            "AITER_GROUPED_A4W4_A_PRESHUFFLE",
            "AITER_GROUPED_GEMM_AS_PROLOGUE",
            "AITER_FLYDSL_MXFP4_CLUSTER_M",
            "AITER_FLYDSL_MXFP4_CLUSTER_N",
            "AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM",
            "AITER_FLYDSL_INTERLEAVED_LDS_LOAD",
        )
    ]
    if overrides:
        raise ValueError(
            f"Unset CSV tuning overrides first: {', '.join(sorted(overrides))}"
        )
    return timeout


def _prepare_output(args) -> Path:
    """Create the run directory and record its arguments and search space."""
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output = Path("moe_tuning", stamp).resolve()
    print(f"[tune] Results: {output}", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    (output / "arguments.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    (output / "candidates.json").write_text(json.dumps(SUPPORTED_PARAMS, indent=2))
    return output


def run_all(args, cases=None) -> None:
    """Tune the requested local workloads and save logs, metrics and winning CSV.

    Uses the caller's Python environment and routing, with random inputs only.
    Invalid candidates are recorded, never selected. Production CSVs are not
    modified. The outer benchmark command should be launched under gpu-lock.
    """
    from aiter.ops.flydsl import grouped_moe_gfx1250

    args.data_init = ["uniform"]
    args.scale_init = ["auto"]
    args.init_pairs = [("uniform", "auto")]
    timeout = _validate_tuning_setup(args)
    output = _prepare_output(args)
    winning_rows, summary, failures = [], [], []
    if cases is None:
        cases = ((args, tokens, None) for tokens in args.tokens)
    for index, (case, tokens, source_row) in enumerate(cases):
        case.init_pairs = args.init_pairs
        if source_row is None:
            baseline = _baseline(case, tokens)
        else:
            # Resolve this exact row, even when the CSV contains another
            # configuration for the same shape or token bucket.
            with candidate_config(grouped_moe_gfx1250, source_row):
                baseline = _baseline(case, tokens)
            baseline["token"] = source_row["token"]
        directory = output / f"case-{index:03d}-tokens-{tokens}"
        directory.mkdir()
        trial_index = 0
        initial_metrics = []

        def evaluate(row, label, directory=directory, tokens=tokens, case=case):
            nonlocal trial_index, initial_metrics
            started = time.perf_counter()
            valid, reason = is_valid(row, case.model_dim, case.inter_dim)
            record = {
                "label": label,
                "config": row,
                "rejected": reason,
            }
            metrics = []
            print(f"[tune] tokens={tokens} {label}", flush=True)
            try:
                if valid:
                    trial = directory / f"trial-{trial_index:04d}-{label}"
                    trial_index += 1
                    record["directory"] = str(trial)
                    metrics, record["rejected"] = run_candidate(
                        case, tokens, row, trial, output / "cache", timeout
                    )
            finally:
                record["elapsed_s"] = time.perf_counter() - started
                record["metrics"] = metrics
                with (directory / "trials.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                print(
                    f"[tune] tokens={tokens} {label} "
                    f"elapsed={record['elapsed_s']:.3f}s",
                    flush=True,
                )
            if record["rejected"]:
                print(f"[tune] skip {label}: {record['rejected']}", flush=True)
            if label == "initial":
                initial_metrics = metrics
            return metrics

        try:
            fallback = _default_config(case, tokens)
            fallback["token"] = baseline["token"]
            fallback["q_dtype_a"] = baseline["q_dtype_a"]
            best, _ = greedy_search(baseline, candidate_axes(), evaluate, fallback)
            # An initial configuration is only a comparison point if it ran
            # correctly. A missing/failed baseline must not block a valid winner.
            reference = (
                evaluate(baseline, "confirm-initial")
                if math.isfinite(score(initial_metrics))
                else []
            )
            final = reference if best == baseline else evaluate(best, "confirm-best")
            if math.isfinite(score(reference)) and score(final) >= score(reference) * (
                1 - MIN_GAIN
            ):
                best, final = baseline, reference
            if not math.isfinite(score(final)):
                raise _TuningError("Winner confirmation failed; see trials.jsonl")
        except _TuningError as exc:
            failures.append({"case": index, "config": baseline, "reason": str(exc)})
            (output / "failures.json").write_text(json.dumps(failures, indent=2))
            print(f"[tune] FAILED tokens={tokens}: {exc}", flush=True)
            continue
        winning_rows.append(best)
        _write_csv(output / "best.csv", winning_rows)
        for label, metrics in (("initial", reference), ("best", final)):
            for entry in metrics:
                summary.append(dict(entry, case=index, configuration=label))
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
    if not winning_rows and not failures:
        raise ValueError("No supported workload rows to tune")
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    if winning_rows:
        from op_tests.flydsl_tests.test_flydsl_grouped_gemm import summarize

        summarize(summary)
        print(f"[tune] Winning configuration: {output / 'best.csv'}", flush=True)
    if failures:
        raise RuntimeError(
            f"{len(failures)} workload(s) failed; see {output / 'failures.json'}"
        )


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
