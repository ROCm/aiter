# SPDX-License-Identifier: MIT

"""Benchmark shape-generated gfx1151 W4A16 schedules against the public selector."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import median

import flydsl
import torch
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.external_llvm import ExternalLLVMError

from aiter.ops.flydsl.gemm_mxfp4_w4a16_policy import (
    general_mxfp4_w4a16_candidates,
    rank_general_mxfp4_w4a16_candidates,
    refine_general_mxfp4_w4a16_candidates,
    schedule_features,
)
from op_tests.tuners import bench_qwen38_mxfp4_selector as checkpoint_bench
from op_tests.tuners.tune_mxfp4_w4a16 import _make_problem, _make_weights


gemm = checkpoint_bench.gemm
selector = checkpoint_bench.selector
_PROJECTIONS = {
    (34816, 5120): "gate/up", (5120, 17408): "down",
    (16384, 5120): "QKVZ", (96, 5120): "BA",
    (14336, 5120): "QKV", (5120, 6144): "out",
}
_DISCOVERY = (
    (1, 34816, 5120), (11, 96, 5120), (64, 5120, 17408),
    (657, 96, 5120), (512, 16384, 5120), (2048, 14336, 5120),
    (1, 5120, 6144), (64, 34816, 5120), (17, 5120, 6144),
    (32, 96, 5120), (128, 5120, 17408), (128, 16384, 5120),
    (657, 14336, 5120), (1024, 5120, 6144), (4096, 34816, 5120),
    (4096, 5120, 17408),
    (3, 256, 4096), (53, 256, 4096), (701, 256, 4096),
    (29, 1536, 3072), (249, 1536, 3072), (1536, 1536, 3072),
    (7, 8192, 4096), (111, 8192, 4096), (2048, 8192, 4096),
    (13, 1537, 2062), (55, 1537, 2062),
)
_HOLDOUT = (
    (5, 129, 3586), (73, 129, 3586), (767, 129, 3586),
    (7, 384, 6144), (193, 384, 6144), (1189, 384, 6144),
    (13, 3072, 2048), (83, 3072, 2048), (997, 3072, 2048),
    (11, 11008, 4096), (181, 11008, 4096), (2049, 11008, 4096),
    (13, 4093, 4102), (87, 4093, 4102), (192, 4093, 4102),
)
_OFF_GRID = (11, 41, 89, 157, 311, 657, 1301, 2703, 5503)
_BA_REFINEMENT_HOLDOUT = (1033, 1183, 1259, 1349, 1435, 1529, 1649, 1739, 1967)


def _case(text):
    try:
        shape = tuple(map(int, text.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a comma-separated M,N,K") from error
    if len(shape) != 3 or min(shape) <= 0 or shape[2] % 2:
        raise argparse.ArgumentTypeError("M and N must be positive and K must be positive and even")
    return shape


def _capture(a, out, expected, prepared, config=None, full_check=True):
    def launch():
        gemm.flydsl_gemm_mxfp4_w4a16(
            a, prepared, out=out, config=config, general_schedules=config is not None
        )

    def check():
        if not full_check:
            # Screening also checks both tails. Finalists compare every output.
            actual = out[::max(1, a.shape[0] // 17), :]
            reference = expected[::max(1, a.shape[0] // 17), :]
            torch.testing.assert_close(out[-1], expected[-1], rtol=0.016, atol=0.03125)
            torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.03125)
            return
        # Bound comparison temporaries while checking all rows of large outputs.
        rows_per_chunk = max(1, 2**21 // out.shape[1])
        for start in range(0, out.shape[0], rows_per_chunk):
            rows = slice(start, start + rows_per_chunk)
            torch.testing.assert_close(out[rows], expected[rows], rtol=0.016, atol=0.03125)

    out.fill_(float("nan"))
    launch()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    out.fill_(float("nan"))
    graph.replay()
    check()
    return graph


def _prepare(shape, checkpoint):
    _, n, k = shape
    projection = _PROJECTIONS.get((n, k))
    if projection and checkpoint:
        packed, scales = checkpoint_bench.load_weights(
            checkpoint, *checkpoint_bench.PROJECTIONS[projection]
        )
        return packed, scales, gemm.prepare_gemm_mxfp4_w4a16_weight(packed, scales)
    return _make_weights(n, k, "cuda")


def _sample(graph, replays):
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def _paired(graphs, replays, blocks):
    labels = list(graphs)
    samples = {label: [] for label in labels}
    for block in range(blocks):
        offset = (block // 2) % len(labels)
        order = labels[offset:] + labels[:offset]
        if block % 2:
            order.reverse()
        for label in order:
            samples[label].append(_sample(graphs[label], replays))
    return samples


def _read_calibration(directory):
    wmma = json.loads((directory / "wmma.json").read_text())
    copy = json.loads((directory / "copy.json").read_text())
    return {
        "bf16_tflops": max(record["effective_tflops"] for record in wmma["cases"]),
        "launch_floor_us": copy["launch_floor"]["median_us"],
        "copy": [(record["working_set_bytes"], record["effective_gbs"]) for record in copy["bandwidth"]],
    }


def _roofline(shape, config, cus, calibration, elapsed_us):
    work = 2 * math.prod(shape)
    traffic = schedule_features(shape, config, cus)["compulsory_bytes"]
    # Compare with the first measured footprint at least this large. Keep
    # cache-hot points and the DRAM regime distinct at the observed cliff.
    memory_gbs = next(
        (gbs for size, gbs in calibration["copy"] if size >= traffic),
        calibration["copy"][-1][1],
    )
    limits = {
        "launch": calibration["launch_floor_us"],
        "compute": work / (calibration["bf16_tflops"] * 1e6),
        "memory": traffic / (memory_gbs * 1000),
    }
    bound = max(limits, key=limits.get)
    return {
        "useful_tflops": work / (elapsed_us * 1e6),
        "logical_gbs": traffic / (elapsed_us * 1000),
        "reference_us": limits,
        "bound": bound,
        "efficiency": limits[bound] / elapsed_us,
    }


def _candidates(shape, cus, args):
    cached = None
    if args.refine:
        path = args.refine / ("-".join(map(str, shape)) + ".json")
        if path.is_file():
            cached = json.loads(path.read_text())
    if cached:
        old = sorted(
            (trial for label, trial in cached["finalists"].items() if label != "shipped"),
            key=lambda trial: trial["paired_ratio"],
        )
        centers = [selector.MXFP4W4A16Config(**trial["config"]) for trial in old[:3]]
        candidates = refine_general_mxfp4_w4a16_candidates(shape, cus, centers, args.candidates)
    else:
        candidates = general_mxfp4_w4a16_candidates(shape, cus, args.candidates)
    if args.model:
        candidates = rank_general_mxfp4_w4a16_candidates(shape, cus, candidates, args.model)
    return candidates


@torch.inference_mode()
def _measure(shape, weights, scales, prepared, args, arch, cus, calibration):
    a, out, expected = _make_problem(shape, "cuda", weights, scales)
    baseline = selector.select_mxfp4_w4a16_config(arch, *shape, cus)
    baseline_graph = _capture(a, out, expected, prepared)
    _sample(baseline_graph, 3)
    base_us = _sample(baseline_graph, 3)
    screen_replays = max(1, min(12, math.ceil(3000 / base_us)))
    candidates = _candidates(shape, cus, args)
    candidates = candidates[:args.measure_top]
    screen = []
    for index, config in enumerate(candidates):
        features = schedule_features(shape, config, cus)
        trial = {"index": index, "config": asdict(config), "features": features}
        try:
            g = _capture(a, out, expected, prepared, config, full_check=False)
            # The first timed replay after capture can include a clock ramp
            # or graph initialization. Prime before collecting screen samples.
            _sample(g, screen_replays)
            if getattr(args, "paired_screening", False):
                paired = _paired(
                    {"shipped": baseline_graph, "candidate": g},
                    screen_replays, args.screen_blocks,
                )
                trial["samples_us"] = paired["candidate"]
                trial["paired_ratio"] = median(
                    t / b for t, b in zip(paired["candidate"], paired["shipped"])
                )
            else:
                trial["samples_us"] = [_sample(g, screen_replays) for _ in range(args.screen_blocks)]
            trial["median_us"] = median(trial["samples_us"])
            del g
        except (AssertionError, DSLCompileError, ExternalLLVMError, RuntimeError, ValueError) as error:
            trial["error"] = str(error)
        screen.append(trial)
        if args.verbose:
            print(shape, index, trial.get("median_us", trial.get("error", "").splitlines()[:1]), flush=True)

    available = sorted(
        (trial for trial in screen if "median_us" in trial),
        key=lambda trial: trial.get("paired_ratio", trial["median_us"]),
    )
    graphs = {"shipped": baseline_graph}
    configs = {"shipped": baseline}
    # Include rank zero even when the cost model's choice missed the measured finalists.
    finalist_indices = dict.fromkeys(
        [trial["index"] for trial in available[:args.finalists]]
        + ([0] if available and "median_us" in screen[0] else [])
    )
    for index in finalist_indices:
        key = f"general_{index}"
        try:
            configs[key] = candidates[index]
            graphs[key] = _capture(a, out, expected, prepared, candidates[index])
        except (AssertionError, DSLCompileError, ExternalLLVMError, RuntimeError, ValueError) as error:
            screen[index]["finalist_error"] = str(error)
            del configs[key]
    competition = _paired(graphs, max(1, min(12, math.ceil(7000 / base_us))), args.blocks)
    timings = {
        label: {
            "config": asdict(configs[label]),
            "samples_us": samples,
            "median_us": median(samples),
            "paired_ratio": median(t / b for t, b in zip(samples, competition["shipped"])),
            "roofline": _roofline(shape, configs[label], cus, calibration, median(samples)),
        }
        for label, samples in competition.items()
    }
    return {
        "shape": shape, "architecture": arch, "cu_count": cus,
        "projection": _PROJECTIONS.get(shape[1:]),
        "data": "checkpoint" if shape[1:] in _PROJECTIONS and args.checkpoint else "synthetic",
        "flydsl": flydsl.__version__, "torch": torch.__version__, "rocm": torch.version.hip,
        "candidate_limit": args.candidates, "measure_top": args.measure_top,
        "blocks": args.blocks, "calibration": calibration,
        "model_sha256": args.model_sha256,
        "refined_from": str(args.refine) if args.refine else None,
        "screening": screen, "finalists": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Frozen shape-feature ranker JSON")
    parser.add_argument("--refine", type=Path, help="Benchmark results with general candidates to refine")
    parser.add_argument("--suite", choices=("discovery", "holdout", "qwen"), default="discovery")
    parser.add_argument("--case", type=_case, nargs="+")
    parser.add_argument("--candidates", type=int, default=18)
    parser.add_argument("--measure-top", type=int, help="Time only this many ranked candidates")
    parser.add_argument("--screen-blocks", type=int, default=3)
    parser.add_argument("--paired-screening", action="store_true", help="Pair each screening sample with the shipped graph")
    parser.add_argument("--finalists", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if min(args.candidates, args.screen_blocks, args.finalists, args.blocks) < 1:
        parser.error("Candidate and replay counts must be positive")
    if args.measure_top is not None and args.measure_top < 1:
        parser.error("--measure-top must be positive")
    args.model_sha256 = None
    if args.model:
        raw = args.model.read_bytes()
        args.model_sha256 = hashlib.sha256(raw).hexdigest()
        args.model = json.loads(raw)
    arch = gemm.get_gfx_runtime_for_device(torch.device("cuda", 0))
    cus = gemm.get_cu_num_device(0)
    if arch != "gfx1151":
        raise RuntimeError(f"Expected gfx1151, found {arch}")
    calibration = _read_calibration(args.calibration)
    if args.case:
        shapes = args.case
    elif args.suite == "qwen":
        shapes = []
        for n, k in _PROJECTIONS:
            sizes = set(selector._read_tuned_configs(arch, n, k)) | set(_OFF_GRID)
            if _PROJECTIONS[n, k] == "BA":
                sizes.update(_BA_REFINEMENT_HOLDOUT)
            shapes.extend((m, n, k) for m in sorted(sizes))
    else:
        shapes = _DISCOVERY if args.suite == "discovery" else _HOLDOUT
    args.output.mkdir(parents=True, exist_ok=True)
    data_key = None
    for shape in shapes:
        m, n, k = shape
        path = args.output / f"{m}-{n}-{k}.json"
        if path.exists():
            continue
        if (n, k) != data_key:
            weights, scales, prepared = _prepare(shape, args.checkpoint)
            data_key = (n, k)
        record = _measure(shape, weights, scales, prepared, args, arch, cus, calibration)
        path.with_suffix(".tmp").write_text(json.dumps(record, indent=2) + "\n")
        path.with_suffix(".tmp").replace(path)
        winner = min(record["finalists"], key=lambda label: record["finalists"][label]["paired_ratio"])
        print(shape, winner, {
            label: (round(result["median_us"], 2), round(result["roofline"]["efficiency"], 3))
            for label, result in record["finalists"].items()
        }, flush=True)


if __name__ == "__main__":
    main()
