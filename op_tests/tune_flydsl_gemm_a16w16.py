# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Search-tune the FlyDSL A16W16 GEMM (gfx950 base path) with tuning_search.

Worked example for the ``kernel-family-authoring`` skill. The family's own
validator is the search space's ``is_valid``; ``check`` grades the way
``test_flydsl_hgemm.py`` does and runs before any timing; ``measure`` replays
a CUDA graph with the caches flushed outside the timed bracket, and
``measure_batch`` interleaves the configs' reps in shuffled order.

    FLYDSL_GPU_ARCH=gfx950 python op_tests/tune_flydsl_gemm_a16w16.py --dry-run
    gpuq --num-gpus=1 --time=<dur> python op_tests/tune_flydsl_gemm_a16w16.py \
        -p 4096x4096x4096 --budget 32 --strategy hill
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as kernel_module
from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import (
    GEMM_A16W16_DTYPE_BF16,
    gemm_a16w16,
    make_gemm_a16w16_param_and_validate,
)
from aiter.utility.tuning_search import (
    Budget,
    CallableBackend,
    CompileOutcome,
    Param,
    SearchSpace,
    tune,
)

SEED = 0
EDGE_M = 37  # odd, below every tile: exercises the masked M tail
FLUSH_BYTES = 512 * 2**20  # larger than the last-level cache
# The defaults of gemm_a16w16(): the baseline to beat. A production run would
# use the tuned dispatcher's pick for each problem instead.
DEFAULT = {
    "block_m": 256,
    "block_n": 256,
    "block_k": 64,
    "stages": 2,
    "m_waves": 2,
    "n_waves": 4,
    "k_waves": 1,
    "split_k": 1,
    "group_m": 0,
    "use_half_tile_interleaved": True,
    "k_stagger": 0,
    "b_non_temporal": False,
}


def baseline_config(m, n, k, which):
    """The configuration to beat: the op test's tuned tile for (m, n, k), else the defaults.

    The tuned tile is the row of test_flydsl_hgemm._TUNED for the problem, a stand-in
    for the dispatcher's pick (production serves its tuned CSV rows). That module is
    importable because this script's directory is on sys.path.
    """
    config = dict(DEFAULT)
    if which == "tuned":
        from test_flydsl_hgemm import _TUNED

        for row in _TUNED:
            if tuple(row[:3]) == (m, n, k):
                names = (
                    "block_m",
                    "block_n",
                    "block_k",
                    "stages",
                    "split_k",
                    "m_waves",
                    "n_waves",
                    "k_waves",
                    "group_m",
                    "use_half_tile_interleaved",
                )
                config.update(zip(names, row[3:]))
                break
    return config


def _validator_kwargs(config):
    return dict(
        config,
        in_dtype_id=GEMM_A16W16_DTYPE_BF16,
        out_dtype_id=GEMM_A16W16_DTYPE_BF16,
        a_is_transposed=False,
        b_is_transposed=True,
        has_bias=False,
    )


def make_space(m, n, k):
    """Parameter levers plus one structural lever (the kernel implementation)."""
    params = (
        Param.ordinal("block_m", (64, 128, 256)),
        Param.ordinal("block_n", (64, 128, 256)),
        Param.ordinal("block_k", (64, 128)),
        Param.ordinal("stages", (2, 3, 4)),
        Param.ordinal("m_waves", (1, 2, 4)),
        Param.ordinal("n_waves", (1, 2, 4)),
        Param.ordinal("k_waves", (1, 2)),
        Param.ordinal("split_k", (1, 2, 4)),
        Param.ordinal("group_m", (0, 4, 8)),
        Param.boolean("use_half_tile_interleaved"),  # structural: picks the kernel
        Param.ordinal("k_stagger", (0, 1, 2)),
        Param.boolean("b_non_temporal"),
    )

    def is_valid(config):
        return (
            make_gemm_a16w16_param_and_validate(m, n, k, _validator_kwargs(config))
            is not None
        )

    return SearchSpace(params, is_valid=is_valid, name=f"gemm_a16w16_{m}x{n}x{k}")


def tolerance(k, split_k, k_waves):
    """The bf16 rule of test_flydsl_hgemm._atol_rtol."""
    return 2e-1 * (k / 8192) ** 0.5 * split_k * k_waves, 2e-1


def grade(out, ref, k, split_k, k_waves):
    """(ok, why). The elementwise rule is loose, so a relative-norm gate backs it."""
    if not torch.isfinite(out.float()).all():
        return False, "non-finite output"
    atol, rtol = tolerance(k, split_k, k_waves)
    if not torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol):
        return False, "outside the op-test tolerance"
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    if rel > 1e-2:
        return False, f"relative error {rel:.3g} above 1e-2"
    return True, ""


class Problem:
    def __init__(self, m, n, k):
        self.m, self.n, self.k = m, n, k
        gen = torch.Generator(device="cuda").manual_seed(SEED)
        self.w = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
        self.w.uniform_(-1, 1, generator=gen)
        self.cases = []
        for rows in (m, EDGE_M):
            a = torch.empty((rows, k), dtype=torch.bfloat16, device="cuda")
            a.uniform_(-1, 1, generator=gen)
            self.cases.append((a, torch.matmul(a, self.w.t())))
        self.b = self.w.t()  # layout "nt": B^T, column-major


def make_backend(problem, seed, environment):
    m, n, k = problem.m, problem.n, problem.k
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rng = random.Random(seed)
    a_main = problem.cases[0][0]

    def compile_(config, key):
        if (
            make_gemm_a16w16_param_and_validate(m, n, k, _validator_kwargs(config))
            is None
        ):
            return CompileOutcome(False, detail="validator rejected")
        try:
            out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            gemm_a16w16(a_main, problem.b, out=out, user_kwargs=dict(config))
            torch.cuda.synchronize()  # the eager call compiles outside the capture
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gemm_a16w16(a_main, problem.b, out=out, user_kwargs=dict(config))
        except Exception as exc:  # noqa: BLE001 - recorded as a compile failure
            return CompileOutcome(False, detail=f"{type(exc).__name__}: {exc}"[:300])
        # No resources: this driver does not read spill or scratch counts.
        return CompileOutcome(True, artifact=graph)

    def check(config, key, artifact):
        for a, ref in problem.cases:
            out = torch.full(
                (a.shape[0], n), float("nan"), dtype=a.dtype, device="cuda"
            )
            gemm_a16w16(a, problem.b, out=out, user_kwargs=dict(config))
            torch.cuda.synchronize()
            ok, why = grade(out, ref, k, config["split_k"], config["k_waves"])
            if not ok:
                return False, f"m={a.shape[0]}: {why}"
        return True, ""

    def measure_batch(items, fidelity):
        samples = [[] for _ in items]
        for _ in range(fidelity.warmup):
            for _, _, graph in items:
                graph.replay()
        torch.cuda.synchronize()
        order = list(range(len(items)))
        for _ in range(fidelity.reps):
            rng.shuffle(order)
            for i in order:
                flush.zero_()  # outside the timed bracket
                start.record()
                items[i][2].replay()
                end.record()
                end.synchronize()
                samples[i].append(start.elapsed_time(end))  # ms
        return samples

    def measure(config, key, artifact, fidelity):
        return measure_batch([(config, key, artifact)], fidelity)[0]

    return CallableBackend(
        compile_,
        check,
        measure,
        measure_batch,
        environment=environment,
    )


def _file_id(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def build_environment(which):
    """Build IDs that enter the cache fingerprint: kernel source and baseline policy."""
    policy = "default-kwargs"
    if which == "tuned":
        import test_flydsl_hgemm

        policy = f"op-test-tuned-table:{_file_id(test_flydsl_hgemm.__file__)}"
    return {
        "kernel_source": _file_id(kernel_module.__file__),
        "dispatch_policy": policy,
    }


def parse_problem(text):
    m, n, k = (int(v) for v in text.lower().split("x"))
    return m, n, k


def dry_run(problems, which):
    """CPU only: size and validity of the space, and the baseline's validity."""
    for m, n, k in problems:
        space = make_space(m, n, k)
        total = space.size()
        valid = sum(1 for g in space.enumerate() if space.valid(g))
        base_ok = space.valid(space.encode(baseline_config(m, n, k, which)))
        print(f"{m}x{n}x{k}: {valid} valid of {total}; baseline valid: {base_ok}")


def self_test():
    """Planted faults in the output: each must be rejected by the grader."""
    m, n, k = 1024, 1024, 1024
    problem = Problem(m, n, k)
    a, ref = problem.cases[0]
    out = gemm_a16w16(a, problem.b, user_kwargs=dict(DEFAULT))
    torch.cuda.synchronize()
    assert grade(out, ref, k, 1, 1)[0], "a correct output was rejected"

    def zeroed_tile(o):
        o[:128, :128].zero_()
        return o

    faults = {
        "nan": lambda o: o.index_fill_(
            0, torch.tensor([3], device=o.device), float("nan")
        ),
        "zeroed tile": zeroed_tile,
        "constant offset": lambda o: o.add_(0.5),
        "dropped partial sum": lambda o: o.mul_(0.97),
    }
    for name, fault in faults.items():
        bad = fault(out.clone())
        ok, why = grade(bad, ref, k, 1, 1)
        print(f"fault {name!r}: {'MISSED' if ok else 'caught'} {why}")
        assert not ok, f"fault {name!r} was not caught"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-p", "--problem", nargs="+", default=["4096x4096x4096"])
    ap.add_argument("--strategy", default="hill")
    ap.add_argument("--budget", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="op_tests/dump_data/tuning/flydsl_gemm_a16w16")
    ap.add_argument("--baseline", choices=("tuned", "default"), default="tuned")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    problems = [parse_problem(p) for p in args.problem]
    if args.dry_run:
        return dry_run(problems, args.baseline)
    if args.self_test:
        return self_test()
    out_root = Path(args.out_dir)
    environment = build_environment(args.baseline)
    for m, n, k in problems:
        space = make_space(m, n, k)
        problem = Problem(m, n, k)
        out_dir = out_root / f"{m}x{n}x{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        baseline = space.encode(baseline_config(m, n, k, args.baseline))
        result = tune(
            space,
            make_backend(problem, args.seed, environment),
            strategy=args.strategy,
            budget=Budget(evaluations=args.budget),
            seed=args.seed,
            baseline=baseline if space.valid(baseline) else None,
            trace=out_dir / "trace.jsonl",
            checkpoint=out_dir / "checkpoint.json",
            cache_path=out_dir / "cache.json",
            environment=environment,
        )
        summary = result.summary()
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str)
        )
        confirmed = summary["confirmed"]
        print(f"{m}x{n}x{k}: best {summary['best_value']} ms  {summary['best_config']}")
        print(
            f"  vs {args.baseline} baseline: speedup {confirmed.get('speedup')}, "
            f"p={confirmed.get('p_value')}, {confirmed.get('skipped', '')}"
        )


if __name__ == "__main__":
    sys.exit(main())
