# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Search-tune the FlyDSL A16W16 GEMM (gfx950 base path) with tuning_search.

Worked example for the ``kernel-family-authoring`` skill. The family's own
validator is the search space's ``is_valid``; ``check`` grades the way
``test_flydsl_hgemm.py`` does and runs before any timing; ``measure`` replays
a CUDA graph with the caches flushed outside the timed bracket, and
``measure_batch`` interleaves the configs' reps in shuffled order.

    FLYDSL_GPU_ARCH=gfx950 python op_tests/tune_flydsl_gemm_a16w16.py --dry-run
    # compile split: list the candidates (short device query), compile them on the
    # CPU, then lease the GPU for the measurement only
    gpuq --num-gpus=1 --time=1m python op_tests/tune_flydsl_gemm_a16w16.py \
        --dump-candidates <dir>/candidates.json -p 256x4096x4096 1024x4096x4096
    HIP_VISIBLE_DEVICES="" python op_tests/tune_flydsl_gemm_a16w16.py \
        --prebuild --candidates <dir>/candidates.json
    gpuq --num-gpus=1 --time=<dur> python op_tests/tune_flydsl_gemm_a16w16.py \
        -p 256x4096x4096 --strategy exhaustive --budget 3800 --out-dir <dir>/run
    # held-out check of a winner on fresh inputs, against the tuned row of each shape
    gpuq --num-gpus=1 --time=<dur> python op_tests/tune_flydsl_gemm_a16w16.py \
        --verify-config <dir>/winner.json --verify-out <dir>/verify.json \
        -p 128x4096x4096 512x4096x4096 1024x4096x4096 --input-seed 1 --reps 40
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


def padded_m_mirror(M, N, K, gl):
    """Python mirror of ``getPaddedM`` in csrc/py_itfs_cu/gemm_common.cu.

    The C++ op needs its JIT module (module_gemm_common), which does not link on
    this host, so the lookup uses this copy. Checked against the source.
    """
    if gl == 0:
        if 0 < M < 16:
            p = 1
            while p < M:
                p *= 2
            return p
        if M <= 256:
            return (M + 15) // 16 * 16
        if M <= 1024:
            return (M + 31) // 32 * 32
        if M <= 4096:
            return (M + 63) // 64 * 64
        return (M + 127) // 128 * 128
    if gl == 1:
        if M > 8192 and N > 4096:
            return 8192
        p = 1
        while p < M:
            p *= 2
        return p
    return M


def production_config(m, n, k):
    """The row the runtime serves for (m, n, k) on gfx950, from the merged production table.

    Runs the runtime's exact-match lookup with :func:`padded_m_mirror` in place of
    the padded-M op. For an M with no row of its own, this is the row of the
    padded M.
    """
    import torch

    import aiter.tuned_gemm as tuned
    from aiter.ops.flydsl.gemm_kernels import get_flydsl_hgemm_kernel_params

    saved = tuned.get_padded_m
    tuned.get_padded_m = padded_m_mirror
    try:
        row = tuned.get_GEMM_A16W16_tuned_config(
            m,
            n,
            k,
            False,
            str(torch.bfloat16),
            str(torch.bfloat16),
            False,
            False,
            gfx="gfx950",
            cu_num=256,
        )
    finally:
        tuned.get_padded_m = saved
    if row is None or row["libtype"] != "flydsl":
        raise SystemExit(f"{m}x{n}x{k}: production does not serve a FlyDSL row")
    params = get_flydsl_hgemm_kernel_params(row["kernelName"])
    return {name: params[name] for name in KNOBS}


def baseline_config(m, n, k, which):
    """The configuration to beat: the op test's tuned tile for (m, n, k), else the defaults.

    The tuned tile is the row of test_flydsl_hgemm._TUNED for the problem. That table is
    not the dispatcher's pick. ``production`` instead returns the row the runtime serves
    (see :func:`production_config`). That module is importable because this script's
    directory is on sys.path.
    """
    if which == "production":
        return production_config(m, n, k)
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


# The knobs of the configuration, in the order the driver searches them.
KNOBS = (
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
    "k_stagger",
    "b_non_temporal",
)


def production_rows(m, n, k):
    """The FT/HTI candidates of production's enumerator, as KNOBS dicts.

    Ring, split-K ring, band and skinny candidates carry a ``policy`` key and run
    other kernels, so they are left out. Any other extra field is an error: it
    would be a lever this driver does not search.
    """
    from aiter.ops.flydsl.gemm_a16w16_policy import get_flydsl_a16w16_configs

    rows = {}
    for cfg in get_flydsl_a16w16_configs(
        m, n, k, torch.bfloat16, torch.bfloat16, False
    ):
        if "policy" in cfg:
            continue
        extra = set(cfg) - set(KNOBS)
        if extra:
            raise ValueError(f"unexpected candidate fields {sorted(extra)}")
        row = {name: cfg.get(name, DEFAULT[name]) for name in KNOBS}
        rows[tuple(row[name] for name in KNOBS)] = row
    return list(rows.values())


def make_production_space(m, n, k):
    """Exactly the candidates production's enumerator emits for the problem."""
    rows = production_rows(m, n, k)
    keys = {tuple(row[name] for name in KNOBS) for row in rows}
    params = tuple(
        (
            Param.boolean(name)
            if isinstance(DEFAULT[name], bool)
            else Param.ordinal(name, sorted({row[name] for row in rows}))
        )
        for name in KNOBS
    )

    def is_valid(config):
        return tuple(config[name] for name in KNOBS) in keys and (
            make_gemm_a16w16_param_and_validate(m, n, k, _validator_kwargs(config))
            is not None
        )

    return SearchSpace(params, is_valid=is_valid, name=f"gemm_a16w16_prod_{m}x{n}x{k}")


SPACES = {"driver": make_space, "production": make_production_space}


def encode_baseline(space, config):
    """The baseline as a point of the space, or None if the space does not contain it."""
    try:
        point = space.encode(config)
    except (KeyError, ValueError, TypeError):
        return None
    return point if space.valid(point) else None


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
    def __init__(self, m, n, k, seed=SEED):
        self.m, self.n, self.k = m, n, k
        gen = torch.Generator(device="cuda").manual_seed(seed)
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


def build_environment(which, space_name):
    """Build IDs that enter the cache fingerprint: kernel source, baseline policy, space."""
    policy = "default-kwargs"
    if which == "tuned":
        import test_flydsl_hgemm

        policy = f"op-test-tuned-table:{_file_id(test_flydsl_hgemm.__file__)}"
    elif which == "production":
        policy = "merged-production-table"
    return {
        "kernel_source": _file_id(kernel_module.__file__),
        "dispatch_policy": policy,
        "search_space": space_name,
    }


def parse_problem(text):
    m, n, k = (int(v) for v in text.lower().split("x"))
    return m, n, k


def dry_run(problems, which, space_name):
    """CPU only: size and validity of the space, and whether it holds the baseline."""
    for m, n, k in problems:
        space = SPACES[space_name](m, n, k)
        base_ok = encode_baseline(space, baseline_config(m, n, k, which)) is not None
        if space_name == "production":
            rows = production_rows(m, n, k)
            valid = sum(space.valid(space.encode(row)) for row in rows)
            print(
                f"{m}x{n}x{k}: {valid} production candidates; baseline in set: {base_ok}"
            )
            continue
        total = space.size()
        valid = sum(1 for g in space.enumerate() if space.valid(g))
        print(f"{m}x{n}x{k}: {valid} valid of {total}; baseline valid: {base_ok}")


def dump_candidates(problems, path):
    """Write the production candidates of each problem to JSON (a short device-property query)."""
    rows = {f"{m}x{n}x{k}": production_rows(m, n, k) for m, n, k in problems}
    Path(path).write_text(json.dumps(rows, indent=1))
    print({key: len(value) for key, value in rows.items()})


def prebuild(rows_by_problem):
    """CPU only: compile the launches of the candidates into the AOT cache.

    Runs the real host code under :func:`aiter.aot.flydsl.dry_run.dry_run` on
    FakeTensors, so nothing reaches the GPU. The measurement run then loads the
    entries instead of compiling them. Covers the search's problem shape and
    the edge shape of ``check``, which uses the same kernels.
    """
    from aiter.aot.flydsl.dry_run import dry_run

    for key, rows in rows_by_problem.items():
        m, n, k = (int(v) for v in key.split("x"))
        built = failed = 0
        with dry_run("gfx950", 256, python_ops=True):
            w = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
            b = w.t()
            for rows_m in (m, EDGE_M):
                a = torch.empty((rows_m, k), dtype=torch.bfloat16, device="cuda")
                out = torch.empty((rows_m, n), dtype=torch.bfloat16, device="cuda")
                for row in rows:
                    try:
                        gemm_a16w16(a, b, out=out, user_kwargs=dict(row))
                        built += 1
                    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
                        failed += 1
                        print(f"  failed {row}: {type(exc).__name__}: {str(exc)[:200]}")
        print(f"{m}x{n}x{k}: {built} launches prebuilt, {failed} failed")


def verify(config, shapes, input_seed, reps, warmup, out_path, which="tuned"):
    """Held-out check of one configuration against the baseline of each shape.

    ``which`` names the baseline (see :func:`baseline_config`). Fresh inputs from
    ``input_seed``. Both configs are compiled and checked first (their entries are
    prebuilt on the CPU), then their reps are interleaved in shuffled order, as in
    the search. The paired test asks whether the winner is faster: positive
    differences are baseline minus winner.
    """
    import statistics

    from aiter.utility.tuning_search.stats import paired_t_greater
    from aiter.utility.tuning_search.trial import Fidelity

    fidelity = Fidelity(name="verify", reps=reps, warmup=warmup)
    environment = build_environment(which, "production")
    report = {}
    for m, n, k in shapes:
        base = baseline_config(m, n, k, which)
        for label, cfg in (("winner", config), (which, base)):
            if (
                make_gemm_a16w16_param_and_validate(m, n, k, _validator_kwargs(cfg))
                is None
            ):
                raise SystemExit(f"{label} is not valid at {m}x{n}x{k}")
        problem = Problem(m, n, k, seed=input_seed)
        backend = make_backend(problem, input_seed, environment)
        items = {}
        for label, cfg in (("winner", config), (which, base)):
            key = json.dumps(sorted(cfg.items()))
            outcome = backend.compile(cfg, key)
            if not outcome.ok:
                raise SystemExit(
                    f"{label} did not compile at {m}x{n}x{k}: {outcome.detail}"
                )
            ok, why = backend.check(cfg, key, outcome.artifact)
            if not ok:
                raise SystemExit(f"{label} failed the check at {m}x{n}x{k}: {why}")
            items[label] = (cfg, key, outcome.artifact)
        win, tun = backend.measure_batch([items["winner"], items[which]], fidelity)
        diffs = [t - w for t, w in zip(tun, win)]
        row = {
            "winner_median_ms": statistics.median(win),
            "baseline": which,
            "baseline_median_ms": statistics.median(tun),
            "speedup": statistics.median(tun) / statistics.median(win),
            "p_value": paired_t_greater(diffs),
            "reps": reps,
            "input_seed": input_seed,
        }
        report[f"{m}x{n}x{k}"] = row
        print(
            f"{m}x{n}x{k} seed {input_seed}: winner {row['winner_median_ms']:.4f} ms, "
            f"{which} {row['baseline_median_ms']:.4f} ms, speedup {row['speedup']:.3f}, "
            f"p={row['p_value']:.4g}"
        )
    Path(out_path).write_text(json.dumps(report, indent=2))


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
    ap.add_argument(
        "--baseline", choices=("tuned", "default", "production"), default="tuned"
    )
    ap.add_argument(
        "--space",
        choices=tuple(SPACES),
        default="production",
        help="production: the candidates of get_flydsl_a16w16_configs; driver: the wider grid",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument(
        "--dump-candidates", metavar="PATH", help="write production candidates to JSON"
    )
    ap.add_argument(
        "--prebuild",
        action="store_true",
        help="CPU only: compile the candidates in --candidates into the AOT cache",
    )
    ap.add_argument(
        "--candidates", metavar="PATH", help="candidates JSON for --prebuild"
    )
    ap.add_argument(
        "--verify-config", metavar="PATH", help="winner config JSON to verify"
    )
    ap.add_argument(
        "--verify-out", metavar="PATH", help="where --verify-config writes its report"
    )
    ap.add_argument("--input-seed", type=int, default=1)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args(argv)
    problems = [parse_problem(p) for p in args.problem]
    if args.dry_run:
        return dry_run(problems, args.baseline, args.space)
    if args.self_test:
        return self_test()
    if args.verify_config:
        winner = json.loads(Path(args.verify_config).read_text())
        return verify(
            winner,
            problems,
            args.input_seed,
            args.reps,
            args.warmup,
            args.verify_out or "verify.json",
            which=args.baseline,
        )
    if args.dump_candidates:
        return dump_candidates(problems, args.dump_candidates)
    if args.prebuild:
        if not args.candidates:
            raise SystemExit("--prebuild needs --candidates (from --dump-candidates)")
        return prebuild(json.loads(Path(args.candidates).read_text()))
    out_root = Path(args.out_dir)
    environment = build_environment(args.baseline, args.space)
    for m, n, k in problems:
        space = SPACES[args.space](m, n, k)
        problem = Problem(m, n, k)
        out_dir = out_root / f"{m}x{n}x{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        baseline = encode_baseline(space, baseline_config(m, n, k, args.baseline))
        result = tune(
            space,
            make_backend(problem, args.seed, environment),
            strategy=args.strategy,
            budget=Budget(evaluations=args.budget),
            seed=args.seed,
            baseline=baseline,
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
