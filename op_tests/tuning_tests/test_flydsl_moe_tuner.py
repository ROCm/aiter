# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU checks for coordinate tuning; GPU accuracy stays in the grouped MoE test."""

import contextlib
import functools
import io
import json
import math
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from op_tests.flydsl_tests import moe_tuner


def metrics(gemm1=10.0, gemm2=10.0, passed=True):
    return [{"gemm1_us": gemm1, "gemm2_us": gemm2, "pass": passed}]


class TrialProcessTest(unittest.TestCase):
    def test_worker_reuses_benchmark_and_preserves_routing_and_initializations(self):
        import torch

        device = torch.get_default_device()
        try:
            from op_tests.flydsl_tests import test_flydsl_grouped_gemm as benchmark
        finally:
            torch.set_default_device(device)
        payload = {
            "args": {
                "data_format": "a8w4",
                "scenario": "tune",
                "balanced_routing": True,
                "init_pairs": [["constant", "constant"], ["uniform", "auto"]],
                "seed": 42,
            },
            "tokens": 8,
            "row": {"tile_m": "32"},
        }
        with tempfile.TemporaryDirectory() as directory:
            request = Path(directory) / "request.json"
            request.write_text(json.dumps(payload))
            with (
                mock.patch.dict(os.environ),
                mock.patch.object(moe_tuner.resource, "setrlimit"),
                mock.patch.object(
                    moe_tuner, "candidate_config", return_value=contextlib.nullcontext()
                ) as config,
                mock.patch.object(benchmark, "AITER_MOE_EXPERT_BALANCE", False),
                mock.patch.object(benchmark.torch.cuda, "synchronize") as synchronize,
                mock.patch.object(
                    benchmark, "run_case", return_value=metrics()[0]
                ) as run,
            ):
                moe_tuner._worker(request)
                self.assertTrue(benchmark.AITER_MOE_EXPERT_BALANCE)
                self.assertEqual(os.environ["AITER_FORCE_A8W4"], "1")
                self.assertEqual(config.call_args.args[1], payload["row"])
                self.assertEqual(
                    [call.args[1:] for call in run.call_args_list],
                    [(8, "constant", "constant"), (8, "uniform", "auto")],
                )
                self.assertEqual(run.call_args.args[0].seed, 42)
                synchronize.assert_called_once()
            self.assertEqual(
                json.loads(request.with_name("result.json").read_text()), metrics() * 2
            )
            self.assertFalse(request.with_name("result.tmp").exists())

    def run_trial(self, root, name, program, timeout=5):
        directory = root / name
        case = types.SimpleNamespace(init_pairs=[("constant", "constant")])
        run_process = moe_tuner._run_process

        def launch(command, directory, timeout, env):
            return run_process(
                [sys.executable, "-u", "-c", program, str(directory)],
                directory,
                timeout,
                env,
            )

        with mock.patch.object(moe_tuner, "_run_process", side_effect=launch):
            return moe_tuner.run_candidate(
                case, 8, {"tile_m": "32"}, directory, root / "cache", timeout
            )

    def test_success_preserves_metrics_and_isolates_environment(self):
        program = """
import json, os, sys
from pathlib import Path
directory = Path(sys.argv[1])
request = json.loads((directory / 'request.json').read_text())
assert request['tokens'] == 8 and request['row']['tile_m'] == '32'
cache = Path(os.environ['FLYDSL_RUNTIME_CACHE_DIR'])
cache.mkdir(parents=True)
(cache / 'completed').write_text('compiled')
(directory / 'pid').write_text(str(os.getpid()))
(directory / 'result.json').write_text(
    '[{"pass": true, "gemm1_us": 10, "gemm2_us": 10}]')
print('worker completed')
"""
        original_env = dict(os.environ)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, reason = self.run_trial(root, "success", program)
            self.assertEqual(result, metrics())
            self.assertIsNone(reason)
            self.assertTrue((root / "cache/flydsl/completed").exists())
            self.assertNotEqual(int((root / "success/pid").read_text()), os.getpid())
            self.assertIn("worker completed", (root / "success/worker.log").read_text())
            self.assertFalse(list((root / "success").glob("scratch-*")))
        self.assertEqual(dict(os.environ), original_env)

    def test_failures_discard_partial_results_and_cache_then_next_trial_runs(self):
        prefix = """
import os, signal, sys, time
from pathlib import Path
directory = Path(sys.argv[1])
cache = Path(os.environ['FLYDSL_RUNTIME_CACHE_DIR'])
cache.mkdir(parents=True)
(cache / 'partial').write_text('incomplete')
(directory / 'pid').write_text(str(os.getpid()))
(directory / 'result.json').write_text(
    '[{"pass": true, "gemm1_us": 1, "gemm2_us": 1}]')
"""
        failures = [
            ("exception", "raise RuntimeError('compiler failed')", "worker exit 1"),
            ("signal", "os.kill(os.getpid(), signal.SIGKILL)", "worker exit -9"),
            ("timeout", "time.sleep(60)", "timeout after"),
            (
                "missing",
                "(directory / 'result.json').unlink()",
                "invalid worker result",
            ),
            (
                "incorrect",
                "(directory / 'result.json').write_text('[{\"pass\": false}]')",
                "correctness or timing",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, action, expected in failures:
                with self.subTest(name=name):
                    result, reason = self.run_trial(root, name, prefix + action, 0.5)
                    self.assertEqual(result, [])
                    self.assertIn(expected, reason)
                    self.assertFalse((root / "cache").exists())
                    self.assertFalse((root / name / "result.json").exists())
                    self.assertTrue((root / name / "request.json").exists())
                    self.assertFalse(list((root / name).glob("scratch-*")))
                    pid = int((root / name / "pid").read_text())
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
            result, reason = self.run_trial(root, "recovered", prefix)
            self.assertIsNone(reason)
            self.assertEqual(result, metrics(1, 1))

    def test_timeout_kills_compiler_descendants(self):
        program = """
import os, sys, time
from pathlib import Path
child = os.fork()
if child == 0:
    time.sleep(60)
else:
    (Path(sys.argv[1]) / 'child.pid').write_text(str(child))
    time.sleep(60)
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, reason = self.run_trial(root, "timeout", program, 0.5)
            self.assertEqual(result, [])
            self.assertIn("timeout", reason)
            pid = int((root / "timeout/child.pid").read_text())
            # An orphan can remain a zombie until the container's PID 1 reaps
            # it; it must no longer be executing or holding device handles.
            status = Path(f"/proc/{pid}/stat")
            deadline = time.monotonic() + 2
            while status.exists() and time.monotonic() < deadline:
                if status.read_text().split(") ", 1)[1].split()[0] == "Z":
                    break
                time.sleep(0.01)
            if status.exists():
                self.assertEqual(status.read_text().split(") ", 1)[1].split()[0], "Z")

    def test_timeout_cannot_exceed_thirty_seconds(self):
        for timeout in (0, -1, 31, float("inf"), float("nan")):
            with (
                self.subTest(timeout=timeout),
                self.assertRaisesRegex(ValueError, "at most 30 seconds"),
            ):
                moe_tuner.run_all(types.SimpleNamespace(tune_timeout=timeout))


class GreedySearchTest(unittest.TestCase):
    def test_workload_only_csv_uses_cli_format_and_activation(self):
        import torch

        device = torch.get_default_device()
        try:
            from op_tests.flydsl_tests import test_flydsl_grouped_gemm as benchmark
        finally:
            torch.set_default_device(device)
        row = {
            "token": "8",
            "model_dim": "5120",
            "inter_dim": "2304",
            "expert": "96",
            "topk": "6",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problems.csv"
            moe_tuner._write_csv(path, [row])
            args = types.SimpleNamespace(
                csv_path=str(path), shared_experts=0, data_format="a4w4", act="silu"
            )
            [(case, tokens, source)] = list(benchmark.csv_tuning_cases(args))
        self.assertEqual(tokens, 8)
        self.assertEqual(case.data_format, "a4w4")
        self.assertEqual(case.act, "silu")
        self.assertEqual(source, row)

    def test_lookup_miss_builds_complete_starting_config(self):
        from aiter.jit.utils import chip_info
        from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped

        args = types.SimpleNamespace(
            data_format="a4w4",
            model_dim=5120,
            inter_dim=2304,
            experts=96,
            topk=6,
            act="silu",
        )
        with (
            mock.patch.object(chip_info, "get_gfx_runtime", return_value="gfx1250"),
            mock.patch.object(chip_info, "get_cu_num", return_value=256),
            mock.patch.object(
                grouped,
                "resolve_grouped_tiles",
                return_value=types.SimpleNamespace(
                    cfg_row=None, q_dtype_a="torch.float4_e2m1fn_x2"
                ),
            ),
        ):
            row = moe_tuner._baseline(args, 8)
        self.assertEqual(moe_tuner.is_valid(row, 5120, 2304), (True, None))
        self.assertEqual(row["tile_m"], "16")
        self.assertEqual(row["tile_n2"], "128")
        self.assertEqual(row["act_type"], "ActivationType.Silu")
        self.assertEqual(row["expert"], "96")
        self.assertEqual(row["token"], "8")

    def test_failed_start_does_not_prevent_finding_valid_candidate(self):
        best, result = moe_tuner.greedy_search(
            {"x": "0"},
            [(("x",), [(0,), (1,), (2,)])],
            lambda row, label: (
                metrics(passed=False)
                if row["x"] == "0"
                else metrics(10 - int(row["x"]))
            ),
        )
        self.assertEqual(best, {"x": "2"})
        self.assertEqual(result, metrics(8))

    def test_fallback_can_replace_multiple_broken_starting_parameters(self):
        seen = []

        def evaluate(row, label):
            seen.append(label)
            return [] if "broken" in row.values() else metrics(10 - int(row["x"]))

        best, _ = moe_tuner.greedy_search(
            {"x": "broken", "y": "broken"},
            [(("x",), [(0,), (1,)])],
            evaluate,
            fallback={"x": "0", "y": "0"},
        )
        self.assertEqual(best, {"x": "1", "y": "0"})
        self.assertEqual(seen[:2], ["initial", "default-start"])

    def test_csv_rows_override_cli_workloads_without_merging_equal_tokens(self):
        import torch

        device = torch.get_default_device()
        try:
            from op_tests.flydsl_tests import test_flydsl_grouped_gemm as benchmark
        finally:
            # Importing the GPU benchmark must not move other CPU tests to CUDA.
            torch.set_default_device(device)

        rows = [
            {
                "token": "8",
                "model_dim": "512",
                "inter_dim": "512",
                "expert": "4",
                "topk": "2",
                "q_dtype_a": "torch.float4_e2m1fn_x2",
                "act_type": "ActivationType.Silu",
                "num_buffers": "2",
            },
            {
                "token": "8",
                "model_dim": "1024",
                "inter_dim": "256",
                "expert": "8",
                "topk": "4",
                "q_dtype_a": "torch.float8_e4m3fn",
                "act_type": "ActivationType.Swiglu",
                "num_buffers": "3",
            },
        ]
        rows.append(dict(rows[0], token="16", topk="-1"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            moe_tuner._write_csv(path, rows)
            args = types.SimpleNamespace(
                csv_path=str(path),
                shared_experts=0,
                tokens=[999],
                model_dim=4096,
                act="situv2",
            )
            messages = io.StringIO()
            with contextlib.redirect_stdout(messages):
                cases = list(benchmark.csv_tuning_cases(args))
        self.assertEqual(len(cases), 2)
        self.assertEqual([token for _, token, _ in cases], [8, 8])
        self.assertEqual([case.model_dim for case, _, _ in cases], [512, 1024])
        self.assertEqual([case.data_format for case, _, _ in cases], ["a4w4", "a8w4"])
        self.assertEqual([case.act for case, _, _ in cases], ["silu", "swiglu"])
        self.assertEqual([row["num_buffers"] for _, _, row in cases], ["2", "3"])
        self.assertEqual(args.tokens, [999])
        self.assertIn("EP rows require an EP benchmark", messages.getvalue())

    def test_candidate_switch_invalidates_cache_and_restores_after_error(self):
        original = {"tile_m": "16"}
        grouped = types.SimpleNamespace(
            _load_grouped_config_rows=lambda: [original],
            _GROUPED_WEIGHT_CACHE={},
        )
        grouped._find_grouped_config = functools.cache(
            lambda: grouped._load_grouped_config_rows()[0]
        )
        grouped._widest_grouped_tile = functools.cache(
            lambda: int(grouped._load_grouped_config_rows()[0]["tile_m"])
        )
        with mock.patch.dict(os.environ, {"FLYDSL_RUNTIME_RUN_ONLY": "1"}):
            self.assertEqual(grouped._find_grouped_config(), original)
            for tile_m in (32, 64):
                candidate = {"tile_m": str(tile_m)}
                with (
                    self.assertRaisesRegex(RuntimeError, "test failure"),
                    moe_tuner.candidate_config(grouped, candidate),
                ):
                    self.assertEqual(grouped._find_grouped_config(), candidate)
                    self.assertEqual(grouped._widest_grouped_tile(), tile_m)
                    self.assertEqual(os.environ["FLYDSL_RUNTIME_RUN_ONLY"], "0")
                    grouped._GROUPED_WEIGHT_CACHE["trial"] = object()
                    raise RuntimeError("test failure")
                self.assertEqual(grouped._find_grouped_config(), original)
                self.assertEqual(grouped._widest_grouped_tile(), 16)
                self.assertEqual(os.environ["FLYDSL_RUNTIME_RUN_ONLY"], "1")
                self.assertFalse(grouped._GROUPED_WEIGHT_CACHE)

    def test_search_reuses_winner_without_cartesian_product(self):
        seen = []

        def evaluate(row, label):
            seen.append(dict(row))
            return metrics(20 - int(row["x"]) - int(row["y"]))

        best, _ = moe_tuner.greedy_search(
            {"x": "0", "y": "0"},
            [(("x",), [(0,), (1,), (2,)]), (("y",), [(0,), (1,), (2,)])],
            evaluate,
        )
        self.assertEqual(best, {"x": "2", "y": "2"})
        self.assertEqual(len(seen), 5)  # Baseline + two alternatives per axis.
        self.assertEqual(seen[-2:], [{"x": "2", "y": "1"}, {"x": "2", "y": "2"}])

    def test_failed_accuracy_missing_timing_and_noise_do_not_win(self):
        results = {
            "0": metrics(),
            "1": metrics(1.0, passed=False),
            "2": metrics(float("nan")),
            "3": metrics(9.99),
            "4": [],
        }
        best, _ = moe_tuner.greedy_search(
            {"x": "0"},
            [(("x",), [(value,) for value in range(5)])],
            lambda row, label: results[row["x"]],
        )
        self.assertEqual(best, {"x": "0"})

    def test_reports_failure_only_when_no_candidate_is_valid(self):
        with self.assertRaisesRegex(RuntimeError, "No valid candidate"):
            moe_tuner.greedy_search({}, [], lambda row, label: metrics(passed=False))

    def test_failed_workloads_are_recorded_without_skipping_later_rows(self):
        args = types.SimpleNamespace(
            tokens=[1, 2],
            model_dim=512,
            inter_dim=512,
            data_format="a4w4",
            init_pairs=[("constant", "constant")],
        )
        visited = []

        def run_trial(case, tokens, *args):
            visited.append(tokens)
            return [], "worker failed correctness"

        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            with (
                mock.patch.object(
                    moe_tuner,
                    "_baseline",
                    return_value={"token": "1", "q_dtype_a": "fp4"},
                ),
                mock.patch.object(
                    moe_tuner,
                    "_default_config",
                    return_value={"token": "1", "q_dtype_a": "fp4"},
                ),
                mock.patch.object(moe_tuner, "is_valid", return_value=(True, None)),
                mock.patch.object(moe_tuner, "candidate_axes", return_value=[]),
                mock.patch.object(moe_tuner, "run_candidate", side_effect=run_trial),
                mock.patch.object(
                    moe_tuner,
                    "candidate_config",
                    side_effect=lambda *args: contextlib.nullcontext(),
                ),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(RuntimeError, "2 workload\\(s\\) failed"),
            ):
                moe_tuner.run_all(args)
            self.assertEqual(visited, [1, 2])
            self.assertEqual(len(list(Path("moe_tuning").glob("*/failures.json"))), 1)

    def test_const_and_random_have_equal_weight(self):
        baseline = metrics(1, 1) + metrics(100, 100)
        candidate = metrics(2, 2) + metrics(50, 50)
        self.assertAlmostEqual(moe_tuner.score(candidate), moe_tuner.score(baseline))
        self.assertEqual(moe_tuner.score([]), math.inf)

    def test_stage2_is_independent_and_pairs_stay_paired(self):
        with mock.patch.dict(
            moe_tuner.SUPPORTED_PARAMS,
            {"tile_nk": ((256, 256), (512, 128))},
            clear=True,
        ):
            axes = moe_tuner.candidate_axes()
        self.assertEqual(
            axes,
            [
                (("tile_n", "tile_k"), [(256, 256), (512, 128)]),
                (("tile_n2", "tile_k2"), [(256, 256), (512, 128)]),
            ],
        )

    def test_basic_validity_leaves_resource_and_kernel_support_to_compilation(self):
        row = {}
        defaults = {
            "tile_m": (32,),
            "tile_nk": (256, 256),
            "wave_grid": (1, 4),
            "num_buffers": (2,),
            "cluster": (1, 1),
            "waves_per_tensor": (1,),
            "split_k": (1,),
        }
        for axis, columns in moe_tuner.STAGE_AXES.items():
            for fields in columns:
                row.update(zip(fields, map(str, defaults[axis])))
        row["tdm_as_in_prologue"] = "0"
        self.assertEqual(moe_tuner.is_valid(row, 512, 512), (True, None))
        self.assertEqual(
            moe_tuner.is_valid(dict(row, tile_n="1024"), 512, 384),
            (False, "K tile must be k128 aligned and N tile must divide N"),
        )
        self.assertEqual(
            moe_tuner.is_valid(dict(row, tile_m="16", m_warp="2"), 512, 512),
            (False, "tile does not fit the wave grid"),
        )
        large = dict(row, tile_m="64", tile_k="512", num_buffers="4")
        self.assertEqual(moe_tuner.is_valid(large, 5120, 2304), (True, None))
        self.assertEqual(
            moe_tuner.is_valid(dict(row, tile_k2="512"), 5120, 2304), (True, None)
        )
        self.assertEqual(
            moe_tuner.is_valid(
                dict(row, tile_n="128", q_dtype_a="torch.float8_e4m3fn"),
                512,
                576,
            ),
            (True, None),
        )
        prefill = dict(
            row,
            tile_m="256",
            m_warp="2",
            n_warp="2",
            num_buffers="4",
            a_preshuffle="1",
            lds_soa_load_interleave="1",
            tdm_as_in_prologue="1",
        )
        self.assertEqual(moe_tuner.is_valid(prefill, 5120, 2304), (True, None))


if __name__ == "__main__":
    unittest.main()
