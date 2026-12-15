# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Level 1: the fresh-process dispatch verification (no GPU required).

A stub family stands in for a real operator: its config file is either one
backend name or an m,backend table (a shape without a row auto-selects ck, and
dispatch ignores rows naming retired or ignored), and its probe records the backend it ran the
way a real operator calls record_selection. Verification must accept only a
child that ran correctly and recorded exactly the selection the row names.
"""

import argparse
import importlib.util
import io
import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

DISPATCH_VERIFICATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "aiter"
    / "utility"
    / "dispatch_verification.py"
)


def _load_dispatch_verification():
    spec = importlib.util.spec_from_file_location(
        "dispatch_verification_under_test", DISPATCH_VERIFICATION_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dispatch_verification = _load_dispatch_verification()

STUB_FAMILY_MODULE = "stub_selection_family"
STUB_FAMILY_SOURCE = textwrap.dedent(f"""\
    import importlib.util
    import os
    import sys

    spec = importlib.util.spec_from_file_location(
        "dispatch_verification", {str(DISPATCH_VERIFICATION_PATH)!r}
    )
    dispatch_verification = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dispatch_verification)


    def probe(row, *, warmup, iters, family):
        assert family == "stub", family
        with open(os.environ["STUB_CONFIG"], encoding="utf-8") as file:
            lines = file.read().split()
        backend = lines[0] if lines else "ck"
        if backend.startswith("m,backend"):
            table = dict(line.split(",")[:2] for line in lines[1:])
            backend = table.get(str(row["m"]), "ck")
            backend = "ck" if backend in ("retired", "ignored") else backend
        if backend != "nothing":
            for _ in range(warmup + iters):
                dispatch_verification.record_selection("stub", backend=backend)
        if row.get("wrong_output"):
            raise AssertionError("output differs from the reference")
        if row.get("no_latency"):
            return {{}}
        result = {{"latency_us": row.get("latency_us", 1.5)}}
        if "measured" in row:
            result["err_ratio"] = row["measured"]
        if row.get("echo_iters"):
            result["latency_us"] = iters
        return result


    if __name__ == "__main__":
        if sys.argv[1:] == [dispatch_verification.SELECTION_PROBE_FLAG]:
            raise SystemExit(dispatch_verification.run_selection_probe(probe))
    """)


class _StubFamily(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        Path(self.root, f"{STUB_FAMILY_MODULE}.py").write_text(STUB_FAMILY_SOURCE)

    def config(self, backend):
        path = Path(self.root, f"tuned_{backend}.csv")
        path.write_text(backend)
        return str(path)

    def verify(self, backend, expected, row=None, config_env="STUB_CONFIG", **options):
        return dispatch_verification.verify_dispatch(
            family="stub",
            probe_module=STUB_FAMILY_MODULE,
            row=row or {"m": 128},
            expected=expected,
            config_env=config_env,
            config_file=self.config(backend),
            warmup=2,
            timeout=60,
            repository_root=self.root,
            **{"iters": 3, **options},
        )


class TestVerifyDispatch(_StubFamily):
    def test_the_recorded_selection_matching_the_row_is_verified(self):
        verification = self.verify("triton", {"backend": "triton"})
        self.assertEqual(verification.status, "verified", verification.detail)
        self.assertEqual(verification.observed, [{"backend": "triton"}])
        self.assertEqual(verification.latency_us, 1.5)

    def test_a_different_recorded_selection_is_rejected(self):
        verification = self.verify("ck", {"backend": "triton"})
        self.assertEqual(verification.status, "wrong_selection")
        self.assertEqual(verification.observed, [{"backend": "ck"}])
        self.assertIn("observed", verification.detail)

    def test_an_operator_that_records_nothing_is_not_verified(self):
        verification = self.verify("nothing", {"backend": "triton"})
        self.assertEqual(verification.status, "wrong_selection")
        self.assertIn("no selection", verification.detail)

    def test_a_wrong_output_fails_even_with_the_right_selection(self):
        verification = self.verify(
            "triton", {"backend": "triton"}, {"wrong_output": True}
        )
        self.assertEqual(verification.status, "failed")
        self.assertIn("output differs", verification.detail)

    def test_no_expectation_is_reported_as_unchecked(self):
        verification = self.verify("ck", None)
        self.assertEqual(verification.status, "unchecked", verification.detail)
        self.assertEqual(verification.observed, [{"backend": "ck"}])

    def test_a_candidate_file_without_a_config_env_fails(self):
        verification = self.verify("triton", {"backend": "triton"}, config_env=None)
        self.assertEqual(verification.status, "failed")
        self.assertIn("config env", verification.detail)

    def test_a_probe_without_a_usable_latency_fails(self):
        for row in ({"no_latency": True}, {"latency_us": None}, {"latency_us": 0}):
            with self.subTest(row=row):
                verification = self.verify("triton", {"backend": "triton"}, row)
                self.assertEqual(verification.status, "failed")
                self.assertIn("latency_us", verification.detail)
                self.assertIsNone(verification.latency_us)


class TestErrorLimit(_StubFamily):
    """The parent compares the probe's err_ratio with its own limit."""

    LIMIT = (0.05, "--errRatio=0.05")

    def test_an_output_error_above_the_limit_is_a_mismatch(self):
        for measured in (0.5, float("nan")):
            with self.subTest(measured=measured):
                verification = self.verify(
                    "triton",
                    {"backend": "triton"},
                    {"measured": measured},
                    err_limit=self.LIMIT,
                )
                self.assertEqual(verification.status, "mismatch")
                self.assertIn("--errRatio=0.05", verification.detail)
                self.assertEqual(verification.latency_us, 1.5)

    def test_an_output_error_within_the_limit_is_verified(self):
        verification = self.verify(
            "triton",
            {"backend": "triton"},
            {"measured": 0.05},
            err_limit=self.LIMIT,
        )
        self.assertEqual(verification.status, "verified", verification.detail)

    def test_a_mismatch_is_reported_before_a_wrong_selection(self):
        verification = self.verify(
            "ck", {"backend": "triton"}, {"measured": 0.5}, err_limit=self.LIMIT
        )
        self.assertEqual(verification.status, "mismatch")

    def test_a_probe_without_err_ratio_is_not_compared(self):
        verification = self.verify(
            "triton", {"backend": "triton"}, err_limit=self.LIMIT
        )
        self.assertEqual(verification.status, "verified", verification.detail)

    def test_without_a_limit_the_ratio_is_not_compared(self):
        verification = self.verify("triton", {"backend": "triton"}, {"measured": 0.5})
        self.assertEqual(verification.status, "verified", verification.detail)


class TestProbeRequest(_StubFamily):
    def test_the_child_gets_the_family_and_at_least_two_iterations(self):
        # The stub probe asserts family == "stub" for every row.
        for iters, seen in ((0, 2), (1, 2), (5, 5)):
            with self.subTest(iters=iters):
                verification = self.verify(
                    "triton",
                    None,
                    {"echo_iters": True},
                    iters=iters,
                )
                self.assertEqual(verification.status, "unchecked", verification.detail)
                self.assertEqual(verification.latency_us, seen)

    def test_a_probe_without_a_family_parameter_still_runs(self):
        request = {"row": {"a": 1}, "family": "x", "warmup": 1, "iters": 0}
        seen = {}

        def old_probe(row, warmup, iters):
            seen.update(row=row, warmup=warmup, iters=iters)
            return {"latency_us": 1.0}

        with (
            mock.patch.dict(
                os.environ,
                {
                    dispatch_verification.SELECTION_PROBE_REQUEST_ENV: json.dumps(
                        request
                    )
                },
            ),
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            code = dispatch_verification.run_selection_probe(old_probe)
        self.assertEqual(code, 0)
        self.assertEqual(seen, {"row": {"a": 1}, "warmup": 1, "iters": 2})

    def test_the_internal_flag_without_a_request_says_what_it_is(self):
        with (
            mock.patch.dict(os.environ),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            os.environ.pop(dispatch_verification.SELECTION_PROBE_REQUEST_ENV, None)
            code = dispatch_verification.run_selection_probe(lambda row: {})
        self.assertEqual(code, 2)
        self.assertIn("internal", stderr.getvalue())
        self.assertIn(
            dispatch_verification.SELECTION_PROBE_REQUEST_ENV, stderr.getvalue()
        )


class TestCheckExpectedSelection(unittest.TestCase):
    def test_values_compare_as_csv_text(self):
        check = dispatch_verification._check_expected_selection
        for recorded in (32, 32.0, "32"):
            with self.subTest(recorded=recorded):
                self.assertEqual(
                    check({"block_m": "32"}, [{"block_m": recorded}])[0], "verified"
                )
        self.assertEqual(
            check({"block_m": "64"}, [{"block_m": 32}])[0], "wrong_selection"
        )


class TestRecordSelection(unittest.TestCase):
    def test_without_a_trace_file_recording_is_a_no_op(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(dispatch_verification.DISPATCH_TRACE_ENV, None)
            with mock.patch.object(dispatch_verification.os, "open") as open_file:
                dispatch_verification.record_selection("stub", backend="ck")
        open_file.assert_not_called()

    def test_each_distinct_selection_is_written_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "trace.jsonl")
            with mock.patch.dict(
                os.environ, {dispatch_verification.DISPATCH_TRACE_ENV: path}
            ):
                for backend in ("ck", "ck", "triton", "ck"):
                    dispatch_verification.record_selection("stub-once", backend=backend)
            with open(path, encoding="utf-8") as file:
                self.assertEqual(len(file.readlines()), 2)
            self.assertEqual(
                dispatch_verification.read_selections(path, "stub-once"),
                [{"backend": "ck"}, {"backend": "triton"}],
            )


class TestTunerCommonRunConfig(_StubFamily):
    """A family that opts in gets run_config from TunerCommon unchanged."""

    def make_tuner(self):
        import pandas as pd

        from aiter.utility.base_tuner import TunerCommon

        class StubTuner(TunerCommon):
            ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
                **TunerCommon.ARG_DEFAULTS,
                "config_env_name": "STUB_CONFIG",
            }
            SELECTION_PROBE_MODULE = STUB_FAMILY_MODULE
            SELECTION_FAMILY = "stub"

            def _setup_specific_arguments(self):
                pass

            def expected_selection(self, row):
                return {"backend": row["backend"]} if "backend" in row else None

            def stale_reason(self, row):
                return "retired backend" if row["backend"] == "retired" else ""

            def get_gfx(self):
                return "gfx950"

            def get_cu_num(self):
                return 256

        tuner = StubTuner("stub", ["m"], ["backend"])
        tuner.untunedf = pd.DataFrame({"m": [128, 256], "backend": ["triton", "ck"]})
        return tuner

    def run_config(self, tuner, config_file):
        args = argparse.Namespace(warmup=1, iters=1, timeout=60)
        environment = {
            "STUB_CONFIG": config_file,
            "PYTHONPATH": os.pathsep.join(
                path for path in (self.root, os.environ.get("PYTHONPATH")) if path
            ),
        }
        with mock.patch.dict(os.environ, environment):
            return tuner.run_config(args)

    def test_rows_are_verified_against_the_configured_file(self):
        results = self.run_config(self.make_tuner(), self.config("triton"))
        self.assertEqual(results[0]["status"], "ok")
        self.assertEqual(results[0]["e2e_us"], 1.5)
        self.assertEqual(results[0]["selection"], "backend=triton")
        self.assertTrue(results[1]["status"].startswith("error:"), results[1])

    def test_each_shape_is_verified_against_its_row_in_the_config_file(self):
        import pandas as pd

        tuner = self.make_tuner()
        tuner.untunedf = pd.DataFrame({"m": [128, 256, 512, 1024]})
        table = Path(self.root, "tuned.csv")
        table.write_text("m,backend\n128,triton\n512,retired\n1024,ignored\n")
        with mock.patch.object(tuner, "_hardware_mismatch", return_value=""):
            results = self.run_config(tuner, str(table))
        by_m = {m: result for m, result in zip((128, 256, 512, 1024), results)}
        self.assertEqual(by_m[128]["status"], "ok")
        self.assertEqual(by_m[128]["selection"], "backend=triton")
        # No row: auto-select runs, and nothing is expected of it.
        self.assertEqual(by_m[256]["status"], "ok")
        self.assertEqual(by_m[256]["selection"], "backend=ck")
        self.assertEqual(by_m[512]["status"], "error: stale: retired backend")
        self.assertEqual(by_m[512]["selection"], "")
        self.assertIn("wrong_selection", by_m[1024]["status"])
        self.assertEqual(by_m[1024]["selection"], "backend=ck")

    def test_only_an_unchecked_tuned_row_warns(self):
        import pandas as pd

        from aiter.utility import base_tuner

        tuner = self.make_tuner()
        tuner.untunedf = pd.DataFrame({"m": [128, 256]})
        table = Path(self.root, "tuned.csv")
        for rows, warned in (("128,triton\n", True), ("", False)):
            table.write_text(f"m,backend\n{rows}")
            with (
                self.subTest(rows=rows),
                mock.patch.object(tuner, "_hardware_mismatch", return_value=""),
                mock.patch.object(tuner, "expected_selection", return_value=None),
                mock.patch.object(base_tuner.logger, "warning") as warning,
            ):
                results = self.run_config(tuner, str(table))
                self.assertEqual([r["status"] for r in results], ["ok", "ok"])
                self.assertEqual(warning.called, warned)
                if warned:
                    self.assertIn("stub: 1 tuned row(s)", warning.call_args[0][0])

    def test_verification_sees_the_model_configs_serving_merges(self):
        from aiter.jit import core

        tuner = self.make_tuner()
        tuner.ARG_DEFAULTS = {**tuner.ARG_DEFAULTS, "tune_file": "a/stub_tuned.csv"}
        model_configs = Path(self.root, "aiter", "configs", "model_configs")
        model_configs.mkdir(parents=True)
        merged = model_configs / "dsv3_stub_tuned.csv"
        for path in (merged, model_configs / "dsv3_stub_untuned.csv"):
            path.write_text("m,backend\n")
        candidate = self.config("triton")
        args = argparse.Namespace(warmup=1, iters=1, timeout=60)
        with (
            mock.patch.object(core, "AITER_ROOT_DIR", self.root),
            mock.patch.object(tuner, "_hardware_mismatch", return_value=""),
            mock.patch("aiter.utility.dispatch_verification.verify_dispatch") as spawn,
        ):
            for substituted, config_file in (
                (candidate, candidate),
                (str(merged), str(merged)),
                (None, candidate),
            ):
                tuner._substituted_config = substituted
                tuner.verify_dispatch({"m": 128}, config_file, args)
        # The tuner's own file stands in for the default table and is merged;
        # a model_configs file is not merged with itself; a file the user
        # set is verified as given, as serving would read it. The probe reads
        # copies of the model_configs tables and never the tables themselves.
        first, second, third = (
            c.kwargs["config_file"].split(os.pathsep) for c in spawn.call_args_list
        )
        self.assertEqual(first[0], candidate)
        self.assertEqual([Path(p).name for p in first[1:]], [merged.name])
        self.assertEqual([Path(p).name for p in second], [merged.name])
        self.assertEqual(third, [candidate])
        self.assertFalse({str(merged)} & set(first + second))

    def test_only_a_table_the_tuner_times_itself_is_merged(self):
        tuner = self.make_tuner()
        candidate = self.config("triton")
        args = argparse.Namespace(warmup=1, iters=1, timeout=60)
        seen = []

        def record_run_config(_args):
            seen.append(tuner._substituted_config)

        with (
            mock.patch.dict(os.environ),
            mock.patch.object(tuner, "run_config", record_run_config),
        ):
            # --compare times a table the tuner wrote.
            tuner._run_config_for_shapes(args, tuner.untunedf, config_file=candidate)
            # --run_config <file> times the user's table.
            old_val, old_rebuild = tuner._set_config_env_for_run_config(
                args, config_file=candidate
            )
            try:
                tuner.run_config(args)
            finally:
                tuner._restore_config_env("STUB_CONFIG", old_val, old_rebuild)
        self.assertEqual(seen, [candidate, None])
        self.assertIsNone(tuner._substituted_config)

    def test_the_limit_is_the_shared_run_config_rule(self):
        tuner = self.make_tuner()
        candidate = self.config("triton")
        cases = (
            ({"m": 128}, 0.05, 0.05),
            ({"m": 128}, 0.2, 0.2),
            ({"m": 128, "err_ratio": 0.1}, 0.05, 0.15),
            ({"m": 128, "err_ratio": 0.1}, 0.3, 0.3),
        )
        with (
            mock.patch.object(tuner, "_hardware_mismatch", return_value=""),
            mock.patch("aiter.utility.dispatch_verification.verify_dispatch") as spawn,
        ):
            for row, err_ratio, limit in cases:
                args = argparse.Namespace(
                    warmup=1, iters=1, timeout=60, errRatio=err_ratio
                )
                tuner.verify_dispatch(row, candidate, args)
                with self.subTest(row=row, errRatio=err_ratio):
                    self.assertAlmostEqual(
                        spawn.call_args.kwargs["err_limit"][0], limit
                    )
                    self.assertEqual(
                        spawn.call_args.kwargs["err_limit"],
                        tuner._get_run_config_err_ratio_limit(row, args),
                    )

    def test_an_output_error_above_the_limit_is_a_typed_mismatch(self):
        import pandas as pd

        tuner = self.make_tuner()
        tuner.untunedf = pd.DataFrame({"m": [128, 256]})
        table = Path(self.root, "tuned.csv")
        table.write_text("m,backend,measured\n128,triton,0.5\n256,ck,0.01\n")
        with mock.patch.object(tuner, "_hardware_mismatch", return_value=""):
            results = self.run_config(tuner, str(table))
        self.assertTrue(results[0]["status"].startswith("mismatch: "), results[0])
        self.assertEqual([r["code"] for r in results], ["mismatch", "verified"])
        self.assertEqual(results[1]["status"], "ok")

    def test_a_multi_table_tuner_names_its_table(self):
        from aiter.jit import core

        tuner = self.make_tuner()
        tuner.table_name = lambda: "second_stub_tuned"
        model_configs = Path(self.root, "aiter", "configs", "model_configs")
        model_configs.mkdir(parents=True)
        second = model_configs / "x_second_stub_tuned.csv"
        second.write_text("m,backend\n")
        candidate = self.config("triton")
        tuner._substituted_config = candidate
        with mock.patch.object(core, "AITER_ROOT_DIR", self.root):
            merged = tuner._with_model_configs(candidate)
        head, copy = merged.split(os.pathsep)
        self.assertEqual(head, candidate)
        self.assertNotEqual(copy, str(second))
        self.assertEqual(Path(copy).name, second.name)
        self.assertEqual(Path(copy).read_text(), second.read_text())
        tuner._drop_probe_copies()
        self.assertFalse(Path(copy).exists())

    def make_model_configs(self):
        model_configs = Path(self.root, "aiter", "configs", "model_configs")
        model_configs.mkdir(parents=True)
        tables = {}
        for name in ("a_stub_tuned.csv", "b_stub_tuned.csv"):
            tables[name] = model_configs / name
            tables[name].write_text(f"m,backend\n128,{name[0]}\n")
        return tables

    def test_a_compare_probe_never_lists_the_output_table(self):
        from aiter.jit import core

        tuner = self.make_tuner()
        tuner.table_name = lambda: "stub_tuned"
        tables = self.make_model_configs()
        output = tables["a_stub_tuned.csv"]
        candidate = self.config("triton")
        tuner._replaced_table = str(output)
        tuner._substituted_config = candidate
        with mock.patch.object(core, "AITER_ROOT_DIR", self.root):
            listed = tuner._with_model_configs(candidate).split(os.pathsep)
        sources = {str(path) for path in tables.values()}
        self.assertEqual(len(listed), 2)
        self.assertEqual(listed[0], candidate)
        self.assertEqual(Path(listed[1]).name, "b_stub_tuned.csv")
        self.assertFalse(sources & set(listed))

    def test_a_probe_cleanup_never_rewrites_a_source_table(self):
        from aiter.jit import core

        tuner = self.make_tuner()
        tuner.table_name = lambda: "stub_tuned"
        tables = self.make_model_configs()
        before = {name: path.read_text() for name, path in tables.items()}
        output = tables["a_stub_tuned.csv"]
        tuner._replaced_table = str(output)
        tuner._substituted_config = str(output)
        with mock.patch.object(core, "AITER_ROOT_DIR", self.root):
            listed = tuner._with_model_configs(str(output)).split(os.pathsep)
        sources = {str(path) for path in tables.values()}
        self.assertEqual([Path(p).name for p in listed], list(tables))
        self.assertFalse(sources & set(listed))
        for path in listed:
            Path(path).write_text("m,backend\n")
        self.assertEqual({n: p.read_text() for n, p in tables.items()}, before)

    def test_compare_exits_one_when_the_post_tune_probe_fails(self):
        import pandas as pd

        failed = [{"shape": "s", "status": "error: failed: duplicate shape"}]
        passed = [{"shape": "s", "status": "ok"}]
        for post_tune, code in ((passed, None), (failed, 1)):
            tuner = self.make_tuner()
            args = argparse.Namespace(
                run_config=False,
                compare=True,
                tune_file="stub.csv",
                verbose=False,
                batch=10,
                min_improvement_pct=1.0,
                update_improved=False,
                sort=False,
                all=False,
            )
            with (
                self.subTest(post_tune=post_tune),
                mock.patch.object(tuner, "pre_process"),
                mock.patch.object(tuner, "get_out_file", return_value="stub.csv"),
                mock.patch.object(tuner, "_init_compare_report", return_value=None),
                mock.patch.object(
                    tuner, "_init_compare_candidate_file", return_value=None
                ),
                mock.patch.object(tuner, "_run_compare_benchmark", return_value=[]),
                mock.patch.object(
                    tuner, "_run_autoselect_benchmark", return_value=(None, None)
                ),
                mock.patch.object(tuner, "tune", return_value=[object()]),
                mock.patch.object(tuner, "post_process", return_value=[object()]),
                mock.patch.object(
                    tuner, "_stamp_power_rows", side_effect=lambda r, a: r
                ),
                mock.patch.object(
                    tuner,
                    "_apply_compare_batch_results",
                    return_value=(post_tune, pd.DataFrame()),
                ),
                mock.patch.object(tuner, "tune_summary"),
                mock.patch.object(tuner, "_print_compare_summary"),
                mock.patch("os.path.exists", return_value=False),
            ):
                tuner.untunedf = pd.DataFrame({"m": [128]})
                if code is None:
                    tuner._run_selected(args)
                else:
                    with self.assertRaises(SystemExit) as raised:
                        tuner._run_selected(args)
                    self.assertEqual(raised.exception.code, code)

    def test_the_result_line_counts_typed_statuses_and_lists_failed_rows(self):
        from aiter.utility import base_tuner

        tuner = self.make_tuner()
        results = [
            {"shape": "(128,)", "status": "ok", "code": "verified"},
            {
                "shape": "(256,)",
                "status": "error: wrong_selection: expected a, observed b",
                "code": "wrong_selection",
            },
            {"shape": "(512,)", "status": "error: boom"},
            {"shape": "(1024,)", "status": "mismatch:err_ratio=0.5(>0.05)"},
            {"shape": "(2048,)", "status": "skip"},
        ]
        with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
            failed = tuner._report_run_config(results)
        (line,) = stdout.getvalue().splitlines()
        report = json.loads(line.removeprefix(base_tuner.RUN_CONFIG_RESULT_PREFIX))
        self.assertEqual(failed, 3)
        self.assertEqual(
            report["counts"],
            {
                "verified": 1,
                "wrong_selection": 1,
                "failed": 1,
                "mismatch": 1,
                "skip": 1,
            },
        )
        self.assertEqual(
            [(f["shape"], f["code"]) for f in report["failures"]],
            [
                ("(256,)", "wrong_selection"),
                ("(512,)", "failed"),
                ("(1024,)", "mismatch"),
            ],
        )

    def test_no_result_is_no_failure(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(self.make_tuner()._report_run_config([]), 0)

    def test_run_config_exits_one_when_a_row_fails_and_zero_otherwise(self):
        import pandas as pd

        tuner = self.make_tuner()
        args = argparse.Namespace(
            run_config=True, tune_file="stub.csv", verbose=False, errRatio=0.05
        )
        for status, code in (("ok", None), ("error: wrong_selection: x", 1)):
            with (
                self.subTest(status=status),
                mock.patch.object(tuner, "pre_process"),
                mock.patch.object(tuner, "get_out_file", return_value="stub.csv"),
                mock.patch.object(
                    tuner, "run_config", return_value=[{"shape": "s", "status": status}]
                ),
                mock.patch.object(tuner, "_print_benchmark_results"),
                mock.patch("sys.stdout", new_callable=io.StringIO),
            ):
                tuner.untunedf = pd.DataFrame({"m": [128]})
                if code is None:
                    tuner._run_selected(args)
                else:
                    with self.assertRaises(SystemExit) as raised:
                        tuner._run_selected(args)
                    self.assertEqual(raised.exception.code, code)

    def test_run_config_prints_an_empty_result_line_when_no_row_matches(self):
        import pandas as pd

        from aiter.utility import base_tuner

        tuner = self.make_tuner()
        args = argparse.Namespace(
            run_config=True, tune_file="stub.csv", verbose=False, errRatio=0.05
        )
        with (
            mock.patch.object(tuner, "pre_process"),
            mock.patch.object(tuner, "get_out_file", return_value="stub.csv"),
            mock.patch.object(tuner, "run_config") as run_config,
            mock.patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            tuner.untunedf = pd.DataFrame()
            tuner._run_selected(args)
        run_config.assert_not_called()
        line = stdout.getvalue().splitlines()[-1]
        report = json.loads(line.removeprefix(base_tuner.RUN_CONFIG_RESULT_PREFIX))
        self.assertEqual(report, {"counts": {}, "failures": []})

    def test_a_row_keyed_on_another_gpu_fails_without_spawning(self):
        tuner = self.make_tuner()
        args = argparse.Namespace(warmup=1, iters=1, timeout=60)
        row = {"m": 128, "backend": "triton", "cu_num": 304}
        with mock.patch("aiter.utility.dispatch_verification.verify_dispatch") as spawn:
            verification = tuner.verify_dispatch(row, self.config("triton"), args)
        spawn.assert_not_called()
        self.assertEqual(verification.status, "failed")
        self.assertIn("cu_num=304", verification.detail)

    def test_a_row_keyed_like_this_gpu_matches_despite_csv_formatting(self):
        tuner = self.make_tuner()
        row = {"gfx": "GFX950", "cu_num": 256.0}
        self.assertEqual(tuner._hardware_mismatch(row), "")
        self.assertIn("cu_num", tuner._hardware_mismatch({**row, "cu_num": 304.0}))


if __name__ == "__main__":
    unittest.main()
