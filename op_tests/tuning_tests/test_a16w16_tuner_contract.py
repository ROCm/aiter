# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
A16W16 tuning contract: a failed tune exits non-zero, a tuned row names the
selection the runtime records, and a wrong candidate is rejected.

CPU only, except the two tests that skip without a GPU. Needs torch and aiter.

Run:
    python3 -m unittest op_tests.tuning_tests.test_a16w16_tuner_contract -v
"""

import ast
import glob
import importlib.util
import inspect
import os
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from typing import ClassVar
from unittest import mock

import pandas as pd
import torch

import aiter.tuned_gemm as tuned
import csrc.gemm_a16w16.gemm_a16w16_tune as probe_module
from aiter.test_common import checkAllclose
from aiter.utility import dispatch_verification
from aiter.utility.base_tuner import GemmCommonTuner
from csrc.gemm_a16w16.gemm_a16w16_tune import (
    GemmA16W16Tuner,
    generate_data,
    selection_probe,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSRC_WRAPPER = os.path.join(ROOT, "csrc", "gemm_a16w16", "gemm_tuner.py")
GRADLIB_WRAPPER = os.path.join(ROOT, "gradlib", "gradlib", "gemm_tuner.py")
OPUS_TUNER = os.path.join(ROOT, "csrc", "opus_gemm", "opus_gemm_tune.py")
PROBE_MODULE = "csrc.gemm_a16w16.gemm_a16w16_tune"
KEYS = [
    "gfx",
    "cu_num",
    "M",
    "N",
    "K",
    "bias",
    "dtype",
    "outdtype",
    "scaleAB",
    "bpreshuffle",
]
MAX_TRY = 30


class FakeProcess:
    """A child that exits with the next code in ``codes``."""

    codes: ClassVar[list[int]] = []

    def __init__(self, target=None, args=(), daemon=False):
        self.exitcode = None

    def start(self):
        self.exitcode = type(self).codes.pop(0)

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False

    def terminate(self):
        pass


class TestWrapperExitCode(unittest.TestCase):
    WRAPPERS: ClassVar[dict[str, str]] = {
        "csrc": CSRC_WRAPPER,
        "gradlib": GRADLIB_WRAPPER,
    }

    def run_wrapper(self, path, codes):
        FakeProcess.codes = list(codes)
        stub_tuner = types.ModuleType("GemmTuner")
        stub_tuner.GemmTuner = object
        with (
            mock.patch("multiprocessing.Process", FakeProcess),
            mock.patch("multiprocessing.set_start_method"),
            mock.patch("time.sleep"),
            mock.patch("torch.cuda.synchronize"),
            mock.patch("sys.stdout"),
            mock.patch.dict(sys.modules, {"GemmTuner": stub_tuner}),
            self.assertRaises(SystemExit) as raised,
        ):
            runpy.run_path(path, run_name="__main__")
        return raised.exception.code

    def test_success_exits_zero(self):
        for name, path in self.WRAPPERS.items():
            with self.subTest(wrapper=name):
                self.assertEqual(self.run_wrapper(path, [0]), 0)

    def test_failed_tune_keeps_the_child_exit_code(self):
        for name, path in self.WRAPPERS.items():
            with self.subTest(wrapper=name):
                self.assertEqual(self.run_wrapper(path, [3]), 3)
                self.assertEqual(FakeProcess.codes, [])

    def test_signal_is_retried_then_the_final_code_counts(self):
        for name, path in self.WRAPPERS.items():
            with self.subTest(wrapper=name):
                self.assertEqual(self.run_wrapper(path, [-6, -11, 0]), 0)
                self.assertEqual(self.run_wrapper(path, [-6, 2]), 2)

    def test_exhausted_retries_exit_non_zero(self):
        for name, path in self.WRAPPERS.items():
            with self.subTest(wrapper=name):
                code = self.run_wrapper(path, [-6] * (MAX_TRY + 1))
                self.assertNotEqual(code, 0)
                self.assertEqual(FakeProcess.codes, [])


def _tuned_table():
    """The repo's tuned bf16 rows as the runtime reads them."""
    configs = os.path.join(ROOT, "aiter", "configs")
    paths = [os.path.join(configs, "bf16_tuned_gemm.csv")] + sorted(
        glob.glob(os.path.join(configs, "model_configs", "*bf16_tuned_gemm*.csv"))
    )
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    return frame.drop_duplicates().set_index(KEYS).to_dict("index")


def _make_tuner():
    return GemmA16W16Tuner("GemmA16W16Tuner", KEYS, ["libtype", "kernelName"])


class TestExpectedSelection(unittest.TestCase):
    def setUp(self):
        self.tuner = _make_tuner()

    def test_each_libtype_names_its_kernel(self):
        for libtype, kernel in (
            ("asm", "_ZN5aiter39bf16gemm_fp32bf16_tn_64x64_splitk_cleanE"),
            ("flydsl", "flydsl_gemm_a16w16_k"),
            ("triton", ""),
            ("torch", ""),
            ("skinny", ""),
            ("hipblaslt", "hipblaslt_k"),
        ):
            with self.subTest(libtype=libtype):
                row = {"libtype": libtype, "solidx": 1, "kernelName": kernel}
                self.assertEqual(
                    self.tuner.expected_selection(row),
                    {"libtype": libtype, "kernelName": kernel},
                )

    def test_an_opus_row_names_its_kernel_id(self):
        for solidx in (9, "9", 9.0):
            with self.subTest(solidx=solidx):
                row = {"libtype": "opus", "solidx": solidx, "kernelName": "opus_k"}
                self.assertEqual(
                    self.tuner.expected_selection(row),
                    {"libtype": "opus", "kernelName": "opus_k", "solidx": 9},
                )

    def test_a_missing_kernel_name_is_empty(self):
        for name in (float("nan"), None):
            with self.subTest(name=name):
                row = pd.Series({"libtype": "torch", "kernelName": name})
                self.assertEqual(
                    self.tuner.expected_selection(row),
                    {"libtype": "torch", "kernelName": ""},
                )

    def test_a_shape_without_a_row_expects_nothing(self):
        self.assertIsNone(self.tuner.expected_selection({"M": 1}))
        self.assertIsNone(self.tuner.expected_selection({"libtype": float("nan")}))
        self.assertIsNone(self.tuner.expected_selection({"libtype": ""}))


class TestOpusRedirectIsAWrongSelection(unittest.TestCase):
    """The gfx942 resolver maps kid 9 to 4 and kid 10 to 6 for an N outside
    the bf16-workspace set. The row keeps its kernel name, so only the kernel
    id shows the change."""

    GFX, CU_NUM, M, N, K = "gfx942", 304, 256, 1000, 4096

    def tuned_config(self, solidx, n=None):
        from csrc.opus_gemm.opus_gemm_common import get_kernel_instance

        n = self.N if n is None else n
        name = get_kernel_instance(self.GFX, "a16w16", solidx, cu_num=self.CU_NUM).name
        key = (
            self.GFX,
            self.CU_NUM,
            self.M,
            n,
            self.K,
            False,
            str(torch.bfloat16),
            str(torch.bfloat16),
            False,
            False,
        )
        row = {
            "libtype": "opus",
            "solidx": solidx,
            "splitK": 2,
            "kernelName": name,
        }
        with mock.patch.object(tuned, "get_GEMM_A16W16_config_", lambda: {key: row}):
            config = tuned.get_GEMM_A16W16_tuned_config(
                self.M,
                n,
                self.K,
                False,
                str(torch.bfloat16),
                str(torch.bfloat16),
                False,
                False,
                self.GFX,
                self.CU_NUM,
            )
        return row, config

    def test_a_redirected_kid_differs_from_the_row(self):
        for requested, resolved in ((9, 4), (10, 6)):
            with self.subTest(requested=requested):
                row, config = self.tuned_config(requested)
                self.assertEqual(config["solidx"], resolved)
                self.assertNotEqual(tuned.selection_of(config), tuned.selection_of(row))

    def test_an_exact_n_keeps_its_kid(self):
        row, config = self.tuned_config(9, n=2048)
        self.assertEqual(config["solidx"], 9)
        self.assertEqual(tuned.selection_of(config), tuned.selection_of(row))

    def test_the_probe_check_reports_wrong_selection(self):
        row, config = self.tuned_config(9)
        status, detail = dispatch_verification._check_expected_selection(
            _make_tuner().expected_selection(row),
            [tuned.selection_of(config)],
        )
        self.assertEqual(status, "wrong_selection")
        self.assertIn("'solidx': 9", detail)
        self.assertIn("'solidx': 4", detail)


class TestSelectionMatchesRuntime(unittest.TestCase):
    """For every shipped row, the tuner expects what dispatch records."""

    @classmethod
    def setUpClass(cls):
        cls.table = _tuned_table()

    def setUp(self):
        self.tuner = _make_tuner()

    def test_every_row_dispatches_to_its_own_selection(self):
        self.assertGreater(len(self.table), 0)
        stale, wrong = [], []
        with mock.patch.object(tuned, "get_GEMM_A16W16_config_", lambda: self.table):
            for key, row in self.table.items():
                gfx, cu_num, m, n, k, bias, dtype, outdtype, scale, shuffle = key
                config = tuned.get_GEMM_A16W16_tuned_config(
                    m, n, k, bias, dtype, outdtype, scale, shuffle, gfx, cu_num
                )
                if config is None:
                    stale.append(key)
                elif tuned.selection_of(config) != self.tuner.expected_selection(row):
                    wrong.append(key)
        self.assertEqual(stale, [], "rows that dispatch no longer honours")
        self.assertEqual(wrong, [], "rows that dispatch to another selection")

    def test_a_default_config_has_a_selection(self):
        for config in (
            {"libtype": "torch", "solidx": 0},
            {"libtype": "skinny", "solidx": 2, "kernelName": ""},
            {"libtype": "asm", "solidx": 0, "kernelName": None},
        ):
            with self.subTest(libtype=config["libtype"]):
                selection = tuned.selection_of(config)
                self.assertEqual(selection["libtype"], config["libtype"])
                self.assertEqual(selection["kernelName"], "")


class TestOpusErrRatio(unittest.TestCase):
    """An OPUS tune must reject a wrong output like the other tuners do."""

    @staticmethod
    def _opus_class():
        with open(OPUS_TUNER, encoding="utf-8") as source:
            tree = ast.parse(source.read())
        return next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "OpusGemmA16W16Tuner"
        )

    def _class_value(self, name):
        for node in self._opus_class().body:
            targets = (
                [node.target]
                if isinstance(node, ast.AnnAssign)
                else getattr(node, "targets", [])
            )
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return node.value
        return None

    def test_it_inherits_the_base_default(self):
        defaults = self._class_value("ARG_DEFAULTS")
        names = [
            key.value
            for key in defaults.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        ]
        self.assertNotIn("errRatio", names)
        self.assertEqual(GemmCommonTuner.ARG_DEFAULTS["errRatio"], 0.05)
        self.assertEqual(GemmA16W16Tuner.ARG_DEFAULTS["errRatio"], 0.05)

    def test_both_tuners_take_their_selection_from_selection_of(self):
        method = next(
            node
            for node in self._opus_class().body
            if isinstance(node, ast.FunctionDef) and node.name == "expected_selection"
        )
        self.assertIn("return selection_of(row)", ast.unparse(method))
        self.assertIn(
            "return selection_of(row)",
            inspect.getsource(GemmA16W16Tuner.expected_selection),
        )

    def test_both_tuners_name_the_same_probe(self):
        self.assertEqual(
            ast.literal_eval(self._class_value("SELECTION_PROBE_MODULE")), PROBE_MODULE
        )
        self.assertEqual(GemmA16W16Tuner.SELECTION_PROBE_MODULE, PROBE_MODULE)
        self.assertIsNotNone(importlib.util.find_spec(PROBE_MODULE))

    def test_shipped_opus_rows_pass_the_default(self):
        limit = GemmCommonTuner.ARG_DEFAULTS["errRatio"]
        ratios = [
            float(row["err_ratio"])
            for row in _tuned_table().values()
            if row["libtype"] == "opus"
        ]
        self.assertGreater(len(ratios), 0)
        self.assertLessEqual(max(ratios), limit)


def _half_nan(reference):
    out = reference.clone()
    out.view(-1)[: out.numel() // 2] = float("nan")
    return out


def _all_nan(reference):
    return torch.full_like(reference, float("nan"))


def _scaled(reference):
    return reference * 2


class TestSelectionProbe(unittest.TestCase):
    """The probe child, on CPU with a stub for the op."""

    ROW: ClassVar[dict] = {
        "M": 64,
        "N": 128,
        "K": 256,
        "bias": False,
        "dtype": "torch.bfloat16",
        "outdtype": "torch.bfloat16",
        "scaleAB": False,
        "bpreshuffle": False,
        "err_ratio": 0.0,
    }

    def _probe(self, corrupt, calls=None):
        torch_backend = tuned.solMap["torch"]

        def stub_op(inp, weights, **kwargs):
            if calls is not None:
                calls.append(tuned.solMap["torch"] is not torch_backend)
            out = torch.nn.functional.linear(inp.float(), weights.float()).to(
                torch.bfloat16
            )
            return corrupt(out)

        def run_perftest(func, *args, **kwargs):
            kwargs.pop("num_warmup", None)
            kwargs.pop("num_iters", None)
            return func(*args, **kwargs), 1.0

        def generate_on_cpu(*args, **kwargs):
            kwargs["device"] = "cpu"
            return generate_data(*args, **kwargs)

        with (
            mock.patch.object(probe_module, "generate_data", generate_on_cpu),
            mock.patch("aiter.tuned_gemm.gemm_a16w16", stub_op),
            mock.patch("aiter.test_common.run_perftest", run_perftest),
        ):
            return selection_probe(
                dict(self.ROW), warmup=1, iters=2, family="gemm_a16w16"
            )

    def test_a_correct_output_has_no_error(self):
        result = self._probe(lambda out: out)
        self.assertEqual(result["err_ratio"], 0.0)
        self.assertEqual(result["latency_us"], 1.0)

    def test_a_wrong_output_returns_its_error_ratio_for_the_parent_to_judge(self):
        limit = GemmCommonTuner.ARG_DEFAULTS["errRatio"]
        for name, wrong in (("half NaN", _half_nan), ("all NaN", _all_nan)):
            with self.subTest(candidate=name):
                self.assertGreater(self._probe(wrong)["err_ratio"], limit)

    def test_only_the_first_call_runs_the_recording_backends(self):
        wrapped = []
        self._probe(lambda out: out, wrapped)
        self.assertEqual(wrapped, [True, False])

    def test_the_module_entry_reaches_the_probe_runner(self):
        environment = dict(os.environ, PYTHONPATH=ROOT)
        environment.pop("AITER_SELECTION_PROBE_REQUEST", None)
        done = subprocess.run(
            [sys.executable, "-m", PROBE_MODULE, "--_selection_probe"],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        self.assertEqual(done.returncode, 2)
        self.assertIn("AITER_SELECTION_PROBE_REQUEST", done.stderr)
        self.assertNotIn("Traceback", done.stderr)


class TestRecordingBackends(unittest.TestCase):
    """The probe child records the dispatch. The serving path does not."""

    def test_a_call_through_the_op_records_the_selection_it_made(self):
        original = dict(tuned.solMap)
        inp = torch.randn(4, 16, dtype=torch.bfloat16)
        weights = torch.randn(8, 16, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as directory:
            trace = os.path.join(directory, "trace.jsonl")
            with (
                mock.patch.dict(os.environ, {"AITER_DISPATCH_TRACE_FILE": trace}),
                mock.patch.object(dispatch_verification, "_recorded", set()),
            ):
                with probe_module._recording_backends("gemm_a16w16-test"):
                    tuned.gemm_a16w16(inp, weights)
                observed = dispatch_verification.read_selections(
                    trace, "gemm_a16w16-test"
                )
        self.assertEqual(observed, [{"libtype": "torch", "kernelName": ""}])
        self.assertEqual(tuned.solMap, original)

    def test_the_table_is_restored_when_the_call_raises(self):
        original = dict(tuned.solMap)
        with (
            self.assertRaises(RuntimeError),
            probe_module._recording_backends("gemm_a16w16-test"),
        ):
            raise RuntimeError("boom")
        self.assertEqual(tuned.solMap, original)

    def test_the_serving_path_has_no_recording_call(self):
        self.assertNotIn("record_selection", inspect.getsource(tuned))


class TestWrongCandidateIsRejected(unittest.TestCase):
    """The gate both tuners hand to mp_tuner: a NaN output and a 2x output are far
    above the default error ratio. Both tuners use the same default (see
    TestOpusErrRatio). The worker status is checked on a GPU only."""

    def test_error_ratio_is_above_the_default_on_cpu(self):
        limit = GemmCommonTuner.ARG_DEFAULTS["errRatio"]
        reference = torch.randn(64, 128).to(torch.bfloat16)
        for name, wrong in (
            ("half NaN", _half_nan),
            ("all NaN", _all_nan),
            ("2x", _scaled),
        ):
            with self.subTest(candidate=name):
                ratio = checkAllclose(
                    reference, wrong(reference), atol=5e-2, rtol=5e-2, printLog=False
                )
                self.assertGreater(ratio, limit)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_worker_marks_it_mismatch_with_each_tuner_default(self):
        from aiter.utility.mp_tuner import worker

        sys.path.insert(0, os.path.dirname(OPUS_TUNER))
        self.addCleanup(sys.path.remove, os.path.dirname(OPUS_TUNER))
        from opus_gemm_tune import OpusGemmA16W16Tuner

        limits = {
            "GemmA16W16Tuner": GemmA16W16Tuner.ARG_DEFAULTS["errRatio"],
            "OpusGemmA16W16Tuner": OpusGemmA16W16Tuner.ARG_DEFAULTS["errRatio"],
        }
        reference = torch.randn(64, 128, device="cuda").to(torch.bfloat16)
        self.assertEqual(set(limits.values()), {0.05})
        for tuner, limit in limits.items():
            for name, wrong in (("half NaN", _half_nan), ("2x", _scaled)):
                with self.subTest(tuner=tuner, candidate=name):
                    result = worker(
                        0,
                        (name,),
                        wrong,
                        [reference],
                        {"num_warmup": 1, "num_iters": 2},
                        ref=reference,
                        rtol=5e-2,
                        atol=5e-2,
                        tol_err_ratio=limit,
                    )
                    self.assertEqual(result.status, "mismatch")
                    self.assertGreater(result.err_ratio, limit)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_worker_accepts_a_correct_candidate(self):
        from aiter.utility.mp_tuner import worker

        reference = torch.randn(64, 128, device="cuda").to(torch.bfloat16)
        result = worker(
            0,
            ("same",),
            lambda x: x.clone(),
            [reference],
            {"num_warmup": 1, "num_iters": 2},
            ref=reference,
            rtol=5e-2,
            atol=5e-2,
            tol_err_ratio=GemmCommonTuner.ARG_DEFAULTS["errRatio"],
        )
        self.assertEqual(result.status, "ok")


if __name__ == "__main__":
    unittest.main()
