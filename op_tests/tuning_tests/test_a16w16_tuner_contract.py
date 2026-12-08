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
import os
import runpy
import subprocess
import sys
import types
import unittest
from typing import ClassVar
from unittest import mock

import pandas as pd
import torch

import aiter.tuned_gemm as tuned
import csrc.gemm_a16w16.gemm_a16w16_tune as probe_module
from aiter.test_common import checkAllclose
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
            ("opus", "opus_a16w16_k"),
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
                elif tuned.a16w16_selection(config) != self.tuner.expected_selection(
                    row
                ):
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
                selection = tuned.a16w16_selection(config)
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
    """The probe limit and the ``-m`` entry, on CPU with a stub for the op."""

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

    def _probe(self, corrupt, **row):
        def stub_op(inp, weights, **kwargs):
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
            return selection_probe({**self.ROW, **row}, warmup=1, iters=2)

    @staticmethod
    def _wrong_fraction(out):
        out = out.clone()
        out.view(-1)[::12] += 100
        return out

    def test_a_correct_output_passes(self):
        result = self._probe(lambda out: out)
        self.assertEqual(result["err_ratio"], 0.0)
        self.assertEqual(result["latency_us"], 1.0)

    def test_a_nan_output_is_rejected(self):
        for name, wrong in (("half NaN", _half_nan), ("all NaN", _all_nan)):
            with self.subTest(candidate=name), self.assertRaises(AssertionError):
                self._probe(wrong)

    def test_the_limit_is_the_row_err_ratio_plus_the_margin(self):
        with self.assertRaises(AssertionError):
            self._probe(self._wrong_fraction, err_ratio=0.0)
        result = self._probe(self._wrong_fraction, err_ratio=0.05)
        self.assertGreater(result["err_ratio"], 0.05)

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
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("AITER_SELECTION_PROBE_REQUEST", done.stderr)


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
