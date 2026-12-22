# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check of the fmoe winner against the default config (no tuned row).

The winner and the default config run the whole fused_moe on routings the
tuner never times; a winner slower than the default by more than the tolerance
is dropped. The shape's row already on file is timed too, unless it runs the
same kernels: if the winner is dropped it is kept when it passes, else
result_to_csv removes it and the shape falls back to the default; if both
pass, the faster stays. A row fused_moe does not dispatch is kept.
``run_config`` is replaced: each check sees the table and the routings it
would have been called with.
"""

import contextlib
import dataclasses
import functools
import importlib.util
import io
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

KEYS = [
    "gfx",
    "cu_num",
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
]
RESULT_LIST = [
    "block_m",
    "ksplit",
    "us1",
    "kernelName1",
    "err1",
    "us2",
    "kernelName2",
    "err2",
    "us",
    "run_1stage",
    "xbf16",
    "flat",
    "tflops",
    "bw",
    "nt",
]
RESULT = {
    "block_m": 16,
    "ksplit": 0,
    "us1": 100.0,
    "kernelName1": "k1",
    "err1": "0.0%",
    "us2": 90.0,
    "kernelName2": "k2",
    "err2": "0.0%",
    "us": 190.0,
    "run_1stage": 0,
    "xbf16": 0,
    "flat": 0,
    "tflops": 1.0,
    "bw": 1.0,
    "nt": 0,
}

needs_torch = unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)


def ran(us, status="ok"):
    return {"e2e_us": us, "status": status}


def at(result, dispatch):
    """A run_config result with what fused_moe looked up (None: it failed first)."""
    return {**result, "dispatch": dispatch}


@needs_torch
class TestJudgeRow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.tuning.moe.default_check import CHECK_TOLERANCE, judge_row

        cls.judge = staticmethod(judge_row)
        cls.tol = CHECK_TOLERANCE

    WRONG = (
        ran(1.0, "mismatch:err_ratio=0.5(>0.05) (routing 11)"),
        ran(-1, "mismatch:catastrophic err_ratio=0.9(>0.05)"),
        ran(3.0, "error:output is all zeros (kernel produced no output); x"),
        ran(3.0, "error:nonfinite output; x"),
    )
    FAILED = (
        ran(-1, "error:build failed"),
        ran(-1),
        ran(math.inf),
        ran(math.nan),
        ran(3.0, "error:nonfinite reference; x"),
    )
    DEFAULTS = (ran(200.0), *WRONG[:1], *FAILED[:1])

    def row(self, result):
        return at(result, "row")

    def default(self, result):
        return at(result, "default")

    def test_a_row_within_the_tolerance_stays(self):
        default = self.default(ran(200.0))
        self.assertEqual(self.judge(self.row(ran(190.0)), default), "keep")
        at_tol = self.row(ran(200.0 * (1 + self.tol)))
        self.assertEqual(self.judge(at_tol, default), "keep")
        slower = self.row(ran(200.0 * (1 + 2 * self.tol)))
        self.assertEqual(self.judge(slower, default), "drop")

    def test_an_incorrect_output_of_the_row_is_dropped_whatever_the_default(self):
        for row in self.WRONG:
            for default in self.DEFAULTS:
                with self.subTest(row=row["status"], default=default["status"]):
                    self.assertEqual(
                        self.judge(self.row(row), self.default(default)), "drop"
                    )

    def test_an_incorrect_output_not_put_down_to_the_row_is_inconclusive(self):
        wrong = self.WRONG[0]
        cases = (
            (at(wrong, "default"), self.default(ran(200.0))),
            (at(wrong, None), self.default(ran(200.0))),
            (self.row(wrong), at(ran(-1, "error:oom"), None)),
        )
        for row, default in cases:
            with self.subTest(row=row["dispatch"], default=default["dispatch"]):
                self.assertEqual(self.judge(row, default), "inconclusive")

    def test_a_row_that_did_not_run_is_inconclusive(self):
        for row in self.FAILED:
            for default in self.DEFAULTS:
                for dispatch in ("row", None):
                    with self.subTest(row=row, default=default, dispatch=dispatch):
                        self.assertEqual(
                            self.judge(at(row, dispatch), self.default(default)),
                            "inconclusive",
                        )

    def test_a_row_that_runs_stays_when_the_default_does_not(self):
        for default in (*self.WRONG, *self.FAILED):
            for dispatch in ("default", None):
                with self.subTest(default=default, dispatch=dispatch):
                    self.assertEqual(
                        self.judge(self.row(ran(500.0)), at(default, dispatch)),
                        "keep",
                    )

    def test_a_row_without_its_lookup_is_inconclusive_when_the_default_fails(self):
        for default in (*self.WRONG, *self.FAILED):
            for dispatch in ("default", None):
                with self.subTest(default=default, dispatch=dispatch):
                    self.assertEqual(
                        self.judge(at(ran(500.0), None), at(default, dispatch)),
                        "inconclusive",
                    )

    def test_a_run_without_a_lookup_is_told_from_a_failed_one(self):
        from aiter.tuning.moe.default_check import ran_without_lookup

        no_lookup = (at(ran(190.0), None), at(ran(150.0, "mismatch:x"), None))
        for run in no_lookup:
            with self.subTest(run=run["status"]):
                self.assertTrue(ran_without_lookup(self.row(ran(200.0)), run))
        self.assertFalse(ran_without_lookup(at(ran(-1, "error:oom"), None)))
        self.assertFalse(
            ran_without_lookup(self.row(ran(190.0)), self.default(ran(200.0)))
        )

    def test_a_row_fused_moe_does_not_use_is_unused(self):
        for default in (ran(100.0), self.WRONG[0]):
            with self.subTest(default=default["status"]):
                row = at(ran(500.0), "default")
                self.assertEqual(self.judge(row, self.default(default)), "unused")

    def test_a_time_without_both_lookups_is_inconclusive(self):
        cases = (
            (at(ran(190.0), None), self.default(ran(200.0))),
            (self.row(ran(190.0)), at(ran(200.0), None)),
        )
        for row, default in cases:
            with self.subTest(row=row["dispatch"], default=default["dispatch"]):
                self.assertEqual(self.judge(row, default), "inconclusive")


def stage(kernel_name, block_m):
    """A stage launcher as get_2stage_cfgs builds it."""
    return functools.partial(stage, kernel_name, block_m=block_m)


@dataclasses.dataclass
class Metadata:
    stage1: object
    stage2: object
    block_m: int
    extra: object = None


@needs_torch
class TestDispatchSignature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.tuning.moe import default_check

        cls.signature = staticmethod(default_check.dispatch_signature)
        cls.attribution = staticmethod(default_check.attribution)

    def metadata(self, kernel1="k1", block_m=32, extra=None):
        return Metadata(stage(kernel1, block_m), stage("k2", block_m), block_m, extra)

    def test_two_lookups_of_one_config_match(self):
        self.assertEqual(
            self.signature(self.metadata(extra=object())),
            self.signature(self.metadata(extra=object())),
        )

    def test_another_kernel_or_tile_differs(self):
        base = self.signature(self.metadata())
        self.assertNotEqual(base, self.signature(self.metadata(kernel1="k9")))
        self.assertNotEqual(base, self.signature(self.metadata(block_m=64)))

    def test_the_row_same_and_unknown_dispatch_are_told_apart(self):
        row = {"dispatch": self.signature(self.metadata(kernel1="k9"))}
        default = {"dispatch": self.signature(self.metadata())}
        self.assertEqual(self.attribution(row, default), "row")
        self.assertEqual(self.attribution(dict(default), default), "same")
        self.assertEqual(self.attribution({"dispatch": None}, default), "unknown")
        self.assertEqual(self.attribution(row, {"dispatch": None}), "unknown")
        self.assertEqual(self.attribution(ran(190.0), ran(200.0)), "unknown")


@needs_torch
class TestCheckAgainstDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import pandas as pd
        import torch

        from aiter import ActivationType, QuantType
        from aiter.tuning.moe import fused_moe
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        cls.pd = pd
        cls.fused_moe = fused_moe
        cls.gemm_moe_tune = gemm_moe_tune
        bf16 = torch.bfloat16
        # As tune() builds it from the untuned CSV row.
        cls.key = (
            "gfx950",
            np.int64(256),
            np.int64(64),
            np.int64(4096),
            np.int64(384),
            np.int64(128),
            np.int64(8),
            ActivationType.Silu,
            bf16,
            bf16,
            bf16,
            QuantType.No,
            np.int64(1),
            np.int64(0),
        )

    def tuner_and_args(self, *argv):
        tuner = self.gemm_moe_tune.FmoeTuner("checkFmoe", KEYS, RESULT_LIST, "check")
        with mock.patch.object(sys, "argv", ["gemm_moe_tune.py", *argv]):
            return tuner, tuner.parse_args()

    def best_one(self):
        return self.pd.Series({**dict(zip(KEYS, self.key)), **RESULT})

    def check(
        self, tuned, default, on_file=None, on_file_result=None, env_seed=None, argv=()
    ):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("TUNE_MOE_ROUTING_SEED", None)
            if env_seed is not None:
                os.environ["TUNE_MOE_ROUTING_SEED"] = env_seed
            return self._check(tuned, default, on_file, on_file_result, argv)

    def _check(self, tuned, default, on_file, on_file_result, argv):
        tuner, args = self.tuner_and_args(*argv)
        calls = []

        def run(bench_args, shape, table):
            frame = self.pd.read_csv(table)
            calls.append((list(bench_args.bench_routings), shape, frame))
            if frame.empty:
                return {"dispatch": "default", **default}
            kernel = frame.iloc[0]["kernelName1"]
            return {"dispatch": kernel, **(tuned if kernel == "k1" else on_file_result)}

        with (
            mock.patch.object(tuner, "_run_config_with_table", side_effect=run),
            mock.patch.object(tuner, "_row_on_file", return_value=on_file),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            kept = tuner._check_default(self.key, self.best_one(), args)
        self.assertIsNone(args.bench_routings)
        return kept, calls

    def row_on_file(self, **config):
        """The shape's row as get_tuned_gemm_list reads it back from the CSV."""
        row = {**dict(zip(KEYS, map(str, self.key))), **RESULT, **config}
        row["block_m"] = float(row["block_m"])
        return self.pd.Series(row)

    def test_the_row_and_the_default_run_on_unseen_routings(self):
        kept, calls = self.check(ran(190.0), ran(210.0))
        self.assertEqual(kept, "new")
        self.assertEqual([c[0] for c in calls], [[10, 11, 12]] * 2)
        shape = calls[0][1]
        self.assertEqual(list(shape.columns), KEYS)
        self.assertEqual(shape.iloc[0]["act_type"], "ActivationType.Silu")
        tuned_table, default_table = calls[0][2], calls[1][2]
        self.assertEqual(len(tuned_table), 1)
        self.assertEqual(
            (tuned_table.iloc[0]["kernelName1"], tuned_table.iloc[0]["block_m"]),
            ("k1", 16),
        )
        self.assertEqual(tuned_table.iloc[0]["dtype"], "torch.bfloat16")
        self.assertTrue(default_table.empty)
        self.assertEqual(list(default_table.columns), list(tuned_table.columns))

    def test_the_check_skips_routings_the_tuner_timed(self):
        cases = [
            ("11", (), [10, 12, 13]),
            ("1", (), [10, 11, 12]),
            ("5", ("--retime-routings", "10"), [11, 12, 13]),
        ]
        for env_seed, argv, expected in cases:
            with self.subTest(env_seed=env_seed, argv=argv):
                _, calls = self.check(
                    ran(190.0), ran(210.0), env_seed=env_seed, argv=argv
                )
                self.assertEqual([c[0] for c in calls], [expected] * 2)

    def test_a_slower_row_is_dropped(self):
        kept, calls = self.check(ran(230.0), ran(210.0))
        self.assertIsNone(kept)
        self.assertEqual(len(calls), 2)

    def test_a_row_on_file_with_other_kernels_gets_the_same_check(self):
        on_file = self.row_on_file(kernelName1="old1", kernelName2="old2")
        for result, expected in ((ran(205.0), "old"), (ran(220.0), None)):
            with self.subTest(on_file_us=result["e2e_us"]):
                kept, calls = self.check(ran(230.0), ran(210.0), on_file, result)
                self.assertEqual(kept, expected)
                self.assertEqual(len(calls), 3)
                routings, _, table = calls[2]
                self.assertEqual(routings, [10, 11, 12])
                self.assertEqual(
                    list(table.iloc[0][["kernelName1", "kernelName2"]]),
                    ["old1", "old2"],
                )
                self.assertEqual(list(table.columns), list(calls[0][2].columns))

    def test_a_row_on_file_read_back_as_floats_runs_with_integers(self):
        on_file = self.row_on_file(kernelName1="old1", ksplit=2.0)
        _, calls = self.check(ran(230.0), ran(210.0), on_file, ran(205.0))
        table = calls[2][2]
        for col, value in (("block_m", 16), ("ksplit", 2)):
            with self.subTest(col):
                self.assertEqual(table[col].dtype.kind, "i")
                self.assertEqual(table.iloc[0][col], value)

    def test_a_blank_block_m_or_ksplit_is_not_written_as_0(self):
        from aiter.tuning.moe.default_check import table_frame

        row = self.pd.Series({"block_m": float("nan"), "ksplit": 1.0, "nt": 1.0})
        csv = table_frame(["block_m", "ksplit", "nt"], [row]).to_csv(index=False)
        self.assertEqual(csv.splitlines(), ["block_m,ksplit,nt", ",1,1"])

    def test_a_row_fused_moe_did_not_dispatch_is_kept(self):
        not_dispatched = {**ran(230.0), "dispatch": "default"}
        kept, calls = self.check(not_dispatched, ran(210.0), self.row_on_file())
        self.assertEqual(kept, "new")
        self.assertEqual(len(calls), 2)

    def test_a_row_fused_moe_does_not_use_replaces_only_a_dropped_row(self):
        # The tuned row runs as the default (100 us), so it says nothing about
        # the row on file: that one stays unless its own check drops it.
        on_file = self.row_on_file(kernelName1="old1")
        unused = {**ran(100.0), "dispatch": "default"}
        cases = (
            (ran(80.0), "old"),
            (ran(-1, "error:oom"), "old"),
            ({**ran(80.0), "dispatch": "default"}, "old"),
            (ran(130.0), "new"),
            (ran(80.0, "mismatch:x"), "new"),
        )
        for result, expected in cases:
            with self.subTest(on_file=result):
                kept, calls = self.check(unused, ran(100.0), on_file, result)
                self.assertEqual(kept, expected)
                self.assertEqual(len(calls), 3)

    def test_a_row_on_file_fused_moe_did_not_dispatch_is_kept(self):
        on_file = self.row_on_file(kernelName1="old1")
        not_dispatched = {**ran(220.0), "dispatch": "default"}
        kept, calls = self.check(ran(230.0), ran(210.0), on_file, not_dispatched)
        self.assertEqual(kept, "old")
        self.assertEqual(len(calls), 3)

    def test_an_incorrect_row_is_not_kept_when_the_default_fails(self):
        wrong, failed = ran(150.0, "mismatch:err_ratio=0.5"), ran(-1, "error:oom")
        kept, calls = self.check(wrong, failed)
        self.assertEqual(kept, "inconclusive")
        self.assertEqual(len(calls), 2)
        on_file = self.row_on_file(kernelName1="old1")
        kept, calls = self.check(wrong, failed, on_file, ran(205.0))
        self.assertEqual(kept, "old")
        self.assertEqual(len(calls), 3)

    def test_a_row_that_did_not_run_leaves_the_csv(self):
        on_file = self.row_on_file(kernelName1="old1")
        for row_on_file in (on_file, None):
            with self.subTest(on_file=row_on_file is not None):
                kept, calls = self.check(
                    ran(-1, "error:build failed"), ran(210.0), row_on_file
                )
                self.assertEqual(kept, "inconclusive")
                self.assertEqual(len(calls), 2)

    def test_an_incorrect_row_not_put_down_to_it_is_never_written(self):
        wrong = ran(150.0, "mismatch:err_ratio=0.5")
        cases = (
            ("default fails before its lookup", wrong, at(ran(-1, "error:oom"), None)),
            ("same launch as the default", at(wrong, "default"), ran(210.0)),
            ("no lookup", at(wrong, None), ran(210.0)),
        )
        on_file = self.row_on_file(kernelName1="old1")
        for name, tuned, default in cases:
            for row_on_file in (None, on_file):
                with self.subTest(name, on_file=row_on_file is not None):
                    kept, calls = self.check(tuned, default, row_on_file, ran(200.0))
                    self.assertEqual(kept, "inconclusive")
                    self.assertEqual(len(calls), 2)

    def test_a_correct_row_without_both_lookups_is_not_judged(self):
        cases = (
            (at(ran(190.0), None), ran(210.0)),
            (ran(190.0), at(ran(210.0), None)),
        )
        for tuned, default in cases:
            with self.subTest(tuned=tuned.get("dispatch", "k1")):
                kept, calls = self.check(tuned, default)
                self.assertEqual(kept, "inconclusive")
                self.assertEqual(len(calls), 2)

    def test_nothing_that_runs_leaves_the_shape_untuned(self):
        oom = ran(-1, "error:oom")
        self.assertEqual(self.check(oom, oom)[0], "inconclusive")
        wrong = ran(150.0, "mismatch:x")
        on_file = self.row_on_file(kernelName1="old1")
        for result in (oom, ran(200.0, "mismatch:y")):
            with self.subTest(on_file=result["status"]):
                kept, calls = self.check(wrong, oom, on_file, result)
                self.assertEqual(kept, "inconclusive")
                self.assertEqual(len(calls), 3)

    def test_a_row_on_file_is_removed_only_if_it_runs(self):
        on_file = self.row_on_file(kernelName1="old1")
        cases = ((ran(-1, "error:oom"), "old"), (ran(200.0, "mismatch:x"), None))
        for result, expected in cases:
            with self.subTest(on_file=result["status"]):
                kept, calls = self.check(ran(230.0), ran(210.0), on_file, result)
                self.assertEqual(kept, expected)
                self.assertEqual(len(calls), 3)

    def test_the_dispatch_is_the_last_config_fused_moe_looked_up(self):
        import aiter.fused_moe as op
        from aiter.tuning.moe.default_check import dispatch_signature, shape_frame

        tuner, args = self.tuner_and_args()
        shape = shape_frame(KEYS, self.key)
        discarded = Metadata(stage("row", 16), stage("row2", 16), 16)
        resolved = Metadata(stage("heuristic", 32), stage("h2", 32), 32)
        lookup = mock.Mock(side_effect=[discarded, resolved])

        def looks_up_twice(_args):
            op.get_2stage_cfgs("shape")
            op.get_2stage_cfgs("shape", exclude_mxmoe=True)
            return [ran(190.0)]

        def fails(_args):
            raise RuntimeError("kernel failed")

        with mock.patch.object(op, "get_2stage_cfgs", lookup):
            with mock.patch.object(tuner, "run_config", side_effect=looks_up_twice):
                result = tuner._run_config_with_table(args, shape, "t.csv")
            self.assertEqual(result["dispatch"], dispatch_signature(resolved))
            self.assertIs(op.get_2stage_cfgs, lookup)
            with mock.patch.object(tuner, "run_config", return_value=[ran(190.0)]):
                result = tuner._run_config_with_table(args, shape, "t.csv")
            self.assertIsNone(result["dispatch"])
            with (
                mock.patch.object(tuner, "run_config", side_effect=fails),
                self.assertRaises(RuntimeError),
            ):
                tuner._run_config_with_table(args, shape, "t.csv")
            self.assertIs(op.get_2stage_cfgs, lookup)

    def test_a_faster_row_on_file_stays_when_the_tuned_row_passes(self):
        on_file = self.row_on_file(kernelName1="old1", kernelName2="old2")
        cases = (
            (ran(80.0), "old"),
            (ran(99.0), "new"),
            (ran(99.5), "new"),
            (ran(80.0, "mismatch:x"), "new"),
            (ran(-1, "error:oom"), "new"),
            ({**ran(80.0), "dispatch": "default"}, "new"),
        )
        for result, expected in cases:
            with self.subTest(on_file=result):
                kept, calls = self.check(ran(99.0), ran(100.0), on_file, result)
                self.assertEqual(kept, expected)
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[2][0], [10, 11, 12])

    def test_a_passing_row_is_not_timed_against_the_same_kernels_on_file(self):
        kept, calls = self.check(ran(99.0), ran(100.0), self.row_on_file())
        self.assertEqual(kept, "new")
        self.assertEqual(len(calls), 2)

    def test_a_row_on_file_with_the_same_kernels_is_not_timed_again(self):
        kept, calls = self.check(ran(230.0), ran(210.0), self.row_on_file())
        self.assertIsNone(kept)
        self.assertEqual(len(calls), 2)

    def test_same_config_reads_csv_cells(self):
        from aiter.tuning.moe.default_check import same_config

        winner = {**RESULT, "kernelName2": None}
        on_file = {**RESULT, "block_m": 16.0, "kernelName2": float("nan")}
        self.assertTrue(same_config(winner, on_file))
        self.assertFalse(same_config(winner, {**on_file, "nt": 1}))

    def test_the_checks_run_with_online_tune_off(self):
        from aiter.tuning.moe.default_check import shape_frame

        tuner, args = self.tuner_and_args()
        shape = shape_frame(KEYS, self.key)
        seen = []

        def run_config(_args):
            seen.append(
                (os.environ.get("AITER_ONLINE_TUNE"), os.environ["AITER_CONFIG_FMOE"])
            )
            if len(seen) == 2:
                raise RuntimeError("kernel failed")
            return [ran(190.0)]

        for before in ("1", None):
            with self.subTest(online_tune=before), mock.patch.dict(os.environ, {}):
                os.environ.pop("AITER_ONLINE_TUNE", None)
                os.environ["AITER_CONFIG_FMOE"] = "prod.csv"
                if before is not None:
                    os.environ["AITER_ONLINE_TUNE"] = before
                seen.clear()
                with mock.patch.object(tuner, "run_config", side_effect=run_config):
                    tuner._run_config_with_table(args, shape, "tuned.csv")
                    with self.assertRaises(RuntimeError):
                        tuner._run_config_with_table(args, shape, "default.csv")
                self.assertEqual(seen, [("0", "tuned.csv"), ("0", "default.csv")])
                self.assertEqual(os.environ.get("AITER_ONLINE_TUNE"), before)
                self.assertEqual(os.environ["AITER_CONFIG_FMOE"], "prod.csv")

    def test_row_on_file_finds_the_shape_in_the_output_csv(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "tuned.csv")
            tuner, args = self.tuner_and_args("-o", path)
            self.assertIsNone(tuner._row_on_file(self.key, args))
            rows = [
                self.row_on_file(kernelName1="old1"),
                self.row_on_file(kernelName1="other", token="32"),
            ]
            self.pd.DataFrame(rows).to_csv(path, index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                row = tuner._row_on_file(self.key, args)
        self.assertEqual(row["kernelName1"], "old1")

    def test_row_on_file_skips_the_flydsl_fallback_row(self):
        main = self.row_on_file(kernelName1="flydsl_main", _tag="")
        fallback = self.row_on_file(kernelName1="cktile_bm32", _tag="flydsl_fallback")
        for rows in ([main, fallback], [fallback, main]):
            with self.subTest(order=[r["_tag"] for r in rows]):
                with tempfile.TemporaryDirectory() as root:
                    path = str(Path(root) / "tuned.csv")
                    tuner, args = self.tuner_and_args("-o", path)
                    self.pd.DataFrame(rows).to_csv(path, index=False)
                    with contextlib.redirect_stdout(io.StringIO()):
                        row = tuner._row_on_file(self.key, args)
                self.assertEqual(row["kernelName1"], "flydsl_main")

    def test_when_the_check_is_skipped(self):
        tuner, args = self.tuner_and_args()
        self.assertTrue(tuner._checks_default(args))
        tuner, args = self.tuner_and_args("--no-default-check")
        self.assertFalse(tuner._checks_default(args))
        with contextlib.redirect_stdout(io.StringIO()):
            tuner, args = self.tuner_and_args("--ep-size", "8")
            self.assertFalse(tuner._checks_default(args))
            tuner, args = self.tuner_and_args()
            with mock.patch.object(self.fused_moe, "TUNE_MOE_EXPERT_BALANCE", True):
                self.assertFalse(tuner._checks_default(args))
            power = mock.Mock(measures_power=True)
            with mock.patch.object(tuner, "policy_for", return_value=power):
                self.assertFalse(tuner._checks_default(args))
            tuner.swiglu_limit = 7.0
            self.assertFalse(tuner._checks_default(args))

    def test_result_to_csv_removes_a_dropped_shape_already_on_file(self):
        tuner, _ = self.tuner_and_args()
        tuner.dropped_keys = frozenset({tuner.lookup_key(dict(zip(KEYS, self.key)))})
        on_file = {
            "gfx": "gfx950",
            "cu_num": 256,
            "model_dim": 4096,
            "inter_dim": 384,
            "expert": 128,
            "topk": 8,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.bfloat16",
            "q_dtype_w": "torch.bfloat16",
            "q_type": "QuantType.No",
            "use_g1u1": 1,
            "doweight_stage1": 0,
            **RESULT,
        }
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "tuned.csv")
            self.pd.DataFrame(
                [{**on_file, "token": 64}, {**on_file, "token": 32}]
            ).to_csv(path, index=False)
            update = self.pd.DataFrame([{**on_file, "token": 16}])
            with contextlib.redirect_stdout(io.StringIO()):
                tuner.result_to_csv(update[tuner.columns], path)
            saved = self.pd.read_csv(path, dtype=str)
        self.assertEqual(sorted(saved["token"]), ["16", "32"])

    def test_a_settled_shape_does_not_fail_the_tune(self):
        tuner, _ = self.tuner_and_args()
        row = dict(zip(KEYS, self.key))
        for col in ("act_type", "dtype", "q_dtype_a", "q_dtype_w", "q_type"):
            row[col] = str(row[col])
        tuner.untunedf = self.pd.DataFrame([row])
        tuner.tune_start_time = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                tuner.tune_summary("Done")
            tuner.settled_keys = frozenset({tuner.lookup_key(row)})
            tuner.tune_summary("Done")
        self.assertEqual(len(tuner.untunedf), 1)

    def test_a_settled_per_128x128_fp8_shape_does_not_fail_the_tune(self):
        import torch

        from aiter import QuantType, dtypes

        tuner, _ = self.tuner_and_args()
        fnuz = torch.float8_e4m3fnuz
        row = dict(zip(KEYS, self.key))
        row.update(q_dtype_a=fnuz, q_dtype_w=fnuz, q_type=QuantType.per_128x128)
        for col in ("act_type", "dtype", "q_dtype_a", "q_dtype_w", "q_type"):
            row[col] = str(row[col])
        # post_process gets the key of the tasks, built from the converted row.
        fp8 = dtypes.normalize_fp8_dtype(fnuz)
        timed = dict(zip(KEYS, self.key))
        timed.update(q_dtype_a=fp8, q_dtype_w=fp8, q_type=QuantType.per_1x128)
        tuner.untunedf = self.pd.DataFrame([row])
        tuner.tune_start_time = time.time()
        tuner.settled_keys = frozenset({tuner.lookup_key(timed)})
        with contextlib.redirect_stdout(io.StringIO()):
            tuner.tune_summary("Done")
        self.assertEqual(len(tuner.untunedf), 1)

    def test_an_interrupted_result_to_csv_keeps_the_old_file(self):
        tuner, _ = self.tuner_and_args()
        tuner.dropped_keys = frozenset({tuner.lookup_key(dict(zip(KEYS, self.key)))})

        def cut(df, target, *args, **kwargs):
            # Dies after the header, as a killed tuner would.
            if isinstance(target, str):
                with open(target, "w") as f:
                    f.write("gfx,cu_num\n")
            else:
                target.write("gfx,cu_num\n")
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "tuned.csv"
            self.pd.DataFrame([self.row_on_file()]).to_csv(path, index=False)
            before = path.read_bytes()
            with (
                mock.patch.object(self.pd.DataFrame, "to_csv", cut),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(KeyboardInterrupt),
            ):
                tuner.result_to_csv(self.pd.DataFrame(), str(path))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(
                sorted(p.name for p in Path(root).iterdir()), ["tuned.csv"]
            )

    def test_result_to_csv_with_only_a_dropped_shape_and_no_file(self):
        tuner, _ = self.tuner_and_args()
        tuner.dropped_keys = frozenset({tuner.lookup_key(dict(zip(KEYS, self.key)))})
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / "tuned.csv")
            with contextlib.redirect_stdout(io.StringIO()):
                tuner.result_to_csv(self.pd.DataFrame(), path)
            saved = self.pd.read_csv(path)
        self.assertTrue(saved.empty)
        self.assertIn("run_1stage", saved.columns)


if __name__ == "__main__":
    unittest.main()
