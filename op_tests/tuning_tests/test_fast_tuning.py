# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only regression tests for lightweight tuning scans."""

import csv
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# CI executes this file directly; imports and fixtures must use this checkout.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


class TestFastScanCliSafety(unittest.TestCase):
    def test_generic_fmoe_rejects_fast_scan_before_dispatch(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.FmoeTuner.__new__(gemm_moe_tune.FmoeTuner)
        args = SimpleNamespace(fast_scan=True)
        with (
            mock.patch.object(
                gemm_moe_tune,
                "mp_tuner",
                side_effect=AssertionError("generic candidates were dispatched"),
            ),
            self.assertRaisesRegex(ValueError, "requires --mxfp4-flydsl"),
        ):
            tuner.tune(None, None, args)

    def test_generic_parser_does_not_expose_fast_scan(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.FmoeTuner("testFmoe", [], [], "test parser")

        self.assertNotIn("--fast-scan", tuner.parser._option_string_actions)

    def test_mxfp4_parser_accepts_explicit_fast_scan_controls(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner("testMxfp4", [], [], "test parser")
        argv = [
            "gemm_moe_tune.py",
            "--mxfp4-flydsl",
            "--fast-scan",
            "--fast-scan-warmup-accuracy-checks",
            "2",
            "--fast-scan-iters",
            "7",
            "--fast-scan-final-iters",
            "31",
            "--fast-scan-finalists",
            "4",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = tuner.parse_args()

        self.assertTrue(args.fast_scan)
        self.assertEqual(args.fast_scan_warmup_accuracy_checks, 2)
        self.assertEqual(args.fast_scan_iters, 7)
        self.assertEqual(args.fast_scan_final_iters, 31)
        self.assertEqual(args.fast_scan_finalists, 4)

        for option in ("--fast-scan-iters", "--fast-scan-final-iters"):
            with (
                self.subTest(option=option),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "gemm_moe_tune.py",
                        "--mxfp4-flydsl",
                        "--fast-scan",
                        option,
                        "1",
                    ],
                ),
                self.assertRaises(SystemExit),
            ):
                tuner.parse_args()


class TestMxfp4ActivationPrecision(unittest.TestCase):
    def setUp(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        self.moe = moe
        self.row = {
            "gfx": "gfx950",
            "cu_num": 256,
            "token": 64,
            "model_dim": 512,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": str(moe.dtypes.bf16),
            "q_dtype_a": "torch.float8_e4m3fn",
            "q_dtype_w": str(moe.dtypes.fp4x2),
            "q_type": str(moe.QuantType.per_1x32),
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        self.tuner = moe.Mxfp4FlydslTuner.__new__(moe.Mxfp4FlydslTuner)
        self.tuner.keys = list(self.row)
        self.tuner._configuration = {"swiglu_limit": None}

    def test_pairs_match_csv_precision_and_sort_block(self):
        from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

        for dtype, precision in (
            (str(self.moe.dtypes.fp4x2), "fp4"),
            ("torch.float8_e4m3fn", "fp8"),
        ):
            row = dict(self.row, q_dtype_a=dtype)
            self.assertIsNone(self.tuner._unsupported_row_reason(row))
            for full in (False, True):
                with self.subTest(precision=precision, full=full):
                    candidates = self.tuner._candidate_rows(row, full_search=full)
                    self.assertTrue(candidates)
                    # BM16 has no FP8 variant, so A8W4 keeps every larger BM.
                    if precision == "fp8":
                        self.assertEqual(
                            {c["block_m"] for c in candidates}, {32, 64, 128}
                        )
                    if not full:
                        plan = self.tuner._staged_candidate_plan(row)
                        self.assertEqual(len(plan.pairs), len(candidates))
                    for candidate in candidates:
                        g1 = self.moe._parse_mxfp4_g1_kname(candidate["kernelName1"])
                        g2 = parse_flydsl_v2_gemm2_kernel(candidate["kernelName2"])
                        self.assertEqual(
                            (g1["a_dtype"], g1["out_dtype"]), (precision,) * 2
                        )
                        self.assertEqual(
                            (g2["a_dtype"], g2["b_dtype"]), (precision, "fp4")
                        )
                        self.assertEqual(g1["BM"], g2["tile_m"])
                        self.assertEqual(g1["BM"], g2["sort_block_m"])

    def test_a8w4_validates_activation_and_weight_layout(self):
        self.assertIsNone(
            self.tuner._unsupported_row_reason(dict(self.row, gate_mode="interleave"))
        )
        for column, value in (
            ("gate_mode", "separated"),
            ("q_dtype_a", "torch.float16"),
            ("q_dtype_w", "torch.float8_e4m3fn"),
        ):
            with self.subTest(column=column):
                reason = self.tuner._unsupported_row_reason(
                    dict(self.row, **{column: value})
                )
                self.assertIn(column, reason)

        candidate = self.tuner._candidate_rows(self.row)[0]
        candidate["kernelName2"] = candidate["kernelName2"].replace("afp8", "afp4")
        with self.assertRaisesRegex(ValueError, "GEMM2 a_dtype must be fp8"):
            self.moe.build_staged_candidate_plan(self.row, [candidate])

    def test_ep_drops_scatter_and_partial_dispatch_buffers(self):
        from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

        situv2 = dict(self.row, act_type="ActivationType.Situv2")

        def epilogs(tuner):
            return {
                parse_flydsl_v2_gemm2_kernel(c["kernelName2"])["epilog"]
                for c in tuner._candidate_rows(situv2)
            }

        self.assertIn("scatter", epilogs(self.tuner))
        self.tuner._configuration = {"swiglu_limit": None, "ep_size": 32}
        self.assertEqual(epilogs(self.tuner), {"atomic", "reduce"})
        self.assertIsNone(self.tuner._unsupported_row_reason(situv2))
        self.assertIn(
            "multiple of 32",
            self.tuner._unsupported_row_reason(dict(situv2, token=48)),
        )
        # The runtime limits only A4W4 to SiTUv2 under EP.
        self.assertIsNone(self.tuner._unsupported_row_reason(self.row))
        a4w4 = dict(self.row, q_dtype_a=str(self.moe.dtypes.fp4x2))
        self.assertIn("SiTUv2", self.tuner._unsupported_row_reason(a4w4))
        self.assertEqual(self.moe.Mxfp4FlydslTuner._stage2_ep_args({}), {})
        ep_data = {"expert_mask": "mask", "topk_ids": "ids"}
        self.assertEqual(
            self.moe.Mxfp4FlydslTuner._stage2_ep_args(ep_data),
            {"expert_mask": "mask", "topk_ids": "ids", "use_valid_token_count": True},
        )

    def test_ep_drops_bm16_for_both_precisions(self):
        a8w4 = dict(self.row, act_type="ActivationType.Situv2")
        a4w4 = dict(a8w4, q_dtype_a=str(self.moe.dtypes.fp4x2))

        def block_ms(row):
            return {c["block_m"] for c in self.tuner._candidate_rows(row)}

        self.assertIn(16, block_ms(dict(a4w4, token=4)))
        self.tuner._configuration = {"swiglu_limit": None, "ep_size": 32}
        # Rank 0 gets about 4 local routes over 8 experts, so M_est is 1, which
        # the M_est rules hand to BM16 only.
        self.assertLess(self.tuner._m_est(a4w4), 4)
        for row in (a4w4, a8w4):
            with self.subTest(q_dtype_a=row["q_dtype_a"]):
                self.assertIsNone(self.tuner._unsupported_row_reason(row))
                self.assertEqual(block_ms(row), {32, 64, 128})

    def test_fast_scan_prepares_mxfp8_shared_fixture(self):
        args = SimpleNamespace(
            fast_scan=True, timeout=0, warmup=1, iters=2, errRatio=0.1
        )
        candidate = self.tuner._candidate_rows(self.row)[0]

        def run_candidate(row, result, args, **kwargs):
            self.assertEqual(kwargs["data"], "mxfp8 fixture")
            self.assertEqual(kwargs["reference"], "mxfp8 reference")
            result.update(us=1.0, _err=0.01)
            return 1.0

        with (
            mock.patch.object(self.tuner, "_candidate_rows", return_value=[candidate]),
            mock.patch.object(self.tuner, "_precompile_candidates"),
            mock.patch.object(
                self.tuner, "_prepare_case", return_value="mxfp8 fixture"
            ) as prepare,
            mock.patch.object(self.tuner, "_torch_ref", return_value="mxfp8 reference"),
            mock.patch.object(self.tuner, "_run_candidate", side_effect=run_candidate),
        ):
            winner = self.tuner._tune_one_shape(self.row, args)

        self.assertEqual(prepare.call_args.kwargs["a_dtype"], "fp8")
        self.assertEqual(winner["kernelName1"], candidate["kernelName1"])


class TestCkBlockscaleSplitkCandidates(unittest.TestCase):
    def setUp(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        self.moe = moe
        self.tuner = moe.FmoeTuner("testFmoe", [], [], "test splitk")
        self.tuner.swiglu_limit = None

    def _stage1_tasks(self, act_type, model_dim=6144):
        moe = self.moe
        key = (
            "gfx950",
            256,
            1,
            model_dim,
            256,
            257,
            9,
            act_type,
            moe.dtypes.bf16,
            moe.dtypes.fp8,
            moe.dtypes.fp8,
            moe.QuantType.per_1x128,
            1,
            0,
        )
        tasks = self.tuner.gen_2stages_task(key, [16, 32, 64, 128])
        return [task for task in tasks if task[0][1] == "stage1"]

    def test_eligible_keys_queue_splitk_tasks(self):
        Act = self.moe.ActivationType
        # Splits 2..8 that leave model_dim // splitk a multiple of 128.
        for act_type in (Act.Silu, Act.Gelu):
            for model_dim, splits in ((6144, {2, 3, 4, 6, 8}), (7168, {2, 4, 7, 8})):
                with self.subTest(act_type=act_type, model_dim=model_dim):
                    tasks = self._stage1_tasks(act_type, model_dim)
                    splitk_tasks = [t for t in tasks if t[5].get("splitk")]
                    self.assertTrue(splitk_tasks)
                    self.assertEqual({t[5]["splitk"] for t in splitk_tasks}, splits)
                    for task in tasks:
                        tag, kernel, kwargs = task[0], task[4][3], task[5]
                        if kwargs["splitk"]:
                            self.assertIn("Splitk", kernel)
                            self.assertEqual(tag[2], f"{kernel}_sk{kwargs['splitk']}")
                        else:
                            self.assertNotIn("Splitk", kernel)
                            self.assertEqual(tag[2], kernel)
                    # fp8 output: a byte comparison rejects correct split-K results.
                    self.assertTrue(
                        all(t[12] is self.moe.cosine_diff_compare for t in tasks)
                    )

    def test_ineligible_keys_queue_no_splitk_tasks(self):
        Act = self.moe.ActivationType
        cases = (
            ("clamped", Act.Silu, 6144, 7.0),
            ("gelu_tanh", Act.GeluTanh, 6144, None),
            ("no_valid_split", Act.Silu, 11 * 128, None),
        )
        for name, act_type, model_dim, limit in cases:
            with self.subTest(case=name):
                self.tuner.swiglu_limit = limit
                tasks = self._stage1_tasks(act_type, model_dim)
                self.assertTrue(tasks)
                self.assertFalse([t[0][2] for t in tasks if t[5].get("splitk")])
                self.assertFalse([t[0][2] for t in tasks if "_sk" in t[0][2]])


class TestMxfp4AccuracyFunnel(unittest.TestCase):
    @staticmethod
    def _candidate(name):
        return {"kernelName1": f"g1_{name}", "kernelName2": f"g2_{name}", "us": 0}

    @staticmethod
    def _pipeline_data():
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        # Timing passes each pipeline input to run_perftest positionally.
        inputs = gemm_moe_tune.Mxfp4FlydslTuner._PORT_E2E_INPUTS
        return {key: f"fixture:{key}" for key in inputs}

    def test_performance_finalists_keep_global_fastest(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        candidates = [self._candidate(f"candidate_{i}") for i in range(6)]
        for index, candidate in enumerate(candidates):
            candidate.update(us=100.0 + index * 0.2, err1=0.01 * (6 - index))

        finalists = gemm_moe_tune._select_mxfp4_performance_finalists(
            candidates, finalist_count=5
        )

        self.assertEqual(
            [candidate["us"] for candidate in finalists],
            [100.0, 100.2, 100.4, 100.6, 100.8],
        )
        self.assertIs(finalists[0], candidates[0])

    def test_final_global_gate_prefers_accuracy_without_chaining(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        fastest = self._candidate("fastest")
        fastest.update(us=100.0, err1=0.03)
        accurate_tie = self._candidate("accurate_tie")
        accurate_tie.update(us=100.9, err1=0.01)
        chained_only = self._candidate("chained_only")
        chained_only.update(us=101.8, err1=0.001)

        selected = gemm_moe_tune._select_mxfp4_finalist(
            [chained_only, fastest, accurate_tie]
        )

        self.assertIs(selected, accurate_tie)

    def test_final_global_gate_includes_exactly_one_percent(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        fastest = self._candidate("fastest")
        fastest.update(us=100.0, err1=0.03)
        accurate_boundary = self._candidate("accurate_boundary")
        accurate_boundary.update(us=101.0, err1=0.01)

        selected = gemm_moe_tune._select_mxfp4_finalist([fastest, accurate_boundary])

        self.assertIs(selected, accurate_boundary)

    def test_accuracy_promotion_selects_best_candidate_outside_speed_set(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        fast = self._candidate("fast")
        fast.update(us=100.0, err1=0.03)
        speed_finalist = self._candidate("speed_finalist")
        speed_finalist.update(us=100.5, err1=0.02)
        accuracy_candidate = self._candidate("accuracy_candidate")
        accuracy_candidate.update(us=102.0, err1=0.001)

        promoted = gemm_moe_tune._select_mxfp4_accuracy_promotion(
            [fast, speed_finalist, accuracy_candidate],
            [fast, speed_finalist],
        )

        self.assertIs(promoted, accuracy_candidate)

    def test_accuracy_promotion_skips_accurate_speed_finalist(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        globally_accurate = self._candidate("globally_accurate")
        globally_accurate.update(us=100.0, err1=0.001)
        next_accurate = self._candidate("next_accurate")
        next_accurate.update(us=102.0, err1=0.002)
        less_accurate = self._candidate("less_accurate")
        less_accurate.update(us=103.0, err1=0.01)

        promoted = gemm_moe_tune._select_mxfp4_accuracy_promotion(
            [globally_accurate, next_accurate, less_accurate],
            [globally_accurate],
        )

        self.assertIs(promoted, next_accurate)

    def test_inaccurate_candidate_is_rejected_before_timing(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        row = {
            "expert": 8,
            "model_dim": 256,
            "inter_dim": 256,
            "token": 1,
            "topk": 2,
            "act_type": "ActivationType.Silu",
        }
        args = SimpleNamespace(fast_scan=True, errRatio=0.1, warmup=1, iters=1)
        with (
            mock.patch.object(tuner, "_port_e2e", return_value="output"),
            mock.patch.object(gemm_moe_tune, "cosine_diff_compare", return_value=0.2),
            mock.patch(
                "aiter.test_common.run_perftest",
                side_effect=AssertionError("inaccurate candidate was timed"),
            ),
            self.assertRaisesRegex(RuntimeError, "cosine err_ratio"),
        ):
            tuner._run_candidate(
                row,
                self._candidate("bad"),
                args,
                data="fixture",
                reference="reference",
            )

    def test_finalists_are_revalidated_and_failures_are_discarded(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        fast = self._candidate("fast_bad")
        accurate = self._candidate("accurate")
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        calls = []

        def run_candidate(_row, candidate, _args, **kwargs):
            calls.append((candidate["kernelName1"], kwargs))
            if kwargs.get("num_iters") == 10:
                candidate["us"] = 1.0 if "fast_bad" in candidate["kernelName1"] else 2.0
                return candidate["us"]
            if "fast_bad" in candidate["kernelName1"]:
                raise gemm_moe_tune.Mxfp4AccuracyError("finalist accuracy regression")
            candidate["us"] = 2.0
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=[fast, accurate]),
            mock.patch.object(
                tuner, "_precompile_candidates", return_value=(2, 0)
            ) as precompile,
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            best = tuner._tune_one_shape(row, args)

        self.assertEqual(best["kernelName1"], "g1_accurate")
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(kwargs["reference"] == "reference" for _, kwargs in calls))
        self.assertEqual([call[1]["num_warmup"] for call in calls], [1, 1, 0, 0])
        self.assertEqual([call[1]["num_iters"] for call in calls], [10, 10, 100, 100])
        precompile.assert_called_once()

    def test_finalist_failures_backfill_from_coarse_survivors(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        candidates = [self._candidate(f"candidate_{i}") for i in range(1, 5)]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        calls = []

        def run_candidate(_row, candidate, _args, **kwargs):
            name = candidate["kernelName1"]
            calls.append((name, kwargs["num_iters"]))
            if kwargs["num_iters"] == 10:
                order = {
                    "g1_candidate_1": (1.0, 0.01),
                    "g1_candidate_2": (2.0, 0.02),
                    "g1_candidate_3": (3.0, 0.001),
                    "g1_candidate_4": (4.0, 0.002),
                }
                candidate["us"], candidate["err1"] = order[name]
                return candidate["us"]
            if name in {"g1_candidate_1", "g1_candidate_2", "g1_candidate_3"}:
                raise gemm_moe_tune.Mxfp4AccuracyError("final validation failed")
            candidate["us"] = 4.0
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(4, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            best = tuner._tune_one_shape(row, args)

        self.assertEqual(best["kernelName1"], "g1_candidate_4")
        self.assertEqual(
            [name for name, iters in calls if iters == 100],
            [
                "g1_candidate_1",
                "g1_candidate_2",
                "g1_candidate_3",
                "g1_candidate_4",
            ],
        )

    def test_backfill_is_latency_ordered_after_accuracy_promotion(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        candidates = [self._candidate(f"candidate_{i}") for i in range(10)]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=5,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        final_calls = []

        def run_candidate(_row, candidate, _args, **kwargs):
            name = candidate["kernelName1"]
            index = int(name.rsplit("_", 1)[1])
            if kwargs["num_iters"] == 10:
                candidate["us"] = 100.0 + index * 0.1
                candidate["err1"] = 0.001 if index == 9 else 0.01 + index * 1e-4
                return candidate["us"]

            final_calls.append(name)
            if index in {*range(5), 9}:
                raise gemm_moe_tune.Mxfp4AccuracyError("final validation failed")
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(10, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            tuner._tune_one_shape(row, args)

        self.assertEqual(
            final_calls,
            [
                "g1_candidate_0",
                "g1_candidate_1",
                "g1_candidate_2",
                "g1_candidate_3",
                "g1_candidate_4",
                "g1_candidate_9",
                "g1_candidate_5",
                "g1_candidate_6",
                "g1_candidate_7",
                "g1_candidate_8",
            ],
        )

    def test_warmup_outputs_are_accuracy_checks_outside_timing(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        # _run_candidate finishes by building the tuned row through calculate(),
        # which needs the real 14-column key layout.
        tuner = gemm_moe_tune.Mxfp4FlydslTuner(
            "testMxfp4",
            [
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
            ],
            [],
            "test parser",
        )
        args = SimpleNamespace(fast_scan=True, errRatio=0.1, warmup=1, iters=10)
        row = {
            "gfx": "gfx950",
            "cu_num": 256,
            "expert": 8,
            "model_dim": 256,
            "inter_dim": 256,
            "token": 1,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }

        def run_perftest(operation, *inputs, **kwargs):
            self.assertEqual(kwargs["num_warmup"], 0)
            self.assertEqual(kwargs["num_iters"], 10)
            self.assertFalse(kwargs.get("use_cuda_event", False))
            self.assertEqual(kwargs["profile_warm_iters"], 0)
            self.assertEqual(kwargs["num_rotate_args"], 1)
            self.assertIsNone(kwargs.get("working_set_bytes"))
            return operation(*inputs), 7.0

        with (
            mock.patch.object(tuner, "_working_set") as working_set,
            mock.patch.object(
                tuner, "_port_e2e", side_effect=["warm", "timed"]
            ) as port,
            mock.patch.object(
                gemm_moe_tune,
                "cosine_diff_compare",
                side_effect=[0.01, 0.02],
            ) as compare,
            mock.patch("aiter.test_common.run_perftest", side_effect=run_perftest),
        ):
            candidate = self._candidate("accurate")
            candidate.update(err1=0.03, err2=0.025, block_m=16)
            tuner._run_candidate(
                row,
                candidate,
                args,
                data=self._pipeline_data(),
                reference="reference",
                num_warmup=1,
                num_iters=10,
            )

        working_set.assert_not_called()
        self.assertEqual(port.call_count, 2)
        self.assertEqual(compare.call_count, 2)
        # err1/err2 keep the upstream percent-string display format; the raw
        # ratio used by the funnel lives in the private _err key.
        self.assertEqual(candidate["err1"], "3.0%")
        self.assertEqual(candidate["err2"], "3.0%")
        self.assertEqual(candidate["_err"], 0.03)

    def test_shared_reference_uses_tuned_swiglu_limit(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=1,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        limits = []

        def torch_ref(_data, _topk, _dtype, _activation, swiglu_limit=None):
            limits.append(swiglu_limit)
            return "reference"

        def run_candidate(_row, candidate, _args, **kwargs):
            candidate["us"] = 1.0
            return 1.0

        with (
            mock.patch.dict(os.environ, {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"}),
            mock.patch.object(
                tuner, "_candidate_rows", return_value=[self._candidate("accurate")]
            ),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(1, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", side_effect=torch_ref),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            tuner._tune_one_shape(row, args)

        # The shared fast-scan reference must apply the same clamp that every
        # candidate's kernel launch applies, or setting the tuning limit rejects
        # all candidates against an unclamped reference.
        self.assertEqual(limits, [3.5])

    def test_candidate_kernel_and_reference_share_the_tuned_swiglu_limit(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        tuner.keys = [
            "token",
            "model_dim",
            "inter_dim",
            "expert",
            "topk",
            "act_type",
        ]
        args = SimpleNamespace(fast_scan=False, errRatio=0.1, warmup=1, iters=10)
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
        }
        limits = []

        def port_e2e(*_args, **kwargs):
            limits.append(kwargs.get("swiglu_limit"))
            return "out"

        with (
            mock.patch.dict(os.environ, {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"}),
            mock.patch.object(tuner, "_port_e2e", side_effect=port_e2e),
            mock.patch.object(tuner, "_torch_ref", return_value="ref") as torch_ref,
            mock.patch.object(tuner, "_working_set", return_value=512) as working_set,
            mock.patch.object(gemm_moe_tune, "cosine_diff_compare", return_value=0.01),
            mock.patch.object(tuner, "calculate", return_value=(0.0, 0.0)),
            mock.patch(
                "aiter.test_common.run_perftest",
                side_effect=lambda operation, *inputs, **kwargs: (
                    operation(*inputs),
                    5.0,
                ),
            ) as timed,
        ):
            candidate = self._candidate("accurate")
            candidate.update(block_m=16)
            tuner._run_candidate(row, candidate, args, data=self._pipeline_data())

        working_set.assert_called_once()
        self.assertEqual(timed.call_args.kwargs["working_set_bytes"], 512)
        self.assertEqual(timed.call_args.kwargs["num_rotate_args"], 0)
        # Kernel launch and reference must clamp identically, otherwise the
        # accuracy gate compares two different functions.
        self.assertEqual(limits, [3.5, 3.5])
        self.assertEqual(torch_ref.call_args.kwargs["swiglu_limit"], 3.5)

    def test_finalist_retime_preserves_unrounded_coarse_error(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        tuner.keys = [
            "token",
            "model_dim",
            "inter_dim",
            "expert",
            "topk",
            "act_type",
        ]
        args = SimpleNamespace(fast_scan=False, errRatio=0.1, warmup=1, iters=10)
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
        }
        candidate = self._candidate("fastest")
        candidate.update(
            block_m=16,
            err1="1.1%",
            err2="1.1%",
            _err=0.01149,
        )
        with (
            mock.patch.dict(os.environ, {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"}),
            mock.patch.object(tuner, "_port_e2e", return_value="out"),
            mock.patch.object(tuner, "_torch_ref", return_value="ref"),
            mock.patch.object(gemm_moe_tune, "cosine_diff_compare", return_value=0.010),
            mock.patch.object(tuner, "calculate", return_value=(0.0, 0.0)),
            mock.patch(
                "aiter.test_common.run_perftest",
                side_effect=lambda operation, *inputs, **kwargs: (
                    operation(*inputs),
                    5.0,
                ),
            ),
        ):
            tuner._run_candidate(row, candidate, args, data=self._pipeline_data())

        # The retime measured 0.010, but the coarse pass already saw 0.01149.
        # Keeping the raw value stops a 1.1% display string (0.011) from
        # rounding the candidate below a slower one with a true 0.01120.
        self.assertEqual(candidate["_err"], 0.01149)
        self.assertEqual(candidate["err1"], "1.1%")
        self.assertEqual(candidate["err2"], "1.1%")

    def test_accuracy_failure_rejects_only_the_candidate(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        candidates = [self._candidate("bad"), self._candidate("good")]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(2, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate") as run_candidate,
            mock.patch("builtins.print"),
        ):

            def candidate_result(_row, candidate, _args, **kwargs):
                if "bad" in candidate["kernelName1"]:
                    raise gemm_moe_tune.Mxfp4AccuracyError("warmup failed")
                candidate.update(us=2.0, err1=0.01, err2=0.01)
                return 2.0

            run_candidate.side_effect = candidate_result
            result = tuner._tune_one_shape(row, args)

        self.assertEqual(run_candidate.call_count, 3)
        self.assertEqual(result["kernelName1"], "g1_good")
        self.assertEqual(result["us"], 2.0)

    def test_shape_fails_only_when_no_accurate_candidate_survives(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        tuner.keys = ["token", "model_dim", "inter_dim", "expert", "topk"]
        candidates = [self._candidate("bad-1"), self._candidate("bad-2")]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(2, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(
                tuner,
                "_run_candidate",
                side_effect=gemm_moe_tune.Mxfp4AccuracyError("warmup failed"),
            ) as run_candidate,
            mock.patch("builtins.print"),
        ):
            result = tuner._tune_one_shape(row, args)

        self.assertEqual(run_candidate.call_count, 2)
        self.assertEqual(result["us"], tuner.INVALID_TIME)
        self.assertTrue(result["kernelName1"].startswith("FAILED:"))


class TestGlm53TunedArtifact(unittest.TestCase):
    def test_token_one_row_matches_validated_coupled_winner(self):
        config = REPO_ROOT / "aiter/configs/model_configs/glm53_fp4_tuned_fmoe.csv"
        with config.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        token_one = next(row for row in rows if row["token"] == "1")

        self.assertEqual(len(rows), 16)
        self.assertEqual(
            token_one["kernelName1"],
            "flydsl_mxmoe_g1_a4w4_16x256x256_f16in_nt",
        )
        self.assertEqual(
            token_one["kernelName2"],
            "flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x256_atomic_nt_sbm16",
        )
        self.assertGreater(float(token_one["us"]), 0.0)
        self.assertEqual(float(token_one["us1"]), float(token_one["us"]))
        self.assertEqual(float(token_one["us2"]), 0.0)
        self.assertGreater(float(token_one["err1"]), 0.0)
        self.assertGreater(float(token_one["err2"]), 0.0)

    def test_in_memory_jobs_match_file_parser(self):
        from aiter.aot.flydsl.mxfp4_moe import _job_key, jobs_from_rows, parse_csv

        config = REPO_ROOT / "aiter/configs/model_configs/glm53_fp4_tuned_fmoe.csv"
        with config.open(newline="") as handle:
            rows = list(csv.DictReader(handle))

        file_jobs = parse_csv(str(config))
        row_jobs = jobs_from_rows(rows)

        # The tuner feeds candidate rows through jobs_from_rows instead of a CSV
        # file, so the in-memory path must select exactly the jobs the shipped
        # file parser selects, stage-2 bias variants included.
        self.assertEqual(
            [_job_key(job) for job in row_jobs],
            [_job_key(job) for job in file_jobs],
        )
        no_bias_jobs = jobs_from_rows(rows, include_bias_variants=False)
        self.assertLess(len(no_bias_jobs), len(file_jobs))
        self.assertLessEqual(
            {_job_key(job) for job in no_bias_jobs},
            {_job_key(job) for job in file_jobs},
        )


class TestParallelMxfp4Precompile(unittest.TestCase):
    def test_uses_forkserver_pool_and_reports_failed_cache_jobs(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        row = {"token": 1, "model_dim": 256}
        candidates = [{"kernelName1": "g1", "kernelName2": "g2"}]
        jobs = [
            {"kernel_name": "g1"},
            {"kernel_name": "g2"},
            {"kernel_name": "g3"},
        ]
        results = [
            {
                "kernel_name": "batch 1",
                "compile_time": 1.0,
                "results": [
                    {"kernel_name": "g1", "compile_time": 0.5},
                    {"kernel_name": "g3", "compile_time": None},
                ],
            },
            {
                "kernel_name": "batch 2",
                "compile_time": 0.5,
                "results": [{"kernel_name": "g2", "compile_time": 0.5}],
            },
        ]
        with (
            mock.patch(
                "aiter.aot.flydsl.mxfp4_moe.jobs_from_rows", return_value=jobs
            ) as jobs_from_rows,
            mock.patch(
                "aiter.aot.flydsl.common.run_jobs_parallel", return_value=results
            ) as run_jobs_parallel,
            mock.patch("aiter.aot.flydsl.common.get_max_workers", return_value=2),
            mock.patch("builtins.print"),
        ):
            total, failed = tuner._precompile_candidates(row, candidates)

        self.assertEqual((total, failed), (3, 1))
        jobs_from_rows.assert_called_once_with(
            [{"token": 1, "model_dim": 256, **candidates[0]}],
            include_bias_variants=False,
        )
        self.assertEqual(
            run_jobs_parallel.call_args.args[1],
            [{"jobs": [jobs[0], jobs[2]]}, {"jobs": [jobs[1]]}],
        )
        self.assertEqual(
            run_jobs_parallel.call_args.kwargs["start_method"], "forkserver"
        )

    def test_precompile_failure_preserves_runtime_jit_fallback(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        with (
            mock.patch(
                "aiter.aot.flydsl.mxfp4_moe.jobs_from_rows",
                side_effect=RuntimeError("compiler unavailable"),
            ),
            mock.patch("builtins.print") as output,
        ):
            result = tuner._precompile_candidates({}, [{}])

        self.assertEqual(result, (0, 0))
        self.assertIn("falling back to runtime JIT", output.call_args.args[0])

    def test_flydsl_aot_pool_honors_explicit_worker_budget(self):
        from aiter.aot.flydsl import common

        with mock.patch.dict(os.environ, {"AITER_MAX_JOBS": "7"}, clear=False):
            self.assertEqual(common.get_max_workers(23), 7)

    def test_precompile_applies_tuning_swiglu_limit_to_stage1_jobs(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        jobs = [
            {"stage": 1, "act": "swiglu", "swiglu_limit": 7.0},
            {"stage": 1, "act": "silu", "swiglu_limit": float("inf")},
            {"stage": 2},
        ]
        with (
            mock.patch.dict(
                os.environ,
                {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"},
                clear=False,
            ),
            mock.patch("aiter.aot.flydsl.mxfp4_moe.jobs_from_rows", return_value=jobs),
            mock.patch(
                "aiter.aot.flydsl.common.run_jobs_parallel",
                return_value=[{"results": []}],
            ) as run_jobs_parallel,
            mock.patch("aiter.aot.flydsl.common.get_max_workers", return_value=1),
            mock.patch("builtins.print"),
        ):
            tuner._precompile_candidates({}, [{}])

        # The scan JITs on a cache miss, so the precompiled closure scalar must
        # match the runtime launch limit instead of jobs_from_rows' defaults.
        precompiled = run_jobs_parallel.call_args.args[1][0]["jobs"]
        self.assertEqual(precompiled[0]["swiglu_limit"], 3.5)
        self.assertEqual(precompiled[1]["swiglu_limit"], 3.5)
        self.assertNotIn("swiglu_limit", precompiled[2])


class TestFusedStage1DequantizedCompare(unittest.TestCase):
    """The fp8 reference quantizer, and the check of a fused stage 1's
    dequantized values against the fp32 reference."""

    token_num, topk, inter = 37, 3, 256

    def setUp(self):
        # Importing the tuner sets torch's default device, which every tensor a
        # test builds must share.
        self._tune()

    @staticmethod
    def _tune():
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        return gemm_moe_tune

    def _routes(self):
        import torch

        routes = [
            t | (s << 24) for t in range(self.token_num) for s in range(self.topk)
        ]
        routes = torch.tensor(routes, dtype=torch.int32)[torch.randperm(len(routes))]
        sorted_ids = torch.full((192,), self.token_num, dtype=torch.int32)
        sorted_ids[: routes.numel()] = routes
        return sorted_ids, torch.tensor([routes.numel()], dtype=torch.int32)

    def _sorted_route_scales(self, scale, sorted_ids, num_valid_ids, token_num, topk):
        """Per-route e8m0 scales [token * topk, cols] laid out the way
        moe_mxfp4_sort does and the fused stage-1 kernels write them. Positions
        no valid route maps to hold 0xFF."""
        import torch
        import torch.nn.functional as F

        from aiter import dtypes

        tune = self._tune()
        rows = tune._token_major_to_sorted_routes(
            scale.view(token_num, topk, -1),
            sorted_ids,
            num_valid_ids,
            token_num,
            mark_padding=True,
        ).view(torch.uint8)
        rows = F.pad(rows, (0, -rows.shape[1] % 8, 0, -rows.shape[0] % 32), value=0xFF)
        return tune._sorted_scale_tiles(rows).view(dtypes.fp8_e8m0)

    def test_scale_layout_matches_moe_mxfp4_sort(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("moe_mxfp4_sort needs a GPU")
        from aiter import dtypes
        from aiter.utility.fp4_utils import moe_mxfp4_sort

        token_num, topk, cols = 37, 3, 12
        routes = [t | (s << 24) for t in range(token_num) for s in range(topk)]
        routes = torch.tensor(routes, dtype=torch.int32)[torch.randperm(len(routes))]
        sorted_ids = torch.full((192,), token_num, dtype=torch.int32)
        sorted_ids[: routes.numel()] = routes
        sorted_ids = sorted_ids.cuda()
        num_valid_ids = torch.tensor([routes.numel()], dtype=torch.int32).cuda()
        scales = torch.randint(
            0, 255, (token_num * topk, cols), dtype=torch.uint8, device="cuda"
        ).view(dtypes.fp8_e8m0)

        ours = self._sorted_route_scales(
            scales, sorted_ids, num_valid_ids, token_num, topk
        ).view(torch.uint8)
        theirs = moe_mxfp4_sort(
            scales.view(token_num, topk, cols),
            sorted_ids=sorted_ids,
            num_valid_ids=num_valid_ids,
            token_num=token_num,
            block_size=32,
        ).view(torch.uint8)

        mapped = ours != 0xFF
        self.assertEqual(int(mapped.sum()), token_num * topk * cols)
        self.assertTrue(torch.equal(ours[mapped], theirs.reshape(-1)[mapped]))

    def test_padding_of_byte_scales_is_0xff(self):
        """Without torch's e8m0 dtype the scales are uint8, which holds no NaN."""
        import torch

        sorted_ids, num_valid_ids = self._routes()
        scales = torch.full((self.token_num, self.topk, 8), 127, dtype=torch.uint8)
        rows = self._tune()._token_major_to_sorted_routes(
            scales, sorted_ids, num_valid_ids, self.token_num, mark_padding=True
        )
        valid = int(num_valid_ids[0])
        self.assertTrue(torch.all(rows[:valid] == 127))
        self.assertTrue(torch.all(rows[valid:] == 0xFF))

    def test_unit_scales_decode_to_one_without_the_e8m0_dtype(self):
        from unittest import mock

        import torch

        from aiter import dtypes
        from aiter.utility import fp4_utils

        tune = self._tune()
        for e8m0 in (dtypes.fp8_e8m0, torch.uint8):
            with self.subTest(e8m0), mock.patch.object(dtypes, "fp8_e8m0", e8m0):
                scales = tune._unit_e8m0_scales((4, 8), "cpu")
                self.assertEqual(scales.dtype, e8m0)
                self.assertTrue(torch.all(fp4_utils.e8m0_to_f32(scales) == 1.0))

    def test_mxfp8_quant_defaults_to_roundup_for_the_code_dtype(self):
        """e4m3fnuz, gfx942's fp8, tops out at 240 where e4m3fn reaches 448."""
        import torch

        from aiter.utility import fp4_utils

        tune = self._tune()
        x = (torch.randn(64, 256) * torch.rand(64, 1) * 10).view(64, 8, 32)
        amax = x.abs().amax(-1)
        expected = {
            torch.float8_e4m3fn: tune._roundup_mxfp8_scale(amax).view(torch.uint8),
            torch.float8_e4m3fnuz: (
                fp4_utils.gfx942_mxfp8_block_exponent(amax) + 127
            ).to(torch.uint8),
        }
        for code_dtype, largest in (
            (torch.float8_e4m3fn, 448),
            (torch.float8_e4m3fnuz, 240),
        ):
            with self.subTest(code_dtype):
                codes, scales = tune._mxfp8_quant(
                    x.view(64, 256), code_dtype=code_dtype
                )
                self.assertEqual(codes.dtype, code_dtype)
                self.assertTrue(
                    torch.equal(scales.view(torch.uint8), expected[code_dtype])
                )
                scale = fp4_utils.e8m0_to_f32(scales).unsqueeze(-1)
                on_grid = codes.float().view(64, 8, 32)
                # RoundUp: the block's largest value fits, in the upper half
                # of the code range.
                self.assertTrue(torch.all(amax <= largest * scale.squeeze(-1)))
                self.assertTrue(torch.all(amax > largest / 2 * scale.squeeze(-1)))
                bound = torch.maximum(x.abs() * 2**-4, scale * 2**-10)
                self.assertTrue(torch.all((on_grid * scale - x).abs() <= bound))
        self.assertFalse(torch.equal(*expected.values()))

    def test_mxfp8_quant_uses_the_given_scale_rule(self):
        import torch

        from aiter.utility import fp4_utils

        tune = self._tune()
        x = (torch.randn(64, 256) * torch.rand(64, 1) * 10).view(64, 8, 32)
        scales_by_rule = []
        for rule in (fp4_utils.f32_to_fused_moe_mxfp8_scale, tune._roundup_mxfp8_scale):
            codes, scales = tune._mxfp8_quant(x.view(64, 256), rule)
            expected = rule(x.abs().amax(-1)).view(torch.uint8)
            self.assertTrue(torch.equal(scales.view(torch.uint8), expected))
            scale = fp4_utils.e8m0_to_f32(scales).unsqueeze(-1)
            dequant = codes.float().view(64, 8, 32) * scale
            # Round to nearest e4m3: half a step, 2^-4 relative or 2^-10 * scale
            # for subnormals.
            bound = torch.maximum(x.abs() * 2**-4, scale * 2**-10)
            self.assertTrue(torch.all((dequant - x).abs() <= bound))
            scales_by_rule.append(scales.view(torch.uint8))
        # The two kernels' rules disagree on some blocks, so each check names its own.
        self.assertFalse(torch.equal(*scales_by_rule))

    def test_scale_positions_invert_the_sorted_layout(self):
        import torch

        from aiter import dtypes

        tune = self._tune()
        sorted_ids, num_valid_ids = self._routes()
        cols = self.inter // 32
        scales = torch.randint(
            0, 255, (self.token_num * self.topk, cols), dtype=torch.uint8
        )
        sorted_scales = self._sorted_route_scales(
            scales.view(dtypes.fp8_e8m0),
            sorted_ids,
            num_valid_ids,
            self.token_num,
            self.topk,
        )
        positions = tune._route_scale_positions(
            sorted_ids, num_valid_ids, self.token_num, self.topk, cols
        )
        gathered = sorted_scales.view(torch.uint8)[positions]
        self.assertTrue(torch.equal(gathered, scales))

    def test_scale_positions_reject_an_unmapped_route(self):
        tune = self._tune()
        sorted_ids, num_valid_ids = self._routes()
        sorted_ids[0] = self.token_num  # drop one route to padding
        with self.assertRaises(ValueError):
            tune._route_scale_positions(
                sorted_ids, num_valid_ids, self.token_num, self.topk, 8
            )

    def _fused_output(self, quant, scale_of=lambda x: x, x=None, split_k=True):
        """A fused stage-1 output: the result quantized by quant (rounded to bf16
        first under split_k, which sums bf16 partials), its scales in the sorted
        layout, and the reference the check reads."""
        import torch

        tune = self._tune()
        sorted_ids, num_valid_ids = self._routes()
        if x is None:
            x = torch.randn(self.token_num, self.topk, self.inter)
        quantized = scale_of(x)
        if split_k:
            quantized = quantized.bfloat16().float()
        codes, scales = quant(quantized)
        sorted_scales = self._sorted_route_scales(
            scales, sorted_ids, num_valid_ids, self.token_num, self.topk
        )
        positions = tune._route_scale_positions(
            sorted_ids, num_valid_ids, self.token_num, self.topk, self.inter // 32
        )
        return (x, positions), (codes, sorted_scales)

    def _quantizers(self):
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_f4_quant
        from aiter.utility import fp4_utils

        tune = self._tune()
        return {
            "fp4": lambda x: per_1x32_f4_quant(x, quant_dtype=dtypes.fp4x2),
            "fp8": lambda x: tune._mxfp8_quant(
                x, fp4_utils.f32_to_fused_moe_mxfp8_scale
            ),
        }

    def _split_k_compare(self):
        import functools

        return functools.partial(self._tune().dequantized_output_compare, split_k=True)

    def _compare_modes(self):
        return (
            ("default", self._tune().dequantized_output_compare),
            ("split_k", self._split_k_compare()),
        )

    def test_reference_rounding_passes(self):
        compare = self._tune().dequantized_output_compare
        for name, quant in self._quantizers().items():
            with self.subTest(name):
                ref, res = self._fused_output(quant, split_k=False)
                self.assertEqual(compare(ref, res, printLog=False), 0.0)

    def test_rounding_of_a_value_within_the_block_floor_passes(self):
        """A value on a rounding boundary may round either way: the kernel's fp32
        accumulation differs from the reference's in the last bits."""
        import torch

        torch.manual_seed(0)
        compare = self._tune().dequantized_output_compare
        for name, quant in self._quantizers().items():
            with self.subTest(name):
                ref, res = self._fused_output(
                    quant, scale_of=lambda x: x * (1 + 2**-14), split_k=False
                )
                exact, _ = quant(ref[0])
                self.assertFalse(
                    torch.equal(res[0].view(torch.uint8), exact.view(torch.uint8))
                )
                self.assertEqual(compare(ref, res, printLog=False), 0.0)

    def test_neighbouring_code_fails_without_split_k(self):
        """One value on the other neighbouring code is within one step of the
        reference, which split-K allows and the default check does not."""
        import torch

        from aiter.utility import fp4_utils

        tune = self._tune()
        (x, positions), (codes, scales) = self._fused_output(
            self._quantizers()["fp8"], split_k=False
        )
        scale = fp4_utils.e8m0_to_f32(
            scales.view(torch.uint8)[positions.reshape(-1)]
        ).view(-1, 1)
        flat_x = x.reshape(-1, 32)
        rounded = codes.reshape(-1, 32).float() * scale
        byte = codes.view(torch.uint8).reshape(-1, 32)
        # A positive normal value well away from a rounding boundary, so the
        # other neighbour is more than the block floor from the reference.
        step = torch.exp2(torch.floor(torch.log2(flat_x.abs() / scale)) - 3) * scale
        candidates = (
            (flat_x > flat_x.abs().amax(-1, keepdim=True) * 2**-6)
            & ((flat_x - rounded).abs() < 0.25 * step)
            & (byte > 0x08)
            & (byte < 0x7E)
        ).nonzero()
        block, lane = candidates[0].tolist()
        moved = codes.clone()
        moved_bytes = moved.view(torch.uint8).reshape(-1, 32)
        moved_bytes[block, lane] += (
            1 if flat_x[block, lane] > rounded[block, lane] else -1
        )
        ref, res = (x, positions), (moved, scales)
        self.assertEqual(tune.dequantized_output_compare(ref, res, printLog=False), 1.0)
        self.assertEqual(self._split_k_compare()(ref, res, printLog=False), 0.0)

    def test_sorted_row_codes_pass(self):
        """The v2 fused stage 1 writes its codes in sorted rows."""
        import torch

        tune = self._tune()
        sorted_ids, num_valid_ids = self._routes()
        for name, quant in self._quantizers().items():
            with self.subTest(name):
                (x, positions), (codes, scales) = self._fused_output(
                    quant, split_k=False
                )
                token_major = codes.view(torch.uint8).view(
                    self.token_num, self.topk, -1
                )
                sorted_codes = torch.zeros(
                    sorted_ids.numel(), token_major.shape[-1], dtype=torch.uint8
                )
                for row, route in enumerate(sorted_ids[: num_valid_ids[0]].tolist()):
                    sorted_codes[row] = token_major[route & 0xFFFFFF, route >> 24]
                route_rows = tune._route_sorted_rows(
                    sorted_ids, num_valid_ids, self.token_num, self.topk
                )
                ref = (x, positions, route_rows, codes.dtype)
                compare = tune.dequantized_output_compare
                self.assertEqual(
                    compare(ref, (sorted_codes, scales), printLog=False), 0.0
                )
                first, second = route_rows[:2].tolist()
                sorted_codes[[first, second]] = sorted_codes[[second, first]]
                self.assertEqual(
                    compare(ref, (sorted_codes, scales), printLog=False), 1.0
                )

    def test_sorted_rows_reject_an_unmapped_route(self):
        tune = self._tune()
        sorted_ids, num_valid_ids = self._routes()
        sorted_ids[0] = self.token_num
        with self.assertRaises(ValueError):
            tune._route_sorted_rows(
                sorted_ids, num_valid_ids, self.token_num, self.topk
            )

    def _ep_routes(self):
        """Routing of one expert-parallel rank: every token's second slot goes to a
        remote expert and the tokens from 30 on are padding, so the sort holds slots
        0 and 2 of tokens 0 to 29. topk_ids holds -1 for the routes this rank does
        not compute."""
        import torch

        topk_ids = torch.arange(self.token_num * self.topk).view(
            self.token_num, self.topk
        )
        topk_ids[:, 1] = -1
        topk_ids[30:] = -1
        local = topk_ids.reshape(-1) >= 0
        routes = [
            t | (s << 24)
            for t in range(self.token_num)
            for s in range(self.topk)
            if local[t * self.topk + s]
        ]
        routes = torch.tensor(routes, dtype=torch.int32)[torch.randperm(len(routes))]
        sorted_ids = torch.full((192,), self.token_num, dtype=torch.int32)
        sorted_ids[: routes.numel()] = routes
        num_valid_ids = torch.tensor([routes.numel()], dtype=torch.int32)
        return sorted_ids, num_valid_ids, topk_ids, local

    def test_route_maps_cover_exactly_the_local_routes(self):
        import torch

        from aiter import dtypes

        tune = self._tune()
        sorted_ids, num_valid_ids, _, local = self._ep_routes()
        cols = self.inter // 32
        scales = torch.randint(
            0, 255, (self.token_num * self.topk, cols), dtype=torch.uint8
        )
        sorted_scales = self._sorted_route_scales(
            scales.view(dtypes.fp8_e8m0),
            sorted_ids,
            num_valid_ids,
            self.token_num,
            self.topk,
        )
        positions = tune._route_scale_positions(
            sorted_ids, num_valid_ids, self.token_num, self.topk, cols, local
        )
        gathered = sorted_scales.view(torch.uint8)[positions[local]]
        self.assertTrue(torch.equal(gathered, scales[local]))
        rows = tune._route_sorted_rows(
            sorted_ids, num_valid_ids, self.token_num, self.topk, local
        )
        # The local routes fill the sorted buffer's first rows, one row each.
        self.assertEqual(
            sorted(rows[local].tolist()), list(range(int(num_valid_ids[0])))
        )

        args = (sorted_ids, num_valid_ids, self.token_num, self.topk)
        # Without the mask every route must be sorted.
        with self.assertRaises(ValueError):
            tune._route_sorted_rows(*args)
        # A local route left out of the sort, or a remote one in it.
        for flip in (int(local.nonzero()[0]), int((~local).nonzero()[0])):
            wrong = local.clone()
            wrong[flip] = ~wrong[flip]
            with self.subTest(route=flip), self.assertRaises(ValueError):
                tune._route_sorted_rows(*args, wrong)
            with self.subTest(route=flip), self.assertRaises(ValueError):
                tune._route_scale_positions(*args, cols, wrong)

    def test_v2_reference_judges_only_the_local_routes(self):
        """Under expert parallelism the v2 stage 1 writes only the local routes'
        codes; the rest of its sorted buffer is padding the check must not read."""
        import torch

        tune = self._tune()
        sorted_ids, num_valid_ids, topk_ids, local = self._ep_routes()
        x = torch.randn(self.token_num, self.topk, self.inter)
        codes, scales = self._quantizers()["fp8"](x)
        sorted_scales = self._sorted_route_scales(
            scales, sorted_ids, num_valid_ids, self.token_num, self.topk
        )
        token_major = codes.view(torch.uint8).view(self.token_num, self.topk, -1)
        sorted_codes = torch.full(
            (sorted_ids.numel(), token_major.shape[-1]), 0x7F, dtype=torch.uint8
        )
        for row, route in enumerate(sorted_ids[: num_valid_ids[0]].tolist()):
            sorted_codes[row] = token_major[route & 0xFFFFFF, route >> 24]

        ref = tune.FmoeTuner.run_v2_stage1_dequant_ref(
            x, sorted_ids, num_valid_ids, topk_ids, self.token_num, self.topk, "fp8"
        )
        self.assertTrue(torch.equal(ref[0], x.view(-1, self.inter)[local]))
        compare = tune.dequantized_output_compare
        self.assertEqual(
            compare(ref, (sorted_codes, sorted_scales), printLog=False), 0.0
        )
        # A 3% bias on the same scales, so only the codes move.
        biased = tune._mxfp8_quant(x * 1.03, lambda _: scales)
        biased_rows = biased[0].view(torch.uint8).view(self.token_num, self.topk, -1)
        for row, route in enumerate(sorted_ids[: num_valid_ids[0]].tolist()):
            sorted_codes[row] = biased_rows[route & 0xFFFFFF, route >> 24]
        self.assertEqual(
            compare(ref, (sorted_codes, sorted_scales), printLog=False), 1.0
        )

    def _kernel_rule_output(self, fmt, exponent_offset):
        """Fused-kernel scale rule shifted by exponent_offset, converted with
        saturation."""
        import torch

        from aiter import dtypes
        from aiter.utility import fp4_utils

        tune = self._tune()
        sorted_ids, num_valid_ids = self._routes()
        x = torch.randn(self.token_num, self.topk, self.inter)
        blocks = x.view(-1, 32)
        headroom, largest = (2, 6.0) if fmt == "fp4" else (8, 448.0)
        rounded = (blocks.abs().amax(-1).view(torch.int32) + 0x400000) >> 23
        exponent = (rounded - headroom + exponent_offset).clamp(min=0)
        scale = (exponent << 23).view(torch.float32).unsqueeze(-1)
        on_grid = (blocks / scale).clamp(-largest, largest).view(-1, self.inter)
        if fmt == "fp4":
            codes = fp4_utils.f32_to_mxfp4(on_grid)
        else:
            codes = on_grid.to(torch.float8_e4m3fn)
        sorted_scales = self._sorted_route_scales(
            exponent.to(torch.uint8).view(dtypes.fp8_e8m0).view(-1, self.inter // 32),
            sorted_ids,
            num_valid_ids,
            self.token_num,
            self.topk,
        )
        positions = tune._route_scale_positions(
            sorted_ids, num_valid_ids, self.token_num, self.topk, self.inter // 32
        )
        return (x, positions), (codes, sorted_scales)

    def test_kernel_scale_rule_passes_and_one_exponent_less_fails(self):
        """A scale one exponent too small makes the kernel clip to its largest
        code, which the clipped reference rounding would match."""
        for fmt in ("fp4", "fp8"):
            for name, compare in self._compare_modes():
                with self.subTest(fmt=fmt, mode=name):
                    ref, res = self._kernel_rule_output(fmt, 0)
                    self.assertEqual(compare(ref, res, printLog=False), 0.0)
                    ref, res = self._kernel_rule_output(fmt, -1)
                    self.assertEqual(compare(ref, res, printLog=False), 1.0)

    def _block_output(self, fmt, x, exponents):
        """One route whose 32-value blocks a kernel quantized, with saturation,
        at the given e8m0 exponent bytes, and the reference the check reads."""
        import torch

        from aiter import dtypes
        from aiter.utility import fp4_utils

        scales = torch.tensor(exponents, dtype=torch.uint8)
        scale = torch.exp2(scales.float() - 127).repeat_interleave(32)
        if fmt == "fp4":
            codes = fp4_utils.f32_to_mxfp4((x / scale).clamp(-6, 6).view(1, -1))
        else:
            codes = (x / scale).clamp(-448, 448).view(1, -1).to(torch.float8_e4m3fn)
        positions = torch.arange(len(exponents)).view(1, -1)
        return (x.view(1, 1, -1), positions), (codes, scales.view(dtypes.fp8_e8m0))

    def test_value_clipped_at_the_largest_code_fails(self):
        """A block holding 7.0 at scale 1.0 saturates to 6.0, which is within one
        fp4 step of the reference; the kernel's rule gives the block scale 2.0.
        The second block, of ones, keeps its own scale of 0.25."""
        import torch

        x = torch.ones(64)
        for name, compare in self._compare_modes():
            with self.subTest(name):
                x[3] = 7.0
                ref, res = self._block_output("fp4", x, [127, 125])
                self.assertEqual(compare(ref, res, printLog=False), 1.0)
                ref, res = self._block_output("fp4", x, [128, 125])
                self.assertEqual(compare(ref, res, printLog=False), 0.0)
        # Split-K's sum may sit below the largest code where the reference is
        # just above it.
        x[3] = 6.9
        ref, res = self._block_output("fp4", x, [127, 125])
        self.assertEqual(self._split_k_compare()(ref, res, printLog=False), 0.0)

    def test_scale_that_rounds_a_block_away_fails(self):
        """An oversized scale turns a block into zeros, and the reference rounded
        on that grid is zero too. One exponent above the kernel's rule fails
        even where every value is still exact."""
        import torch

        x = torch.ones(64)
        for fmt, exponent in (("fp4", 125), ("fp8", 119)):
            for name, compare in self._compare_modes():
                with self.subTest(fmt=fmt, mode=name):
                    for offset, expected in ((0, 0.0), (1, 1.0), (8, 1.0)):
                        ref, res = self._block_output(
                            fmt, x, [exponent, exponent + offset]
                        )
                        self.assertEqual(
                            compare(ref, res, printLog=False), expected, offset
                        )
                    zero_block = x.clone()
                    zero_block[32:] = 0
                    ref, res = self._block_output(
                        fmt, zero_block, [exponent, exponent + 8]
                    )
                    self.assertEqual(compare(ref, res, printLog=False), 0.0)

    def test_scale_one_exponent_above_the_rule_fails(self):
        """The fp4 rule gives a block with amax 5.5 scale 1.0. At scale 2.0 its
        0.4s round to zero, as does the reference rounded on that grid."""
        import torch

        x = torch.full((64,), 0.4)
        x[0] = x[32] = 5.5
        for name, compare in self._compare_modes():
            with self.subTest(name):
                ref, res = self._block_output("fp4", x, [127, 127])
                self.assertEqual(compare(ref, res, printLog=False), 0.0)
                ref, res = self._block_output("fp4", x, [127, 128])
                self.assertEqual(compare(ref, res, printLog=False), 1.0)

    def test_scale_headroom_follows_the_scale_rule(self):
        """An fp8 block with amax 200 at scale 1.0 fits the fused epilogue's
        rule; RoundUp gives it scale 0.5."""
        import functools

        import torch

        tune = self._tune()
        x = torch.full((64,), 3.0)
        x[0] = x[32] = 200.0
        roundup = functools.partial(
            tune.dequantized_output_compare,
            scale_headroom=tune.ROUNDUP_SCALE_HEADROOM,
        )
        ref, res = self._block_output("fp8", x, [127, 127])
        self.assertEqual(tune.dequantized_output_compare(ref, res, printLog=False), 0.0)
        self.assertEqual(roundup(ref, res, printLog=False), 1.0)
        ref, res = self._block_output("fp8", x, [126, 126])
        self.assertEqual(roundup(ref, res, printLog=False), 0.0)

    def test_split_k_within_one_step_passes(self):
        compare = self._split_k_compare()
        for name, quant in self._quantizers().items():
            with self.subTest(name):
                ref, res = self._fused_output(quant)
                self.assertEqual(compare(ref, res, printLog=False), 0.0)

    def test_near_zero_value_within_the_block_floor_passes(self):
        """Near zero the fp8 grid is finer than fp32 accumulation noise: a value
        several fine steps off but tiny next to its block still passes."""
        import torch

        x = torch.randn(self.token_num, self.topk, self.inter)
        x[0, 0, 1] = 0
        (_, positions), res = self._fused_output(
            self._quantizers()["fp8"], x=x, split_k=False
        )
        for name, compare in self._compare_modes():
            with self.subTest(name):
                drifted = x.clone()
                drifted[0, 0, 1] = x[0, 0, :32].abs().max() * 2**-13
                self.assertEqual(
                    compare((drifted, positions), res, printLog=False), 0.0
                )
                drifted[0, 0, 1] = x[0, 0, :32].abs().max() * 2**-10
                self.assertEqual(
                    compare((drifted, positions), res, printLog=False), 1.0
                )

    def test_one_corrupted_route_fails(self):
        """A fault in one route of many is below any whole-output fraction, but
        each of its values is far from the reference."""
        import torch

        for name, compare in self._compare_modes():
            for fmt, quant in self._quantizers().items():
                with self.subTest(mode=name, fmt=fmt):
                    ref, (codes, scales) = self._fused_output(
                        quant, split_k=name == "split_k"
                    )
                    codes = codes.clone()
                    codes.view(torch.uint8).view(-1, codes.shape[-1])[3] = 0
                    self.assertEqual(compare(ref, (codes, scales), printLog=False), 1.0)

    def test_bias_fails(self):
        for name, compare in self._compare_modes():
            for fmt, quant in self._quantizers().items():
                with self.subTest(mode=name, fmt=fmt):
                    ref, res = self._fused_output(
                        quant, scale_of=lambda x: x * 1.03, split_k=name == "split_k"
                    )
                    self.assertEqual(compare(ref, res, printLog=False), 1.0)

    def test_misplaced_scales_fail(self):
        import torch

        for name, compare in self._compare_modes():
            for fmt, quant in self._quantizers().items():
                with self.subTest(mode=name, fmt=fmt):
                    ref, (codes, scales) = self._fused_output(
                        quant, split_k=name == "split_k"
                    )
                    flat = scales.view(torch.uint8)
                    permuted = flat[torch.randperm(flat.numel())].view(scales.dtype)
                    self.assertEqual(
                        compare(ref, (codes, permuted), printLog=False), 1.0
                    )

    def test_scale_one_exponent_off_fails(self):
        import torch

        for name, compare in self._compare_modes():
            for fmt, quant in self._quantizers().items():
                with self.subTest(mode=name, fmt=fmt):
                    ref, (codes, scales) = self._fused_output(
                        quant, split_k=name == "split_k"
                    )
                    smaller = (scales.view(torch.uint8) - 1).view(scales.dtype)
                    self.assertEqual(
                        compare(ref, (codes, smaller), printLog=False), 1.0
                    )


class TestStage2RelativeL2Compare(unittest.TestCase):
    """The stage-2 check: relative L2 and slope against the reference."""

    @staticmethod
    def _atomic(parts):
        """Sum the top-k partials in bf16, one add at a time, as an atomic
        stage 2 accumulates them."""
        import torch

        acc = torch.zeros(parts.shape[0], dtype=torch.bfloat16)
        for k in range(parts.shape[1]):
            acc = (acc.float() + parts[:, k].bfloat16().float()).bfloat16()
        return acc

    def _parts(self, topk=16):
        import torch

        torch.manual_seed(0)
        return torch.randn(200000, topk) * 8

    def _compare(self, ref, res):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        return gemm_moe_tune.relative_l2_compare(ref, res, printLog=False)

    def test_atomic_bf16_accumulation_passes(self):
        parts = self._parts()
        ref = parts.sum(1).bfloat16()
        err = self._compare(ref, self._atomic(parts))
        self.assertGreater(err, 0.0)
        self.assertLess(err, 1e-2)

    def test_three_percent_bias_fails(self):
        parts = self._parts()
        ref = parts.sum(1).bfloat16()
        self.assertEqual(self._compare(ref, self._atomic(parts * 1.03)), 1.0)

    def test_noise_above_the_cap_fails(self):
        import torch

        ref = self._parts().sum(1)
        noisy = ref + torch.randn_like(ref) * ref.std() * 0.02
        self.assertEqual(self._compare(ref.bfloat16(), noisy.bfloat16()), 1.0)

    def test_nan_output_fails(self):
        ref = self._parts().sum(1).bfloat16()
        res = ref.clone()
        res[0] = float("nan")
        self.assertEqual(self._compare(ref, res), 1.0)

    def test_one_wrong_row_among_many_fails(self):
        """One zeroed output row of 32768 is under the global cap but is
        entirely wrong on its own."""
        import torch

        torch.manual_seed(0)
        ref = torch.randn(32768, 128).bfloat16()
        res = ref.clone()
        res[5] = 0
        global_rel = ((res.float() - ref.float()).norm() / ref.float().norm()).item()
        self.assertLess(global_rel, 1e-2)
        self.assertEqual(self._compare(ref, res), 1.0)
        self.assertEqual(self._compare(ref, ref.clone()), 0.0)

    def test_zero_reference_rows_are_not_judged(self):
        """Under expert parallelism the padding rows' reference is zero and the
        kernel leaves them unspecified; the live rows are still judged."""
        import torch

        torch.manual_seed(0)
        ref = torch.randn(4096, 128).bfloat16()
        ref[1000:] = 0
        res = ref.clone()
        res[1000:] = 1e4
        self.assertEqual(self._compare(ref, res), 0.0)
        biased = (ref.float() * 1.03).bfloat16()
        biased[1000:] = 1e4
        self.assertEqual(self._compare(ref, biased), 1.0)

    def test_nan_reference_row_fails(self):
        """A NaN reference row is judged, not skipped as a zero row."""
        ref = self._parts().sum(1).bfloat16().view(-1, 100)
        nan_ref = ref.clone()
        nan_ref[0] = float("nan")
        self.assertEqual(self._compare(nan_ref, ref.clone()), 1.0)

    def test_all_zero_reference_fails(self):
        """With no row to judge, the check fails rather than passing vacuously."""
        import torch

        ref = torch.zeros(64, 128).bfloat16()
        self.assertEqual(self._compare(ref, ref.clone()), 1.0)


class TestRunConfigRouting(unittest.TestCase):
    """How FmoeTuner.run_config calls fused_moe and builds its reference for a
    row: gate mode, activation dtype, fp8 scale rule and the fp32 retry. The
    kernel call and the torch reference are replaced by recorders."""

    md, inter, expert, topk = 256, 256, 4, 2

    def setUp(self):
        import torch

        from aiter.jit.utils.chip_info import get_gfx_runtime

        if not torch.cuda.is_available():
            self.skipTest("run_config builds its inputs on the GPU")
        if get_gfx_runtime() != "gfx950":
            self.skipTest("the rows and their routing are gfx950's")

    def _row(self, token, q_dtype_a, q_dtype_w, act="Silu", kernel1="", stage1=0):
        return {
            "gfx": "gfx950",
            "cu_num": 256,
            "token": token,
            "model_dim": self.md,
            "inter_dim": self.inter,
            "expert": self.expert,
            "topk": self.topk,
            "act_type": f"ActivationType.{act}",
            "dtype": "torch.bfloat16",
            "q_dtype_a": q_dtype_a,
            "q_dtype_w": q_dtype_w,
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
            "kernelName1": kernel1,
            "run_1stage": stage1,
        }

    def _run(self, row, first_reference_matches=True):
        """Run run_config on one row; return the fused_moe kwargs, the reference
        calls and the result. The kernel returns ones; the reference returns
        ones, or zeros unless it quantizes the fp32 result."""
        from unittest import mock

        import pandas as pd
        import torch

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        kernel_calls, reference_calls = [], []

        def kernel(hidden, *args, **kwargs):
            kernel_calls.append(kwargs)
            return torch.ones(hidden.shape, dtype=torch.bfloat16, device="cuda")

        def reference(a1_qt, *args, quantize_fp32=False, **kwargs):
            reference_calls.append(
                dict(kwargs, a1_dtype=a1_qt.dtype, quantize_fp32=quantize_fp32)
            )
            fill = 1.0 if first_reference_matches or quantize_fp32 else 0.0
            return torch.full(
                (a1_qt.shape[0], self.md), fill, dtype=torch.bfloat16, device="cuda"
            )

        tuner = gemm_moe_tune.FmoeTuner.__new__(gemm_moe_tune.FmoeTuner)
        tuner.untunedf = pd.DataFrame([row])
        args = SimpleNamespace(warmup=1, iters=2, errRatio=0.05)
        with mock.patch.object(
            gemm_moe_tune.FmoeTuner, "torch_moe_2stages", staticmethod(reference)
        ):
            (result,) = tuner.run_config(args, target_fused_moe=kernel)
        self.assertEqual(result["status"], "ok", result)
        return kernel_calls[-1], reference_calls

    def test_a8w4_runs_interleaved_with_the_fp8_activation(self):
        from aiter import dtypes
        from aiter.utility import fp4_utils

        kernel, refs = self._run(
            self._row(
                256,
                "torch.float8_e4m3fn",
                "torch.float4_e2m1fn_x2",
                kernel1="flydsl_moe1_afp8_wfp4_bf16_t32x64x256_fp8",
            )
        )
        self.assertEqual(kernel["gate_mode"], "interleave")
        self.assertIsNone(kernel["quant_dtype_a"])
        self.assertEqual(refs[0]["a1_dtype"], dtypes.fp8)
        self.assertIsNotNone(refs[0]["a1_scale"])
        self.assertIs(refs[0]["fp8_scale_fn"], fp4_utils.f32_to_fused_moe_mxfp8_scale)

    def test_unfused_stage1_quantizes_stage2_input_with_roundup(self):
        _, refs = self._run(
            self._row(
                256,
                "torch.float8_e4m3fn",
                "torch.float4_e2m1fn_x2",
                kernel1="flydsl_moe1_afp8_wfp4_bf16_t32x64x256",
            )
        )
        self.assertIsNone(refs[0]["fp8_scale_fn"])

    def test_gfx942_a8w4_pair_keeps_the_intermediate_unquantized(self):
        row = self._row(
            256,
            "torch.float8_e4m3fn",
            "torch.float4_e2m1fn_x2",
            kernel1="flydsl_moe1_afp8_wfp4_bf16_t16x32x256_g942_kw2_qi",
        )
        _, refs = self._run(row)
        self.assertFalse(refs[0]["quantize_intermediate"])
        row["kernelName1"] = "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_fp8"
        _, refs = self._run(row)
        self.assertTrue(refs[0]["quantize_intermediate"])

    def test_a8w4_below_the_bound_warns_and_runs_bf16(self):
        from aiter import dtypes

        with self.assertLogs("aiter", level="WARNING") as logs:
            kernel, refs = self._run(
                self._row(1, "torch.float8_e4m3fn", "torch.float4_e2m1fn_x2")
            )
        self.assertEqual(kernel["gate_mode"], "interleave")
        self.assertEqual(refs[0]["a1_dtype"], dtypes.bf16)
        self.assertTrue(any("kernels are not what" in m for m in logs.output))

    def test_mxfp8_runs_interleaved_with_the_fp8_activation(self):
        from aiter import dtypes

        kernel, refs = self._run(
            self._row(256, "torch.float8_e4m3fn", "torch.float8_e4m3fn")
        )
        self.assertEqual(kernel["gate_mode"], "interleave")
        self.assertEqual(refs[0]["a1_dtype"], dtypes.fp8)

    def test_situv2_row_passes_its_tuned_activation_dtype(self):
        from aiter import dtypes

        kernel, refs = self._run(
            self._row(256, "torch.float4_e2m1fn_x2", "torch.float4_e2m1fn_x2", "Situv2")
        )
        self.assertEqual(kernel["gate_mode"], "separated")
        self.assertEqual(kernel["quant_dtype_a"], dtypes.fp4x2)
        self.assertEqual(refs[0]["a1_dtype"], dtypes.fp4x2)

    def test_asm_1stage_reference_quantizes_the_activation_to_fp4(self):
        from aiter import dtypes

        kernel, refs = self._run(
            self._row(
                16,
                "torch.bfloat16",
                "torch.float4_e2m1fn_x2",
                "Situv2",
                kernel1="_ZN5aiter46fmoe_bf16_pertokenMXfp4_g1u1_flat_situv2_16x32E",
                stage1=1,
            )
        )
        self.assertEqual(kernel["quant_dtype_a"], dtypes.bf16)
        self.assertEqual(refs[0]["a1_dtype"], dtypes.fp4x2)

    def test_failing_shape_is_retried_at_the_fp32_quantization_point(self):
        row = self._row(256, "torch.float4_e2m1fn_x2", "torch.float4_e2m1fn_x2")
        _, refs = self._run(row, first_reference_matches=False)
        self.assertEqual([r["quantize_fp32"] for r in refs], [False, True])
        _, refs = self._run(row)
        self.assertEqual([r["quantize_fp32"] for r in refs], [False])


class TestMoePowerRanking(unittest.TestCase):
    def test_power_rank_orders_pairs_by_stage_energy(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {
                    "kernelName1": "fast_hot",
                    "kernelName2": "stage2_a",
                    "us1": 40.0,
                    "us2": 20.0,
                    "us": 60.0,
                    "watts1": 700.0,
                    "watts2": 700.0,
                    "tflops": 100.0,
                },
                {
                    "kernelName1": "slower_cooler",
                    "kernelName2": "stage2_b",
                    "us1": 50.0,
                    "us2": 20.0,
                    "us": 70.0,
                    "watts1": 400.0,
                    "watts2": 400.0,
                    "tflops": 80.0,
                },
                {
                    "kernelName1": "one_stage",
                    "kernelName2": None,
                    "us1": 55.0,
                    "us2": 0.0,
                    "us": 55.0,
                    "watts1": 500.0,
                    "watts2": float("nan"),
                    "tflops": 90.0,
                },
            ]
        )
        ranked = rank_moe_pairs(pairs, POWER)
        # one_stage 55*500 = 27500, slower_cooler 50*400+20*400 = 28000,
        # fast_hot 40*700+20*700 = 42000.
        self.assertEqual(
            list(ranked["kernelName1"]),
            ["one_stage", "slower_cooler", "fast_hot"],
        )
        self.assertEqual(list(ranked["rank"]), [1, 2, 3])
        self.assertEqual(float(ranked.iloc[0]["energy"]), 27500.0)
        self.assertAlmostEqual(float(ranked.iloc[0]["watts"]), 500.0, places=3)
        self.assertAlmostEqual(
            float(ranked.iloc[0]["tflops_per_w"]), 90 / 500, places=5
        )

    def test_latency_rank_ignores_energy_order(self):
        import pandas as pd

        from aiter.utility.selection_policy import LATENCY
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {
                    "kernelName1": "slow",
                    "us1": 80.0,
                    "us2": 0.0,
                    "us": 80.0,
                    "watts1": 100.0,
                },
                {
                    "kernelName1": "fast",
                    "us1": 40.0,
                    "us2": 0.0,
                    "us": 40.0,
                    "watts1": 600.0,
                },
            ]
        )
        ranked = rank_moe_pairs(pairs, LATENCY)
        # Latency keeps the -o2 profile exactly as main writes it: same
        # columns, same row order, no rank or energy columns.
        self.assertEqual(list(ranked.columns), list(pairs.columns))
        self.assertEqual(list(ranked["kernelName1"]), ["slow", "fast"])
        self.assertEqual(LATENCY.sort_frame(ranked).iloc[0]["kernelName1"], "fast")

    def test_unmeasured_power_sorts_last(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {"kernelName1": "no_watts", "us1": 10.0, "us2": 10.0, "us": 20.0},
                {
                    "kernelName1": "measured",
                    "us1": 30.0,
                    "us2": 10.0,
                    "us": 40.0,
                    "watts1": 500.0,
                    "watts2": 500.0,
                },
            ]
        )
        ranked = rank_moe_pairs(pairs, POWER)
        self.assertEqual(ranked.iloc[0]["kernelName1"], "measured")
        self.assertTrue(pd.isna(ranked.iloc[1]["energy"]))

    def test_pair_with_an_eager_stage_ranks_behind_graph_pairs(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        def pair(name, watts, sample1, sample2="graph", us2=10.0):
            return {
                "kernelName1": name,
                "us1": 10.0,
                "us2": us2,
                "us": 10.0 + us2,
                "watts1": watts,
                "watts2": watts,
                "power_sample1": sample1,
                "power_sample2": sample2,
            }

        ranked = rank_moe_pairs(
            pd.DataFrame(
                [
                    pair("eager_cheap", 100.0, "graph", "eager"),
                    pair("graph_hot", 900.0, "graph"),
                    pair("graph_cool", 500.0, "graph"),
                    # Stage 2 did not run, so its blank sample does not count.
                    pair("one_stage", 600.0, "graph", "", us2=0.0),
                ]
            ),
            POWER,
        )
        self.assertEqual(
            list(ranked["kernelName1"]),
            ["one_stage", "graph_cool", "graph_hot", "eager_cheap"],
        )
        self.assertEqual(
            list(ranked["power_sample"]), ["graph", "graph", "graph", "eager"]
        )

    def test_all_eager_pairs_rank_by_energy(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {
                    "kernelName1": name,
                    "us1": 10.0,
                    "us2": 10.0,
                    "us": 20.0,
                    "watts1": watts,
                    "watts2": watts,
                    "power_sample1": "eager",
                    "power_sample2": "eager",
                }
                for name, watts in (("hot", 800.0), ("cool", 300.0))
            ]
        )
        self.assertEqual(
            list(rank_moe_pairs(pairs, POWER)["kernelName1"]), ["cool", "hot"]
        )


class TestPowerSelectionGaps(unittest.TestCase):
    def test_candidate_beats_uses_energy_only_in_power_mode(self):
        from aiter.utility.tune_result import candidate_beats

        hot = {"us": 10.0, "watts": 1000.0}
        cool = {"us": 20.0, "watts": 200.0}
        self.assertTrue(candidate_beats(hot, cool, True))
        self.assertFalse(candidate_beats(cool, hot, True))
        self.assertFalse(candidate_beats(hot, cool, False))
        self.assertTrue(candidate_beats(hot, {"us": 9.0, "watts": 5000.0}, False))
        self.assertTrue(candidate_beats(None, hot, True))

    def test_grouped_power_keeps_lower_energy_tile(self):
        import pandas as pd

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.GroupedFmoeTuner.__new__(gemm_moe_tune.GroupedFmoeTuner)
        hot = {"tile_m": 128, "kernelName1": "hot"}
        cool = {"tile_m": 16, "kernelName1": "cool"}
        args = SimpleNamespace(
            fast_scan=False,
            select="power",
            warmup=1,
            iters=1,
            tune_file="unused.csv",
        )
        frame = pd.DataFrame(
            [{"token": 4, "inter_dim": 32, "q_dtype_a": "fp4", "expert": 2, "topk": 1}]
        )

        def run_candidate(_row, candidate, _args):
            if candidate["tile_m"] == 128:
                candidate["watts"] = 1000.0
                return 10.0
            candidate["watts"] = 200.0
            return 20.0

        with (
            mock.patch.object(tuner, "_write_layout", return_value=([], [], set())),
            mock.patch.object(tuner, "_candidate_rows", return_value=[hot, cool]),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            rows = tuner.tune(frame, None, args)

        self.assertEqual(rows[0]["kernelName1"], "cool")

        args.select = "latency"
        with (
            mock.patch.object(tuner, "_write_layout", return_value=([], [], set())),
            mock.patch.object(tuner, "_candidate_rows", return_value=[hot, cool]),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            rows = tuner.tune(frame, None, args)

        self.assertEqual(rows[0]["kernelName1"], "hot")

    def test_mxfp4_power_retimes_every_accurate_candidate(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)

        def candidate(name):
            return {"kernelName1": f"g1_{name}", "kernelName2": f"g2_{name}", "us": 0}

        candidates = [candidate(f"candidate_{i}") for i in range(4)]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=1,
            timeout=0,
            errRatio=0.1,
            warmup=1,
            iters=2,
            select="power",
            mxfp4_search_mode="prune",
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        final_names = []

        def run_candidate(_row, candidate, _args, **kwargs):
            name = candidate["kernelName1"]
            if kwargs.get("num_iters") == 10:
                candidate["us"] = 10.0 + candidates.index(candidate)
                candidate["err1"] = 0.01
                return candidate["us"]
            final_names.append(name)
            # Last candidate is slower and much cooler, so it wins on energy.
            candidate["us"] = 40.0 if name.endswith("_3") else 10.0
            candidate["watts"] = 100.0 if name.endswith("_3") else 1000.0
            candidate["err1"] = 0.01
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(4, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            best = tuner._tune_one_shape(row, args)

        self.assertEqual(
            final_names,
            [f"g1_candidate_{i}" for i in range(4)],
        )
        self.assertEqual(best["kernelName1"], "g1_candidate_3")

    def test_k5_post_process_keeps_lower_energy_duplicate(self):
        from csrc.gdn_k5.chunk_gdn_h_opt_tune import K5BvTuner

        tuner = K5BvTuner.__new__(K5BvTuner)
        tuner.keys = ["H"]
        tuner.columns = ["H", "BV", "us"]
        rows = [
            {"H": 1, "BV": 64, "us": 10.0, "watts": 1000.0},
            {"H": 1, "BV": 16, "us": 20.0, "watts": 200.0},
        ]
        power = tuner.post_process(rows, SimpleNamespace(select="power"))
        latency = tuner.post_process(rows, SimpleNamespace(select="latency"))
        self.assertEqual(int(power.iloc[0]["BV"]), 16)
        self.assertEqual(int(latency.iloc[0]["BV"]), 64)

    def test_unmeasured_power_dedup_keeps_lowest_latency(self):
        import pandas as pd

        from aiter.utility.tune_result import sort_by_energy_then_latency

        frame = pd.DataFrame(
            [
                {"name": "slow", "us": 20.0, "watts": float("nan"), "key": 1},
                {"name": "fast", "us": 10.0, "watts": float("nan"), "key": 1},
                {"name": "cool", "us": 30.0, "watts": 100.0, "key": 2},
            ]
        )
        ordered = sort_by_energy_then_latency(frame)
        same_key = ordered[ordered["key"] == 1]
        self.assertEqual(list(same_key["name"]), ["fast", "slow"])
        self.assertEqual(ordered.iloc[0]["name"], "cool")

    def test_latency_frame_does_not_gain_watts(self):
        import pandas as pd

        from aiter.utility.selection_policy import LATENCY, POWER

        frame = pd.DataFrame([{"us": 10.0, "tflops": 100.0}])
        results = [SimpleNamespace(watts=400.0)]
        self.assertNotIn("watts", LATENCY.attach_columns(frame, results).columns)
        self.assertEqual(
            float(POWER.attach_columns(frame, results).iloc[0]["watts"]), 400.0
        )
        candidate = {"us": 1.0}
        LATENCY.record(candidate, "watts", lambda: self.fail("latency measured"))
        self.assertNotIn("watts", candidate)

    def test_selection_prefers_energy_over_tflops_per_watt(self):
        import pandas as pd

        from aiter.utility.tune_result import sort_frame_for_selection

        # Same FLOPs would make the two orders agree. Different tflops here
        # shows the rank is us*watts, not the stored efficiency column.
        frame = pd.DataFrame(
            [
                {"name": "hot", "us": 10.0, "watts": 1000.0, "tflops_per_w": 9.0},
                {"name": "cool", "us": 20.0, "watts": 200.0, "tflops_per_w": 1.0},
            ]
        )
        ordered = sort_frame_for_selection(frame, select_power=True)
        self.assertEqual(list(ordered["name"]), ["cool", "hot"])

    def test_power_path_expands_per_device_and_rejects_one_file(self):
        from aiter.utility.package_power import (
            power_input_path,
            shared_power_override_rejected,
        )

        override = "AITER_POWER_PATH"
        previous = os.environ.get(override)
        try:
            os.environ[override] = "/sys/class/drm/card{device}/power1_input"
            self.assertEqual(power_input_path(3), "/sys/class/drm/card3/power1_input")
            self.assertIsNone(shared_power_override_rejected())
            os.environ[override] = "/sys/class/drm/card0/power1_input"
            self.assertEqual(power_input_path(2), "/sys/class/drm/card0/power1_input")
            self.assertIn("{device}", shared_power_override_rejected())
        finally:
            if previous is None:
                os.environ.pop(override, None)
            else:
                os.environ[override] = previous


class TestPowerTableSeparation(unittest.TestCase):
    def test_device_conditions_read_level_cap_and_sclk(self):
        import tempfile

        from aiter.utility import package_power

        with tempfile.TemporaryDirectory() as device_dir:
            os.makedirs(f"{device_dir}/hwmon/hwmon3")
            with open(f"{device_dir}/power_dpm_force_performance_level", "w") as f:
                f.write("perf_determinism\n")
            with open(f"{device_dir}/hwmon/hwmon3/power1_cap", "w") as f:
                f.write("1000000000\n")
            with open(f"{device_dir}/pp_od_clk_voltage", "w") as f:
                f.write("OD_SCLK:\n0: 500Mhz\n1: 2100Mhz\nOD_MCLK:\n0: 900Mhz\n")
            with mock.patch.object(
                package_power, "_device_sysfs_dir", return_value=device_dir
            ):
                conditions = package_power._device_conditions(0)
        self.assertEqual(
            conditions,
            {
                "perf_level": "perf_determinism",
                "power_cap_w": "1000",
                "sclk_max_mhz": "2100",
            },
        )

    def test_tune_conditions_mark_devices_that_differ(self):
        from aiter.utility import package_power

        states = [
            {"perf_level": "auto", "power_cap_w": "1400", "sclk_max_mhz": "2400"},
            {"perf_level": "auto", "power_cap_w": "1000", "sclk_max_mhz": "2400"},
        ]
        with mock.patch.object(package_power, "_device_conditions", side_effect=states):
            merged = package_power.tune_conditions([0, 1])
        self.assertEqual(merged["perf_level"], "auto")
        self.assertEqual(merged["power_cap_w"], "mixed")

    def test_power_rows_are_stamped_and_columns_extended(self):
        import pandas as pd

        from aiter.utility.base_tuner import TunerCommon

        def stamp_stub():
            stub = SimpleNamespace(
                columns=["M", "us"], keys=["M"], POWER_WATT_COLUMNS=("watts",)
            )
            stub.policy = TunerCommon.policy
            stub.policy_for = lambda args: TunerCommon.policy_for(stub, args)
            stub.power_metrics = lambda df: TunerCommon.power_metrics(stub, df)
            stub._rows_with_finite_watts = (
                lambda df: TunerCommon._rows_with_finite_watts(stub, df)
            )
            return stub

        stub = stamp_stub()
        args = SimpleNamespace(select="power", mp=1)
        frame = pd.DataFrame([{"M": 1, "us": 2.0, "tflops": 800.0, "watts": 400.0}])
        conditions = {
            "perf_level": "auto",
            "power_cap_w": "1400",
            "sclk_max_mhz": "2400",
        }
        with mock.patch(
            "aiter.utility.package_power.tune_conditions", return_value=conditions
        ):
            stamped = TunerCommon._stamp_power_rows(stub, frame, args)
        self.assertEqual(stamped.iloc[0]["select"], "power")
        self.assertEqual(stamped.iloc[0]["power_cap_w"], "1400")
        self.assertAlmostEqual(stamped.iloc[0]["tflops_per_w"], 2.0)
        self.assertEqual(
            stub.columns,
            [
                "M",
                "us",
                "watts",
                "tflops_per_w",
                "select",
                "perf_level",
                "power_cap_w",
                "sclk_max_mhz",
            ],
        )
        with mock.patch(
            "aiter.utility.package_power.tune_conditions", return_value=conditions
        ):
            unmeasured = TunerCommon._stamp_power_rows(
                stamp_stub(),
                pd.DataFrame([{"M": 1, "us": 2.0, "watts": float("nan")}]),
                args,
            )
            mixed = TunerCommon._stamp_power_rows(
                stamp_stub(),
                pd.DataFrame(
                    [
                        {"M": 1, "us": 2.0, "watts": 400.0},
                        {"M": 2, "us": 3.0, "watts": float("nan")},
                    ]
                ),
                args,
            )
        # Unmeasured shapes are latency picks: they are not written to
        # power_configs/ and stay untuned for the next power tune.
        self.assertTrue(unmeasured.empty)
        self.assertIn("M", unmeasured.columns)
        self.assertEqual(list(mixed["M"]), [1])
        self.assertEqual(list(mixed["select"]), ["power"])
        latency = TunerCommon._stamp_power_rows(
            stamp_stub(),
            frame,
            SimpleNamespace(select="latency"),
        )
        self.assertNotIn("select", latency.columns)

    def test_power_replay_launches_the_kernel_without_perftest_options(self):
        from aiter.utility.package_power import kernel_call

        calls = []

        def kernel(x, scale=1):
            calls.append((x, scale))

        call = kernel_call(
            kernel,
            (3,),
            {
                "num_warmup": 10,
                "num_iters": 101,
                "num_rotate_args": 0,
                "testGraph": False,
                "needTrace": False,
                "use_cuda_event": False,
                "profile_warm_iters": 1,
                "scale": 2,
            },
        )
        with mock.patch("aiter.test_common.run_perftest") as perftest:
            call()
            call()
        perftest.assert_not_called()
        self.assertEqual(calls, [(3, 2), (3, 2)])

    def test_power_window_keeps_few_calls_in_flight(self):
        from aiter.utility import package_power

        log = []

        class Event:
            def __init__(self):
                self.index = len(log)

            def record(self):
                log.append(("record", self.index))

            def synchronize(self):
                log.append(("wait", self.index))

        in_flight = package_power._InFlight()
        in_flight._event = Event
        for _ in range(10):
            in_flight.mark()
        waits = [index for kind, index in log if kind == "wait"]
        records = [index for kind, index in log if kind == "record"]
        depth = package_power._InFlight.DEPTH
        self.assertEqual(len(records), 10)
        # Each wait is on the call DEPTH launches back, so the GPU never drains.
        self.assertEqual(len(waits), 10 - depth)
        self.assertEqual(len(in_flight._events), depth)

        # A 10 us call gets one event per SPAN_S of work, not one per launch.
        log.clear()
        sparse = package_power._InFlight(10e-6)
        sparse._event = Event
        every = int(package_power._InFlight.SPAN_S / 10e-6)
        for _ in range(every * 3):
            sparse.mark()
        self.assertEqual(len([kind for kind, _ in log if kind == "record"]), 3)

    def test_power_sample_replays_a_graph_and_falls_back_to_eager(self):
        from aiter.utility import package_power

        class Graph:
            resets = 0

            def replay(self):
                pass

            def reset(self):
                Graph.resets += 1

        seen = []

        def window(fn, device_index=0, kernel_us=None):
            seen.append((fn, kernel_us))
            return 500.0

        def call():
            pass

        graph = Graph()
        with (
            mock.patch.object(package_power, "measure_package_watts", window),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "1"}),
        ):
            with mock.patch.object(
                package_power, "_capture_graph", return_value=(graph, 50)
            ):
                self.assertEqual(package_power.measure_kernel(call, 0, 20.0), 500.0)
            # Graph replay: the window replays the graph, which holds 50 calls.
            self.assertEqual(seen[-1], (graph.replay, 1000.0))
            self.assertEqual(Graph.resets, 1)

            with mock.patch.object(package_power, "_capture_graph", return_value=None):
                package_power.measure_kernel(call, 0, 20.0)
            # Capture failed: the eager loop with the launch-gap correction.
            self.assertEqual(seen[-1], (call, 20.0))

            with (
                mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "0"}),
                mock.patch.object(package_power, "_capture_graph") as capture,
            ):
                package_power.measure_kernel(call, 0, 20.0)
            capture.assert_not_called()
            self.assertEqual(seen[-1], (call, 20.0))

    def test_power_reading_records_graph_or_eager(self):
        import math
        import pickle

        from aiter.utility import package_power
        from aiter.utility.tune_result import PowerReading

        class Graph:
            def replay(self):
                pass

            def reset(self):
                pass

        readings = iter([500.0, 300.0, float("nan")])

        def window(fn, device_index=0, kernel_us=None):
            return next(readings)

        with (
            mock.patch.object(package_power, "measure_package_watts", window),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "1"}),
        ):
            with mock.patch.object(
                package_power, "_capture_graph", return_value=(Graph(), 50)
            ):
                graph = package_power.measure_kernel(lambda: None, 0, 20.0)
            with mock.patch.object(package_power, "_capture_graph", return_value=None):
                eager = package_power.measure_kernel(lambda: None, 0, 20.0)
                unread = package_power.measure_kernel(lambda: None, 0, 20.0)
        self.assertEqual((graph, graph.sample), (500.0, "graph"))
        self.assertEqual((eager, eager.sample), (300.0, "eager"))
        self.assertTrue(math.isnan(unread))
        self.assertEqual(unread.sample, "")
        restored = pickle.loads(pickle.dumps(eager))
        self.assertIsInstance(restored, PowerReading)
        self.assertEqual((restored, restored.sample), (300.0, "eager"))

    def test_eager_readings_rank_behind_graph_readings(self):
        import pickle

        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from aiter.utility.tune_result import (
            PowerReading,
            TuneResult,
            sort_by_energy_then_latency,
        )

        graph = {"us": 10.0, "watts": 600.0, "power_sample": "graph"}
        eager = {"us": 10.0, "watts": 200.0, "power_sample": "eager"}
        unmeasured = {"us": 1.0, "watts": float("nan")}
        self.assertIs(POWER.best([eager, graph, unmeasured]), graph)
        self.assertTrue(POWER.beats(eager, graph))
        self.assertFalse(POWER.beats(graph, eager))
        self.assertIs(POWER.best([unmeasured, eager]), eager)
        cooler_eager = {"us": 10.0, "watts": 150.0, "power_sample": "eager"}
        self.assertIs(POWER.best([eager, cooler_eager]), cooler_eager)
        # A bare PowerReading carries its own sample (the K5 sweep's dict).
        self.assertLess(
            POWER.rank(10.0, PowerReading(600.0, "graph")),
            POWER.rank(10.0, PowerReading(200.0, "eager")),
        )

        result = TuneResult(("k",), 10.0, 0.0, PowerReading(200.0, "eager"))
        self.assertEqual(result.power_sample, "eager")
        self.assertEqual(pickle.loads(pickle.dumps(result)).power_sample, "eager")
        frame = pd.DataFrame(
            [
                {"name": "eager", "us": 10.0, "watts": 200.0, "power_sample": "eager"},
                {"name": "none", "us": 1.0, "watts": float("nan"), "power_sample": ""},
                {"name": "graph", "us": 10.0, "watts": 600.0, "power_sample": "graph"},
            ]
        )
        self.assertEqual(
            list(sort_by_energy_then_latency(frame)["name"]),
            ["graph", "eager", "none"],
        )

    def test_untagged_readings_rank_behind_graph_readings(self):
        from aiter.utility.selection_policy import POWER

        graph = POWER.rank(10.0, 900.0, "graph")
        self.assertEqual(graph[0], 0)
        self.assertEqual(POWER.rank(10.0, 900.0, " Graph ")[0], 0)
        # Pre-power_sample rows carry no tag, or the 0 the config merge fills in.
        for legacy in (None, "", "0", 0, float("nan")):
            with self.subTest(power_sample=legacy):
                self.assertEqual(POWER.rank(10.0, 100.0, legacy)[0], 1)
                self.assertLess(graph, POWER.rank(10.0, 100.0, legacy))

    def test_legacy_power_csv_merge_keeps_the_new_graph_row(self):
        import tempfile

        import pandas as pd

        from aiter.jit import core
        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS

        conditions = {
            "select": "power",
            "perf_level": "auto",
            "power_cap_w": "1400",
            "sclk_max_mhz": "2400",
        }
        with tempfile.TemporaryDirectory() as tmp:
            legacy_file = f"{tmp}/legacy_tuned_demo.csv"
            graph_file = f"{tmp}/graph_tuned_demo.csv"
            # Written before power_sample existed: eager-sampled and untagged.
            pd.DataFrame(
                [{"M": 1, "us": 10.0, "watts": 100.0, "kernel": "legacy", **conditions}]
            ).to_csv(legacy_file, index=False)
            pd.DataFrame(
                [
                    {
                        "M": 1,
                        "us": 10.0,
                        "watts": 900.0,
                        "power_sample": "graph",
                        "kernel": "graph",
                        **conditions,
                    }
                ]
            ).to_csv(graph_file, index=False)
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M"]
                ),
                mock.patch.object(core, "_runtime_power_selection", return_value=True),
                self.assertRaises(RuntimeError),
            ):
                AITER_CONFIGS.update_config_files(
                    os.pathsep.join([legacy_file, graph_file]), "tuned_demo"
                )
            legacy = pd.read_csv(legacy_file)
            graph = pd.read_csv(graph_file)
        self.assertTrue(legacy.empty)
        self.assertEqual(list(graph["kernel"]), ["graph"])

    def test_record_keeps_the_sample_next_to_watts(self):
        from aiter.utility.selection_policy import POWER
        from aiter.utility.tune_result import PowerReading

        candidate = {"us": 10.0}
        with mock.patch.object(
            type(POWER), "measure", return_value=PowerReading(250.0, "eager")
        ):
            POWER.record(candidate, "watts", lambda: None, kernel_us=10.0)
        self.assertEqual(candidate["watts"], 250.0)
        self.assertEqual(candidate["power_sample"], "eager")

    def test_power_sample_times_the_call_when_no_us_is_given(self):
        from aiter.utility import package_power

        seen = []

        def window(fn, device_index=0, kernel_us=None):
            seen.append(kernel_us)
            return 500.0

        with (
            mock.patch.object(package_power, "measure_package_watts", window),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.object(package_power, "_time_call_us", return_value=25.0),
            mock.patch.object(package_power, "_capture_graph", return_value=None),
        ):
            package_power.measure_kernel(lambda: None, 0)
        # The timed us sizes the graph and, on fallback, drives the correction.
        self.assertEqual(seen, [25.0])

    def test_graph_holds_about_a_millisecond_for_a_timed_call(self):
        import torch

        from aiter.utility import package_power

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")
        a = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        call_us = package_power._time_call_us(lambda: torch.mm(a, b))
        self.assertIsNotNone(call_us)
        captured = package_power._capture_graph(lambda: torch.mm(a, b), call_us)
        self.assertIsNotNone(captured)
        graph, launches = captured
        graph.reset()
        expected = int(package_power.GRAPH_SPAN_US / call_us)
        self.assertEqual(
            launches, max(1, min(package_power.GRAPH_MAX_LAUNCHES, expected))
        )

    def test_failed_graph_capture_returns_none(self):
        import torch

        from aiter.utility import package_power

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")

        def host_sync():
            torch.ones(1, device="cuda").item()

        with self.assertLogs("aiter.utility.package_power", level="WARNING"):
            self.assertIsNone(package_power._capture_graph(host_sync, 10.0))
        # The device stays usable after a failed capture.
        torch.ones(4, device="cuda").sum().item()

    def test_launch_bound_window_is_scaled_to_kernel_power(self):
        import math
        import time

        from aiter.utility import package_power

        active = package_power.active_watts
        self.assertEqual(active(500.0, 300.0, 1.0), 500.0)
        self.assertAlmostEqual(active(400.0, 300.0, 0.5), 500.0)
        self.assertTrue(math.isnan(active(310.0, 300.0, 0.05)))
        self.assertEqual(active(400.0, None, 0.5), 400.0)

        def launch():
            # Host-bound: 1 ms of host time per "launch" of a 0.5 ms kernel.
            time.sleep(0.001)

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_read_watts", return_value=400.0),
            mock.patch.object(package_power, "idle_watts", return_value=300.0),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.object(package_power._InFlight, "mark"),
        ):
            raw = package_power.measure_package_watts(launch, seconds=0.1)
            corrected = package_power.measure_package_watts(
                launch, seconds=0.1, kernel_us=500.0
            )
        self.assertEqual(raw, 400.0)
        # busy is about 0.5, so 300 + (400 - 300) / 0.5 = 500.
        self.assertGreater(corrected, 430.0)
        self.assertLess(corrected, 620.0)

    def test_gpu_fault_in_power_pass_is_raised(self):
        from aiter.utility import package_power

        class AcceleratorError(RuntimeError):
            pass

        def faulting_launch():
            raise AcceleratorError("illegal memory access")

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            self.assertRaises(AcceleratorError),
        ):
            package_power.measure_kernel(faulting_launch, device_index=0)

    def test_error_that_breaks_synchronize_is_raised_as_the_fault(self):
        from aiter.utility import package_power

        lost = RuntimeError("HIP error: unspecified launch failure")

        def launch():
            raise ValueError("kernel rejected its arguments")

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_gpu_fault", return_value=lost),
            self.assertRaises(RuntimeError) as raised,
        ):
            package_power.measure_kernel(launch, device_index=0)
        self.assertIs(raised.exception, lost)
        self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_non_fault_error_in_power_pass_reads_as_nan(self):
        import math

        from aiter.utility import package_power

        def launch():
            raise ValueError("kernel rejected its arguments")

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_gpu_fault", return_value=None),
        ):
            watts = package_power.measure_kernel(launch, device_index=0)
        self.assertTrue(math.isnan(watts))

    def test_gpu_fault_check_uses_synchronize(self):
        from aiter.utility import package_power

        lost = RuntimeError("HIP error: unspecified launch failure")
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_initialized", return_value=True),
            mock.patch("torch.cuda.synchronize", side_effect=lost),
        ):
            self.assertIs(package_power._gpu_fault(ValueError("x")), lost)
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_initialized", return_value=True),
            mock.patch("torch.cuda.synchronize"),
        ):
            self.assertIsNone(package_power._gpu_fault(ValueError("x")))

    def test_failed_synchronize_stops_the_sampling_thread(self):
        import threading

        from aiter.utility import package_power

        lost = RuntimeError("HIP error: unspecified launch failure")
        before = threading.active_count()
        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_read_watts", return_value=400.0),
            mock.patch.object(
                package_power, "_sync_cuda", side_effect=[None, None, lost]
            ),
            mock.patch.object(package_power._InFlight, "mark"),
            self.assertRaises(RuntimeError),
        ):
            package_power.measure_package_watts(lambda: None, seconds=0.05)
        self.assertEqual(threading.active_count(), before)

    def test_a16w16_hands_its_policy_to_hipblaslt(self):
        from csrc.gemm_a16w16 import gemm_a16w16_tune

        tuner = gemm_a16w16_tune.GemmA16W16Tuner.__new__(
            gemm_a16w16_tune.GemmA16W16Tuner
        )
        seen = {}

        class FakeGemm:
            def __init__(self, *args, **kwargs):
                seen.update(kwargs)

            def run_solutions(self):
                return []

            def cleanup(self):
                pass

        ds = {
            "M": 1,
            "N": 128,
            "K": 128,
            "bias": False,
            "dtype": "torch.bfloat16",
            "outdtype": "torch.bfloat16",
            "scaleAB": False,
            "bpreshuffle": False,
        }
        args = SimpleNamespace(
            select="power", mp=1, errRatio=0.05, profile_file="", timeout=0, verbose=0
        )
        with (
            mock.patch.object(gemm_a16w16_tune, "HipblasltGemm", FakeGemm),
            mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
            mock.patch.object(tuner, "get_cu_num", return_value=256),
        ):
            tuner._run_hipblaslt(ds, args)
        self.assertEqual(seen["policy"].name, "power")

    def test_policy_owns_every_select_decision(self):
        from aiter.utility.selection_policy import (
            LATENCY,
            POWER,
            active_policy,
            make_policy,
            use_policy,
        )

        hot = {"us": 10.0, "watts": 1000.0}
        cool = {"us": 20.0, "watts": 200.0}
        self.assertIs(make_policy("efficiency"), POWER)
        self.assertIs(make_policy(SimpleNamespace(select="latency")), LATENCY)
        self.assertIs(make_policy(None), LATENCY)
        self.assertTrue(POWER.beats(hot, cool))
        self.assertFalse(LATENCY.beats(hot, cool))
        # Latency noise floor: 0.4 us faster is not a win at a 0.5 us margin.
        self.assertFalse(LATENCY.beats({"us": 10.0}, {"us": 9.6}, 0.5))
        self.assertTrue(LATENCY.beats({"us": 10.0}, {"us": 9.4}, 0.5))
        self.assertEqual(POWER.pair_energy(10.0, 100.0, 0.0, float("nan")), 1000.0)
        self.assertEqual(POWER.accurate_count(5, 40), 40)
        self.assertEqual(LATENCY.accurate_count(5, 40), 5)
        self.assertIs(POWER.best([hot, cool], latency_choice=lambda c: c[0]), cool)
        self.assertIs(LATENCY.best([cool, hot], latency_choice=lambda c: c[0]), cool)
        self.assertIs(active_policy(), LATENCY)
        with use_policy(POWER):
            self.assertIs(active_policy(), POWER)
        self.assertIs(active_policy(), LATENCY)

    def test_mp_tuner_reads_the_activated_policy(self):
        from aiter.utility import mp_tuner
        from aiter.utility.selection_policy import POWER, use_policy

        class PoolStarted(Exception):
            pass

        def run(fast_mode):
            mp_tuner.mp_tuner([((("k",), 0),)], [(1, ())], 2, fast_mode=fast_mode)

        # A single-file AITER_POWER_PATH is rejected only when this pass
        # measures power, so the error shows which policy mp_tuner used.
        with (
            mock.patch.dict(os.environ, {"AITER_POWER_PATH": "/tmp/one_file"}),
            mock.patch.object(mp_tuner.torch.cuda, "device_count", return_value=2),
            mock.patch.object(mp_tuner, "_new_pool", side_effect=PoolStarted),
        ):
            with self.assertRaises(PoolStarted):
                run(fast_mode=False)
            with use_policy(POWER):
                with self.assertRaises(ValueError):
                    run(fast_mode=False)
                with self.assertRaises(PoolStarted):
                    run(fast_mode=True)

    def test_tuners_do_not_decide_select_mode_themselves(self):
        import re

        tuner_files = [
            REPO_ROOT / "aiter/utility/base_tuner.py",
            REPO_ROOT / "aiter/utility/mp_tuner.py",
            REPO_ROOT / "gradlib/gradlib/GemmTuner.py",
            *sorted((REPO_ROOT / "csrc").rglob("*_tune.py")),
        ]
        forbidden = re.compile(
            r"power_selection_enabled|select_power|record_package_watts|"
            r"measure_package_watts|measure_kernel|selection_rank\(|"
            r"candidate_beats\(|sort_frame_for_selection|"
            r"os\.environ\[\"AITER_SELECT\"\]|os\.environ\.get\(\"AITER_SELECT\""
        )
        offenders = []
        for path in tuner_files:
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if forbidden.search(line):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}: {line}")
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_select_power_requires_support_and_refuses_latency_gate(self):
        from aiter.utility.base_tuner import TunerCommon

        def error(message):
            raise SystemExit(message)

        stub = SimpleNamespace(
            SUPPORTS_POWER_SELECT=False,
            parser=SimpleNamespace(error=error),
            get_out_file=lambda path: path,
        )
        previous = os.environ.get("AITER_SELECT")
        try:
            TunerCommon._apply_select(
                stub,
                SimpleNamespace(select="latency", compare=False, update_improved=False),
            )
            self.assertEqual(stub.policy.name, "latency")
            self.assertEqual(os.environ.get("AITER_SELECT"), previous)
            with self.assertRaises(SystemExit) as unsupported:
                TunerCommon._apply_select(
                    stub,
                    SimpleNamespace(
                        select="power", compare=False, update_improved=False
                    ),
                )
            self.assertIn("not supported", str(unsupported.exception))
            stub.SUPPORTS_POWER_SELECT = True
            with self.assertRaises(SystemExit) as gated:
                TunerCommon._apply_select(
                    stub,
                    SimpleNamespace(
                        select="power",
                        compare=True,
                        update_improved=True,
                        tune_file="/tmp/out.csv",
                    ),
                )
            self.assertIn("latency", str(gated.exception))
        finally:
            if previous is None:
                os.environ.pop("AITER_SELECT", None)
            else:
                os.environ["AITER_SELECT"] = previous

    def test_moe_post_process_keeps_measured_watts(self):
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import (
            GroupedFmoeTuner,
            _frame_keeping_watts,
        )

        frame = _frame_keeping_watts(
            ["token", "us"],
            [{"token": 1, "us": 2.0, "watts": 400.0}],
        )
        self.assertEqual(float(frame.iloc[0]["watts"]), 400.0)
        dropped = GroupedFmoeTuner.__new__(GroupedFmoeTuner)
        dropped.columns = ["token", "us"]
        kept = dropped.post_process([{"token": 1, "us": 2.0, "watts": 500.0}], None)
        self.assertEqual(float(kept.iloc[0]["watts"]), 500.0)

    def test_power_tune_of_shipped_table_writes_to_power_configs(self):
        import argparse
        import tempfile

        from aiter.utility.base_tuner import TunerCommon

        with tempfile.TemporaryDirectory() as root:
            shipped = f"{root}/aiter/configs/tuned_fmoe.csv"
            parser = argparse.ArgumentParser()
            parser.add_argument("-o", dest="tune_file", default=shipped)
            stub = SimpleNamespace(
                parser=parser, get_out_file=lambda path: path.split(os.pathsep)[0]
            )
            with mock.patch("aiter.jit.core.AITER_ROOT_DIR", root):
                args = SimpleNamespace(tune_file=shipped)
                TunerCommon._redirect_power_output(stub, args)
                self.assertEqual(
                    args.tune_file,
                    f"{root}/aiter/configs/power_configs/tuned_fmoe.csv",
                )
                chosen = SimpleNamespace(tune_file="/tmp/my_model_power.csv")
                TunerCommon._redirect_power_output(stub, chosen)
                self.assertEqual(chosen.tune_file, "/tmp/my_model_power.csv")
                explicit = SimpleNamespace(
                    tune_file=f"{root}/aiter/configs/model_configs/gptoss_tuned_fmoe.csv"
                )
                TunerCommon._redirect_power_output(stub, explicit)
                self.assertEqual(
                    explicit.tune_file,
                    f"{root}/aiter/configs/power_configs/gptoss_tuned_fmoe.csv",
                )

    def test_merge_refuses_power_and_latency_rows_for_one_shape(self):
        import pandas as pd

        from aiter.utility.power_configs import power_merge_conflict

        mixed = pd.DataFrame(
            [
                {"M": 1, "us": 5.0, "select": 0, "power_cap_w": 0},
                {"M": 1, "us": 9.0, "select": "power", "power_cap_w": "1400"},
            ]
        )
        self.assertIn("latency row", power_merge_conflict(mixed, ["M"]))
        caps = pd.DataFrame(
            [
                {"M": 1, "us": 5.0, "select": "power", "power_cap_w": "1400"},
                {"M": 1, "us": 9.0, "select": "power", "power_cap_w": "1000"},
            ]
        )
        self.assertIn("power_cap_w", power_merge_conflict(caps, ["M"]))
        same = caps.assign(power_cap_w="1400")
        self.assertIsNone(power_merge_conflict(same, ["M"]))
        latency_only = pd.DataFrame([{"M": 1, "us": 5.0}, {"M": 1, "us": 6.0}])
        self.assertIsNone(power_merge_conflict(latency_only, ["M"]))

    def test_power_overlay_replaces_only_covered_shapes(self):
        import tempfile

        import pandas as pd

        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS
        from aiter.utility.power_configs import _overlay_power_tables

        with tempfile.TemporaryDirectory() as tmp:
            latency_file = f"{tmp}/latency.csv"
            power_file = f"{tmp}/tuned_demo.csv"
            pd.DataFrame(
                [
                    {"M": 1, "us": 5.0, "kernel": "fast", "xbf16": 0},
                    {"M": 2, "us": 7.0, "kernel": "only_latency", "xbf16": 0},
                ]
            ).to_csv(latency_file, index=False)
            pd.DataFrame(
                [
                    {
                        "M": 1.0,
                        "us": 9.0,
                        "kernel": "cool",
                        "watts": 300.0,
                        "select": "power",
                    }
                ]
            ).to_csv(power_file, index=False)
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M"]
                ),
                mock.patch("tempfile.gettempdir", return_value=tmp),
            ):
                merged_path = _overlay_power_tables(
                    AITER_CONFIGS, latency_file, [power_file], "tuned_demo", None
                )
            merged = pd.read_csv(merged_path).sort_values("M")
        self.assertEqual(list(merged["kernel"]), ["cool", "only_latency"])
        self.assertEqual(list(merged["select"]), ["power", "latency"])
        self.assertEqual(list(merged["xbf16"]), [0, 0])

    def test_power_overlay_ignores_rows_not_stamped_power(self):
        import tempfile

        import pandas as pd

        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS
        from aiter.utility.power_configs import _overlay_power_tables

        with tempfile.TemporaryDirectory() as tmp:
            latency_file = f"{tmp}/latency.csv"
            stamped = f"{tmp}/tuned_demo.csv"
            unstamped = f"{tmp}/old_tuned_demo.csv"
            pd.DataFrame(
                [
                    {"M": 1, "us": 5.0, "kernel": "shipped_1"},
                    {"M": 2, "us": 7.0, "kernel": "shipped_2"},
                    {"M": 3, "us": 8.0, "kernel": "shipped_3"},
                ]
            ).to_csv(latency_file, index=False)
            pd.DataFrame(
                [
                    {"M": 1, "us": 9.0, "kernel": "cool", "select": "power"},
                    {"M": 2, "us": 6.0, "kernel": "latency_pick", "select": ""},
                ]
            ).to_csv(stamped, index=False)
            # An older or hand-copied table with no select column.
            pd.DataFrame([{"M": 3, "us": 4.0, "kernel": "hand_copied"}]).to_csv(
                unstamped, index=False
            )
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M"]
                ),
                mock.patch("tempfile.gettempdir", return_value=tmp),
            ):
                merged_path = _overlay_power_tables(
                    AITER_CONFIGS,
                    latency_file,
                    [stamped, unstamped],
                    "tuned_demo",
                    None,
                )
                only_unstamped = _overlay_power_tables(
                    AITER_CONFIGS, latency_file, [unstamped], "tuned_demo", None
                )
            merged = pd.read_csv(merged_path).sort_values("M")
        self.assertEqual(list(merged["kernel"]), ["cool", "shipped_2", "shipped_3"])
        self.assertEqual(only_unstamped, latency_file)

    def test_power_overlay_replaces_the_row_of_the_same_tag(self):
        import tempfile

        import pandas as pd

        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS
        from aiter.utility.power_configs import _overlay_power_tables

        with tempfile.TemporaryDirectory() as tmp:
            latency_file = f"{tmp}/latency.csv"
            power_file = f"{tmp}/tuned_demo.csv"
            pd.DataFrame(
                [
                    {"M": 1, "kernel": "shipped_blank", "_tag": ""},
                    {"M": 2, "kernel": "shipped_labeled", "_tag": "asm_label"},
                    {"M": 3, "kernel": "shipped_replaced", "_tag": "flydsl_fallback"},
                    {"M": 3, "kernel": "shipped_flydsl", "_tag": ""},
                    # The model_configs/ merge's fill for a file without _tag.
                    {"M": 4, "kernel": "shipped_merged", "_tag": "0"},
                ]
            ).to_csv(latency_file, index=False)
            pd.DataFrame(
                [
                    {"M": m, "kernel": f"power_{m}", "_tag": "", "select": "power"}
                    for m in (1, 2, 3, 4)
                ]
            ).to_csv(power_file, index=False)
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M", "_tag"]
                ),
                mock.patch("tempfile.gettempdir", return_value=tmp),
            ):
                merged_path = _overlay_power_tables(
                    AITER_CONFIGS, latency_file, [power_file], "tuned_demo", None
                )
            merged = pd.read_csv(merged_path, keep_default_na=False)
        # No tag (blank or the merge's 0) matches no tag; another tag keeps its row.
        self.assertEqual(
            sorted(merged["kernel"]),
            [
                "power_1",
                "power_2",
                "power_3",
                "power_4",
                "shipped_labeled",
                "shipped_replaced",
            ],
        )

    def test_power_overlay_reads_a_float_tag_column_as_untagged(self):
        import tempfile

        import numpy as np
        import pandas as pd

        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS
        from aiter.utility.power_configs import _overlay_power_tables
        from aiter.utility.tune_result import row_tag

        for none in (None, np.nan, "", " ", 0, 0.0, -0.0, "0", "0.0", np.float32(0)):
            self.assertEqual(row_tag(none), "", repr(none))
        for tag in ("asm_label", "flydsl_fallback", "swiglu_limit=7", 1, "1.5"):
            self.assertEqual(row_tag(tag), str(tag))
        with tempfile.TemporaryDirectory() as tmp:
            latency_file = f"{tmp}/latency.csv"
            power_file = f"{tmp}/tuned_demo.csv"
            # Only blanks and zeros: pandas reads the column as floats (NaN, 0.0).
            pd.DataFrame(
                [
                    {"M": 1, "kernel": "shipped_blank", "_tag": ""},
                    {"M": 2, "kernel": "shipped_merged", "_tag": "0"},
                ]
            ).to_csv(latency_file, index=False)
            self.assertEqual(pd.read_csv(latency_file)["_tag"].dtype, np.float64)
            pd.DataFrame(
                [
                    {"M": m, "kernel": f"power_{m}", "_tag": "", "select": "power"}
                    for m in (1, 2)
                ]
            ).to_csv(power_file, index=False)
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M", "_tag"]
                ),
                mock.patch("tempfile.gettempdir", return_value=tmp),
            ):
                merged_path = _overlay_power_tables(
                    AITER_CONFIGS, latency_file, [power_file], "tuned_demo", None
                )
            merged = pd.read_csv(merged_path, keep_default_na=False)
        self.assertEqual(sorted(merged["kernel"]), ["power_1", "power_2"])

    def test_power_rows_of_a_shape_tagged_blank_and_zero_are_duplicates(self):
        import tempfile

        import pandas as pd

        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS
        from aiter.utility.power_configs import power_rows

        def write(path, kernel, us, watts, tag, cap=300):
            row = {"M": 1, "kernel": kernel, "us": us, "watts": watts}
            row.update(select="power", power_cap_w=cap, _tag=tag)
            pd.DataFrame([row]).to_csv(path, index=False)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                AITER_CONFIG, "_shape_dedup_keys", return_value=["M", "_tag"]
            ),
        ):
            blank, zero = f"{tmp}/a_tuned_demo.csv", f"{tmp}/b_tuned_demo.csv"
            # The same conditions: the lowest energy row stays, the other is removed.
            write(blank, "fast", 1.0, 900.0, "")
            write(zero, "frugal", 2.0, 100.0, "0")
            with self.assertRaisesRegex(RuntimeError, "lowest package energy"):
                power_rows(AITER_CONFIGS, [blank, zero], "tuned_demo", None)
            self.assertTrue(pd.read_csv(blank).empty)
            self.assertEqual(list(pd.read_csv(zero)["kernel"]), ["frugal"])
            # Other conditions: raises, rewriting no file.
            write(blank, "capped", 1.0, 900.0, "", cap=200)
            with self.assertRaisesRegex(RuntimeError, "No config file was rewritten"):
                power_rows(AITER_CONFIGS, [blank, zero], "tuned_demo", None)
            self.assertEqual(list(pd.read_csv(blank)["kernel"]), ["capped"])

    def test_mxfp4_power_tune_into_power_configs_writes_the_moev2_copy(self):
        import tempfile

        import pandas as pd

        from aiter.moev2.dispatch import power
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner(
            "testMxfp4", ["token"], ["us", "kernelName1"], "test parser"
        )
        tuner.policy = SimpleNamespace(measures_power=True)
        results = pd.DataFrame([{"token": 1, "us": 10.0, "kernelName1": "k"}])
        with tempfile.TemporaryDirectory() as tmp:
            file = f"{tmp}/tuned_fmoe_mx.csv"
            read = []
            with (
                mock.patch.object(power, "POWER", Path(tmp).resolve()),
                mock.patch.object(
                    power, "convert", side_effect=lambda: read.append(pd.read_csv(file))
                ) as convert,
            ):
                tuner.result_to_csv(results, file)
            convert.assert_called_once_with()
        # Converted after the table is written.
        self.assertEqual(list(read[0]["kernelName1"]), ["k"])

    def test_power_tune_into_power_configs_writes_the_moev2_copy(self):
        from aiter.moev2.dispatch import power
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.FmoeTuner.__new__(gemm_moe_tune.FmoeTuner)
        inside = str(power.POWER / "tuned_fmoe_demo.csv")
        for measures_power, file, converted in (
            (True, inside, True),
            (False, inside, False),
            (True, "/tmp/tuned_fmoe.csv", False),
        ):
            tuner.policy = SimpleNamespace(measures_power=measures_power)
            with mock.patch.object(power, "convert") as convert:
                tuner._write_v2_power_copy(file)
            self.assertEqual(convert.called, converted, (measures_power, file))

        tuner.policy = SimpleNamespace(measures_power=True)
        with (
            mock.patch.object(power, "convert", side_effect=ValueError("bad row")),
            self.assertLogs("aiter", "WARNING") as logs,
        ):
            tuner._write_v2_power_copy(inside)
        self.assertIn("bad row", logs.output[0])
        self.assertIn(power.COMMAND, logs.output[0])

    def test_prebuild_config_load_does_not_import_aiter_package(self):
        import subprocess

        script = """
import os
import sys

sys.path.insert(0, os.path.join(os.environ["AITER_REPO"], "aiter"))
os.environ["AITER_SELECT"] = "power"
from jit import core

assert "aiter" not in sys.modules
path = core.AITER_CONFIGS.AITER_CONFIG_BF16_BATCHED_GEMM_FILE
assert path
assert "aiter" not in sys.modules
"""
        env = os.environ.copy()
        env["AITER_REPO"] = str(REPO_ROOT)
        env["AITER_SELECT"] = "power"
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def test_graph_replay_reads_a_launch_bound_kernel_at_full_power(self):
        """Real sensor: host work between launches must not dilute the sample."""
        import time

        import torch

        from aiter.test_common import run_perftest
        from aiter.utility import package_power

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")
        device = torch.cuda.current_device()
        path = package_power.power_input_path(device)
        if path is None or package_power._read_watts(path) is None:
            self.skipTest("package power sensor (power1_input) is not readable")

        a = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        _, us = run_perftest(torch.mm, a, b, num_warmup=2, num_iters=101)

        def launch_bound():
            # ~100 us of host work per ~20 us kernel, like a heavy launch path.
            end = time.perf_counter() + 100e-6
            while time.perf_counter() < end:
                pass
            torch.mm(a, b)

        back_to_back = package_power.measure_package_watts(
            lambda: torch.mm(a, b), device_index=device
        )
        eager_raw = package_power.measure_package_watts(
            launch_bound, device_index=device
        )
        with mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "1"}):
            graph = package_power.measure_kernel(
                launch_bound, device_index=device, kernel_us=us
            )
        print(
            f"\ngraph check: us={us:.1f} back_to_back={back_to_back:.0f} W "
            f"eager_raw={eager_raw:.0f} W graph={graph:.0f} W"
        )
        self.assertGreater(graph, 0.85 * back_to_back)
        self.assertGreater(graph, eager_raw + 0.5 * (back_to_back - eager_raw))

    def test_power_sample_of_a_large_gemm_tracks_a_busy_gpu(self):
        """Real sensor: the tuner's sample must see the kernel, not idle time."""
        import time

        import torch

        from aiter.utility import package_power
        from aiter.utility.selection_policy import POWER

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")
        device = torch.cuda.current_device()
        path = package_power.power_input_path(device)
        if path is None or package_power._read_watts(path) is None:
            self.skipTest("package power sensor (power1_input) is not readable")

        idle = []
        deadline = time.perf_counter() + 0.4
        while time.perf_counter() < deadline:
            watts = package_power._read_watts(path)
            if watts is not None:
                idle.append(watts)
            time.sleep(0.005)
        idle_w = sum(idle) / len(idle)

        a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        back_to_back = package_power.measure_package_watts(
            lambda: torch.mm(a, b), device_index=device
        )
        timed_kwargs = {"num_warmup": 2, "num_iters": 101, "num_rotate_args": 0}
        tuner_sample = POWER.measure_timed(
            torch.mm, (a, b), timed_kwargs, device_index=device
        )
        print(
            f"\npower check: idle={idle_w:.0f} W back_to_back={back_to_back:.0f} W "
            f"tuner={tuner_sample:.0f} W"
        )
        self.assertGreater(tuner_sample, 1.5 * idle_w)
        self.assertGreater(tuner_sample, 0.85 * back_to_back)

    def test_prebuild_duplicate_shapes_resolve_without_aiter_package(self):
        import subprocess
        import tempfile

        script = """
import os
import sys

sys.path.insert(0, os.path.join(os.environ["AITER_REPO"], "aiter"))
from jit import core

try:
    core.AITER_CONFIGS.AITER_CONFIG_BF16_BATCHED_GEMM_FILE
except RuntimeError as exc:
    assert "lowest 'us'" in str(exc), exc
else:
    raise AssertionError("duplicate shapes were not reported")
assert "aiter" not in sys.modules
"""
        header = "gfx,cu_num,B,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio"
        rows = [
            "gfx942,304,16,1,1280,8192,78,0,111.9,slow,3.0,3000.0,0.0",
            "gfx942,304,16,1,1280,8192,29,0,90.5,fast,3.5,3500.0,0.0",
        ]
        for select in ("latency", "power"):
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for index, row in enumerate(rows):
                    path = os.path.join(tmp, f"bf16_tuned_batched_gemm_{index}.csv")
                    with open(path, "w", encoding="ascii") as handle:
                        handle.write(f"{header}\n{row}\n")
                    paths.append(path)
                env = os.environ.copy()
                env["AITER_REPO"] = str(REPO_ROOT)
                env["AITER_SELECT"] = select
                env["AITER_CONFIG_BF16_BATCHED_GEMM"] = os.pathsep.join(paths)
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                    cwd=str(REPO_ROOT),
                    check=False,
                )
                self.assertEqual(
                    result.returncode, 0, select + result.stderr + result.stdout
                )
                with open(paths[0], encoding="ascii") as handle:
                    self.assertNotIn("slow", handle.read())


if __name__ == "__main__":
    unittest.main()
