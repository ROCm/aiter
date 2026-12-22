# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Second timing pass of the fmoe tuner on more random routings.

Which candidates the first pass keeps (aiter.tuning.moe.retime.plan), how
their times are averaged (merge), and how FmoeTuner.tune() runs the second
pass. mp_tuner and the candidate generators are replaced, so no GPU is used.
"""

import contextlib
import importlib.util
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

_BF16 = (
    "ActivationType.Silu",
    "torch.bfloat16",
    "torch.bfloat16",
    "torch.bfloat16",
    "QuantType.No",
    1,
    0,
)
SHAPE = ("gfx950", 256, 32, 4096, 1024, 8, 2) + _BF16
OTHER_SHAPE = ("gfx950", 256, 512, 4096, 1024, 8, 2) + _BF16
# Same order as the key list in aiter.tuning.moe.fused_moe.main().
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
GENERATORS = (
    "gen_2stages_asm1_task",
    "gen_2stages_task",
    "gen_flydsl_2stages_task",
    "gen_flydsl_v2_2stages_task",
    "gen_flydsl_i4_2stages_task",
    "gen_opus_2stages_task",
    "gen_1stage_asm_task",
)
_TUNER_ENV = (
    "TUNE_ONLY",
    "OPUS_ONLY",
    "OPUS_SKIP_CKTILE",
    "TUNE_MOE_KERNEL_REGEX",
    "AITER_FMOE_TUNE_EXCLUDE_KERNELS",
)


# tune() test: first-pass times on routing 0, then retimes per (kernel, routing).
FIRST = {"a": 10.0, "a2": 10.4, "b": 10.0}
LATER = {
    ("a", 1): 12.0,
    ("a", 2): 14.0,
    ("a", 3): 12.0,
    ("a2", 1): 10.0,
    ("a2", 2): 10.6,
    ("a2", 3): 10.0,
}


def _gen(*args, routing_seed=0, device=None):
    return {"routing_seed": routing_seed, "args": args, "device": device}


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestShortlist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.tuning.moe import retime
        from aiter.utility.tune_result import TuneResult

        cls.retime = retime
        cls.TuneResult = TuneResult

    def setUp(self):
        self.results = []

    def add(
        self, stage, name, block_m, us, err=0.0, v2=0, nt=None, flat=0, shape=SHAPE
    ):
        """Append one first-pass result and return its index."""
        tag = (shape, stage, name, block_m, flat, v2) + (() if nt is None else (nt,))
        self.results.append(self.TuneResult(tag, us, err))
        return len(self.results) - 1

    def shortlist(self):
        return self.retime.plan(self.results, err_ratio=0.1)[0]

    def test_a_clear_winner_is_not_retimed(self):
        self.add("stage1", "a", 32, 10.0)
        self.add("stage2", "b", 32, 10.0)
        self.add("stage1", "c", 64, 12.0)
        self.add("stage2", "d", 64, 12.0)
        self.assertEqual(self.shortlist(), [])

    def test_one_config_retimes_only_its_close_stage_kernels(self):
        a = self.add("stage1", "a", 32, 10.0)
        a2 = self.add("stage1", "a2", 32, 10.4)
        self.add("stage2", "b", 32, 10.0)
        self.add("stage1", "c", 64, 12.0)
        self.add("stage2", "d", 64, 12.0)
        self.assertEqual(self.shortlist(), [a, a2])

    def test_close_configs_retime_every_kept_kernel(self):
        a = self.add("stage1", "a", 32, 10.0)
        b = self.add("stage2", "b", 32, 10.0)
        c = self.add("stage1", "c", 64, 10.5)
        d = self.add("stage2", "d", 64, 10.5)
        self.add("stage1", "e", 64, 12.0)
        self.add("stage1", "f", 128, 20.0)
        self.add("stage2", "g", 128, 20.0)
        self.assertEqual(self.shortlist(), [a, b, c, d])

    def test_one_stage_and_two_stage_configs_compete(self):
        s = self.add("asm_1stage", "s", 32, 20.5)
        a = self.add("stage1", "a", 32, 10.0)
        b = self.add("stage2", "b", 32, 10.0)
        self.add("asm_1stage", "far", 32, 30.0)
        self.assertEqual(self.shortlist(), [s, a, b])

    def test_a_fused_quant_stage1_is_not_judged_against_unfused_ones(self):
        # post_process adds the inter-stage quant to "a" only, after this pass.
        a = self.add("stage1", "a", 32, 10.0)
        f = self.add("stage1", "f_fp4", 32, 12.0)
        b = self.add("stage2", "b", 32, 10.0)
        self.add("stage1", "g_fp4", 32, 13.0)
        self.assertEqual(self.shortlist(), [a, f, b])

    def test_xbf16_and_flat_configs_are_judged_in_their_own_class(self):
        # post_process adds the x quant to the non-xbf16 configs and the host
        # sort to the sorted ones.
        cases = {
            "xbf16": ("asm_1stage_xbf16", 0),
            "no_sort": ("asm_1stage", 1),
            "emsort": ("asm_1stage", 2),
            "post_reduce": ("asm_1stage", 3),
        }
        for name, (stage, flat) in cases.items():
            with self.subTest(name):
                self.results = []
                a = self.add("stage1", "a", 32, 10.0)
                b = self.add("stage2", "b", 32, 10.0)
                x = self.add(stage, name, 32, 25.0, flat=flat)
                self.add(stage, f"{name}_far", 32, 30.0, flat=flat)
                self.assertEqual(self.shortlist(), [a, b, x])

    def test_at_most_cap_kernels_per_group(self):
        kept = [self.add("stage1", f"a{k}", 32, 10.0 + k / 10) for k in range(7)]
        self.add("stage2", "b", 32, 10.0)
        self.assertEqual(self.shortlist(), kept[: self.retime.RETIME_CAP])

    def test_failed_or_wrong_candidates_are_never_kept_nor_the_best(self):
        self.add("stage1", "wrong", 32, 5.0, err=0.5)
        self.add("stage1", "crash", 32, -1)
        self.add("stage1", "hang", 32, float("inf"))
        a = self.add("stage1", "a", 32, 10.0)
        a2 = self.add("stage1", "a2", 32, 10.5)
        self.add("stage2", "b", 32, 10.0)
        self.assertEqual(self.shortlist(), [a, a2])

    def test_v2_and_other_kernels_are_not_paired(self):
        x = self.add("stage1", "x_v2", 32, 5.0, v2=1)
        z = self.add("stage2", "z_v2", 32, 10.0, v2=1)
        a = self.add("stage1", "a", 32, 10.0)
        y = self.add("stage2", "y", 32, 5.0)
        self.add("stage2", "b", 32, 10.0)
        self.assertEqual(self.shortlist(), sorted([x, z, a, y]))

    def test_non_ck_kernels_pair_with_ck_nt1_kernels(self):
        f = self.add("stage1", "flydsl_f", 32, 10.0)
        g = self.add("stage1", "flydsl_g", 32, 10.3)
        ck1 = self.add("stage1", "moe_ck2stages_s1", 32, 10.2, nt=1)
        self.add("stage2", "moe_ck2stages_s2", 32, 9.0, nt=1)
        self.add("stage2", "moe_ck2stages_s2", 32, 12.0, nt=0)
        self.assertEqual(self.shortlist(), [f, g, ck1])

    def test_each_shape_is_shortlisted_on_its_own(self):
        self.add("stage1", "a", 32, 1.0)
        self.add("stage2", "b", 32, 1.0)
        c = self.add("stage1", "c", 32, 100.0, shape=OTHER_SHAPE)
        c2 = self.add("stage1", "c2", 32, 104.0, shape=OTHER_SHAPE)
        self.add("stage2", "d", 32, 100.0, shape=OTHER_SHAPE)
        self.assertEqual(self.shortlist(), [c, c2])

    def plan(self):
        return self.retime.plan(self.results, err_ratio=0.1)

    def test_configs_outside_the_margin_cannot_win(self):
        # 109 is 9% behind 100: it keeps its routing-0 time, so it must not
        # compete with the means of the retimed configs.
        a = self.add("stage1", "a", 32, 50.0)
        b = self.add("stage2", "b", 32, 50.0)
        a64 = self.add("stage1", "a64", 64, 50.5)
        b64 = self.add("stage2", "b64", 64, 50.5)
        c = self.add("stage1", "c", 128, 54.5)
        d = self.add("stage2", "d", 128, 54.5)
        self.assertEqual(self.plan(), ([a, b, a64, b64], {c, d}))

    def test_a_block_m_cost_splits_only_the_configs_that_pay_it(self):
        # post_process adds a quant timed per block_m to the "a" pairs, not
        # to the fused "_fp4" ones: bm32 "a" (2 us) stays against bm64 (1.5),
        # bm32 "f_fp4" does not.
        a = self.add("stage1", "a", 32, 1.0)
        a64 = self.add("stage1", "a64", 64, 0.5)
        f = self.add("stage1", "f_fp4", 32, 1.0)
        f64 = self.add("stage1", "f64_fp4", 64, 0.5)
        b = self.add("stage2", "b", 32, 1.0)
        b64 = self.add("stage2", "b64", 64, 1.0)
        planned = self.retime.plan(
            self.results, err_ratio=0.1, quant_by_block_m=lambda shape: True
        )
        self.assertEqual(planned, ([a, a64, f64, b, b64], {f}))
        self.assertEqual(self.plan(), ([a64, f64, b64], {a, f, b}))

    def test_kernels_beyond_the_cap_cannot_win(self):
        kept = [self.add("stage1", f"a{k}", 32, 10.0 + k / 10) for k in range(7)]
        b = self.add("stage2", "b", 32, 10.0)
        cap = self.retime.RETIME_CAP
        self.assertEqual(self.plan(), (kept[:cap], set(kept[cap:])))
        self.assertNotIn(b, self.plan()[1])

    def test_the_unretimed_stage_of_the_one_config_left_can_win(self):
        a = self.add("stage1", "a", 32, 10.0)
        a2 = self.add("stage1", "a2", 32, 10.4)
        self.add("stage2", "b", 32, 10.0)
        c = self.add("stage1", "c", 64, 12.0)
        d = self.add("stage2", "d", 64, 12.0)
        self.assertEqual(self.plan(), ([a, a2], {c, d}))

    def test_without_a_second_pass_every_candidate_can_win(self):
        self.add("stage1", "a", 32, 10.0)
        self.add("stage2", "b", 32, 10.0)
        self.add("stage1", "c", 64, 12.0)
        self.add("stage2", "d", 64, 12.0)
        self.add("stage1", "a", 32, 30.0, shape=OTHER_SHAPE)
        self.add("stage2", "b", 32, 30.0, shape=OTHER_SHAPE)
        self.assertEqual(self.plan(), ([], set()))

    def test_only_shapes_with_a_second_pass_have_outside_candidates(self):
        self.add("stage1", "a", 32, 1.0)
        self.add("stage2", "b", 32, 1.0)
        self.add("stage1", "far", 64, 2.0)
        self.add("stage2", "far2", 64, 2.0)
        c = self.add("stage1", "c", 32, 100.0, shape=OTHER_SHAPE)
        c2 = self.add("stage1", "c2", 32, 104.0, shape=OTHER_SHAPE)
        self.add("stage2", "d", 32, 100.0, shape=OTHER_SHAPE)
        e = self.add("stage1", "e", 64, 120.0, shape=OTHER_SHAPE)
        f = self.add("stage2", "f", 64, 120.0, shape=OTHER_SHAPE)
        self.assertEqual(self.plan(), ([c, c2], {e, f}))


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestMerge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.tuning.moe import retime
        from aiter.utility.tune_result import TuneResult

        cls.retime = retime
        cls.TuneResult = TuneResult

    def result(self, name, us, err=0.0):
        return self.TuneResult((SHAPE, "stage1", name, 32), us, err)

    def first(self):
        return [self.result("a", 10.0), self.result("b", 20.0), self.result("c", 30.0)]

    def test_retimed_candidates_take_the_mean_routing_by_routing(self):
        extra = [
            self.result("a", 12.0, 0.01),
            self.result("c", 33.0),
            self.result("a", 14.0, 0.02),
            self.result("c", 36.0),
        ]
        merged = self.retime.merge(self.first(), [0, 2], extra)
        self.assertEqual([r[1] for r in merged], [12.0, 20.0, 33.0])
        self.assertEqual(merged[0][2], 0.02)
        self.assertEqual(merged[0][0], (SHAPE, "stage1", "a", 32))

    def test_a_failure_on_any_routing_fails_the_candidate(self):
        for failed in (-1, float("inf")):
            with self.subTest(failed=failed):
                extra = [self.result("a", 12.0), self.result("a", failed, 1.0)]
                merged = self.retime.merge(self.first(), [0], extra)
                self.assertEqual(merged[0][1], failed)
                self.assertEqual(merged[0][2], 1.0)

    def test_retimes_must_cover_every_candidate(self):
        with self.assertRaisesRegex(ValueError, "3 retimes for 2 candidates"):
            self.retime.merge(self.first(), [0, 2], [self.result("a", 1.0)] * 3)

    def test_with_routing_only_changes_the_input_routing(self):
        task = ((SHAPE, "stage1", "a", 32), _gen, ("x",), "rest")
        moved = self.retime.with_routing(task, 2)
        self.assertEqual(moved[0], task[0])
        self.assertEqual(moved[2:], task[2:])
        self.assertEqual(
            moved[1](1, 2, device="cpu"),
            {"routing_seed": 2, "args": (1, 2), "device": "cpu"},
        )


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestTuneRetimesOnRoutings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.tuning.moe import fused_moe
        from aiter.utility.tune_result import TuneResult
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        cls.fused_moe = fused_moe
        cls.gemm_moe_tune = gemm_moe_tune
        cls.TuneResult = TuneResult

    def tuner_and_args(self, *argv):
        tuner = self.gemm_moe_tune.FmoeTuner("retimeFmoe", KEYS, RESULT_LIST, "retime")
        with mock.patch.object(sys, "argv", ["gemm_moe_tune.py", *argv]):
            return tuner, tuner.parse_args()

    def untuned(self):
        row = {
            "gfx": "gfx950",
            "cu_num": 256,
            "token": 32,
            "model_dim": 4096,
            "inter_dim": 1024,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.bfloat16",
            "q_dtype_w": "torch.bfloat16",
            "q_type": "QuantType.No",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        return pd.DataFrame([row])[KEYS]

    def run_tune(self, *argv, balance=False, env_seed=None):
        tuner, args = self.tuner_and_args(*argv)
        tasks = [
            ((SHAPE, "stage1", "a", 32), _gen, ()),
            ((SHAPE, "stage1", "a2", 32), _gen, ()),
            ((SHAPE, "stage2", "b", 32), _gen, ()),
        ]
        calls = []

        def fake_mp(sent, *args, **kwargs):
            calls.append((list(sent), kwargs))
            if len(calls) == 1:
                return [self.TuneResult(t[0], FIRST[t[0][2]], 0.0) for t in sent]
            return [
                self.TuneResult(
                    t[0], LATER[(t[0][2], t[1].keywords["routing_seed"])], 0.0
                )
                for t in sent
            ]

        def generator(name):
            return lambda *a, **k: list(tasks) if name == "gen_2stages_task" else []

        cleaned = {k: v for k, v in os.environ.items() if k not in _TUNER_ENV}
        cleaned["TUNE_ONLY"] = "cktile"
        cleaned.pop("TUNE_MOE_ROUTING_SEED", None)
        if env_seed is not None:
            cleaned["TUNE_MOE_ROUTING_SEED"] = env_seed
        with (
            mock.patch.object(self.fused_moe, "get_gfx", return_value="gfx950"),
            mock.patch.object(self.fused_moe, "mp_tuner", fake_mp),
            mock.patch.object(self.fused_moe, "TUNE_MOE_EXPERT_BALANCE", balance),
            mock.patch.dict(os.environ, cleaned, clear=True),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.ExitStack() as stack,
        ):
            for name in GENERATORS:
                stack.enter_context(mock.patch.object(tuner, name, generator(name)))
            out = tuner.tune(self.untuned(), None, args)
        return out, calls

    def test_close_candidates_are_timed_on_routings_1_and_2(self):
        out, calls = self.run_tune()
        self.assertEqual(len(calls), 2)
        sent, kwargs = calls[1]
        self.assertEqual(
            [(t[0][2], t[1].keywords["routing_seed"]) for t in sent],
            [("a", 1), ("a2", 1), ("a", 2), ("a2", 2)],
        )
        self.assertEqual(kwargs["default_device"], "cuda")
        self.assertEqual(
            {r[0][2]: r[1] for r in out}, {"a": 12.0, "a2": 10.3333, "b": 10.0}
        )

    def test_the_routing_of_the_first_pass_is_not_timed_again(self):
        _, calls = self.run_tune(env_seed="1")
        sent, _ = calls[1]
        self.assertEqual(
            [(t[0][2], t[1].keywords["routing_seed"]) for t in sent],
            [("a", 2), ("a2", 2), ("a", 3), ("a2", 3)],
        )

    def test_routings_1_times_routing_0_only(self):
        out, calls = self.run_tune("--retime-routings", "1")
        self.assertEqual(len(calls), 1)
        self.assertEqual({r[0][2]: r[1] for r in out}, FIRST)

    def test_expert_balance_times_routing_0_only(self):
        _, calls = self.run_tune(balance=True)
        self.assertEqual(len(calls), 1)

    def test_ep_and_power_time_routing_0_only(self):
        tuner, args = self.tuner_and_args()
        power = mock.Mock(measures_power=True)
        with (
            mock.patch.object(self.fused_moe, "TUNE_MOE_EXPERT_BALANCE", False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(tuner._retime_routings(args), 3)
            args.ep_size = 8
            self.assertEqual(tuner._retime_routings(args), 1)
            args.ep_size = 0
            with mock.patch.object(tuner, "policy_for", return_value=power):
                self.assertEqual(tuner._retime_routings(args), 1)

    def test_parser_rejects_routings_it_cannot_honour(self):
        for argv in (
            ("--retime-routings", "0"),
            ("--retime-routings", "11"),
            ("--retime-routings", "2", "--ep-size", "8"),
            ("--retime-routings", "2", "--mxfp4-flydsl"),
        ):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                    self.tuner_and_args(*argv)
                self.assertIn("--retime-routings", err.getvalue())

    def test_retime_routings_stop_before_the_check_routings(self):
        from aiter.tuning.moe.default_check import CHECK_ROUTINGS

        _, args = self.tuner_and_args("--retime-routings", str(min(CHECK_ROUTINGS)))
        retimed = set(range(1, args.retime_routings))
        self.assertFalse(retimed & set(CHECK_ROUTINGS))


if __name__ == "__main__":
    unittest.main()
