# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Winner replay for FmoeTuner.post_process.

Each case feeds post_process hand-made (info, us, err) results, shaped like
the ones mp_tuner returns, and checks the full winning row: kernels, block_m,
ksplit, run_1stage, flat, nt, xbf16, times and errors.

post_process times some extra work on the GPU to keep comparisons fair:
the fp4 quant + sort or fp8 cast between stages (per_1x32), the per_1x128
quant that xbf16 kernels fuse, and moe_sorting for FLAT rows. The replay
replaces run_perftest and the tensors built for it, records which function
would have been timed, and returns a fixed time, so post_process launches
nothing. gemm_moe_tune.py still needs torch and aiter to import.
profile_fmoe.csv, which post_process always appends to, is written under a
temporary AITER_ROOT_DIR.
"""

import contextlib
import importlib.util
import io
import math
import os
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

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
]
CHECKED = [
    "block_m",
    "ksplit",
    "kernelName1",
    "kernelName2",
    "run_1stage",
    "flat",
    "nt",
    "xbf16",
    "us1",
    "us2",
    "us",
    "err1",
    "err2",
]

CK1 = "moe_ck2stages_gemm1"
CK2 = "moe_ck2stages_gemm2"


def two_stage(us1, us2, kernel1="s1", kernel2="s2", **row):
    """Expected winning row of a stage1 + stage2 pair."""
    return {
        "block_m": 32,
        "ksplit": 0,
        "kernelName1": kernel1,
        "kernelName2": kernel2,
        "run_1stage": 0,
        "flat": 0,
        "nt": 0,
        "xbf16": 0,
        "us1": us1,
        "us2": us2,
        "us": round(us1 + us2, 4),
        "err1": "0.0%",
        "err2": "0.0%",
        **row,
    }


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "gemm_moe_tune.py needs torch"
)
class TestFmoeWinnerReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        import torch

        from aiter import ActivationType, QuantType, dtypes
        from aiter.fused_moe import AsmMoeMode
        from aiter.tuning.moe import fused_moe, inputs
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        cls.ActivationType = ActivationType
        cls.AsmMoeMode = AsmMoeMode
        cls.QuantType = QuantType
        cls.dtypes = dtypes
        cls.pd = pd
        cls.torch = torch
        cls.gemm_moe_tune = gemm_moe_tune
        cls.fused_moe = fused_moe
        cls.inputs = inputs
        cls.shape = cls.make_shape(token=32)
        cls.other_shape = cls.make_shape(token=64)

    @classmethod
    def make_shape(cls, token, q_dtype_a=None, q_dtype_w=None, q_type=None):
        bf16 = cls.torch.bfloat16
        return (
            "gfx950",
            256,
            token,
            4096,
            1024,
            8,
            2,
            cls.ActivationType.Silu,
            bf16,
            q_dtype_a or bf16,
            q_dtype_w or bf16,
            q_type or cls.QuantType.No,
            1,
            0,
        )

    def setUp(self):
        m = self.gemm_moe_tune
        self.tuner = m.FmoeTuner(
            "replayFmoe", KEYS, RESULT_LIST + ["nt"], "winner replay"
        )
        # The check against the default config runs fused_moe.
        argv = ["gemm_moe_tune.py", "--no-default-check"]
        with mock.patch.object(sys, "argv", argv):
            self.args = self.tuner.parse_args()
        # FmoeTuner's own default, not TunerCommon's 0.05.
        self.assertEqual(self.args.errRatio, 0.1)

    def cand(self, stage, kernel, us, err=0.0, bm=32, v2=0, nt=0, shape=None):
        """One mp_tuner result; the tag matches the generators' layout."""
        tag = (shape or self.shape, stage, kernel, bm, 0, v2, nt)
        return (tag, us, err)

    def powered(self, stage, kernel, us, watts, bm=32):
        """Same tag as cand(), plus the package watts a power tune records."""
        from aiter.utility.tune_result import TuneResult

        tag = (self.shape, stage, kernel, bm, 0, 0, 0)
        return TuneResult(tag, us, 0.0, watts)

    def asm(self, kernel, us, err=0.0, bm=32, shape=None, stage="asm_1stage", flat=0):
        return ((shape or self.shape, stage, kernel, bm, flat), us, err)

    def replay(self, results, timed_us=5.0):
        """timed_us: the time of every timed call, or timed_us(func, args, kwargs)."""
        self.timed = []
        self.timed_calls = []

        def fake_perftest(func, *args, **kwargs):
            self.timed.append(func)
            self.timed_calls.append((func, args, kwargs))
            if callable(timed_us):
                return None, timed_us(func, args, kwargs)
            return None, timed_us

        m = self.gemm_moe_tune
        torch = self.torch
        with tempfile.TemporaryDirectory() as root:
            configs = Path(root, "aiter", "configs")
            configs.mkdir(parents=True)
            env = {
                k: v
                for k, v in os.environ.items()
                if k != "AITER_TUNE_CANDIDATE_DUMP_DIR"
            }
            # --select power writes a ranked profile next to the tuned CSV.
            # Point that file at the temp dir; the default path is the repo.
            if getattr(self.args, "select", None) == "power":
                self.args.profile_file = str(configs / "power.ranked.csv")
            else:
                self.args.profile_file = ""
            with (
                mock.patch.object(self.fused_moe, "AITER_ROOT_DIR", root),
                # The shapes are gfx950's; _is_a8w4_g942 reads the real GPU.
                mock.patch.object(
                    self.inputs, "get_gfx_runtime", return_value="gfx950"
                ),
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch("aiter.test_common.run_perftest", fake_perftest),
                mock.patch.object(torch, "randn"),
                mock.patch.object(torch, "arange"),
                mock.patch.object(torch, "tensor"),
                mock.patch.object(torch, "randint"),
                mock.patch.object(torch, "rand"),
                # The FLAT head-to-head unpacks 19 inputs; its sequences only
                # reach fake_perftest, so the values are never used.
                mock.patch.object(
                    m.FmoeTuner, "generate_data_1stage", return_value=(None,) * 19
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                out = self.tuner.post_process(list(results), self.args)
            profile_path = configs / "profile_fmoe.csv"
            self.assertTrue(profile_path.exists())
            self.profile = self.pd.read_csv(profile_path)
        return out

    def assertTimed(self, expected):
        """expected: the functions timed, in order; a str matches __name__."""
        self.assertEqual(len(self.timed), len(expected), self.timed)
        for func, want in zip(self.timed, expected):
            if isinstance(want, str):
                self.assertEqual(func.__name__, want)
            else:
                self.assertIs(func, want)

    def assertRow(self, row, expected):
        actual = {}
        for col in CHECKED:
            value = row[col]
            if expected[col] is None and (value is None or _is_nan(value)):
                value = None
            actual[col] = value
        self.assertEqual(actual, expected)

    def assertWinner(self, results, expected, timed=(), timed_us=5.0):
        out = self.replay(results, timed_us)
        self.assertEqual(len(out), 1)
        self.assertRow(out.iloc[0], expected)
        self.assertTimed(timed)

    def test_a_invalid_times_and_errors_are_dropped(self):
        results = [
            self.cand("stage1", "s1_err_high", 0.5, err=0.11),
            self.cand("stage1", "s1_minus1", -1),
            self.cand("stage1", "s1_neg_inf", float("-inf")),
            self.cand("stage1", "s1_inf", float("inf")),
            self.cand("stage1", "s1_at_err_ratio", 2.0, err=0.1),
            self.cand("stage1", "s1_slow", 3.0),
            self.cand("stage2", "s2", 1.0),
        ]
        self.assertWinner(
            results, two_stage(2.0, 1.0, kernel1="s1_at_err_ratio", err1="10.0%")
        )
        # The profile dump keeps rejected rows and formats err on its own path.
        rejected = self.profile[self.profile["kernelName"] == "s1_err_high"]
        self.assertEqual(rejected["err"].tolist(), ["11.0%"])

    def test_a_winner_slower_than_the_default_is_dropped(self):
        self.args.no_default_check = False
        results = [
            self.cand("stage1", "s1", 2.0),
            self.cand("stage2", "s2", 1.0),
        ]
        seen = []

        def check(key, best_one, args):
            seen.append((key, best_one["kernelName1"], best_one["us"]))

        with mock.patch.object(self.tuner, "_check_default", side_effect=check):
            out = self.replay(results)
        self.assertTrue(out.empty)
        self.assertEqual(seen, [(self.shape, "s1", 3.0)])
        shape_key = self.tuner.lookup_key(dict(zip(KEYS, self.shape)))
        self.assertEqual(self.tuner.dropped_keys, {shape_key})
        self.assertEqual(self.tuner.settled_keys, {shape_key})

    def test_a_winner_that_loses_to_the_row_on_file_writes_nothing(self):
        self.args.no_default_check = False
        results = [
            self.cand("stage1", "s1", 2.0),
            self.cand("stage2", "s2", 1.0),
        ]
        with mock.patch.object(self.tuner, "_check_default", return_value="old"):
            out = self.replay(results)
        self.assertTrue(out.empty)
        self.assertEqual(self.tuner.dropped_keys, frozenset())
        self.assertEqual(
            self.tuner.settled_keys,
            {self.tuner.lookup_key(dict(zip(KEYS, self.shape)))},
        )

        with mock.patch.object(self.tuner, "_check_default", return_value="new"):
            out = self.replay(results)
        self.assertEqual(out.iloc[0]["kernelName1"], "s1")

    def test_an_inconclusive_check_writes_nothing_and_settles_nothing(self):
        self.args.no_default_check = False
        results = [
            self.cand("stage1", "s1", 2.0),
            self.cand("stage2", "s2", 1.0),
        ]
        with mock.patch.object(
            self.tuner, "_check_default", return_value="inconclusive"
        ):
            out = self.replay(results)
        self.assertTrue(out.empty)
        self.assertEqual(self.tuner.dropped_keys, frozenset())
        self.assertEqual(self.tuner.settled_keys, frozenset())

    def test_nan_error_is_dropped(self):
        # nan <= errRatio is false, so a NaN reading does not pass the filter.
        results = [
            self.cand("stage1", "s1_nan", 0.1, err=float("nan")),
            self.cand("stage1", "s1_ok", 2.0),
            self.cand("stage2", "s2", 1.0),
        ]
        self.assertWinner(results, two_stage(2.0, 1.0, kernel1="s1_ok"))

    def test_power_select_prefers_lower_energy(self):
        # Pair energy is us1*watts1 + us2*watts2. These inputs make latency
        # and power disagree, so a refactor that keeps idxmin(us) fails.
        cool = [
            self.powered("stage1", "s1_cool", 10.0, 2.0, bm=32),
            self.powered("stage2", "s2_cool", 10.0, 2.0, bm=32),
        ]
        hot = [
            self.powered("stage1", "s1_hot", 3.0, 20.0, bm=64),
            self.powered("stage2", "s2_hot", 3.0, 20.0, bm=64),
        ]
        with self.subTest("power: 10*2 + 10*2 = 40 beats 3*20 + 3*20 = 120"):
            self.args.select = "power"
            self.assertWinner(
                cool + hot,
                two_stage(10.0, 10.0, kernel1="s1_cool", kernel2="s2_cool"),
            )
        with self.subTest("latency on the same rows picks the 6 us pair"):
            self.args.select = "latency"
            self.assertWinner(
                cool + hot,
                two_stage(3.0, 3.0, kernel1="s1_hot", kernel2="s2_hot", block_m=64),
            )
        with self.subTest("equal energy keeps the lower us"):
            # 10*4 + 10*4 = 80 and 4*10 + 4*10 = 80; us 8 beats us 20.
            self.args.select = "power"
            tied = [
                self.powered("stage1", "s1_slow", 10.0, 4.0, bm=32),
                self.powered("stage2", "s2_slow", 10.0, 4.0, bm=32),
                self.powered("stage1", "s1_fast", 4.0, 10.0, bm=64),
                self.powered("stage2", "s2_fast", 4.0, 10.0, bm=64),
            ]
            self.assertWinner(
                tied,
                two_stage(4.0, 4.0, kernel1="s1_fast", kernel2="s2_fast", block_m=64),
            )
        with self.subTest("same block_m: dedup keeps the lower stage energy"):
            # Stage energy 10*1 = 10 beats 2*20 = 40, so the slow stage1 stays.
            self.args.select = "power"
            same_block = [
                self.powered("stage1", "s1_cool", 10.0, 1.0),
                self.powered("stage1", "s1_hot", 2.0, 20.0),
                self.powered("stage2", "s2", 1.0, 1.0),
            ]
            self.assertWinner(same_block, two_stage(10.0, 1.0, kernel1="s1_cool"))

    def test_b_pairs_share_block_m(self):
        # The best stage1 (bm32) and best stage2 (bm64) never pair: 1 + 1 = 2.
        results = [
            self.cand("stage1", "s1_bm32", 1.0, bm=32),
            self.cand("stage1", "s1_bm64_sk2", 4.0, bm=64),
            self.cand("stage2", "s2_bm32", 5.0, bm=32),
            self.cand("stage2", "s2_bm64", 1.0, bm=64),
        ]
        self.assertWinner(
            results,
            two_stage(
                4.0, 1.0, kernel1="s1_bm64", kernel2="s2_bm64", block_m=64, ksplit=2
            ),
        )

    def test_c_faster_asm_1stage_beats_every_pair(self):
        results = [
            self.cand("stage1", "s1", 2.0),
            self.cand("stage2", "s2", 2.0),
            self.asm("asm_fmoe", 3.0),
        ]
        self.assertWinner(
            results,
            two_stage(3.0, 0, kernel1="asm_fmoe", kernel2=None, run_1stage=1),
        )

    def test_d_ties_keep_the_first(self):
        with self.subTest("same stage, same us: first result wins"):
            results = [
                self.cand("stage1", "s1_first", 2.0),
                self.cand("stage1", "s1_second", 2.0),
                self.cand("stage2", "s2", 1.0),
            ]
            self.assertWinner(results, two_stage(2.0, 1.0, kernel1="s1_first"))
        with self.subTest("same pair total: the faster stage1 sorts first"):
            results = [
                self.cand("stage1", "s1_bm64", 3.0, bm=64),
                self.cand("stage2", "s2_bm64", 2.0, bm=64),
                self.cand("stage1", "s1_bm32", 2.0, bm=32),
                self.cand("stage2", "s2_bm32", 3.0, bm=32),
            ]
            self.assertWinner(
                results, two_stage(2.0, 3.0, kernel1="s1_bm32", kernel2="s2_bm32")
            )

    def test_e_v2_pairs_only_with_v2(self):
        # Crossing v2 and non-v2 would give 1 + 1 = 2.
        results = [
            self.cand("stage1", "s1", 5.0),
            self.cand("stage1", "s1_v2", 1.0, v2=1),
            self.cand("stage2", "s2", 1.0),
            self.cand("stage2", "s2_v2", 4.0, v2=1),
        ]
        self.assertWinner(
            results, two_stage(1.0, 4.0, kernel1="s1_v2", kernel2="s2_v2")
        )

    def test_nt_hint_pairs_ck_with_nt_agnostic_kernels(self):
        # The nt sweep measures CK on both sides; other kernels only at nt=0.
        with self.subTest("a non-CK stage2 also serves the nt=1 CK stage1"):
            results = [
                self.cand("stage1", f"{CK1}_a", 10.0, nt=0),
                self.cand("stage1", f"{CK1}_b", 1.0, nt=1),
                self.cand("stage2", "flydsl_moe2_x", 1.0, nt=0),
                self.cand("stage2", CK2, 8.0, nt=1),
            ]
            self.assertWinner(
                results,
                two_stage(1.0, 1.0, kernel1=f"{CK1}_b", kernel2="flydsl_moe2_x", nt=1),
            )
        with self.subTest("a CK stage2 measured at nt=0 serves only nt=0"):
            # Crossing nt would give 1 + 1 = 2.
            results = [
                self.cand("stage1", f"{CK1}_a", 10.0, nt=0),
                self.cand("stage1", f"{CK1}_b", 1.0, nt=1),
                self.cand("stage2", CK2, 1.0, nt=0),
                self.cand("stage2", f"{CK2}_nt1", 8.0, nt=1),
            ]
            self.assertWinner(
                results,
                two_stage(1.0, 8.0, kernel1=f"{CK1}_b", kernel2=f"{CK2}_nt1", nt=1),
            )

    def test_flydsl_bf16_layout_pairs_only_with_itself(self):
        # The a16w16 stage1 writes a layout CK stage2 cannot read: 1 + 1 = 2
        # would cross them.
        fly1 = "flydsl_moe1_abf16_wbf16_k"
        fly2 = "flydsl_moe2_abf16_wbf16_k"
        results = [
            self.cand("stage1", fly1, 1.0),
            self.cand("stage1", CK1, 5.0),
            self.cand("stage2", CK2, 1.0),
            self.cand("stage2", fly2, 3.0),
        ]
        self.assertWinner(results, two_stage(1.0, 3.0, kernel1=fly1, kernel2=fly2))

    def test_f_fp4_activation_charges_quant_sort_to_unfused_stage1(self):
        from aiter.ops.quant import fused_dynamic_mxfp4_quant_moe_sort

        fp4 = self.dtypes.fp4x2
        shape = self.make_shape(32, fp4, fp4, self.QuantType.per_1x32)
        timed = [fused_dynamic_mxfp4_quant_moe_sort]
        with self.subTest("the _fp4 stage1 fuses it: 4 + 1 beats 1 + 5 + 1"):
            results = [
                self.cand("stage1", "s1", 1.0, shape=shape),
                self.cand("stage1", "s1_fp4", 4.0, shape=shape),
                self.cand("stage2", "s2", 1.0, shape=shape),
            ]
            self.assertWinner(results, two_stage(4.0, 1.0, kernel1="s1_fp4"), timed)
        with self.subTest("a v2 pair fuses it too: 2 + 1 beats 1 + 5 + 1"):
            results = [
                self.cand("stage1", "s1", 1.0, shape=shape),
                self.cand("stage1", "s1_v2", 2.0, v2=1, shape=shape),
                self.cand("stage2", "s2", 1.0, shape=shape),
                self.cand("stage2", "s2_v2", 1.0, v2=1, shape=shape),
            ]
            self.assertWinner(
                results, two_stage(2.0, 1.0, kernel1="s1_v2", kernel2="s2_v2"), timed
            )
        with self.subTest("the unfused stage1 still wins: 1 + 5 + 1 beats 10 + 1"):
            results = [
                self.cand("stage1", "s1", 1.0, shape=shape),
                self.cand("stage1", "s1_fp4", 10.0, shape=shape),
                self.cand("stage2", "s2", 1.0, shape=shape),
            ]
            self.assertWinner(results, two_stage(6.0, 1.0), timed)

    def test_f_fp4_quant_sort_cost_follows_block_m(self):
        from aiter.ops.quant import fused_dynamic_mxfp4_quant_moe_sort

        fp4 = self.dtypes.fp4x2
        shape = self.make_shape(32, fp4, fp4, self.QuantType.per_1x32)
        cost = {32: 2.0, 64: 7.0}
        # bm32: 1 + 2 + 1 = 4 beats bm64: 0.5 + 7 + 1; swapped costs flip it.
        results = [
            self.cand("stage1", "s1_bm32", 1.0, bm=32, shape=shape),
            self.cand("stage1", "s1_bm64", 0.5, bm=64, shape=shape),
            self.cand("stage2", "s2_bm32", 1.0, bm=32, shape=shape),
            self.cand("stage2", "s2_bm64", 1.0, bm=64, shape=shape),
        ]
        self.assertWinner(
            results,
            two_stage(3.0, 1.0, kernel1="s1_bm32", kernel2="s2_bm32"),
            timed=[fused_dynamic_mxfp4_quant_moe_sort] * 2,
            timed_us=lambda func, args, kwargs: cost[kwargs["block_size"]],
        )
        sizes = sorted(kwargs["block_size"] for _, _, kwargs in self.timed_calls)
        self.assertEqual(sizes, [32, 64])

    def test_fp4_quant_sort_block_size_is_at_least_32(self):
        from aiter.ops.quant import fused_dynamic_mxfp4_quant_moe_sort

        fp4 = self.dtypes.fp4x2
        shape = self.make_shape(32, fp4, fp4, self.QuantType.per_1x32)
        # block_size is max(32, block_m): bm 16 is timed at 32, bm 64 at 64.
        # 1 + 2 + 1 = 4 beats 0.5 + 8 + 1.
        cost = {32: 2.0, 64: 8.0}
        results = [
            self.cand("stage1", "s1_bm16", 1.0, bm=16, shape=shape),
            self.cand("stage1", "s1_bm64", 0.5, bm=64, shape=shape),
            self.cand("stage2", "s2_bm16", 1.0, bm=16, shape=shape),
            self.cand("stage2", "s2_bm64", 1.0, bm=64, shape=shape),
        ]
        self.assertWinner(
            results,
            two_stage(3.0, 1.0, kernel1="s1_bm16", kernel2="s2_bm16", block_m=16),
            timed=[fused_dynamic_mxfp4_quant_moe_sort] * 2,
            timed_us=lambda func, args, kwargs: cost[kwargs["block_size"]],
        )
        sizes = sorted(kwargs["block_size"] for _, _, kwargs in self.timed_calls)
        self.assertEqual(sizes, [32, 64])

    def test_f_fp8_activation_charges_cast_to_unfused_stage1(self):
        shape = self.make_shape(
            32, self.dtypes.fp8, self.dtypes.fp4x2, self.QuantType.per_1x32
        )
        with self.subTest("the _fp8 stage1 fuses the cast: 4 + 1 beats 1 + 5 + 1"):
            results = [
                self.cand("stage1", "s1", 1.0, shape=shape),
                self.cand("stage1", "s1_fp8", 4.0, shape=shape),
                self.cand("stage2", "s2", 1.0, shape=shape),
            ]
            self.assertWinner(
                results, two_stage(4.0, 1.0, kernel1="s1_fp8"), timed=["_act_to_fp8"]
            )
        with self.subTest("the unfused stage1 still wins: 1 + 5 + 1 beats 10 + 1"):
            results = [
                self.cand("stage1", "s1", 1.0, shape=shape),
                self.cand("stage1", "s1_fp8", 10.0, shape=shape),
                self.cand("stage2", "s2", 1.0, shape=shape),
            ]
            self.assertWinner(results, two_stage(6.0, 1.0), timed=["_act_to_fp8"])

    def test_f_gfx942_a8w4_charges_x_quant_to_non_qi_stage1(self):
        from aiter.ops.quant import fused_dynamic_mxfp8_quant_moe_sort

        shape = self.make_shape(
            32, self.dtypes.fp8, self.dtypes.fp4x2, self.QuantType.per_1x32
        )
        timed = [fused_dynamic_mxfp8_quant_moe_sort]
        cases = (
            ("the _qi stage1 quantizes x: 11 + 1 beats 10 + 3 + 1", 11.0, "s1_qi"),
            ("the other stage1 still wins: 10 + 3 + 1 beats 20 + 1", 20.0, "s1"),
        )
        for name, qi_us, winner in cases:
            with self.subTest(name), mock.patch.object(
                self.fused_moe, "_is_a8w4_g942", return_value=True
            ), mock.patch("aiter.fused_moe.moe_sorting", return_value=(None,) * 5):
                results = [
                    self.cand("stage1", "s1", 10.0, shape=shape),
                    self.cand("stage1", "s1_qi", qi_us, shape=shape),
                    self.cand("stage2", "s2", 1.0, shape=shape),
                ]
                expected = (
                    two_stage(qi_us, 1.0, kernel1="s1_qi", xbf16=1)
                    if winner == "s1_qi"
                    else two_stage(13.0, 1.0)
                )
                self.assertWinner(results, expected, timed, timed_us=3.0)

    def test_f_per_1x128_charges_quant_to_non_xbf16_kernels(self):
        from aiter.ops.quant import per_group_quant_hip

        fp8 = self.dtypes.fp8
        shape = self.make_shape(32, fp8, fp8, self.QuantType.per_1x128)
        asm_row = {"kernel2": None, "run_1stage": 1}
        with self.subTest("the xbf16 kernel quantizes its input: 4 beats 1 + 5"):
            results = [
                self.asm("asm_plain", 1.0, shape=shape),
                self.asm("asm_xbf16", 4.0, shape=shape, stage="asm_1stage_xbf16"),
            ]
            self.assertWinner(
                results,
                two_stage(4.0, 0, kernel1="asm_xbf16", xbf16=1, **asm_row),
                timed=[per_group_quant_hip],
            )
        with self.subTest("the plain kernel still wins: 1 + 5 beats 10"):
            results = [
                self.asm("asm_plain", 1.0, shape=shape),
                self.asm("asm_xbf16", 10.0, shape=shape, stage="asm_1stage_xbf16"),
            ]
            self.assertWinner(
                results,
                two_stage(6.0, 0, kernel1="asm_plain", **asm_row),
                timed=[per_group_quant_hip],
            )

    def flat_race(self, shape, flat_us=3.0):
        no_sort = self.AsmMoeMode.NO_SORT.value
        return [
            self.asm("asm_flat", flat_us, shape=shape, flat=no_sort),
            self.asm("asm_sorted", 1.0, shape=shape),
        ]

    def test_g_sorted_kernels_pay_moe_sorting(self):
        from aiter.fused_moe import moe_sorting

        no_sort = self.AsmMoeMode.NO_SORT.value
        asm_row = {"kernel2": None, "run_1stage": 1}
        # The head-to-head only runs for per_1x128, so nothing else is timed.
        with self.subTest("FLAT 3 beats the sorted kernel's 1 + 5"):
            self.assertWinner(
                self.flat_race(self.shape),
                two_stage(3.0, 0, kernel1="asm_flat", flat=no_sort, **asm_row),
                timed=[moe_sorting],
            )
        with self.subTest("the sorted kernel still wins: 1 + 5 beats FLAT 10"):
            self.assertWinner(
                self.flat_race(self.shape, flat_us=10.0),
                two_stage(6.0, 0, kernel1="asm_sorted", **asm_row),
                timed=[moe_sorting],
            )

    def test_g_moe_sorting_cost_follows_block_m(self):
        from aiter.fused_moe import moe_sorting

        no_sort = self.AsmMoeMode.NO_SORT.value
        cost = {32: 2.0, 64: 7.0}
        # bm32: 1 + 2 = 3 beats bm64: 0.5 + 7 and FLAT 4; swapped costs flip it.
        # moe_sorting(topk_ids, topk_w, expert, model_dim, dtype, block_m)
        results = [
            self.asm("asm_sorted_bm32", 1.0, bm=32),
            self.asm("asm_sorted_bm64", 0.5, bm=64),
            self.asm("asm_flat", 4.0, bm=32, flat=no_sort),
        ]
        self.assertWinner(
            results,
            two_stage(3.0, 0, kernel1="asm_sorted_bm32", kernel2=None, run_1stage=1),
            timed=[moe_sorting] * 2,
            timed_us=lambda func, args, kwargs: cost[args[5]],
        )
        self.assertEqual(sorted(args[5] for _, args, _ in self.timed_calls), [32, 64])

    def test_moe_sorting_uses_the_row_block_m(self):
        from aiter.fused_moe import moe_sorting

        # bm 16 is passed through as 16. max(32, block_m) would ask for 32.
        # 1 + 2 = 3 beats 0.5 + 9 and FLAT 4.
        cost = {16: 2.0, 64: 9.0}
        results = [
            self.asm("asm_sorted_bm16", 1.0, bm=16),
            self.asm("asm_sorted_bm64", 0.5, bm=64),
            self.asm("asm_flat", 4.0, bm=16, flat=self.AsmMoeMode.NO_SORT.value),
        ]
        self.assertWinner(
            results,
            two_stage(
                3.0,
                0,
                kernel1="asm_sorted_bm16",
                kernel2=None,
                run_1stage=1,
                block_m=16,
            ),
            timed=[moe_sorting] * 2,
            timed_us=lambda func, args, kwargs: cost[_block_m_arg(args, kwargs)],
        )
        self.assertEqual(
            sorted(_block_m_arg(args, kwargs) for _, args, kwargs in self.timed_calls),
            [16, 64],
        )

    def test_g_flat_head_to_head_on_per_1x128(self):
        from aiter.fused_moe import moe_sorting

        fp8 = self.dtypes.fp8
        no_sort = self.AsmMoeMode.NO_SORT.value
        shape = self.make_shape(32, fp8, fp8, self.QuantType.per_1x128)
        timed = [moe_sorting, "_flat_seq", "_nf_seq"]

        def e2e(flat_us, sorted_us):
            times = {"_flat_seq": flat_us, "_nf_seq": sorted_us}
            return lambda func, args, kwargs: times.get(func.__name__, 5.0)

        with self.subTest("non-FLAT faster by more than 0.5 us: FLAT dropped"):
            self.assertWinner(
                self.flat_race(shape),
                two_stage(6.0, 0, kernel1="asm_sorted", kernel2=None, run_1stage=1),
                timed,
                timed_us=e2e(10.0, 8.0),
            )
        with self.subTest("within 0.5 us: FLAT kept"):
            self.assertWinner(
                self.flat_race(shape),
                two_stage(
                    3.0, 0, kernel1="asm_flat", kernel2=None, run_1stage=1, flat=no_sort
                ),
                timed,
                timed_us=e2e(10.0, 9.8),
            )
        with self.subTest("exactly 0.5 us faster: FLAT kept"):
            self.assertWinner(
                self.flat_race(shape),
                two_stage(
                    3.0, 0, kernel1="asm_flat", kernel2=None, run_1stage=1, flat=no_sort
                ),
                timed,
                timed_us=e2e(10.0, 9.5),
            )

    def test_flat_head_to_head_skips_a_two_stage_non_flat(self):
        from aiter.fused_moe import moe_sorting

        fp8 = self.dtypes.fp8
        no_sort = self.AsmMoeMode.NO_SORT.value
        shape = self.make_shape(32, fp8, fp8, self.QuantType.per_1x128)
        # FLAT 1 beats the pair's 1 + sort 5 + 1, but the best non-FLAT is
        # 2-stage, so the head-to-head does not run. If it did, _nf_seq at
        # 1 us would drop FLAT.
        results = [
            self.asm("asm_flat", 1.0, shape=shape, flat=no_sort),
            self.cand("stage1", "s1", 1.0, shape=shape),
            self.cand("stage2", "s2", 1.0, shape=shape),
        ]

        def e2e(func, args, kwargs):
            if func.__name__ == "_nf_seq":
                return 1.0
            if func.__name__ == "_flat_seq":
                return 100.0
            return 5.0

        self.assertWinner(
            results,
            two_stage(
                1.0, 0, kernel1="asm_flat", kernel2=None, run_1stage=1, flat=no_sort
            ),
            timed=[moe_sorting],
            timed_us=e2e,
        )

    def test_flat_head_to_head_failure_keeps_the_additive_winner(self):
        from aiter.fused_moe import moe_sorting

        fp8 = self.dtypes.fp8
        no_sort = self.AsmMoeMode.NO_SORT.value
        shape = self.make_shape(32, fp8, fp8, self.QuantType.per_1x128)

        def blow_up(func, args, kwargs):
            if getattr(func, "__name__", "") == "_flat_seq":
                raise RuntimeError("e2e failed")
            return 5.0

        # FLAT 3 beats sorted 1 + 5. The head-to-head raises; the except
        # keeps that additive winner instead of dropping FLAT.
        self.assertWinner(
            self.flat_race(shape),
            two_stage(
                3.0, 0, kernel1="asm_flat", kernel2=None, run_1stage=1, flat=no_sort
            ),
            timed=[moe_sorting, "_flat_seq"],
            timed_us=blow_up,
        )

    def test_two_shapes_get_one_winner_each(self):
        other = self.other_shape
        results = [
            self.cand("stage1", "a_s1", 1.0),
            self.cand("stage1", "b_s1", 3.0, shape=other),
            self.cand("stage2", "b_s2", 3.0, shape=other),
            self.cand("stage1", "a_s1_slow", 2.0),
            self.cand("stage2", "a_s2", 1.0),
            self.cand("stage1", "b_s1_slow", 4.0, shape=other),
        ]
        out = self.replay(results)
        self.assertEqual([int(t) for t in out["token"]], [32, 64])
        self.assertRow(out.iloc[0], two_stage(1.0, 1.0, "a_s1", "a_s2"))
        self.assertRow(out.iloc[1], two_stage(3.0, 3.0, "b_s1", "b_s2"))
        self.assertTimed([])

    def second_pass(self, results, later):
        """``results`` after FmoeTuner's second pass on routings 1 and 2.

        later(kernel, routing) is the time of a retimed kernel on that routing.
        """
        from aiter.utility.tune_result import TuneResult

        tasks = [(r[0], lambda **kwargs: None, ()) for r in results]

        def fake_mp(sent, *args, **kwargs):
            return [
                TuneResult(t[0], later(t[0][2], t[1].keywords["routing_seed"]), 0.0)
                for t in sent
            ]

        env = {k: v for k, v in os.environ.items() if k != "TUNE_MOE_ROUTING_SEED"}
        self.tuner._outside_retime = frozenset()
        self.tuner._nt1_first_pass = frozenset()
        with (
            mock.patch.object(self.fused_moe, "mp_tuner", fake_mp),
            mock.patch.dict(os.environ, env, clear=True),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return self.tuner._retime_on_routings(
                tasks, [TuneResult(*r) for r in results], self.args, 3
            )

    def close_and_far_configs(self):
        # bm32 and bm64 are close (100 and 101 us); bm128 is 9% behind.
        return [
            self.cand("stage1", "a", 50.0),
            self.cand("stage2", "b", 50.0),
            self.cand("stage1", "a64", 50.5, bm=64),
            self.cand("stage2", "b64", 50.5, bm=64),
            self.cand("stage1", "c", 54.5, bm=128),
            self.cand("stage2", "d", 54.5, bm=128),
        ]

    def test_a_config_outside_the_second_pass_cannot_win(self):
        # Routings 1 and 2 are 15% slower for every kernel, so the mean of
        # bm32 is 110 us; bm128 keeps its routing-0 109 us and must not win.
        results = self.close_and_far_configs()
        first = {r[0][2]: r[1] for r in results}
        merged = self.second_pass(results, lambda name, _: first[name] * 1.15)
        self.assertWinner(merged, two_stage(55.0, 55.0, kernel1="a", kernel2="b"))

    def test_the_second_pass_keeps_the_nt1_pair_of_a_non_ck_kernel(self):
        # The second pass drops both CK stage1 kernels (15 us, past 8% of
        # asm_a) and the nt=0 CK stage2; asm_a still pairs with the nt=1 one.
        results = [
            self.cand("stage1", "asm_a", 10.0),
            self.cand("stage1", "asm_b", 10.3),
            self.cand("stage1", CK1 + "_a", 15.0),
            self.cand("stage1", CK1 + "_a", 15.0, nt=1),
            self.cand("stage2", CK2 + "_a", 15.0),
            self.cand("stage2", CK2 + "_b", 9.0, nt=1),
        ]
        first = {r[0][2]: r[1] for r in results}
        merged = self.second_pass(results, lambda name, _: first[name])
        self.assertWinner(
            merged, two_stage(10.0, 9.0, kernel1="asm_a", kernel2=CK2 + "_b", nt=1)
        )

    def test_a_failed_nt1_retime_does_not_remove_a_valid_non_ck_pair(self):
        # The nt=1 CK kernel close to the non-CK ones is the stage's only
        # nt=1 kernel and fails on routing 1. The pairing plan made on
        # routing 0 (non-CK copy + the other stage's nt=1 CK, 19 us) stands;
        # the nt=0 pair (25 us) is outside.
        cases = {
            "stage1": (
                [
                    self.cand("stage1", "asm_a", 10.0),
                    self.cand("stage1", "asm_b", 10.3),
                    self.cand("stage1", CK1 + "_a", 15.0),
                    self.cand("stage1", CK1 + "_a", 10.2, nt=1),
                    self.cand("stage2", CK2 + "_a", 15.0),
                    self.cand("stage2", CK2 + "_b", 9.0, nt=1),
                ],
                CK1 + "_a",
                two_stage(10.0, 9.0, kernel1="asm_a", kernel2=CK2 + "_b", nt=1),
            ),
            "stage2": (
                [
                    self.cand("stage1", CK1 + "_a", 15.0),
                    self.cand("stage1", CK1 + "_b", 9.0, nt=1),
                    self.cand("stage2", "s2_a", 10.0),
                    self.cand("stage2", "s2_b", 10.3),
                    self.cand("stage2", CK2 + "_a", 15.0),
                    self.cand("stage2", CK2 + "_a", 10.2, nt=1),
                ],
                CK2 + "_a",
                two_stage(9.0, 10.0, kernel1=CK1 + "_b", kernel2="s2_a", nt=1),
            ),
        }
        for stage, (results, failing, expected) in cases.items():
            with self.subTest(failing_stage=stage):
                first = {r[0][2]: r[1] for r in results}
                merged = self.second_pass(
                    results,
                    lambda name, _, f=failing, t=first: -1 if name == f else t[name],
                )
                self.assertIn(-1, [r[1] for r in merged])
                self.assertWinner(merged, expected)

    def test_a_copy_of_a_candidate_that_fails_later_cannot_win(self):
        # asm_a is generated twice. The 100 us copy is retimed and fails on
        # routing 1; the 109 us copy is outside the 8% and must stay out,
        # though a retimed result has the same tag.
        results = [
            self.asm("asm_a", 100.0),
            self.asm("asm_b", 101.0),
            self.asm("asm_a", 109.0),
        ]
        merged = self.second_pass(
            results, lambda name, _: -1 if name == "asm_a" else 116.0
        )
        self.assertEqual([r[1] for r in merged], [-1, 111.0, 109.0])
        self.assertWinner(
            merged, two_stage(111.0, 0, kernel1="asm_b", kernel2=None, run_1stage=1)
        )

    def test_the_second_pass_keeps_each_block_m_that_pays_a_block_m_cost(self):
        # The bm64 kernel is twice as fast as the bm32 one (0.5 against 1),
        # but the step post_process adds costs 7 at bm64 and 2 at bm32, so
        # bm32 wins. The second pass must not drop bm32 on kernel times.
        # s1_bm64_b is close to s1_bm64, so there is a second pass.
        from aiter.fused_moe import moe_sorting
        from aiter.ops.quant import (
            fused_dynamic_mxfp4_quant_moe_sort,
            fused_dynamic_mxfp8_quant_moe_sort,
        )

        cost = {32: 2.0, 64: 7.0}
        per_1x32 = self.QuantType.per_1x32
        fp4, fp8 = self.dtypes.fp4x2, self.dtypes.fp8

        def pairs(shape):
            return [
                self.cand("stage1", "s1_bm32", 1.0, shape=shape),
                self.cand("stage1", "s1_bm64", 0.5, bm=64, shape=shape),
                self.cand("stage1", "s1_bm64_b", 0.52, bm=64, shape=shape),
                self.cand("stage2", "s2_bm32", 1.0, shape=shape),
                self.cand("stage2", "s2_bm64", 1.0, bm=64, shape=shape),
            ]

        def replay(results, expected, timed, block_m):
            first = {r[0][2]: r[1] for r in results}
            merged = self.second_pass(results, lambda name, _: first[name])
            self.assertWinner(
                merged,
                expected,
                timed=[timed] * 2,
                timed_us=lambda func, args, kwargs: cost[block_m(args, kwargs)],
            )

        with self.subTest("moe_sorting, with a FLAT candidate"):
            no_sort = self.AsmMoeMode.NO_SORT.value
            results = [
                self.asm("asm_sorted_bm32", 1.0),
                self.asm("asm_sorted_bm64", 0.5, bm=64),
                self.asm("asm_flat", 4.0, flat=no_sort),
            ]
            expected = two_stage(
                3.0, 0, kernel1="asm_sorted_bm32", kernel2=None, run_1stage=1
            )
            replay(results, expected, moe_sorting, lambda args, _: args[5])
        pair = two_stage(3.0, 1.0, kernel1="s1_bm32", kernel2="s2_bm32")
        with self.subTest("a4w4 quant + sort"):
            shape = self.make_shape(32, fp4, fp4, per_1x32)
            replay(
                pairs(shape),
                pair,
                fused_dynamic_mxfp4_quant_moe_sort,
                lambda _, kwargs: kwargs["block_size"],
            )
        with (
            self.subTest("gfx942 a8w4 x quant"),
            mock.patch.object(self.fused_moe, "_is_a8w4_g942", return_value=True),
            mock.patch("aiter.fused_moe.moe_sorting", return_value=(None,) * 5),
        ):
            shape = self.make_shape(32, fp8, fp4, per_1x32)
            replay(
                pairs(shape),
                pair,
                fused_dynamic_mxfp8_quant_moe_sort,
                lambda _, kwargs: kwargs["block_size"],
            )

    def test_the_second_pass_classes_get_the_same_steps_from_post_process(self):
        # retime ranks a class on raw kernel times, so every config of one
        # class must get the same time added by post_process. Each config wins
        # in turn (1 us per kernel against 50) and its added time is read back.
        from aiter.tuning.moe import retime

        costs = {
            "moe_sorting": 0.1,
            "fused_dynamic_mxfp4_quant_moe_sort": 0.2,
            "fused_dynamic_mxfp8_quant_moe_sort": 0.3,
            "_act_to_fp8": 0.4,
            "per_group_quant_hip": 0.5,
        }

        def cost(func, args, kwargs):
            name = getattr(func, "__wrapped__", func).__name__
            block_m = kwargs.get("block_size", args[5] if len(args) > 5 else 0)
            return costs[name] + block_m / 1000

        def one(name, bm, flat=0, stage="asm_1stage"):
            return ((stage, f"{name}_bm{bm}", bm, 0, flat),)

        def two(name, bm, v2=0):
            return (
                ("stage1", f"{name}_bm{bm}", bm, v2, 0),
                ("stage2", f"s2_v{v2}_bm{bm}", bm, v2, 0),
            )

        def tag(shape, stage, name, bm, v2, flat):
            """The tag of asm() or cand()."""
            if stage in retime.ONE_STAGE:
                return (shape, stage, name, bm, flat)
            return (shape, stage, name, bm, 0, v2, 0)

        no_sort = self.AsmMoeMode.NO_SORT.value
        post_reduce = self.AsmMoeMode.POST_REDUCE.value
        per_1x32, per_1x128 = self.QuantType.per_1x32, self.QuantType.per_1x128
        fp4, fp8 = self.dtypes.fp4x2, self.dtypes.fp8
        both = (32, 64)
        cases = {
            "host sort, with a FLAT candidate": (
                self.shape,
                False,
                [one("asm", bm) for bm in both]
                + [one("asm_flat", bm, no_sort) for bm in both]
                + [two("s1", bm) for bm in both],
            ),
            "a4w4 quant + sort": (
                self.make_shape(32, fp4, fp4, per_1x32),
                False,
                [two(name, bm) for name in ("s1", "s1_fp4") for bm in both]
                + [two("s1v2", bm, v2=1) for bm in both]
                + [one("asm_post_reduce", 32, post_reduce)],
            ),
            "fp8 activation cast": (
                self.make_shape(32, fp8, fp4, per_1x32),
                False,
                [two(name, bm) for name in ("s1", "s1_fp8") for bm in both]
                + [two("s1v2", bm, v2=1) for bm in both],
            ),
            "gfx942 a8w4 x quant": (
                self.make_shape(32, fp8, fp4, per_1x32),
                True,
                [two(name, bm) for name in ("s1", "s1_qi") for bm in both],
            ),
            "per_1x128 quant": (
                self.make_shape(32, fp8, fp8, per_1x128),
                False,
                [one("asm_xbf16", 32, stage="asm_1stage_xbf16")]
                + [one("asm", bm) for bm in both]
                + [two("s1", bm) for bm in both],
            ),
        }
        for case, (shape, g942, configs) in cases.items():
            with (
                self.subTest(case),
                mock.patch.object(self.fused_moe, "_is_a8w4_g942", return_value=g942),
                (
                    mock.patch("aiter.fused_moe.moe_sorting", return_value=(None,) * 5)
                    if g942
                    else contextlib.nullcontext()
                ),
            ):
                kernels = list(dict.fromkeys(k for config in configs for k in config))
                tags = {k: tag(shape, *k) for k in kernels}
                has_flat = any(k[4] == no_sort for k in kernels)
                by_block_m = self.fused_moe._quant_by_block_m(shape)
                added = defaultdict(set)
                for config in configs:
                    results = [
                        (tags[k], 1.0 if k in config else 50.0, 0.0) for k in kernels
                    ]
                    out = self.replay(results, timed_us=cost)
                    self.assertEqual(out.iloc[0]["kernelName1"], config[0][1])
                    cls = retime.config_class(tags[config[0]], has_flat, by_block_m)
                    added[cls].add(round(out.iloc[0]["us"] - len(config), 6))
                for cls, steps in added.items():
                    self.assertEqual(len(steps), 1, (cls, steps))
                self.assertGreater(len({s for v in added.values() for s in v}), 1)

    def test_close_configs_failing_on_another_routing_leave_no_winner(self):
        merged = self.second_pass(self.close_and_far_configs(), lambda *_: -1)
        out = self.replay(merged)
        self.assertEqual(len(out), 0)
        self.assertEqual(len(self.tuner.failed), 1)

    def test_h_no_valid_candidate_records_a_failure(self):
        results = [
            self.cand("stage1", "s1", 1.0, err=0.5),
            self.cand("stage2", "s2", -1),
        ]
        out = self.replay(results)
        self.assertTimed([])
        self.assertEqual(len(out), 0)
        self.assertEqual(len(self.tuner.failed), 1)
        failed = self.tuner.failed.iloc[0]
        self.assertEqual(int(failed["token"]), 32)
        self.assertEqual(failed["us"], self.tuner.INVALID_TIME)
        self.assertTrue(failed["kernelName1"] is None or _is_nan(failed["kernelName1"]))


def _block_m_arg(args, kwargs):
    """block_m from moe_sorting, positional today and keyword if the call changes."""
    if "block_size" in kwargs:
        return kwargs["block_size"]
    return args[5]


def _is_nan(value):
    return isinstance(value, float) and math.isnan(value)


if __name__ == "__main__":
    unittest.main()
