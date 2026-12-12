# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Where --swiglu_limit reaches the CK two-stage candidates.

tuner.gen_2stages_task reads the tuner's limit. On an FP8 per_1x128, per_Token
or per_Tensor shape every CK stage-1 task passes swiglu_limit to the kernel and
to the torch reference, and both stages compare with limit_cosine_diff_compare.
Without a limit, or on a shape that is not FP8, no task carries it. On FP8
per_1x128 without a limit, stage 1 also gets the split-K tasks, which take no
clamp, and compares with cosine_diff_compare. Tasks are only built: nothing runs
on the GPU.
"""

import importlib.util
import os
import sys
import tempfile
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
RESULTS = [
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
BLOCK_MS = [16, 32, 64, 128]
# Task layout: (tag, gen, gen_args, func, func_args, func_kwargs,
#               ref, ref_args, ref_kwargs, ref_out, rtol, atol, compare)
TAG, FUNC_KWARGS, REF_KWARGS, COMPARE = 0, 5, 8, 12


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestFmoeCkSwigluLimit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from aiter import ActivationType, QuantType, dtypes
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        cls.FmoeTuner = gemm_moe_tune.FmoeTuner
        cls.ActivationType = ActivationType
        cls.QuantType = QuantType
        cls.dtypes = dtypes

    def tuner(self, *extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = os.path.join(tmp.name, "tuned.csv")
        tuner = self.FmoeTuner("fmoeTuner", KEYS, list(RESULTS), "fmoe tuner")
        with mock.patch.object(sys, "argv", ["gemm_moe_tune.py", "-o", out, *extra]):
            tuner.parse_args()
        return tuner

    def info(self, q_type, q_dtype=None):
        d = self.dtypes
        q_dtype = d.fp8 if q_dtype is None else q_dtype
        return (
            "gfx950",
            256,
            16,
            4096,
            384,
            128,
            8,
            self.ActivationType.Silu,
            d.bf16,
            q_dtype,
            q_dtype,
            q_type,
            1,
            0,
        )

    def stages(self, tuner, q_type, q_dtype=None):
        tasks = tuner.gen_2stages_task(self.info(q_type, q_dtype), BLOCK_MS)
        s1 = [t for t in tasks if t[TAG][1] == "stage1"]
        s2 = [t for t in tasks if t[TAG][1] == "stage2"]
        self.assertTrue(s1 and s2, "expected CK tasks for both stages")
        return s1, s2

    def compare_name(self, task):
        fn = task[COMPARE]
        return None if fn is None else fn.__name__

    def test_limit_reaches_stage1_kwargs_and_both_compares(self):
        tuner = self.tuner("--swiglu_limit", "7")
        q = self.QuantType
        for q_type in (q.per_1x128, q.per_Token, q.per_Tensor):
            with self.subTest(q_type=q_type):
                s1, s2 = self.stages(tuner, q_type)
                for t in s1:
                    self.assertEqual(t[FUNC_KWARGS].get("swiglu_limit"), 7.0, t[TAG])
                    self.assertEqual(t[REF_KWARGS], {"swiglu_limit": 7.0}, t[TAG])
                    self.assertEqual(self.compare_name(t), "limit_cosine_diff_compare")
                for t in s2:
                    self.assertNotIn("swiglu_limit", t[FUNC_KWARGS], t[TAG])
                    self.assertEqual(t[REF_KWARGS], {}, t[TAG])
                    self.assertEqual(self.compare_name(t), "limit_cosine_diff_compare")

    def test_without_a_limit_split_k_joins_and_no_task_carries_a_limit(self):
        limited = self.stages(
            self.tuner("--swiglu_limit", "7"), self.QuantType.per_1x128
        )
        plain = self.stages(self.tuner(), self.QuantType.per_1x128)
        self.assertEqual({t[FUNC_KWARGS]["splitk"] for t in limited[0]}, {0})
        split_k = [t for t in plain[0] if t[FUNC_KWARGS]["splitk"]]
        # model_dim 4096: 4096 // splitk must be a multiple of 128.
        self.assertEqual({t[FUNC_KWARGS]["splitk"] for t in split_k}, {2, 4, 8})
        self.assertEqual(
            [t[TAG] for t in plain[0] if not t[FUNC_KWARGS]["splitk"]]
            + [t[TAG] for t in plain[1]],
            [t[TAG] for s in limited for t in s],
        )
        for t in plain[0] + plain[1]:
            self.assertNotIn("swiglu_limit", t[FUNC_KWARGS], t[TAG])
            self.assertEqual(t[REF_KWARGS], {}, t[TAG])
        for t in plain[0]:
            self.assertEqual(self.compare_name(t), "cosine_diff_compare", t[TAG])
        for t in plain[1]:
            self.assertIsNone(t[COMPARE], t[TAG])

    def test_limit_is_ignored_without_fp8(self):
        s1, s2 = self.stages(
            self.tuner("--swiglu_limit", "7"),
            self.QuantType.per_Tensor,
            self.dtypes.i8,
        )
        for t in s1 + s2:
            self.assertNotIn("swiglu_limit", t[FUNC_KWARGS], t[TAG])
            self.assertEqual(t[REF_KWARGS], {}, t[TAG])
            self.assertIsNone(t[COMPARE], t[TAG])


if __name__ == "__main__":
    unittest.main(verbosity=2)
