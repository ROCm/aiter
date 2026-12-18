# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for FhmoeTuner (aiter/tuning/moe/fhmoe.py).

Level 1: no GPU. The GPU identity the tuner reads (gfx, cu_num) is mocked, and
the kernel search is never dispatched.
"""

import contextlib
import csv
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import torch

# CI executes this file directly; imports and fixtures must use this checkout.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

CONFIGS_DIR = REPO_ROOT / "aiter" / "configs"
UNTUNED_CSV = CONFIGS_DIR / "untuned_fhmoe.csv"
TUNED_CSV = CONFIGS_DIR / "tuned_fhmoe.csv"

# Mirrors key / resultList in main() of aiter/tuning/moe/fhmoe.py;
# test_columns_match_shipped_tuned_header fails if the column set drifts from the CSV.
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
    "shared_expert_id",
    "hidden_pad",
    "intermediate_pad",
    "gate_mode",
]
RESULT_LIST = ["block_m", "ksplit", "kernelName1", "kernelName2"]
LDS_BYTES = 160 * 1024


def _tune_module():
    from aiter.tuning.moe import fhmoe

    return fhmoe


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _tuner():
    return _tune_module().FhmoeTuner("testFhmoe", KEYS, RESULT_LIST, "test parser")


def _catalogue():
    return pd.read_csv(UNTUNED_CSV)


def _shape(token=1):
    row = _catalogue().iloc[0].copy()
    row["token"] = token
    return _tune_module().FhmoeTuner._parse_fhmoe_row(row)


def _hy4_catalogue():
    tuned = pd.read_csv(TUNED_CSV)
    hy4 = (
        (tuned["q_dtype_w"] == "torch.float8_e4m3fn")
        & (tuned["model_dim"] == 6144)
        & (tuned["inter_dim"] == 256)
    )
    return tuned[hy4].reset_index(drop=True)


def _hy4_shape(token=1):
    row = _hy4_catalogue().iloc[0].copy()
    row["token"] = token
    return _tune_module().FhmoeTuner._parse_fhmoe_row(row)


def _tune_args(**overrides):
    args = {
        "warmup": 1,
        "iters": 1,
        "profile_file": "",
        "errRatio": 0.05,
        "swiglu_limit": None,
    }
    args.update(overrides)
    return SimpleNamespace(**args)


class TestFhmoeCatalogueSchema(unittest.TestCase):
    def test_columns_match_shipped_tuned_header(self):
        with open(TUNED_CSV, newline="") as handle:
            header = next(csv.reader(handle))
        self.assertEqual(sorted(KEYS + RESULT_LIST), sorted(header))

    def test_parse_row_covers_every_key(self):
        self.assertTrue(set(KEYS) <= set(_shape()))


class TestFhmoeLookupToken(unittest.TestCase):
    def test_power_of_two_tokens_are_identity(self):
        lookup = _tune_module().FhmoeTuner._lookup_token
        for token in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            with self.subTest(token=token):
                self.assertEqual(lookup(token), token)

    def test_other_tokens_round_up_to_their_bucket(self):
        lookup = _tune_module().FhmoeTuner._lookup_token
        self.assertEqual(lookup(3), 4)
        self.assertEqual(lookup(3072), 4096)


class TestFhmoeTuneTasks(unittest.TestCase):
    def test_non_bucket_token_is_rejected_before_any_task(self):
        tuner = _tuner()
        df = _catalogue().iloc[:1].copy()
        df["token"] = 3
        with (
            mock.patch.object(
                _tune_module().FhmoeTuner,
                "_kernel_pairs",
                side_effect=AssertionError("pairs built for a non-bucket token"),
            ),
            self.assertRaisesRegex(ValueError, "not a serving bucket"),
        ):
            tuner._fhmoe_tune_tasks(df, _tune_args())

    def test_mxfp4_row_off_the_dsv4_contract_is_rejected(self):
        df = _catalogue().iloc[:1].copy()
        df["inter_dim"] = 256
        with (
            mock.patch.object(
                _tune_module().FhmoeTuner,
                "_kernel_pairs",
                side_effect=AssertionError("pairs built for an unserved row"),
            ),
            self.assertRaisesRegex(ValueError, "DSv4 I384 contract"),
        ):
            _tuner()._fhmoe_tune_tasks(df, _tune_args())

    def test_catalogue_tokens_become_one_task_per_pair(self):
        tuner = _tuner()
        pairs = [(16, "k1a", "k2a"), (32, "k1b", "k2b")]
        df = _catalogue()
        with (
            mock.patch.object(
                _tune_module().FhmoeTuner, "_kernel_pairs", return_value=pairs
            ),
            _quiet(),
        ):
            tasks, in_datas = tuner._fhmoe_tune_tasks(df, _tune_args())
        self.assertEqual(len(tasks), len(df) * len(pairs))
        self.assertEqual(in_datas, [(len(pairs), ())] * len(df))
        self.assertEqual({task[0][0][2] for task in tasks}, set(df["token"]))

    def _tasks(self, df, **args):
        with (
            mock.patch.object(
                _tune_module().FhmoeTuner,
                "_kernel_pairs",
                return_value=[(32, "k1", "k2")],
            ),
            _quiet(),
        ):
            return _tuner()._fhmoe_tune_tasks(df, _tune_args(**args))[0]

    def test_token_past_the_reduce_buffer_limit_is_rejected(self):
        df = _catalogue().iloc[:1].copy()
        df["token"] = 131072
        with (
            mock.patch.object(
                _tune_module().FhmoeTuner,
                "_kernel_pairs",
                side_effect=AssertionError("pairs built past the buffer limit"),
            ),
            self.assertRaisesRegex(ValueError, "32-bit addressing"),
        ):
            _tuner()._fhmoe_tune_tasks(df, _tune_args())

    def test_largest_hy4_bucket_fits_the_reduce_buffer(self):
        df = _hy4_catalogue()
        self.assertEqual(len(self._tasks(df[df["token"] == 32768])), 1)

    def test_tasks_carry_the_normalized_swiglu_limit(self):
        for limit, expected in ((None, None), (0.0, None), (10.0, 10.0)):
            with self.subTest(limit=limit):
                (task,) = self._tasks(_catalogue().iloc[:1], swiglu_limit=limit)
                self.assertEqual(task[2][0]["swiglu_limit"], expected)

    def test_every_task_judges_against_the_closest_reference(self):
        mod = _tune_module()
        pairs = [(16, "k1a_fp8", "k2a"), (16, "k1a", "k2a")]
        with (
            mock.patch.object(mod.FhmoeTuner, "_kernel_pairs", return_value=pairs),
            _quiet(),
        ):
            tasks, _ = _tuner()._fhmoe_tune_tasks(_catalogue().iloc[:1], _tune_args())
        for task in tasks:
            self.assertIs(task[6], mod.FhmoeTuner.run_torch_fhmoe_refs)
            self.assertIs(task[-1], mod.closest_reference_cosine_diff_compare)


class TestFhmoeReferences(unittest.TestCase):
    def _refs(self, q_dtype_a):
        mod = _tune_module()
        shape = dict(_shape(), q_dtype_a=q_dtype_a)
        calls = []

        def fake_ref(*args, quantize_fp32=False):
            calls.append(quantize_fp32)
            return torch.full((2, 3), float(quantize_fp32))

        with mock.patch.object(mod.FhmoeTuner, "run_torch_fhmoe", fake_ref):
            refs = mod.FhmoeTuner.run_torch_fhmoe_refs("hidden", shape)
        return refs, calls

    def test_mxfp8_activations_stack_both_quantization_points(self):
        refs, calls = self._refs(_tune_module().dtypes.fp8)
        self.assertEqual(calls, [False, True])
        self.assertEqual(tuple(refs.shape), (2, 2, 3))

    def test_fp4_activations_keep_one_reference(self):
        refs, calls = self._refs(_tune_module().dtypes.fp4x2)
        self.assertEqual(calls, [False])
        self.assertEqual(tuple(refs.shape), (1, 2, 3))

    def test_only_an_unquantized_reference_warns(self):
        mod = _tune_module()
        for q_dtype_a, warns in (
            (mod.dtypes.fp8, False),
            (mod.dtypes.fp4x2, True),
        ):
            with (
                self.subTest(q_dtype_a=q_dtype_a),
                mock.patch.object(mod.aiter.logger, "warning") as warning,
            ):
                shape = dict(_shape(), q_dtype_a=q_dtype_a)
                mod.FhmoeTuner._warn_unquantized_reference(shape, "row")
                self.assertEqual(warning.called, warns)

    def test_compare_takes_the_closest_reference(self):
        compare = _tune_module().closest_reference_cosine_diff_compare
        res = torch.randn(4, 32)
        refs = torch.stack([-res, res])
        self.assertEqual(compare(refs, res, printLog=False), 0.0)
        self.assertEqual(compare(refs[:1], res, printLog=False), 2.0)


class TestFhmoeTuneRows(unittest.TestCase):
    def test_mxfp4_and_mxfp8_weight_rows_are_both_tuned(self):
        catalogue = _catalogue()
        df = pd.concat(
            [catalogue.iloc[:1], _hy4_catalogue()[catalogue.columns].iloc[:1]],
            ignore_index=True,
        )
        with mock.patch.object(
            _tune_module().FhmoeTuner, "_fhmoe_tune_tasks", return_value=([], [])
        ) as tune_tasks:
            self.assertEqual(_tuner().tune(df, None, _tune_args()), [])
        pd.testing.assert_frame_equal(tune_tasks.call_args.args[0], df)


class TestFhmoeKernelPairs(unittest.TestCase):
    def _pairs(self, shape):
        with mock.patch.dict(os.environ):
            os.environ.pop("TUNE_MOE_KERNEL_REGEX", None)
            return _tune_module().FhmoeTuner._kernel_pairs(shape)

    def test_pairs_respect_the_stage_cuts(self):
        mod = _tune_module()
        shape = _shape()
        pairs = self._pairs(shape)
        self.assertTrue(pairs)
        self.assertEqual(len(pairs), len(set(pairs)), "duplicate pairs")
        s1_all = mod.get_flydsl_stage1_kernels("fp8", "fp4", "bf16")
        s2_all = mod.get_flydsl_stage2_kernels("fp8", "fp4", "bf16")
        for block_m, kn1, kn2 in pairs:
            self.assertIn(block_m, mod.FhmoeTuner.BLOCK_MS)
            base1 = kn1 if kn1 in s1_all else kn1[: -len("_fp8")]
            self.assertIn(base1, s1_all, kn1)
            self.assertEqual(s1_all[base1]["tile_m"], block_m)
            self.assertEqual(shape["inter_dim"] % s1_all[base1]["tile_n"], 0, kn1)
            self.assertEqual(shape["model_dim"] % s1_all[base1].get("k_batch", 1), 0)
            self.assertIn(kn2, s2_all)
            p2 = s2_all[kn2]
            self.assertEqual(p2["tile_m"], block_m)
            self.assertEqual(shape["inter_dim"] % p2["tile_k"], 0, kn2)
            lds = block_m * (p2["tile_k"] * 2 + p2["tile_n"] * 4)
            self.assertLessEqual(lds, LDS_BYTES, kn2)

    def test_kernel_regex_env_filters_the_pairs(self):
        shape = _shape()
        pairs = self._pairs(shape)
        _, kn1, kn2 = pairs[0]
        pattern = f"{re.escape(kn1)} {re.escape(kn2)}$"
        with mock.patch.dict(os.environ, {"TUNE_MOE_KERNEL_REGEX": pattern}):
            filtered = _tune_module().FhmoeTuner._kernel_pairs(shape)
        self.assertIn(pairs[0], filtered)
        self.assertLess(len(filtered), len(pairs))
        for _, f1, f2 in filtered:
            self.assertRegex(f"{f1} {f2}", pattern)

    def _catalog_args(self, shape):
        mod = _tune_module()
        with (
            mock.patch.object(mod, "get_flydsl_stage1_kernels", return_value={}) as s1,
            mock.patch.object(mod, "get_flydsl_stage2_kernels", return_value={}) as s2,
        ):
            mod.FhmoeTuner._kernel_pairs(shape)
        return s1.call_args.args, s2.call_args.args

    def test_pairs_follow_row_dtypes_not_gate_mode(self):
        dtypes = _tune_module().dtypes
        shape = dict(_shape())
        self.assertEqual(self._catalog_args(shape), (("fp8", "fp4", "bf16"),) * 2)
        fp4_a = dict(shape, q_dtype_a=dtypes.fp4x2)
        self.assertEqual(self._catalog_args(fp4_a), (("fp4", "fp4", "bf16"),) * 2)
        fp8_w = dict(shape, q_dtype_w=dtypes.fp8)
        self.assertEqual(self._catalog_args(fp8_w), (("fp8", "fp8", "bf16"),) * 2)


class TestFhmoeMxfp8KernelPairs(unittest.TestCase):
    """MXFP8 routed rows keep the search of op_tests/tuners/tune_fhmoe.py."""

    def _pairs(self, shape):
        with mock.patch.dict(os.environ):
            os.environ.pop("TUNE_MOE_KERNEL_REGEX", None)
            return _tune_module().FhmoeTuner._kernel_pairs(shape)

    def test_pairs_follow_the_hy4_cuts(self):
        mod = _tune_module()
        shape = _hy4_shape()
        pairs = self._pairs(shape)
        self.assertTrue(pairs)
        self.assertEqual(len(pairs), len(set(pairs)), "duplicate pairs")
        s1_all = mod.get_flydsl_stage1_kernels("fp8", "fp8", "bf16")
        s2_all = mod.get_flydsl_stage2_kernels("fp8", "fp8", "bf16")
        for block_m, kn1, kn2 in pairs:
            self.assertTrue(kn1.endswith("_fp8"), kn1)
            p1 = s1_all[kn1[: -len("_fp8")]]
            self.assertEqual(p1["tile_m"], block_m, kn1)
            self.assertEqual(p1["tile_k"], 256, kn1)
            self.assertEqual(shape["inter_dim"] % p1["tile_n"], 0, kn1)
            self.assertEqual(p1.get("k_batch", 1), 1, kn1)
            self.assertEqual(p1["gate_mode"], "interleave", kn1)
            base2 = kn2.removesuffix(f"_sbm{block_m}")
            p2 = s2_all[base2]
            self.assertEqual(block_m % p2["tile_m"], 0, kn2)
            self.assertEqual(base2 != kn2, p2["tile_m"] < block_m, kn2)
            self.assertEqual(shape["inter_dim"] % p2["tile_k"], 0, kn2)
            self.assertEqual(p2["tile_n"], 128, kn2)
            self.assertFalse(p2.get("persist", False), kn2)
            self.assertEqual(p2.get("b_nt", 0), 0, kn2)

    def test_pairs_cover_every_shipped_hy4_row(self):
        hy4 = _hy4_catalogue()
        self.assertEqual(len(hy4), 16)
        pairs = set(self._pairs(_hy4_shape()))
        for _, row in hy4.iterrows():
            with self.subTest(token=row["token"]):
                self.assertIn(
                    (int(row["block_m"]), row["kernelName1"], row["kernelName2"]),
                    pairs,
                )


class TestFhmoeSwigluLimit(unittest.TestCase):
    """The limit reaches the launch and the reference; aiter.fhmoe leaves the
    shared expert unclamped only on MXFP8 routed rows."""

    def _shape(self, q_dtype_w):
        return dict(_shape(), q_dtype_w=q_dtype_w, swiglu_limit=10.0)

    def test_clamp_shared_follows_the_routed_weight_dtype(self):
        mod = _tune_module()
        self.assertTrue(mod.FhmoeTuner._clamp_shared(self._shape(mod.dtypes.fp4x2)))
        self.assertFalse(mod.FhmoeTuner._clamp_shared(self._shape(mod.dtypes.fp8)))

    def test_launch_gets_the_limit_and_the_shared_clamp(self):
        mod = _tune_module()
        data = {key: torch.zeros(1) for key in mod.FhmoeTuner._FHMOE_MP_DATA_KEYS}
        data["shared_expert_id"] = 384
        for q_dtype_w, clamp_shared in (
            (mod.dtypes.fp4x2, True),
            (mod.dtypes.fp8, False),
        ):
            with (
                self.subTest(q_dtype_w=q_dtype_w),
                mock.patch.object(mod, "_fused_moe_impl") as launch,
            ):
                mod.FhmoeTuner._run_fhmoe(self._shape(q_dtype_w), data, 32, "test.csv")
                kwargs = launch.call_args.kwargs
                self.assertEqual(kwargs["swiglu_limit"], 10.0)
                stage1 = kwargs["_stage1_extra_args"]
                self.assertEqual(stage1["swiglu_limit"], 10.0)
                self.assertEqual(stage1["clamp_shared"], clamp_shared)

    def test_reference_clamps_the_shared_expert_like_the_launch(self):
        mod = _tune_module()
        topk_ids = torch.zeros((2, 7), dtype=torch.int32)
        topk_weights = torch.ones((2, 7))
        for q_dtype_w, shared_limit in (
            (mod.dtypes.fp4x2, 10.0),
            (mod.dtypes.fp8, None),
        ):
            shape = dict(self._shape(q_dtype_w), q_dtype_a=mod.dtypes.fp4x2)
            with (
                self.subTest(q_dtype_w=q_dtype_w),
                mock.patch.object(
                    mod, "run_torch_moe_stage1", return_value=torch.zeros(1)
                ) as stage1,
                mock.patch.object(
                    mod, "run_torch_moe_stage2", return_value=torch.zeros(1)
                ),
            ):
                mod.FhmoeTuner.run_torch_fhmoe(
                    *[None] * 9, topk_weights, topk_ids, shape
                )
                limits = [call.kwargs["swiglu_limit"] for call in stage1.call_args_list]
                self.assertEqual(limits, [10.0, shared_limit])


class TestFhmoePadDummyExpert(unittest.TestCase):
    def test_2d_tensor_gets_one_zero_expert_block(self):
        pad = _tune_module().FhmoeTuner._pad_dummy_expert
        out = pad(torch.ones((6, 4), dtype=torch.uint8, device="cpu"), n_experts=3)
        self.assertEqual(tuple(out.shape), (8, 4))
        self.assertTrue(bool(out[:6].all()))
        self.assertFalse(bool(out[6:].any()))

    def test_3d_tensor_gets_one_zero_expert(self):
        pad = _tune_module().FhmoeTuner._pad_dummy_expert
        out = pad(torch.ones((3, 2, 2), device="cpu"))
        self.assertEqual(tuple(out.shape), (4, 2, 2))
        self.assertTrue(bool(out[:3].all()))
        self.assertFalse(bool(out[3].any()))


class TestFhmoePostProcess(unittest.TestCase):
    def setUp(self):
        self.tuner = _tuner()
        self.args = _tune_args()

    def _info(self, token):
        shape = _shape(token)
        return tuple(shape[k] for k in KEYS)

    def _result(self, token, names, block_m, us, err=0.01):
        return ((self._info(token), names[0], names[1], block_m), us, err)

    def test_fastest_valid_candidate_wins_per_shape(self):
        t = self.tuner
        results = [
            self._result(1, ("k1a", "k2a"), 16, 12.0),
            self._result(1, ("k1b", "k2b"), 32, 9.0),
            self._result(1, ("k1c", "k2c"), 64, 5.0, err=0.5),
            self._result(1, ("k1d", "k2d"), 128, t.INVALID_TIME, err=1.0),
            self._result(1, ("k1e", "k2e"), 16, t.INF_TIME, err=1.0),
            self._result(2, ("k1f", "k2f"), 16, 7.0),
        ]
        with _quiet():
            df = t.post_process(results, self.args)
        self.assertEqual(list(df.columns), t.columns + ["us"])
        by_token = {int(row["token"]): row for _, row in df.iterrows()}
        self.assertEqual(set(by_token), {1, 2})
        self.assertEqual(by_token[1]["kernelName1"], "k1b")
        self.assertEqual(by_token[1]["kernelName2"], "k2b")
        self.assertEqual(by_token[1]["block_m"], 32)
        self.assertEqual(by_token[1]["us"], 9.0)
        self.assertEqual(by_token[2]["kernelName1"], "k1f")
        self.assertEqual(by_token[1]["act_type"], "ActivationType.Silu")

    def test_shape_with_only_invalid_candidates_yields_no_row(self):
        t = self.tuner
        results = [
            self._result(1, ("k1a", "k2a"), 16, t.INVALID_TIME, err=1.0),
            self._result(1, ("k1b", "k2b"), 32, t.INF_TIME, err=1.0),
            self._result(1, ("k1c", "k2c"), 64, 5.0, err=0.5),
        ]
        with _quiet():
            df = t.post_process(results, self.args)
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), t.columns + ["us"])


class TestFhmoeResultToCsv(unittest.TestCase):
    def _best(self, tuner, kn1, kn2, us):
        info = tuple(_shape(1)[k] for k in KEYS)
        with _quiet():
            return tuner.post_process([((info, kn1, kn2, 32), us, 0.01)], _tune_args())

    def test_rewriting_the_same_shape_keeps_one_row(self):
        tuner = _tuner()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tuned_fhmoe.csv")
            with _quiet():
                tuner.result_to_csv(self._best(tuner, "k1a", "k2a", 9.0), path)
                tuner.result_to_csv(self._best(tuner, "k1a", "k2a", 9.0), path)
                tuner.result_to_csv(self._best(tuner, "k1b", "k2b", 8.0), path)
            rows = pd.read_csv(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.loc[0, "kernelName1"], "k1b")
        self.assertEqual(rows.loc[0, "kernelName2"], "k2b")
        self.assertEqual(list(rows.columns), KEYS + RESULT_LIST)

    def test_rewrite_keeps_a_different_weight_dtype_row(self):
        tuner = _tuner()
        mod = _tune_module()
        hy4 = {key: mod.FhmoeTuner._csv_cell(_shape(1)[key]) for key in KEYS}
        hy4["q_dtype_w"] = "torch.float8_e4m3fn"
        hy4.update(
            {
                "block_m": 32,
                "ksplit": 0,
                "kernelName1": "hy4_s1",
                "kernelName2": "hy4_s2",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tuned_fhmoe.csv")
            pd.DataFrame([hy4]).to_csv(path, index=False)
            with _quiet():
                tuner.result_to_csv(self._best(tuner, "k1b", "k2b", 8.0), path)
            rows = pd.read_csv(path)
        self.assertEqual(len(rows), 2)
        weights = set(rows["q_dtype_w"].astype(str))
        self.assertEqual(weights, {"torch.float8_e4m3fn", "torch.float4_e2m1fn_x2"})

    def test_failed_rewrite_keeps_the_old_file(self):
        def write_half_then_fail(df, path_or_buf, *args, **kwargs):
            if hasattr(path_or_buf, "write"):
                path_or_buf.write("gfx,")
            else:
                with open(path_or_buf, "w") as handle:
                    handle.write("gfx,")
            raise OSError("disk full")

        tuner = _tuner()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tuned_fhmoe.csv")
            with _quiet():
                tuner.result_to_csv(self._best(tuner, "k1a", "k2a", 9.0), path)
                best = self._best(tuner, "k1b", "k2b", 8.0)
            with open(path) as handle:
                before = handle.read()
            with (
                _quiet(),
                mock.patch.object(pd.DataFrame, "to_csv", write_half_then_fail),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                tuner.result_to_csv(best, path)
            with open(path) as handle:
                self.assertEqual(handle.read(), before)


class TestFhmoeRunFhmoe(unittest.TestCase):
    def test_candidate_csv_is_reused_then_removed_even_on_failure(self):
        from aiter.fused_moe import cfg_2stages_by_file
        from aiter.utility.mp_tuner import work_group

        mod = _tune_module()
        cls = mod.FhmoeTuner
        pairs = [(32, "k1", "k2a"), (32, "k1", "k2b")]
        data = {
            key: SimpleNamespace()
            for key in cls._FHMOE_MP_DATA_KEYS + cls._FHMOE_REF_DATA_KEYS
        }
        paths = []

        def launch(**kwargs):
            path = kwargs["_metadata_config_file"]
            paths.append(path)
            cfg_2stages_by_file[path] = {}
            with open(path) as handle:
                return next(csv.DictReader(handle))["kernelName2"]

        def measure(func, *args, num_warmup, num_iters, **kwargs):
            for _ in range(num_warmup + num_iters):
                name = func(*args, **kwargs)
            if name == "k2a":
                raise RuntimeError("measurement failed")
            return name, 1.0

        with (
            mock.patch.object(cls, "_kernel_pairs", return_value=pairs),
            mock.patch.object(cls, "run_torch_fhmoe_refs", return_value=None),
            mock.patch.object(mod, "_fused_moe_impl", side_effect=launch),
            mock.patch("aiter.test_common.run_perftest", side_effect=measure),
            mock.patch.object(torch.cuda, "set_device"),
            mock.patch.object(torch.cuda, "synchronize"),
            mock.patch.object(torch.cuda, "empty_cache"),
            _quiet(),
        ):
            tasks, _ = _tuner()._fhmoe_tune_tasks(_catalogue().iloc[:1], _tune_args())
            results = work_group({os.getpid(): 0}, True, 0.05, (2, data), tasks)
        self.assertEqual([r[1] for r in results], [-1, 1.0])
        self.assertEqual(len(paths), 4)
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(paths[2], paths[3])
        self.assertNotEqual(paths[0], paths[2])
        for path in paths:
            self.assertFalse(os.path.exists(path))
            self.assertNotIn(path, cfg_2stages_by_file)

    def test_temp_candidate_csv_is_removed_when_the_write_fails(self):
        cls = _tune_module().FhmoeTuner
        with (
            mock.patch.object(
                cls, "_write_candidate_csv", side_effect=RuntimeError("disk full")
            ) as write,
            self.assertRaisesRegex(RuntimeError, "disk full"),
            cls._candidate_csv(_shape(), 32, "k1", "k2"),
        ):
            self.fail("measurement started after a failed write")
        self.assertFalse(os.path.exists(write.call_args.args[0]))


class TestFhmoeUntunedTargetGuard(unittest.TestCase):
    """The catalogue may pin gfx/cu_num; the live GPU decides what is tuned."""

    def setUp(self):
        mod = _tune_module()
        self.mod = mod
        patches = [
            mock.patch.object(mod.FhmoeTuner, "get_gfx", return_value="gfx950"),
            mock.patch.object(mod.FhmoeTuner, "get_cu_num", return_value=256),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.tuner = _tuner()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, text, name="untuned.csv"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as handle:
            handle.write(text)
        return path

    def _load(self, text, name="untuned.csv"):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            df = self.tuner.get_untuned_gemm_list(self._write(text, name))
        return df, buffer.getvalue()

    def test_shipped_catalogue_is_kept_on_its_target(self):
        with _quiet():
            df = self.tuner.get_untuned_gemm_list(str(UNTUNED_CSV))
        self.assertEqual(len(df), len(_catalogue()))

    def test_shipped_catalogue_is_skipped_on_another_cu_num(self):
        with mock.patch.object(self.mod.FhmoeTuner, "get_cu_num", return_value=128):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                df = self.tuner.get_untuned_gemm_list(str(UNTUNED_CSV))
        self.assertTrue(df.empty)
        self.assertIn("[fhmoe] skipping 12 rows", buffer.getvalue())
        self.assertIn("gfx950 with 128 CUs", buffer.getvalue())

    def test_rows_pinned_to_another_target_are_skipped_with_a_notice(self):
        df, out = self._load(
            "gfx,cu_num,token\ngfx942,304,1\ngfx950,256,2\ngfx950,128,4\n"
        )
        self.assertEqual(df["token"].tolist(), [2])
        self.assertIn("[fhmoe] skipping 2 rows", out)

    def test_blank_targets_are_stamped_with_the_live_gpu(self):
        df, out = self._load("gfx,cu_num,token\n,,1\ngfx950,,2\n,256,4\n")
        self.assertEqual(df["token"].tolist(), [1, 2, 4])
        self.assertEqual(set(df["gfx"]), {"gfx950"})
        self.assertEqual(set(df["cu_num"]), {256})
        self.assertEqual(out, "")

    def test_unparsable_cu_num_is_skipped_not_stamped(self):
        df, _ = self._load("gfx,cu_num,token\ngfx950,abc,1\ngfx950,256,2\n")
        self.assertEqual(df["token"].tolist(), [2])

    def test_catalogue_without_target_columns_is_untouched(self):
        df, out = self._load("token\n1\n2\n")
        self.assertEqual(list(df.columns), ["token"])
        self.assertEqual(len(df), 2)
        self.assertEqual(out, "")

    def test_tuned_file_read_back_keeps_every_target(self):
        df, out = self._load(
            "gfx,cu_num,token,kernelName1\ngfx942,304,1,k\ngfx950,256,2,k\n"
        )
        self.assertEqual(len(df), 2)
        self.assertEqual(out, "")

    def test_pre_process_tunes_only_this_gpus_rows(self):
        rows = pd.DataFrame(
            {
                "gfx": ["gfx942", "gfx950", None, "gfx950"],
                "cu_num": [256, 256, None, 128],
                "token": [1, 2, 4, 8],
            }
        )
        for with_kernels in (False, True):
            input_rows = rows.copy()
            if with_kernels:
                input_rows["kernelName1"] = "k1"
                input_rows["kernelName2"] = "k2"
            path = self._write(input_rows.to_csv(index=False))
            for run_config in (False, True):
                with self.subTest(with_kernels=with_kernels, run_config=run_config):
                    args = SimpleNamespace(
                        all=False,
                        untune_file=path,
                        tune_file=os.path.join(self.tmp.name, "tuned_fhmoe.csv"),
                        run_config=run_config,
                    )
                    with _quiet():
                        self.tuner.pre_process(args)
                    self.assertEqual(self.tuner.untunedf["token"].tolist(), [2, 4])
                    self.assertEqual(set(self.tuner.untunedf["gfx"]), {"gfx950"})
                    self.assertEqual(set(self.tuner.untunedf["cu_num"]), {256})

    def test_retune_keeps_other_targets_in_the_output(self):
        rows = pd.concat([_catalogue().iloc[:1]] * 3, ignore_index=True)
        rows["gfx"] = ["gfx942", "gfx950", "gfx950"]
        rows["cu_num"] = [256, 128, 256]
        rows["block_m"] = 32
        rows["ksplit"] = 0
        rows["kernelName1"] = "old_k1"
        rows["kernelName2"] = "old_k2"
        for in_place in (False, True):
            with self.subTest(in_place=in_place):
                output = self._write(rows.to_csv(index=False), "tuned_fhmoe.csv")
                source = output if in_place else self._write(rows.to_csv(index=False))
                args = SimpleNamespace(
                    all=True,
                    untune_file=source,
                    tune_file=output,
                    run_config=False,
                    verbose=False,
                )
                with _quiet():
                    self.tuner.pre_process(args)
                pd.testing.assert_frame_equal(
                    self.tuner.untunedf.reset_index(drop=True),
                    rows.iloc[2:][KEYS].reset_index(drop=True),
                )
                pd.testing.assert_frame_equal(
                    self.tuner.tunedf.reset_index(drop=True), rows.iloc[:2]
                )
                best = rows.iloc[2:].copy()
                best["kernelName1"] = "new_k1"
                best["kernelName2"] = "new_k2"
                best["us"] = 1.0
                with _quiet():
                    self.tuner.result_to_csv(best, output)
                actual = pd.read_csv(output)
                self.assertEqual(len(actual), 3)
                pd.testing.assert_frame_equal(actual.iloc[:2], rows.iloc[:2])
                self.assertEqual(actual.iloc[2]["kernelName1"], "new_k1")
                self.assertEqual(actual.iloc[2]["kernelName2"], "new_k2")

    def test_run_config_keeps_the_already_tuned_rows(self):
        for run_config, expected in ((False, 0), (True, len(_catalogue()))):
            with self.subTest(run_config=run_config):
                args = SimpleNamespace(
                    all=False,
                    untune_file=str(UNTUNED_CSV),
                    tune_file=str(TUNED_CSV),
                    run_config=run_config,
                )
                with _quiet():
                    self.tuner.pre_process(args)
                self.assertEqual(len(self.tuner.untunedf), expected)


class TestFhmoeMainEnvironment(unittest.TestCase):
    OVERRIDES = ("AITER_FLYDSL_FORCE_REDUCE", "AITER_FLYDSL_STAGE2_FP8")

    def _main(self, name, run_config):
        mod = _tune_module()
        env = {override: "0" for override in self.OVERRIDES}
        env[name] = "1"
        args = SimpleNamespace(e2e_tune=False, run_config=run_config)
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(mod, "get_gfx_runtime", return_value="gfx950"),
            mock.patch.object(mod.FhmoeTuner, "parse_args", return_value=args),
            mock.patch.object(mod.FhmoeTuner, "run") as run,
        ):
            mod.main()
        return run

    def test_build_target_does_not_enable_an_unsupported_gpu(self):
        mod = _tune_module()
        with (
            mock.patch.dict(os.environ, {"GPU_ARCHS": "gfx950"}),
            mock.patch.object(mod, "get_gfx_runtime", return_value="gfx942"),
            self.assertRaisesRegex(SystemExit, "only supported on gfx950"),
        ):
            mod.main()

    def test_reduce_overrides_stop_the_tuner(self):
        for name in self.OVERRIDES:
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, name):
                self._main(name, run_config=False)

    def test_reduce_overrides_still_run_config(self):
        for name in self.OVERRIDES:
            with self.subTest(name=name):
                self._main(name, run_config="tuned_fhmoe.csv").assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
