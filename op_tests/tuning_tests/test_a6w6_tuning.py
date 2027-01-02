# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import csv
import os
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import torch

from aiter.ops import gemm_op_a6w6
from csrc.gemm_a6w6.gemm_a6w6_tune import (
    FLYDSL_KERNEL_ID_BASE,
    FLYDSL_VARIANTS,
    GemmA6W6Tuner,
    candidate_supports_shape,
    choose_guarded_kernel,
    flydsl_candidates,
    flydsl_kernel_id,
)

AITER_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
MANIFEST = os.path.join(
    AITER_ROOT, "hsa", "gfx950", "f6gemm", "f6gemm_bf16_per1x32Fp6.csv"
)
TUNED_HEADER = [
    "gfx",
    "cu_num",
    "M",
    "N",
    "K",
    "kernelId",
    "splitK",
    "us",
    "kernelName",
    "tflops",
    "bw",
    "errRatio",
]


class TestA6W6TuningLookup(unittest.TestCase):
    def setUp(self):
        gemm_op_a6w6.clear_gemm_a6w6_config_cache()
        self.tempdir = tempfile.TemporaryDirectory()
        self.config = os.path.join(self.tempdir.name, "a6w6.csv")

    def tearDown(self):
        gemm_op_a6w6.clear_gemm_a6w6_config_cache()
        self.tempdir.cleanup()

    def _write_rows(self, rows):
        with open(self.config, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(TUNED_HEADER)
            writer.writerows(rows)
        gemm_op_a6w6.clear_gemm_a6w6_config_cache()

    @mock.patch.object(gemm_op_a6w6, "get_cu_num", return_value=256)
    @mock.patch.object(gemm_op_a6w6, "get_gfx", return_value="gfx950")
    def test_exact_match_precedes_padded_match(self, _gfx, _cu):
        self._write_rows(
            [
                [
                    "gfx950",
                    256,
                    9450,
                    5120,
                    5120,
                    1,
                    0,
                    1,
                    "exact_kernel",
                    1,
                    1,
                    0,
                ],
                [
                    "gfx950",
                    256,
                    9472,
                    5120,
                    5120,
                    2,
                    0,
                    2,
                    "padded_kernel",
                    1,
                    1,
                    0,
                ],
            ]
        )
        config = gemm_op_a6w6.get_GEMM_A6W6_config(9450, 5120, 5120, self.config)
        self.assertEqual(config["kernelName"], "exact_kernel")

    @mock.patch.object(gemm_op_a6w6, "get_cu_num", return_value=256)
    @mock.patch.object(gemm_op_a6w6, "get_gfx", return_value="gfx950")
    def test_padded_match_is_used_as_fallback(self, _gfx, _cu):
        self._write_rows(
            [
                [
                    "gfx950",
                    256,
                    9472,
                    5120,
                    5120,
                    1,
                    0,
                    1,
                    "padded_kernel",
                    1,
                    1,
                    0,
                ]
            ]
        )
        config = gemm_op_a6w6.get_GEMM_A6W6_config(9450, 5120, 5120, self.config)
        self.assertEqual(config["kernelName"], "padded_kernel")

    def test_splitk_must_match_the_kernel_name(self):
        split = "flydsl_a6w6_4w_256x256x128_m84b8_1x4_sk2"
        for split_k, name in ((1, "bad_kernel"), (0, split), (4, split)):
            self._write_rows(
                [["gfx950", 256, 256, 256, 1024, 1, split_k, 1, name, 1, 1, 0]]
            )
            with self.assertRaisesRegex(ValueError, "splitK"):
                gemm_op_a6w6._load_gemm_a6w6_configs(self.config)
        self._write_rows([["gfx950", 256, 256, 256, 1024, 1, 2, 1, split, 1, 1, 0]])
        self.assertEqual(len(gemm_op_a6w6._load_gemm_a6w6_configs(self.config)), 1)

    def test_duplicate_shape_is_rejected(self):
        row = [
            "gfx950",
            256,
            256,
            256,
            128,
            1,
            0,
            1,
            "kernel",
            1,
            1,
            0,
        ]
        self._write_rows([row, row])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gemm_op_a6w6._load_gemm_a6w6_configs(self.config)

    def test_explicit_override_and_safe_default(self):
        self.assertEqual(
            gemm_op_a6w6._select_gemm_a6w6_kernel(1, 1, 1, "explicit_kernel"),
            "explicit_kernel",
        )
        self.assertEqual(
            gemm_op_a6w6._default_gemm_a6w6_asm_kernel(512, 55296, 6144),
            gemm_op_a6w6._SAFE_FALLBACK_KERNEL_NAME,
        )

    def test_default_is_the_flydsl_kernel(self):
        self.assertEqual(
            gemm_op_a6w6._default_gemm_a6w6_kernel(512, 55296, 6143),
            "flydsl_a6w6_4w_256x256x128_m82b8_1x4",
        )
        with mock.patch.object(gemm_op_a6w6, "_DEFAULT_BACKEND", "asm"):
            self.assertEqual(
                gemm_op_a6w6._default_gemm_a6w6_kernel(512, 55296, 6144),
                gemm_op_a6w6._SAFE_FALLBACK_KERNEL_NAME,
            )

    def test_flydsl_candidates_name_their_variant(self):
        candidates = flydsl_candidates(256, 256, 24 * 128, 256)
        self.assertEqual(len(candidates), len(FLYDSL_VARIANTS))
        self.assertEqual(len({name for _, name in candidates}), len(candidates))
        for index, (kernel_id, kernel_name) in enumerate(candidates):
            self.assertEqual(kernel_id, FLYDSL_KERNEL_ID_BASE + index)
            self.assertEqual(flydsl_kernel_id(kernel_name), kernel_id)
        self.assertIsNone(flydsl_kernel_id(gemm_op_a6w6._KERNEL_NAME))

    def test_split_candidates_divide_k_and_fit_the_cus(self):
        def splits(M, N, K):
            names = [name for _, name in flydsl_candidates(M, N, K, 256)]
            return {gemm_op_a6w6.a6w6_split_k(name) for name in names} - {0}

        self.assertEqual(splits(256, 256, 24 * 128), {2, 3, 4, 6, 8})
        self.assertEqual(splits(256, 256, 4 * 128 - 5), {2, 4})
        self.assertEqual(splits(256, 256, 128), set())
        self.assertEqual(splits(450, 6144, 24576), {2, 3, 4})  # 48 blocks
        self.assertEqual(splits(9450, 5120, 5120), set())

    def test_compiled_selector_matches_exact_then_padded_shape(self):
        configs = (
            (9450, 5120, 5120, "exact_kernel"),
            (9472, 5120, 5120, "padded_kernel"),
        )
        with (
            mock.patch.object(torch.compiler, "is_compiling", return_value=True),
            mock.patch.object(
                gemm_op_a6w6,
                "_compiled_gemm_a6w6_configs",
                return_value=configs,
            ),
        ):
            self.assertEqual(
                gemm_op_a6w6._select_gemm_a6w6_kernel(
                    9450, 5120, 5120, None, device=torch.device("cuda:0")
                ),
                "exact_kernel",
            )
            self.assertEqual(
                gemm_op_a6w6._select_gemm_a6w6_kernel(
                    9451, 5120, 5120, None, device=torch.device("cuda:0")
                ),
                "padded_kernel",
            )


class TestA6W6ApiValidation(unittest.TestCase):
    def test_asm_wrapper_selects_safe_default_kernel(self):
        packed = torch.empty(0, dtype=torch.uint8, device="meta")
        out = torch.empty((512, 55296), dtype=torch.bfloat16, device="meta")

        with mock.patch.object(gemm_op_a6w6, "_gemm_a6w6_asm") as launch:
            result = gemm_op_a6w6.gemm_a6w6_asm(
                packed, packed, packed, packed, out, 6144
            )

        self.assertIs(result, out)
        self.assertEqual(
            launch.call_args.args[6], gemm_op_a6w6._SAFE_FALLBACK_KERNEL_NAME
        )

    def test_torch_quantizer_rejects_non_matrix_input(self):
        with self.assertRaisesRegex(ValueError, r"2D \[R, K\] tensor"):
            gemm_op_a6w6.quant_mxfp6_torch(torch.empty((1, 1, 32)))

    def test_torch_quantizer_rejects_unaligned_k(self):
        with self.assertRaisesRegex(ValueError, "positive multiple of 32"):
            gemm_op_a6w6.quant_mxfp6_torch(torch.empty((1, 31)))

    def test_gemm_rejects_unsupported_output_dtype_early(self):
        packed = torch.empty(0, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "only torch.bfloat16 output"):
            gemm_op_a6w6.gemm_a6w6(
                packed,
                packed,
                packed,
                packed,
                256,
                256,
                128,
                dtype=torch.float16,
            )


class TestA6W6Manifest(unittest.TestCase):
    def test_manifest_candidates_are_compatible_and_present(self):
        configs = pd.read_csv(MANIFEST)
        self.assertGreater(len(configs), 1)
        self.assertFalse(configs["knl_name"].duplicated().any())
        self.assertTrue((configs["splitK"] == 0).all())
        self.assertTrue((configs["block_size"] == 256).all())
        self.assertTrue((configs["pack_layout"] == gemm_op_a6w6._PACK_LAYOUT).all())
        self.assertTrue(
            {"swizzle_max_M", "swizzle_max_N", "swizzle_max_K"}.issubset(
                configs.columns
            )
        )
        self.assertTrue({"exact_M", "exact_N", "exact_K"}.issubset(configs.columns))
        exact_columns = ["exact_M", "exact_N", "exact_K"]
        specialized = configs[(configs[exact_columns] > 0).all(axis=1)]
        self.assertEqual(len(specialized), 35)
        for row in configs.itertuples():
            match = re.fullmatch(r"_ZN5aiter(\d+)(.+)E", row.knl_name)
            self.assertIsNotNone(match)
            declared_length, entrypoint = match.groups()
            self.assertEqual(int(declared_length), len(entrypoint))
            self.assertEqual(row.co_name, f"{entrypoint}.co")
        generic = configs[(configs[exact_columns] == 0).all(axis=1)]
        self.assertEqual(len(specialized) + len(generic), len(configs))
        self.assertEqual(len(generic), 10)
        self.assertTrue((generic[exact_columns] == 0).all().all())
        direct_scale_names = {
            name
            for name in generic["knl_name"]
            if "f6gemm_bf16_per1x32Fp6_dmabig_m82" in name
        }
        self.assertEqual(
            direct_scale_names,
            {
                "_ZN5aiter44f6gemm_bf16_per1x32Fp6_dmabig_m82_g32_dscaleE",
                "_ZN5aiter44f6gemm_bf16_per1x32Fp6_dmabig_m82_nat_dscaleE",
                "_ZN5aiter44f6gemm_bf16_per1x32Fp6_dmabig_m82_g16_dscaleE",
                "_ZN5aiter44f6gemm_bf16_per1x32Fp6_dmabig_m82_g64_dscaleE",
                "_ZN5aiter44f6gemm_bf16_per1x32Fp6_dmabig_m82_all_dscaleE",
            },
        )
        for kernel_name in direct_scale_names:
            match = re.fullmatch(r"_ZN5aiter44(.{44})E", kernel_name)
            self.assertIsNotNone(match)
            self.assertEqual(
                configs.loc[configs["knl_name"] == kernel_name, "co_name"].iloc[0],
                f"{match.group(1)}.co",
            )
        swz0 = configs[
            configs["knl_name"] == gemm_op_a6w6._SAFE_FALLBACK_KERNEL_NAME
        ].iloc[0]
        self.assertEqual(
            (
                swz0["swizzle_max_M"],
                swz0["swizzle_max_N"],
                swz0["swizzle_max_K"],
            ),
            (0, 0, 0),
        )
        grp16 = configs[
            configs["knl_name"] == "_ZN5aiter35f6gemm_bf16_per1x32Fp6_dmabig_grp16E"
        ].iloc[0]
        self.assertEqual(grp16["swizzle_max_M"], 65536)
        manifest_dir = os.path.dirname(MANIFEST)
        for co_name in configs["co_name"]:
            self.assertTrue(os.path.exists(os.path.join(manifest_dir, co_name)))

    def test_exact_physical_shape_candidate_filter(self):
        exact = {
            "kernel_id": 0,
            "kernel_name": "exact",
            "tile_m": 256,
            "tile_n": 256,
            "swizzle_max_m": 0,
            "swizzle_max_n": 0,
            "swizzle_max_k": 0,
            "exact_m": 9472,
            "exact_n": 5120,
            "exact_k": 5120,
        }
        self.assertTrue(candidate_supports_shape(exact, 9450, 5120, 5120))
        self.assertFalse(candidate_supports_shape(exact, 9473, 5120, 5120))
        self.assertFalse(candidate_supports_shape(exact, 9450, 13824, 5120))


class TestA6W6MinimumGainGuard(unittest.TestCase):
    def test_keeps_candidate_above_threshold(self):
        selected, gain_pct = choose_guarded_kernel(
            "default", "candidate", [1.025, 1.03, 1.035], 2.0, True
        )
        self.assertEqual(selected, "candidate")
        self.assertAlmostEqual(gain_pct, 3.0)

    def test_falls_back_below_threshold(self):
        selected, gain_pct = choose_guarded_kernel(
            "default", "candidate", [1.005, 1.01, 1.015], 2.0, True
        )
        self.assertEqual(selected, "default")
        self.assertAlmostEqual(gain_pct, 1.0)

    def test_falls_back_if_any_paired_repeat_regresses(self):
        selected, gain_pct = choose_guarded_kernel(
            "default", "candidate", [1.02, 0.999, 1.03], 0.5, True
        )
        self.assertEqual(selected, "default")
        self.assertAlmostEqual(gain_pct, 2.0)

    def test_falls_back_on_output_mismatch(self):
        selected, gain_pct = choose_guarded_kernel(
            "default", "candidate", [1.5, 1.6, 1.7], 2.0, False
        )
        self.assertEqual(selected, "default")
        self.assertEqual(gain_pct, float("-inf"))

    def test_default_needs_no_validation(self):
        selected, gain_pct = choose_guarded_kernel("default", "default", [], 2.0, True)
        self.assertEqual(selected, "default")
        self.assertEqual(gain_pct, 0.0)

    def _guard(self, speedups):
        """The row the guard keeps for one shape whose profiled candidates are
        ``speedups``' keys in order, each re-timed at those paired speedups."""
        tuner = object.__new__(GemmA6W6Tuner)
        tuner.candidates = [{"kernel_id": 34, "kernel_name": "asm_kernel"}]
        rows = [
            {
                "gfx": "gfx950",
                "cu_num": 256,
                "M": 4096,
                "N": 4096,
                "K": 4096,
                "kernelId": 0,
                "splitK": 0,
                "us": 100.0 + index,
                "kernelName": name,
                "tflops": 0.0,
                "bw": 0.0,
                "errRatio": 0.0,
            }
            for index, name in enumerate(speedups)
        ]
        args = SimpleNamespace(
            min_gain_pct=0.5,
            gain_guard_warmup=0,
            gain_guard_iters=1,
            gain_guard_reps=3,
            disable_gain_guard=False,
        )

        def validate(M, N, K, default_kernel, candidate_kernel, *_):
            paired = speedups[candidate_kernel]
            return {
                "default_us": 100.0,
                "candidate_us": 100.0 / paired[0],
                "paired_speedups": paired,
                "exact_match": True,
            }

        with mock.patch(
            "csrc.gemm_a6w6.gemm_a6w6_tune.benchmark_candidate_gain",
            side_effect=validate,
        ):
            result = tuner._apply_min_gain_guard(pd.DataFrame(rows), args)
        self.assertEqual(len(result), 1)
        return result.iloc[0]

    def test_keeps_the_fastest_validated_candidate_of_either_backend(self):
        flydsl = [name for _, name in flydsl_candidates(4096, 4096, 4096, 256)]
        row = self._guard(
            {
                flydsl[2]: [1.003] * 3,  # below the threshold
                "asm_kernel": [1.012] * 3,
                flydsl[9]: [1.02, 0.99, 1.03],  # one repeat loses
            }
        )
        self.assertEqual(row["kernelName"], "asm_kernel")
        self.assertEqual(row["kernelId"], 34)
        self.assertAlmostEqual(row["us"], round(100.0 / 1.012, 4))

    def test_retimes_the_fastest_asm_kernel_outside_the_fastest_four(self):
        default = gemm_op_a6w6._default_gemm_a6w6_kernel(4096, 4096, 4096)
        candidates = flydsl_candidates(4096, 4096, 4096, 256)
        flydsl = [name for _, name in candidates if name != default]
        speedups = {name: [1.001] * 3 for name in flydsl[:5]}
        speedups["asm_kernel"] = [1.02] * 3
        self.assertEqual(self._guard(speedups)["kernelName"], "asm_kernel")

    def test_a_split_row_records_its_split(self):
        split = "flydsl_a6w6_4w_256x256x128_m84b8_1x4_sk2"
        row = self._guard({split: [1.5] * 3})
        self.assertEqual((row["kernelName"], row["splitK"]), (split, 2))
        self.assertEqual(row["kernelId"], flydsl_kernel_id(split))

    def test_keeps_the_default_when_no_candidate_clears_the_threshold(self):
        flydsl = [name for _, name in flydsl_candidates(4096, 4096, 4096, 256)]
        row = self._guard({flydsl[2]: [1.003] * 3, "asm_kernel": [0.99] * 3})
        self.assertEqual(
            row["kernelName"], gemm_op_a6w6._default_gemm_a6w6_kernel(4096, 4096, 4096)
        )
        self.assertEqual(row["us"], 100.0)
        self.assertEqual(row["errRatio"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
