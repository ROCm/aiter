# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-R1 FP4 grouped-MoE rows are selected on the fused-EP path.

The compact-plan alignment lookup and fused_moe both ask
``_find_grouped_config`` for the same shape. Rows with ``ep_fused=1`` must
win only when that flag is set. A lookup that leaves it false stays on the
generic row, and the plan alignment would disagree with the fused GEMM.

Requires torch (importing aiter pulls it in). No GPU: ``GPU_ARCHS`` and
``CU_NUM`` stand in for the device.

Run:
    GPU_ARCHS=gfx1250 CU_NUM=256 python3 -m unittest \
        op_tests.tuning_tests.test_grouped_ep_fused_lookup -v
"""

import csv
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

os.environ.setdefault("GPU_ARCHS", "gfx1250")
os.environ.setdefault("CU_NUM", "256")

try:
    from aiter import ActivationType, QuantType, dtypes
    from aiter.ops.flydsl.grouped_moe_gfx1250 import (
        _find_grouped_config,
        _get_padded_m,
    )

    _IMPORT_ERR = None
except Exception as e:  # noqa: BLE001
    ActivationType = QuantType = dtypes = _find_grouped_config = _get_padded_m = None
    _IMPORT_ERR = e

try:
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
        _compact_gemm_align_m,
    )
except Exception:  # noqa: BLE001
    _compact_gemm_align_m = None


def _row(token, experts, ep_fused):
    return _find_grouped_config(
        token_num=token,
        model_dim=7168,
        inter_dim=2048,
        experts=experts,
        topk=-1,
        activation=ActivationType.Silu,
        dtype=dtypes.bf16,
        q_dtype_a=dtypes.fp4x2,
        q_dtype_w=dtypes.fp4x2,
        quant_type=QuantType.per_1x32,
        ep_fused=ep_fused,
    )


class GroupedEpFusedLookupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _IMPORT_ERR is not None:
            raise unittest.SkipTest(f"aiter import failed: {_IMPORT_ERR}")

    def test_ep_fused_rows_selected(self):
        cases = [
            *(
                (token, 65, "16", "16", "3", "3")
                for token in (8, 32, 64, 128, 256, 512)
            ),
            (1024, 65, "128", "128", "2", "2"),
            (2048, 65, "128", "128", "2", "2"),
            (4096, 65, "128", "128", "3", "3"),
            (4096, 64, "128", "128", "3", "3"),
            (8192, 65, "256", "256", "4", "4"),
            (16384, 65, "256", "256", "4", "4"),
            (32768, 65, "256", "256", "4", "4"),
        ]
        for token, experts, tile_m, tile_m2, buffers, buffers2 in cases:
            with self.subTest(token=token, experts=experts):
                row = _row(token, experts, True)
                self.assertIsNotNone(row)
                self.assertEqual(str(row.get("tile_m")), tile_m)
                self.assertEqual(str(row.get("tile_m2")), tile_m2)
                self.assertEqual(str(row.get("num_buffers")), buffers)
                self.assertEqual(str(row.get("num_buffer_stage2")), buffers2)
                # The merged CSV stores the flag as "1.0"; lookup normalizes it.
                self.assertIn(str(row.get("ep_fused")), ("1", "1.0"))

    def test_plain_lookup_keeps_generic_rows(self):
        # Upstream rows leave ep_fused blank, so they match both paths and
        # the explicit fused rows must not be selected when ep_fused is false.
        for token, experts in ((1024, 65), (4096, 64), (4096, 65), (32768, 65)):
            with self.subTest(token=token, experts=experts):
                row = _row(token, experts, False)
                self.assertIsNotNone(row)
                self.assertNotEqual(str(row.get("tile_m")), "128")
                self.assertNotIn(str(row.get("ep_fused")), ("1", "1.0"))

    def test_compact_plan_uses_ep_fused_tile(self):
        if _compact_gemm_align_m is None:
            self.skipTest("compact align import failed")
        config = SimpleNamespace(
            dispatch_wire="fp4",
            max_recv=32768,
            hidden_dim=7168,
            world_size=4,
            topk=9,
            experts_per_rank=65,
            geometry=SimpleNamespace(inter_dim=2048),
            recipe=SimpleNamespace(
                compute=SimpleNamespace(
                    activation=ActivationType.Silu,
                    quant_type=QuantType.per_1x32,
                )
            ),
        )
        with mock.patch.dict(os.environ):
            os.environ.pop("AITER_TDM_TILE_M", None)
            os.environ.pop("AITER_TDM_TILE_M2", None)
            os.environ.pop("AITER_MEGA_S1F_PREFILL_RECV", None)
            for token, expected in ((32768, 256), (512, 16)):
                with self.subTest(token=token):
                    self.assertEqual(
                        _compact_gemm_align_m(config, recv_bound=token), expected
                    )


class GroupedNonEpTokenFallbackTest(unittest.TestCase):
    """Token overflow reuses only compatible EP or non-EP configurations."""

    def setUp(self):
        if _IMPORT_ERR is not None:
            self.skipTest(f"aiter import failed: {_IMPORT_ERR}")
        self.rows = []
        patcher = mock.patch(
            "aiter.ops.flydsl.grouped_moe_gfx1250._load_grouped_config_rows",
            return_value=self.rows,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        for target, value in (
            ("aiter.ops.flydsl.grouped_moe_gfx1250.get_gfx", "gfx1250"),
            ("aiter.jit.utils.chip_info.get_cu_num", 256),
        ):
            patcher = mock.patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        _find_grouped_config.cache_clear()
        self.addCleanup(_find_grouped_config.cache_clear)

    def add_row(self, token, **overrides):
        row = {
            "gfx": "gfx1250",
            "cu_num": "256",
            "token": str(token),
            "model_dim": "5120",
            "inter_dim": "2304",
            "expert": "96",
            "topk": "6",
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": str(dtypes.fp4x2),
            "q_dtype_w": str(dtypes.fp4x2),
            "q_type": "QuantType.per_1x32",
            "ep_fused": "",
            "us": "0",
        }
        row.update(overrides)
        self.rows.append(row)
        return row

    def lookup(self, token, *, topk=6, ep_fused=False, split_m=None):
        return _find_grouped_config(
            token_num=token,
            split_m=split_m,
            model_dim=5120,
            inter_dim=2304,
            experts=96,
            topk=topk,
            activation=ActivationType.Silu,
            dtype=dtypes.bf16,
            q_dtype_a=dtypes.fp4x2,
            q_dtype_w=dtypes.fp4x2,
            quant_type=QuantType.per_1x32,
            ep_fused=ep_fused,
        )

    def test_largest_compatible_token(self):
        self.add_row(8192)
        expected = self.add_row("16384.0")
        for field, value in (
            ("gfx", "gfx950"),
            ("model_dim", "7168"),
            ("inter_dim", "2048"),
            ("expert", "64"),
            ("topk", "-1"),
            ("act_type", "ActivationType.Swiglu"),
            ("dtype", "torch.float16"),
            ("q_dtype_a", "torch.float8_e4m3fn"),
            ("q_dtype_w", "torch.float8_e4m3fn"),
            ("q_type", "QuantType.per_Tensor"),
            ("ep_fused", "1"),
        ):
            self.add_row(131072, **{field: value})
        self.assertIs(self.lookup(32768), expected)

    def test_exact_token_wins(self):
        expected = self.add_row(32768)
        self.add_row(131072)
        self.assertIs(self.lookup(32768), expected)

    def test_cu_preference_and_relaxed_fallback(self):
        expected = self.add_row(16384)
        other_cu = self.add_row(8192, cu_num="128")
        self.assertIs(self.lookup(32768), expected)
        self.assertIs(self.lookup(8192), other_cu)
        self.rows.remove(expected)
        _find_grouped_config.cache_clear()
        self.assertIs(self.lookup(32768), other_cu)

    def test_missing_token_below_maximum_does_not_fall_back(self):
        largest = self.add_row(16384)
        self.assertIsNone(self.lookup(8192))
        self.assertIs(self.lookup(32768), largest)

    def test_scatter_specificity_is_preserved(self):
        for topk in (6, -1):
            with self.subTest(topk=topk):
                self.add_row(16384, topk=str(topk), us="1")
                plain = self.add_row(16384, topk=str(topk), ep_fused="0")
                fused = self.add_row(16384, topk=str(topk), ep_fused="1")
                self.assertIs(self.lookup(32768, topk=topk), plain)
                self.assertIs(self.lookup(32768, topk=topk, ep_fused=True), fused)

    def test_ep_fallback_keeps_topk_and_model_separate(self):
        ep = self.add_row(16384, topk="-1")
        self.add_row(16384, model_dim="7168")
        self.assertIsNone(self.lookup(32768))
        self.add_row(65536)
        self.assertIs(self.lookup(32768, topk=-1), ep)
        self.assertIsNone(self.lookup(8192, topk=-1))

    def test_flash_csv_32768_uses_16384(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "aiter/configs/model_configs/dsv41_flash_tuned_grouped_fmoe.csv"
        )
        with path.open() as stream:
            self.rows.extend(csv.DictReader(stream))
        row = self.lookup(32768)
        self.assertEqual(row["token"], "16384")
        self.assertEqual(row["topk"], "6")
        self.assertEqual(
            tuple(row[key] for key in ("cluster_m", "cluster_n")), ("4", "2")
        )
        for token in (16385, 32768, 32769, 65536, 65537, 131072, 262144):
            with self.subTest(token=token):
                self.assertEqual(self.lookup(_get_padded_m(token)), row)
        for exponent in range(15):
            token = 1 << exponent
            with self.subTest(exact_token=token):
                self.assertEqual(self.lookup(_get_padded_m(token))["token"], str(token))

    def test_token_padding_has_one_upper_bound(self):
        for token, expected in (
            (1, 1),
            (3, 4),
            (16385, 32768),
            (32768, 32768),
            (32769, 65536),
            (65536, 65536),
            (65537, 131072),
            (131072, 131072),
            (262144, 131072),
        ):
            with self.subTest(token=token):
                self.assertEqual(_get_padded_m(token), expected)

    def test_ep_65536_row_can_be_selected_after_padding(self):
        self.add_row(32768, topk="-1")
        expected = self.add_row(65536, topk="-1")
        self.assertIs(self.lookup(_get_padded_m(65536), topk=-1), expected)

    def test_split_row_serves_the_lower_part_of_its_bucket(self):
        self.add_row(2048)
        split = self.add_row(3072)
        bucket = self.add_row(4096)
        for m, expected in (
            (2049, split),
            (2560, split),
            (3072, split),
            (3073, bucket),
            (4096, bucket),
        ):
            with self.subTest(m=m):
                self.assertIs(self.lookup(_get_padded_m(m), split_m=m), expected)
        self.assertIs(self.lookup(4096), bucket)

    def test_smallest_split_row_wins(self):
        self.add_row(4096)
        self.add_row(3584)
        expected = self.add_row(3072)
        self.assertIs(self.lookup(4096, split_m=2560), expected)

    def test_split_row_of_another_shape_is_ignored(self):
        bucket = self.add_row(4096)
        self.add_row(3072, model_dim="7168")
        self.add_row(3072, topk="-1")
        self.assertIs(self.lookup(4096, split_m=2560), bucket)

    def test_split_row_keeps_ep_specificity(self):
        self.add_row(3072)
        fused = self.add_row(3072, ep_fused="1")
        self.add_row(4096, ep_fused="1")
        self.assertIs(self.lookup(4096, ep_fused=True, split_m=2560), fused)

    def test_kimi_k3_bucket_4096_splits_at_3072(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "aiter/configs/model_configs/kimik3_gfx1250_tuned_grouped_fmoe.csv"
        )
        with path.open() as stream:
            self.rows.extend(csv.DictReader(stream))

        def k3(m):
            return _find_grouped_config(
                token_num=_get_padded_m(m),
                split_m=m,
                model_dim=3584,
                inter_dim=3072,
                experts=112,
                topk=-1,
                activation=ActivationType.Situv2,
                dtype=dtypes.bf16,
                q_dtype_a=dtypes.fp4x2,
                q_dtype_w=dtypes.fp4x2,
                quant_type=QuantType.per_1x32,
                ep_fused=True,
            )

        for m, token, tile_m in ((2560, "3072", "64"), (3584, "4096", "128")):
            with self.subTest(m=m):
                row = k3(m)
                self.assertEqual((row["token"], row["tile_m"]), (token, tile_m))


# gfx1250's fp8 is OCP e4m3fn. dtypes.fp8 follows the host (uint8 without a GPU),
# so the CPU lookup names the gfx1250 type itself.
_GFX1250_FP8 = torch.float8_e4m3fn


class GptOss96CuPrefillLookupTest(unittest.TestCase):
    """gpt-oss TP1 fp8 x fp4 rows on a 96-CU gfx1250 partition.

    The 96-CU rows cover token 2048 to 32768. A 96-CU part keeps the 256-CU
    rows at M <= 1024 (relaxed cu_num fallback), a 256-CU part never sees the
    96-CU rows, and the fp4 x fp4 rows have no 96-CU entry.
    """

    NEW_TOKENS = (2048, 4096, 8192, 16384, 32768)
    OLD_TOKENS = (16, 32, 64, 128, 256, 512, 1024)

    def setUp(self):
        if _IMPORT_ERR is not None:
            self.skipTest(f"aiter import failed: {_IMPORT_ERR}")
        configs = Path(__file__).resolve().parents[2] / "aiter/configs"
        # Every tuned grouped-MoE table the runtime merges.
        self.all_rows = []
        for path in [configs / "tuned_grouped_fmoe.csv"] + sorted(
            (configs / "model_configs").glob("*tuned_grouped_fmoe*.csv")
        ):
            if "untuned" in path.name:
                continue
            with path.open(newline="") as stream:
                self.all_rows.extend(csv.DictReader(stream))
        self.rows = list(self.all_rows)
        self.cu_num = 96
        patchers = (
            mock.patch(
                "aiter.ops.flydsl.grouped_moe_gfx1250._load_grouped_config_rows",
                side_effect=lambda: self.rows,
            ),
            mock.patch(
                "aiter.ops.flydsl.grouped_moe_gfx1250.get_gfx",
                return_value="gfx1250",
            ),
            mock.patch(
                "aiter.jit.utils.chip_info.get_cu_num",
                side_effect=lambda: self.cu_num,
            ),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        _find_grouped_config.cache_clear()
        self.addCleanup(_find_grouped_config.cache_clear)

    def lookup(self, m, *, cu_num, q_dtype_a=None):
        self.cu_num = cu_num
        _find_grouped_config.cache_clear()
        return _find_grouped_config(
            token_num=_get_padded_m(m),
            activation=ActivationType.Swiglu,
            dtype=dtypes.bf16,
            q_dtype_a=_GFX1250_FP8 if q_dtype_a is None else q_dtype_a,
            q_dtype_w=dtypes.fp4x2,
            quant_type=QuantType.per_1x32,
            model_dim=3072,
            inter_dim=3072,
            experts=128,
            topk=4,
        )

    @staticmethod
    def schedule(row):
        keys = (
            "cu_num", "token",
            "tile_m", "tile_n", "tile_k", "tile_m2", "tile_n2", "tile_k2",
            "m_warp", "n_warp", "m_warp2", "n_warp2",
            "num_buffers", "num_buffer_stage2",
            "cluster_m", "cluster_n", "cluster_m2", "cluster_n2",
            "waves_per_tensor_tdm", "waves_per_tensor_tdm2",
            "next_stage_prefetch",
            "kernelName1", "kernelName2",
        )  # fmt: skip
        return tuple(row[k] for k in keys)

    def test_96_cu_prefill_rows_selected(self):
        tile = ("128", "256", "256", "128", "256", "256", "1", "4", "1", "4")
        rest = ("2", "2", "-1", "-1", "-1", "-1", "-1", "-1", "0")
        names = ("grouped_gemm1_fp4_gugu", "grouped_gemm2_fp4")
        # M above the largest row is capped at 32768 and keeps the 96-CU row.
        cases = [(t, t) for t in self.NEW_TOKENS] + [
            (3000, 4096),
            (32769, 32768),
            (70000, 32768),
        ]
        for m, token in cases:
            with self.subTest(m=m):
                row = self.lookup(m, cu_num=96)
                self.assertEqual(
                    self.schedule(row), ("96", str(token)) + tile + rest + names
                )

    def test_96_cu_small_m_falls_back_to_256_cu_rows(self):
        for m in self.OLD_TOKENS + (1000,):
            with self.subTest(m=m):
                row = self.lookup(m, cu_num=96)
                self.assertEqual(row["cu_num"], "256")
                self.assertEqual(row["token"], str(_get_padded_m(m)))
                self.assertIs(row, self.lookup(m, cu_num=256))

    def test_256_cu_lookup_ignores_96_cu_rows(self):
        with_96 = {
            m: self.lookup(m, cu_num=256)
            for m in self.OLD_TOKENS + self.NEW_TOKENS + (70000,)
        }
        self.rows = [r for r in self.all_rows if r["cu_num"] != "96"]
        for m, row in with_96.items():
            with self.subTest(m=m):
                self.assertEqual(row["cu_num"], "256")
                self.assertIs(self.lookup(m, cu_num=256), row)

    def test_96_cu_rows_are_fp8_activation_only(self):
        # The fp4 x fp4 rows have no 96-CU entry, so a 96-CU part keeps the
        # 256-CU rows for them at every token.
        for m in self.OLD_TOKENS + self.NEW_TOKENS:
            with self.subTest(m=m):
                row = self.lookup(m, cu_num=96, q_dtype_a=dtypes.fp4x2)
                self.assertEqual(row["cu_num"], "256")
                self.assertIs(row, self.lookup(m, cu_num=256, q_dtype_a=dtypes.fp4x2))

    def test_only_five_96_cu_rows_for_this_shape(self):
        rows = [
            r
            for r in self.all_rows
            if r["cu_num"] == "96"
            and (r["model_dim"], r["inter_dim"], r["expert"], r["topk"])
            == ("3072", "3072", "128", "4")
        ]
        self.assertEqual(sorted(int(r["token"]) for r in rows), list(self.NEW_TOKENS))
        self.assertEqual({r["q_dtype_a"] for r in rows}, {str(_GFX1250_FP8)})


if __name__ == "__main__":
    unittest.main()
