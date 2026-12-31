# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.8-Flash-Next A8W4 decode tiles.

The table's rows are for 640-wide experts; the framework may pad them to 768. Both widths
must get the same row, and the tiles the router asks for must be the ones the call uses.

No GPU: ``GPU_ARCHS`` and ``CU_NUM`` stand in for the device.
"""

import csv
import os
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("GPU_ARCHS", "gfx1250")
os.environ.setdefault("CU_NUM", "256")

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped

TABLE = (
    Path(__file__).resolve().parents[2] / "aiter/configs/model_configs"
    "/qwen38_flash_next_gfx1250_a8w4_smallm_grouped.csv"
)
FP8 = torch.float8_e4m3fn


class TestQwen38DecodeTiles(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(grouped, "_QWEN38_SMALLM_CSV", str(TABLE))
        patch.start()
        self.addCleanup(patch.stop)
        for cached in (grouped._qwen38_smallm_rows, grouped._qwen38_smallm_row):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def row(self, tokens, inter_dim, topk=11, keys=None):
        if keys is None:
            keys = grouped._qwen38_smallm_keys(
                ActivationType.Silu, dtypes.bf16, dtypes.fp4x2, QuantType.per_1x32
            )
        return grouped._qwen38_smallm_row(tokens, 2560, inter_dim, 513, topk, FP8, keys)

    def test_row_with_the_next_token_count(self):
        with TABLE.open(newline="") as f:
            tokens = sorted(int(r["token"]) for r in csv.DictReader(f))
        for m in range(1, tokens[-1] + 1):
            want = min(t for t in tokens if t >= m)
            self.assertEqual(int(self.row(m, 640)["token"]), want)
        self.assertIsNone(self.row(tokens[-1] + 1, 640))

    def test_padded_experts_use_the_same_row(self):
        for m in (1, 4, 24, 96, 200, 300, 512, 768):
            self.assertEqual(self.row(m, 768), self.row(m, 640))
        # 704 and 832 are no padded 640: its tiles do not divide them
        for other in (512, 704, 832, 896, 1024):
            self.assertIsNone(self.row(4, other))
        self.assertIsNone(self.row(4, 640, topk=8))

    def test_other_dtypes_and_devices_take_no_row(self):
        silu, bf16, fp4, mx = (
            ActivationType.Silu,
            dtypes.bf16,
            dtypes.fp4x2,
            QuantType.per_1x32,
        )
        for keys in (
            grouped._qwen38_smallm_keys(ActivationType.Gelu, bf16, fp4, mx),
            grouped._qwen38_smallm_keys(silu, dtypes.fp16, fp4, mx),
            grouped._qwen38_smallm_keys(silu, bf16, dtypes.fp8, mx),
            grouped._qwen38_smallm_keys(silu, bf16, fp4, QuantType.per_Token),
        ):
            for width in (640, 768):
                self.assertIsNone(self.row(4, width, keys=keys))
        # The tiles were tuned on 256 CUs; another CU count takes the generic table.
        keys = tuple(
            (k, "128" if k == "cu_num" else v)
            for k, v in grouped._qwen38_smallm_keys(silu, bf16, fp4, mx)
        )
        self.assertIsNone(self.row(4, 640, keys=keys))

    def test_tiles_fit_both_widths(self):
        with TABLE.open(newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for width in (640, 768):
                with self.subTest(token=row["token"], width=width):
                    self.assertEqual(2 * width % int(row["tile_n"]), 0)
                    self.assertEqual(2560 % int(row["tile_n2"]), 0)
                    self.assertEqual(width % int(row["tile_k2"]), 0)

    def test_router_asks_for_the_tiles_of_its_width(self):
        for m in (4, 32, 128):
            tiles = grouped.qwen38_presort_tiles(m, FP8, 768)
            self.assertEqual(tiles, grouped.qwen38_presort_tiles(m, FP8))
            self.assertEqual(tiles, (16, 16))
        for m in (257, 400, 512, 768):
            tiles = grouped.qwen38_presort_tiles(m, FP8, 768)
            self.assertEqual(tiles, grouped.qwen38_presort_tiles(m, FP8))
            self.assertEqual(tiles, (32, 32))

    def test_table_covers_the_decode_row_counts(self):
        with TABLE.open(newline="") as f:
            tokens = max(int(r["token"]) for r in csv.DictReader(f))
        self.assertEqual(tokens, grouped._QWEN38_SMALLM_MAX_M)


if __name__ == "__main__":
    unittest.main()
