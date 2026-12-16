# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused-quant arch mapping and tuned generic/compute eligibility.

The runner folds gfx1250-strict through ``base_gfx_arch`` before the
``_RUNNERS`` lookup. The supported() check has to do the same, or a strict
part misses the gfx1250 mxfp8_32 row and a caller logs the miss as an
unsupported shape. gfx950's bmm runner fuses too, for a row-major x_scale.
Tuned compute rows may pass only when their configuration supports the
fused epilogue; incompatible rows must keep the fallback. The table lookup
gets the caller's shape, arch and CU count, and on gfx950 a flydsl row's
name goes to the runner as is while an opus row or no row leaves the choice
to the runner. CPU only: the table lookup is patched, nothing launches.
"""

import unittest
from unittest.mock import patch

_BLOCKS = ("1x32", "32x32", "128x128")


class TestFusedQuantSupportedArch(unittest.TestCase):
    def _answers(self, gfx: str) -> dict[str, bool]:
        from aiter.ops.flydsl.batched_gemm_a8w8 import (
            bmm_a8w8_mxfp8_fused_quant_supported,
        )

        with patch("aiter.ops.flydsl.batched_gemm_a8w8.get_gfx", return_value=gfx):
            return {
                block: bmm_a8w8_mxfp8_fused_quant_supported(block) for block in _BLOCKS
            }

    def test_gfx1250_strict_matches_gfx1250(self):
        gfx1250 = self._answers("gfx1250")
        self.assertEqual(gfx1250, {"1x32": True, "32x32": True, "128x128": False})
        self.assertEqual(self._answers("gfx1250-strict"), gfx1250)

    def test_gfx950_fuses_every_block(self):
        self.assertEqual(
            self._answers("gfx950"),
            {"1x32": True, "32x32": True, "128x128": True},
        )

    def test_other_arch_has_no_fused_epilogue(self):
        self.assertEqual(
            self._answers("gfx942"),
            {"1x32": False, "32x32": False, "128x128": False},
        )


class TestFusedQuantTunedKernel(unittest.TestCase):
    _COMPUTE_512 = (
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma"
        "_t128x128x128_mw2_nw2_nb4_sk1_cm2_cn4"
    )
    _COMPUTE_1024 = (
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma"
        "_t128x256x128_mw2_nw2_nb3_sk1_cm4_cn2"
    )
    _GENERIC = "flydsl_bmm_mxfp8_32_wmma_t128x128x512_mw2_nw2_nb2_sk1_cm1_cn1"
    # The gfx950 row for exactly (8, 48, 1024, 4096, 32x32, 256 CUs) in the
    # DSv4 batched preshuffle table.
    _FLYDSL_950 = "flydsl_bmm_mxfp8_mfma_t64x32x512_w2x2_nb3_sk1_nt"

    def _select(self, config, m=512, block="32x32", gfx="gfx1250", cu_num=256):
        from aiter.ops import batched_gemm_op_a8w8 as ops

        ops._fused_quant_tuned_kernel.cache_clear()
        try:
            with patch.object(
                ops, "lookup_mxscale_bmm_config", return_value=config
            ) as lookup:
                name = ops._fused_quant_tuned_kernel(
                    8, m, 1024, 4096, block, gfx, cu_num
                )
            self._lookup = lookup
            return name
        finally:
            ops._fused_quant_tuned_kernel.cache_clear()

    def test_compute_tuned_rows_reach_fused_entry(self):
        for m, name in ((512, self._COMPUTE_512), (1024, self._COMPUTE_1024)):
            for block in ("1x32", "32x32"):
                with self.subTest(m=m, block=block):
                    self.assertEqual(
                        self._select(
                            {"libtype": "flydsl", "kernelName": name}, m, block
                        ),
                        name,
                    )

    def test_incompatible_compute_rows_fall_back(self):
        base = self._COMPUTE_1024
        names = [
            base + "_ps2",
            base.replace("_sk1_", "_sk2_"),
            base + "_apre",
            base + "_aspre",
            base + "_xcd4",
            base.replace("mxfp8_32", "mxfp8_128"),
            base.replace("_compute_wmma", "_wmma"),
            base + "_unknown",
        ]
        for name in names:
            with self.subTest(name=name):
                self.assertIsNone(
                    self._select({"libtype": "flydsl", "kernelName": name})
                )

    def test_fused_splitk_flag_at_one_split_is_accepted(self):
        # Fused split-K needs split_k > 1, so at sk1 the flag has no effect and
        # the runner and kernel run the row like the plain one.
        name = self._COMPUTE_1024 + "_fsk"
        self.assertEqual(self._select({"libtype": "flydsl", "kernelName": name}), name)

    def test_generic_row_is_preserved(self):
        self.assertEqual(
            self._select({"libtype": "flydsl", "kernelName": self._GENERIC}),
            self._GENERIC,
        )

    def test_missing_or_other_backend_row_falls_back(self):
        self.assertIsNone(self._select(None))
        self.assertIsNone(
            self._select({"libtype": "opus", "kernelName": self._COMPUTE_512})
        )

    def test_lookup_gets_the_callers_shape_arch_and_cu_count(self):
        # A CU count other than _select's default, so the lookup must get the
        # caller's.
        for gfx, cu_num in (("gfx1250", 80), ("gfx950", 256)):
            with self.subTest(gfx=gfx, cu_num=cu_num):
                self.assertIsNone(self._select(None, 48, "32x32", gfx, cu_num))
                self._lookup.assert_called_once()
                args, kwargs = self._lookup.call_args
                self.assertEqual(args, (8, 48, 1024, 4096))
                self.assertEqual(kwargs["w_scale_block"], "32x32")
                self.assertTrue(kwargs["bpreshuffle"])
                self.assertEqual((kwargs["gfx"], kwargs["cu_num"]), (gfx, cu_num))

    def test_gfx950_flydsl_row_name_is_passed_through(self):
        row = {"libtype": "flydsl", "kernelName": self._FLYDSL_950}
        self.assertEqual(
            self._select(row, 48, "32x32", "gfx950", 256), self._FLYDSL_950
        )

    def test_gfx950_opus_row_keeps_the_runner_choice(self):
        row = {"libtype": "opus", "kernelName": "opus_bmm_a8w8_mxscale_tile"}
        self.assertIsNone(self._select(row, 48, "32x32", "gfx950", 256))


if __name__ == "__main__":
    unittest.main()
