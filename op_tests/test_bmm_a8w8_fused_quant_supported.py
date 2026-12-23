# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused-quant arch mapping and tuned generic/compute eligibility.

The runner folds gfx1250-strict through ``base_gfx_arch`` before the
``_RUNNERS`` lookup. The supported() check has to do the same, or a strict
part misses the gfx1250 mxfp8_32 row and a caller logs the miss as an
unsupported shape. gfx950's bmm runner fuses too, for a row-major x_scale.
Tuned compute rows may pass only when their configuration supports the
fused epilogue; incompatible rows must keep the fallback.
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

    def _select(self, config, m=512, block="32x32"):
        from aiter.ops import batched_gemm_op_a8w8 as ops

        ops._fused_quant_tuned_kernel.cache_clear()
        try:
            with patch.object(ops, "lookup_mxscale_bmm_config", return_value=config):
                return ops._fused_quant_tuned_kernel(
                    8, m, 1024, 4096, block, "gfx1250", 256
                )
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
            base + "_nm",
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


class TestMx32ParsingAndGuards(unittest.TestCase):
    def test_bmm_suffix_parsing(self):
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import (
            parse_bmm_mx32_kernel_name,
        )

        cfg = parse_bmm_mx32_kernel_name(
            "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw2_nw2_nb4_sk1_cm1_cn4_pd2_bnt"
        )
        self.assertIsNotNone(cfg)
        self.assertEqual(
            (cfg["cluster_m"], cfg["cluster_n"], cfg["k_pipe"], cfg["b_nt"]),
            (1, 4, 2, 1),
        )
        self.assertIsNone(
            parse_bmm_mx32_kernel_name(
                "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw2_nw2_nb4_sk1_cm1_cn4_bnt_pd2"
            )
        )

    def test_n_major_and_bmm_cluster_guards(self):
        import torch

        from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import (
            fused_quant_kernel_ok,
            run_bmm_a8w8_mxfp8_32_gfx1250,
        )
        from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
            run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250,
            run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250,
        )
        from aiter.utility import dtypes

        xq = torch.empty((128, 512), dtype=dtypes.fp8)
        wq = torch.empty((256, 512), dtype=dtypes.fp8)
        xs = torch.empty((128, 16), dtype=dtypes.fp8_e8m0)
        ws = torch.empty((8, 16), dtype=dtypes.fp8_e8m0)
        out = torch.empty((128, 256), dtype=dtypes.bf16)

        bad_nm = (
            "flydsl_mxfp8_32_bpreshuffle_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_nm",
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x128x128_mw2_nw2_nb4_sk2_cm1_cn1_nm",
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_ps2_nm",
        )
        for name in bad_nm:
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(RuntimeError, r"n_major \(_nm\)"),
            ):
                run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                    xq, wq, xs, ws, out, name, w_scale_32x32=True
                )
        with self.assertRaisesRegex(RuntimeError, r"n_major \(_nm\)"):
            run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                xq,
                wq,
                xs,
                ws,
                out,
                "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_nm",
                w_scale_32x32=True,
                batch=2,
            )
        with self.assertRaisesRegex(RuntimeError, r"n_major \(_nm\)"):
            run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
                xq,
                wq,
                torch.empty((128, 4), dtype=dtypes.fp8_e8m0),
                torch.empty((2, 4), dtype=dtypes.fp8_e8m0),
                out,
                "flydsl_mxfp8_128_bpreshuffle_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_nm",
            )

        bx = xq.view(128, 1, 512)
        bw = wq.view(1, 256, 512)
        bxs = xs.view(128, 1, 16)
        bws = ws.view(1, 8, 16)
        bo = out.view(128, 1, 256)
        with patch(
            "aiter.ops.flydsl.batched_gemm_a8w8_gfx1250.get_gfx",
            return_value="gfx1250",
        ):
            for bad_cluster in ("cm4_cn5", "cm16_cn1", "cm1_cn16", "cm0_cn1"):
                name = (
                    "flydsl_bmm_mxfp8_32_wmma_t64x64x128_mw2_nw2_nb2_sk1_" + bad_cluster
                )
                with self.subTest(bad_cluster=bad_cluster):
                    self.assertFalse(fused_quant_kernel_ok(name))
                    with self.assertRaisesRegex(ValueError, "invalid cluster"):
                        run_bmm_a8w8_mxfp8_32_gfx1250(
                            bx, bw, bxs, bws, bo, kernel_name=name, w_scale_32x32=True
                        )
            for bad_bmm, pattern in (
                (
                    "flydsl_bmm_mxfp8_32_wmma_t64x64x128_mw2_nw2_nb0_sk1_cm1_cn1",
                    "non-positive",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t80x64x512_mw2_nw2_nb3_sk1_cm1_cn4",
                    "invalid tile/warp",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t64x80x512_mw2_nw2_nb3_sk1_cm1_cn4",
                    "invalid tile/warp",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t64x64x128_mw2_nw2_nb2_sk2_cm1_cn1",
                    "split-K",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw2_nw2_nb4_sk1_cm1_cn4_pd5",
                    "invalid k_pipe",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t64x64x544_mw2_nw2_nb2_sk1_cm1_cn1_pd4",
                    "invalid k_pipe",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t128x128x256_mw2_nw2_nb2_sk1_cm1_cn1_pd2",
                    "invalid k_pipe",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw0_nw2_nb4_sk1_cm1_cn4_pd2",
                    "non-positive",
                ),
                (
                    "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw2_nw0_nb4_sk1_cm1_cn4_pd2",
                    "non-positive",
                ),
            ):
                with self.subTest(bad_bmm=bad_bmm):
                    self.assertFalse(fused_quant_kernel_ok(bad_bmm))
                    with self.assertRaisesRegex(ValueError, pattern):
                        run_bmm_a8w8_mxfp8_32_gfx1250(
                            bx,
                            bw,
                            bxs,
                            bws,
                            bo,
                            kernel_name=bad_bmm,
                            w_scale_32x32=True,
                        )
        self.assertTrue(
            fused_quant_kernel_ok(
                "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw2_nw2_nb4_sk1_cm1_cn4_pd4"
            )
        )
        self.assertFalse(
            fused_quant_kernel_ok(
                "flydsl_bmm_mxfp8_32_wmma_t64x64x512_mw2_nw2_nb4_sk1_cm1_cn3_pd2",
                n=1024,
            )
        )
        for bad_compute in (
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t192x128x128_mw0_nw2_nb3_sk1_cm3_cn4",
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t192x128x128_mw2_nw0_nb3_sk1_cm3_cn4",
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t192x128x128_mw2_nw2_nb3_sk1_cm1_cn16",
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t192x128x128_mw2_nw2_nb3_sk1_cm4_cn5",
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t192x128x128_mw2_nw2_nb3_sk1_cm0_cn1",
        ):
            with self.subTest(bad_compute=bad_compute):
                self.assertFalse(fused_quant_kernel_ok(bad_compute))

        valid_l2pf = (
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_"
            "t192x128x128_mw2_nw2_nb3_sk1_cm3_cn4_l2pf"
        )
        bad_tile_l2pf = (
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_"
            "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4_l2pf"
        )
        self.assertTrue(fused_quant_kernel_ok(valid_l2pf, n=1024, w_scale_32x32=True))
        self.assertFalse(fused_quant_kernel_ok(valid_l2pf, n=1024, w_scale_32x32=False))
        self.assertFalse(
            fused_quant_kernel_ok(bad_tile_l2pf, n=1024, w_scale_32x32=True)
        )
        from aiter.ops.batched_gemm_op_a8w8 import _fused_quant_tuned_kernel

        for label, bad_name, block in (
            ("tile_m256", bad_tile_l2pf, "32x32"),
            ("1x32_scale", valid_l2pf, "1x32"),
            (
                "cv_l2pf",
                valid_l2pf.replace("_l2pf", "_cv_l2pf"),
                "32x32",
            ),
            (
                "rn_l2pf",
                valid_l2pf.replace("_l2pf", "_rn_l2pf"),
                "32x32",
            ),
            (
                "mr0_l2pf",
                valid_l2pf.replace("_l2pf", "_mr0_l2pf"),
                "32x32",
            ),
            (
                "mr999_l2pf",
                valid_l2pf.replace("_l2pf", "_mr999_l2pf"),
                "32x32",
            ),
        ):
            _fused_quant_tuned_kernel.cache_clear()
            with (
                self.subTest(illegal_l2pf_fallback=label),
                patch(
                    "aiter.ops.batched_gemm_op_a8w8.lookup_mxscale_bmm_config",
                    return_value={"libtype": "flydsl", "kernelName": bad_name},
                ),
            ):
                self.assertIsNone(
                    _fused_quant_tuned_kernel(8, 576, 1024, 4096, block, "gfx1250", 256)
                )
        _fused_quant_tuned_kernel.cache_clear()

        import inspect

        from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as mxfp8
        from aiter.ops.flydsl.kernels.gemm_a8w8_256x256_gfx1250 import (
            launch_gemm_a8w8_256x256,
        )

        mxfp8._lazy_import()
        sig = inspect.signature(launch_gemm_a8w8_256x256.func)
        constexpr_names = [
            name
            for name, param in sig.parameters.items()
            if "Constexpr" in str(param.annotation)
        ]
        l2pf_idx = constexpr_names.index("l2_prefetch")
        kt_cls_idx = constexpr_names.index("k_tiles_class")

        for label, m, n, k, batch, expect_pf in (
            ("short_k_1280", 576, 1024, 1280, 1, False),
            ("min_k_1536", 576, 1024, 1536, 1, True),
            ("cm_fallback_1", 900, 1024, 4096, 1, False),
            ("stride_overflow_a", 576, 512, 131072, 256, False),
            ("b_under_4gib", 576, 512, (1 << 25) - 256, 1, True),
            ("b_exact_4gib", 576, 512, 1 << 25, 1, False),
            ("b_over_4gib", 576, 512, (1 << 25) + 256, 1, False),
        ):
            with self.subTest(l2pf_runtime_gate=label):
                xq_t = (
                    torch.empty_strided(
                        (m, k), (batch * k, 1), dtype=dtypes.fp8, device="meta"
                    )
                    if batch > 1
                    else torch.empty((m, k), dtype=dtypes.fp8, device="meta")
                )
                wq_t = torch.empty((n, k), dtype=dtypes.fp8, device="meta")
                xs_t = torch.empty_strided(
                    (m, k // 32),
                    (batch * (k // 32), 1),
                    dtype=dtypes.fp8_e8m0,
                    device="meta",
                )
                ws_t = torch.empty(
                    (n // 32, k // 32), dtype=dtypes.fp8_e8m0, device="meta"
                )
                out_t = torch.empty_strided(
                    (m, n), (batch * n, 1), dtype=dtypes.bf16, device="meta"
                )
                with (
                    patch.object(mxfp8, "_ptr_arg", side_effect=lambda t: t),
                    patch.object(mxfp8, "_run_compiled") as run_spy,
                    patch.object(mxfp8.torch.cuda, "current_stream", return_value=None),
                    patch.object(mxfp8._fx, "Stream", return_value=None),
                ):
                    run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                        xq_t,
                        wq_t,
                        xs_t,
                        ws_t,
                        out_t,
                        valid_l2pf,
                        w_scale_32x32=True,
                        batch=batch,
                    )
                self.assertEqual(run_spy.call_count, 1)
                self.assertIs(
                    run_spy.call_args.kwargs["specialization_key"][l2pf_idx],
                    expect_pf,
                )

        # Single-batch 128x128 nb4 K=2048 must share k_tiles_class=-2 across
        # BF16 and fused-quant so both take the same accumulation schedule.
        k2048_name = (
            "flydsl_mxfp8_32_bpreshuffle_compute_wmma_"
            "t128x128x128_mw2_nw2_nb4_sk1_cm4_cn2"
        )
        for fuse_quant in (False, True):
            with self.subTest(k_tiles_class_parity_fuse_quant=fuse_quant):
                xq_t = torch.empty((385, 2048), dtype=dtypes.fp8, device="meta")
                wq_t = torch.empty((1024, 2048), dtype=dtypes.fp8, device="meta")
                xs_t = torch.empty((385, 64), dtype=dtypes.fp8_e8m0, device="meta")
                ws_t = torch.empty((32, 64), dtype=dtypes.fp8_e8m0, device="meta")
                out_t = torch.empty(
                    (385, 1024),
                    dtype=dtypes.fp8 if fuse_quant else dtypes.bf16,
                    device="meta",
                )
                ys_t = (
                    torch.empty((385, 32), dtype=dtypes.fp8_e8m0, device="meta")
                    if fuse_quant
                    else None
                )
                with (
                    patch.object(mxfp8, "_ptr_arg", side_effect=lambda t: t),
                    patch.object(mxfp8, "_run_compiled") as run_spy,
                    patch.object(mxfp8.torch.cuda, "current_stream", return_value=None),
                    patch.object(mxfp8._fx, "Stream", return_value=None),
                ):
                    run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                        xq_t,
                        wq_t,
                        xs_t,
                        ws_t,
                        out_t,
                        k2048_name,
                        w_scale_32x32=True,
                        y_scale_out=ys_t,
                    )
                self.assertEqual(run_spy.call_count, 1)
                self.assertEqual(
                    run_spy.call_args.kwargs["specialization_key"][kt_cls_idx],
                    -2,
                )


if __name__ == "__main__":
    unittest.main()
