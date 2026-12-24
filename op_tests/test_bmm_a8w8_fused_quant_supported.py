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

import inspect
import unittest
from unittest.mock import patch

_BLOCKS = ("1x32", "32x32", "128x128")
_COMPUTE_PREFIX = "flydsl_mxfp8_32_bpreshuffle_compute_wmma_"
_BMM_PREFIX = "flydsl_bmm_mxfp8_32_wmma_"

_COMPUTE_512 = _COMPUTE_PREFIX + "t128x128x128_mw2_nw2_nb4_sk1_cm2_cn4"
_COMPUTE_1024 = _COMPUTE_PREFIX + "t128x256x128_mw2_nw2_nb3_sk1_cm4_cn2"
_GENERIC = _BMM_PREFIX + "t128x128x512_mw2_nw2_nb2_sk1_cm1_cn1"
_VALID_L2PF = _COMPUTE_PREFIX + "t192x128x128_mw2_nw2_nb3_sk1_cm3_cn4_l2pf"
_BAD_TILE_L2PF = _COMPUTE_PREFIX + "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4_l2pf"
_PAD_N_NAME = _COMPUTE_PREFIX + "t128x128x128_mw2_nw2_nb4_sk1_cm4_cn3"
_K2048_NAME = _COMPUTE_PREFIX + "t128x128x128_mw2_nw2_nb4_sk1_cm4_cn2"
# The gfx950 row for exactly (8, 48, 1024, 4096, 32x32, 256 CUs) in the
# DSv4 batched preshuffle table.
_FLYDSL_950 = "flydsl_bmm_mxfp8_mfma_t64x32x512_w2x2_nb3_sk1_nt"


def _select_tuned(
    config,
    *,
    b=8,
    m=512,
    n=1024,
    k=4096,
    block="32x32",
    gfx="gfx1250",
    cu_num=256,
    return_lookup=False,
):
    from aiter.ops import batched_gemm_op_a8w8 as ops

    ops._fused_quant_tuned_kernel.cache_clear()
    try:
        with patch.object(
            ops, "lookup_mxscale_bmm_config", return_value=config
        ) as lookup:
            name = ops._fused_quant_tuned_kernel(b, m, n, k, block, gfx, cu_num)
        return (name, lookup) if return_lookup else name
    finally:
        ops._fused_quant_tuned_kernel.cache_clear()


def _mx32_meta_args(
    m,
    n,
    k,
    *,
    batch=1,
    w32=True,
    aspre=False,
    f16=False,
    fuse_quant=False,
):
    import torch

    from aiter.utility import dtypes

    k_blk = k // 32
    xs_m = ((m + 31) // 32) * 32 if aspre else m
    out_dt = dtypes.fp8 if fuse_quant else (dtypes.fp16 if f16 else dtypes.bf16)

    def _tok_tensor(rows, cols, dt):
        return (
            torch.empty_strided(
                (rows, cols), (batch * cols, 1), dtype=dt, device="meta"
            )
            if batch > 1
            else torch.empty((rows, cols), dtype=dt, device="meta")
        )

    xq = _tok_tensor(m, k, dtypes.fp8)
    wq = torch.empty((n, k), dtype=dtypes.fp8, device="meta")
    xs = _tok_tensor(xs_m, k_blk, dtypes.fp8_e8m0)
    ws = torch.empty(
        (n // 32 if w32 else n, k_blk), dtype=dtypes.fp8_e8m0, device="meta"
    )
    out = _tok_tensor(m, n, out_dt)
    ys = (
        torch.empty((m, n // 32), dtype=dtypes.fp8_e8m0, device="meta")
        if fuse_quant
        else None
    )
    return xq, wq, xs, ws, out, ys


def _constexpr_names():
    from aiter.ops.flydsl.kernels.gemm_a8w8_256x256_gfx1250 import (
        launch_gemm_a8w8_256x256,
    )

    return [
        p
        for p, param in inspect.signature(
            launch_gemm_a8w8_256x256.func
        ).parameters.items()
        if "Constexpr" in str(param.annotation)
    ]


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
    def _select(self, config, m=512, block="32x32", gfx="gfx1250", cu_num=256):
        name, self._lookup = _select_tuned(
            config, m=m, block=block, gfx=gfx, cu_num=cu_num, return_lookup=True
        )
        return name

    def test_compute_tuned_rows_reach_fused_entry(self):
        for m, name in ((512, _COMPUTE_512), (1024, _COMPUTE_1024)):
            for block in ("1x32", "32x32"):
                with self.subTest(m=m, block=block):
                    self.assertEqual(
                        _select_tuned(
                            {"libtype": "flydsl", "kernelName": name}, m=m, block=block
                        ),
                        name,
                    )

    def test_incompatible_compute_rows_fall_back(self):
        base = _COMPUTE_1024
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
                    _select_tuned({"libtype": "flydsl", "kernelName": name})
                )

    def test_fused_splitk_flag_at_one_split_is_accepted(self):
        # Fused split-K needs split_k > 1, so at sk1 the flag has no effect and
        # the runner and kernel run the row like the plain one.
        name = _COMPUTE_1024 + "_fsk"
        self.assertEqual(_select_tuned({"libtype": "flydsl", "kernelName": name}), name)

    def test_generic_row_is_preserved(self):
        self.assertEqual(
            _select_tuned({"libtype": "flydsl", "kernelName": _GENERIC}),
            _GENERIC,
        )

    def test_missing_or_other_backend_row_falls_back(self):
        self.assertIsNone(_select_tuned(None))
        self.assertIsNone(
            _select_tuned({"libtype": "opus", "kernelName": _COMPUTE_512})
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
        row = {"libtype": "flydsl", "kernelName": _FLYDSL_950}
        self.assertEqual(self._select(row, 48, "32x32", "gfx950", 256), _FLYDSL_950)

    def test_gfx950_opus_row_keeps_the_runner_choice(self):
        row = {"libtype": "opus", "kernelName": "opus_bmm_a8w8_mxscale_tile"}
        self.assertIsNone(self._select(row, 48, "32x32", "gfx950", 256))


class TestMx32ParsingAndGuards(unittest.TestCase):
    def _spy_spec(self, name, *, m, n, k, expect_calls=1, **kw):
        from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as mxfp8

        mxfp8._lazy_import()
        xq, wq, xs, ws, out, ys = _mx32_meta_args(m, n, k, **kw)
        with (
            patch.object(mxfp8, "_ptr_arg", side_effect=lambda t: t),
            patch.object(mxfp8, "_run_compiled") as run_spy,
            patch.object(mxfp8.torch.cuda, "current_stream", return_value=None),
            patch.object(mxfp8._fx, "Stream", return_value=None),
        ):
            mxfp8.run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                xq,
                wq,
                xs,
                ws,
                out,
                name,
                a_scale_preshuffled=kw.get("aspre", False),
                w_scale_32x32=kw.get("w32", True),
                batch=kw.get("batch", 1),
                y_scale_out=ys,
            )
        self.assertEqual(run_spy.call_count, expect_calls)
        return run_spy.call_args_list[0].kwargs["specialization_key"]

    def test_bmm_suffix_parsing(self):
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import (
            parse_bmm_mx32_kernel_name,
        )

        spec = "t64x64x512_mw2_nw2_nb4_sk1_cm1_cn4"
        cfg = parse_bmm_mx32_kernel_name(_BMM_PREFIX + spec + "_pd2_bnt")
        self.assertIsNotNone(cfg)
        self.assertEqual(
            (cfg["cluster_m"], cfg["cluster_n"], cfg["k_pipe"], cfg["b_nt"]),
            (1, 4, 2, 1),
        )
        self.assertIsNone(parse_bmm_mx32_kernel_name(_BMM_PREFIX + spec + "_bnt_pd2"))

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

        xq, wq, xs, ws, out, _ = _mx32_meta_args(128, 256, 512)
        for name, batch in (
            (
                "flydsl_mxfp8_32_bpreshuffle_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_nm",
                1,
            ),
            (_COMPUTE_PREFIX + "t128x128x128_mw2_nw2_nb4_sk2_cm1_cn1_nm", 1),
            (_COMPUTE_PREFIX + "t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_ps2_nm", 1),
            (_COMPUTE_PREFIX + "t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_nm", 2),
        ):
            with (
                self.subTest(name=name, batch=batch),
                self.assertRaisesRegex(RuntimeError, r"n_major \(_nm\)"),
            ):
                run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                    xq, wq, xs, ws, out, name, w_scale_32x32=True, batch=batch
                )
        with self.assertRaisesRegex(RuntimeError, r"n_major \(_nm\)"):
            run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
                xq,
                wq,
                torch.empty((128, 4), dtype=dtypes.fp8_e8m0, device="meta"),
                torch.empty((2, 4), dtype=dtypes.fp8_e8m0, device="meta"),
                out,
                "flydsl_mxfp8_128_bpreshuffle_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn1_nm",
            )

        bx, bw = xq.view(128, 1, 512), wq.view(1, 256, 512)
        bxs, bws, bo = xs.view(128, 1, 16), ws.view(1, 8, 16), out.view(128, 1, 256)
        bad_bmm = [
            (f"t64x64x128_mw2_nw2_nb2_sk1_{cm}", "invalid cluster")
            for cm in ("cm4_cn5", "cm16_cn1", "cm1_cn16", "cm0_cn1")
        ] + [
            ("t64x64x128_mw2_nw2_nb0_sk1_cm1_cn1", "non-positive"),
            ("t80x64x512_mw2_nw2_nb3_sk1_cm1_cn4", "invalid tile/warp"),
            ("t64x80x512_mw2_nw2_nb3_sk1_cm1_cn4", "invalid tile/warp"),
            ("t64x64x128_mw2_nw2_nb2_sk2_cm1_cn1", "split-K"),
            ("t64x64x512_mw2_nw2_nb4_sk1_cm1_cn4_pd5", "invalid k_pipe"),
            ("t64x64x544_mw2_nw2_nb2_sk1_cm1_cn1_pd4", "invalid k_pipe"),
            ("t128x128x256_mw2_nw2_nb2_sk1_cm1_cn1_pd2", "invalid k_pipe"),
            ("t64x64x512_mw0_nw2_nb4_sk1_cm1_cn4_pd2", "non-positive"),
            ("t64x64x512_mw2_nw0_nb4_sk1_cm1_cn4_pd2", "non-positive"),
            # The pipelined K loop (_pl) takes no _pd, _bnt or cluster and
            # needs tile_k >= 256.
            ("t64x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pd2_pl", "pipelined K loop"),
            ("t128x128x256_mw2_nw2_nb2_sk1_cm1_cn1_bnt_pl", "pipelined K loop"),
            ("t128x128x256_mw2_nw2_nb2_sk1_cm1_cn2_pl", "pipelined K loop"),
            ("t64x64x128_mw2_nw2_nb2_sk1_cm1_cn1_pl", "pipelined K loop"),
        ]
        with patch(
            "aiter.ops.flydsl.batched_gemm_a8w8_gfx1250.get_gfx",
            return_value="gfx1250",
        ):
            for spec, pattern in bad_bmm:
                name = _BMM_PREFIX + spec
                with self.subTest(bad_bmm=name):
                    self.assertFalse(fused_quant_kernel_ok(name))
                    with self.assertRaisesRegex(ValueError, pattern):
                        run_bmm_a8w8_mxfp8_32_gfx1250(
                            bx, bw, bxs, bws, bo, kernel_name=name, w_scale_32x32=True
                        )

        self.assertTrue(
            fused_quant_kernel_ok(
                _BMM_PREFIX + "t64x64x512_mw2_nw2_nb4_sk1_cm1_cn4_pd4"
            )
        )
        for spec, n in (
            ("t64x64x512_mw2_nw2_nb4_sk1_cm1_cn3_pd2", 1024),  # (n // tile_n) % cn
            ("t64x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pd2", 96),  # n % tile_n
            ("t64x16x512_mw2_nw1_nb4_sk1_cm1_cn1_pd2", 64),  # tile_n % 32
        ):
            with self.subTest(bmm_n_guard=spec, n=n):
                self.assertFalse(fused_quant_kernel_ok(_BMM_PREFIX + spec, n=n))

        for spec in (
            "t192x128x128_mw0_nw2_nb3_sk1_cm3_cn4",
            "t192x128x128_mw2_nw0_nb3_sk1_cm3_cn4",
            "t192x128x128_mw2_nw2_nb3_sk1_cm1_cn16",
            "t192x128x128_mw2_nw2_nb3_sk1_cm4_cn5",
            "t192x128x128_mw2_nw2_nb3_sk1_cm0_cn1",
        ):
            with self.subTest(bad_compute=spec):
                self.assertFalse(fused_quant_kernel_ok(_COMPUTE_PREFIX + spec))

    def test_l2pf_static_and_wrapper_guards(self):
        from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as mxfp8
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import fused_quant_kernel_ok
        from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
            compute_l2_prefetch_cfg_valid,
        )

        self.assertTrue(fused_quant_kernel_ok(_VALID_L2PF, n=1024, w_scale_32x32=True))
        self.assertFalse(
            fused_quant_kernel_ok(_VALID_L2PF, n=1024, w_scale_32x32=False)
        )
        self.assertFalse(
            fused_quant_kernel_ok(_BAD_TILE_L2PF, n=1024, w_scale_32x32=True)
        )
        # _l2pf is compute-bound only: generic regexes must reject it (and _l2pf_pl).
        suffix = "t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1"
        self.assertIsNone(
            mxfp8.parse_wmma_kernel_name(f"{mxfp8.WMMA_NAME_PREFIX}_{suffix}_l2pf")
        )
        for tail in ("_l2pf", "_l2pf_pl", "_l2pf_aspre_pl"):
            self.assertIsNone(
                mxfp8.parse_mxfp8_32_wmma_kernel_name(
                    f"{mxfp8.MX32_WMMA_NAME_PREFIX}_{suffix}{tail}"
                )
            )
        aspre_pf = mxfp8.parse_mxfp8_32_wmma_kernel_name(
            f"{mxfp8.MX32_COMPUTE_WMMA_NAME_PREFIX}_{suffix}_l2pf_aspre"
        )
        self.assertTrue(
            aspre_pf is not None
            and aspre_pf["l2_prefetch"]
            and aspre_pf["a_scale_preshuffled"]
        )

        self.assertTrue(compute_l2_prefetch_cfg_valid(192, w_scale_32x32=True))
        for label, tm, kw in (
            ("w_scale_1x32", 192, {"w_scale_32x32": False}),
            ("tile_m256", 256, {"w_scale_32x32": True}),
            ("a_preshuffle", 192, {"w_scale_32x32": True, "a_preshuffle": True}),
            (
                "persistent_n_tiles",
                192,
                {"w_scale_32x32": True, "persistent_n_tiles": 2},
            ),
            ("split_k", 192, {"w_scale_32x32": True, "split_k": 2}),
            ("n_major", 192, {"w_scale_32x32": True, "n_major": True}),
        ):
            with self.subTest(l2pf_static=label):
                self.assertFalse(compute_l2_prefetch_cfg_valid(tm, **kw))

        for label, bad_name, w32, apre in (
            ("w_scale_1x32", _VALID_L2PF, False, False),
            ("tile_m256", _BAD_TILE_L2PF, True, False),
            ("persistent", _VALID_L2PF.replace("_l2pf", "_ps2_l2pf"), True, False),
            ("split_k", _VALID_L2PF.replace("_sk1_", "_sk2_"), True, False),
            ("n_major", _VALID_L2PF.replace("_l2pf", "_nm_l2pf"), True, False),
            ("a_preshuffle", _VALID_L2PF, True, True),
        ):
            xq, wq, xs, ws, out, _ = _mx32_meta_args(576, 1024, 4096, w32=w32)
            with (
                self.subTest(l2pf_wrapper_refusal=label),
                self.assertRaisesRegex(RuntimeError, r"l2_prefetch \(_l2pf\)"),
            ):
                if apre:
                    mxfp8._run_mxfp8_bpreshuffle_gemm_a8_gfx1250(
                        xq,
                        wq,
                        xs,
                        ws,
                        out,
                        192,
                        128,
                        128,
                        kernel_name=bad_name,
                        num_buffers=3,
                        cluster_m=3,
                        cluster_n=4,
                        m_warp=2,
                        n_warp=2,
                        scale_block=32,
                        w_scale_32x32=True,
                        a_preshuffle=True,
                        l2_prefetch=True,
                    )
                else:
                    mxfp8.run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
                        xq, wq, xs, ws, out, bad_name, w_scale_32x32=w32
                    )

        for label, bad_name, block in (
            ("tile_m256", _BAD_TILE_L2PF, "32x32"),
            ("1x32_scale", _VALID_L2PF, "1x32"),
            ("cv_l2pf", _VALID_L2PF.replace("_l2pf", "_cv_l2pf"), "32x32"),
            ("rn_l2pf", _VALID_L2PF.replace("_l2pf", "_rn_l2pf"), "32x32"),
            ("mr0_l2pf", _VALID_L2PF.replace("_l2pf", "_mr0_l2pf"), "32x32"),
            ("mr999_l2pf", _VALID_L2PF.replace("_l2pf", "_mr999_l2pf"), "32x32"),
        ):
            with self.subTest(illegal_l2pf_fallback=label):
                self.assertIsNone(
                    _select_tuned(
                        {"libtype": "flydsl", "kernelName": bad_name},
                        m=576,
                        block=block,
                    )
                )

    def test_l2pf_runtime_gate_and_padded_n(self):
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import fused_quant_kernel_ok

        # Compute N-grid clause matches runner's cluster_n_pads rule.
        for n, w32, ok in (
            (1024, True, True),
            (1024, False, False),
            (1000, True, False),
        ):
            with self.subTest(padded_n=n, w32=w32):
                self.assertIs(
                    fused_quant_kernel_ok(_PAD_N_NAME, n=n, w_scale_32x32=w32), ok
                )
        self._spy_spec(_PAD_N_NAME, m=512, n=1024, k=2048, w32=True)
        with self.assertRaisesRegex(RuntimeError, r"multiple of tile_n\*cluster_n"):
            self._spy_spec(_PAD_N_NAME, m=512, n=1024, k=2048, w32=False)

        l2pf_idx = _constexpr_names().index("l2_prefetch")
        for label, name, m, n, k, batch, expect_pf in (
            ("pf_disabled", _VALID_L2PF[:-5], 576, 1024, 4096, 1, False),
            ("short_k_1280", _VALID_L2PF, 576, 1024, 1280, 1, False),
            ("min_k_1536", _VALID_L2PF, 576, 1024, 1536, 1, True),
            ("cm_fallback_1", _VALID_L2PF, 900, 1024, 4096, 1, False),
            ("stride_overflow_a", _VALID_L2PF, 576, 512, 131072, 256, False),
            ("b_under_4gib", _VALID_L2PF, 576, 512, (1 << 25) - 256, 1, True),
            ("b_exact_4gib", _VALID_L2PF, 576, 512, 1 << 25, 1, False),
            ("b_over_4gib", _VALID_L2PF, 576, 512, (1 << 25) + 256, 1, False),
        ):
            with self.subTest(l2pf_runtime_gate=label):
                self.assertIs(
                    self._spy_spec(name, m=m, n=n, k=k, batch=batch)[l2pf_idx],
                    expect_pf,
                )

    def test_k2048_k_tiles_class_parity_and_guards(self):
        kt_cls_idx = _constexpr_names().index("k_tiles_class")
        for fuse_quant in (False, True):
            with self.subTest(k_tiles_class_parity_fuse_quant=fuse_quant):
                spec = self._spy_spec(
                    _K2048_NAME, m=385, n=1024, k=2048, fuse_quant=fuse_quant
                )
                self.assertEqual(spec[kt_cls_idx], -2)
        for label, name, kw in (
            ("w_scale_1x32", _K2048_NAME, {"w32": False}),
            ("tile_m256", _K2048_NAME.replace("t128x128", "t256x128"), {}),
            ("tile_n256", _K2048_NAME.replace("t128x128", "t128x256"), {}),
            ("nb3", _K2048_NAME.replace("_nb4_", "_nb3_"), {}),
            ("cn4", _K2048_NAME.replace("_cn2", "_cn4"), {}),
            ("batch2", _K2048_NAME, {"batch": 2, "m": 512}),
            (
                "sk2",
                _K2048_NAME.replace("_sk1_", "_sk2_"),
                {"m": 512, "k": 4096, "expect_calls": 2},
            ),
            ("ps2", _K2048_NAME + "_ps2", {}),
            ("aspre", _K2048_NAME + "_aspre", {"aspre": True}),
            ("fp16", _K2048_NAME, {"f16": True}),
            ("n_major", _K2048_NAME + "_nm", {}),
            ("xcd1", _K2048_NAME + "_xcd1", {}),
            ("k_1792", _K2048_NAME, {"k": 1792}),
            ("k_2304", _K2048_NAME, {"k": 2304}),
        ):
            with self.subTest(k_tiles_class_neg=label):
                opts = {"m": 385, "n": 1024, "k": 2048, **kw}
                self.assertNotEqual(self._spy_spec(name, **opts)[kt_cls_idx], -2)


if __name__ == "__main__":
    unittest.main()
