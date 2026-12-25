# SPDX-License-Identifier: MIT
"""Regression tests for partial-page placements, 20-bucket dispatch, guard rows, and dual-stream capture."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

if torch.version.hip is None:
    import sys

    from op_tests.test_dep4_decode import _cpu_modules

    bmm, _, _, dp, _, _cpu_pkgs = _cpu_modules()
    parse = bmm.parse_bmm_mx32_kernel_name
else:
    _cpu_pkgs = None
    from aiter.ops.flydsl import batched_gemm_a8w8_gfx1250 as bmm
    from aiter.ops.flydsl import dep4 as dp
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx1250 import (
        parse_bmm_mx32_kernel_name as parse,
    )


class DensePlacement(unittest.TestCase):
    def setUp(self):
        if _cpu_pkgs is not None:
            p = patch.dict(
                sys.modules, {**_cpu_pkgs, bmm.__name__: bmm, dp.__name__: dp}
            )
            p.start()
            self.addCleanup(p.stop)

    def test_exact_rows_and_fusion(self):
        for shape, entries in dp._DENSE.items():
            w = torch.empty(shape, device="meta", dtype=torch.uint8)
            fused = shape == dp._GATE
            for m in range(1, 770):
                name = dp.projection_name(w, m, fused, "", parse)
                self.assertEqual(name is not None, m in entries, (shape, m))
                self.assertIsNone(dp.projection_name(w, m, not fused, "", parse))
                if name:
                    cfg = parse(name)
                    self.assertEqual(shape[1] % (2 * cfg["tile_n"]), 0)
                    self.assertEqual(shape[2] % cfg["tile_k"], 0)
                    self.assertEqual(dp.prefetch_for(m, shape), entries[m][1])
        self.assertFalse(dp._select_entry(145, dp._QKV))
        self.assertFalse(dp._select_entry(672, dp._GATE))
        self.assertFalse(dp._select_entry(768, dp._DOWN))
        self.assertEqual(dp.prefetch_for(512, dp._O), 1)
        # Non-bucket rows < 64 between vetoed buckets stay on stock rather than interpolating.
        for m in (5, 7, 11, 17, 23, 29, 31, 35, 39, 40, 45):
            self.assertFalse(dp._select_entry(m, dp._Q))
        for m in (31, 34):
            self.assertFalse(dp._select_entry(m, dp._O))
        for m in (31, 34, 39, 41):
            self.assertFalse(dp._select_entry(m, dp._A))
        # DSpark block-5 rows (35, 40, 80, 160, 280, 320, 360, 400, 440, 520, 560, 600, 640) have explicit placed entries.
        for m in (35, 40, 80, 160, 280, 320, 360, 400, 440, 520, 560, 600, 640):
            for shape in (dp._QKV, dp._A, dp._O, dp._GATE, dp._DOWN):
                self.assertTrue(dp._select_entry(m, shape), (shape, m))
        for m in (60, 120, 200, 240):
            for shape in (dp._QKV, dp._GATE, dp._DOWN):
                self.assertTrue(dp._select_entry(m, shape), (shape, m))
        self.assertTrue(dp._select_entry(36, dp._A))
        for m in (80, 160, 280, 320):
            self.assertTrue(dp._select_entry(m, dp._Q), m)

    def test_production_rows(self):
        buckets = (
            6,
            12,
            18,
            24,
            30,
            36,
            42,
            48,
            72,
            96,
            144,
            192,
            240,
            288,
            336,
            384,
            480,
            576,
            672,
            768,
        )
        placed_count = 0
        for shape in (dp._Q, dp._O, dp._A, dp._QKV, dp._IDX_FLASH, dp._DOWN, dp._GATE):
            w = SimpleNamespace(shape=shape)
            fused = shape in (dp._A, dp._GATE)
            for m in buckets:
                entry = dp._select_entry(m, shape)
                stock = (
                    "flydsl_bmm_mxfp8_32_wmma_t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl"
                )
                name = dp.projection_name(w, m, fused, stock, parse)
                self.assertEqual(bool(entry), name is not None, (shape, m))
                if not entry:
                    self.assertIs(entry, False)
                    self.assertEqual(dp.prefetch_for(m, shape), 0)
                    continue
                placed_count += 1
                cfg = parse(name)
                self.assertEqual(name, "flydsl_bmm_mxfp8_32_wmma_t" + entry[0])
                self.assertLessEqual(bmm.mx32_lds_bytes(cfg, True), bmm._LDS_BYTES)
                self.assertIn(entry[1], range(4))
                self.assertEqual(cfg["tile_m"] % (16 * cfg["m_warp"]), 0)
                self.assertEqual(cfg["tile_n"] % (16 * cfg["n_warp"]), 0)
                if entry[1]:
                    self.assertEqual(cfg["tile_k"] % 256, 0)
                    self.assertEqual(cfg["m_warp"] * cfg["n_warp"], 4)
        self.assertEqual(placed_count, 111)
        for m in buckets:
            self.assertTrue(dp._select_entry(m, dp._IDX_FLASH))
            for shape in (dp._GATE, dp._DOWN):
                self.assertEqual(bool(dp._select_entry(m, shape)), m <= 576)

    def test_reserve_counts_layouts_once(self):
        self.assertEqual(dp.reserve_bytes(5), 0)
        # Hand-computed total MiB (including 1024 MiB slack, 40 layers, 8 index layers).
        expected_mib = {
            6: 6528,
            12: 6528,
            24: 6528,
            30: 6624,
            48: 7984,
            96: 7984,
            144: 9824,
            192: 11504,
            240: 13184,
            288: 14544,
            384: 16704,
            480: 16704,
            576: 17184,
            768: 17184,
        }
        for m, mib in expected_mib.items():
            self.assertEqual(dp.reserve_bytes(m, 40, 8), mib * 2**20, m)
            self.assertEqual(dp.reserve_bytes(m), dp.reserve_bytes(m, 40, 8), m)
            self.assertLess(dp.reserve_bytes(m), dp._CACHE_LIMIT)
        # Custom index_layers scales both _IDX (12 MiB) and _IDX_FLASH (8 MiB) linearly.
        self.assertEqual(
            dp.reserve_bytes(384, 40, index_layers=12)
            - dp.reserve_bytes(384, 40, index_layers=8),
            4 * (12 + 8) * 2**20,
        )

    def test_rank_zero_stats(self):
        from aiter.ops.flydsl import grouped_gemm_mxfp4 as grouped

        with TemporaryDirectory() as directory, patch.object(
            grouped, "seal_eps_direct"
        ):
            path = Path(directory) / "summary.json"
            with patch.dict(os.environ, AITER_DEP4_STATS_FILE=str(path)):
                dp.finish_capture(rank=1)
                self.assertFalse(path.exists())
                with self.assertLogs("aiter", level="WARNING"):
                    dp.finish_capture(rank=0)
                saved = json.loads(path.read_text())
                self.assertEqual(saved["dep4"], json.loads(json.dumps(dp.stats())))
                self.assertEqual(
                    saved["eps_direct"],
                    json.loads(json.dumps(grouped.eps_direct_stats())),
                )
            with (
                patch.dict(os.environ, AITER_DEP4_STATS_FILE=directory),
                self.assertLogs("aiter", level="WARNING"),
            ):
                dp.finish_capture(rank=0)

    def test_gate_tile_and_flag_guard(self):
        cfg = parse("flydsl_bmm_mxfp8_32_wmma_t64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl")
        self.assertTrue(dp._eligible(dp._GATE, 144, True, cfg))
        for change in (
            {"tile_n": 64, "tile_k": 512},
            {"tile_k": 512},
            {"n_warp": 4},
        ):
            self.assertFalse(dp._eligible(dp._GATE, 144, True, dict(cfg, **change)))
        with patch.dict(os.environ, AITER_DEP4_PHASE2="1"), dp.decode_scope(
            prepare=True
        ):
            x_gate = SimpleNamespace(shape=(48, 1, 5120), device=torch.device("cpu"))
            w_gate = SimpleNamespace(shape=dp._GATE)
            self.assertFalse(
                bmm._run_placed_projection(
                    x_gate,
                    w_gate,
                    None,
                    None,
                    object(),
                    object(),
                    "",
                    "bf16",
                    gate=False,
                )
            )
            x_down = SimpleNamespace(shape=(48, 1, 2304), device=torch.device("cpu"))
            w_down = SimpleNamespace(shape=dp._DOWN)
            self.assertFalse(
                bmm._run_placed_projection(
                    x_down, w_down, None, None, object(), None, "", "bf16", gate=True
                )
            )

    def test_rotation_bijection(self):
        for gx in (14, 28, 36, 40, 56):
            for phase in range(8):
                for row in range(16):
                    cols = []
                    for raw in range(gx):
                        x = (raw + row * gx + phase) & 7
                        col = (raw & -8) | ((x & 3) << 1) | (x >> 2)
                        if raw >= gx & -8:
                            col = raw
                        else:
                            self.assertEqual(
                                col & 1, ((row * gx + raw + phase) >> 2) & 1
                            )
                        cols.append(col)
                    self.assertEqual(sorted(cols), list(range(gx)))

    def test_invalid_page_or_pair_count(self):
        for size in (0, 16384, 31 * dp._PAGE + 32768):
            w = torch.empty(size, dtype=torch.uint8, device="meta")
            self.assertIsNone(dp._pack(w, 32, 512))

    @unittest.skipUnless(torch.cuda.is_available(), "requires GPU storage")
    def test_partial_pages_and_gate_order(self):
        for shape, tn, tk, pages in (
            (dp._IDX_FLASH, 128, 256, 3),
            (dp._QKV, 64, 512, 5),
            (dp._QKV, 64, 1024, 5),
            (dp._QKV, 32, 1024, 5),
            (dp._QKV, 128, 512, 5),
            (dp._DOWN, 128, 256, 6),
            (dp._GATE, 128, 256, 12),
        ):
            w = torch.randint(256, shape, device="cuda", dtype=torch.uint8)
            with patch("aiter.ops.flydsl.kernels.dep4.probe_pages") as probe:
                probe.return_value = [int(i % 2 == 0) for i in range(pages)]
                view = dp._pack(w, tn, tk)
                buf = probe.call_args.args[0]
                self.assertEqual(buf.data_ptr() % dp._PAGE, 0)
                self.assertEqual(buf.nbytes, pages * dp._PAGE)
                self.assertEqual(view.mask, sum(1 << i for i in range(0, pages, 2)))
                self.assertEqual(view.weight.shape, shape)
                self.assertIsNotNone(view.cost)
                self.assertEqual(view.cost, buf.untyped_storage().nbytes())
                self.assertEqual(buf[w.nbytes :].count_nonzero().item(), 0)
                self.assertIn(view.cost, (buf.nbytes, buf.nbytes + dp._PAGE))
            q = torch.arange(w.nbytes // 32768, device=w.device)
            first = ((q >> 2) ^ (q >> 5) ^ (q >> 6) ^ 1) & 1
            indices = 2 * q[:, None] + (
                first[:, None] ^ torch.arange(2, device=w.device)
            )
            restored = view.weight.view(-1, 16384)[indices].transpose(0, 1)
            k = shape[-1]
            restored = restored.reshape(2, -1, k // tk, tn // 16, tk * 16)
            restored = restored.transpose(0, 1).transpose(2, 3).reshape(-1, k)
            if shape == dp._GATE:
                restored = restored.view(-1, 2, 32, k).transpose(0, 1)
            self.assertTrue(torch.equal(restored.reshape(shape), w))

    @unittest.skipUnless(
        torch.cuda.is_available() and dp.partition_supported(0),
        "requires gfx1250 SPX/NPS1 GPU",
    )
    def test_guard_rows_and_dual_stream_capture(self):
        from aiter.ops.gemm_op_a8w8 import _gemm_mxscale_bpreshuffle

        torch.manual_seed(31415)
        main_s = torch.cuda.Stream()
        alt_s = torch.cuda.Stream()
        wqkv = torch.randn((1792, 5120), device="cuda", dtype=torch.float16).to(
            torch.float8_e4m3fn
        )
        sqkv = torch.randint(
            123, 130, (1792 // 32, 5120 // 32), dtype=torch.uint8, device="cuda"
        )
        w13 = torch.randn((4608, 5120), device="cuda", dtype=torch.float16).to(
            torch.float8_e4m3fn
        )
        s13 = torch.randint(
            123, 130, (4608 // 32, 5120 // 32), dtype=torch.uint8, device="cuda"
        )
        w2 = torch.randn((5120, 2304), device="cuda", dtype=torch.float16).to(
            torch.float8_e4m3fn
        )
        s2 = torch.randint(
            123, 130, (5120 // 32, 2304 // 32), dtype=torch.uint8, device="cuda"
        )

        has_gate_up = hasattr(bmm, "run_gate_up_silu_mxfp8_32_gfx1250")
        guard = 8
        for m in (6, 12, 18, 24, 42):
            expected_hits = (
                (3 if m in dp._DENSE[dp._QKV] else 2)
                if has_gate_up
                else (2 if m in dp._DENSE[dp._QKV] else 1)
            )
            x = torch.randn((m, 5120), device="cuda", dtype=torch.float16).to(
                torch.float8_e4m3fn
            )
            sx = torch.randint(
                123, 130, (m, 5120 // 32), dtype=torch.uint8, device="cuda"
            )

            qkv_full = torch.empty(
                (m + guard, 1792), device="cuda", dtype=torch.bfloat16
            )
            inter_full = torch.randn(
                (m + guard, 2304), device="cuda", dtype=torch.float16
            ).to(torch.float8_e4m3fn)
            sinter_full = torch.randint(
                123, 130, (m + guard, 2304 // 32), device="cuda", dtype=torch.uint8
            )
            down_full = torch.empty(
                (m + guard, 5120), device="cuda", dtype=torch.bfloat16
            )
            inter_init = inter_full[:m].clone()
            sinter_init = sinter_full[:m].clone()

            def step(
                x=x,
                sx=sx,
                qkv_full=qkv_full,
                inter_full=inter_full,
                sinter_full=sinter_full,
                inter_init=inter_init,
                sinter_init=sinter_init,
                down_full=down_full,
                m=m,
            ):
                _gemm_mxscale_bpreshuffle(x, wqkv, sx, sqkv, qkv_full[:m])
                alt_s.wait_stream(main_s)
                with torch.cuda.stream(alt_s):
                    if has_gate_up:
                        bmm.run_gate_up_silu_mxfp8_32_gfx1250(
                            x, w13, sx, s13, inter_full[:m], sinter_full[:m], 10.0
                        )
                    else:
                        inter_full[:m].copy_(inter_init)
                        sinter_full[:m].copy_(sinter_init)
                    _gemm_mxscale_bpreshuffle(
                        inter_full[:m], w2, sinter_full[:m], s2, down_full[:m]
                    )
                main_s.wait_stream(alt_s)

            with patch.dict(os.environ, AITER_DEP4_PHASE2="0"), torch.cuda.stream(
                main_s
            ):
                step()
                main_s.synchronize()
                ref_qkv = qkv_full[:m].view(torch.uint8).clone()
                ref_inter = inter_full[:m].view(torch.uint8).clone()
                ref_sinter = sinter_full[:m].clone()
                ref_down = down_full[:m].view(torch.uint8).clone()

            with patch.dict(os.environ, AITER_DEP4_PHASE2="1"), torch.cuda.stream(
                main_s
            ):
                dp.reset_stats()
                before_caps = len(dp._captures)
                with dp.decode_scope(prepare=True):
                    step()
                main_s.synchronize()
                self.assertEqual(dp.stats()["hits_total"], expected_hits, m)
                self.assertEqual(dp.stats()["fallbacks_total"], 0, m)

                g = torch.cuda.CUDAGraph()
                with dp.decode_scope(), torch.cuda.graph(g, stream=main_s):
                    step()
                self.assertEqual(dp.stats()["hits_total"], expected_hits * 2, m)
                self.assertEqual(dp.stats()["fallbacks_total"], 0, m)
                expected_segs = 2 if m in dp._DENSE[dp._QKV] else 1
                self.assertGreaterEqual(len(dp._captures) - before_caps, expected_segs)

                qkv_full.view(torch.uint8).fill_(0xDE)
                inter_full.view(torch.uint8).fill_(0xAD)
                sinter_full.fill_(0xBE)
                down_full.view(torch.uint8).fill_(0xEF)

                g.replay()
                main_s.synchronize()

                self.assertTrue(torch.equal(qkv_full[:m].view(torch.uint8), ref_qkv), m)
                self.assertTrue(
                    torch.equal(inter_full[:m].view(torch.uint8), ref_inter), m
                )
                self.assertTrue(torch.equal(sinter_full[:m], ref_sinter), m)
                self.assertTrue(
                    torch.equal(down_full[:m].view(torch.uint8), ref_down), m
                )
                self.assertTrue(
                    (qkv_full[m:].view(torch.uint8) == 0xDE).all().item(), m
                )
                self.assertTrue(
                    (inter_full[m:].view(torch.uint8) == 0xAD).all().item(), m
                )
                self.assertTrue((sinter_full[m:] == 0xBE).all().item(), m)
                self.assertTrue(
                    (down_full[m:].view(torch.uint8) == 0xEF).all().item(), m
                )


if __name__ == "__main__":
    unittest.main(argv=[__file__], verbosity=2)
