# SPDX-License-Identifier: MIT
"""Unit tests for gfx1250 opt-in prefill IOD+L2PF routing, scratch cap, and stats dump."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

if torch.version.hip is None:
    import importlib.util
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    _root = Path(__file__).resolve().parents[1]
    with patch.dict(
        sys.modules,
        {
            "aiter": ModuleType("aiter"),
            "aiter.jit": ModuleType("aiter.jit"),
            "aiter.jit.core": SimpleNamespace(
                get_asm_dir=lambda: str(_root / "hsa/gfx1250"),
                get_user_jit_dir=lambda: "/tmp",
            ),
            "aiter.ops": ModuleType("aiter.ops"),
            "aiter.ops.shuffle": SimpleNamespace(shuffle_mxfp8fp4_scale=lambda x: x),
            "aiter.utility": ModuleType("aiter.utility"),
            "aiter.utility.dtypes": SimpleNamespace(
                fp8=torch.float8_e4m3fn,
                fp8_e8m0=torch.float8_e8m0fnu,
                bf16=torch.bfloat16,
            ),
        },
    ):
        _spec = importlib.util.spec_from_file_location(
            "aiter.ops.gemm_iod_prefill", _root / "aiter/ops/gemm_iod_prefill.py"
        )
        pf = importlib.util.module_from_spec(_spec)
        sys.modules["aiter.ops.gemm_iod_prefill"] = pf
        _spec.loader.exec_module(pf)
else:
    from aiter.ops import gemm_iod_prefill as pf


class PrefillIODTests(unittest.TestCase):
    def test_default_disabled_and_reserve_bytes(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AITER_PREFILL_IOD", None)
            self.assertFalse(pf.enabled())
            self.assertEqual(pf.reserve_bytes(tp_size=1), 0)
        for profile in ("", "tp4_c16", "DEP4", "dep4 "):
            with patch.dict(
                os.environ, AITER_PREFILL_IOD="1", AITER_DSV41_PROFILE=profile
            ):
                self.assertFalse(pf.enabled())
                self.assertEqual(pf.reserve_bytes(tp_size=1), 0)
        with patch.dict(os.environ, AITER_PREFILL_IOD="1", AITER_DSV41_PROFILE="dep4"):
            self.assertTrue(pf.enabled())
            self.assertEqual(pf.reserve_bytes(tp_size=4, num_layers=40), 0)
            expected_dep4 = (
                4 * (pf._SLAB_CHUNK_BYTES + (132 << 20))
                + pf._SCRATCH_SLOTS_PER_DEV * pf._SA_SCRATCH_BYTES
            )
            self.assertEqual(pf.reserve_bytes(tp_size=1, num_layers=40), expected_dep4)

    def test_routing_ladders_and_m_cap(self):
        self.assertIsNone(pf.select_cluster_y(1024, 32768, 1280))
        self.assertIsNone(pf.select_cluster_y(2048, 32768, 1280))
        self.assertEqual(pf.select_cluster_y(3072, 32768, 1280), 4)
        self.assertEqual(pf.select_cluster_y(12288, 32768, 1280), 4)
        self.assertIsNone(pf.select_cluster_y(65536, 32768, 1280))
        self.assertIsNone(pf.select_cluster_y(6144, 5120, 8192))
        self.assertEqual(pf.select_cluster_y(16384, 5120, 8192), 4)

    def test_scratch_slots_no_wraparound(self):
        fake_dev = 99
        pf._DEV_SCRATCH_POOL[fake_dev] = [
            torch.empty(16, dtype=torch.uint8) for _ in range(8)
        ]
        try:
            for s in range(8):
                buf, reason = pf._bind_stream_scratch(
                    fake_dev, 2000 + s, capturing=True
                )
                self.assertIsNotNone(buf)
                self.assertEqual(reason, "")
            buf9, reason9 = pf._bind_stream_scratch(fake_dev, 2008, capturing=True)
            self.assertIsNone(buf9)
            self.assertEqual(reason9, "scratch_slots_exhausted")
        finally:
            pf._DEV_SCRATCH_POOL.pop(fake_dev, None)
            for k in [k for k in pf._SCRATCH if k[0] == fake_dev]:
                pf._SCRATCH.pop(k, None)

    def test_draft_and_shape_guards(self):
        class _FakeCudaTensor:
            is_cuda = True

            def __init__(self, shape, dtype):
                self.shape = shape
                self.dtype = dtype
                self.device = torch.device("cuda", 0)

            def is_contiguous(self):
                return True

        x = _FakeCudaTensor((4096, 1280), pf.dtypes.fp8)
        w = _FakeCudaTensor((32768, 1280), pf.dtypes.fp8)
        xs = _FakeCudaTensor((4096, 40), pf.dtypes.fp8_e8m0)
        ws_1x32 = _FakeCudaTensor((32768, 40), pf.dtypes.fp8_e8m0)
        ws_32x32 = _FakeCudaTensor((1024, 40), pf.dtypes.fp8_e8m0)
        y = _FakeCudaTensor((4096, 32768), pf.dtypes.bf16)
        y_bad = _FakeCudaTensor((2048, 32768), pf.dtypes.bf16)

        with patch.dict(os.environ, AITER_PREFILL_IOD="1", AITER_DSV41_PROFILE="dep4"):
            args = (x, w, xs, ws_32x32, y, "32x32")
            with patch.object(torch.cuda, "current_device", return_value=1) as probe:
                for t in args[:5]:
                    with patch.object(t, "dtype", torch.float32):
                        self.assertFalse(pf.try_run_prefill_iod(*args))
                    with patch.object(t, "shape", (1,)):
                        self.assertFalse(pf.try_run_prefill_iod(*args))
                for profile in ("", "tp4_c16"):
                    with patch.dict(os.environ, AITER_DSV41_PROFILE=profile):
                        self.assertFalse(pf.try_run_prefill_iod(*args))
                # Keep all five tensor shapes internally consistent. Only the
                # prewarm bounds or the projection whitelist should reject them.
                for m, n, k in (
                    (255, 32768, 1280),
                    (32769, 32768, 1280),
                    (4096, 8192, 1280),
                    (4096, 5120, 2048),
                ):
                    with self.subTest(m=m, n=n, k=k):
                        self.assertFalse(
                            pf.try_run_prefill_iod(
                                _FakeCudaTensor((m, k), pf.dtypes.fp8),
                                _FakeCudaTensor((n, k), pf.dtypes.fp8),
                                _FakeCudaTensor((m, k // 32), pf.dtypes.fp8_e8m0),
                                _FakeCudaTensor((n // 32, k // 32), pf.dtypes.fp8_e8m0),
                                _FakeCudaTensor((m, n), pf.dtypes.bf16),
                                "32x32",
                            )
                        )
                        probe.assert_not_called()
                self.assertFalse(pf.try_run_prefill_iod(*args))
                probe.assert_called_once_with()
            self.assertFalse(pf.try_run_prefill_iod(x, w, xs, ws_1x32, y, "1x32"))
            self.assertFalse(pf.try_run_prefill_iod(x, w, xs, ws_32x32, y_bad, "32x32"))
            called = []
            pf.set_draft_checker(lambda: (called.append(1) or True))
            try:
                self.assertFalse(pf.try_run_prefill_iod(x, w, xs, ws_32x32, y, "32x32"))
                self.assertEqual(len(called), 1)
            finally:
                pf.set_draft_checker(None)

    def test_stats_file_atomic_dump_and_invalidate(self):
        with tempfile.TemporaryDirectory() as td:
            sp = os.path.join(td, "pf_stats.json")
            with patch.dict(
                os.environ, AITER_PREFILL_IOD="1", AITER_PREFILL_IOD_STATS_FILE=sp
            ):
                pf.seal_prefill_iod(True, index=0)
                self.assertTrue(pf.is_sealed())
                self.assertTrue(os.path.isfile(sp))
                self.assertTrue(os.path.isfile(os.path.join(td, "pf_stats.dev0.json")))
                with open(sp, encoding="utf-8") as fh:
                    data = json.load(fh)
                self.assertTrue(data["sealed"])
                pf.invalidate()
                self.assertFalse(pf.is_sealed())

    def test_invalidate_rejects_stream_capture_and_live_sealed_state(self):
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            self.assertRaises(RuntimeError),
        ):
            pf.invalidate()
        with patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ):
            pf._SCRATCH[(99, 1234)] = torch.empty(16, dtype=torch.uint8)
            try:
                pf.seal_prefill_iod(True, index=99)
                with self.assertRaises(RuntimeError):
                    pf.invalidate()
                with self.assertRaises(RuntimeError):
                    pf.invalidate(ptr=0x1000)
                pf.seal_prefill_iod(False)
                pf.invalidate()
                self.assertFalse(pf.is_sealed())
                self.assertNotIn((99, 1234), pf._SCRATCH)
            finally:
                pf.seal_prefill_iod(False)
                pf._SCRATCH.pop((99, 1234), None)


if __name__ == "__main__":
    unittest.main()
