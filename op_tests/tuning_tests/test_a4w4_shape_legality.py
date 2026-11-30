# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Level 1: shape legality of the gfx950 a4w4 CK and ASM candidates, and the ``gemm_a4w4``
dispatch around it (no GPU needed; the kernels are mocked).

The a4w4_blockscale tuner and ``gemm_a4w4`` share the predicates tested here, so the
tuner never launches a candidate that run time would refuse. Narrow N (N=96, K=5120
is Qwen3.8-27B in_proj_ba) is the motivating shape: a tile wider than N reads past B.
A CK instance also needs whole N tiles (N % NPerBLOCK == 0), because the last partial
tile reads past a preshuffled B.

Run:
    python3 -m unittest op_tests.tuning_tests.test_a4w4_shape_legality -v
"""

import contextlib
import os
import re
import sys
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
ASM_CSV = REPO / "hsa" / "gfx950" / "f4gemm" / "f4gemm_bf16_per1x32Fp4.csv"
TUNED_CSVS = sorted(
    p
    for d in (REPO / "aiter" / "configs", REPO / "aiter" / "configs" / "model_configs")
    for p in d.glob("*a4w4_blockscale*tuned_gemm.csv")
    if "untuned" not in p.name
)
sys.path.insert(0, str(REPO / "csrc" / "ck_gemm_a4w4_blockscale"))

from aiter.ops import gemm_op_a4w4 as op

CK_128 = "a4w4_blockscale_256x32x128x128_16x16_16x16_8x32x1_8x32x1_1x32x1x8_8_2x2_intrawave_v3"
CK_384 = "a4w4_blockscale_256x128x384x128_16x16_16x16_8x32x1_8x32x1_1x32x1x8_8_2x2_intrawave_v3"
ASM_192 = "_ZN5aiter42f4gemm_bf16_per1x32Fp4_BpreShuffle_192x256E"
ASM_32 = "_ZN5aiter41f4gemm_bf16_per1x32Fp4_BpreShuffle_32x128E"

# Committed CK rows whose N is not a multiple of the instance N tile: {(N, NPerBLOCK): rows}.
# They fall back to the default ASM selection at run time (a follow-up may re-tune them).
PARTIAL_TILE_CK_ROWS = {
    (7168, 384): 8,
    (57344, 384): 1,
    (10880, 384): 1,
    (5120, 384): 1,
    (43392, 256): 1,
    (32384, 256): 1,
}


class TestPredicates(unittest.TestCase):
    def test_ck_narrow_n_is_illegal(self):
        # every CK instance has NPerBlock >= 128, so N=96 has no legal CK instance
        for n_per_block in (128, 256, 384, 512):
            self.assertFalse(op.a4w4_ck_shape_legal(96, 5120, n_per_block))
        for n in (16, 32, 48, 64, 96, 112):
            self.assertFalse(op.a4w4_ck_shape_legal(n, 5120, 128))

    def test_ck_wide_n_is_legal(self):
        self.assertTrue(op.a4w4_ck_shape_legal(128, 5120, 128))
        self.assertTrue(op.a4w4_ck_shape_legal(768, 2048, 384))  # 2 whole tiles
        self.assertTrue(op.a4w4_ck_shape_legal(7168, 2048, 256))  # 28 whole tiles
        self.assertTrue(op.a4w4_ck_shape_legal(96, 5120, 32))

    def test_ck_partial_last_tile_is_illegal(self):
        # the last N tile would read past the preshuffled B
        self.assertFalse(op.a4w4_ck_shape_legal(7168, 2048, 384))  # 18 tiles + 256
        self.assertFalse(op.a4w4_ck_shape_legal(4096, 5120, 384))
        self.assertFalse(op.a4w4_ck_shape_legal(192, 5120, 128))  # 1 tile + 64
        self.assertFalse(op.a4w4_ck_shape_legal(96, 5120, 64))
        self.assertFalse(op.a4w4_ck_shape_legal(43392, 1792, 256))

    def test_ck_alignment(self):
        self.assertFalse(op.a4w4_ck_shape_legal(1000, 5120, 128))  # N % 16
        self.assertFalse(op.a4w4_ck_shape_legal(4096, 2176, 128))  # K % 256
        # KBatch = 2 ** log2_k_split must divide K / 256
        self.assertTrue(op.a4w4_ck_shape_legal(4096, 5120, 128, 2))
        self.assertFalse(op.a4w4_ck_shape_legal(4096, 5120, 128, 3))

    def test_asm_narrow_n(self):
        # kernels without the flag handle N < tile_N (committed N=96 rows use 32x128)
        self.assertTrue(op.a4w4_asm_shape_legal(96, 5120, 128, False))
        self.assertTrue(op.a4w4_asm_shape_legal(96, 5120, 256, False))
        # full_n_tile kernels need whole N tiles
        self.assertFalse(op.a4w4_asm_shape_legal(96, 5120, 256, True))
        self.assertFalse(op.a4w4_asm_shape_legal(800, 5120, 512, True))
        self.assertTrue(op.a4w4_asm_shape_legal(1024, 5120, 512, True))
        self.assertTrue(op.a4w4_asm_shape_legal(256, 5120, 256, True))

    def test_asm_alignment(self):
        self.assertFalse(op.a4w4_asm_shape_legal(100, 5120, 128, False))  # N % 16
        self.assertFalse(op.a4w4_asm_shape_legal(96, 5152, 128, False))  # K % 64
        self.assertTrue(op.a4w4_asm_shape_legal(96, 2176, 128, False))  # K = 17 * 128

    def test_other_names_pass(self):
        for name in (
            "",
            "0",
            "triton_preshuffle_bm32_bn64_bk256_ks1_w4_wpe2",
            "flydsl_x",
        ):
            self.assertTrue(op.a4w4_kernel_shape_legal(name, 96, 5120), name)

    def test_name_dispatch(self):
        self.assertFalse(op.a4w4_kernel_shape_legal(CK_128, 96, 5120))
        self.assertTrue(op.a4w4_kernel_shape_legal(CK_128, 128, 5120))
        self.assertFalse(op.a4w4_kernel_shape_legal(CK_384, 7168, 2048))
        self.assertTrue(op.a4w4_kernel_shape_legal(CK_384, 768, 2048))
        asm = ASM_192
        self.assertFalse(op.a4w4_kernel_shape_legal(asm, 96, 5120, 0, str(ASM_CSV)))
        self.assertTrue(op.a4w4_kernel_shape_legal(asm, 768, 5120, 0, str(ASM_CSV)))
        small = ASM_32
        self.assertTrue(op.a4w4_kernel_shape_legal(small, 96, 5120, 0, str(ASM_CSV)))
        # unknown ASM names are left to the launcher
        self.assertTrue(
            op.a4w4_kernel_shape_legal("_ZN5aiter3fooE", 96, 5120, 0, str(ASM_CSV))
        )


class TestKernelTable(unittest.TestCase):
    def test_loader(self):
        table = op.f4gemm_asm_kernels(str(ASM_CSV))
        self.assertEqual(
            table["_ZN5aiter42f4gemm_bf16_per1x32Fp4_BpreShuffle_192x256E"], (256, True)
        )
        self.assertEqual(
            table["_ZN5aiter42f4gemm_bf16_per1x32Fp4_BpreShuffle_128x512E"],
            (512, False),
        )
        self.assertEqual(
            table["_ZN5aiter41f4gemm_bf16_per1x32Fp4_BpreShuffle_32x128E"], (128, False)
        )

    def test_loader_without_flag_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "k.csv")
            pd.DataFrame(
                [{"tile_M": 32, "tile_N": 128, "splitK": 0, "knl_name": "_ZN5aiter1aE"}]
            ).to_csv(path, index=False)
            self.assertEqual(
                op.f4gemm_asm_kernels(path), {"_ZN5aiter1aE": (128, False)}
            )

    def test_committed_rows_legal_except_the_partial_tile_ck_rows(self):
        """Every committed ASM row and CK row with whole N tiles stays selectable; the
        13 CK rows with a partial last tile are the only ones that fall back."""
        illegal = Counter()
        for path in TUNED_CSVS:
            df = pd.read_csv(path)
            if "kernelName" not in df.columns:
                continue
            for r in df.itertuples():
                split = 0 if pd.isna(r.splitK) else int(r.splitK)
                if op.a4w4_kernel_shape_legal(
                    r.kernelName, r.N, r.K, split, str(ASM_CSV)
                ):
                    continue
                match = re.match(r"a4w4_blockscale_(\d+)x(\d+)x(\d+)x", r.kernelName)
                self.assertIsNotNone(match, (path.name, r.M, r.N, r.K, r.kernelName))
                self.assertNotEqual(r.N % int(match.group(3)), 0)
                illegal[(r.N, int(match.group(3)))] += 1
        self.assertEqual(dict(illegal), PARTIAL_TILE_CK_ROWS)


class TestTunerCandidates(unittest.TestCase):
    """Candidates tune() builds for one shape; mp_tuner and the chip are stubbed."""

    def setUp(self):
        import gemm_a4w4_blockscale_tune as tune_mod

        self.tune_mod = tune_mod
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        (Path(self.tmp.name) / "f4gemm").mkdir()
        shutil_copy = (Path(self.tmp.name) / "f4gemm" / ASM_CSV.name).write_text
        shutil_copy(ASM_CSV.read_text())

    def candidates(self, n, k=5120, m=32, backends="ck,asm", split_k=False):
        tuner = self.tune_mod.GemmA4W4BlockScaleTuner("t", description="t")
        args = SimpleNamespace(
            splitK=split_k,
            mp=1,
            shape_grouped=False,
            errRatio=0.05,
            timeout=None,
            verbose=False,
            backends=backends,
            libtype=None,
        )
        untuned = pd.DataFrame([{"M": m, "N": n, "K": k}])
        seen = {}

        def fake_mp_tuner(task, *a, **kw):
            seen["task"] = task
            return []

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch(
                    "aiter.jit.utils.chip_info.get_gfx_runtime", return_value="gfx950"
                )
            )
            stack.enter_context(mock.patch.object(tuner, "get_cu_num", lambda: 256))
            stack.enter_context(mock.patch.object(tuner, "get_gfx", lambda: "gfx950"))
            stack.enter_context(
                mock.patch.object(self.tune_mod, "get_asm_dir", lambda: self.tmp.name)
            )
            stack.enter_context(
                mock.patch.object(self.tune_mod, "mp_tuner", fake_mp_tuner)
            )
            # the real one reads the CU count from the GPU; it returns 3 on gfx950
            stack.enter_context(
                mock.patch.object(
                    self.tune_mod.aiter, "compute_gemm_SplitK", lambda *a: 3
                )
            )
            tuner.tune(untuned, pd.DataFrame(), args)
        ck, asm = set(), set()
        for t in seen.get("task", []):
            (info,) = (t[0],)
            kernel_id, split, name = info[1], info[2], info[3]
            (asm if name else ck).add((name or kernel_id, split))
        return ck, asm

    def test_narrow_n_skips_ck_and_full_tile_asm(self):
        ck, asm = self.candidates(96)
        self.assertEqual(ck, set())  # every CK instance has NPerBlock >= 128
        names = {n for n, _ in asm}
        self.assertIn("_ZN5aiter41f4gemm_bf16_per1x32Fp4_BpreShuffle_32x128E", names)
        for tile in ("192x256", "224x256"):
            self.assertFalse([n for n in names if n.endswith(f"_{tile}E")], tile)
        # the split-K 256x256 and 128x512 kernels and the persistent 256x256 kernel
        # handle a partial last tile (measured), so they stay candidates
        for tile in ("256x256", "128x512", "256x256_ps"):
            self.assertTrue([n for n in names if n.endswith(f"_{tile}E")], tile)

    def test_wide_n_keeps_every_candidate(self):
        from gemm_a4w4_blockscale_common import kernels_list

        # 3072 holds whole tiles of every CK N tile (128, 256, 384, 512)
        ck, asm = self.candidates(3072, backends="ck,asm")
        self.assertEqual(len(ck), len(kernels_list))
        asm_rows = pd.read_csv(ASM_CSV, comment="#")
        self.assertEqual(len(asm), int((asm_rows["bpreshuffle"] == 1).sum()))

    def test_partial_last_tile_skips_ck_candidates(self):
        from gemm_a4w4_blockscale_common import kernels_list

        # 7168 = 28 * 256 = 14 * 512 = 18 * 384 + 256
        ck, _ = self.candidates(7168, backends="ck")
        wanted = {i for i, k in kernels_list.items() if 7168 % k.NPerBLOCK == 0}
        self.assertEqual({i for i, _ in ck}, wanted)
        self.assertTrue(wanted and wanted != set(kernels_list))
        for i in set(kernels_list) - wanted:
            self.assertEqual(kernels_list[i].NPerBLOCK, 384)

    def test_split_k_needs_a_divisible_k_for_ck(self):
        ck, _ = self.candidates(3072, k=5120, backends="ck", split_k=True)
        self.assertEqual({s for _, s in ck}, {0, 1, 2})  # K % (256 << 3) != 0

    def test_unaligned_n_has_no_candidates(self):
        ck, asm = self.candidates(100)
        self.assertEqual((ck, asm), (set(), set()))


class TestGemmA4W4Dispatch(unittest.TestCase):
    """``gemm_a4w4`` on a mocked gfx950 and tuned row: which kernel gets launched."""

    MISSING = (
        "gemm_a4w4_blockscale kernel 'x' is not present in the compiled registry. "
        "The tuned CSV references a kernel that was not built into aiter."
    )

    def setUp(self):
        op._a4w4_warned.clear()
        op.f4gemm_asm_kernels.cache_clear()
        self.addCleanup(op._a4w4_warned.clear)
        self.addCleanup(op.f4gemm_asm_kernels.cache_clear)

    def gemm(self, row, n, k=5120, m=32, dtype=torch.bfloat16, ck_error=None):
        """Run ``gemm_a4w4`` and return ({launcher: [kernelName, ...]}, [warning, ...])."""
        launched = {"ck": [], "asm": []}

        def fake_ck(xq, wq, x_scale, w_scale, out, splitK=0, kernelName=""):
            launched["ck"].append(kernelName)
            if ck_error is not None:
                raise ck_error
            return out

        def fake_asm(a, b, a_scale, b_scale, out, kernelName, *args, **kwargs):
            launched["asm"].append(kernelName)
            return out

        a = torch.zeros(m, k // 2, dtype=torch.uint8)
        b = torch.zeros(n, k // 2, dtype=torch.uint8)
        scale = torch.zeros(1, dtype=torch.uint8)
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(op, "get_gfx", lambda: "gfx950"))
            stack.enter_context(
                mock.patch.object(op, "get_GEMM_config", lambda *a: row)
            )
            stack.enter_context(
                mock.patch.object(op, "get_asm_dir", lambda: str(ASM_CSV.parent.parent))
            )
            stack.enter_context(mock.patch.object(op, "gemm_a4w4_blockscale", fake_ck))
            stack.enter_context(mock.patch.object(op, "gemm_a4w4_asm", fake_asm))
            warn = stack.enter_context(mock.patch.object(op.logger, "warning"))
            op.gemm_a4w4(a, b, scale, scale, dtype=dtype)
        return launched, [c.args[0] % c.args[1:] for c in warn.call_args_list]

    def test_valid_ck_row_runs_as_tuned(self):
        launched, warned = self.gemm({"kernelName": CK_128, "splitK": 0}, n=4096)
        self.assertEqual(launched, {"ck": [CK_128], "asm": []})
        self.assertEqual(warned, [])
        launched, _ = self.gemm({"kernelName": CK_384, "splitK": 0}, n=768, k=2048)
        self.assertEqual(launched, {"ck": [CK_384], "asm": []})

    def test_illegal_ck_row_falls_back_to_default_asm(self):
        # 7168 = 18 * 384 + 256: the partial last tile of a committed CK row
        row = {"kernelName": CK_384, "splitK": 0}
        launched, warned = self.gemm(row, n=7168, k=2048)
        self.assertEqual(launched, {"ck": [], "asm": [""]})
        self.assertEqual(len(warned), 1)
        self.assertIn(CK_384, warned[0])
        self.assertIn("illegal for this N and K", warned[0])
        # narrow N: the tile is wider than N
        launched, _ = self.gemm({"kernelName": CK_128, "splitK": 0}, n=96)
        self.assertEqual(launched, {"ck": [], "asm": [""]})

    def test_illegal_ck_split_k_falls_back(self):
        launched, _ = self.gemm({"kernelName": CK_128, "splitK": 3}, n=4096)
        self.assertEqual(launched, {"ck": [], "asm": [""]})

    def test_illegal_asm_row_falls_back_to_default_asm(self):
        # 192x256 is wrong at a partial last N tile, so it needs N % 256 == 0
        row = {"kernelName": ASM_192, "splitK": 0}
        launched, warned = self.gemm(row, n=800)
        self.assertEqual(launched, {"ck": [], "asm": [""]})
        self.assertEqual(len(warned), 1)
        self.assertIn(ASM_192, warned[0])

    def test_legal_asm_row_runs_as_tuned(self):
        launched, warned = self.gemm({"kernelName": ASM_192, "splitK": 0}, n=768)
        self.assertEqual(launched, {"ck": [], "asm": [ASM_192]})
        self.assertEqual(warned, [])

    def test_fallback_warns_once_per_row(self):
        row = {"kernelName": CK_384, "splitK": 0}
        _, first = self.gemm(row, n=7168, k=2048)
        _, again = self.gemm(row, n=7168, k=2048)
        _, other_n = self.gemm(row, n=5120, k=2048)
        self.assertEqual((len(first), len(again), len(other_n)), (1, 0, 1))

    def test_missing_ck_instance_falls_back_to_asm_for_bf16(self):
        launched, warned = self.gemm(
            {"kernelName": CK_128, "splitK": 0},
            n=4096,
            ck_error=RuntimeError(self.MISSING),
        )
        self.assertEqual(launched, {"ck": [CK_128], "asm": [""]})
        self.assertEqual(len(warned), 1)
        self.assertIn("not compiled into this build", warned[0])

    def test_unrelated_ck_runtime_error_is_raised(self):
        for error in (
            RuntimeError("HIP error: invalid argument"),
            RuntimeError("out of memory"),
        ):
            op._a4w4_warned.clear()
            launcher = {}
            with self.assertRaises(RuntimeError) as ctx:
                self.gemm({"kernelName": CK_128, "splitK": 0}, n=4096, ck_error=error)
            self.assertIs(ctx.exception, error)
            del launcher

    def test_fp16_missing_ck_instance_keeps_the_missing_instance_error(self):
        # the ASM kernels only write bf16 (asm_gemm_a4w4.cu), so there is no fallback
        with self.assertRaisesRegex(
            RuntimeError, "not present in the compiled registry"
        ):
            self.gemm(
                {"kernelName": CK_128, "splitK": 0},
                n=4096,
                dtype=torch.float16,
                ck_error=RuntimeError(self.MISSING),
            )

    def test_fp16_valid_ck_row_runs_as_tuned(self):
        launched, warned = self.gemm(
            {"kernelName": CK_128, "splitK": 0}, n=4096, dtype=torch.float16
        )
        self.assertEqual(launched, {"ck": [CK_128], "asm": []})
        self.assertEqual(warned, [])

    def test_fp16_illegal_ck_row_has_no_asm_to_fall_back_to(self):
        launched, warned = self.gemm(
            {"kernelName": CK_384, "splitK": 0},
            n=7168,
            k=2048,
            dtype=torch.float16,
        )
        self.assertEqual(launched, {"ck": [CK_384], "asm": []})
        self.assertEqual(len(warned), 1)
        self.assertIn("does not support", warned[0])


class TestWarnOnce(unittest.TestCase):
    def setUp(self):
        op._a4w4_warned.clear()
        self.addCleanup(op._a4w4_warned.clear)

    def test_one_warning_per_key_under_threads(self):
        with mock.patch.object(op.logger, "warning") as warn:
            barrier = threading.Barrier(16)

            def worker():
                barrier.wait()
                for _ in range(50):
                    op._warn_a4w4_skipped(96, 5120, CK_128, "illegal for this N and K")

            threads = [threading.Thread(target=worker) for _ in range(16)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(warn.call_count, 1)
            op._warn_a4w4_skipped(97, 5120, CK_128, "illegal for this N and K")
            self.assertEqual(warn.call_count, 2)


if __name__ == "__main__":
    unittest.main()
