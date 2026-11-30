# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only: the fmoe tuner queues the `_g942` FlyDSL stage 1 for a gfx942 a8w4 shape.

The flydslv2 generator has no arch check, so with TUNE_ONLY unset it used to claim
the row (TUNE_ONLY -> "flydslv2") and the a8w4 branch then queued nothing, silently.

Run:
    python3 -m unittest op_tests.tuning_tests.test_a8w4_gfx942_tune_sources -v
"""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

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
]
# Kimi-K3 TP8, M = 256: the shape of the review report.
ROW = [
    "gfx942",
    304,
    256,
    3584,
    384,
    896,
    16,
    "ActivationType.Situv2",
    "torch.bfloat16",
    "torch.float8_e4m3fnuz",
    "torch.float4_e2m1fn_x2",
    "QuantType.per_1x32",
    1,
    0,
]


class _Queued(Exception):
    pass


class TestA8W4Gfx942TuneSources(unittest.TestCase):
    def _queued(self, env, mi325x=True):
        """Stage tags tune() hands to mp_tuner for ROW under `env` (TUNE_ONLY etc.)."""
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as gmt

        tuner = gmt.FmoeTuner("testFmoe", KEYS, [], "test parser")
        args = SimpleNamespace(
            mp=1, ep_size=0, verbose=False, timeout=None, fast_scan=False
        )

        def stop(all_tasks, *a, **k):
            raise _Queued([task[0][1:3] for task in all_tasks])

        g942 = [((None, "stage1", "flydsl_moe1_x_g942", 16),)] * 3
        v2 = [((None, "stage1", "flydsl_v2_x", 16),)]
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(gmt, "a8w4_gfx942_supported", lambda: mi325x),
            mock.patch.object(gmt, "get_gfx_runtime", lambda: "gfx942"),
            mock.patch.object(gmt, "get_gfx", lambda: "gfx942"),
            mock.patch.object(gmt, "mp_tuner", stop),
            mock.patch.object(tuner, "gen_flydsl_2stages_task", lambda *a: g942),
            mock.patch.object(tuner, "gen_flydsl_v2_2stages_task", lambda *a, **k: v2),
        ):
            for name in ("TUNE_ONLY", "OPUS_ONLY"):
                if name not in env:
                    os.environ.pop(name, None)
            try:
                tuner.tune(pd.DataFrame([ROW], columns=KEYS), None, args)
            except _Queued as q:
                return q.args[0]
        return []

    def test_unset_tune_only_queues_the_g942_stage1(self):
        queued = self._queued({})
        self.assertEqual(len(queued), 3, queued)
        self.assertTrue(all(name.endswith("_g942") for _, name in queued), queued)

    def test_empty_and_flydsl_tune_only_queue_it_too(self):
        for value in ("", "flydsl"):
            with self.subTest(TUNE_ONLY=value):
                self.assertEqual(len(self._queued({"TUNE_ONLY": value})), 3)

    def test_off_mi325x_one_up_front_error(self):
        with self.assertRaisesRegex(NotImplementedError, "MI325X only"):
            self._queued({}, mi325x=False)

    def test_a_selection_without_flydsl_raises(self):
        for env in ({"TUNE_ONLY": "opus"}, {"OPUS_ONLY": "1"}):
            with self.subTest(**env), self.assertRaisesRegex(ValueError, "_g942"):
                self._queued(env)


class TestA8W4Gfx942QiTokenLimit(unittest.TestCase):
    """The tuner offers `_qi` stage 1 (x quantised in-kernel, no pre-quantised x)
    only up to A8W4_GFX942_QI_MAX_TOKEN, the limit the CSV check enforces."""

    def _stage1_names(self, token, model_dim=3584):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as gmt

        tuner = gmt.FmoeTuner("testFmoe", KEYS, [], "test parser")
        info = list(ROW)
        info[2] = token
        info[3] = model_dim
        info[7:12] = [
            gmt.ActivationType.Situv2,
            gmt.dtypes.bf16,
            gmt.dtypes.fp8,
            gmt.dtypes.fp4x2,
            gmt.QuantType.per_1x32,
        ]
        with mock.patch.object(gmt, "get_gfx_runtime", lambda: "gfx942"):
            tasks = tuner.gen_flydsl_2stages_task(tuple(info), [16, 32, 64, 128])
        return {t[0][2] for t in tasks if t[0][1] == "stage1"}

    def test_qi_only_up_to_the_limit(self):
        from aiter.ops.flydsl.moe_kernels import A8W4_GFX942_QI_MAX_TOKEN as limit

        at = self._stage1_names(limit)
        above = self._stage1_names(limit + 1)
        self.assertTrue(any(n.endswith("_qi") for n in at), sorted(at)[:5])
        self.assertFalse([n for n in above if n.endswith("_qi")])
        self.assertTrue(above, "no moe_sort stage 1 left above the limit")


class TestA8W4Gfx942LdsLimit(unittest.TestCase):
    """A tile over the 64 KiB gfx942 LDS is refused at compile time and never tuned.

    At K = 7168 a BM 32, TILE_K 256, k_wave 4 `_qi` tile double-buffers A and adds
    its f32 scales: 73728 B; the moe_sort variant is exactly 65536 B."""

    def test_lds_bytes(self):
        from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
            GFX942_LDS_BYTES,
            a8w4_gfx942_stage1_lds_bytes,
        )

        args = (32, 128, 256, 4, 7168)
        self.assertEqual(a8w4_gfx942_stage1_lds_bytes(*args, "bf16"), 73728)
        self.assertEqual(a8w4_gfx942_stage1_lds_bytes(*args, "moe_sort"), 65536)
        self.assertEqual(GFX942_LDS_BYTES, 65536)

    def test_compile_refuses_a_tile_over_the_limit(self):
        from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
            compile_gemm1_a8w4_gfx942,
        )

        with self.assertRaisesRegex(ValueError, "73728 B of LDS"):
            compile_gemm1_a8w4_gfx942(
                32,
                D_HIDDEN=7168,
                D_INTER=512,
                NE=8,
                TILE_N=128,
                TILE_K=256,
                k_wave=4,
                x_layout="bf16",
                rocm_arch="gfx942",
            )

    def test_tuner_skips_tiles_over_the_limit(self):
        names = TestA8W4Gfx942QiTokenLimit._stage1_names(self, 8, model_dim=7168)
        self.assertNotIn("flydsl_moe1_afp8_wfp4_bf16_t32x128x256_g942_kw4_qi", names)
        self.assertIn("flydsl_moe1_afp8_wfp4_bf16_t32x128x256_g942_kw4", names)
        self.assertTrue(any(n.endswith("_qi") for n in names))


class TestA8W4Gfx942MoeSortTileK(unittest.TestCase):
    """The moe_sort x-scale read assumes all blocks of a tile share y // 8, which
    holds for TILE_K 128 and 256 only; other TILE_K must be refused, not mis-read."""

    def test_moe_sort_refuses_tile_k_384_and_512(self):
        from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (
            compile_gemm1_a8w4_gfx942,
        )

        for tk in (384, 512):
            with self.subTest(TILE_K=tk), self.assertRaisesRegex(
                ValueError, "128 or 256"
            ):
                compile_gemm1_a8w4_gfx942(
                    16,
                    D_HIDDEN=3072,
                    D_INTER=512,
                    NE=8,
                    TILE_N=64,
                    TILE_K=tk,
                    x_layout="moe_sort",
                    rocm_arch="gfx942",
                )


class TestA8W4Gfx942ShapeChecksUnderO(unittest.TestCase):
    """The stage-1 shape checks raise under python -O too (asserts would be gone)."""

    def test_bad_tile_n_raises_with_O(self):
        import subprocess

        code = (
            "from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import "
            "compile_gemm1_a8w4_gfx942 as c\n"
            "try:\n"
            "    c(16, D_HIDDEN=3584, D_INTER=384, NE=8, TILE_N=256, TILE_K=128,"
            " rocm_arch='gfx942')\n"
            "except ValueError as e:\n"
            "    print('RAISED', e)\n"
        )
        out = subprocess.run(
            [sys.executable, "-O", "-c", code],
            check=False,
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            timeout=300,
        ).stdout
        self.assertIn("RAISED", out)
        self.assertIn("multiple of TILE_N", out)


if __name__ == "__main__":
    unittest.main()
