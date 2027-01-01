# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
``get_GEMM_A16W16_tuned_config`` returns the tuned row or None, and
``get_GEMM_A16W16_config`` still builds its default on a miss.

Requires torch (importing ``aiter`` pulls it in); it does not need a GPU.

Run:
    python3 -m unittest op_tests.tuning_tests.test_a16w16_tuned_config_lookup -v
"""

import contextlib
import csv
import importlib.util
import json
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

import aiter.tuned_gemm as tuned

GFX, CU_NUM = "gfx942", 304
M, N, K = 32, 256, 1024
BF16 = str(torch.bfloat16)
KEY = (GFX, CU_NUM, M, N, K, False, BF16, BF16, False, False)


def _fake_gfx950_param(m, n, k, kwargs):
    """Stand in for a validated gfx950 param with the real load geometry."""
    from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950_utils import (
        GFX950_DMA_BYTES,
        GFX950_WAVE_SIZE,
    )

    waves = kwargs["m_waves"] * kwargs["n_waves"] * kwargs["k_waves"]
    return SimpleNamespace(
        block_m=kwargs["block_m"],
        block_n=kwargs["block_n"],
        block_k=kwargs["block_k"],
        block_threads=waves * GFX950_WAVE_SIZE,
        async_load_bytes=GFX950_DMA_BYTES,
        in_data_bytes=2,
        use_half_tile_interleaved=kwargs["use_half_tile_interleaved"],
        is_split_k=kwargs["split_k"] > 1,
        use_split_k_workspace=kwargs.get("use_split_k_workspace", False),
        m_waves=kwargs["m_waves"],
        n_waves=kwargs["n_waves"],
        mma_m=16,
        mma_n=16,
    )


@contextlib.contextmanager
def _policy_device(gfx, warp_size):
    """Yield the policy module on a mocked 256-CU device of ``gfx``."""
    import aiter.ops.flydsl.gemm_a16w16_policy as policy

    props = SimpleNamespace(
        gcnArchName="gfx950:sramecc+:xnack-",
        multi_processor_count=256,
        warp_size=warp_size,
        max_threads_per_multi_processor=2048,
    )
    with (
        mock.patch.object(policy, "get_gfx_runtime", lambda: gfx),
        # The small-M policies read the CU count of the process, not props.
        mock.patch.object(policy, "get_cu_num", lambda: 256),
        mock.patch.object(torch.cuda, "current_device", lambda: 0),
        mock.patch.object(torch.cuda, "get_device_properties", lambda _: props),
    ):
        yield policy


@contextlib.contextmanager
def _gfx950_policy():
    """Yield the policy module on a mocked 256-CU gfx950 device."""
    with (
        _policy_device("gfx950", 64) as policy,
        mock.patch(
            "aiter.ops.flydsl.kernels.gemm_a16w16_gfx950."
            "make_gemm_a16w16_param_and_validate",
            _fake_gfx950_param,
        ),
    ):
        yield policy


def _load_hgemm_tuner():
    path = Path(__file__).resolve().parents[2] / "csrc/gemm_a16w16/gemm_a16w16_tune.py"
    spec = importlib.util.spec_from_file_location("_hgemm_tuner_schedule_test", path)
    tuner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tuner)
    return tuner


def _tile(block_m, block_n, stages, split_k, m_waves, n_waves, group_m):
    return {
        "block_m": block_m,
        "block_n": block_n,
        "block_k": 64,
        "stages": stages,
        "split_k": split_k,
        "m_waves": m_waves,
        "n_waves": n_waves,
        "group_m": group_m,
    }


_HTI_256 = {
    "block_m": 256,
    "block_n": 256,
    "block_k": 64,
    "m_waves": 2,
    "n_waves": 4,
    "k_waves": 1,
    "use_half_tile_interleaved": True,
}
# (M, N, K) and the fields of a config that the pruned gfx950 catalog must keep.
_GFX950_KEPT_TILES = (
    ((2079, 6288, 7168), _tile(224, 256, 2, 1, 2, 4, 0)),
    ((576, 20480, 7168), _tile(192, 256, 2, 1, 4, 4, 0)),
    ((4032, 2880, 7168), _tile(192, 256, 2, 1, 4, 4, 0)),
    ((279, 7168, 35840), _tile(320, 192, 2, 5, 4, 2, 0)),
    ((312, 6288, 7168), _tile(320, 192, 2, 7, 4, 4, 0)),
    ((264, 8448, 7168), _tile(320, 192, 2, 4, 4, 4, 0)),
    ((248, 8448, 7168), _tile(256, 256, 2, 7, 4, 2, 0)),
    ((255, 8448, 7168), _tile(256, 256, 2, 7, 2, 4, 0)),
    ((288, 8448, 7168), _tile(320, 192, 2, 4, 4, 4, 0)),
    ((706, 2880, 7168), _tile(256, 256, 2, 7, 4, 2, 0)),
    ((1152, 2112, 7168), _tile(320, 192, 2, 4, 4, 4, 0)),
    ((386, 6288, 7168), _tile(400, 128, 2, 4, 5, 2, 0)),
    ((522, 8448, 7168), _tile(320, 192, 2, 2, 4, 4, 0)),
    ((322, 6288, 7168), _tile(384, 192, 2, 7, 8, 1, 0)),
    ((4033, 2880, 7168), _tile(256, 192, 2, 1, 4, 4, 0)),
    ((5382, 2112, 7168), _tile(256, 192, 2, 1, 4, 4, 0)),
    ((3079, 8448, 7168), _tile(288, 192, 2, 1, 2, 4, 0)),
    ((4609, 3584, 7168), _tile(320, 224, 2, 1, 4, 2, 2)),
    ((5758, 2880, 7168), _tile(320, 224, 2, 1, 4, 2, 16)),
    ((5762, 2880, 7168), _tile(224, 320, 2, 1, 2, 4, 8)),
    ((6136, 2880, 7168), _tile(224, 320, 2, 1, 2, 4, 8)),
    ((1025, 8448, 7168), _tile(224, 192, 3, 1, 2, 6, 0)),
    ((2686, 2880, 7168), _tile(160, 192, 3, 1, 2, 4, 16)),
    ((2689, 3072, 512), _tile(192, 192, 3, 1, 3, 4, 0)),
    ((5381, 3072, 512), _tile(320, 224, 2, 1, 4, 2, 4)),
    ((543, 6288, 7168), _tile(128, 128, 3, 1, 2, 2, 1)),
    ((635, 6288, 7168), _tile(128, 128, 3, 1, 4, 4, 1)),
    # Wide hand-added tiles must not tighten the grid tile limit.
    ((1, 163840, 256), _tile(16, 64, 3, 1, 1, 2, 0)),
    ((13, 163840, 256), _tile(16, 64, 3, 1, 1, 2, 0)),
    # Hand-added tiles survive while their accumulators fit.
    ((322, 7168, 35840), {"block_m": 256, "block_n": 256}),
    # A large M keeps wide tiles for a ragged N.
    ((15360, 2112, 7168), {"block_n": 256}),
    *(((1798, 6288, 7168), {**_HTI_256, "group_m": g}) for g in (0, 1, 2, 4, 8, 16)),
    ((252, 20480, 7168), {**_HTI_256, "split_k": 2, "group_m": 8}),
    (
        (2689, 1536, 7168),
        {**_HTI_256, "block_m": 192, "block_n": 128, "block_k": 128, "group_m": 4},
    ),
)


class TestA16W16TunedConfigLookup(unittest.TestCase):
    def _lookup(
        self, table, shape=(M, N, K), gfx=GFX, cu_num=CU_NUM, *, asm_has_kernel=1
    ):
        tuned.get_GEMM_A16W16_config.cache_clear()
        self.addCleanup(tuned.get_GEMM_A16W16_config.cache_clear)
        with (
            mock.patch.object(tuned, "get_GEMM_A16W16_config_", return_value=table),
            mock.patch.object(tuned, "get_gfx_runtime", return_value=gfx),
            mock.patch.object(tuned, "get_cu_num", return_value=cu_num),
            mock.patch.object(tuned, "get_padded_m", side_effect=lambda m, *_: m),
            mock.patch.object(
                tuned, "gemm_a16w16_asm_has_kernel", return_value=asm_has_kernel
            ),
        ):
            return (
                tuned.get_GEMM_A16W16_tuned_config(*shape, False, BF16, BF16),
                tuned.get_GEMM_A16W16_config(*shape, False, BF16, BF16),
            )

    def test_tuned_row_is_returned(self):
        row = {"libtype": "asm", "solidx": 3, "splitK": 1, "kernelName": "k"}
        tuned_config, config = self._lookup({KEY: row})
        self.assertEqual(tuned_config, row)
        self.assertEqual(config, row)

    def test_asm_row_without_arch_kernels_is_treated_as_missing(self):
        # e.g. the asm module was built without the running arch in GPU_ARCHS
        row = {"libtype": "asm", "solidx": 3, "splitK": 1, "kernelName": "k"}
        tuned_config, config = self._lookup({KEY: row}, asm_has_kernel=0)
        self.assertIsNone(tuned_config)
        self.assertEqual((config["libtype"], config["solidx"]), ("torch", 0))

    def test_missing_row_returns_none_and_keeps_default(self):
        tuned_config, config = self._lookup({})
        self.assertIsNone(tuned_config)
        self.assertEqual((config["libtype"], config["solidx"]), ("torch", 0))

    def test_unusable_flydsl_kernel_is_treated_as_missing(self):
        from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as kernel

        row = {"libtype": "flydsl", "solidx": 0, "kernelName": "not_in_catalog"}
        tuned_config, config = self._lookup({KEY: row})
        self.assertIsNone(tuned_config)
        self.assertEqual(config["libtype"], "torch")

        workspace = {
            **row,
            "kernelName": (
                "flydsl_hgemm_abf16_wbf16_bf16_t320x192x64x2_ks7ws_"
                "w4x4x1_bias0_ktail0_gm0_pft_gfx950"
            ),
        }
        for shape, usable in (
            ((386, 6288, 7168), True),
            ((387, 6288, 7168), False),
            ((386, 6288, 7169), False),
        ):
            key = ("gfx950", 256, *shape, False, BF16, BF16, False, False)
            with (
                self.subTest(shape=shape),
                mock.patch.object(kernel, "get_rocm_arch", return_value="gfx950"),
            ):
                tuned_config, config = self._lookup(
                    {key: workspace}, shape, "gfx950", 256
                )
                self.assertEqual(tuned_config, workspace if usable else None)
                self.assertEqual(config["libtype"], "flydsl" if usable else "torch")


class TestBpreshuffleAsmMissFallsBackToFlydsl(unittest.TestCase):
    """A preshuffled-B default goes to asm only when the asm heuristic has a
    kernel for the running arch; on gfx950 a miss (e.g. a module built without
    gfx950 in GPU_ARCHS) falls back to FlyDSL instead of raising in the launch."""

    N, K = 2048, 1536

    def setUp(self):
        # The fallback asks each FlyDSL kernel's own validator; the full-tile one
        # reads the device arch for its LDS capacity, so pin it to gfx950 here.
        try:
            from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950
        except ImportError:
            self.skipTest("FlyDSL is not importable")
        p = mock.patch.object(gemm_a16w16_gfx950, "get_rocm_arch", lambda: "gfx950")
        p.start()
        self.addCleanup(p.stop)

    def _config(self, M, has_kernel, gfx="gfx950", otype=BF16, bias=False, K=None):
        K = self.K if K is None else K
        calls = []

        def fake_has_kernel(arch, n, bpreshuffle, add_bias):
            calls.append((arch, n, bpreshuffle, add_bias))
            return has_kernel

        for p in (
            mock.patch.object(tuned, "get_GEMM_A16W16_config_", dict),
            mock.patch.object(tuned, "get_padded_m", lambda m, _n, _k, _gl: m),
            mock.patch.object(tuned, "gemm_a16w16_asm_has_kernel", fake_has_kernel),
        ):
            p.start()
            self.addCleanup(p.stop)
        tuned.get_GEMM_A16W16_config.cache_clear()
        self.addCleanup(tuned.get_GEMM_A16W16_config.cache_clear)
        config = tuned.get_GEMM_A16W16_config(
            M, self.N, K, bias, BF16, otype, False, True, gfx, 256
        )
        self.assertEqual(calls, [(gfx, self.N, True, bias)])
        return config

    def _assert_flydsl(self, config, tile, policy):
        self.assertEqual(config["libtype"], "flydsl")
        self.assertIn(f"_{tile}_", config["kernelName"])
        self.assertIn(f"_{policy}_", config["kernelName"])

    def test_asm_kernel_present_keeps_asm(self):
        config = self._config(32, has_kernel=1)
        self.assertEqual((config["libtype"], config["kernelName"]), ("asm", None))

    def test_asm_miss_picks_flydsl_by_m(self):
        tiles = {
            1: "t8x16x64x3",
            8: "t8x16x64x3",
            9: "t16x16x64x3",
            16: "t16x16x64x3",
            17: "t32x16x64x3",
            32: "t32x16x64x3",
            33: "t128x128x64x4",
            256: "t128x128x64x4",
        }
        for M, tile in tiles.items():
            with self.subTest(M=M):
                config = self._config(M, has_kernel=0)
                self._assert_flydsl(config, tile, "psk" if M <= 32 else "pft")

    def test_every_fallback_name_parses(self):
        kernels = tuned._get_flydsl_gemm_kernels()
        for name in tuned._FLYDSL_BPRESHUFFLE_FALLBACK:
            with self.subTest(name=name):
                self.assertIsNotNone(kernels.get_flydsl_hgemm_kernel_params(name))

    def test_asm_miss_checks_k_against_each_kernel(self):
        # psk needs K % 256 == 0; the 4-stage pft needs K >= 3 * 64 and the
        # 2-stage pft K >= 64, so every K % 64 == 0 still finds a kernel.
        # (M, K): (unbiased pick, biased pick) -- a bias never takes psk.
        pft4, pft2 = ("t128x128x64x4", "pft"), ("t128x128x64x2", "pft")
        cases = {
            (8, 320): (pft4, pft4),
            (32, 320): (pft4, pft4),
            (8, 512): (("t8x16x64x3", "psk"), pft4),
            (8, 128): (pft2, pft2),
            (33, 128): (pft2, pft2),
            (256, 64): (pft2, pft2),
            (33, 192): (pft4, pft4),
        }
        for (M, K), picks in cases.items():
            for bias, (tile, policy) in zip((False, True), picks):
                with self.subTest(M=M, K=K, bias=bias):
                    config = self._config(M, has_kernel=0, K=K, bias=bias)
                    self._assert_flydsl(config, tile, policy)

    def test_bias_never_takes_a_skinny_kernel(self):
        # A skinny kernel rounds to bf16 before `flydsl_gemm` adds the bias, so
        # a bias cancelling most of the product loses the result: A row
        # [256, 1, 0, ..] . B row [1, 1, 0, ..] + bias -256 is 1, but
        # bf16(257) + (-256) = 0. The full-tile kernel adds the bias to the fp32
        # accumulator, as asm does. Every M a skinny kernel would serve unbiased
        # (K=1536 and the K=512 of that case) goes to pft with a bias.
        bf16 = torch.bfloat16
        self.assertEqual(
            (torch.tensor(257.0).to(bf16) + torch.tensor(-256.0, dtype=bf16)).item(),
            0.0,
        )
        for K in (512, self.K):
            for M in (1, 8, 9, 16, 17, 32):
                with self.subTest(M=M, K=K):
                    self.assertIn(
                        "_psk_", self._config(M, has_kernel=0, K=K)["kernelName"]
                    )
                    config = self._config(M, has_kernel=0, K=K, bias=True)
                    self._assert_flydsl(config, "t128x128x64x4", "pft")

    def test_asm_miss_without_flydsl_route_raises(self):
        # fp32 output, another arch, or no FlyDSL: nothing can take a
        # preshuffled B, so the miss is reported at selection time.
        with self.assertRaisesRegex(AssertionError, "no bf16gemm kernel"):
            self._config(32, has_kernel=0, otype=str(torch.float32))
        with self.assertRaisesRegex(AssertionError, "no bf16gemm kernel"):
            self._config(32, has_kernel=0, gfx="gfx1250")

        def no_flydsl():
            raise ImportError("flydsl")

        with (
            mock.patch.object(tuned, "_get_flydsl_gemm_kernels", no_flydsl),
            self.assertRaisesRegex(AssertionError, "no bf16gemm kernel"),
        ):
            self._config(32, has_kernel=0)


class TestGfx1250StrictOpusRow(unittest.TestCase):
    """A gfx1250-strict device reuses gfx1250 rows, but OPUS dispatch keeps
    the strict id, so a row is only usable if that dispatch accepts it."""

    CU = 96
    SHAPE = (4, 2112, 7168)
    KID, SPLIT_K = 0, 5

    def setUp(self):
        if tuned._opus_launch is None:
            self.skipTest("OPUS is not importable")
        from csrc.opus_gemm.opus_gemm_common import get_kernel_instance

        instance = get_kernel_instance("gfx1250", "a16w16", self.KID, cu_num=self.CU)
        row = {
            "libtype": "opus",
            "solidx": self.KID,
            "splitK": self.SPLIT_K,
            "kernelName": instance.name,
        }
        key = ("gfx1250", self.CU, *self.SHAPE, False, BF16, BF16, False, False)
        for p in (
            mock.patch.object(tuned, "get_GEMM_A16W16_config_", lambda: {key: row}),
            mock.patch.object(tuned, "get_padded_m", lambda m, _n, _k, _gl: m),
        ):
            p.start()
            self.addCleanup(p.stop)
        tuned.get_GEMM_A16W16_config.cache_clear()
        self.addCleanup(tuned.get_GEMM_A16W16_config.cache_clear)

    def _lookup(self, gfx):
        args = (*self.SHAPE, False, BF16, BF16, False, False, gfx, self.CU)
        return (
            tuned.get_GEMM_A16W16_tuned_config(*args),
            tuned.get_GEMM_A16W16_config(*args),
        )

    def test_base_id_selects_the_opus_row(self):
        tuned_config, _ = self._lookup("gfx1250")
        self.assertEqual(
            (tuned_config["libtype"], tuned_config["solidx"]), ("opus", self.KID)
        )

    def test_strict_id_skips_a_row_its_dispatch_rejects(self):
        from aiter.ops.opus import dispatch
        from csrc.opus_gemm.opus_gemm_common import KernelKey

        with self.assertRaises(ValueError):
            dispatch._resolve_contract(
                KernelKey("a16w16", "gfx1250-strict", self.CU, self.KID),
                torch.bfloat16,
                torch.bfloat16,
                torch.bfloat16,
                "plain",
                False,
                False,
                False,
                False,
                self.SPLIT_K,
            )
        tuned_config, config = self._lookup("gfx1250-strict")
        self.assertIsNone(tuned_config)
        self.assertEqual(config["libtype"], "triton")


class TestGfx1250StrictTdmRow(unittest.TestCase):
    """A gfx1250-strict runtime borrows gfx1250 rows. TDM has no strict kernel,
    so the lookup skips a TDM row there instead of letting it raise at launch."""

    CU = 256
    SHAPE = (128, 128, 768)
    NAME = (
        "flydsl_hgemm_abf16_wbf16_bf16_t128x128x128x2_ks3_w2x2x1_"
        "bias0_ktail0_gm0_ptdm_gfx1250"
    )

    def _lookup(self, gfx):
        key = ("gfx1250", self.CU, *self.SHAPE, False, BF16, BF16, False, False)
        row = {"libtype": "flydsl", "solidx": 0, "splitK": 3, "kernelName": self.NAME}
        for p in (
            mock.patch.object(tuned, "get_GEMM_A16W16_config_", lambda: {key: row}),
            mock.patch.object(tuned, "get_padded_m", lambda m, _n, _k, _gl: m),
        ):
            p.start()
            self.addCleanup(p.stop)
        tuned.get_GEMM_A16W16_config.cache_clear()
        self.addCleanup(tuned.get_GEMM_A16W16_config.cache_clear)
        args = (*self.SHAPE, False, BF16, BF16, False, False, gfx, self.CU)
        return (
            tuned.get_GEMM_A16W16_tuned_config(*args),
            tuned.get_GEMM_A16W16_config(*args),
        )

    def test_base_runtime_selects_the_tdm_row(self):
        tuned_config, config = self._lookup("gfx1250")
        self.assertEqual(tuned_config["kernelName"], self.NAME)
        self.assertEqual(config["libtype"], "flydsl")

    def test_strict_runtime_skips_the_tdm_row(self):
        tuned_config, config = self._lookup("gfx1250-strict")
        self.assertIsNone(tuned_config)
        self.assertNotEqual(config["libtype"], "flydsl")


class TestOpusRowOperandLayout(unittest.TestCase):
    """The OPUS launcher only reads K-contiguous A/B, so other layouts take the
    backend the GEMM would use without the OPUS row (Triton on gfx1250)."""

    M, N, K = 16, 4096, 512

    def _backend_for(self, A, B):
        opus_row = {"libtype": "opus", "solidx": 710, "splitK": 0, "kernelName": ""}
        calls = []

        def backend(name):
            def run(inp, weights, *args, **kwargs):
                calls.append(name)
                return torch.zeros(inp.shape[0], weights.shape[0], dtype=inp.dtype)

            return run

        with (
            mock.patch.object(tuned, "get_GEMM_A16W16_config", lambda **_: opus_row),
            mock.patch(
                "aiter.ops.opus._arch._device_arch_and_cu",
                lambda _device: ("gfx1250", 96),
            ),
            mock.patch.dict(
                tuned.solMap, {name: backend(name) for name in ("opus", "triton")}
            ),
        ):
            tuned._gemm_a16w16(A, B)
        return calls

    def _launcher_accepts(self, A, B):
        from aiter.ops.opus.gemm_op_a16w16 import _check_a16w16_launch_layout

        Y = torch.empty(1, A.shape[0], B.shape[0], dtype=A.dtype)
        try:
            _check_a16w16_launch_layout(A.unsqueeze(0), B.unsqueeze(0), Y)
        except NotImplementedError:
            return False
        return True

    def test_backend_matches_the_launcher_layout_contract(self):
        A = torch.randn(self.M, self.K, dtype=torch.bfloat16)
        W = torch.randn(self.N, self.K, dtype=torch.bfloat16)
        wide = torch.randn(self.M, 2 * self.K, dtype=torch.bfloat16)
        cases = {
            "contiguous": (A, W, "opus"),
            "A with padded rows": (wide[:, : self.K], W, "opus"),
            "B transposed": (A, W.t().contiguous().t(), "triton"),
            "A transposed": (A.t().contiguous().t(), W, "triton"),
        }
        for name, (a, b, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(self._launcher_accepts(a, b), expected == "opus")
                self.assertEqual(self._backend_for(a, b), [expected])


class TestGfx1250FlydslCandidates(unittest.TestCase):
    """GemmA16W16Tuner's FlyDSL candidates on gfx1250, with the device mocked."""

    def test_candidates_fit_the_gfx1250_kernel_and_round_trip(self):

        from aiter.ops.flydsl.gemm_kernels import (
            flydsl_hgemm_kernel_name,
            get_flydsl_hgemm_kernel_params,
        )

        with _policy_device("gfx1250", 32) as policy:
            for m, n, k in ((1, 640, 2880), (2048, 5120, 2880), (8192, 6144, 7168)):
                configs = policy.get_flydsl_a16w16_configs(
                    m, n, k, torch.bfloat16, torch.bfloat16, False
                )
                self.assertTrue(configs, (m, n, k))
                for config in configs:
                    self.assertEqual(config["k_waves"], 1)
                    lds = (
                        max(
                            config["stages"]
                            * (config["block_m"] + config["block_n"])
                            * (config["block_k"] + 8),
                            config["block_m"]
                            * (
                                config["block_n"]
                                + (8 if config.get("interleave", False) else 0)
                            ),
                        )
                        * 2
                    )
                    if config.get("policy") not in ("tdm", "tdmi"):
                        lds = policy.gfx1250_lds_bytes(
                            config["block_m"],
                            config["block_n"],
                            config["block_k"],
                            config["stages"],
                            config["split_k"],
                        )
                    self.assertLessEqual(lds, 320 * 1024)
                    k_tiles = -(-(k // config["split_k"]) // config["block_k"])
                    self.assertGreaterEqual(k_tiles, config["stages"] - 1)
                    for target_gfx in ("gfx1250",):
                        name = flydsl_hgemm_kernel_name(
                            dtype=torch.bfloat16,
                            out_dtype=torch.bfloat16,
                            config=config,
                            has_bias=False,
                            target_gfx=target_gfx,
                        )
                        params = get_flydsl_hgemm_kernel_params(name)
                        self.assertEqual(
                            {key: params[key] for key in config}, config, name
                        )
                        self.assertEqual(params["target_gfx"], target_gfx)

    def test_gfx1250_catalog_keeps_tdm_and_original_ft_ht(self):

        from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm_kernel_name

        with _policy_device("gfx1250", 32) as policy:
            for m in (6, 12, 18, 24, 30, 36, 42, 48, 72, 96, 128, 144):
                configs = policy.get_flydsl_a16w16_configs(
                    m,
                    32,
                    5120,
                    torch.bfloat16,
                    torch.bfloat16,
                    False,
                )

                def names(cs):
                    return {
                        flydsl_hgemm_kernel_name(
                            dtype="bf16",
                            out_dtype="bf16",
                            config=c,
                            has_bias=False,
                            target_gfx="gfx1250",
                        )
                        for c in cs
                    }

                original = policy._gfx1250_configs(m, 32, 5120)
                tdm = policy._gfx1250_tdm_configs(m, 32, 5120, torch.bfloat16)
                self.assertEqual(names(configs), names(original) | names(tdm))
                self.assertEqual(len(names(configs)), len(configs))
                self.assertFalse(any("policy" in c for c in original))
                self.assertLessEqual({c["policy"] for c in tdm}, {"tdm", "tdmi"})
                if m == 6:
                    # One row of each backend that the DSV4.1 table has used
                    # for this shape.
                    prefix = "flydsl_hgemm_abf16_wbf16_bf16_"
                    suffix = "_w1x1x1_bias0_ktail0_gm0_"
                    self.assertIn(
                        f"{prefix}t16x16x256x5_ks5{suffix}pht_gfx1250", names(configs)
                    )
                    self.assertIn(
                        f"{prefix}t16x16x128x6_ks8{suffix}ptdm_gfx1250", names(configs)
                    )


class TestGfx1250DefaultDispatch(unittest.TestCase):
    """gfx1250 shapes without a tuned row: Triton where the (N, K) has its own config, else FlyDSL where it beats
    Triton's default config and can write C, else Triton's default config.
    """

    def _mock_device(self, gfx, cu_num):
        from aiter.ops.triton.utils._triton import arch_info

        patches = [
            mock.patch.object(tuned, "get_GEMM_A16W16_config_", dict),
            mock.patch.object(tuned, "get_gfx_runtime", lambda: gfx),
            mock.patch.object(tuned, "get_cu_num", lambda: cu_num),
            mock.patch.object(tuned, "get_padded_m", lambda m_, _n, _k, _gl: m_),
            mock.patch.object(arch_info, "get_arch", lambda: gfx),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        tuned.get_GEMM_A16W16_config.cache_clear()
        self.addCleanup(tuned.get_GEMM_A16W16_config.cache_clear)

    def _default(
        self, m, n, k, dtype=BF16, otype=BF16, bias=False, gfx="gfx1250", cu_num=256
    ):
        self._mock_device(gfx, cu_num)
        return tuned.get_GEMM_A16W16_config(m, n, k, bias, dtype, otype)

    def test_mm_checks_layout_and_bias_on_each_call(self):
        self._mock_device("gfx1250", 256)
        m, n, k = 512, 4096, 512
        x = torch.empty(m, k, dtype=torch.bfloat16, device="cpu")
        w = x.new_empty((n, k))
        dense = x.new_empty((m, n))
        wide = x.new_empty((m, 2 * n))
        bf16_bias = x.new_empty((n,))
        fp32_bias = x.new_empty((n,), dtype=torch.float32)
        calls = []

        def record(*args, config, out):
            calls.append(config["libtype"])
            return dense if out is None else out

        with (
            mock.patch(
                "aiter.ops.opus._arch._device_arch_and_cu",
                return_value=("gfx1250", 256),
            ),
            mock.patch.object(
                tuned, "_gfx1250_gluon_a16w16_has_config", return_value=False
            ),
            mock.patch.dict(tuned.solMap, flydsl=record, triton=record),
        ):
            # Keep the cache warm across calls with the same shape and bias flag.
            for out, bias, expected in (
                (dense, None, "flydsl"),
                (x.new_empty((n, m)).T, None, "triton"),
                (wide[:, ::2], None, "triton"),
                (wide[:, :n], None, "triton"),
                (None, None, "flydsl"),
                (None, fp32_bias, "triton"),
                (dense, bf16_bias, "flydsl"),
                (dense, fp32_bias, "triton"),
                (None, bf16_bias, "flydsl"),
            ):
                with self.subTest(
                    strides=None if out is None else out.stride(),
                    bias=None if bias is None else bias.dtype,
                ):
                    calls.clear()
                    tuned.tgemm.mm(x, w, bias, out=out)
                    self.assertEqual(calls, [expected])

            # The same kernel named by a tuned row still wins over the default.
            row = tuned.get_GEMM_A16W16_config(m, n, k, True, BF16, BF16)
            key = ("gfx1250", 256, m, n, k, True, BF16, BF16, False, False)
            tuned.get_GEMM_A16W16_config.cache_clear()
            with mock.patch.object(
                tuned, "get_GEMM_A16W16_config_", lambda: {key: row}
            ):
                calls.clear()
                tuned.tgemm.mm(x, w, fp32_bias, out=wide[:, :n])
                self.assertEqual(calls, ["flydsl"])

    def test_large_shapes_take_flydsl(self):
        for m, tile in (
            (512, "_t128x128x64x4_"),
            (1024, "_t256x128x64x4_"),
            (4097, "_t256x128x64x4_"),
        ):
            config = self._default(m, 4096, 4096)
            self.assertEqual(config["libtype"], "flydsl")
            self.assertIn(tile, config["kernelName"])
            params = tuned._get_flydsl_gemm_kernels().get_flydsl_hgemm_kernel_params(
                config["kernelName"]
            )
            self.assertIsNotNone(params, config["kernelName"])

    def test_only_the_measured_device_takes_flydsl(self):
        # The limits were measured on a 256-CU gfx1250 B0; gfx1250-strict and other CU counts keep Triton.
        self.assertEqual(self._default(8192, 4096, 4096)["libtype"], "flydsl")
        self.assertEqual(
            self._default(8192, 4096, 4096, gfx="gfx1250-strict")["libtype"], "triton"
        )
        self.assertEqual(
            self._default(8192, 4096, 4096, cu_num=96)["libtype"], "triton"
        )

    def test_triton_default_buckets_are_the_measured_ones(self):
        # The M limits of the FlyDSL default were measured against these buckets. When a retune changes them, run
        # op_tests/op_benchmarks/flydsl/bench_gfx1250_bf16_default.py again and update the limits and this table.
        def bucket(block_m, block_n, block_k, buffers, waves_per_eu):
            return {
                "BLOCK_M": block_m,
                "BLOCK_N": block_n,
                "BLOCK_K": block_k,
                "NUM_BUFFERS": buffers,
                "num_warps": 4,
                "kernel_type": "bandwidth_bound",
                "waves_per_eu": waves_per_eu,
                "REGISTER_STORE": 0,
            }

        measured = {
            "M_LEQ_512": bucket(64, 64, 128, 4, 0),
            "M_LEQ_1024": bucket(64, 64, 256, 4, 0),
            "M_LEQ_2048": bucket(128, 128, 128, 4, 0),
            "M_LEQ_4096": bucket(128, 128, 64, 6, 1),
            "M_LEQ_8192": bucket(128, 128, 64, 4, 4),
            "any": bucket(128, 128, 64, 4, 4),
        }
        path = Path(tuned.__file__).parent / (
            "ops/triton/configs/gfx1250/gluon/gemm/gemm_a16w16/DEFAULT.json"
        )
        buckets = json.loads(path.read_text())
        self.assertEqual({key: buckets.get(key) for key in measured}, measured)

    def test_other_shapes_stay_on_triton(self):
        fp16 = str(torch.float16)
        cases = [
            (256, 4096, 4096, BF16),  # M below 512
            (1025, 4096, 4096, BF16),  # 1024 < M <= 4096
            (4096, 4096, 4096, BF16),
            (8192, 2048, 4096, BF16),  # N below 4096
            (8192, 4096, 256, BF16),  # K below 512
            (8192, 5120, 5120, BF16),  # Triton has a gfx1250 config for this (N, K)
            (8192, 4096, 4096, fp16),
        ]
        for m, n, k, dtype in cases:
            config = self._default(m, n, k, dtype, dtype)
            self.assertEqual(config["libtype"], "triton", (m, n, k, dtype))

    def test_outputs_past_the_flydsl_offsets_stay_on_triton(self):
        fp32 = str(torch.float32)
        # The last 256-row tile of C must end below byte 2^32: 14081 rows of 151936 pad to 14336.
        cases = [
            (14080, 151936, 4096, BF16, "flydsl"),
            (14081, 151936, 4096, BF16, "triton"),
            (14134, 151936, 4096, BF16, "triton"),  # C itself is below 2^32
            (16384, 151936, 4096, BF16, "triton"),
            (21248, 50016, 6144, fp32, "flydsl"),
            (21249, 50016, 6144, fp32, "triton"),
        ]
        for m, n, k, otype, libtype in cases:
            config = self._default(m, n, k, otype=otype)
            self.assertEqual(config["libtype"], libtype, (m, n, k, otype))

    def test_outputs_past_byte_2_31_keep_the_backend(self):
        fp16, fp32 = str(torch.float16), str(torch.float32)
        # C passes byte 2^31 at 7068 rows of 151936 x 2 bytes and at 3534 rows x 4 bytes; the backend does not change there.
        cases = [
            (7067, 151936, 4096, fp16, fp16, False, "triton"),
            (7068, 151936, 4096, fp16, fp16, False, "triton"),
            (7068, 151936, 4096, BF16, fp16, False, "triton"),
            (7068, 151936, 256, BF16, BF16, False, "triton"),  # K below 512
            (3533, 151936, 4096, BF16, fp32, False, "triton"),  # 1024 < M <= 4096
            (3534, 151936, 4096, BF16, fp32, False, "triton"),
            (7067, 151936, 4096, BF16, BF16, False, "flydsl"),
            (7068, 151936, 4096, BF16, BF16, False, "flydsl"),
            (8192, 151936, 4096, BF16, fp32, True, "triton"),  # bias with FP32 output
        ]
        for m, n, k, dtype, otype, bias, libtype in cases:
            config = self._default(m, n, k, dtype, otype, bias)
            self.assertEqual(config["libtype"], libtype, (m, n, k, dtype, otype, bias))

    def test_bias_with_fp32_output_stays_on_triton(self):
        fp32 = str(torch.float32)
        self.assertEqual(
            self._default(8192, 4096, 4096, otype=fp32, bias=True)["libtype"], "triton"
        )
        self.assertEqual(
            self._default(8192, 4096, 4096, otype=fp32)["libtype"], "flydsl"
        )
        self.assertEqual(
            self._default(8192, 4096, 4096, bias=True)["libtype"], "flydsl"
        )


class TestTdmPolicyContract(unittest.TestCase):
    def test_tdm_names_round_trip_and_removed_names_map(self):
        from aiter.ops.flydsl.gemm_kernels import (
            TDM_POLICIES,
            flydsl_hgemm_kernel_name,
            get_flydsl_hgemm_kernel_params,
        )

        self.assertEqual(TDM_POLICIES, {"tdm": False, "tdmi": True})
        config = {
            "block_m": 128,
            "block_n": 128,
            "block_k": 128,
            "stages": 2,
            "split_k": 3,
            "m_waves": 2,
            "n_waves": 2,
            "k_waves": 1,
            "group_m": 0,
        }
        names = []
        for dtype in (torch.bfloat16, torch.float16):

            def build(policy, dtype=dtype, **extra):
                return flydsl_hgemm_kernel_name(
                    dtype=dtype,
                    out_dtype=dtype,
                    config=dict(config, policy=policy, **extra),
                    has_bias=True,
                    target_gfx="gfx1250",
                )

            for policy, interleave in TDM_POLICIES.items():
                name = build(policy)
                self.assertTrue(name.endswith(f"_gm0_p{policy}_gfx1250"), name)
                names.append(name)
                parsed = get_flydsl_hgemm_kernel_params(name)
                self.assertEqual(parsed["policy"], policy)
                self.assertEqual(parsed["interleave"], interleave)
                for invalid in (
                    name.replace("gfx1250", "gfx950"),
                    name.replace("_w2x2x1_", "_w2x2x2_"),
                    name.replace("x128x2_ks", "x128x1_ks"),
                ):
                    self.assertIsNone(get_flydsl_hgemm_kernel_params(invalid))
                with self.assertRaises(ValueError):
                    build(policy, interleave=not interleave)
                # The removed atomic spellings are never emitted, but a row
                # that still carries one runs the same schedule.
                removed = policy + "a"
                with self.assertRaises(ValueError):
                    build(removed)
                parsed = get_flydsl_hgemm_kernel_params(
                    name.replace(f"_p{policy}_", f"_p{removed}_")
                )
                self.assertEqual(parsed["policy"], policy)
                self.assertEqual(parsed["interleave"], interleave)
        self.assertEqual(len(names), len(set(names)))

    def test_examples_large_policy_and_single_cluster_reduction(self):

        with _policy_device("gfx1250", 32) as policy:
            for dtype in (torch.bfloat16, torch.float16):
                large = policy._gfx1250_tdm_configs(4096, 4096, 4096, dtype)
                self.assertEqual(len(large), 2)
                for c in large:
                    self.assertEqual(
                        (
                            c["block_m"],
                            c["block_n"],
                            c["block_k"],
                            c["stages"],
                            c["m_waves"],
                            c["n_waves"],
                            c["split_k"],
                            c["interleave"],
                        ),
                        (256, 256, 128, 2, 2, 2, 1, True),
                    )
                self.assertEqual({c["group_m"] for c in large}, {0, 4})
                small = policy._gfx1250_tdm_configs(32, 32, 256, dtype)
                self.assertTrue(small)
                self.assertTrue(
                    all(
                        c["policy"] == ("tdmi" if c["interleave"] else "tdm")
                        for c in small
                    )
                )
                self.assertEqual(
                    len(small), len({tuple(sorted(c.items())) for c in small})
                )
            configs = policy._gfx1250_tdm_configs(128, 128, 768, torch.bfloat16)
            self.assertTrue(any(c["interleave"] for c in configs))
            self.assertTrue(
                all(
                    not c["interleave"]
                    or (c["m_waves"], c["n_waves"]) not in ((2, 4), (4, 2), (4, 4))
                    for c in configs
                )
            )
            odd = policy._gfx1250_tdm_configs(128, 139, 768, torch.bfloat16)
            self.assertTrue(odd)
            self.assertTrue(all(c["policy"] in ("tdm", "tdmi") for c in odd))

    def test_tdm_policy_forwarded_by_tuner_and_production(self):
        import aiter.ops.flydsl.gemm_kernels as kernels
        import aiter.tuned_gemm as tuned

        tuner = _load_hgemm_tuner()
        a = torch.empty((128, 768), dtype=torch.bfloat16)
        w = torch.empty((128, 768), dtype=a.dtype)
        out = torch.empty((128, 128), dtype=a.dtype)
        for policy in ("tdm", "tdmi"):
            cfg = {
                "block_m": 128,
                "block_n": 128,
                "block_k": 128,
                "stages": 2,
                "split_k": 3,
                "m_waves": 2,
                "n_waves": 2,
                "k_waves": 1,
                "group_m": 0,
                "policy": policy,
                "interleave": policy == "tdmi",
                "use_half_tile_interleaved": False,
            }
            with mock.patch.object(tuner, "flydsl_hgemm", return_value=out) as launch:
                actual = tuner.run_flydsl_gemm_bf16(
                    a, w, out, otype=a.dtype, config=cfg
                )
                self.assertIs(actual, out)
                self.assertEqual(launch.call_args.kwargs["policy"], policy)
            name = kernels.flydsl_hgemm_kernel_name(
                dtype=a.dtype,
                out_dtype=a.dtype,
                config=cfg,
                has_bias=False,
                target_gfx="gfx1250",
            )
            with mock.patch.object(kernels, "flydsl_hgemm", return_value=out) as launch:
                actual = tuned.flydsl_gemm(
                    a, w, 0, otype=a.dtype, out=out, config={"kernelName": name}
                )
                self.assertIs(actual, out)
                self.assertEqual(launch.call_args.kwargs["policy"], policy)


class TestGfx950FlydslMemoryCandidates(unittest.TestCase):
    """Keep wide decode panels and the existing skinny backend in the catalog."""

    def test_band_names_and_shape_boundaries(self):
        from aiter.ops.flydsl.gemm_a16w16_band import band_stream_config
        from aiter.ops.flydsl.gemm_kernels import (
            flydsl_hgemm_kernel_name,
            get_flydsl_hgemm_kernel_params,
        )

        for m in (1, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 128):
            config = band_stream_config(m, 18432, 1536)
            self.assertIsNotNone(config)
            name = flydsl_hgemm_kernel_name(
                dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
                config=config,
                has_bias=False,
                target_gfx="gfx950",
            )
            parsed = get_flydsl_hgemm_kernel_params(name)
            self.assertEqual({key: parsed[key] for key in config}, config)
            for invalid in (
                name.replace("_ks1_", "_ks2_"),
                name.replace("_bias0_", "_bias1_"),
                name.replace("_bnt_", "_"),
                name.replace("gfx950", "gfx1250"),
            ):
                self.assertIsNone(get_flydsl_hgemm_kernel_params(invalid), invalid)
        for m, n, k in (
            (0, 18432, 1536),
            (129, 18432, 1536),
            (16, 18440, 1536),
            (16, 18432, 1664),
        ):
            self.assertIsNone(band_stream_config(m, n, k))

    def test_wide_panel_and_skinny_round_trip(self):
        import aiter.ops.flydsl.gemm_a16w16_policy as policy
        from aiter.ops.flydsl.gemm_kernels import (
            flydsl_hgemm_kernel_name,
            get_flydsl_hgemm_kernel_params,
        )

        wide = {
            "block_m": 128,
            "block_n": 96,
            "block_k": 64,
            "stages": 4,
            "split_k": 1,
            "m_waves": 4,
            "n_waves": 1,
            "k_waves": 1,
            "group_m": 0,
            "use_half_tile_interleaved": False,
        }
        hti_split_k = {**wide, "split_k": 2, "use_half_tile_interleaved": True}
        with (
            mock.patch.object(policy, "get_gfx_runtime", return_value="gfx950"),
            mock.patch.object(
                policy.itertools,
                "product",
                side_effect=[
                    [
                        tuple(wide.values()),
                        tuple({**wide, "block_n": 80}.values()),
                        tuple(hti_split_k.values()),
                    ],
                    [(24, 64, 4, 2)],
                ],
            ),
            mock.patch.object(
                policy.GemmConfigPruner, "prune", side_effect=lambda configs: configs
            ),
            mock.patch.object(policy.torch.cuda, "current_device", return_value=0),
            mock.patch.object(
                policy.torch.cuda, "get_device_properties", return_value=None
            ),
            mock.patch(
                "aiter.ops.flydsl.kernels.gemm_a16w16_gfx950."
                "make_gemm_a16w16_param_and_validate",
                _fake_gfx950_param,
            ),
            mock.patch.object(policy, "skinny_config_error", return_value=None),
            mock.patch.object(policy, "band_stream_config", return_value=None),
            mock.patch.object(policy, "get_flydsl_ring_configs", return_value=[]),
        ):
            configs = policy.get_flydsl_a16w16_configs(
                112, 18432, 1536, torch.bfloat16, torch.bfloat16, False
            )
        self.assertEqual(configs[0], wide)
        # The fixed tile families are only removed by the real pruner.
        derived = [
            config
            for config in configs
            if config.get("policy") == "sk"
            or (config["block_m"], config["block_n"]) == (128, 96)
        ]
        self.assertEqual(len(derived), 8)
        copied = {
            (config["block_m"], config["block_n"])
            for config in configs
            if "k_stagger" in config
        }
        self.assertEqual(copied, {(128, 96)})
        self.assertIn({**wide, "block_n": 80}, configs)
        self.assertFalse(
            any(
                config.get("use_half_tile_interleaved")
                and config["split_k"] > 1
                and not config.get("use_split_k_workspace")
                for config in configs
            )
        )
        self.assertTrue(
            any(
                config.get("use_half_tile_interleaved")
                and config["split_k"] > 1
                and config.get("use_split_k_workspace")
                for config in configs
            )
        )
        self.assertEqual(configs[-1]["policy"], "sk")
        self.assertNotIn("k_stagger", configs[-1])
        self.assertNotIn("b_non_temporal", configs[-1])
        for config in configs:
            name = flydsl_hgemm_kernel_name(
                dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
                config=config,
                has_bias=False,
                target_gfx="gfx950",
            )
            parsed = get_flydsl_hgemm_kernel_params(name)
            self.assertEqual({key: parsed[key] for key in config}, config)


class TestGfx950FlydslCandidates(unittest.TestCase):
    def test_internal_kernel_name_separates_code_changing_fields(self):
        from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as kernel

        bf16 = kernel.GEMM_A16W16_DTYPE_BF16

        with mock.patch.object(kernel, "get_rocm_arch", return_value="gfx950"):
            atomic = kernel.make_gemm_a16w16_gfx950_param(
                bf16, bf16, split_k=4, **_HTI_256
            )
            workspace = kernel.make_gemm_a16w16_gfx950_param(
                bf16, bf16, split_k=4, use_split_k_workspace=True, **_HTI_256
            )
        atomic_name = kernel.make_gemm_a16w16_gfx950_kernel_name(atomic)
        workspace_name = kernel.make_gemm_a16w16_gfx950_kernel_name(workspace)
        self.assertNotEqual(atomic_name, workspace_name)
        self.assertNotIn("_skws", atomic_name)
        self.assertIn("_skws", workspace_name)
        self.assertTrue(atomic_name.endswith("_phti"))
        self.assertTrue(workspace_name.endswith("_phti"))

    def test_aot_specialization_key_separates_reduction_and_device(self):
        from aiter.aot.flydsl.aot_cache import aot_cache_mode
        from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as kernel
        from aiter.ops.flydsl.kernels import tensor_shim

        with (
            mock.patch.object(kernel, "get_rocm_arch", return_value="gfx950"),
            mock.patch.object(
                torch.cuda, "stream", return_value=contextlib.nullcontext()
            ),
            mock.patch.object(kernel, "get_split_k_buffers", return_value=(None, None)),
            mock.patch.object(
                kernel, "_dynamic_tensor_arg", side_effect=lambda t, _: t
            ),
            mock.patch.object(tensor_shim, "ptr_arg", side_effect=lambda t: t),
            mock.patch.object(kernel, "_run_compiled") as launch,
        ):
            for device, workspace in (("cpu", False), ("cpu", True), ("meta", True)):
                device = torch.device(device)
                a = torch.empty((16, 512), device=device, dtype=torch.bfloat16)
                b = torch.empty((256, 512), device=device, dtype=a.dtype).t()
                kernel.gemm_a16w16(
                    a,
                    b,
                    user_kwargs={"split_k": 4, "use_split_k_workspace": workspace},
                    stream=mock.Mock(cuda_stream=0),
                )
                calls = launch.call_args_list
                self.assertEqual(len(calls), 1 + workspace)
                items, actual_device = calls[0].kwargs["specialization_key"]
                self.assertEqual(dict(items)["use_split_k_workspace"], workspace)
                self.assertEqual(actual_device, device)
                if workspace:
                    self.assertEqual(calls[1].kwargs["specialization_key"], (device,))
                launch.reset_mock()

            for m, n, k, block_n, block_k, hti in (
                (128, 128, 128, 128, 32, False),
                (64, 100, 256, 64, 64, True),
                (128, 256, 256, 256, 64, True),
            ):
                with self.subTest(m=m, n=n, k=k, block_k=block_k, hti=hti):
                    a = torch.empty((m, k), device="cpu", dtype=torch.bfloat16)
                    b = torch.empty((n, k), device="cpu", dtype=a.dtype).t()
                    with self.assertRaisesRegex(ValueError, "workspace shape/config"):
                        kernel.gemm_a16w16(
                            a,
                            b,
                            user_kwargs={
                                **_tile(m, block_n, 2, 2, 2, 2, 0),
                                "block_k": block_k,
                                "use_half_tile_interleaved": hti,
                                "use_split_k_workspace": True,
                            },
                            stream=mock.Mock(cuda_stream=0),
                        )
                    launch.assert_not_called()

        binding = getattr(kernel.gemm_a16w16_gfx950, "_aiter_aot", None)
        if aot_cache_mode() == "0":
            self.assertIsNone(binding)
        else:
            self.assertIsNotNone(binding)
            self.assertEqual(binding.key, ())
            self.assertEqual(binding.cache.name, "gemm_a16w16_gfx950")

        # The workspace reduction has its own cache, one launcher per split_k.
        reduce = kernel._split_k_reduce_launcher
        self.assertEqual(reduce.aot_cache.name, "gemm_a16w16_splitk_reduce_gfx950")
        self.assertIs(reduce.lazy(4), reduce.lazy(4))
        self.assertIsNot(reduce.lazy(4), reduce.lazy(5))

    def test_catalog_safety_boundaries(self):
        from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as kernel

        base = SimpleNamespace(
            use_half_tile_interleaved=False,
            is_split_k=False,
            use_split_k_workspace=False,
            block_m=128,
            block_n=128,
            block_k=64,
            m_waves=2,
            n_waves=2,
            mma_m=16,
            mma_n=16,
        )

        def validate(param, n=128):
            with mock.patch.object(
                kernel, "make_gemm_a16w16_param_and_validate", return_value=param
            ):
                return kernel.validate_gemm_a16w16_candidate(128, n, 1024, {})

        self.assertIs(validate(base), base)

        hti_atomic = SimpleNamespace(
            **{
                **vars(base),
                "use_half_tile_interleaved": True,
                "is_split_k": True,
            }
        )
        self.assertIsNone(validate(hti_atomic))
        hti_workspace = SimpleNamespace(
            **{**vars(hti_atomic), "use_split_k_workspace": True}
        )
        self.assertIs(validate(hti_workspace), hti_workspace)

        ragged = SimpleNamespace(
            **{
                **vars(base),
                "use_half_tile_interleaved": True,
                "block_m": 64,
                "block_n": 96,
            }
        )
        self.assertIsNone(validate(ragged, n=100))

        narrow_bn_waves = SimpleNamespace(
            **{
                **vars(base),
                "use_half_tile_interleaved": True,
                "block_n": 256,
                "n_waves": 2,
            }
        )
        self.assertIsNone(validate(narrow_bn_waves, n=256))

        compiler_unsafe = SimpleNamespace(
            **{
                **vars(base),
                "block_m": 96,
                "block_n": 256,
                "m_waves": 1,
                "n_waves": 1,
            }
        )
        self.assertIsNone(validate(compiler_unsafe, n=256))

        accumulator_boundary = SimpleNamespace(
            **{
                **vars(base),
                "block_m": 128,
                "block_n": 128,
                "m_waves": 1,
                "n_waves": 1,
            }
        )
        self.assertIs(validate(accumulator_boundary), accumulator_boundary)

    def test_split_k_workspace_boundary_and_fallbacks(self):
        from aiter.ops.flydsl import gemm_kernels
        from aiter.ops.flydsl.gemm_kernels import (
            flydsl_hgemm_kernel_name,
            get_flydsl_hgemm_kernel_params,
        )
        from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as kernel
        from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import (
            GEMM_A16W16_DTYPE_BF16,
            GEMM_A16W16_DTYPE_FP32,
            split_k_workspace_supported,
        )

        bf16 = GEMM_A16W16_DTYPE_BF16
        self.assertTrue(split_k_workspace_supported(320, 6288, 7, bf16, False))
        self.assertTrue(split_k_workspace_supported(386, 6288, 7, bf16, False))
        self.assertFalse(split_k_workspace_supported(387, 6288, 7, bf16, False))
        self.assertFalse(split_k_workspace_supported(320, 6288, 1, bf16, False))
        self.assertFalse(
            split_k_workspace_supported(320, 6288, 7, GEMM_A16W16_DTYPE_FP32, False)
        )
        self.assertFalse(split_k_workspace_supported(320, 6288, 7, bf16, True))

        tuner = _load_hgemm_tuner()
        a = torch.empty((320, 7168), dtype=torch.bfloat16)
        w = torch.empty((192, 7168), dtype=a.dtype)
        out = torch.empty((320, 192), dtype=a.dtype)
        config = {
            "block_m": 320,
            "block_n": 192,
            "block_k": 64,
            "stages": 2,
            "split_k": 7,
            "m_waves": 4,
            "n_waves": 4,
            "k_waves": 1,
            "group_m": 0,
            "use_half_tile_interleaved": False,
        }
        for workspace in (False, True):
            name = flydsl_hgemm_kernel_name(
                dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
                config={**config, "use_split_k_workspace": workspace},
                has_bias=False,
                target_gfx="gfx950",
            )
            self.assertEqual("_ks7ws_" in name, workspace, name)
            params = get_flydsl_hgemm_kernel_params(name)
            self.assertEqual(params["use_split_k_workspace"], workspace, name)
            with mock.patch.object(tuner, "flydsl_hgemm", return_value=out) as launch:
                tuner.run_flydsl_gemm_bf16(
                    a,
                    w,
                    out,
                    otype=a.dtype,
                    config={**config, "use_split_k_workspace": workspace},
                )
            self.assertEqual(launch.call_args.kwargs["split_k_workspace"], workspace)
        name = flydsl_hgemm_kernel_name(
            dtype=a.dtype,
            out_dtype=out.dtype,
            config={**config, "use_split_k_workspace": True},
            has_bias=False,
            target_gfx="gfx950",
        )
        for policy in ("ht", "hti"):
            self.assertTrue(
                get_flydsl_hgemm_kernel_params(name.replace("_pft_", f"_p{policy}_"))[
                    "use_split_k_workspace"
                ]
            )
        for old, new in (
            ("_ks7ws_", "_ks1ws_"),
            ("_bf16_t", "_fp32_t"),
            ("_bias0_", "_bias1_"),
            ("_gfx950", "_gfx1250"),
            *(("_pft_", f"_p{policy}_") for policy in ("sk", "bs", "rg", "rk", "tdm")),
        ):
            with self.subTest(field=new):
                self.assertIsNone(
                    get_flydsl_hgemm_kernel_params(name.replace(old, new))
                )
        for gfx, policy in (
            ("gfx950", "sk"),
            ("gfx950", "bs"),
            ("gfx950", "rg"),
            ("gfx950", "rk"),
            ("gfx1250", "ft"),
            ("gfx1250", "tdm"),
        ):
            with (
                self.subTest(gfx=gfx, policy=policy),
                mock.patch.object(gemm_kernels, "get_gfx_runtime", return_value=gfx),
                self.assertRaisesRegex(ValueError, "split-K workspace requires"),
            ):
                gemm_kernels.flydsl_hgemm(
                    a,
                    w,
                    policy=policy,
                    split_k_workspace=True,
                    stream=mock.Mock(device=a.device),
                )
        # Names tuned before the marker existed keep the atomic reduction.
        legacy = flydsl_hgemm_kernel_name(
            dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            config=config,
            has_bias=False,
            target_gfx="gfx950",
        )
        self.assertFalse(
            get_flydsl_hgemm_kernel_params(legacy)["use_split_k_workspace"]
        )

        with mock.patch.object(kernel, "get_rocm_arch", return_value="gfx950"):
            for block_k in (32, 64):
                with self.subTest(block_k=block_k):
                    name = flydsl_hgemm_kernel_name(
                        dtype=a.dtype,
                        out_dtype=out.dtype,
                        config={
                            **_tile(128, 128, 2, 2, 2, 2, 0),
                            "block_k": block_k,
                            "k_waves": 1,
                            "use_half_tile_interleaved": False,
                            "use_split_k_workspace": True,
                        },
                        has_bias=False,
                        target_gfx="gfx950",
                    )
                    params = get_flydsl_hgemm_kernel_params(name)
                    self.assertEqual(
                        gemm_kernels.flydsl_hgemm_workspace_shape_supported(
                            params, 128, 128, 128
                        ),
                        block_k == 64,
                    )

    def test_ragged_large_n_keeps_the_required_large_tile(self):
        with _gfx950_policy() as policy:
            configs = policy.get_flydsl_a16w16_configs(
                16384, 6288, 7168, torch.bfloat16, torch.bfloat16, False
            )

        self.assertEqual(len(configs), 6)
        self.assertEqual({config["group_m"] for config in configs}, {0, 1, 2, 4, 8, 16})
        for config in configs:
            self.assertLessEqual({**_HTI_256, "stages": 2}.items(), config.items())

    def test_split_k_workspace_twins(self):
        with _gfx950_policy() as policy:
            configs, fp32_out, with_bias = (
                policy.get_flydsl_a16w16_configs(
                    128, 256, 128, torch.bfloat16, out_dtype, has_bias
                )
                for out_dtype, has_bias in (
                    (torch.bfloat16, False),
                    (torch.float32, False),
                    (torch.bfloat16, True),
                )
            )

        def without_workspace(config):
            return tuple(
                sorted(
                    (key, value)
                    for key, value in config.items()
                    if key != "use_split_k_workspace"
                )
            )

        # Stagger and B cache-policy variants have no workspace twin.
        atomic = {
            without_workspace(config)
            for config in configs
            if config["split_k"] > 1
            and not config.get("use_split_k_workspace")
            and "k_stagger" not in config
        }
        workspace = {
            without_workspace(config)
            for config in configs
            if config.get("use_split_k_workspace")
            and not config["use_half_tile_interleaved"]
        }
        self.assertTrue(atomic)
        self.assertEqual(atomic, workspace)
        self.assertFalse(
            any(
                config.get("use_split_k_workspace") and config["split_k"] == 1
                for config in configs
            )
        )
        for other in (fp32_out, with_bias):
            self.assertTrue(other)
            self.assertFalse(
                any(config.get("use_split_k_workspace") for config in other)
            )

    def test_mocked_device_stays_out_of_the_process_cu_count(self):
        from aiter.jit.utils import chip_info

        misses = chip_info.get_cu_num.cache_info().misses
        for gfx, warp_size in (("gfx950", 64), ("gfx1250", 32)):
            with self.subTest(gfx=gfx), _policy_device(gfx, warp_size) as policy:
                self.assertIsNot(policy.get_cu_num, chip_info.get_cu_num)
                self.assertEqual(policy.get_cu_num(), 256)
        with _gfx950_policy() as policy:
            configs = policy.get_flydsl_small_m_configs(1, 163840, 256)
        self.assertTrue(configs)
        self.assertEqual(chip_info.get_cu_num.cache_info().misses, misses)

    def test_added_tiles_survive_pruning(self):
        catalogs = {}
        with _gfx950_policy() as policy:
            for shape, fields in _GFX950_KEPT_TILES:
                if shape not in catalogs:
                    catalogs[shape] = policy.get_flydsl_a16w16_configs(
                        *shape, torch.bfloat16, torch.bfloat16, False
                    )
                with self.subTest(shape=shape, fields=fields):
                    self.assertTrue(
                        any(
                            fields.items() <= config.items()
                            for config in catalogs[shape]
                        )
                    )


class TestLegacyFlydslHgemmConfigs(unittest.TestCase):
    """Every persisted legacy name must keep its defaults and launch fields."""

    @staticmethod
    def _rows():
        root = Path(__file__).resolve().parents[2] / "aiter" / "configs"
        for path in sorted(root.rglob("*.csv")):
            with path.open() as source:
                for row in csv.DictReader(source):
                    name = row.get("kernelName", "")
                    if name.startswith("flydsl_hgemm_"):
                        yield path, row

    def test_persisted_names_and_legacy_defaults(self):
        from aiter.ops.flydsl.gemm_kernels import (
            flydsl_hgemm_kernel_name,
            get_flydsl_hgemm_kernel_params,
        )

        count = 0
        for path, row in self._rows():
            name = row["kernelName"]
            with self.subTest(file=path.name, kernel=name):
                params = get_flydsl_hgemm_kernel_params(name)
                self.assertIsNotNone(params)
                if "_stg" not in name:
                    self.assertEqual(params["k_stagger"], 0)
                if "_bnt_" not in name:
                    self.assertFalse(params["b_non_temporal"])
                rebuilt = flydsl_hgemm_kernel_name(
                    dtype=params["dtype"],
                    out_dtype=params["out_dtype"],
                    config=params,
                    has_bias=params["has_bias"],
                    target_gfx=params["target_gfx"],
                )
                # "hti" and "f16" are legacy spellings accepted by the parser.
                canonical = (
                    name.replace("_phti_", "_pht_")
                    .replace("_af16_", "_afp16_")
                    .replace("_wf16_", "_wfp16_")
                    .replace("_f16_", "_fp16_")
                )
                self.assertEqual(rebuilt, canonical)
            count += 1
        self.assertGreater(count, 0, "No persisted HGEMM rows were checked")

    def test_all_legacy_names_forward_without_memory_options(self):
        import aiter.ops.flydsl.gemm_kernels as kernels

        # The callable is mocked, not the name parser or tuned dispatcher.
        # CPU tensors keep this a host-only check for all architectures.
        seen = set()
        for path, row in self._rows():
            name = row["kernelName"]
            if name in seen or "_stg" in name or "_bnt_" in name:
                continue
            seen.add(name)
            params = kernels.get_flydsl_hgemm_kernel_params(name)
            dtype = torch.bfloat16 if params["dtype"] == "bf16" else torch.float16
            out_dtype = torch.float32 if params["out_dtype"] == "fp32" else dtype
            a = torch.empty((2, 8), dtype=dtype)
            b = torch.empty((8, 8), dtype=dtype)
            bias = torch.zeros(8, dtype=dtype) if params["has_bias"] else None
            out = torch.empty((2, 8), dtype=out_dtype)
            with (
                self.subTest(file=path.name, kernel=name),
                mock.patch.object(kernels, "flydsl_hgemm", return_value=out) as launch,
            ):
                actual = tuned.flydsl_gemm(
                    a,
                    b,
                    0,
                    bias=bias,
                    otype=out_dtype,
                    config={"kernelName": name},
                    out=out,
                )
                self.assertIs(actual, out)
                args = launch.call_args.kwargs
                self.assertEqual(args["k_stagger"], 0)
                self.assertFalse(args["b_non_temporal"])
                self.assertNotEqual(args["policy"], "bs")
                self.assertEqual(
                    args["split_k_workspace"], params["use_split_k_workspace"]
                )
                for field in (
                    "block_m",
                    "block_n",
                    "block_k",
                    "stages",
                    "split_k",
                    "m_waves",
                    "n_waves",
                    "k_waves",
                    "group_m",
                ):
                    self.assertEqual(args[field], params[field])
        self.assertGreater(len(seen), 0)

    def test_band_replacement_preserves_public_input_normalization(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        import aiter.ops.flydsl.gemm_kernels as kernels
        from aiter.ops.flydsl.gemm_a16w16_band import band_stream_config

        config = band_stream_config(16, 18432, 1536)
        config.pop("use_half_tile_interleaved")
        a = torch.empty((16, 3072), dtype=torch.bfloat16)[:, ::2]
        b = torch.empty((18432, 3072), dtype=a.dtype)[:, ::2]
        stream = SimpleNamespace(device=a.device)
        with (
            mock.patch.object(kernels, "get_gfx_runtime", return_value="gfx950"),
            mock.patch.object(
                torch.cuda, "stream", return_value=nullcontext()
            ) as context,
            mock.patch.object(kernels, "gemm_a16w16_band") as launch,
        ):
            kernels.flydsl_hgemm(a, b, stream=stream, **config)
            normalized_a, normalized_b = launch.call_args.args[:2]
            self.assertTrue(normalized_a.is_contiguous())
            self.assertTrue(normalized_b.is_contiguous())
            self.assertEqual(normalized_a.shape, a.shape)
            self.assertEqual(normalized_b.shape, b.shape)
            self.assertIs(launch.call_args.args[5], stream)
            context.assert_called_once_with(stream)

    def test_gfx1250_legacy_wrapper_routing(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        import aiter.ops.flydsl.gemm_kernels as kernels

        seen = set()
        seen_tdm = False
        a = torch.empty((2, 8), dtype=torch.bfloat16)
        b = torch.empty((8, 8), dtype=a.dtype)
        out = torch.empty((2, 8), dtype=a.dtype)
        stream = SimpleNamespace(device=a.device)
        fields = (
            "block_m",
            "block_n",
            "block_k",
            "stages",
            "split_k",
            "m_waves",
            "n_waves",
            "k_waves",
            "group_m",
            "policy",
        )
        for _, row in self._rows():
            name = row["kernelName"]
            if name in seen:
                continue
            params = kernels.get_flydsl_hgemm_kernel_params(name)
            if not params["target_gfx"].startswith("gfx1250"):
                continue
            if params["policy"] in kernels.TDM_POLICIES:
                # gfx1250 routing of TDM rows is checked in the next test. A
                # strict runtime has no TDM kernel: dispatch refuses the row.
                self.assertFalse(
                    kernels.flydsl_hgemm_policy_runs_on(
                        params["policy"], "gfx1250-strict"
                    )
                )
                with (
                    self.subTest(gfx="gfx1250-strict", kernel=name),
                    mock.patch.object(
                        kernels, "get_gfx_runtime", return_value="gfx1250-strict"
                    ),
                    self.assertRaisesRegex(
                        RuntimeError, "no kernel for gfx1250-strict"
                    ),
                ):
                    kernels.flydsl_hgemm(
                        a, b, out=out, stream=stream, **{f: params[f] for f in fields}
                    )
                seen_tdm = True
                continue
            seen.add(name)
            for gfx in ("gfx1250", "gfx1250-strict"):
                with (
                    self.subTest(gfx=gfx, kernel=name),
                    mock.patch.object(kernels, "get_gfx_runtime", return_value=gfx),
                    mock.patch.object(torch.cuda, "stream", return_value=nullcontext()),
                    mock.patch.object(
                        kernels, "gemm_a16w16_gfx1250", return_value=out
                    ) as launch,
                    mock.patch.object(kernels, "gemm_a16w16_band") as band,
                ):
                    result = kernels.flydsl_hgemm(
                        a,
                        b,
                        out=out,
                        stream=stream,
                        **{field: params[field] for field in fields},
                    )
                    self.assertIs(result, out)
                    band.assert_not_called()
                    args = launch.call_args.kwargs
                    for old, new in (
                        ("tile_m", "block_m"),
                        ("tile_n", "block_n"),
                        ("tile_k", "block_k"),
                        ("num_buffers", "stages"),
                        ("m_warp", "m_waves"),
                        ("n_warp", "n_waves"),
                        ("split_k", "split_k"),
                    ):
                        self.assertEqual(args[old], params[new])
                    self.assertEqual(
                        args["main_loop_unroll"], params["use_half_tile_interleaved"]
                    )
                    self.assertNotIn("k_stagger", args)
                    self.assertNotIn("b_non_temporal", args)
        self.assertGreater(len(seen), 0)
        self.assertTrue(seen_tdm)

    def test_gfx1250_tdm_csv_wrapper_routing(self):
        import importlib
        from contextlib import nullcontext
        from types import SimpleNamespace

        import aiter.ops.flydsl.gemm_kernels as kernels

        tdm = importlib.import_module("aiter.ops.flydsl.gemm_a16w16_tdm")
        a = torch.empty((2, 8), dtype=torch.bfloat16)
        b = torch.empty((8, 8), dtype=a.dtype)
        out = torch.empty((2, 8), dtype=a.dtype)
        stream = SimpleNamespace(device=a.device)
        fields = (
            "block_m",
            "block_n",
            "block_k",
            "stages",
            "split_k",
            "m_waves",
            "n_waves",
            "k_waves",
            "group_m",
            "policy",
        )
        seen = set()
        for _, row in self._rows():
            name = row["kernelName"]
            params = kernels.get_flydsl_hgemm_kernel_params(name)
            if name in seen or params["policy"] not in kernels.TDM_POLICIES:
                continue
            seen.add(name)
            with (
                self.subTest(kernel=name),
                mock.patch.object(kernels, "get_gfx_runtime", return_value="gfx1250"),
                mock.patch.object(torch.cuda, "stream", return_value=nullcontext()),
                mock.patch.object(tdm, "gemm_a16w16_tdm", return_value=out) as launch,
                mock.patch.object(kernels, "gemm_a16w16_gfx1250") as old,
            ):
                result = kernels.flydsl_hgemm(
                    a,
                    b,
                    out=out,
                    stream=stream,
                    **{f: params[f] for f in fields},
                )
                self.assertIs(result, out)
                old.assert_not_called()
                kw = launch.call_args.kwargs
                self.assertEqual(kw["split_k"], params["split_k"])
                self.assertEqual(kw["interleave"], params["interleave"])
                self.assertIs(kw["stream"], stream)
                self.assertEqual(launch.call_args.args[1].shape, b.t().shape)
        self.assertGreater(len(seen), 0)


class TestHgemmInterleavePreshuffleRouting(unittest.TestCase):
    """Keep the TDM schedule and gfx950 packed-weight APIs independent."""

    def setUp(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        import aiter.ops.flydsl.gemm_kernels as kernels

        self.kernels = kernels
        self.a = torch.empty((32, 128), dtype=torch.bfloat16)
        self.b = torch.empty((128, 128), dtype=self.a.dtype)
        self.out = torch.empty((32, 128), dtype=self.a.dtype)
        self.stream = SimpleNamespace(device=self.a.device)
        patcher = mock.patch.object(
            torch.cuda, "stream", side_effect=lambda _: nullcontext()
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_tdm_interleave_forwards_with_unshuffled_weights(self):
        import importlib

        tdm = importlib.import_module("aiter.ops.flydsl.gemm_a16w16_tdm")
        with (
            mock.patch.object(self.kernels, "get_gfx_runtime", return_value="gfx1250"),
            mock.patch.object(tdm, "gemm_a16w16_tdm", return_value=self.out) as launch,
        ):
            for policy, interleave in (("tdm", False), ("tdmi", True)):
                with self.subTest(interleave=interleave):
                    result = self.kernels.flydsl_hgemm(
                        self.a,
                        self.b,
                        out=self.out,
                        stream=self.stream,
                        policy=policy,
                        bpreshuffle=False,
                    )
                    self.assertIs(result, self.out)
                    self.assertEqual(launch.call_args.kwargs["interleave"], interleave)
                    self.assertIs(launch.call_args.kwargs["stream"], self.stream)
                    self.assertEqual(
                        launch.call_args.args[1].stride(), self.b.t().stride()
                    )

    def test_gfx950_preshuffle_forwards_to_ft_and_skinny(self):
        with mock.patch.object(self.kernels, "get_gfx_runtime", return_value="gfx950"):
            for policy, target in (("ft", "gemm_a16w16"), ("sk", "gemm_a16w16_skinny")):
                with (
                    self.subTest(policy=policy),
                    mock.patch.object(
                        self.kernels, target, return_value=self.out
                    ) as launch,
                ):
                    result = self.kernels.flydsl_hgemm(
                        self.a,
                        self.b,
                        out=self.out,
                        stream=self.stream,
                        policy=policy,
                        split_k=1,
                        m_waves=1,
                        n_waves=1,
                        k_waves=1,
                        bpreshuffle=True,
                    )
                    self.assertIs(result, self.out)
                    kwargs = launch.call_args.kwargs
                    self.assertTrue(
                        kwargs["user_kwargs"]["bpreshuffle"]
                        if policy == "ft"
                        else kwargs["bpreshuffle"]
                    )

    def test_preshuffle_cannot_enter_tdm_path(self):
        import importlib

        tdm = importlib.import_module("aiter.ops.flydsl.gemm_a16w16_tdm")
        with (
            mock.patch.object(self.kernels, "get_gfx_runtime", return_value="gfx1250"),
            mock.patch.object(tdm, "gemm_a16w16_tdm") as launch,
        ):
            for policy, interleave in (("tdm", False), ("tdmi", True)):
                with (
                    self.subTest(interleave=interleave),
                    self.assertRaisesRegex(ValueError, "BF16 preshuffle requires"),
                ):
                    self.kernels.flydsl_hgemm(
                        self.a,
                        self.b,
                        out=self.out,
                        stream=self.stream,
                        policy=policy,
                        bpreshuffle=True,
                    )
            launch.assert_not_called()

    def test_tdmi_cannot_enter_gfx950_preshuffle_path(self):
        with (
            mock.patch.object(self.kernels, "get_gfx_runtime", return_value="gfx950"),
            mock.patch.object(self.kernels, "gemm_a16w16") as launch,
        ):
            with self.assertRaisesRegex(ValueError, "BF16 preshuffle requires"):
                self.kernels.flydsl_hgemm(
                    self.a,
                    self.b,
                    out=self.out,
                    stream=self.stream,
                    policy="tdmi",
                    bpreshuffle=True,
                )
            launch.assert_not_called()


class TestFlydslRingPolicyNames(unittest.TestCase):
    """The ring GEMM is a FlyDSL HGEMM policy (``prg``): names, validation and the tuner search space."""

    def _name(self, config, **kw):
        from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm_kernel_name

        return flydsl_hgemm_kernel_name(
            dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            config=config,
            has_bias=kw.get("has_bias", False),
            target_gfx=kw.get("target_gfx", "gfx950"),
        )

    def test_every_tiling_round_trips(self):
        from aiter.ops.flydsl.gemm_a16w16_ring import (
            ring_config,
            ring_name_tiling,
            ring_tilings,
        )
        from aiter.ops.flydsl.gemm_kernels import get_flydsl_hgemm_kernel_params

        seen = set()
        for m in (1, 16, 17, 64, 65, 96, 128):
            for tiling in ring_tilings(m):
                self.assertGreaterEqual(16 * tiling[0] * tiling[1], m)
                config = ring_config(*tiling)
                name = self._name(config)
                self.assertTrue(name.endswith("_prg_gfx950"), name)
                parsed = get_flydsl_hgemm_kernel_params(name)
                self.assertEqual({key: parsed[key] for key in config}, config)
                self.assertEqual(ring_name_tiling(parsed), tiling)
                seen.add(name)
        self.assertEqual(
            len(seen),
            len({t for m in (1, 16, 17, 64, 65, 96, 128) for t in ring_tilings(m)}),
        )

    def test_name_example(self):
        from aiter.ops.flydsl.gemm_a16w16_ring import ring_config

        self.assertEqual(
            self._name(ring_config(4, 1, 4)),
            "flydsl_hgemm_abf16_wbf16_bf16_t64x16x64x4_ks1_w1x4x1_bias0_ktail0_gm0_prg_gfx950",
        )

    def test_unsupported_names_are_rejected(self):
        from aiter.ops.flydsl.gemm_a16w16_ring import ring_config
        from aiter.ops.flydsl.gemm_kernels import get_flydsl_hgemm_kernel_params

        name = self._name(ring_config(2, 2, 3))
        self.assertIsNotNone(get_flydsl_hgemm_kernel_params(name))
        for invalid in (
            name.replace("_ks1_", "_ks2_"),
            name.replace("_bias0_", "_bias1_"),
            name.replace("gfx950", "gfx942"),
            name.replace("_gm0_", "_gm4_"),
            name.replace("_gm0_", "_gm0_stg1_"),
            name.replace("_gm0_", "_gm0_bnt_"),
            name.replace("w2x4x1", "w3x4x1"),
            name.replace("w2x4x1", "w2x2x1"),
            name.replace("w2x4x1", "w2x4x2"),
            name.replace("t64x16x64x3", "t64x32x64x3"),
            name.replace("t64x16x64x3", "t64x16x32x3"),
            name.replace("t64x16x64x3", "t64x16x64x5"),
            name.replace("t64x16x64x3", "t80x16x64x3"),
            name.replace("t64x16x64x3", "t320x16x64x3"),
            name.replace("abf16_wbf16_bf16", "afp16_wfp16_fp16"),
            name.replace("_bf16_t", "_fp32_t"),
        ):
            self.assertIsNone(get_flydsl_hgemm_kernel_params(invalid), invalid)
        for bad in (
            {**ring_config(1, 1, 4), "m_waves": 3},
            {**ring_config(1, 1, 4), "stages": 9},
        ):
            with self.assertRaises(ValueError):
                self._name(bad)
        with self.assertRaises(ValueError):
            self._name(ring_config(1, 1, 4), has_bias=True)

    def test_shape_limits(self):
        from aiter.ops.flydsl.kernels.gemm_a16w16_ring_gfx950 import fits

        self.assertTrue(fits(50016, 6144, 4, 1, 4))
        self.assertFalse(
            fits(50016, 6144, 8, 1, 4)
        )  # 4 slots of an 8-fragment tile exceed the LDS
        self.assertFalse(fits(50016 + 8, 6144, 4, 1, 4))  # N % 16
        self.assertFalse(fits(50016, 6144 + 32, 4, 1, 4))  # K % 64
        self.assertFalse(fits(16 * 255, 6144, 4, 1, 4))  # N / 16 < 256 tiles

    def test_catalog_candidates_need_a_256_cu_gfx950_bf16_no_bias(self):
        import aiter.ops.flydsl.gemm_a16w16_policy as policy

        with mock.patch.object(policy, "ring_supported", return_value=True):
            configs = policy.get_flydsl_ring_configs(
                64, 50016, 6144, torch.bfloat16, torch.bfloat16, False
            )
            self.assertTrue(configs)
            self.assertTrue(
                all(c["policy"] == "rg" and c["block_m"] >= 64 for c in configs)
            )
            for args in (
                (129, 50016, 6144, torch.bfloat16, torch.bfloat16, False),
                (64, 50016, 6144, torch.float16, torch.float16, False),
                (64, 50016, 6144, torch.bfloat16, torch.float32, False),
                (64, 50016, 6144, torch.bfloat16, torch.bfloat16, True),
            ):
                self.assertEqual(policy.get_flydsl_ring_configs(*args), [])
        with mock.patch.object(policy, "ring_supported", return_value=False):
            self.assertEqual(
                policy.get_flydsl_ring_configs(
                    64, 50016, 6144, torch.bfloat16, torch.bfloat16, False
                ),
                [],
            )

    def test_tuned_lookup_accepts_ring_row_for_preshuffled_weight(self):
        from aiter.ops.flydsl import gemm_kernels
        from aiter.ops.flydsl.gemm_a16w16_ring import ring_config

        name = self._name(ring_config(4, 1, 4))
        key = ("gfx950", 256, 64, 50016, 6144, False, BF16, BF16, False, True)
        row = {"libtype": "flydsl", "solidx": 0, "splitK": 1, "kernelName": name}
        with (
            mock.patch.object(tuned, "get_GEMM_A16W16_config_", lambda: {key: row}),
            mock.patch.object(tuned, "get_gfx_runtime", lambda: "gfx950"),
            mock.patch.object(tuned, "get_cu_num", lambda: 256),
            mock.patch.object(tuned, "get_padded_m", lambda m, _n, _k, _gl: m),
            mock.patch.object(tuned, "_get_flydsl_gemm_kernels", lambda: gemm_kernels),
        ):
            got = tuned.get_GEMM_A16W16_tuned_config(
                64, 50016, 6144, False, BF16, BF16, bpreshuffle=True
            )
        self.assertEqual(got, row)

    def test_tuned_gemm_dispatch_passes_the_tiling_and_preshuffle(self):
        from aiter.ops.flydsl import gemm_kernels
        from aiter.ops.flydsl.gemm_a16w16_ring import ring_config

        name = self._name(ring_config(2, 2, 3))
        seen = {}
        with (
            mock.patch.object(tuned, "_get_flydsl_gemm_kernels", lambda: gemm_kernels),
            mock.patch.object(
                gemm_kernels,
                "flydsl_hgemm",
                side_effect=lambda *a, **kw: seen.update(kw) or torch.empty(1),
            ),
        ):
            tuned._flydsl_hgemm_kernel_params.cache_clear()
            tuned.flydsl_gemm(
                torch.empty(1),
                torch.empty(1),
                0,
                otype=torch.bfloat16,
                bpreshuffle=True,
                config={"kernelName": name},
            )
        self.assertEqual(
            (seen["policy"], seen["block_m"], seen["stages"], seen["m_waves"]),
            ("rg", 64, 3, 2),
        )
        self.assertTrue(seen["bpreshuffle"])
        self.assertIsNone(seen["out_dtype"])


class TestFlydslRingTunerCandidates(unittest.TestCase):
    """Tuner side of the ring policies (``csrc/gemm_a16w16/gemm_a16w16_tune.py``) and the committed ring rows."""

    FT = types.MappingProxyType(
        {
            "block_m": 64,
            "block_n": 64,
            "block_k": 64,
            "stages": 3,
            "split_k": 1,
            "m_waves": 2,
            "n_waves": 2,
            "k_waves": 1,
            "group_m": 0,
            "use_half_tile_interleaved": False,
        }
    )

    @classmethod
    def _tune(cls):
        from csrc.gemm_a16w16 import gemm_a16w16_tune

        return gemm_a16w16_tune

    def _configs(self):
        from aiter.ops.flydsl.gemm_a16w16_cat_x_ring import ring_splitk_config
        from aiter.ops.flydsl.gemm_a16w16_ring import ring_config

        return [dict(self.FT), ring_config(4, 1, 4), ring_splitk_config(4, 10, 5)]

    def _catalog(self, **kw):
        from aiter.ops.flydsl import gemm_kernels

        tune = self._tune()
        tune.get_flydsl_bf16_catalog.cache_clear()
        self.addCleanup(tune.get_flydsl_bf16_catalog.cache_clear)
        with (
            mock.patch.object(
                tune, "get_flydsl_a16w16_configs", return_value=self._configs()
            ),
            mock.patch.object(tune, "get_gfx_runtime", return_value="gfx950"),
            mock.patch.object(gemm_kernels, "get_gfx_runtime", return_value="gfx950"),
        ):
            return tune.get_flydsl_bf16_catalog(
                64, 1536, 30720, torch.bfloat16, False, torch.bfloat16, **kw
            )

    @staticmethod
    def _policies(catalog):
        return sorted(cfg.get("policy", "ft") for _, _, cfg in catalog)

    def test_policies_filter_keeps_only_the_named_policies(self):
        self.assertEqual(self._policies(self._catalog()), ["ft", "rg", "rk"])
        self.assertEqual(self._policies(self._catalog(policies=("rg",))), ["rg"])
        self.assertEqual(
            self._policies(self._catalog(policies=("ft", "rk"))), ["ft", "rk"]
        )
        self.assertEqual(self._policies(self._catalog(policies=("sk",))), [])

    def test_policy_tuple_parsing(self):
        tune = self._tune()
        self.assertIsNone(tune._policy_tuple(None))
        self.assertIsNone(tune._policy_tuple(""))
        self.assertEqual(tune._policy_tuple("rg, rk,"), ("rg", "rk"))

    def test_shuffled_catalog_is_ring_only(self):
        catalog = self._catalog(is_shuffle=True)
        self.assertEqual(self._policies(catalog), ["rg", "rk"])
        for _, name, _ in catalog:
            self.assertRegex(name, r"_p(rg|rk)_gfx950$")
        # The policies filter composes with the shuffle restriction.
        self.assertEqual(
            self._policies(self._catalog(is_shuffle=True, policies=("rk",))), ["rk"]
        )
        self.assertEqual(
            self._policies(self._catalog(is_shuffle=True, policies=("ft",))), []
        )

    def test_b_non_temporal_modes_pass_ring_configs_through_once(self):
        tune = self._tune()
        for mode, ft_count in (("off", 1), ("on", 1), ("both", 2)):
            out = tune._flydsl_b_non_temporal_configs(self._configs(), mode, "gfx950")
            by_policy = [c.get("policy", "ft") for c in out]
            self.assertEqual(by_policy.count("ft"), ft_count, mode)
            self.assertEqual(by_policy.count("rg"), 1, mode)
            self.assertEqual(by_policy.count("rk"), 1, mode)
            for c in out:
                if c.get("policy") in ("rg", "rk"):
                    self.assertFalse(c.get("b_non_temporal", False), mode)

    def test_run_flydsl_gemm_bf16_forwards_bpreshuffle(self):
        from aiter.ops.flydsl.gemm_a16w16_ring import ring_config

        tune = self._tune()

        def run(**kw):
            seen = {}
            with mock.patch.object(
                tune,
                "flydsl_hgemm",
                side_effect=lambda *a, **kwargs: seen.update(kwargs) or torch.empty(1),
            ):
                tune.run_flydsl_gemm_bf16(
                    torch.empty(1),
                    torch.empty(1),
                    torch.empty(1),
                    config=ring_config(4, 1, 4),
                    **kw,
                )
            return seen

        for shuffled in (False, True):
            seen = run(bpreshuffle=shuffled)
            self.assertEqual(seen["policy"], "rg")
            self.assertIs(seen["bpreshuffle"], shuffled)
        seen = run()
        self.assertFalse(seen["bpreshuffle"])  # default stays row-major B

    def test_committed_ring_rows_resolve(self):
        from aiter.ops.flydsl import gemm_kernels
        from aiter.ops.flydsl.gemm_a16w16_cat_x_ring import (
            ring_splitk_config,
            ring_splitk_name_tiling,
        )
        from aiter.ops.flydsl.gemm_a16w16_ring import ring_config, ring_name_tiling

        root = Path(__file__).resolve().parents[2] / "aiter" / "configs"
        rows = []
        for path in sorted(root.rglob("*_tuned_gemm.csv")):
            with open(path, newline="") as f:
                rows += [
                    r
                    for r in csv.DictReader(f)
                    if r.get("libtype") == "flydsl"
                    and r["kernelName"].startswith("flydsl_hgemm_")
                ]
        seen = {"rg": 0, "rk": 0}
        for r in rows:
            match = gemm_kernels._HGEMM_KERNEL_RE.match(r["kernelName"])
            self.assertIsNotNone(match, r["kernelName"])
            policy = match.group("policy")
            if policy not in seen:
                continue
            seen[policy] += 1
            params = gemm_kernels.get_flydsl_hgemm_kernel_params(r["kernelName"])
            self.assertIsNotNone(params, r["kernelName"])
            m = int(r["M"])
            self.assertGreaterEqual(params["block_m"], m, r["kernelName"])
            if policy == "rg":
                tiling = ring_name_tiling(params)
                config = ring_config(*tiling) if tiling else None
            else:
                tiling = ring_splitk_name_tiling(params)
                config = ring_splitk_config(*tiling) if tiling else None
                self.assertEqual(int(r["splitK"]), params["split_k"])
            self.assertIsNotNone(tiling, r["kernelName"])
            # The row's name is exactly what the tuner would emit for its tiling.
            self.assertEqual(
                gemm_kernels.flydsl_hgemm_kernel_name(
                    dtype=torch.bfloat16,
                    out_dtype=torch.bfloat16,
                    config=config,
                    has_bias=False,
                    target_gfx="gfx950",
                ),
                r["kernelName"],
            )
        # lm_head (rg) and DSpark FC (rk) rows are both committed.
        self.assertGreater(seen["rg"], 0)
        self.assertGreater(seen["rk"], 0)

    def test_ring_policy_exports(self):
        self.assertEqual(gemm_kernels_module().RING_POLICY, "rg")
        self.assertEqual(gemm_kernels_module().RING_SPLITK_POLICY, "rk")
        for name in ("RING_POLICY", "RING_SPLITK_POLICY"):
            self.assertIn(name, gemm_kernels_module().__all__)


def gemm_kernels_module():
    from aiter.ops.flydsl import gemm_kernels

    return gemm_kernels


if __name__ == "__main__":
    unittest.main()
