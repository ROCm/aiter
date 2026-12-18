# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Unit tests for gfx1250 BF16 nearest-M opus/flydsl fallback in aiter.tuned_gemm."""

from types import SimpleNamespace
import unittest
from unittest import mock

import aiter.tuned_gemm as tg


BF16 = "torch.bfloat16"
FP16 = "torch.float16"


def _row(libtype: str, kernel_name: str, solidx: int = 0, split_k: int = 0) -> dict:
    return {
        "libtype": libtype,
        "solidx": solidx,
        "splitK": split_k,
        "us": 10.0,
        "kernelName": kernel_name,
        "err_ratio": 0.0,
        "tflops": 100.0,
        "bw": 100.0,
    }


def _key(
    m: int,
    n: int = 64640,
    k: int = 5120,
    *,
    gfx: str = "gfx1250",
    cu_num: int = 256,
    bias: bool = False,
    dtype: str = BF16,
    otype: str = BF16,
    scale_ab: bool = False,
    bpreshuffle: bool = False,
) -> tuple:
    return (gfx, cu_num, m, n, k, bias, dtype, otype, scale_ab, bpreshuffle)


class _FakeFlydslKernels:
    def __init__(self, valid_names: set[str]):
        self._valid = valid_names

    def get_flydsl_hgemm_kernel_params(self, name: str):
        if name not in self._valid:
            return None
        return {"policy": "tdm", "split_k": 1, "k_waves": 1}

    def flydsl_hgemm_policy_runs_on(self, policy: str, runtime_gfx: str) -> bool:
        return runtime_gfx == "gfx1250"


class TestGfx1250NearestMFallback(unittest.TestCase):
    def _run_lookup(
        self,
        cfg: dict,
        *,
        M: int,
        N: int = 64640,
        K: int = 5120,
        bias: bool = False,
        dtype: str = BF16,
        otype: str = BF16,
        scaleAB: bool = False,
        bpreshuffle: bool = False,
        gfx: str = "gfx1250",
        cu_num: int = 256,
        padded_m_fn=None,
        valid_flydsl: set[str] | None = None,
        valid_opus_kids: dict[int, str] | None = None,
    ):
        if padded_m_fn is None:
            padded_m_fn = lambda m, n, k, gl: m  # noqa: E731
        fake_fly = _FakeFlydslKernels(valid_flydsl or set())
        opus_kids = valid_opus_kids or {}

        def _fake_get_instance(arch, family, kid, cu_num=None):
            if kid in opus_kids:
                return SimpleNamespace(name=opus_kids[kid])
            return None

        def _fake_resolve(**kwargs):
            kid = kwargs["requested_kid"]
            if kid in opus_kids:
                return SimpleNamespace(resolved_kid=kid)
            return None

        fake_policy_mod = SimpleNamespace(resolve_a16w16_tuned_candidate=_fake_resolve)
        fake_common_mod = SimpleNamespace(
            get_kernel_instance=_fake_get_instance,
            parse_integer=lambda v, name="": int(v),
        )
        with (
            mock.patch.object(tg, "get_GEMM_A16W16_config_", return_value=cfg),
            mock.patch.object(tg, "get_padded_m", side_effect=padded_m_fn),
            mock.patch.object(tg, "_get_flydsl_gemm_kernels", return_value=fake_fly),
            mock.patch.object(tg, "_opus_launch", object()),
            mock.patch.dict(
                "sys.modules",
                {
                    "aiter.ops.opus.policy": fake_policy_mod,
                    "csrc.opus_gemm.opus_gemm_common": fake_common_mod,
                },
            ),
        ):
            return tg.get_GEMM_A16W16_tuned_config(
                M=M,
                N=N,
                K=K,
                bias=bias,
                dtype=dtype,
                otype=otype,
                scaleAB=scaleAB,
                bpreshuffle=bpreshuffle,
                gfx=gfx,
                cu_num=cu_num,
            )

    def test_exact_match_wins_unchanged(self):
        fly_exact = "flydsl_exact"
        fly_other = "flydsl_other"
        cfg = {
            _key(240): _row("flydsl", fly_exact, solidx=1),
            _key(256): _row("flydsl", fly_other, solidx=2),
        }
        got = self._run_lookup(cfg, M=240, valid_flydsl={fly_exact, fly_other})
        self.assertIsNotNone(got)
        self.assertEqual(got["kernelName"], fly_exact)

    def test_padded_m_hit_wins_before_nearest_m(self):
        fly_pad = "flydsl_pad_256"
        fly_near = "flydsl_near_200"
        cfg = {
            _key(200): _row("flydsl", fly_near, solidx=1),
            _key(256): _row("flydsl", fly_pad, solidx=2),
        }
        got = self._run_lookup(
            cfg,
            M=192,
            padded_m_fn=lambda m, n, k, gl: 256 if gl == 0 else m,
            valid_flydsl={fly_pad, fly_near},
        )
        self.assertIsNotNone(got)
        self.assertEqual(got["kernelName"], fly_pad)

    def test_nearest_m_picks_closest_opus_or_flydsl_on_gfx1250(self):
        opus_595 = "opus_k595"
        fly_256 = "flydsl_k256"
        cfg = {
            _key(128): _row("opus", opus_595, solidx=595),
            _key(256): _row("flydsl", fly_256, solidx=1),
            _key(512): _row("opus", opus_595, solidx=595),
        }
        # M=240 is closest to 256 (dist 16 vs 112).
        got_240 = self._run_lookup(
            cfg, M=240, valid_flydsl={fly_256}, valid_opus_kids={595: opus_595}
        )
        self.assertEqual(got_240["libtype"], "flydsl")
        self.assertEqual(got_240["kernelName"], fly_256)

        # M=144 is closest to 128 (dist 16 vs 112).
        got_144 = self._run_lookup(
            cfg, M=144, valid_flydsl={fly_256}, valid_opus_kids={595: opus_595}
        )
        self.assertEqual(got_144["libtype"], "opus")
        self.assertEqual(got_144["solidx"], 595)

    def test_equidistant_tie_prefers_larger_m(self):
        opus_128 = "opus_k128"
        opus_256 = "opus_k256"
        cfg = {
            _key(128): _row("opus", opus_128, solidx=128),
            _key(256): _row("opus", opus_256, solidx=256),
        }
        # M=192 is distance 64 from both 128 and 256; prefers 256 (>= M).
        got = self._run_lookup(
            cfg,
            M=192,
            valid_opus_kids={128: opus_128, 256: opus_256},
        )
        self.assertIsNotNone(got)
        self.assertEqual(got["solidx"], 256)

    def test_skips_triton_and_invalid_candidates(self):
        opus_595 = "opus_k595"
        cfg = {
            _key(280): _row("triton", "auto", solidx=0),
            _key(284): _row("flydsl", "missing_from_catalog", solidx=1),
            _key(256): _row("opus", opus_595, solidx=595),
        }
        got = self._run_lookup(
            cfg,
            M=288,
            valid_flydsl=set(),
            valid_opus_kids={595: opus_595},
        )
        self.assertIsNotNone(got)
        self.assertEqual(got["libtype"], "opus")
        self.assertEqual(got["solidx"], 595)

    def test_no_fallback_on_non_gfx1250_or_mismatched_shape(self):
        fly_256 = "flydsl_k256"
        cfg = {
            _key(256, gfx="gfx942"): _row("flydsl", fly_256, solidx=1),
            _key(256, gfx="gfx950"): _row("flydsl", fly_256, solidx=1),
            _key(256, gfx="gfx1250", n=64640): _row("flydsl", fly_256, solidx=1),
            _key(256, gfx="gfx1250", dtype=FP16, otype=FP16): _row(
                "flydsl", fly_256, solidx=1
            ),
        }
        # Non-gfx1250 GPUs must remain unchanged (return None on miss).
        self.assertIsNone(
            self._run_lookup(cfg, M=240, gfx="gfx942", valid_flydsl={fly_256})
        )
        self.assertIsNone(
            self._run_lookup(cfg, M=240, gfx="gfx950", valid_flydsl={fly_256})
        )
        # Mismatched N or bias or non-BF16 dtype must not match.
        self.assertIsNone(
            self._run_lookup(cfg, M=240, N=32320, gfx="gfx1250", valid_flydsl={fly_256})
        )
        self.assertIsNone(
            self._run_lookup(cfg, M=240, bias=True, gfx="gfx1250", valid_flydsl={fly_256})
        )
        self.assertIsNone(
            self._run_lookup(
                cfg, M=240, dtype=FP16, otype=FP16, gfx="gfx1250", valid_flydsl={fly_256}
            )
        )


if __name__ == "__main__":
    unittest.main()
