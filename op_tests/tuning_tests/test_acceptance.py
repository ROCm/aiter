# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests of the acceptance helper ``aiter.utility.acceptance``.

The kernels here are emulations on Gaussian bf16 data with fixed seeds. They
model a split-K GEMM and a fused-MoE stage 2 with a bf16 atomic add. They are
not shipped kernels.
"""

import math
import unittest
from unittest import mock

import torch

from aiter.utility import acceptance
from aiter.utility.acceptance import (
    SLOPE_CAP,
    U_OUT,
    accept,
    accumulation_error,
    bound_stats,
    default_slope_cap,
    u_out_for,
)

UB = U_OUT[torch.bfloat16]


def _gemm_case(m, n, k, seed=1, chunks=8):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(m, k, generator=g).bfloat16().float()
    b = torch.randn(n, k, generator=g).bfloat16().float()
    ref, mag = a @ b.T, a.abs() @ b.abs().T
    step = k // chunks
    parts = [a[:, i : i + step] @ b[:, i : i + step].T for i in range(0, k, step)]
    return a, b, ref, mag, parts


def _stage2_case(t, topk, d, seed=2):
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(t, topk, d, generator=g).bfloat16().float()
    w = torch.rand(t, topk, generator=g) + 0.1
    ref = (w[..., None] * y).sum(1)
    mag = (w[..., None] * y.abs()).sum(1)
    out = torch.zeros(t, d, dtype=torch.bfloat16)
    for r in torch.randperm(topk, generator=g).tolist():
        out = (out.float() + (w[:, r, None] * y[:, r]).bfloat16().float()).bfloat16()
    return w, y, ref, mag, out


def _check(out, ref, mag, acc, u_out=UB, **kw):
    return accept(out, ref, mag, u_out=u_out, acc=acc, **kw)


def _pr7091_stage2_rule(out, ref32):
    """A model of the stage 2 caps that #7091 (open) proposes, from its description: global L2 1%, worst row 3%, slope within 1%. It does not import #7091."""
    ref = ref32.bfloat16().float()
    x = out.float()
    diff = x - ref
    glob = (diff.norm() / ref.norm()).item()
    row = (diff.norm(dim=1) / ref.norm(dim=1)).max().item()
    slope = ((x * ref).sum() / (ref * ref).sum()).item()
    return glob <= 1e-2 and row <= 3e-2 and abs(slope - 1) <= 1e-2


class TestGemmEmulation(unittest.TestCase):
    CASES = ((128, 256, 1024), (64, 256, 4096))

    def test_correct_kernels_are_accepted(self):
        for m, n, k in self.CASES:
            with self.subTest(k=k):
                _, _, ref, mag, parts = _gemm_case(m, n, k)
                acc = accumulation_error(k)
                fp32_partials = sum(parts).bfloat16()
                v = _check(fp32_partials, ref, mag, acc)
                self.assertTrue(v.passed, v)
                self.assertEqual(v.reason, "ok")
                self.assertLess(v.max_z, 0.95)

                atomic = torch.zeros(m, n, dtype=torch.bfloat16)
                for p in parts:
                    atomic = (atomic.float() + p.bfloat16().float()).bfloat16()
                v = _check(atomic, ref, mag, accumulation_error(k, 2 * len(parts)))
                self.assertTrue(v.passed, v)

    def test_rounded_reference_needs_double_u_out(self):
        # The exact values lie 2**-20 from a bf16 midpoint. The reference rounds
        # to one neighbour. A kernel with a tiny error rounds to the other. The
        # difference is one bf16 step, which is about 2*u_out*|ref|.
        mid = 1.0 + 2.0**-8
        exact = torch.tensor([mid - 2.0**-20, mid + 2.0**-20]).repeat(4, 4)
        rounded_ref = exact.bfloat16().float()
        out = rounded_ref.flip(-1)
        self.assertNotEqual(out.tolist(), rounded_ref.tolist())
        mag = exact.abs()
        acc = accumulation_error(8)
        single = _check(out, rounded_ref, mag, acc)
        self.assertFalse(single.passed, single)
        self.assertEqual(single.reason, "bound")
        double = _check(out, rounded_ref, mag, acc, u_out=2 * UB)
        self.assertTrue(double.passed, double)

    def test_localized_faults_are_rejected(self):
        m, n, k = self.CASES[0]
        a, b, ref, mag, parts = _gemm_case(m, n, k)
        good = sum(parts).bfloat16()
        acc = accumulation_error(k)
        faults = {}
        o = good.clone()
        o[m // 3] = 0
        faults["zeroed row"] = o
        o = good.clone()
        o[:, -n // 128 :] = 0
        faults["zeroed tail columns"] = o
        o = good.clone()
        blk = slice(5 * n // 64, 6 * n // 64)
        o[:, blk] = (o[:, blk].float() * 1.5).bfloat16()
        faults["one block times 1.5"] = o
        o = good.clone()
        o[7, 11] = o[7, 11] * 2
        faults["one element times 2"] = o
        o = torch.zeros(m, n, dtype=torch.bfloat16)
        for i in range(0, k, 64):
            o = (o.float() + a[:, i : i + 64] @ b[:, i : i + 64].T).bfloat16()
        faults["bf16 accumulator over K"] = o
        for name, out in faults.items():
            with self.subTest(fault=name):
                v = _check(out, ref, mag, acc)
                self.assertFalse(v.passed, v)
                self.assertEqual(v.reason, "bound")
                self.assertGreater(v.max_z, 2.0)

    def test_scaled_output_is_rejected_by_slope(self):
        m, n, k = self.CASES[1]
        _, _, ref, mag, parts = _gemm_case(m, n, k)
        good = sum(parts).bfloat16()
        acc = accumulation_error(k)
        scaled = (good.float() * 1.005).bfloat16()
        v = _check(scaled, ref, mag, acc)
        self.assertFalse(v.passed, v)
        self.assertIn(v.reason, ("bound", "slope"))
        stats = bound_stats(scaled, ref, mag, UB, acc)
        self.assertGreater(abs(stats.slope), SLOPE_CAP)
        for scale in (1.03, 0.97):
            with self.subTest(scale=scale):
                v = _check((good.float() * scale).bfloat16(), ref, mag, acc)
                self.assertFalse(v.passed, v)

    def test_slope_cap_is_a_parameter(self):
        m, n, k = self.CASES[1]
        _, _, ref, mag, parts = _gemm_case(m, n, k)
        scaled = (sum(parts) * 1.005).bfloat16()
        acc = accumulation_error(k)
        loose = _check(scaled, ref, mag, acc, slope_cap=1e-2)
        strict = _check(scaled, ref, mag, acc, slope_cap=1e-3)
        self.assertFalse(strict.passed)
        self.assertNotEqual(loose.reason, "slope")


class TestSlopeCap(unittest.TestCase):
    def test_default_cap_scales_with_output_size(self):
        self.assertAlmostEqual(default_slope_cap(UB, 32), 7 * UB / math.sqrt(32))
        self.assertEqual(default_slope_cap(UB, 1 << 20), SLOPE_CAP)
        self.assertEqual(default_slope_cap(UB, 0), 7 * UB)

    def test_small_output_has_a_wider_cap(self):
        g = torch.Generator().manual_seed(5)
        for n, expect in ((32, True), (1 << 16, False)):
            with self.subTest(numel=n):
                ref = torch.randn(1, n, generator=g)
                out = ref * (1 + 2e-3)
                v = accept(out, ref, ref.abs(), u_out=UB, acc=0.0)
                self.assertEqual(v.passed, expect, v)
                self.assertLess(v.max_z, 1.0)

    def test_small_output_still_rejects_a_large_scale_error(self):
        g = torch.Generator().manual_seed(6)
        ref = torch.randn(1, 32, generator=g)
        v = accept(ref * 1.02, ref, ref.abs(), u_out=UB, acc=0.0)
        self.assertFalse(v.passed, v)


class TestStage2Emulation(unittest.TestCase):
    T, D = 2048, 512

    def test_correct_bf16_atomic_is_accepted(self):
        for topk in (8, 16):
            with self.subTest(topk=topk):
                _, _, ref, mag, out = _stage2_case(self.T, topk, self.D)
                v = _check(out, ref, mag, accumulation_error(0, 2 * topk))
                self.assertTrue(v.passed, v)
                self.assertLess(v.max_z, 0.5)

    def test_localized_faults_are_rejected(self):
        topk = 16
        w, y, ref, mag, out = _stage2_case(self.T, topk, self.D)
        acc = accumulation_error(0, 2 * topk)
        rows = torch.arange(0, self.T, 100)
        faults = {}
        o = out.clone()
        o[self.T // 2] = 0
        faults["zeroed row"] = o
        o = out.clone()
        o[self.T // 3] = (
            ref[self.T // 3] - w[self.T // 3, 0] * y[self.T // 3, 0]
        ).bfloat16()
        faults["one dropped route in one row"] = o
        o = out.clone()
        o[rows] = (ref[rows] - w[rows, 0, None] * y[rows, 0]).bfloat16()
        faults["dropped route in 1 row per 100"] = o
        o = out.clone()
        o[rows, :4] = (o[rows, :4].float() * 1.5).bfloat16()
        faults["four elements times 1.5 in 1 row per 100"] = o
        for name, bad in faults.items():
            with self.subTest(fault=name):
                v = _check(bad, ref, mag, acc)
                self.assertFalse(v.passed, v)
                self.assertGreater(v.max_z, 2.0)

    def test_one_element_off_inside_the_7091_caps_is_rejected(self):
        for topk in (8, 16):
            for frac in (0.3, 0.6):
                with self.subTest(topk=topk, frac=frac):
                    _, _, ref, mag, out = _stage2_case(self.T, topk, self.D)
                    rows = torch.arange(0, self.T, 100)
                    row_rms = ref[rows].norm(dim=1) / math.sqrt(self.D)
                    bad = out.clone()
                    bad[rows, 5] = (out[rows, 5].float() + frac * row_rms).bfloat16()
                    self.assertTrue(_pr7091_stage2_rule(bad, ref))
                    v = _check(bad, ref, mag, accumulation_error(0, 2 * topk))
                    self.assertFalse(v.passed, v)
                    self.assertEqual(v.reason, "bound")
                    self.assertGreater(v.max_z, 1.0)

    def test_scaled_output_is_rejected_by_slope(self):
        topk = 8
        _, _, ref, mag, out = _stage2_case(self.T, topk, self.D)
        v = _check(
            (out.float() * 1.03).bfloat16(), ref, mag, accumulation_error(0, 2 * topk)
        )
        self.assertFalse(v.passed, v)
        self.assertEqual(v.reason, "slope")


class TestNonFinite(unittest.TestCase):
    def setUp(self):
        _, _, self.ref, self.mag, parts = _gemm_case(32, 64, 256)
        self.out = sum(parts).bfloat16()
        self.acc = accumulation_error(256)

    def test_clean_output_passes(self):
        self.assertTrue(_check(self.out, self.ref, self.mag, self.acc).passed)

    def test_nan_and_inf_are_rejected(self):
        for name, value in (("nan", math.nan), ("inf", math.inf), ("-inf", -math.inf)):
            with self.subTest(value=name):
                bad = self.out.clone()
                bad[3, 3] = value
                v = _check(bad, self.ref, self.mag, self.acc)
                self.assertEqual(v, (False, math.inf, "nonfinite"))

    def test_nonfinite_reference_or_magnitude_is_rejected(self):
        ref, mag = self.ref.clone(), self.mag.clone()
        ref[0, 0] = math.nan
        self.assertEqual(_check(self.out, ref, self.mag, self.acc).reason, "nonfinite")
        mag[0, 0] = math.nan
        self.assertEqual(_check(self.out, self.ref, mag, self.acc).reason, "nonfinite")

    def test_all_nan_output_is_rejected(self):
        bad = torch.full_like(self.out, math.nan)
        self.assertFalse(_check(bad, self.ref, self.mag, self.acc).passed)

    def test_zero_reference(self):
        ref = torch.zeros(4, 8)
        zero = torch.zeros(4, 8)
        self.assertTrue(_check(zero, ref, zero, 0.0).passed)
        off = zero.clone()
        off[1, 1] = 1e-3
        self.assertFalse(_check(off, ref, zero, 0.0).passed)


class TestDtypeTable(unittest.TestCase):
    def test_values(self):
        expected = {
            torch.float32: 2.0**-24,
            torch.float16: 2.0**-11,
            torch.bfloat16: 2.0**-8,
        }
        for dtype, value in expected.items():
            with self.subTest(dtype=dtype):
                self.assertEqual(u_out_for(dtype), value)

    def test_fp8_and_fp4_are_not_judged(self):
        for name in ("float8_e4m3fn", "float8_e5m2", "float4_e2m1fn_x2"):
            dtype = getattr(torch, name, None)
            if dtype is None:
                continue
            with self.subTest(dtype=name), self.assertRaises(ValueError):
                u_out_for(dtype)

    def test_unknown_dtype_raises(self):
        with self.assertRaises(ValueError):
            u_out_for(torch.int8)

    def test_accumulation_error(self):
        self.assertEqual(accumulation_error(1024), 1024 * 2.0**-24)
        self.assertEqual(accumulation_error(0, 16), 16 * 2.0**-8)
        self.assertEqual(accumulation_error(8, 2), 8 * 2.0**-24 + 2 * 2.0**-8)
        self.assertEqual(accumulation_error(8, 0, 2.0**-13), 8 * 2.0**-24 + 2.0**-13)

    def test_accumulation_error_rejects_a_negative_term(self):
        for args in ((-1,), (8, -1), (8, 0, -1e-6)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                accumulation_error(*args)

    def test_fp16_output_scales_the_bound(self):
        g = torch.Generator().manual_seed(9)
        a = torch.randn(16, 64, generator=g).half().float()
        b = torch.randn(32, 64, generator=g).half().float()
        ref, mag = a @ b.T, a.abs() @ b.abs().T
        out = ref.half()
        acc = accumulation_error(64)
        self.assertTrue(
            accept(out, ref, mag, u_out=u_out_for(torch.float16), acc=acc).passed
        )
        self.assertFalse(
            accept(out, ref, mag, u_out=u_out_for(torch.float32), acc=acc).passed
        )

    def test_slope_check_works_at_tiny_and_huge_magnitudes(self):
        g = torch.Generator().manual_seed(21)
        for scale in (1e-25, 1e20):
            with self.subTest(scale=scale):
                ref = torch.randn(1, 1000, generator=g) * scale
                out = ref * 1.05
                v = accept(out, ref, ref.abs(), u_out=UB, acc=1.0)
                self.assertFalse(v.passed, v)
                self.assertEqual(v.reason, "slope")
                self.assertAlmostEqual(
                    bound_stats(out, ref, ref.abs(), UB, 1.0).slope, 0.05, places=3
                )

    def test_nan_slope_never_passes(self):
        ref = torch.ones(1, 8)
        with mock.patch.object(
            acceptance,
            "bound_stats",
            return_value=acceptance.BoundStats(0.0, 0.0, math.nan),
        ):
            self.assertFalse(accept(ref, ref, ref, u_out=UB, acc=0.0).passed)

    def test_empty_and_negative_mag_raise(self):
        empty = torch.zeros(0, 4)
        with self.assertRaises(ValueError):
            accept(empty, empty, empty, u_out=UB, acc=0.0)
        one = torch.ones(2, 2)
        with self.assertRaises(ValueError):
            accept(one, one, -one, u_out=UB, acc=0.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            bound_stats(
                torch.zeros(2, 3), torch.zeros(3, 2), torch.zeros(3, 2), UB, 0.0
            )


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_verdict(self):
        results = []
        for _ in range(2):
            _, _, ref, mag, parts = _gemm_case(64, 128, 512, seed=7)
            out = sum(parts).bfloat16()
            out[5, 5] = out[5, 5] * 2
            acc = accumulation_error(512)
            results.append(
                (_check(out, ref, mag, acc), bound_stats(out, ref, mag, UB, acc))
            )
        self.assertEqual(results[0], results[1])

    def test_accept_does_not_change_its_inputs(self):
        _, _, ref, mag, parts = _gemm_case(32, 64, 256)
        out = sum(parts).bfloat16()
        before = (out.clone(), ref.clone(), mag.clone())
        _check(out, ref, mag, accumulation_error(256))
        for after, was in zip((out, ref, mag), before):
            self.assertTrue(torch.equal(after, was))


class TestFlydslDeclarations(unittest.TestCase):
    """The kernel declares its terms. The helper has no kernel names."""

    @staticmethod
    def _p(
        policy="ft",
        k_waves=1,
        split_k=1,
        out_dtype="bf16",
        target_gfx="gfx950",
        dtype="bf16",
    ):
        return {
            "policy": policy,
            "k_waves": k_waves,
            "split_k": split_k,
            "out_dtype": out_dtype,
            "target_gfx": target_gfx,
            "dtype": dtype,
        }

    def test_values(self):
        from aiter.ops.flydsl.acceptance_terms import hgemm_bf16_roundings as n

        self.assertEqual(n(self._p()), 0)
        self.assertEqual(n(self._p(k_waves=2)), 1)
        self.assertEqual(n(self._p(k_waves=4)), 3)
        self.assertEqual(n(self._p(k_waves=8)), 7)
        self.assertEqual(n(self._p(split_k=4)), 8)
        self.assertEqual(n(self._p(k_waves=2, split_k=4)), 9)
        self.assertEqual(n(self._p("ht", split_k=2)), 4)
        self.assertEqual(n(self._p("hti", split_k=2)), 4)
        self.assertEqual(n(self._p("sk", k_waves=4)), 0)
        self.assertEqual(n(self._p("rk", split_k=5)), 0)
        self.assertEqual(n(self._p("rg")), 0)
        self.assertEqual(n(self._p("bs")), 0)
        self.assertEqual(n(self._p(k_waves=4, out_dtype="fp32")), 0)

    def test_unmeasured_kernels_raise(self):
        from aiter.ops.flydsl.acceptance_terms import hgemm_bf16_roundings as n

        for params in (
            self._p(k_waves=3),
            self._p(k_waves=16),
            self._p("ht", k_waves=2),
            self._p("tdm"),
            self._p(out_dtype="fp16"),
            self._p(dtype="fp16"),
            self._p(target_gfx="gfx1250"),
            self._p("ht", target_gfx="gfx1250"),
            self._p(out_dtype="fp32", target_gfx="gfx1250"),
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                n(params)

    def test_real_kernel_names(self):
        from aiter.ops.flydsl.acceptance_terms import hgemm_bf16_roundings as n
        from aiter.ops.flydsl.gemm_kernels import get_flydsl_hgemm_kernel_params

        base = "flydsl_hgemm_abf16_wbf16_bf16_t16x16x256x4_ks1_w1x1x2_bias0_ktail0_gm0_p{}_{}"
        params = get_flydsl_hgemm_kernel_params(base.format("ft", "gfx950"))
        self.assertIsNotNone(params)
        self.assertEqual(n(params), 1)
        name = (
            "flydsl_hgemm_abf16_wbf16_bf16_t128x128x64x4_ks1_w2x2x1_bias0_ktail0_gm0"
            "_pft_gfx1250"
        )
        params = get_flydsl_hgemm_kernel_params(name)
        self.assertIsNotNone(params)
        self.assertEqual(params["target_gfx"], "gfx1250")
        with self.assertRaises(ValueError):
            n(params)

    def test_mx_floor_has_a_guard(self):
        from aiter.ops.flydsl.acceptance_terms import (
            MX_SCALED_MFMA_ACC_FLOOR,
            mx_acc_floor,
        )

        self.assertEqual(
            mx_acc_floor("1x32", "bf16", "gfx950"), MX_SCALED_MFMA_ACC_FLOOR
        )
        self.assertEqual(MX_SCALED_MFMA_ACC_FLOOR, 2.0**-13)
        for args in (
            ("1x128", "bf16", "gfx950"),
            ("1x32", "fp16", "gfx950"),
            ("1x32", "bf16", "gfx1250"),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                mx_acc_floor(*args)
        with self.assertRaises(ValueError):
            mx_acc_floor("1x32", "bf16", "gfx950", a_dtype="mxfp4")

    def test_slice_k_kernel_fails_without_its_term(self):
        m, n_, k = 8, 64, 1024
        g = torch.Generator().manual_seed(11)
        a = torch.randn(m, k, generator=g).bfloat16().float()
        b = torch.randn(n_, k, generator=g).bfloat16().float()
        ref, mag = a.double() @ b.double().T, a.abs().double() @ b.abs().double().T
        half = [(a[:, i::2] @ b[:, i::2].T).bfloat16().float() for i in (0, 1)]
        out = (half[0] + half[1]).bfloat16().float()
        ref, mag = ref.float(), mag.float()
        with_term = accumulation_error(k, 1)
        self.assertFalse(_check(out, ref, mag, accumulation_error(k)).passed)
        self.assertTrue(_check(out, ref, mag, with_term).passed)


if __name__ == "__main__":
    unittest.main()
