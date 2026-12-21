# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests of the acceptance rule ``aiter.utility.acceptance``.

The kernels here are emulations on Gaussian bf16 data with fixed seeds. They are
not shipped kernels. The must-catch faults come from
``aiter.utility.acceptance_check.make_faults``. The list is fixed: no test
changes a fault to fit a bound.
"""

import contextlib
import io
import json
import re
import unittest

import torch

from aiter.utility import acceptance_check
from aiter.utility.acceptance import (
    U_OUT,
    UnmeasuredAcceptanceTerms,
    accept,
    u_out_for,
)
from aiter.utility.acceptance_check import FAULT_NAMES, check_gemm, make_faults

UB = U_OUT[torch.bfloat16]


def _gemm(m, n, k, seed=1, row_spread=0.0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(m, k, generator=g)
    if row_spread:
        a = a * 10 ** (-row_spread * torch.rand(m, 1, generator=g))
    a = a.bfloat16().float()
    b = torch.randn(n, k, generator=g).bfloat16().float()
    ref = (a.double() @ b.double().T).float()
    mag = (a.double().abs() @ b.double().abs().T).float()
    return a, b, ref, mag, ref.bfloat16()


def _kw(k, **extra):
    return dict(u_out=UB, depth=k, **extra)


class TestMustCatchFaults(unittest.TestCase):
    """A kernel with count 0 must reject every fault in the list."""

    SHAPES = ((32, 128, 1024), (32, 128, 8192), (16, 128, 28672), (16, 128, 43008))

    def _run(self, scale_mode, row_spread):
        for m, n, k in self.SHAPES:
            a, b, ref, mag, good = _gemm(m, n, k, row_spread=row_spread)
            scale = mag.max() if scale_mode == "max" else mag
            self.assertTrue(accept(good, ref, scale, **_kw(k)).passed, (k, "kernel"))
            faults = make_faults(a, b, ref, good)
            self.assertEqual(tuple(faults), FAULT_NAMES)
            for name, bad in faults.items():
                with self.subTest(fault=name, k=k, scale=scale_mode):
                    v = accept(bad, ref, scale, **_kw(k))
                    self.assertFalse(v.passed)
                    self.assertEqual(v.reason, "bound")

    def test_gaussian_tensor_wide_scale(self):
        self._run("max", 0.0)

    def test_gaussian_element_scale(self):
        self._run("element", 0.0)

    def test_row_spread_tensor_wide_scale(self):
        self._run("max", 2.0)

    def test_row_spread_element_scale(self):
        self._run("element", 2.0)

    def test_worst_case_depth_term_misses_faults_at_large_k(self):
        # depth=k*k makes sqrt(depth)*2**-24 the worst case k*2**-24. It misses a
        # 2% scale error at K = 28672 and a dropped K slice at K = 43008.
        for k, name in ((28672, "scale 2%"), (43008, "dropped K slice")):
            a, b, ref, mag, good = _gemm(16, 128, k)
            bad = make_faults(a, b, ref, good)[name]
            with self.subTest(fault=name):
                self.assertFalse(accept(bad, ref, mag.max(), **_kw(k)).passed)
                self.assertTrue(accept(bad, ref, mag.max(), **_kw(k * k)).passed)


class TestExceptionKernels(unittest.TestCase):
    """A slice-K kernel adds its waves in bf16. It needs its count, and the count has a limit."""

    def _slice_k(self, k_waves, k=8192, m=16, n=128):
        a, b, ref, mag, _ = _gemm(m, n, k)
        parts = [
            (a[:, w::k_waves] @ b[:, w::k_waves].T).bfloat16().float()
            for w in range(k_waves)
        ]
        out = parts[0]
        for p in parts[1:]:
            out = (out + p).bfloat16().float()
        return a, b, ref, mag.max(), out.bfloat16()

    def test_slice_k_fails_without_count_and_passes_with_it(self):
        for k_waves in (2, 4, 8):
            _, _, ref, scale, out = self._slice_k(k_waves)
            with self.subTest(k_waves=k_waves):
                self.assertFalse(accept(out, ref, scale, **_kw(8192)).passed)
                v = accept(out, ref, scale, **_kw(8192, bf16_roundings=k_waves - 1))
                self.assertTrue(v.passed, v)

    def test_limit_of_count_1_at_k_8192(self):
        # The count is a bf16 rounding of scale. A fault of that size passes.
        # Without the count, all six are rejected (TestMustCatchFaults).
        a, b, ref, scale, out = self._slice_k(2)
        faults = make_faults(a, b, ref, out)
        passes = {
            name: accept(bad, ref, scale, **_kw(8192, bf16_roundings=1)).passed
            for name, bad in faults.items()
        }
        self.assertEqual(
            {n for n, ok in passes.items() if ok},
            {"bf16 accumulator over K", "one element x1.1", "scale 2%"},
        )


class TestVerdict(unittest.TestCase):
    def test_worst_element_and_terms(self):
        _, _, ref, mag, good = _gemm(8, 32, 512)
        bad = good.clone()
        bad[3, 5] = (bad[3, 5].float() + 50.0).bfloat16()
        v = accept(bad, ref, mag, **_kw(512))
        self.assertFalse(v.passed)
        self.assertEqual(v.reason, "bound")
        self.assertEqual(v.worst_index, (3, 5))
        self.assertEqual(v.n_over, 1)
        self.assertGreater(v.max_z, 1.0)
        self.assertEqual(v.err_ratio, 1.0)
        self.assertEqual(v.terms["depth"], 512)
        self.assertEqual(v.terms["bf16_roundings"], 0)
        self.assertEqual(v.terms["u_out"], UB)
        self.assertAlmostEqual(
            v.terms["bound_at_worst"],
            UB * abs(ref[3, 5]) + v.terms["acc"] * mag[3, 5],
            places=4,
        )

    def test_pass_has_err_ratio_zero(self):
        _, _, ref, mag, good = _gemm(8, 32, 512)
        v = accept(good, ref, mag, **_kw(512))
        self.assertTrue(v.passed)
        self.assertEqual((v.reason, v.n_over, v.err_ratio), ("ok", 0, 0.0))

    def test_json_is_strict(self):
        _, _, ref, mag, good = _gemm(8, 32, 512)
        bad = good.clone()
        bad[0, 0] = float("nan")
        for out in (good, bad):
            text = json.dumps(
                accept(out, ref, mag, **_kw(512)).to_dict(), allow_nan=False
            )
            self.assertIn("worst_index", json.loads(text))

    def test_nan_and_inf_reject_and_name_the_element(self):
        _, _, ref, mag, good = _gemm(8, 32, 512)
        for value in (float("nan"), float("inf"), float("-inf")):
            bad = good.clone()
            bad[2, 7] = value
            v = accept(bad, ref, mag, **_kw(512))
            self.assertEqual((v.passed, v.reason), (False, "nonfinite"))
            self.assertEqual((v.worst_index, v.n_over), ((2, 7), 1))
        ref_bad = ref.clone()
        ref_bad[1, 1] = float("nan")
        self.assertEqual(accept(good, ref_bad, mag, **_kw(512)).reason, "nonfinite")

    def test_zero_reference_needs_exact_zero(self):
        out = torch.zeros(4, 4, dtype=torch.bfloat16)
        ref = torch.zeros(4, 4)
        self.assertTrue(accept(out, ref, 0.0, **_kw(64)).passed)
        out[1, 1] = 1e-3
        v = accept(out, ref, 0.0, **_kw(64))
        self.assertEqual((v.passed, v.worst_index), (False, (1, 1)))

    def test_input_errors(self):
        out, ref = torch.zeros(4, 4), torch.zeros(4, 4)
        with self.assertRaises(ValueError):
            accept(out, torch.zeros(4, 5), 1.0, **_kw(8))
        with self.assertRaises(ValueError):
            accept(torch.zeros(0), torch.zeros(0), 1.0, **_kw(8))
        with self.assertRaises(ValueError):
            accept(out, ref, -1.0, **_kw(8))
        with self.assertRaises(ValueError):
            accept(out, ref, 1.0, u_out=UB, depth=8, bf16_roundings=-1)
        with self.assertRaises(ValueError):
            accept(out, ref, 1.0, u_out=UB, depth=-1)

    def test_reference_dtype_is_fp32_or_fp64(self):
        _, _, ref, mag, good = _gemm(8, 32, 512)
        for dtype in (torch.float32, torch.float64):
            v = accept(good, ref.to(dtype), mag, **_kw(512))
            self.assertTrue(v.passed, dtype)
        for dtype in (torch.bfloat16, torch.float16, torch.int32):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(
                ValueError, "float32 or float64"
            ):
                accept(good, ref.to(dtype), mag, **_kw(512))

    def test_rounded_reference_is_an_error_not_a_reject(self):
        """The kernel is within one fp32 step of the reference. The two round to
        adjacent bf16 values when the reference is rounded first. The bound
        cannot hold a full bf16 step, so ``accept`` refuses that reference."""
        ref = torch.tensor([1.0 + 2.0**-8 - 2.0**-20])
        out = torch.tensor([1.0 + 2.0**-8 + 2.0**-20]).bfloat16()
        self.assertEqual(ref.bfloat16().item(), 1.0)
        self.assertEqual(out.item(), 1.0 + 2.0**-7)
        self.assertTrue(accept(out, ref, 1.0, **_kw(1)).passed)
        rounded = ref.bfloat16()
        self.assertFalse(accept(out, rounded.float(), 1.0, **_kw(1)).passed)
        with self.assertRaisesRegex(ValueError, "float32 or float64"):
            accept(out, rounded, 1.0, **_kw(1))

    def test_u_out_table(self):
        self.assertEqual(u_out_for(torch.bfloat16), 2.0**-8)
        self.assertEqual(u_out_for(torch.float32), 2.0**-24)
        for dtype in (torch.float16, torch.float8_e4m3fn):
            with self.assertRaises(UnmeasuredAcceptanceTerms):
                u_out_for(dtype)

    def test_input_tensors_are_not_changed(self):
        _, _, ref, mag, good = _gemm(8, 32, 512)
        before = [t.clone() for t in (good, ref, mag)]
        accept(good, ref, mag, **_kw(512))
        for after, was in zip((good, ref, mag), before):
            self.assertTrue(torch.equal(after, was))


class TestChecker(unittest.TestCase):
    def _emit(self, rows, count):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = acceptance_check._emit(rows, {}, count)
        return code, [json.loads(line) for line in buf.getvalue().splitlines()]

    def test_selftest_exits_zero_and_prints_json_lines(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = acceptance_check.main(["selftest"])
        rows = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual(sum(bool(r.get("summary")) for r in rows), 3)
        self.assertEqual(len(rows), 3 * (2 + len(FAULT_NAMES)))
        for r in rows:
            if r.get("summary"):
                self.assertTrue(r["kernel_passed"])
                self.assertEqual(r["faults_missed"], [])
            else:
                self.assertEqual(r["passed"], not r["fault"])

    def test_exit_codes(self):
        a, b, _, _, good = _gemm(16, 128, 8192)
        code, rows = self._emit(check_gemm(a, b, good), 0)
        self.assertEqual(code, 0)
        # A loose count lets faults pass: a count-0 kernel is an error, a tolerated one is code 4.
        loose = check_gemm(a, b, good, bf16_roundings=10)
        self.assertEqual(self._emit(loose, 0)[0], 1)
        code, rows = self._emit(loose, 10)
        self.assertEqual(code, 4)
        self.assertIn("scale 2%", rows[-1]["faults_missed"])
        # A rejected kernel is code 1.
        bad = check_gemm(a, b, good * 1.5)
        self.assertEqual(self._emit(bad, 0)[0], 1)

    def test_unmeasured_kernel_is_an_error_line(self):
        name = (
            "flydsl_hgemm_abf16_wbf16_bf16_t128x128x64x4_ks1_w2x2x1_bias0_ktail0_gm0"
            "_pft_gfx1250"
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = acceptance_check.main(["flydsl", name, "64", "64", "64"])
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(buf.getvalue())["error"], "unmeasured")


class TestFlydslDeclarations(unittest.TestCase):
    """The kernel declares its terms. The rule has no kernel names."""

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
        self.assertEqual(n(self._p(split_k=4)), 3)
        self.assertEqual(n(self._p(k_waves=2, split_k=4)), 4)
        self.assertEqual(n(self._p("ht", split_k=2)), 1)
        self.assertEqual(n(self._p("hti", split_k=2)), 1)
        self.assertEqual(n(self._p("sk", k_waves=4)), 0)
        self.assertEqual(n(self._p("rk", split_k=5)), 0)
        self.assertEqual(n(self._p("rg")), 0)
        self.assertEqual(n(self._p("bs")), 0)
        self.assertEqual(n(self._p(k_waves=4, split_k=2, out_dtype="fp32")), 0)

    def test_unmeasured_kernels_raise_the_typed_exception(self):
        from aiter.ops.flydsl.acceptance_terms import hgemm_bf16_roundings as n

        for params in (
            self._p(k_waves=3),
            self._p(k_waves=16),
            self._p("ht", k_waves=2),
            self._p("tdm", target_gfx="gfx1250"),
            self._p("sk", target_gfx="gfx942"),
            self._p(out_dtype="fp16"),
            self._p(dtype="fp16"),
            self._p(target_gfx="gfx1250"),
            self._p("ht", target_gfx="gfx1250"),
            self._p(out_dtype="fp32", target_gfx="gfx1250"),
            self._p("new_policy"),
        ):
            with self.subTest(params=params):
                with self.assertRaises(UnmeasuredAcceptanceTerms) as ctx:
                    n(params)
                self.assertTrue(ctx.exception.kernel)
                self.assertTrue(ctx.exception.missing)

    def test_every_flydsl_policy_is_in_a_table(self):
        from aiter.ops.flydsl import acceptance_terms as t
        from aiter.ops.flydsl.gemm_kernels import _HGEMM_KERNEL_RE

        found = re.search(r"\(\?P<policy>([a-z|]+)\)", _HGEMM_KERNEL_RE.pattern)
        self.assertIsNotNone(found)
        policies = set(found.group(1).split("|"))
        self.assertGreaterEqual(len(policies), 8)
        listed = set(t.COUNT_ZERO_POLICIES) | set(t.ROUNDING_POLICIES)
        self.assertEqual(policies - listed, set(), "policy with no acceptance entry")
        self.assertEqual(listed - policies, set(), "table entry for a removed policy")
        self.assertEqual(set(t.COUNT_ZERO_POLICIES) & set(t.ROUNDING_POLICIES), set())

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
        with self.assertRaises(UnmeasuredAcceptanceTerms):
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
            with self.subTest(args=args), self.assertRaises(UnmeasuredAcceptanceTerms):
                mx_acc_floor(*args)
        with self.assertRaises(UnmeasuredAcceptanceTerms):
            mx_acc_floor("1x32", "bf16", "gfx950", a_dtype="mxfp4")


if __name__ == "__main__":
    unittest.main()
