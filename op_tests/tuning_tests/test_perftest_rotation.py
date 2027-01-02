# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Unit tests for the input rotation behind run_perftest.

Run: python3 -m unittest op_tests.tuning_tests.test_perftest_rotation -v
"""

import copy
import ctypes
import gc
import importlib
import os
import types
import unittest
from unittest.mock import patch

import torch

from aiter import dtypes, smi_monitor, test_common
from aiter.test_common import device_memory_profiling, input_copies, perftest
from aiter.utility import benchmark_cache

MiB = 1 << 20

_ENV_PATCH = None


def setUpModule():
    global _ENV_PATCH
    _ENV_PATCH = patch.dict(
        os.environ, {"GITHUB_ACTIONS": "", "CI_AITER_TEST_ITERS": ""}
    )
    _ENV_PATCH.start()


def tearDownModule():
    _ENV_PATCH.stop()


def _storage(t):
    return t.untyped_storage().data_ptr()


class TestInputCopies(unittest.TestCase):
    def test_sharing_between_args_and_kwargs_survives(self):
        buf = torch.zeros(4)
        args, kwargs = (buf, buf), {"out": buf[:2]}
        copies = input_copies(args, kwargs, 3)
        self.assertEqual(len(copies), 3)
        for a, k in copies[:-1]:
            self.assertIsNot(a[0], buf)
            self.assertIs(a[0], a[1])
            self.assertEqual(_storage(k["out"]), _storage(a[0]))
            k["out"].fill_(7)
            self.assertEqual(a[0].tolist(), [7, 7, 0, 0])
        self.assertEqual(buf.tolist(), [0, 0, 0, 0])

    def test_callers_inputs_are_the_last_slot(self):
        args, kwargs = (torch.zeros(2),), {"scale": 2.0}
        copies = input_copies(args, kwargs, 4)
        self.assertIs(copies[-1][0], args)
        self.assertIs(copies[-1][1], kwargs)
        self.assertEqual(input_copies(args, kwargs, 1), [(args, kwargs)])

    def test_copies_come_from_pristine_not_the_caller(self):
        out = torch.full((4,), float("nan"))
        args, kwargs = (torch.ones(4),), {"out": out}
        pristine = copy.deepcopy((args, kwargs))
        out.fill_(1)
        copies = input_copies(args, kwargs, 4, pristine)
        self.assertEqual(len(copies), 4)
        self.assertIs(copies[0], pristine)
        for a, k in copies[:-1]:
            self.assertIsNot(k["out"], out)
            self.assertTrue(torch.isnan(k["out"]).all())
        self.assertIs(copies[-1][1], kwargs)
        self.assertEqual(input_copies(args, kwargs, 1, pristine), [(args, kwargs)])

    def test_last_timed_call_reads_the_callers_set(self):
        args, kwargs = (torch.zeros(2),), {}
        for num_iters, num in ((6, 3), (5, 3), (4, 3), (101, 101), (101, 50), (3, 8)):
            with self.subTest(num_iters=num_iters, num=num):
                ring = input_copies(args, kwargs, num, num_iters=num_iters)
                self.assertEqual(len(ring), num)
                self.assertIs(ring[(num_iters - 1) % num][0], args)
                self.assertEqual(sum(a is args for a, _ in ring), 1)


class TestUnrotatableWarning(unittest.TestCase):
    def setUp(self):
        test_common._warned_unrotatable.clear()
        self.addCleanup(test_common._warned_unrotatable.clear)

    def test_closure_warns_once_per_function(self):
        x = torch.ones(2)
        first, second = (lambda: x + 1), (lambda: x + 2)
        with self.assertLogs(test_common.logger, "WARNING") as logs:
            for _ in range(3):
                test_common.warn_if_unrotatable(first, (), {})
            test_common.warn_if_unrotatable(second, (), {"scale": 2.0})
        self.assertEqual(len(logs.output), 2)
        self.assertIn("num_rotate_args=1", logs.output[0])
        self.assertIn("test_perftest_rotation.py", logs.output[0])

    def test_lambda_rebuilt_per_call_warns_once(self):
        x = torch.ones(2)
        with self.assertLogs(test_common.logger, "WARNING") as logs:
            for scale in (1.0, 2.0, 3.0):
                test_common.warn_if_unrotatable(lambda s=scale: x * s, (), {})
        self.assertEqual(len(logs.output), 1)

    def test_run_perftest_warns_once_per_caller_function(self):
        def warn_only(**_):
            return lambda f: lambda *a, **k: test_common.warn_if_unrotatable(f, a, k)

        def first():
            pass

        def second():
            pass

        with (
            patch.object(test_common, "perftest", warn_only),
            self.assertLogs(test_common.logger, "WARNING") as logs,
        ):
            for func in (first, second, first):
                test_common.run_perftest(func)
        self.assertEqual(len(logs.output), 2)
        self.assertIn("second", logs.output[1])
        self.assertIn("test_perftest_rotation.py", logs.output[1])

    def test_gpu_tensor_arguments_do_not_warn(self):
        with (
            patch.object(test_common, "_device_tensor_bytes", return_value=8),
            self.assertNoLogs(test_common.logger, "WARNING"),
        ):
            test_common.warn_if_unrotatable(lambda x: x, (torch.ones(2),), {})


class TestCiIterationCap(unittest.TestCase):
    class _Profile:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def test_get_ci_test_iters_requires_github_actions(self):
        with patch.dict(
            os.environ,
            {"GITHUB_ACTIONS": "", "CI_AITER_TEST_ITERS": "10"},
        ):
            self.assertIsNone(test_common.get_ci_test_iters())

    def test_get_ci_test_iters_parses_valid_cap(self):
        with patch.dict(
            os.environ,
            {"GITHUB_ACTIONS": "true", "CI_AITER_TEST_ITERS": "10"},
        ):
            self.assertEqual(test_common.get_ci_test_iters(), 10)

    def test_get_ci_test_iters_ignores_empty_cap(self):
        with patch.dict(
            os.environ,
            {"GITHUB_ACTIONS": "true", "CI_AITER_TEST_ITERS": ""},
        ):
            self.assertIsNone(test_common.get_ci_test_iters())

    def test_get_ci_test_iters_rejects_invalid_caps(self):
        for value in ("abc", "0", "-1", "1"):
            with (
                self.subTest(value=value),
                patch.dict(
                    os.environ,
                    {"GITHUB_ACTIONS": "true", "CI_AITER_TEST_ITERS": value},
                ),
                self.assertRaisesRegex(ValueError, "CI_AITER_TEST_ITERS"),
            ):
                test_common.get_ci_test_iters()

    def _run_cpu_perftest(self, num_iters, num_warmup=2, profile_warm_iters=1):
        calls = []
        trace_args = []

        def candidate():
            calls.append("call")
            return len(calls)

        with (
            patch.dict(
                os.environ,
                {"GITHUB_ACTIONS": "true", "CI_AITER_TEST_ITERS": "10"},
            ),
            patch.object(test_common.tpf, "profile", lambda **_: self._Profile()),
            patch.object(
                test_common,
                "get_trace_perf",
                side_effect=lambda prof, iters, warm_iter=1: trace_args.append(
                    (iters, warm_iter)
                )
                or 1.0,
            ),
            patch.object(test_common.torch.cuda, "synchronize"),
            patch.object(test_common.torch.cuda, "empty_cache"),
        ):
            data, us = perftest(
                num_iters=num_iters,
                num_warmup=num_warmup,
                num_rotate_args=1,
                profile_warm_iters=profile_warm_iters,
            )(candidate)()

        return calls, trace_args, data, us

    def test_ci_cap_limits_default_budget_and_skips_warmup(self):
        calls, trace_args, data, us = self._run_cpu_perftest(101)
        self.assertEqual(len(calls), 10)
        self.assertEqual(trace_args, [(10, 0)])
        self.assertEqual(data, 10)
        self.assertEqual(us, 1.0)

    def test_ci_cap_does_not_raise_explicit_small_budget(self):
        calls, trace_args, data, us = self._run_cpu_perftest(5)
        self.assertEqual(len(calls), 7)
        self.assertEqual(trace_args, [(5, 1)])
        self.assertEqual(data, 7)
        self.assertEqual(us, 1.0)

    def test_ci_cap_skips_warmup_only_when_it_caps(self):
        calls, trace_args, data, us = self._run_cpu_perftest(
            20, num_warmup=5, profile_warm_iters=2
        )
        self.assertEqual(len(calls), 10)
        self.assertEqual(trace_args, [(10, 0)])
        self.assertEqual(data, 10)
        self.assertEqual(us, 1.0)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestInputSize(unittest.TestCase):
    def test_nested_views_share_storage_and_repeated_tensors_count_once(self):
        x = torch.ones(1024, device="cuda")
        view = x[:16]
        args = ([view, {"again": view}],)
        # Explicit: importing some tuners makes CUDA the default device.
        kwargs = {"nested": (x[16:32], torch.ones(16, device="cpu"))}
        self.assertEqual(
            test_common._device_tensor_bytes(args, kwargs), 2 * view.nbytes
        )
        self.assertEqual(test_common._device_storage_bytes(args, kwargs), x.nbytes)
        self.assertEqual(
            test_common._device_tensor_bytes(args, kwargs, x.device.index + 1), 0
        )

    def test_kwargs_count_and_a_shared_tensor_counts_once(self):
        a = torch.ones(MiB // 4, device="cuda")
        b = torch.ones(MiB // 4, device="cuda")

        def func(a, b):
            return a + b

        for args, kwargs in (((a, b), {}), ((a,), {"b": b}), ((), {"a": a, "b": b})):
            with self.subTest(kwargs=sorted(kwargs)):
                _, size, _, _ = device_memory_profiling(func, *args, **kwargs)
                self.assertEqual(size, 2 * MiB + 1)
        _, size, _, _ = device_memory_profiling(func, a, b=a)
        self.assertEqual(size, MiB + 1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPerftestCopiesStartAsPassed(unittest.TestCase):
    def test_no_copy_sees_what_the_sizing_call_wrote(self):
        x = torch.ones(1024, device="cuda")
        out = torch.full_like(x, float("nan"))
        seen = {}

        def func(x, out):
            if out.data_ptr() not in seen:
                seen[out.data_ptr()] = bool(torch.isnan(out).all())
            out.copy_(x)
            return out

        perftest(num_iters=4, num_warmup=1)(func)(x, out)
        copies = {p: nan for p, nan in seen.items() if p != out.data_ptr()}
        self.assertEqual(len(copies), 3)
        self.assertTrue(all(copies.values()), copies)

    def test_returned_data_is_the_callers_out(self):
        def func(x, out):
            out.add_(x)
            return out

        for num_iters, num in ((6, 3), (5, 3), (4, 3), (101, 50)):
            with self.subTest(num_iters=num_iters, num=num):
                x = torch.ones(16, device="cuda")
                out = torch.zeros_like(x)
                timed = perftest(num_iters=num_iters, num_warmup=2, num_rotate_args=num)
                data, _ = timed(func)(x, out)
                self.assertIs(data, out)

    def test_nan_in_a_never_written_half_survives(self):
        def func(x, out):
            n = out.numel() // 2
            out[:n] = x[:n] + 1
            return out

        for num in (0, 1, 3):
            with self.subTest(num_rotate_args=num):
                x = torch.ones(16, device="cuda")
                out = torch.full_like(x, float("nan"))
                timed = perftest(num_iters=5, num_warmup=2, num_rotate_args=num)
                data, _ = timed(func)(x, out)
                self.assertFalse(torch.isnan(data[:8]).any())
                self.assertTrue(torch.isnan(data[8:]).all())

    def test_nan_survives_a_sizing_call_that_writes_everything(self):
        # Only the first call, which is the sizing call, writes the whole output.
        for aliased in (False, True):
            with self.subTest(aliased=aliased):
                calls = []

                def func(x, out, tail=None, calls=calls):
                    n = out.numel() // (2 if calls else 1)
                    calls.append(n)
                    out[:n] = x[:n] + 1
                    return out

                x = torch.ones(16, device="cuda")
                out = torch.full_like(x, float("nan"))
                kwargs = {"tail": out[8:]} if aliased else {}
                data, _ = perftest(num_iters=5, num_warmup=2)(func)(x, out, **kwargs)
                self.assertIs(data, out)
                self.assertEqual(calls[0], 16)
                self.assertFalse(torch.isnan(data[:8]).any())
                self.assertTrue(torch.isnan(data[8:]).all())

    def test_restore_copies_every_storage_back(self):
        a = torch.zeros(8, device="cuda")
        args, kwargs = (a, [a[2:4], 3]), {"b": torch.zeros(4, dtype=torch.uint8)}
        pristine = test_common.copy.deepcopy((args, kwargs))
        a.fill_(5)
        kwargs["b"].fill_(7)
        test_common.restore_from_snapshot(args, kwargs, pristine)
        self.assertEqual(a.abs().sum().item(), 0)
        self.assertEqual(kwargs["b"].sum().item(), 0)
        self.assertEqual(args[1][0].data_ptr(), a.data_ptr() + 2 * a.element_size())


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPerftestUnrotatableWarning(unittest.TestCase):
    def test_closure_warns_only_in_auto_mode(self):
        test_common._warned_unrotatable.clear()
        self.addCleanup(test_common._warned_unrotatable.clear)
        x = torch.ones(16, device="cuda")
        out = torch.empty_like(x)
        closure = lambda: out.copy_(x)
        with self.assertNoLogs(test_common.logger, "WARNING"):
            perftest(num_iters=3, num_rotate_args=1)(closure)()
            perftest(num_iters=3)(lambda x, out: out.copy_(x))(x, out)
        with self.assertLogs(test_common.logger, "WARNING") as logs:
            perftest(num_iters=3)(closure)()
        self.assertEqual(len(logs.output), 1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPerftestWarmupAndFlush(unittest.TestCase):
    def _trace(self, num_iters, testGraph=False, **kw):
        trace = []
        x = torch.ones(16, device="cuda")
        out = torch.empty_like(x)

        def func(x, out):
            trace.append(out.data_ptr())
            return out.copy_(x)

        with patch.object(
            test_common, "flush_llc", side_effect=lambda _: trace.append("flush")
        ):
            perftest(num_iters=num_iters, testGraph=testGraph, **kw)(func)(x, out)
        return trace

    def test_warmup_reads_every_copy_then_flushes(self):
        trace = self._trace(num_iters=5, num_warmup=2)
        self.assertEqual(trace.count("flush"), 1)
        flush = trace.index("flush")
        timed = trace[flush + 1 :]
        self.assertEqual(len(timed), 5)
        self.assertEqual(len(set(timed)), 5)
        self.assertEqual(set(trace[flush - 5 : flush]), set(timed))

    def test_graph_replay_is_flushed_too(self):
        trace = self._trace(num_iters=4, testGraph=True)
        self.assertEqual(trace.count("flush"), 2)
        self.assertEqual(trace[-1], "flush")

    def test_explicit_rotation_warms_every_copy_and_never_flushes(self):
        for num, warmup_calls in ((1, 2), (3, 3)):
            with self.subTest(num_rotate_args=num):
                trace = self._trace(num_iters=6, num_warmup=2, num_rotate_args=num)
                self.assertNotIn("flush", trace)
                self.assertEqual(len(trace), warmup_calls + 6)
                self.assertEqual(len(set(trace[:warmup_calls])), num)

    def test_copy_oom_keeps_complete_slots_and_returns_the_callers_output(self):
        x = torch.ones(16, device="cuda")
        out = torch.full_like(x, float("nan"))
        trace = []
        attempts = 0

        def limited_copy(source):
            nonlocal attempts
            attempts += 1
            if attempts == 3:
                raise torch.cuda.OutOfMemoryError("private pool full")
            return copy.deepcopy(source)

        def candidate(x, out):
            trace.append(out.data_ptr())
            if len(trace) == 1:
                return out.fill_(0)
            out[:8].copy_(x[:8])
            return out

        with (
            patch.object(test_common, "copy") as copier,
            patch.object(test_common, "llc_bytes", return_value=MiB),
            patch.object(test_common, "flush_llc", lambda _: trace.append("flush")),
        ):
            copier.deepcopy.side_effect = limited_copy
            result, _ = perftest(num_iters=5)(candidate)(x, out)
        warm = trace[1:4]
        self.assertEqual(len(set(warm)), 3)
        self.assertEqual(trace[4:], ["flush", *warm, *warm[:2]])
        self.assertIs(result, out)
        self.assertTrue(torch.equal(out[:8], x[:8]))
        self.assertTrue(torch.isnan(out[8:]).all())
        self.assertIn("fits 3 of 5 input copies", test_common.perftest_cold_fallback())

    def test_explicit_rotation_does_not_shrink_on_oom(self):
        with patch.object(test_common, "copy") as copier:
            copier.deepcopy.side_effect = torch.cuda.OutOfMemoryError("copy failed")
            with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "copy failed"):
                self._trace(num_iters=4, num_rotate_args=3)

    def test_other_copy_errors_propagate(self):
        with patch.object(test_common, "copy") as copier:
            copier.deepcopy.side_effect = RuntimeError("invalid copy")
            with self.assertRaisesRegex(RuntimeError, "invalid copy"):
                input_copies((), {}, 3, allow_partial=True)

    def test_copies_stop_at_twice_the_llc(self):
        trace = []
        x = torch.ones(16384, device="cuda")
        out = torch.empty_like(x)

        def func(x, out):
            trace.append(out.data_ptr())
            return out.copy_(x)

        with (
            patch.object(test_common, "flush_llc"),
            patch.object(test_common, "llc_bytes", return_value=1 << 20),
        ):
            perftest(num_iters=40, num_warmup=2)(func)(x, out)
        # 128 KiB of inputs against a 1 MiB LLC: 16 copies make the 2 MiB ring.
        self.assertEqual(len(set(trace[-40:])), 16)

    def test_working_set_sizes_the_ring(self):
        trace = []
        x = torch.ones(16384, device="cuda")
        out = torch.empty_like(x)

        def func(x, out):
            trace.append(out.data_ptr())
            return out.copy_(x)

        # 128 KiB passed against a 256 KiB LLC; a ring must read 512 KiB.
        for working_set, copies in ((None, 4), (32 << 10, 16), (1 << 30, 4)):
            with self.subTest(working_set_bytes=working_set):
                trace.clear()
                with (
                    patch.object(test_common, "flush_llc"),
                    patch.object(test_common, "llc_bytes", return_value=256 << 10),
                ):
                    perftest(num_iters=40, working_set_bytes=working_set)(func)(x, out)
                self.assertEqual(len(set(trace[-40:])), copies)

    def test_memory_capped_ring_warns_once(self):
        test_common._warned_memory_capped.clear()
        self.addCleanup(test_common._warned_memory_capped.clear)
        x = torch.ones(16384, device="cuda")
        out = torch.empty_like(x)
        func = lambda x, out: out.copy_(x)
        total = torch.cuda.mem_get_info()[1]
        # With no new reservation, the snapshot adds nothing to the budget.
        with (
            patch.object(test_common, "flush_llc"),
            patch.object(test_common, "llc_bytes", return_value=1 << 20),
            patch.object(test_common, "take_flush_buffer", return_value=False),
        ):
            with self.assertNoLogs(test_common.logger, "WARNING"):
                perftest(num_iters=40)(func)(x, out)
            with (
                patch.object(
                    torch.cuda, "mem_get_info", return_value=(512 << 10, total)
                ),
                patch.object(torch.cuda, "memory_reserved", return_value=MiB),
                self.assertLogs(test_common.logger, "WARNING") as logs,
            ):
                perftest(num_iters=40)(func)(x, out)
                perftest(num_iters=40)(func)(x, out)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("fits 4 of the 16 input copies", logs.output[0])

    def test_snapshot_credit_is_limited_to_newly_reserved_storage(self):
        x = torch.ones(32 * 1024, device="cuda")
        # 128 KiB snapshot; 512 KiB free after sizing. Round-up is not credit.
        for growth_kib, slots in ((0, 4), (32, 4), (128, 5), (2048, 5)):
            with (
                self.subTest(growth_kib=growth_kib),
                patch.object(
                    torch.cuda, "mem_get_info", return_value=(512 << 10, 4 * MiB)
                ),
                patch.object(
                    torch.cuda, "memory_reserved", side_effect=[0, growth_kib << 10]
                ),
                patch.object(
                    test_common, "device_memory_profiling", return_value=(0, 0, 0, 0)
                ),
            ):
                num, _ = test_common._size_rotation(
                    torch.neg, (x,), {}, x.device.index, 16, 2 * MiB
                )
                self.assertEqual(num, slots)

    def test_one_slot_ring_takes_no_snapshot(self):
        x = torch.ones(16384, device="cuda")
        out = torch.empty_like(x)
        deepcopy = test_common.copy.deepcopy

        # 128 KiB passed: a 1 KiB LLC wants one slot and copies nothing; a 256 KiB
        # LLC wants four, the caller's set plus the snapshot and two copies of it.
        for llc, deepcopies in ((1 << 10, 0), (256 << 10, 3)):
            with self.subTest(llc=llc):
                with (
                    patch.object(test_common, "flush_llc"),
                    patch.object(test_common, "llc_bytes", return_value=llc),
                    patch.object(
                        test_common.copy, "deepcopy", side_effect=deepcopy
                    ) as spy,
                ):
                    perftest(num_iters=40)(lambda x, out: out.copy_(x))(x, out)
                top_level = [c for c in spy.call_args_list if len(c.args) == 1]
                self.assertEqual(len(top_level), deepcopies)

    def test_snapshot_oom_warms_untouched_nested_inputs_without_sizing(self):
        x = torch.ones(16, device="cuda")
        calls = []

        def candidate(nested):
            self.assertIs(nested[0], x)
            calls.append(x.data_ptr())
            return x.neg_()

        with (
            patch.object(test_common, "copy") as copier,
            patch.object(test_common, "device_memory_profiling") as sizing,
            patch.object(test_common, "llc_bytes", return_value=MiB),
            patch.object(test_common, "flush_llc", lambda _: calls.append("flush")),
        ):
            copier.deepcopy.side_effect = torch.cuda.OutOfMemoryError("snapshot full")
            result, _ = perftest(num_iters=4, num_warmup=1)(candidate)([x])
            copier.deepcopy.assert_called_once()
            sizing.assert_not_called()
            self.assertIs(result, x)
            self.assertEqual(calls, [x.data_ptr(), "flush"] + [x.data_ptr()] * 4)
            self.assertTrue((x == -1).all())
            self.assertIn(
                "fits 1 of 4 input copies", test_common.perftest_cold_fallback()
            )

            copier.deepcopy.side_effect = RuntimeError("invalid snapshot")
            with self.assertRaisesRegex(RuntimeError, "invalid snapshot"):
                perftest(num_iters=4)(candidate)([x])

    def test_repeated_inputs_keep_the_positional_cap_but_count_one_read(self):
        x = torch.ones(48 * 1024, device="cuda")
        calls = []

        def candidate(a, b):
            self.assertIs(a, b)
            calls.append(a.data_ptr())
            return a.neg_()

        total = torch.cuda.mem_get_info()[1]
        # The repeated tensor needs three slots for cold reads. The positional
        # budget fits only one, two or all three depending on available memory.
        for free_kib, slots in ((400, 1), (1024, 2), (2048, 3)):
            with (
                self.subTest(free_kib=free_kib),
                patch.object(test_common, "llc_bytes", return_value=256 << 10),
                patch.object(
                    torch.cuda, "mem_get_info", return_value=(free_kib << 10, total)
                ),
                patch.object(test_common, "flush_llc"),
                patch.object(test_common, "copy", wraps=copy) as copier,
            ):
                calls.clear()
                x.fill_(1)
                result, _ = perftest(num_iters=6, num_warmup=0)(candidate)(x, x)
                self.assertIs(result, x)
                self.assertEqual(len(set(calls[-6:])), slots)
                self.assertEqual(copier.deepcopy.call_count, slots - 1)
                reason = test_common.perftest_cold_fallback()
                if slots < 3:
                    self.assertIn(f"fits {slots} of 3 input copies", reason)
                else:
                    self.assertFalse(reason)
                if slots == 1:
                    self.assertEqual(calls, [x.data_ptr()] * 7)
                    self.assertTrue((x == -1).all())

    def _size_with(self, fail):
        """Run perftest with a sizing call that raises `fail(held, args)`, `held` being
        the bytes allocated beyond the caller's own when it runs."""
        x = torch.ones(16384, device="cuda")
        out = torch.zeros_like(x)
        # Earlier tests leave tensors in cycles, freed whenever the collector runs.
        gc.collect()
        baseline = torch.cuda.memory_allocated()
        held = []
        real = device_memory_profiling

        def sizing(func, *args, **kwargs):
            gc.collect()
            held.append(torch.cuda.memory_allocated() - baseline)
            error = fail(held[-1], args)
            if error is not None:
                raise error
            return real(func, *args, **kwargs)

        # 128 KiB passed against a 256 KiB LLC wants four slots, so a snapshot is taken.
        with (
            patch.object(test_common, "flush_llc"),
            patch.object(test_common, "llc_bytes", return_value=256 << 10),
            patch.object(test_common, "device_memory_profiling", side_effect=sizing),
        ):
            perftest(num_iters=8)(lambda x, out: out.copy_(x))(x, out)
        self.assertTrue(torch.equal(x, torch.ones_like(x)))
        self.assertTrue(torch.equal(out, x))
        return held

    def test_sizing_call_oom_retries_without_the_snapshot(self):
        # The workspace fits only while no snapshot is held, as on main.
        def fail(held, args):
            if held:
                return torch.cuda.OutOfMemoryError("HIP out of memory")

        held = self._size_with(fail)
        self.assertEqual(len(held), 2)
        self.assertGreater(held[0], 0)
        self.assertEqual(held[1], 0)

    def test_sizing_call_oom_retries_from_the_inputs_as_passed(self):
        # A call that writes its input before the workspace allocation fails must
        # not leave that write for the retry.
        def fail(held, args):
            if held:
                args[0][0] += 1
                return torch.cuda.OutOfMemoryError("HIP out of memory")

        self.assertEqual(len(self._size_with(fail)), 2)

    def test_other_sizing_errors_are_not_retried(self):
        def fail(held, args):
            return RuntimeError("invalid argument")

        with self.assertRaisesRegex(RuntimeError, "invalid argument"):
            self._size_with(fail)

    def test_flush_buffer_leaves_the_cached_workspace_alone(self):
        # A freed 600 MiB workspace stays in torch's cache; a 512 MiB buffer from the
        # default pool would be cut out of it, one from its own pool is not.
        device = torch.cuda.current_device()
        gc.collect()
        torch.cuda.empty_cache()
        workspace = torch.empty(600 * MiB, dtype=torch.uint8, device=device)
        del workspace
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        held = []
        with patch.object(test_common, "llc_bytes", return_value=256 * MiB):
            self.assertTrue(test_common.take_flush_buffer(lambda: None, device, held))
        self.assertEqual(held[-1].nbytes, 512 * MiB)
        after = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        self.assertEqual(after, cached)
        held.clear()
        torch.cuda.empty_cache()

    def test_flush_reads_the_whole_buffer(self):
        device = torch.cuda.current_device()
        held = []
        self.assertTrue(test_common.take_flush_buffer(lambda: None, device, held))
        buf = held[-1]
        buf.fill_(1)
        partials = benchmark_cache.flush_llc(buf)
        self.assertEqual(partials.sum().item(), buf.numel())
        self.assertEqual(buf.nbytes, 2 * benchmark_cache.llc_bytes(device))

    def test_flush_buffer_is_released_on_return_and_on_error(self):
        x = torch.ones(16384, device="cuda")
        out = torch.empty_like(x)
        real, taken = test_common.take_flush_buffer, []

        def take(func, device, held):
            taken.append(held)
            return real(func, device, held)

        def fails_when_timed(x, out):
            if taken:
                raise RuntimeError("invalid argument")
            return out.copy_(x)

        with (
            patch.object(test_common, "flush_llc"),
            patch.object(test_common, "take_flush_buffer", side_effect=take),
        ):
            perftest(num_iters=4)(lambda x, out: out.copy_(x))(x, out)
            self.assertEqual(taken.pop(), [])
            with self.assertRaisesRegex(RuntimeError, "invalid argument"):
                perftest(num_iters=4)(fails_when_timed)(x, out)
        self.assertEqual(taken.pop(), [])

    def test_snapshot_and_copies_are_budgeted_by_whole_storages(self):
        # The view and output pass 128 KiB but clone 320 KiB. Neither budget fits
        # a pair of snapshots; only the larger one can reserve the entire flush.
        base = torch.ones(65536, device="cuda")
        x, out = base[:16384], torch.empty(16384, device="cuda")
        total = torch.cuda.mem_get_info()[1]
        trace = []

        def func(x, out):
            trace.append(out.data_ptr())
            return out.copy_(x)

        for free_kib, slots, flushes in ((480, 2, 0), (512, 1, 1)):
            trace.clear()
            with (
                self.subTest(free_kib=free_kib),
                patch.object(test_common, "flush_llc") as flush,
                patch.object(test_common, "llc_bytes", return_value=256 << 10),
                patch.object(
                    torch.cuda, "mem_get_info", return_value=(free_kib << 10, total)
                ),
                patch.object(test_common, "restore_from_snapshot") as restore,
            ):
                perftest(num_iters=8)(func)(x, out)
                restore.assert_not_called()
                self.assertEqual(len(set(trace[-8:])), slots)
                self.assertEqual(flush.call_count, flushes)
                self.assertIn(
                    f"free memory fits {slots} of 4 input copies",
                    test_common.perftest_cold_fallback(),
                )


class TestColdFallbackStatus(unittest.TestCase):
    """mp_tuner tells a cold setup that did not fit apart from a kernel OOM."""

    def _run(self, func, flush_buffer_fits=True):
        tuner = importlib.import_module("aiter.utility.mp_tuner")
        x = torch.ones(16384, device="cuda")
        out = torch.empty_like(x)
        free = torch.cuda.mem_get_info()[0]
        # A 2 x LLC buffer larger than free memory; the copies still fit.
        llc = test_common.llc_bytes(torch.cuda.current_device())
        with (
            patch.object(
                test_common,
                "llc_bytes",
                return_value=llc if flush_buffer_fits else free,
            ),
            patch.object(test_common, "flush_llc") as flush,
        ):
            result = tuner.worker(0, "candidate", func, [x, out], {})
        return result, flush

    def test_flush_buffer_that_does_not_fit_is_timed_warm_and_reported(self):
        result, flush = self._run(lambda x, out: out.copy_(x), flush_buffer_fits=False)
        flush.assert_not_called()
        self.assertEqual(result.status, "ok_warm")
        self.assertGreater(result.us, 0)
        self.assertIn("flush buffer does not fit", result.detail)

    def test_a_cold_run_after_a_warm_one_is_ok(self):
        self._run(lambda x, out: out.copy_(x), flush_buffer_fits=False)
        result, flush = self._run(lambda x, out: out.copy_(x))
        flush.assert_called_once()
        self.assertEqual((result.status, result.detail), ("ok", ""))

    def test_workspace_oom_is_still_a_kernel_oom(self):
        def needs_workspace(x, out):
            raise torch.cuda.OutOfMemoryError("HIP out of memory")

        result, _ = self._run(needs_workspace)
        self.assertEqual((result.us, result.status), (-1, "oom_runtime"))

    def test_private_copy_oom_is_warm_even_when_flush_succeeds(self):
        def limited_copy(source):
            copier.deepcopy.side_effect = torch.cuda.OutOfMemoryError("pool full")
            return copy.deepcopy(source)

        with patch.object(test_common, "copy") as copier:
            copier.deepcopy.side_effect = limited_copy
            result, flush = self._run(lambda x, out: out.copy_(x))
        flush.assert_called_once()
        self.assertEqual(result.status, "ok_warm")
        self.assertGreater(result.us, 0)
        self.assertIn("fits 2 of", result.detail)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFlushBesideTheWorkspace(unittest.TestCase):
    """The flush buffer never takes the workspace a candidate that fits on main needs.

    A device of `budget` bytes is emulated on top of the real one: free memory is what
    torch has not reserved, cached blocks included, and the candidate raises OOM when
    its workspace pushes the reservation over the budget. 16 MiB in and 16 MiB out; a
    32 MiB LLC makes a two-slot ring and a 64 MiB flush buffer.
    """

    @unittest.skipUnless(torch.version.hip, "needs HIP")
    def test_transient_hip_workspace_never_overlaps_flush(self):
        hip = ctypes.CDLL("libamdhip64.so")
        x = torch.ones(MiB // 4, device="cuda")
        out = torch.empty_like(x)
        gc.collect()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_reserved()
        total = torch.cuda.mem_get_info()[1]
        trace = []

        def free(*_):
            return 128 * MiB - (torch.cuda.memory_reserved() - base), total

        def candidate(x, out):
            # Enforce the budget without filling the device or poisoning the HIP context.
            self.assertGreaterEqual(free()[0], 64 * MiB)
            ptr = ctypes.c_void_p()
            self.assertEqual(
                hip.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(64 * MiB)), 0
            )
            try:
                trace.append(out.data_ptr())
                return out.copy_(x)
            finally:
                self.assertEqual(hip.hipFree(ptr), 0)

        def flush(buf):
            trace.append("flush")
            benchmark_cache.flush_llc(buf)

        with (
            patch.object(test_common, "llc_bytes", return_value=48 * MiB),
            patch.object(torch.cuda, "mem_get_info", free),
            patch.object(test_common, "flush_llc", flush),
        ):
            result, _ = perftest(num_iters=4)(candidate)(x, out)
        self.assertEqual(trace[5:6], ["flush"])
        self.assertEqual(trace[1:5], trace[6:])
        self.assertEqual(len(set(trace[6:])), 4)
        self.assertIs(result, out)
        self.assertTrue(torch.equal(out, x))
        self.assertFalse(test_common.perftest_cold_fallback())

    def test_event_only_never_takes_a_flush_buffer(self):
        x = torch.ones(16, device="cuda")
        with patch.object(test_common, "take_flush_buffer", return_value=False) as take:
            perftest(num_iters=4, use_cuda_event=True)(torch.neg)(x)
        take.assert_not_called()

    def test_flush_partials_oom_is_warm_but_other_errors_propagate(self):
        x = torch.ones(16, device="cuda")
        out = torch.empty_like(x)
        run = perftest(num_iters=4)(lambda a, b: b.copy_(a))
        with (
            patch.object(test_common, "llc_bytes", return_value=MiB),
            patch.object(benchmark_cache, "_flush_partials") as partials,
        ):
            partials.side_effect = torch.cuda.OutOfMemoryError("out of memory")
            result, _ = run(x, out)
            partials.assert_called_once()
            self.assertIs(result, out)
            self.assertTrue(torch.equal(out, x))
            self.assertIn(
                "flush buffer does not fit", test_common.perftest_cold_fallback()
            )
            partials.side_effect = RuntimeError("invalid argument")
            with self.assertRaisesRegex(RuntimeError, "invalid argument"):
                run(x, out)

    def _run(self, workspace_mib, budget_mib, llc_mib=32, inplace_mib=None):
        tuner = importlib.import_module("aiter.utility.mp_tuner")
        if inplace_mib is None:
            x = torch.ones(4 * MiB, device="cuda")
            args = [x, torch.empty_like(x)]
        else:
            x = torch.ones(inplace_mib * MiB // 4, device="cuda")
            args = [x]
        gc.collect()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_reserved()
        budget = budget_mib * MiB
        total = torch.cuda.mem_get_info()[1]

        def mem_get_info(*_args, **_kwargs):
            return max(budget - (torch.cuda.memory_reserved() - base), 0), total

        def candidate(x, out=None):
            workspace = torch.empty(
                workspace_mib * MiB, dtype=torch.uint8, device="cuda"
            )
            over = torch.cuda.memory_reserved() - base > budget
            del workspace
            if over:
                raise torch.cuda.OutOfMemoryError("HIP out of memory")
            return x.add_(1) if out is None else out.copy_(x)

        with (
            patch.object(test_common, "llc_bytes", return_value=llc_mib * MiB),
            patch.object(torch.cuda, "mem_get_info", side_effect=mem_get_info),
            patch.object(test_common, "flush_llc") as flush,
        ):
            result = tuner.worker(0, "candidate", candidate, args, {})
        torch.cuda.empty_cache()
        return result, flush

    def test_review_case_is_timed_warm_not_dropped(self):
        # The review's numbers: 640 MiB free, a 128 MiB contiguous input written in
        # place, a 320 MiB workspace and a 256 MiB LLC, so a 512 MiB buffer.
        result, flush = self._run(
            workspace_mib=320, budget_mib=640, llc_mib=256, inplace_mib=128
        )
        self.assertEqual(result.status, "ok_warm")
        self.assertGreater(result.us, 0)
        self.assertIn("flush buffer does not fit", result.detail)
        flush.assert_not_called()

    def test_buffer_that_would_leave_no_workspace_is_not_taken(self):
        # The review's case scaled down: the 64 MiB buffer fits in 100 MiB, but held
        # before the sizing call it leaves 36 MiB for a 40 MiB workspace.
        result, flush = self._run(workspace_mib=40, budget_mib=100)
        self.assertEqual(result.status, "ok_warm")
        self.assertGreater(result.us, 0)
        self.assertIn("flush buffer does not fit", result.detail)
        flush.assert_not_called()

    def test_buffer_beside_a_cached_workspace_is_taken_fresh(self):
        # 32 MiB snapshot + 80 MiB workspace + 64 MiB buffer fit in 186 MiB only when
        # the buffer does not reuse the cached 80 MiB block.
        result, flush = self._run(workspace_mib=80, budget_mib=186)
        self.assertEqual((result.status, result.detail), ("ok", ""))
        self.assertGreater(result.us, 0)
        flush.assert_called_once()

    def test_ring_copies_leave_the_cached_workspace_alone(self):
        # A 64 MiB LLC: a four-slot ring and a 128 MiB buffer. 32 MiB snapshot, 160 MiB
        # workspace, the buffer and two 32 MiB copies fit in 400 MiB only when the
        # copies are not cut out of the cached workspace, which the warm-up then
        # cannot remake beside the buffer.
        result, flush = self._run(workspace_mib=160, budget_mib=400, llc_mib=64)
        self.assertEqual((result.status, result.detail), ("ok", ""))
        self.assertGreater(result.us, 0)
        flush.assert_called_once()


def _cache(level, kib, instances=1):
    return {"cache_level": level, "cache_size": kib, "num_cache_instance": instances}


# amdsmi_get_gpu_cache_info()["cache"] as read on an MI300A (L1 entries trimmed).
MI300A_CACHES = [
    _cache(1, 32, 228),
    _cache(1, 64, 76),
    _cache(2, 4096),
    _cache(3, 262144),
]
# The same call on an integrated gfx1036, which has no level 3.
GFX1036_CACHES = [_cache(1, 16, 2), _cache(1, 128), _cache(2, 256)]


class TestLlcFromCacheInfo(unittest.TestCase):
    def test_level_3_when_present(self):
        self.assertEqual(benchmark_cache.llc_from_cache_info(MI300A_CACHES), 256 * MiB)

    def test_highest_level_when_no_level_3(self):
        self.assertEqual(
            benchmark_cache.llc_from_cache_info(GFX1036_CACHES), 256 * 1024
        )

    def test_instances_add_up(self):
        caches = [_cache(1, 16), _cache(2, 8192, instances=2)]
        self.assertEqual(benchmark_cache.llc_from_cache_info(caches), 16 * MiB)


class TestLlcFallback(unittest.TestCase):
    def setUp(self):
        benchmark_cache.llc_bytes.cache_clear()
        self.addCleanup(benchmark_cache.llc_bytes.cache_clear)

    def _llc_without_amdsmi(self, arch_name):
        props = types.SimpleNamespace(gcnArchName=arch_name)
        with (
            patch.object(
                benchmark_cache, "_amdsmi_llc", side_effect=ImportError("no amdsmi")
            ),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            self.assertLogs(benchmark_cache.logger, "WARNING") as logs,
        ):
            llc = benchmark_cache.llc_bytes(0)
        return llc, logs.output

    def test_known_arch(self):
        for arch, want in (
            ("gfx90a:sramecc+:xnack-", 8 * MiB),
            ("gfx942:sramecc+:xnack-", 256 * MiB),
            ("gfx950:sramecc+:xnack-", 256 * MiB),
        ):
            with self.subTest(arch=arch):
                benchmark_cache.llc_bytes.cache_clear()
                llc, logs = self._llc_without_amdsmi(arch)
                self.assertEqual(llc, want)
                self.assertIn("no amdsmi", logs[0])

    def test_unknown_arch_assumes_256_mib(self):
        llc, logs = self._llc_without_amdsmi("gfx1250")
        self.assertEqual(llc, 256 * MiB)
        self.assertIn("gfx1250", logs[0])

    def test_answer_is_cached_and_warns_once(self):
        props = types.SimpleNamespace(gcnArchName="gfx1250")
        with (
            patch.object(
                benchmark_cache, "_amdsmi_llc", side_effect=RuntimeError("no handle")
            ) as smi,
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            self.assertLogs(benchmark_cache.logger, "WARNING") as logs,
        ):
            benchmark_cache.llc_bytes(0)
            benchmark_cache.llc_bytes(0)
        self.assertEqual(smi.call_count, 1)
        self.assertEqual(len(logs.output), 1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
@unittest.skipUnless(smi_monitor._AMDSMI_AVAILABLE, "needs amdsmi")
class TestLlcOnDevice(unittest.TestCase):
    def test_amdsmi_answers_on_this_device(self):
        benchmark_cache.llc_bytes.cache_clear()
        device = torch.cuda.current_device()
        with self.assertNoLogs(benchmark_cache.logger, "WARNING"):
            llc = benchmark_cache.llc_bytes(device)
        self.assertGreaterEqual(
            llc, torch.cuda.get_device_properties(device).L2_cache_size
        )


class TestMoeWorkingSet(unittest.TestCase):
    def setUp(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        # The tuner sets the process-wide default device to CUDA on import.
        self.default_device = torch.get_default_device()
        try:
            from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune
        finally:
            torch.set_default_device(self.default_device)

        self.mod = gemm_moe_tune
        self.tuner = gemm_moe_tune.FmoeTuner.__new__(gemm_moe_tune.FmoeTuner)
        self.info = lambda token: (
            "gfx950", 256, token, 2048, 1024, 256, 8, None,
            dtypes.bf16, dtypes.fp8, dtypes.fp8,
            None, True, False,
        )  # fmt: skip

    def test_one_token_reads_its_eight_experts(self):
        w1_expert = 2 * 1024 * 2048
        ws = self.tuner.working_set_bytes(self.info(1), "stage1")
        self.assertAlmostEqual(ws / (8 * w1_expert), 1, delta=0.01)
        self.assertAlmostEqual(
            self.tuner.working_set_bytes(self.info(1), "stage2") / (8 * w1_expert / 2),
            1,
            delta=0.01,
        )

    def test_many_tokens_read_every_expert(self):
        ws = self.tuner.working_set_bytes(self.info(4096), "stage1")
        self.assertGreaterEqual(ws, 256 * 2 * 1024 * 2048)

    def test_packed_four_bit_weights_count_half_a_byte(self):
        w1_expert = 2 * 1024 * 2048
        for q_dtype_w in (dtypes.i4x2, dtypes.fp4x2):
            info = self.info(1)[:10] + (q_dtype_w,) + self.info(1)[11:]
            ws = self.tuner.working_set_bytes(info, "stage1", used=5, rows=0)
            self.assertEqual(ws, 5 * w1_expert // 2, q_dtype_w)

    def test_task_kwargs_keep_their_own_options(self):
        task = (
            (self.info(1), "stage1", "k", 16), None, (), None, (), {"use_nt": 1}, None, (), {}, None,
        )  # fmt: skip
        kwargs = self.tuner.with_working_set(task)[5]
        self.assertEqual(kwargs["use_nt"], 1)
        self.assertEqual(
            kwargs["working_set_bytes"],
            self.tuner.working_set_bytes(self.info(1), "stage1"),
        )

    def test_known_routing_replaces_the_estimate(self):
        w1_expert, rows = 2 * 1024 * 2048, 3 * (2048 + 8 * 1024) * 2
        ws = self.tuner.working_set_bytes(self.info(64), "stage1", used=5, rows=3)
        self.assertEqual(ws, 5 * w1_expert + rows)
        task = (
            (self.info(64), "stage2", "k", 16), None, (), None, (), {}, None, (), {}, None,
        )  # fmt: skip
        self.assertEqual(
            self.tuner.with_working_set(task, used=5, rows=3)[5]["working_set_bytes"],
            self.tuner.working_set_bytes(self.info(64), "stage2", 5, 3),
        )

    def test_ep_count_is_the_local_experts_routed_to(self):
        # On the default device, as `_ep_route_stats` routes: the seed draws differently
        # on CPU and GPU, and importing the tuner makes the default CUDA.
        inp = torch.empty((8, 16), dtype=dtypes.bf16)
        _, topk_ids, _, _, _ = self.mod._ep_route(inp, 32, 8, 8, seed=0)
        active = self.mod._ep_route_stats(8, 32, 8, 8, 0)[2]
        self.assertLess(active, 32)
        self.assertEqual(self.mod._routed_experts(topk_ids, 32), active)

    def test_sparse_working_set_reads_routed_slices_only(self):
        x = torch.empty(100, dtype=torch.uint8)
        w = torch.empty(8, 10, dtype=torch.uint8)
        used = self.mod._routed_experts(torch.tensor([[0, 3], [3, 9], [-1, 9]]), 8)
        self.assertEqual(used, 2)
        self.assertEqual(self.mod._sparse_working_set([x, w], [w], used, 8), 120)
        self.assertEqual(self.mod._routed_experts("ids", 8), 8)
        self.assertEqual(self.mod._sparse_working_set([x, "w"], ["w"], 2, 8), 100)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_run_config_releases_shuffled_weights_before_next_row(self):
        import weakref

        import pandas as pd

        row = {
            "token": 4,
            "model_dim": 128,
            "inter_dim": 128,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "dtypes.bf16",
            "q_dtype_a": "dtypes.bf16",
            "q_dtype_w": "dtypes.bf16",
            "q_type": "QuantType.No",
            "use_g1u1": False,
            "doweight_stage1": False,
        }
        self.tuner.untunedf = pd.DataFrame([row] * 3)
        self.tuner.weight_quant = lambda w, *a, **kw: (w, None)
        self.tuner.torch_moe_2stages = lambda x, *a, **kw: x
        refs = []

        def begin_row(*args):
            self.assertTrue(all(ref() is None for ref in refs))
            return 0.1, ""

        def measure(func, x, w1, w2, *args, **kwargs):
            refs.extend((weakref.ref(w1), weakref.ref(w2)))
            if len(refs) == 4:
                raise RuntimeError("failed row")
            return x, 1.0

        def route(x, *args):
            return x[:, :2], torch.zeros((4, 2), device=x.device, dtype=torch.int32)

        self.tuner._get_run_config_err_ratio_limit = begin_row
        with (
            patch("aiter.fused_moe.fused_topk", route),
            patch("aiter.get_torch_quant", lambda _: lambda x, **kw: (x, None)),
            patch.object(test_common, "run_perftest", measure),
        ):
            results = self.tuner.run_config(types.SimpleNamespace(warmup=1, iters=2))
        self.assertEqual(
            [r["status"] for r in results], ["ok", "error:failed row", "ok"]
        )
        self.assertEqual(len(refs), 6)
        self.assertTrue(all(ref() is None for ref in refs))

    def test_mxfp4_screening_passes_the_routed_bytes(self):
        from types import SimpleNamespace

        tuner = self.mod.Mxfp4FlydslTuner.__new__(self.mod.Mxfp4FlydslTuner)
        x = torch.empty(32, dtype=torch.uint8)
        w1 = torch.empty(8, 64, dtype=torch.uint8)
        w1s = torch.empty(8, 4, dtype=torch.uint8)
        data = {"w1_a16": w1, "w1s_a16": w1s, "topk_ids": torch.tensor([[1, 2]])}
        seen = {}

        def run_perftest(func, *args, **kwargs):
            seen.update(kwargs)
            return None, 1.0

        with (
            patch.object(self.mod, "_parse_mxfp4_g1_kname", return_value={"BM": 32}),
            patch.object(tuner, "_prepare_screening_case", return_value=(data, ())),
            patch.object(
                tuner,
                "_prepare_gemm1_screening",
                return_value=(None, (x, w1, w1s), None, None),
            ),
            patch.object(tuner, "_screening_limit", return_value=None),
            patch("aiter.test_common.run_perftest", run_perftest),
        ):
            tuner._screen_gemm1(
                {"expert": 8, "topk": 2}, "kn1", SimpleNamespace(warmup=1, iters=2)
            )
        self.assertEqual(seen["working_set_bytes"], 32 + (8 * 64 + 8 * 4) * 2 // 8)

    def test_import_keeps_the_default_device(self):
        self.assertEqual(torch.get_default_device(), self.default_device)


if __name__ == "__main__":
    unittest.main()
