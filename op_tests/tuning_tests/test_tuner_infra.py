# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Level 1: Unit tests for base_tuner infrastructure (no GPU required).

Covers: CSV I/O, merge/dedup, calculate, post_process (topk selection).
"""

import argparse
import os
import shutil
import tempfile
import unittest
from unittest import mock

import pandas as pd

TEST_GFX = "gfx942"


class TestFlydslA8w8BpreshuffleCandidates(unittest.TestCase):

    def test_async_copy_is_disabled_only_on_gfx942(self):
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_bpreshuffle_common import (
            kernels_list_942,
            kernels_list_950,
        )

        self.assertFalse(
            any(ki.use_async_copy for ki in kernels_list_942.values()),
            "gfx942 cannot lower the 128-bit LDS-direct load used by async copy",
        )
        self.assertTrue(
            any(ki.use_async_copy for ki in kernels_list_950.values()),
            "gfx950 supports async copy and must keep those tuning candidates",
        )

    def test_int8_4wave_pipeline_follows_the_existing_pipelines(self):
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_bpreshuffle_common import (
            PIPELINES,
        )

        self.assertEqual(
            [pipeline.name for pipeline in PIPELINES],
            ["preshuffle", "8wave", "int8_4wave"],
        )
        ids = [set(pipeline.kernels_list) for pipeline in PIPELINES]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    def test_generic_int8_candidates_are_named_for_replay(self):
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_bpreshuffle_common import (
            kernel_name_for_quant_dtype,
            kernels_list_950,
        )

        generic = next(iter(kernels_list_950.values()))
        self.assertIn("_I8_I8_", kernel_name_for_quant_dtype(generic, "int8"))

    def test_int8_4wave_candidates_encode_k_topology_and_persistence(self):
        from aiter.ops.flydsl.gemm_tune import (
            flydsl_gemm_a8w8_bpreshuffle_common as common,
        )

        def candidates(cu_num, m, n, k):
            common.ensure_int8_4wave_candidates(cu_num, k)
            return [
                (kernel_id, kernel)
                for kernel_id, kernel in common.kernels_list_int8_4wave.items()
                if kernel.cu_num == cu_num
                and common.kernel_fits_shape_int8_4wave(kernel, m, n, k)
            ]

        with mock.patch.object(common, "get_gfx", return_value="gfx950"):
            square = candidates(256, 9450, 5120, 5120)
            self.assertEqual({i for i, _ in square}, {1_000_044, 1_000_045})
            self.assertEqual({ki.persistent for _, ki in square}, {False, True})
            self.assertTrue(all(ki.num_xcds == 8 for _, ki in square))
            self.assertTrue(all("_k5120" in ki.name for _, ki in square))

            long_k = candidates(256, 9450, 5120, 13824)
            self.assertEqual({i for i, _ in long_k}, {1_000_046, 1_000_047})

            small_grid = candidates(256, 512, 5120, 5120)
            self.assertEqual([ki.persistent for _, ki in small_grid], [False])

            for cu_num, num_xcds in ((96, 3), (128, 4), (160, 5)):
                topology = candidates(cu_num, 9450, 5120, 5120)
                self.assertEqual(len(topology), 2)
                self.assertTrue(all(ki.num_xcds == num_xcds for _, ki in topology))
                self.assertTrue(
                    all(ki.name.endswith(f"_xcd{num_xcds}") for _, ki in topology)
                )

            for k in (1024, 8192):
                self.assertEqual(
                    sorted(ki.k for _, ki in candidates(256, 9450, 5120, k)), [k, k]
                )
            self.assertEqual(candidates(256, 9450, 5119, 5120), [])
            self.assertEqual(candidates(256, 9450, 5120, 128), [])


class _StubTuner:
    """Lazy-init helper -- avoids importing aiter at module level."""

    _cls = None

    @classmethod
    def get(cls):
        if cls._cls is None:
            from aiter.utility.base_tuner import GemmCommonTuner

            class Stub(GemmCommonTuner):
                def _setup_specific_arguments(self):
                    pass

                def tune(self, *a, **kw):
                    pass

                def getKernelName(self, kid):
                    return f"k{kid}"

            cls._cls = Stub
        return cls._cls("test")


class TestReadCSV(unittest.TestCase):

    def test_strips_whitespace(self):
        from aiter.utility.base_tuner import _read_csv

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write(" M , N , K \n 1 , 2 , 3 \n 4 , 5 , 6 \n")
            path = f.name
        try:
            df = _read_csv(path)
            self.assertEqual(list(df.columns), ["M", "N", "K"])
            self.assertEqual(len(df), 2)
        finally:
            os.unlink(path)

    def test_drops_unnamed_columns(self):
        from aiter.utility.base_tuner import _read_csv

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("M,N,K,Unnamed: 0\n1,2,3,\n")
            path = f.name
        try:
            df = _read_csv(path)
            self.assertNotIn("Unnamed: 0", df.columns)
        finally:
            os.unlink(path)

    def test_drops_all_na_rows(self):
        from aiter.utility.base_tuner import _read_csv

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("M,N,K\n1,2,3\n,,\n4,5,6\n")
            path = f.name
        try:
            df = _read_csv(path)
            self.assertEqual(len(df), 2)
        finally:
            os.unlink(path)


class TestUpdateTunedf(unittest.TestCase):

    def test_merges_existing_key(self):
        tuner = _StubTuner.get()
        old = pd.DataFrame(
            {
                "gfx": [TEST_GFX],
                "cu_num": [304],
                "M": [1],
                "N": [1024],
                "K": [512],
                "kernelId": [0],
                "splitK": [0],
                "us": [100.0],
                "kernelName": ["old"],
                "tflops": [1.0],
                "bw": [1.0],
                "errRatio": [0.01],
            }
        )
        new = pd.DataFrame(
            {
                "gfx": [TEST_GFX],
                "cu_num": [304],
                "M": [1],
                "N": [1024],
                "K": [512],
                "kernelId": [1],
                "splitK": [0],
                "us": [50.0],
                "kernelName": ["new"],
                "tflops": [2.0],
                "bw": [2.0],
                "errRatio": [0.005],
            }
        )
        merged = tuner.update_tunedf(old, new)
        self.assertEqual(len(merged), 1)
        self.assertEqual(float(merged.iloc[0]["us"]), 50.0)

    def test_appends_new_key(self):
        tuner = _StubTuner.get()
        old = pd.DataFrame(
            {
                "gfx": [TEST_GFX],
                "cu_num": [304],
                "M": [1],
                "N": [1024],
                "K": [512],
                "kernelId": [0],
                "splitK": [0],
                "us": [100.0],
                "kernelName": ["k0"],
                "tflops": [1.0],
                "bw": [1.0],
                "errRatio": [0.01],
            }
        )
        new = pd.DataFrame(
            {
                "gfx": [TEST_GFX],
                "cu_num": [304],
                "M": [32],
                "N": [2048],
                "K": [1024],
                "kernelId": [2],
                "splitK": [0],
                "us": [200.0],
                "kernelName": ["k2"],
                "tflops": [3.0],
                "bw": [3.0],
                "errRatio": [0.02],
            }
        )
        merged = tuner.update_tunedf(old, new)
        self.assertEqual(len(merged), 2)


class TestSortResults(unittest.TestCase):

    def test_deduplicates(self):
        tuner = _StubTuner.get()
        df = pd.DataFrame(
            {
                "gfx": [TEST_GFX, TEST_GFX],
                "cu_num": [304, 304],
                "M": [1, 1],
                "N": [1024, 1024],
                "K": [512, 512],
                "kernelId": [0, 1],
                "splitK": [0, 0],
                "us": [100.0, 50.0],
                "kernelName": ["k0", "k1"],
                "tflops": [1.0, 2.0],
                "bw": [1.0, 2.0],
                "errRatio": [0.01, 0.005],
            }
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            df.to_csv(f.name, index=False)
            path = f.name
        try:
            tuner.sortResults(path, True, tuner.sort_keys)
            result = pd.read_csv(path)
            self.assertEqual(len(result), 1)
        finally:
            os.unlink(path)


class TestCalculate(unittest.TestCase):

    def test_tflops_bw_positive(self):
        tuner = _StubTuner.get()
        keys = (TEST_GFX, 304, 128, 4096, 1024)
        result = ((keys,), 100.0, 0.01)
        tflops, bw = tuner.calculate(result)
        self.assertGreater(tflops, 0)
        self.assertGreater(bw, 0)

    def test_returns_zero_on_invalid_time(self):
        tuner = _StubTuner.get()
        keys = (TEST_GFX, 304, 128, 4096, 1024)
        result = ((keys,), -1, 1.0)
        tflops, bw = tuner.calculate(result)
        self.assertEqual(tflops, 0)
        self.assertEqual(bw, 0)


class TestPostProcess(unittest.TestCase):
    """Tests for post_process -- especially the topk selection logic."""

    def _make_args(self, err_ratio=0.05, profile_file=""):
        args = argparse.Namespace()
        args.errRatio = err_ratio
        args.profile_file = profile_file
        args.verbose = False
        return args

    def _make_result(self, shape_key, kernel_id, split_k, us, err=0.0):
        info = (shape_key, kernel_id, split_k, f"kernel_{kernel_id}")
        return (info, us, err)

    def test_picks_fastest_per_shape(self):
        """Basic: 2 shapes, 3 kernels each, picks fastest."""
        tuner = _StubTuner.get()
        args = self._make_args()
        rets = [
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 0, 0, 10.0),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 1, 0, 5.0),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 2, 0, 8.0),
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 0, 0, 20.0),
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 1, 0, 12.0),
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 2, 0, 15.0),
        ]
        resultdf = tuner.post_process(rets, args, topk=1)
        self.assertEqual(len(resultdf), 2)
        times = sorted(resultdf["us"].tolist())
        self.assertEqual(times, [5.0, 12.0])

    def test_filters_by_err_ratio(self):
        """Kernels exceeding errRatio should be skipped."""
        tuner = _StubTuner.get()
        args = self._make_args(err_ratio=0.05)
        rets = [
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 0, 0, 5.0, err=0.1),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 1, 0, 10.0, err=0.01),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 2, 0, 8.0, err=0.02),
        ]
        resultdf = tuner.post_process(rets, args, topk=1)
        self.assertEqual(len(resultdf), 1)
        self.assertEqual(float(resultdf.iloc[0]["us"]), 8.0)

    def test_filters_invalid_and_inf_times(self):
        """Non-positive and non-finite measurements should be excluded."""
        tuner = _StubTuner.get()
        args = self._make_args()
        rets = [
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 0, 0, -1, err=0.0),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 1, 0, 0, err=0.0),
            self._make_result(
                (TEST_GFX, 304, 1, 1024, 512), 2, 0, float("inf"), err=0.0
            ),
            self._make_result(
                (TEST_GFX, 304, 1, 1024, 512), 3, 0, float("nan"), err=0.0
            ),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 4, 0, 7.0, err=0.01),
        ]
        resultdf = tuner.post_process(rets, args, topk=1)
        self.assertEqual(len(resultdf), 1)
        self.assertEqual(float(resultdf.iloc[0]["us"]), 7.0)

    def test_nan_between_valid_times_does_not_break_selection(self):
        """A NaN timing must not disturb the order of the valid candidates."""
        tuner = _StubTuner.get()
        args = self._make_args()
        shape = (TEST_GFX, 304, 1, 1024, 512)
        for times in (
            [8.0, float("nan"), 5.0],
            [9.0, float("nan"), 8.0, 5.0],
        ):
            rets = [
                self._make_result(shape, kid, 0, us, err=0.0)
                for kid, us in enumerate(times)
            ]
            resultdf = tuner.post_process(rets, args, topk=1)
            self.assertEqual(len(resultdf), 1)
            self.assertEqual(float(resultdf.iloc[0]["us"]), 5.0)
            self.assertEqual(int(resultdf.iloc[0]["kernelId"]), len(times) - 1)

    def test_all_zero_measurements_produce_failed_fallback(self):
        tuner = _StubTuner.get()
        args = self._make_args()
        shape = (TEST_GFX, 304, 1, 1024, 512)
        rets = [
            self._make_result(shape, 0, 0, 0, err=0.0),
            self._make_result(shape, 1, 0, 0, err=0.0),
        ]

        resultdf = tuner.post_process(rets, args, topk=1)

        self.assertEqual(len(resultdf), 1)
        self.assertEqual(float(resultdf.iloc[0]["us"]), tuner.INVALID_TIME)
        self.assertEqual(float(resultdf.iloc[0]["errRatio"]), 1.0)

    def test_zero_measurement_does_not_overwrite_tuned_config(self):
        tuner = _StubTuner.get()
        old = pd.DataFrame(
            [
                {
                    "gfx": TEST_GFX,
                    "cu_num": 304,
                    "M": 1,
                    "N": 1024,
                    "K": 512,
                    "kernelId": 7,
                    "splitK": 0,
                    "us": 12.5,
                    "kernelName": "existing",
                    "tflops": 1.0,
                    "bw": 1.0,
                    "errRatio": 0.0,
                }
            ],
            columns=tuner.columns,
        )
        zero = old.copy()
        zero.loc[0, ["kernelId", "us", "kernelName"]] = [8, 0.0, "zero"]

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            path = f.name
        try:
            old.to_csv(path, index=False)
            tuner.result_to_csv(zero, path)
            written = pd.read_csv(path)

            self.assertEqual(len(written), 1)
            self.assertEqual(int(written.iloc[0]["kernelId"]), 7)
            self.assertEqual(float(written.iloc[0]["us"]), 12.5)
            self.assertEqual(len(tuner.failed), 1)
            self.assertEqual(float(tuner.failed.iloc[0]["us"]), 0.0)
        finally:
            os.unlink(path)

    def test_topk_not_leak_across_shapes(self):
        """BUG REGRESSION: topk must not leak between shapes.

        If shape A has 0 valid candidates (all fail errRatio), topk should NOT
        be permanently set to 0, causing shape B to also return 0 results.
        """
        tuner = _StubTuner.get()
        args = self._make_args(err_ratio=0.05)
        rets = [
            # Shape A: all kernels fail errRatio -> 0 valid candidates
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 0, 0, 5.0, err=0.9),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 1, 0, 3.0, err=0.8),
            # Shape B: has valid candidates -> should still get results
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 0, 0, 10.0, err=0.01),
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 1, 0, 8.0, err=0.02),
        ]
        resultdf = tuner.post_process(rets, args, topk=1)
        shape_b_rows = resultdf[resultdf["M"] == 32]
        self.assertGreaterEqual(
            len(shape_b_rows), 1, "Shape B should have results even if Shape A has none"
        )
        self.assertEqual(float(shape_b_rows.iloc[0]["us"]), 8.0)

    def test_topk_not_shrink_across_shapes(self):
        """topk should not shrink when one shape has fewer valid candidates than topk."""
        tuner = _StubTuner.get()
        args = self._make_args(err_ratio=0.05)
        rets = [
            # Shape A: only 1 valid candidate (topk=2 requested but only 1 available)
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 0, 0, 5.0, err=0.01),
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 1, 0, 3.0, err=0.9),
            # Shape B: 3 valid candidates -> should get topk=2
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 0, 0, 10.0, err=0.01),
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 1, 0, 8.0, err=0.02),
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 2, 0, 12.0, err=0.01),
        ]
        resultdf = tuner.post_process(rets, args, topk=2)
        shape_b_rows = resultdf[resultdf["M"] == 32]
        self.assertGreaterEqual(
            len(shape_b_rows),
            2,
            "Shape B should get topk=2 results even though Shape A only had 1",
        )

    def test_all_shapes_fail(self):
        """When all kernels for all shapes fail, should still produce fallback entries."""
        tuner = _StubTuner.get()
        args = self._make_args(err_ratio=0.05)
        rets = [
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 0, 0, 5.0, err=0.9),
            self._make_result((TEST_GFX, 304, 32, 2048, 1024), 0, 0, 10.0, err=0.8),
        ]
        resultdf = tuner.post_process(rets, args, topk=1)
        self.assertEqual(len(resultdf), 2, "Should have fallback entry for each shape")

    def test_single_shape_single_kernel(self):
        """Minimal case: 1 shape, 1 kernel -> should work."""
        tuner = _StubTuner.get()
        args = self._make_args()
        rets = [
            self._make_result((TEST_GFX, 304, 1, 1024, 512), 0, 0, 5.0, err=0.01),
        ]
        resultdf = tuner.post_process(rets, args, topk=1)
        self.assertEqual(len(resultdf), 1)
        self.assertEqual(float(resultdf.iloc[0]["us"]), 5.0)


class TestUpdateConfigFiles(unittest.TestCase):
    """Tests for TunerCommon.update_config_files (config merge/dedup)."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _write_csv(self, name, header, rows):
        path = os.path.join(self.tmpdir, name)
        with open(path, "w") as f:
            f.write(",".join(header) + "\n")
            f.writelines(",".join(str(v) for v in row) + "\n" for row in rows)
        return path

    def test_single_path_returns_as_is(self):
        tuner = _StubTuner.get()
        path = "/some/path.csv"
        self.assertEqual(tuner.update_config_files(path, "test"), path)

    def test_empty_path_returns_as_is(self):
        tuner = _StubTuner.get()
        self.assertEqual(tuner.update_config_files("", "test"), "")

    def test_two_files_merge_dedup(self):
        """Two CSVs with overlapping keys -> merged, fastest us kept."""
        tuner = _StubTuner.get()
        header = [
            "gfx",
            "cu_num",
            "M",
            "N",
            "K",
            "kernelId",
            "splitK",
            "us",
            "kernelName",
            "tflops",
            "bw",
            "errRatio",
        ]
        f1 = self._write_csv(
            "a.csv",
            header,
            [[TEST_GFX, 304, 1, 1024, 512, 0, 0, 100.0, "k0", 1.0, 1.0, 0.01]],
        )
        f2 = self._write_csv(
            "b.csv",
            header,
            [[TEST_GFX, 304, 1, 1024, 512, 1, 0, 50.0, "k1", 2.0, 2.0, 0.005]],
        )
        merged_path = tuner.update_config_files(f"{f1}{os.pathsep}{f2}", "test_merge")
        try:
            self.assertNotEqual(merged_path, f"{f1}{os.pathsep}{f2}")
            df = pd.read_csv(merged_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(float(df.iloc[0]["us"]), 50.0)
        finally:
            if os.path.exists(merged_path):
                os.unlink(merged_path)

    def test_column_mismatch_merges(self):
        """Two CSVs with different columns -> merged with missing cols filled."""
        tuner = _StubTuner.get()
        h1 = [
            "gfx",
            "cu_num",
            "M",
            "N",
            "K",
            "kernelId",
            "splitK",
            "us",
            "kernelName",
            "tflops",
            "bw",
            "errRatio",
        ]
        h2 = [
            "gfx",
            "cu_num",
            "M",
            "N",
            "K",
            "extra_col",
            "us",
            "kernelName",
            "tflops",
            "bw",
            "errRatio",
        ]
        f1 = self._write_csv(
            "a.csv",
            h1,
            [[TEST_GFX, 304, 1, 1024, 512, 0, 0, 100.0, "k0", 1.0, 1.0, 0.01]],
        )
        f2 = self._write_csv(
            "b.csv",
            h2,
            [[TEST_GFX, 304, 1, 1024, 512, "x", 100.0, "k0", 1.0, 1.0, 0.01]],
        )
        merged_path = tuner.update_config_files(
            f"{f1}{os.pathsep}{f2}", "test_mismatch"
        )
        try:
            df = pd.read_csv(merged_path)
            self.assertIn("extra_col", df.columns)
            self.assertIn("kernelId", df.columns)
            self.assertIn("splitK", df.columns)
        finally:
            if os.path.exists(merged_path):
                os.unlink(merged_path)

    def test_missing_second_file(self):
        """Second path doesn't exist -> only first file data."""
        tuner = _StubTuner.get()
        header = [
            "gfx",
            "cu_num",
            "M",
            "N",
            "K",
            "kernelId",
            "splitK",
            "us",
            "kernelName",
            "tflops",
            "bw",
            "errRatio",
        ]
        f1 = self._write_csv(
            "a.csv",
            header,
            [[TEST_GFX, 304, 1, 1024, 512, 0, 0, 100.0, "k0", 1.0, 1.0, 0.01]],
        )
        fake = os.path.join(self.tmpdir, "nonexistent.csv")
        merged_path = tuner.update_config_files(
            f"{f1}{os.pathsep}{fake}", "test_missing"
        )
        try:
            df = pd.read_csv(merged_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(float(df.iloc[0]["us"]), 100.0)
        finally:
            if os.path.exists(merged_path):
                os.unlink(merged_path)

    def test_tag_column_dedup(self):
        """CSVs with _tag column -> dedup uses keys + _tag."""
        tuner = _StubTuner.get()
        header = [
            "gfx",
            "cu_num",
            "M",
            "N",
            "K",
            "kernelId",
            "splitK",
            "us",
            "kernelName",
            "tflops",
            "bw",
            "errRatio",
            "_tag",
        ]
        f1 = self._write_csv(
            "a.csv",
            header,
            [
                [
                    TEST_GFX,
                    304,
                    1,
                    1024,
                    512,
                    0,
                    0,
                    100.0,
                    "k0",
                    1.0,
                    1.0,
                    0.01,
                    "modelA",
                ]
            ],
        )
        f2 = self._write_csv(
            "b.csv",
            header,
            [[TEST_GFX, 304, 1, 1024, 512, 1, 0, 80.0, "k1", 1.5, 1.5, 0.01, "modelB"]],
        )
        merged_path = tuner.update_config_files(f"{f1}{os.pathsep}{f2}", "test_tag")
        try:
            df = pd.read_csv(merged_path)
            self.assertEqual(len(df), 2, "Same keys but different _tag -> both kept")
        finally:
            if os.path.exists(merged_path):
                os.unlink(merged_path)

    def test_two_files_non_overlapping(self):
        """Two CSVs with different keys -> both rows in output."""
        tuner = _StubTuner.get()
        header = [
            "gfx",
            "cu_num",
            "M",
            "N",
            "K",
            "kernelId",
            "splitK",
            "us",
            "kernelName",
            "tflops",
            "bw",
            "errRatio",
        ]
        f1 = self._write_csv(
            "a.csv",
            header,
            [[TEST_GFX, 304, 1, 1024, 512, 0, 0, 100.0, "k0", 1.0, 1.0, 0.01]],
        )
        f2 = self._write_csv(
            "b.csv",
            header,
            [[TEST_GFX, 304, 32, 2048, 1024, 1, 0, 200.0, "k1", 2.0, 2.0, 0.005]],
        )
        merged_path = tuner.update_config_files(
            f"{f1}{os.pathsep}{f2}", "test_nonoverlap"
        )
        try:
            df = pd.read_csv(merged_path)
            self.assertEqual(len(df), 2)
        finally:
            if os.path.exists(merged_path):
                os.unlink(merged_path)


class TestGroupedFmoeResultToCsv(unittest.TestCase):
    """GroupedFmoeTuner.result_to_csv on a file laid out like tuned_grouped_fmoe.csv,
    which has no gate_mode column and blank cells in integer columns."""

    # The key and result columns gemm_moe_tune.py builds the grouped tuner with.
    KEYS = (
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
        "gate_mode",
        "ep_fused",
    )
    RESULTS = (
        "max_m",
        "tile_m",
        "tile_n",
        "tile_k",
        "m_warp",
        "n_warp",
        "num_buffers",
        "grouped_persistent_m",
        "persistent_workers",
        "kernelName1",
        "kernelName2",
        "us",
        "tflops",
        "bw",
    )
    HEADER = (
        "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
        "q_dtype_w,ep_fused,q_type,use_g1u1,doweight_stage1,max_m,tile_m,tile_n,tile_k,"
        "tile_m2,m_warp,n_warp,num_buffers,split_k1,grouped_persistent_m,"
        "persistent_workers,kernelName1,kernelName2,us,tflops,bw"
    )
    SHAPE = (
        "7168,768,384,6,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float4_e2m1fn_x2,,QuantType.per_1x32,1,0"
    )

    def _tuner(self):
        import importlib
        import sys

        tune_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "csrc",
            "ck_gemm_moe_2stages_codegen",
        )
        sys.path.insert(0, os.path.abspath(tune_dir))
        try:
            gemm_moe_tune = importlib.import_module("gemm_moe_tune")
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"gemm_moe_tune not importable: {e}")
        finally:
            sys.path.pop(0)
        return gemm_moe_tune.GroupedFmoeTuner(
            "groupedFmoeTuner",
            list(self.KEYS),
            list(self.RESULTS),
            "grouped fmoe tuner",
        )

    def _candidate(self, token, tile_m, us):
        return {
            "gfx": "gfx1250",
            "cu_num": 256,
            "token": token,
            "model_dim": 7168,
            "inter_dim": 768,
            "expert": 384,
            "topk": 6,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float8_e4m3fn",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
            "gate_mode": "GateMode.INTERLEAVE",
            "ep_fused": float("nan"),
            "max_m": tile_m,
            "tile_m": tile_m,
            "tile_n": 256,
            "tile_k": 256,
            "m_warp": 1,
            "n_warp": 4,
            "num_buffers": 2,
            "grouped_persistent_m": 1,
            "persistent_workers": "",
            "kernelName1": "grouped_gemm1_a8w4_gugu",
            "kernelName2": "grouped_gemm2_a8w4",
            "us": us,
            "tflops": 0,
            "bw": 0,
        }

    def test_replaces_in_place_and_keeps_other_rows(self):
        tuner = self._tuner()
        old_4096 = f"gfx1250,256,4096,{self.SHAPE},4096,16,256,256,16,1,4,2,1,0,,k1,k2,468.0528,0,0"
        old_8192 = f"gfx1250,256,8192,{self.SHAPE},8192,64,256,256,,1,4,2,1,0,,k1,k2,2011.94,0,0"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write(f"{self.HEADER}\n{old_4096}\n{old_8192}\n")
            path = f.name
        try:
            results = pd.DataFrame(
                [self._candidate(4096, 64, 300.5), self._candidate(2048, 32, 250.25)],
                columns=tuner.columns,
            )
            tuner.result_to_csv(results, path)
            with open(path) as f:
                lines = f.read().splitlines()
            # No gate_mode column is added, so the re-tuned row matches the old one.
            self.assertEqual(lines[0], self.HEADER)
            self.assertEqual(len(lines), 4)
            # The row this run does not tune keeps its text: tile_m2 stays blank
            # here and the other integers do not turn into "64.0".
            self.assertEqual(lines[2], old_8192)
            # The re-tuned row is replaced in place. A column the tuner does not
            # set stays blank where the file has blank cells (tile_m2), and gets
            # the value a blank means where it has none (split_k1), so the
            # config merge does not turn that column into floats.
            new_4096 = dict(zip(self.HEADER.split(","), lines[1].split(",")))
            self.assertEqual(new_4096["token"], "4096")
            self.assertEqual(new_4096["tile_m"], "64")
            self.assertEqual(new_4096["tile_m2"], "")
            self.assertEqual(new_4096["split_k1"], "1")
            self.assertEqual(new_4096["us"], "300.5")
            # A shape the file does not have yet is appended.
            self.assertEqual(lines[3].split(",")[2], "2048")
        finally:
            os.unlink(path)

    def _retune_production_row(self):
        """Re-tune the first row of a copy of aiter/configs/tuned_grouped_fmoe.csv
        with a different tile_m; return the old lines, the new lines and tile_m."""
        tuner = self._tuner()
        production = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "aiter",
            "configs",
            "tuned_grouped_fmoe.csv",
        )
        with open(production) as f:
            old_lines = f.read().splitlines()
        header = old_lines[0].split(",")
        first = dict(zip(header, old_lines[1].split(",")))
        tile_m = "64" if first["tile_m"] != "64" else "32"
        candidate = {c: first.get(c, "") for c in tuner.columns}
        candidate.update(
            gate_mode="GateMode.INTERLEAVE",
            max_m=first["token"],
            tile_m=tile_m,
            grouped_persistent_m=1,
            us=1.5,
            tflops=0,
            bw=0,
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("\n".join(old_lines) + "\n")
            path = f.name
        try:
            tuner.result_to_csv(pd.DataFrame([candidate], columns=tuner.columns), path)
            with open(path) as f:
                new_lines = f.read().splitlines()
        finally:
            os.unlink(path)
        return old_lines, new_lines, tile_m

    def test_production_layout_keeps_its_columns(self):
        # #6269 dropped max_m and grouped_persistent_m from the production file;
        # writing one row must not add them back, blank in every other row.
        old_lines, new_lines, tile_m = self._retune_production_row()
        self.assertEqual(new_lines[0], old_lines[0])
        self.assertEqual(len(new_lines), len(old_lines))
        changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
        self.assertEqual(changed, [1])
        new = dict(zip(old_lines[0].split(","), new_lines[1].split(",")))
        self.assertEqual(new["tile_m"], tile_m)

    def test_production_layout_gets_no_new_blank_cell(self):
        # A blank cell in a filled column makes the config merge write the whole
        # column as floats, which the AOT parser's int() rejects.
        old_lines, new_lines, _ = self._retune_production_row()
        header = old_lines[0].split(",")
        old_rows = [dict(zip(header, line.split(","))) for line in old_lines[1:]]
        filled = [c for c in header if all(row[c].strip() for row in old_rows)]
        new = dict(zip(header, new_lines[1].split(",")))
        self.assertEqual([c for c in filled if not new[c].strip()], [])
        for column in ("rolled_drain", "persistent_workers2"):
            if column in header:
                self.assertEqual(new[column], "0")

    def _file_with_unknown_column(self):
        header = f"{self.HEADER},new_knob"
        old_4096 = f"gfx1250,256,4096,{self.SHAPE},4096,16,256,256,16,1,4,2,1,0,,k1,k2,468.0528,0,0,7"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write(f"{header}\n{old_4096}\n")
            return f.name

    def test_unknown_filled_column_is_rejected_before_writing(self):
        tuner = self._tuner()
        path = self._file_with_unknown_column()
        try:
            with open(path) as f:
                before = f.read()
            results = pd.DataFrame(
                [self._candidate(4096, 64, 300.5)], columns=tuner.columns
            )
            with self.assertRaisesRegex(ValueError, "new_knob"):
                tuner.result_to_csv(results, path)
            with open(path) as f:
                self.assertEqual(f.read(), before)
        finally:
            os.unlink(path)

    def test_unknown_filled_column_stops_tuning_before_timing(self):
        from types import SimpleNamespace

        tuner = self._tuner()
        path = self._file_with_unknown_column()
        timed = []
        try:
            tuner._run_candidate = lambda *a: timed.append(a) or 1.0
            with self.assertRaisesRegex(ValueError, "new_knob"):
                tuner.tune(
                    pd.DataFrame([self._candidate(4096, 64, 0)]),
                    None,
                    SimpleNamespace(tune_file=path),
                )
            self.assertEqual(timed, [])
        finally:
            os.unlink(path)

    def test_csv_text_writes_integral_numbers_exactly(self):
        tuner = self._tuner()
        cases = {
            "16.0": "16",
            "1e5": "100000",
            "1.5e2": "150",
            "9007199254740993.0": "9007199254740993",
            "300.5": "300.5",
            "-1": "-1",
            "nan": "",
            "": "",
            "torch.bfloat16": "torch.bfloat16",
            "grouped_gemm1_a8w4_gugu": "grouped_gemm1_a8w4_gugu",
        }
        self.assertEqual({k: tuner._csv_text(k) for k in cases}, cases)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestFmoeResultToCsvKeepsReplacedRows(unittest.TestCase):
    """FmoeTuner.result_to_csv on a copy of the shipped tuned_fmoe.csv. A FlyDSL row
    that replaced a tuned CK / ASM row keeps that row next to it (_tag
    flydsl_fallback): the runtime gives it to the calls the FlyDSL row cannot run.
    A write-back keeps the replaced rows of the keys it does not tune, drops the one
    of a key it tunes back to a CK row, keeps the one of a key it tunes to another
    FlyDSL config, and makes one for a CK key it tunes to a gfx942 FlyDSL row."""

    KEYS = (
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
    )
    RESULTS = (
        "block_m",
        "ksplit",
        "us1",
        "kernelName1",
        "err1",
        "us2",
        "kernelName2",
        "err2",
        "us",
        "run_1stage",
        "xbf16",
        "flat",
        "tflops",
        "bw",
        "nt",
    )
    FLYDSL = "impl__flydsl_gfx942__"

    def _tuner(self):
        import importlib
        import sys

        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
        tune_dir = os.path.join(root, "csrc", "ck_gemm_moe_2stages_codegen")
        sys.path.insert(0, os.path.abspath(tune_dir))
        try:
            gemm_moe_tune = importlib.import_module("gemm_moe_tune")
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"gemm_moe_tune not importable: {e}")
        finally:
            sys.path.pop(0)
        tuner = gemm_moe_tune.FmoeTuner(
            "fmoeTuner", list(self.KEYS), list(self.RESULTS), "fmoe tuner"
        )
        return tuner, os.path.join(root, "aiter", "configs", "tuned_fmoe.csv")

    def _table(self, path):
        """{key: row} of the live rows and of the replaced rows of a tuned file."""
        df = pd.read_csv(path, keep_default_na=False)
        if "gfx" not in df:
            df.insert(0, "gfx", "gfx942")
        live, replaced = {}, {}
        for _, row in df.iterrows():
            key = tuple(str(row[k]) for k in self.KEYS)
            tag = str(row.get("_tag", "")).strip()
            if tag == "flydsl_fallback":
                replaced[key] = row
            elif tag == "":
                live[key] = row
        return live, replaced

    def _result(self, key, name1, name2, block_m):
        row = dict(zip(self.KEYS, key))
        for column in ("cu_num", "token", "model_dim", "inter_dim", "expert", "topk"):
            row[column] = int(row[column])
        row.update(dict.fromkeys(self.RESULTS, 0))
        row.update(kernelName1=name1, kernelName2=name2, block_m=block_m, us=1.5)
        return row

    def test_write_back_keeps_the_replaced_rows(self):
        tuner, shipped = self._tuner()
        live, replaced = self._table(shipped)
        gfx942 = [k for k in live if k[0] == "gfx942" and k[1] == "80"]
        moved = [k for k in gfx942 if k in replaced]
        if len(moved) < 2:
            self.skipTest(
                "the shipped table has no gfx942 FlyDSL row with a replaced row"
            )
        ck = [
            k
            for k in gfx942
            if k not in replaced and "moe_ck2stages" in str(live[k]["kernelName1"])
        ]
        unrelated, to_flydsl = ck[0], ck[1]
        to_ck, to_other_config = moved[0], moved[1]
        ck_names = [str(live[unrelated][c]) for c in ("kernelName1", "kernelName2")]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tuned_fmoe.csv")
            shutil.copy(shipped, path)
            results = pd.DataFrame(
                [
                    self._result(unrelated, *ck_names, 32),
                    self._result(to_ck, *ck_names, 32),
                    self._result(
                        to_other_config,
                        self.FLYDSL + "16_16_16_False:default:0",
                        "",
                        16,
                    ),
                    self._result(
                        to_flydsl, self.FLYDSL + "64_128_128_True:default:0", "", 64
                    ),
                ],
                columns=tuner.columns,
            )
            tuner.result_to_csv(results, path)
            new_live, new_replaced = self._table(path)

        self.assertEqual(set(new_live), set(live))
        self.assertEqual(set(new_replaced), (set(replaced) - {to_ck}) | {to_flydsl})
        # Every replaced row of a key this run did not tune names the same kernels.
        names = ("kernelName1", "kernelName2")
        for key, row in replaced.items():
            if key != to_ck:
                self.assertEqual(
                    [str(new_replaced[key][c]) for c in names],
                    [str(row[c]) for c in names],
                    key,
                )
                self.assertEqual(
                    int(float(new_replaced[key]["block_m"])), int(row["block_m"]), key
                )
        # The key tuned back to CK is a plain CK row; the one tuned to another
        # FlyDSL config kept its replaced row; the CK key tuned to FlyDSL has
        # the row it was as its replaced row.
        self.assertEqual(str(new_live[to_ck]["kernelName1"]), ck_names[0])
        self.assertTrue(
            str(new_live[to_other_config]["kernelName1"]).endswith(
                "16_16_16_False:default:0"
            )
        )
        self.assertEqual(
            [str(new_replaced[to_flydsl][c]) for c in names],
            [str(live[to_flydsl][c]) for c in names],
        )
        self.assertEqual(str(new_live[unrelated]["us"]), "1.5")
