# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Level 1: the MX GEMM tuner on the dispatch contract (no GPU required).

The tuner serves two tables: ``a8w8_mxfp8_bpreshuffle_tuned_gemm`` and, with
``--mxscale_table``, ``a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm``. The
tests cover what a fresh-process check needs:

- ``expected_selection`` of each kind of row, per table;
- the real dispatch code records the same selection for every row of the
  shipped CSVs (the runners are stubbed, the lookup and the guards are real);
- ``--run_config`` of a mixed gfx950 and gfx1250 table checks only this GPU;
- a failed tune exits non-zero;
- ``--errRatio`` and ``--compare`` reach the probe and the model-config merge;
- ``selection_probe`` on stubbed runners.

Run:
    python3 -m unittest op_tests.tuning_tests.test_mx_gemm_tuner_contract -v
"""

import argparse
import glob
import importlib
import importlib.util
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

import pandas as pd
import torch

from aiter import dtypes
from aiter.ops import gemm_op_a8w8 as op
from aiter.ops import gemm_op_common
from aiter.utility import dispatch_verification
from csrc.gemm_a8w8_mxfp8_bpreshuffle import gemm_a8w8_mxfp8_bpreshuffle_tune as tune

CONFIGS = Path(__file__).resolve().parents[2] / "aiter" / "configs"
MXFP8_TABLE = "a8w8_mxfp8_bpreshuffle_tuned_gemm"
MXSCALE_TABLE = "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm"
KEY = ["gfx", "cu_num", "M", "N", "K", "w_scale_block"]
RESULT = [
    "libtype",
    "kernelId",
    "splitK",
    "us",
    "kernelName",
    "tflops",
    "bw",
    "errRatio",
]
TUNED_HEADER = ",".join(KEY + RESULT)
MXPSH = "flydsl_mxpsh_16x32x256_F8_F8_B16_w0_x0_sk1_pf_nt"
BMM = "flydsl_bmm_mxfp8_mfma_t16x32x128_w1x2_nb8_sk8_sps"
WMMA = "flydsl_mxfp8_32_bpreshuffle_wmma_t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1"
EIGHT_WAVE = "flydsl_mxfp8_8w_256x256x128_F8_F8_B16_3x8"


def make_tuner(mxscale):
    tuner = tune.GemmA8W8MXFP8BpreshuffleTuner(
        MXSCALE_TABLE if mxscale else MXFP8_TABLE,
        key=KEY,
        resultList=RESULT,
        description="test",
    )
    tuner._mxscale_table = mxscale
    return tuner


def table_files(table):
    """Tuned CSVs of one table: the default file and every model config."""
    paths = [CONFIGS / f"{table}.csv"]
    paths += map(
        Path, sorted(glob.glob(str(CONFIGS / "model_configs" / f"*{table}.csv")))
    )
    return [path for path in paths if path.exists()]


def read_table(path, default_block):
    df = pd.read_csv(path)
    return gemm_op_common.with_mxscale_w_scale_block(df, str(path), default_block)


def operands(m, n, k, block):
    """Zero-stride tensors: dispatch reads shapes and dtypes, never data."""

    def blank(shape, dtype):
        return torch.empty((), dtype=dtype).expand(*shape)

    w_rows, cols = {"1x32": (1, 32), "32x32": (32, 32), "128x128": (128, 128)}[block]
    return (
        blank((m, k), dtypes.fp8),
        blank((n, k), dtypes.fp8),
        blank((m, k // (128 if block == "128x128" else 32)), dtypes.fp8_e8m0),
        blank((n // w_rows, k // cols), dtypes.fp8_e8m0),
        blank((m, n), dtypes.bf16),
    )


class TestExpectedSelection(unittest.TestCase):
    def test_mxfp8_table_names_libtype_and_kernel(self):
        tuner = make_tuner(False)
        for name in (MXPSH, BMM, WMMA, EIGHT_WAVE):
            row = {"gfx": "gfx950", "libtype": "flydsl", "kernelName": name}
            self.assertEqual(
                tuner.expected_selection(row),
                {"libtype": "flydsl", "kernelName": name},
            )

    def test_mxscale_table_names_the_backend_too(self):
        tuner = make_tuner(True)
        cases = (
            ("flydsl", "mxfp8", MXPSH),
            ("flydsl", "bmm", BMM),
            ("flydsl", "mxfp8", EIGHT_WAVE),
            ("opus", 8694, "opus_gemm_gfx950_staged_b_m64n64k256_w4x2_sp64"),
        )
        for libtype, kernel_id, name in cases:
            row = {
                "gfx": "gfx950",
                "libtype": libtype,
                "kernelId": kernel_id,
                "kernelName": name,
            }
            self.assertEqual(
                tuner.expected_selection(row),
                {"libtype": libtype, "kernelId": kernel_id, "kernelName": name},
            )

    def test_a_row_dispatch_does_not_record_is_only_run(self):
        row = {
            "gfx": "gfx1250",
            "libtype": "flydsl",
            "kernelId": 566,
            "kernelName": WMMA,
        }
        self.assertIsNone(make_tuner(True).expected_selection(row))
        self.assertIsNotNone(make_tuner(False).expected_selection(row))

    def test_a_shape_without_a_row_expects_nothing(self):
        for mxscale in (False, True):
            row = pd.Series({"M": 1, "N": 2, "K": 3, "w_scale_block": "1x32"})
            self.assertIsNone(make_tuner(mxscale).expected_selection(row))

    def test_pre_process_picks_the_family_of_the_table(self):
        for flags, family in (
            ([], op.MXFP8_SELECTION_FAMILY),
            (["--mxscale_table"], op.MXSCALE_SELECTION_FAMILY),
        ):
            with tempfile.TemporaryDirectory() as root:
                untuned = Path(root, "untuned.csv")
                untuned.write_text("M,N,K,w_scale_block\n1,512,7168,1x32\n")
                tuner = tune.GemmA8W8MXFP8BpreshuffleTuner(
                    MXFP8_TABLE, key=KEY, resultList=RESULT, description="test"
                )
                argv = ["prog", *flags, "-i", str(untuned), "-o", f"{root}/out.csv"]
                with mock.patch.object(sys, "argv", argv):
                    args = tuner.parse_args()
                with (
                    mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
                    mock.patch.object(tuner, "get_cu_num", return_value=256),
                ):
                    tuner.pre_process(args)
                    row = {"gfx": "gfx950", "cu_num": 256, "M": 1, "N": 512, "K": 7168}
                    with mock.patch.object(
                        dispatch_verification, "verify_dispatch"
                    ) as spawn:
                        tuner.verify_dispatch(row, None, args)
                self.assertEqual(tuner.SELECTION_FAMILY, family)
                self.assertEqual(spawn.call_args.kwargs["family"], family)

    def test_probe_module_is_importable_from_the_repository_root(self):
        module = importlib.import_module(make_tuner(False).SELECTION_PROBE_MODULE)
        self.assertTrue(callable(module.selection_probe))
        self.assertEqual(make_tuner(False).SELECTION_PROBE_MODULE, tune.__name__)


class TestDispatchRecordsWhatTheRowSays(unittest.TestCase):
    """For every row of the shipped CSVs, the real dispatch records the
    selection that ``expected_selection`` names."""

    def setUp(self):
        for module in (
            "aiter.ops.flydsl.batched_gemm_a8w8",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8",
            "aiter.ops.flydsl.mxscale_preshuffle_kernels",
            "aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250",
            "aiter.ops.opus",
        ):
            try:
                importlib.import_module(module)
            except ImportError as error:
                self.skipTest(f"{module} is not importable: {error}")
        self.recorded = []
        self.addCleanup(mock.patch.stopall)
        for target, name in (
            ("aiter.ops.flydsl.batched_gemm_a8w8", "run_bmm_a8w8_mxfp8"),
            ("aiter.ops.flydsl.gemm_a8w8_mxfp8", "run_gemm_a8w8_mxfp8"),
            (
                "aiter.ops.flydsl.mxscale_preshuffle_kernels",
                "run_gemm_a8w8_mxfp8_gfx950",
            ),
            (
                "aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250",
                "run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250",
            ),
            ("aiter.ops.opus", "opus_gemm"),
        ):
            mock.patch.object(
                importlib.import_module(target), name, lambda *a, **k: None
            ).start()
        mock.patch.object(op, "warm_up_tuned_shape", lambda *a, **k: True).start()
        mock.patch.object(gemm_op_common, "get_padded_m", lambda m, *_: m).start()
        mock.patch.object(
            op,
            "record_selection",
            lambda family, **s: self.recorded.append((family, s)),
        ).start()

    def table(self, path, attribute):
        """Serve ``path`` as the table, as the runtime serves a merged file."""
        mock.patch.object(
            op, "AITER_CONFIGS", SimpleNamespace(**{attribute: str(path)})
        ).start()
        for cached in (
            op._load_mxfp8_bpreshuffle_tuned,
            op._load_mxscale_bpreshuffle_tuned,
        ):
            cached.cache_clear()

    def dispatch(self, row, mxscale):
        # The lookups cache on the shape alone: the GPU is fixed in serving.
        for cached in (
            op._get_mxfp8_bpreshuffle_config,
            op._mxscale_bpreshuffle_tuned_nk,
            op.get_mxscale_bpreshuffle_config,
        ):
            cached.cache_clear()
        m, n, k = (int(row[key]) for key in ("M", "N", "K"))
        xq, wq, x_scale, w_scale, out = operands(m, n, k, row["w_scale_block"])
        self.recorded.clear()
        with (
            mock.patch.object(op, "get_gfx", lambda: row["gfx"]),
            mock.patch.object(op, "get_cu_num", lambda: int(row["cu_num"])),
        ):
            if mxscale:
                op._gemm_mxscale_bpreshuffle(xq, wq, x_scale, w_scale, out)
            else:
                inspect.unwrap(op.gemm_a8w8_mxfp8_bpreshuffle)(
                    xq, wq, x_scale, w_scale, out=out
                )
        return self.recorded

    def check_table(self, mxscale):
        table = MXSCALE_TABLE if mxscale else MXFP8_TABLE
        attribute = (
            "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE"
            if mxscale
            else "AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE"
        )
        family = op.MXSCALE_SELECTION_FAMILY if mxscale else op.MXFP8_SELECTION_FAMILY
        tuner = make_tuner(mxscale)
        files = table_files(table)
        self.assertTrue(files, f"no tuned CSV of {table}")
        checked = 0
        for path in files:
            df = read_table(path, "128x128" if mxscale else "1x32")
            # A repeated shape serves one of its rows; the others are not dispatched.
            df = df.drop_duplicates(KEY, keep=False)
            self.table(path, attribute)
            for _, row in df.iterrows():
                expected = tuner.expected_selection(row)
                if expected is None:
                    continue
                recorded = self.dispatch(row, mxscale)
                with self.subTest(file=path.name, shape=tuple(row[KEY])):
                    self.assertEqual(len(recorded), 1, recorded)
                    self.assertEqual(recorded[0][0], family)
                    self.assertEqual(
                        {k: str(v) for k, v in recorded[0][1].items()},
                        {k: str(v) for k, v in expected.items()},
                    )
                checked += 1
        self.assertGreater(checked, 0)

    def test_every_mxfp8_row(self):
        self.check_table(False)

    def test_every_mxscale_row(self):
        self.check_table(True)

    def test_an_untuned_shape_records_a_selection_no_row_names(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "tuned.csv")
            path.write_text(TUNED_HEADER + "\n")
            self.table(
                path, "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE"
            )
            row = {
                "gfx": "gfx950",
                "cu_num": 256,
                "M": 16,
                "N": 512,
                "K": 7168,
                "w_scale_block": "128x128",
            }
            recorded = self.dispatch(row, True)
        self.assertEqual(
            recorded, [(op.MXSCALE_SELECTION_FAMILY, {"libtype": "heuristic"})]
        )

    def test_a_row_dispatch_drops_is_not_recorded_as_the_row(self):
        # An 8-wave row at an M past its 32-bit bound runs the batched GEMM heuristic.
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import NAME_PREFIX

        name = f"{NAME_PREFIX}_256x256x128_test"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "tuned.csv")
            path.write_text(
                TUNED_HEADER
                + f"\ngfx950,256,16,512,7168,128x128,flydsl,mxfp8,1,1.0,{name},0,0,0\n"
            )
            self.table(
                path, "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE"
            )
            row = {
                "gfx": "gfx950",
                "cu_num": 256,
                "M": 16,
                "N": 512,
                "K": 7168,
                "w_scale_block": "128x128",
            }
            with mock.patch(
                "aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave.fits_shape", lambda *a: False
            ):
                recorded = self.dispatch(row, True)
        self.assertEqual(
            recorded, [(op.MXSCALE_SELECTION_FAMILY, {"libtype": "heuristic"})]
        )


class TestRunConfigOnMixedTable(unittest.TestCase):
    def test_rows_of_another_gpu_are_not_verified(self):
        with tempfile.TemporaryDirectory() as root:
            tuned = Path(root, "tuned.csv")
            tuned.write_text(
                TUNED_HEADER
                + "\n"
                + f"gfx950,256,16,512,7168,1x32,flydsl,bmm,1,1.0,{BMM},0,0,0\n"
                + f"gfx1250,256,16,512,7168,1x32,flydsl,-1,1,1.0,{WMMA},0,0,0\n"
                + f"gfx950,80,16,512,7168,1x32,flydsl,bmm,1,1.0,{BMM},0,0,0\n"
            )
            untuned = Path(root, "untuned.csv")
            untuned.write_text("M,N,K,w_scale_block\n16,512,7168,1x32\n")
            tuner = make_tuner(False)
            argv = [
                "prog",
                "-i",
                str(untuned),
                "-o",
                str(Path(root, "out.csv")),
                "--run_config",
                str(tuned),
            ]
            with mock.patch.object(sys, "argv", argv):
                args = tuner.parse_args()
            verified = []

            def verify(row, config_file, _args):
                verified.append(dict(row))
                return dispatch_verification.DispatchVerification(
                    "verified", None, [], 1.0, "", 0.0
                )

            shown = []
            with (
                mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
                mock.patch.object(tuner, "get_cu_num", return_value=256),
                mock.patch.object(tuner, "verify_dispatch", verify),
                mock.patch.object(
                    tuner, "_set_config_env_for_run_config", return_value=(None, 0)
                ),
                mock.patch.object(tuner, "_restore_config_env"),
                mock.patch.object(
                    tuner,
                    "_print_benchmark_results",
                    lambda _title, results: shown.extend(results),
                ),
            ):
                tuner.run(args)
        self.assertEqual([(r["gfx"], r["cu_num"]) for r in verified], [("gfx950", 256)])
        self.assertEqual([r["status"] for r in shown], ["ok"])

    def test_verification_of_a_row_keyed_on_another_gpu_fails_not_runs(self):
        tuner = make_tuner(False)
        row = {"gfx": "gfx1250", "cu_num": 256, "M": 16, "N": 512, "K": 7168}
        args = argparse.Namespace(warmup=1, iters=1, timeout=1)
        with (
            mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
            mock.patch.object(tuner, "get_cu_num", return_value=256),
            mock.patch.object(dispatch_verification, "verify_dispatch") as spawn,
        ):
            result = tuner.verify_dispatch(row, None, args)
        self.assertEqual(result.status, "failed")
        spawn.assert_not_called()

    def test_the_probe_row_names_its_table(self):
        args = argparse.Namespace(warmup=1, iters=1, timeout=1)
        for mxscale, table in ((False, "mxfp8"), (True, "mxscale")):
            tuner = make_tuner(mxscale)
            row = {"gfx": "gfx950", "cu_num": 256, "M": 16, "N": 512, "K": 7168}
            with (
                mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
                mock.patch.object(tuner, "get_cu_num", return_value=256),
                mock.patch.object(dispatch_verification, "verify_dispatch") as spawn,
            ):
                tuner.verify_dispatch(row, None, args)
            self.assertEqual(spawn.call_args.kwargs["row"]["table"], table)
            self.assertEqual(spawn.call_args.kwargs["probe_module"], tune.__name__)


class TestFailedTuneExitsNonZero(unittest.TestCase):
    def run_tune(self, mxscale, tune_result):
        with tempfile.TemporaryDirectory() as root:
            untuned = Path(root, "untuned.csv")
            untuned.write_text("M,N,K,w_scale_block\n16,512,7168,128x128\n")
            output = Path(root, "out.csv")
            tuner = tune.GemmA8W8MXFP8BpreshuffleTuner(
                MXFP8_TABLE, key=KEY, resultList=RESULT, description="test"
            )
            argv = ["prog", "-i", str(untuned), "-o", str(output)]
            if mxscale:
                argv.append("--mxscale_table")
            with mock.patch.object(sys, "argv", argv):
                args = tuner.parse_args()
            self.tuner = tuner
            with (
                mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
                mock.patch.object(tuner, "get_cu_num", return_value=256),
                mock.patch.object(tuner, "tune", tune_result),
            ):
                tuner.run(args, False)

    def test_a_tune_that_finds_nothing_exits_non_zero(self):
        for mxscale in (False, True):
            with self.subTest(mxscale=mxscale):
                with self.assertRaises(SystemExit) as raised:
                    self.run_tune(mxscale, lambda *_: [])
                self.assertEqual(raised.exception.code, 1)

    def test_a_tune_that_raises_exits_non_zero(self):
        def broken(*_):
            raise RuntimeError("no candidate runs")

        for mxscale in (False, True):
            with self.subTest(mxscale=mxscale):
                with self.assertRaises(SystemExit) as raised:
                    self.run_tune(mxscale, broken)
                self.assertEqual(raised.exception.code, 1)

    def test_a_tune_whose_candidates_all_fail_exits_non_zero(self):
        shape = dict(zip(KEY, ("gfx950", 256, 16, 512, 7168, "128x128")))
        invalid = pd.DataFrame(
            [
                {
                    **shape,
                    "libtype": "flydsl",
                    "kernelId": "bmm",
                    "splitK": 1,
                    "us": -1,
                    "kernelName": "None",
                    "tflops": 0,
                    "bw": 0,
                    "errRatio": 1.0,
                }
            ]
        )
        with (
            mock.patch.object(
                tune.GemmA8W8MXFP8BpreshuffleTuner,
                "post_process",
                lambda *_a, **_k: invalid,
            ),
            self.assertRaises(SystemExit) as raised,
        ):
            self.run_tune(True, lambda *_: [object()])
        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(len(self.tuner.failed), 1)

    def test_a_tune_that_succeeds_exits_zero(self):
        shape = dict(zip(KEY, ("gfx950", 256, 16, 512, 7168, "128x128")))
        valid = pd.DataFrame(
            [
                {
                    **shape,
                    "libtype": "flydsl",
                    "kernelId": "bmm",
                    "splitK": 1,
                    "us": 5.0,
                    "kernelName": BMM,
                    "tflops": 1,
                    "bw": 1,
                    "errRatio": 0.0,
                }
            ]
        )
        with mock.patch.object(
            tune.GemmA8W8MXFP8BpreshuffleTuner,
            "post_process",
            lambda *_a, **_k: valid,
        ):
            self.run_tune(True, lambda *_: [object()])
        self.assertTrue(self.tuner.failed.empty)


class TestErrRatioReachesTheProbe(unittest.TestCase):
    def limit_in_probe_row(self, err_ratio, row_extra=None):
        args = argparse.Namespace(warmup=1, iters=1, timeout=1, errRatio=err_ratio)
        row = {"gfx": "gfx950", "cu_num": 256, "M": 16, "N": 512, "K": 7168}
        row.update(row_extra or {})
        tuner = make_tuner(False)
        with (
            mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
            mock.patch.object(tuner, "get_cu_num", return_value=256),
            mock.patch.object(dispatch_verification, "verify_dispatch") as spawn,
        ):
            tuner.verify_dispatch(row, None, args)
        return spawn.call_args.kwargs["row"]

    def test_the_errratio_option_sets_the_limit(self):
        for err_ratio in (0.01, 0.2):
            with self.subTest(err_ratio=err_ratio):
                row = self.limit_in_probe_row(err_ratio)
                self.assertEqual(row["err_limit"], err_ratio)
                self.assertIn("errRatio", row["err_limit_desc"])

    def test_a_larger_error_in_the_csv_row_raises_the_limit(self):
        row = self.limit_in_probe_row(0.01, {"errRatio": 0.3})
        self.assertGreater(row["err_limit"], 0.3)


class TestModelConfigsOfCompare(unittest.TestCase):
    def merged(self, mxscale, config_file="candidate.csv"):
        tuner = make_tuner(mxscale)
        tuner._substituted_config = "candidate.csv"
        return tuner._with_model_configs(config_file)

    def test_each_table_merges_the_model_files_of_its_own_family(self):
        from aiter.jit.core import model_config_files

        for mxscale, table in ((False, MXFP8_TABLE), (True, MXSCALE_TABLE)):
            with self.subTest(table=table):
                files = self.merged(mxscale).split(os.pathsep)
                self.assertEqual(files[0], "candidate.csv")
                self.assertEqual(sorted(files[1:]), sorted(model_config_files(table)))
                self.assertGreater(len(files), 2)

    def test_the_mxscale_table_merges_no_mxfp8_file(self):
        files = self.merged(True).split(os.pathsep)
        self.assertFalse([f for f in files if "mxfp8" in os.path.basename(f)])

    def test_a_file_the_user_names_is_read_as_given(self):
        for mxscale in (False, True):
            self.assertEqual(self.merged(mxscale, "other.csv"), "other.csv")


class TestSelectionProbe(unittest.TestCase):
    ROW: ClassVar[dict] = {
        "M": 16,
        "N": 512,
        "K": 7168,
        "err_limit": 0.1,
        "err_limit_desc": "limit",
    }

    def probe(self, row, err=0.01, gfx="gfx950"):
        data = {
            key: torch.empty(1, dtype=dtypes.bf16)
            for key in (
                "x",
                "weight_shuffle",
                "x_scale",
                "w_scale",
                "out",
                "x_deq",
                "w_deq",
            )
        }
        perftest = mock.Mock(return_value=(data["out"], 12.5))
        with (
            mock.patch.object(tune, "generate_data", return_value=data) as generate,
            mock.patch.object(tune, "run_torch", return_value=data["out"]),
            mock.patch("aiter.test_common.run_perftest", perftest),
            mock.patch("aiter.test_common.checkAllclose", return_value=err),
            mock.patch("aiter.jit.utils.chip_info.get_gfx_runtime", return_value=gfx),
            mock.patch("aiter.jit.utils.chip_info.get_cu_num", return_value=256),
        ):
            result = tune.selection_probe(row, 1, 2)
        return result, perftest, generate

    def test_the_table_picks_the_public_op(self):
        for table, name in (
            ("mxfp8", "gemm_a8w8_mxfp8_bpreshuffle"),
            ("mxscale", "gemm_a8w8_blockscale_bpreshuffle"),
        ):
            block = "128x128" if table == "mxscale" else "1x32"
            row = {**self.ROW, "table": table, "w_scale_block": block}
            result, perftest, generate = self.probe(row)
            self.assertIs(perftest.call_args.args[0], getattr(op, name))
            self.assertEqual(generate.call_args.args[-1], block)
            self.assertEqual(result, {"latency_us": 12.5})

    def test_an_error_above_the_limit_fails(self):
        row = {**self.ROW, "table": "mxfp8", "w_scale_block": "1x32"}
        with self.assertRaisesRegex(AssertionError, "above limit"):
            self.probe(row, err=0.2)
        self.assertEqual(self.probe(row, err=0.1)[0], {"latency_us": 12.5})

    def test_a_coarse_block_needs_the_mxscale_table(self):
        row = {**self.ROW, "table": "mxfp8", "w_scale_block": "128x128"}
        with self.assertRaisesRegex(ValueError, "--mxscale_table"):
            self.probe(row)

    def test_a_large_shape_runs_on_one_copy(self):
        row = {**self.ROW, "table": "mxfp8", "w_scale_block": "1x32"}
        self.assertEqual(self.probe(row)[1].call_args.kwargs["num_rotate_args"], 0)
        small = [torch.empty(1, dtype=dtypes.fp8)]
        large = [torch.empty((), dtype=dtypes.fp8).expand(tune.LARGE_SHAPE_BYTES + 1)]
        self.assertEqual(tune.probe_rotate_args(small), 0)
        self.assertEqual(tune.probe_rotate_args(large), 1)
        self.assertEqual(tune.probe_rotate_args(large[:0]), 0)


if __name__ == "__main__":
    unittest.main()
