# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Level 1: the MX GEMM tuner on the dispatch contract (no GPU required).

The tuner serves two tables: ``a8w8_mxfp8_bpreshuffle_tuned_gemm`` and, with
``--mxscale_table``, ``a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm``. The
tests cover what a fresh-process check needs:

- ``expected_selection`` of each kind of row, per table;
- the probe records the same selection for every row of the shipped CSVs
  (the runners are stubbed, the lookup and the guards are real);
- ``--run_config`` of a mixed gfx950 and gfx1250 table checks only this GPU;
- ``--compare`` merges the model files of the table it tunes;
- ``selection_probe`` on stubbed runners.

The error limit, the typed ``mismatch`` status and the exit code of
``--run_config`` belong to the shared base and have their tests in
``test_dispatch_verification``.

Run:
    python3 -m unittest op_tests.tuning_tests.test_mx_gemm_tuner_contract -v
"""

import glob
import hashlib
import importlib
import importlib.util
import inspect
import os
import shutil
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
MXFP8_TABLE = tune.MXFP8_TABLE
MXSCALE_TABLE = tune.MXSCALE_TABLE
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
    """Meta tensors: dispatch reads shapes, dtypes and strides, never data."""

    def blank(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="meta")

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
        for flags, family, table in (
            ([], tune.MXFP8_FAMILY, MXFP8_TABLE),
            (["--mxscale_table"], tune.MXSCALE_FAMILY, MXSCALE_TABLE),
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
                self.assertEqual(tuner.table_name(), table)
                self.assertEqual(spawn.call_args.kwargs["family"], family)

    def pre_processed(self, *flags):
        tuner = make_tuner(False)
        with mock.patch.object(sys, "argv", ["prog", *flags]):
            args = tuner.parse_args()
        with (
            mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
            mock.patch.object(tuner, "get_cu_num", return_value=256),
            mock.patch.object(tune.GemmCommonTuner, "pre_process", lambda *_: None),
        ):
            tuner.pre_process(args)
        return args

    def test_the_mxscale_table_reads_its_own_shape_list_by_default(self):
        for flags, tuned, untuned in (
            ([], tune.TUNED_FILE, tune.UNTUNED_FILE),
            (["--mxscale_table"], tune.MXSCALE_TUNED_FILE, tune.MXSCALE_UNTUNED_FILE),
        ):
            args = self.pre_processed(*flags)
            self.assertEqual((args.tune_file, args.untune_file), (tuned, untuned))

    def test_a_shape_list_the_user_names_is_read_as_given(self):
        args = self.pre_processed("--mxscale_table", "-i", "mine.csv", "-o", "out.csv")
        self.assertEqual(args.untune_file, "mine.csv")

    def test_probe_module_is_importable_from_the_repository_root(self):
        module = importlib.import_module(make_tuner(False).SELECTION_PROBE_MODULE)
        self.assertTrue(callable(module.selection_probe))
        self.assertEqual(make_tuner(False).SELECTION_PROBE_MODULE, tune.__name__)


class TestDispatchRecordsWhatTheRowSays(unittest.TestCase):
    """For every row of the shipped CSVs, the probe records the selection that
    ``expected_selection`` names."""

    def setUp(self):
        for module in (
            "aiter.ops.flydsl.batched_gemm_a8w8",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8",
            "aiter.ops.flydsl.mxscale_preshuffle_kernels",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave",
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
            (
                "aiter.ops.flydsl.mxscale_preshuffle_kernels",
                "flydsl_mxscale_preshuffle_gemm",
            ),
            ("aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave", "run_gemm_a8w8_mxfp8_4wave"),
            ("aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave", "run_gemm_a8w8_mxfp8_8wave"),
            ("aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave", "run_gemm_a8w8_mxfp8_kwave"),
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
            dispatch_verification,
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
            tune._recording_backends(
                tune.MXSCALE_FAMILY if mxscale else tune.MXFP8_FAMILY
            ),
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
        family = tune.MXSCALE_FAMILY if mxscale else tune.MXFP8_FAMILY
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
        self.assertEqual(recorded, [(tune.MXSCALE_FAMILY, {"libtype": "heuristic"})])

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
        self.assertEqual(recorded, [(tune.MXSCALE_FAMILY, {"libtype": "heuristic"})])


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


class TestModelConfigsOfCompare(unittest.TestCase):
    def merged(self, mxscale, config_file="candidate.csv"):
        tuner = make_tuner(mxscale)
        tuner._substituted_config = "candidate.csv"
        try:
            return tuner._with_model_configs(config_file)
        finally:
            tuner._drop_probe_copies()

    def test_each_table_merges_the_model_files_of_its_own_family(self):
        from aiter.jit.core import model_config_files

        for mxscale, table in ((False, MXFP8_TABLE), (True, MXSCALE_TABLE)):
            with self.subTest(table=table):
                files = self.merged(mxscale).split(os.pathsep)
                self.assertEqual(files[0], "candidate.csv")
                self.assertEqual(
                    sorted(os.path.basename(f) for f in files[1:]),
                    sorted(os.path.basename(f) for f in model_config_files(table)),
                )
                self.assertGreater(len(files), 2)

    def test_the_mxscale_table_merges_no_mxfp8_file(self):
        files = self.merged(True).split(os.pathsep)
        self.assertFalse([f for f in files if "mxfp8" in os.path.basename(f)])

    def test_a_file_the_user_names_is_read_as_given(self):
        for mxscale in (False, True):
            self.assertEqual(self.merged(mxscale, "other.csv"), "other.csv")


def digest(paths):
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}


class TestCompareProbeKeepsTheDefaultTablesIntact(unittest.TestCase):
    """``--compare`` without ``-o`` tunes the default dsv4 table of the mode.
    The probe must read the candidate and copies, never that table. It used
    to read both, and the loader emptied the table."""

    MODES: ClassVar[tuple] = (
        (False, tune.TUNED_FILE, MXFP8_TABLE),
        (True, tune.MXSCALE_TUNED_FILE, MXSCALE_TABLE),
    )

    def compare_list(self, tuner, output, directory):
        candidate = Path(directory, "candidate.csv")
        shutil.copyfile(output, candidate)
        tuner._replaced_table = str(output)
        tuner._substituted_config = str(candidate)
        return str(candidate), tuner._with_model_configs(str(candidate)).split(
            os.pathsep
        )

    def test_the_probe_list_holds_the_candidate_and_copies_only(self):
        for mxscale, default, table in self.MODES:
            with self.subTest(table=table), tempfile.TemporaryDirectory() as directory:
                output = Path(__file__).resolve().parents[2] / default
                self.assertTrue(output.exists(), output)
                sources = table_files(table)
                before = digest(sources)
                tuner = make_tuner(mxscale)
                candidate, listed = self.compare_list(tuner, output, directory)
                self.assertEqual(listed[0], candidate)
                self.assertFalse({str(p) for p in sources} & set(listed))
                from aiter.jit.core import model_config_files

                self.assertEqual(
                    sorted(os.path.basename(p) for p in listed[1:]),
                    sorted(
                        os.path.basename(p)
                        for p in model_config_files(table)
                        if os.path.basename(p) != output.name
                    ),
                )
                tuner._drop_probe_copies()
                self.assertEqual(digest(sources), before)

    def test_the_loader_takes_that_list_and_changes_no_source_table(self):
        from aiter.jit.core import AITER_CONFIGS

        for mxscale, default, table in self.MODES:
            with self.subTest(table=table), tempfile.TemporaryDirectory() as directory:
                output = Path(__file__).resolve().parents[2] / default
                before = digest(table_files(table))
                tuner = make_tuner(mxscale)
                _, listed = self.compare_list(tuner, output, directory)
                AITER_CONFIGS.update_config_files(
                    os.pathsep.join(listed),
                    table,
                    tuner.get_arg_defaults()["config_env_name"],
                )
                tuner._drop_probe_copies()
                self.assertEqual(digest(table_files(table)), before)

    def test_the_old_list_made_the_loader_empty_the_output_table(self):
        from aiter.jit.core import AITER_CONFIGS

        mxscale, default, table = self.MODES[0]
        with tempfile.TemporaryDirectory() as directory:
            sources = [Path(shutil.copy(p, directory)) for p in table_files(table)]
            output = next(p for p in sources if p.name == Path(default).name)
            candidate = Path(directory, "candidate.csv")
            shutil.copyfile(output, candidate)
            old_list = [str(candidate), *map(str, sources)]
            with self.assertRaises(RuntimeError):
                AITER_CONFIGS.update_config_files(
                    os.pathsep.join(old_list),
                    table,
                    make_tuner(mxscale).get_arg_defaults()["config_env_name"],
                )
            self.assertEqual(len(pd.read_csv(output)), 0)


class TestProbeRecordsTheKernelTheRunnerLaunches(unittest.TestCase):
    """The real gfx950 runner decides the kernel. Only the GPU launches are
    stubbed. A 4-wave name the shape does not fit runs an mxpsh tile, and the
    probe must record that tile."""

    def setUp(self):
        for module in (
            "aiter.ops.flydsl.mxscale_preshuffle_kernels",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave",
            "aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave",
            "aiter.ops.flydsl.batched_gemm_a8w8",
            "aiter.ops.opus",
        ):
            try:
                importlib.import_module(module)
            except ImportError as error:
                self.skipTest(f"{module} is not importable: {error}")
        from aiter.ops.flydsl import (
            gemm_a8w8_mxfp8_4wave,
            gemm_a8w8_mxfp8_kwave,
            mxscale_preshuffle_kernels,
        )

        self.kernels = mxscale_preshuffle_kernels
        self.four_wave = gemm_a8w8_mxfp8_4wave.make_mxfp8_4wave_kernel_name(True)
        self.k_wave = gemm_a8w8_mxfp8_kwave.make_mxfp8_kwave_kernel_name(16, 16, 4, 3)
        self.launched = []
        self.recorded = []
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(
            self.kernels,
            "flydsl_mxscale_preshuffle_gemm",
            lambda *a, **k: self.launched.append("mxpsh"),
        ).start()
        mock.patch.object(
            gemm_a8w8_mxfp8_4wave,
            "run_gemm_a8w8_mxfp8_4wave",
            lambda *a, **k: self.launched.append("4wave"),
        ).start()
        mock.patch.object(
            gemm_a8w8_mxfp8_kwave,
            "run_gemm_a8w8_mxfp8_kwave",
            lambda *a, **k: self.launched.append("kwave"),
        ).start()
        mock.patch.object(op, "get_gfx", lambda: "gfx950").start()
        mock.patch("aiter.jit.utils.chip_info.get_cu_num", lambda: 256).start()
        mock.patch.object(
            dispatch_verification,
            "record_selection",
            lambda family, **s: self.recorded.append((family, s)),
        ).start()

    def run_runner(self, family, n, kernel_name, k=512):
        m = 16
        xq, wq, x_scale, w_scale, out = operands(m, n, k, "1x32")
        with tune._recording_backends(family):
            self.kernels.run_gemm_a8w8_mxfp8_gfx950(
                xq, wq, x_scale, w_scale, out, kernel_name, "1x32"
            )
        return self.recorded

    def test_a_4wave_name_that_does_not_fit_records_the_mxpsh_tile(self):
        mxpsh = self.kernels.pick_mxfp8_kernel_name_gfx950(16, 128, 512, "1x32")
        self.assertTrue(mxpsh.startswith("flydsl_mxpsh_"), mxpsh)
        for family, selection in (
            (
                tune.MXSCALE_FAMILY,
                {"libtype": "flydsl", "kernelName": mxpsh, "kernelId": "mxfp8"},
            ),
            (tune.MXFP8_FAMILY, {"libtype": "flydsl", "kernelName": mxpsh}),
        ):
            with self.subTest(family=family):
                self.launched.clear()
                self.recorded.clear()
                recorded = self.run_runner(family, 128, self.four_wave)
                self.assertEqual(recorded, [(family, selection)])
                self.assertEqual(self.launched, ["mxpsh"])

    def test_a_4wave_name_that_fits_records_the_4wave_kernel(self):
        recorded = self.run_runner(tune.MXSCALE_FAMILY, 256, self.four_wave)
        self.assertEqual(
            recorded,
            [
                (
                    tune.MXSCALE_FAMILY,
                    {
                        "libtype": "flydsl",
                        "kernelName": self.four_wave,
                        "kernelId": "mxfp8",
                    },
                )
            ],
        )
        self.assertEqual(self.launched, ["4wave"])

    def test_a_kwave_name_that_fits_records_the_kwave_kernel(self):
        for family, selection in (
            (
                tune.MXSCALE_FAMILY,
                {"libtype": "flydsl", "kernelName": self.k_wave, "kernelId": "mxfp8"},
            ),
            (tune.MXFP8_FAMILY, {"libtype": "flydsl", "kernelName": self.k_wave}),
        ):
            with self.subTest(family=family):
                self.launched.clear()
                self.recorded.clear()
                recorded = self.run_runner(family, 512, self.k_wave, k=5120)
                self.assertEqual(recorded, [(family, selection)])
                self.assertEqual(self.launched, ["kwave"])

    def test_a_kwave_name_that_does_not_fit_records_the_mxpsh_tile(self):
        recorded = self.run_runner(tune.MXFP8_FAMILY, 512, self.k_wave, k=512)
        self.assertEqual(self.launched, ["mxpsh"])
        self.assertTrue(recorded[0][1]["kernelName"].startswith("flydsl_mxpsh_"))

    def test_the_row_that_the_runner_replaces_is_a_wrong_selection(self):
        row = {
            "libtype": "flydsl",
            "kernelName": self.four_wave,
            "kernelId": "mxfp8",
            "gfx": "gfx950",
        }
        expected = make_tuner(True).expected_selection(row)
        observed = [self.run_runner(tune.MXSCALE_FAMILY, 128, self.four_wave)[0][1]]
        status, _ = dispatch_verification._check_expected_selection(expected, observed)
        self.assertEqual(status, "wrong_selection")

    def test_the_observer_is_removed_after_the_probe(self):
        self.run_runner(tune.MXSCALE_FAMILY, 128, self.four_wave)
        self.assertIsNone(self.kernels.launch_observer)


class TestSelectionProbe(unittest.TestCase):
    ROW: ClassVar[dict] = {"M": 16, "N": 512, "K": 7168}

    def probe(self, family, block, err=0.01, gfx="gfx950", row=None):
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
        ops = {name: mock.Mock() for name in (tune.MXFP8_FAMILY, tune.MXSCALE_FAMILY)}
        with (
            mock.patch.object(tune, "generate_data", return_value=data) as generate,
            mock.patch.object(tune, "run_torch", return_value=data["out"]),
            mock.patch.object(op, tune.MXFP8_FAMILY, ops[tune.MXFP8_FAMILY]),
            mock.patch.object(op, tune.MXSCALE_FAMILY, ops[tune.MXSCALE_FAMILY]),
            mock.patch("aiter.test_common.run_perftest", perftest),
            mock.patch("aiter.test_common.checkAllclose", return_value=err),
            mock.patch("aiter.jit.utils.chip_info.get_gfx_runtime", return_value=gfx),
            mock.patch("aiter.jit.utils.chip_info.get_cu_num", return_value=256),
        ):
            result = tune.selection_probe(
                {**self.ROW, "w_scale_block": block, **(row or {})}, 1, 2, family
            )
        return result, perftest, generate, ops

    def test_the_family_picks_the_public_op(self):
        for family, block in (
            (tune.MXFP8_FAMILY, "1x32"),
            (tune.MXSCALE_FAMILY, "128x128"),
        ):
            result, perftest, generate, ops = self.probe(family, block)
            self.assertIs(perftest.call_args.args[0], ops[family])
            self.assertEqual(generate.call_args.args[-1], block)
            self.assertEqual(result, {"latency_us": 12.5, "err_ratio": 0.01})

    def test_the_probe_returns_the_error_and_leaves_the_limit_to_the_parent(self):
        result = self.probe(tune.MXFP8_FAMILY, "1x32", err=0.9)[0]
        self.assertEqual(result["err_ratio"], 0.9)

    def test_the_op_runs_once_wrapped_and_the_wrappers_are_removed(self):
        before = op._get_mxfp8_bpreshuffle_config
        ops = self.probe(tune.MXFP8_FAMILY, "1x32")[3]
        ops[tune.MXFP8_FAMILY].assert_called_once()
        self.assertIs(op._get_mxfp8_bpreshuffle_config, before)

    def test_a_large_shape_runs_on_one_copy(self):
        perftest = self.probe(tune.MXFP8_FAMILY, "1x32")[1]
        self.assertEqual(perftest.call_args.kwargs["num_rotate_args"], 0)
        small = [torch.empty(1, dtype=dtypes.fp8)]
        large = [torch.empty((), dtype=dtypes.fp8).expand(tune.LARGE_SHAPE_BYTES + 1)]
        self.assertEqual(tune.probe_rotate_args(small), 0)
        self.assertEqual(tune.probe_rotate_args(large), 1)

    def test_a_coarse_block_needs_the_mxscale_table(self):
        with self.assertRaisesRegex(ValueError, "--mxscale_table"):
            self.probe(tune.MXFP8_FAMILY, "128x128")

    def test_an_unknown_family_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no MX GEMM probe"):
            self.probe("gemm_a16w16", "1x32")


if __name__ == "__main__":
    unittest.main()
