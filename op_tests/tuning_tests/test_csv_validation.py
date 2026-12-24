# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Level 0: Static validation of tuned/untuned CSV files (no GPU, fast).

Catches: duplicates, invalid times, high errRatio, git merge conflicts,
missing untuned files.
"""

import csv
import importlib.util
import math
import os
import re
import unittest
from typing import Any, ClassVar

import pandas as pd

AITER_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
CONFIGS_DIR = os.path.join(AITER_ROOT, "aiter", "configs")


class TestCSVValidation(unittest.TestCase):
    TUNED_CSVS: ClassVar[dict[str, Any]] = {
        "a8w8": "a8w8_tuned_gemm.csv",
        "a8w8_bpreshuffle": "a8w8_bpreshuffle_tuned_gemm.csv",
        "a8w8_blockscale": "a8w8_blockscale_tuned_gemm.csv",
        "a8w8_blockscale_bpreshuffle": "a8w8_blockscale_bpreshuffle_tuned_gemm.csv",
        "a8w8_blockscale_mxscale_bpreshuffle": (
            "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv"
        ),
        "a4w4_blockscale": "a4w4_blockscale_tuned_gemm.csv",
        "a6w6_blockscale": "a6w6_blockscale_tuned_gemm.csv",
        "a6w4_asm": "a6w4_asm_tuned_gemm.csv",
        "a4w6_asm": "a4w6_asm_tuned_gemm.csv",
        "a8w8_batched": "a8w8_tuned_batched_gemm.csv",
        "bf16": "bf16_tuned_gemm.csv",
        "bf16_batched": "bf16_tuned_batched_gemm.csv",
        "fmoe": "tuned_fmoe.csv",
    }

    def _load_csv(self, name):
        path = os.path.join(CONFIGS_DIR, self.TUNED_CSVS[name])
        if not os.path.exists(path):
            self.skipTest(f"{self.TUNED_CSVS[name]} not found")
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        return df

    def _get_key_cols(self, df):
        candidates = [
            "gfx",
            "cu_num",
            "M",
            "N",
            "K",
            "B",
            "token",
            "model_dim",
            "inter_dim",
            "expert",
            "topk",
        ]
        return [c for c in candidates if c in df.columns]

    def _check_no_duplicates(self, name, extra_keys=None):
        df = self._load_csv(name)
        keys = self._get_key_cols(df)
        if extra_keys:
            keys.extend([k for k in extra_keys if k in df.columns])
        dupes = df[df.duplicated(subset=keys, keep=False)]
        self.assertEqual(
            len(dupes),
            0,
            f"{name}: {len(dupes)} duplicate rows (first 10):\n{dupes.head(10)}",
        )

    def _check_gemm_bandwidth_gbps(self, name, bpes):
        df = self._load_csv(name)
        lhs_bpe, rhs_bpe, out_bpe = bpes
        expected = (
            (
                df["M"] * df["K"] * lhs_bpe
                + df["N"] * df["K"] * rhs_bpe
                + df["M"] * df["N"] * out_bpe
            )
            / (df["us"] * 1e-6)
            / 1e9
        )
        error = (df["bw"] - expected.round(2)).abs()
        self.assertFalse(
            error.isna().any(),
            f"{name}: bw validation contains missing values",
        )
        self.assertLessEqual(
            float(error.max()),
            0.02,
            f"{name}: bw must be stored in GB/s; largest error:\n"
            f"{df.loc[error.idxmax()]}",
        )

    def test_a8w8_no_duplicates(self):
        self._check_no_duplicates("a8w8", extra_keys=["q_dtype_w"])

    def test_a8w8_blockscale_no_duplicates(self):
        self._check_no_duplicates("a8w8_blockscale")

    def test_a8w8_bpreshuffle_no_duplicates(self):
        self._check_no_duplicates(
            "a8w8_bpreshuffle", extra_keys=["q_dtype_w", "libtype"]
        )

    def test_a8w8_blockscale_bpreshuffle_no_duplicates(self):
        self._check_no_duplicates("a8w8_blockscale_bpreshuffle", extra_keys=["libtype"])

    def test_a8w8_blockscale_mxscale_bpreshuffle_no_duplicates(self):
        # One row per shape and block: kernelId names the backend (bmm or mxfp8
        # on gfx950), not a second contract.
        self._check_no_duplicates(
            "a8w8_blockscale_mxscale_bpreshuffle", extra_keys=["w_scale_block"]
        )

    def test_a4w4_blockscale_no_duplicates(self):
        self._check_no_duplicates("a4w4_blockscale")

    def test_a6w6_blockscale_no_duplicates(self):
        self._check_no_duplicates("a6w6_blockscale")

    def test_a6w4_asm_no_duplicates(self):
        self._check_no_duplicates("a6w4_asm")

    def test_a4w6_asm_no_duplicates(self):
        self._check_no_duplicates("a4w6_asm")

    def test_mxfp_gemm_bandwidth_is_gbps(self):
        self._check_gemm_bandwidth_gbps("a6w6_blockscale", (0.75, 0.75, 2.0))
        self._check_gemm_bandwidth_gbps("a6w4_asm", (0.75, 0.5, 2.0))
        self._check_gemm_bandwidth_gbps("a4w6_asm", (0.5, 0.75, 2.0))

    def test_a8w8_batched_no_duplicates(self):
        self._check_no_duplicates("a8w8_batched")

    def test_bf16_no_duplicates(self):
        self._check_no_duplicates(
            "bf16",
            extra_keys=[
                "bias",
                "dtype",
                "outdtype",
                "scaleAB",
                "bpreshuffle",
                "libtype",
            ],
        )

    def test_bf16_small_m_rows_keep_padded_m_rows(self):
        """A small-M (smw / smbm) row serves only its exact M, while the lookup pads
        a smaller M up to the next power of two (3 -> 4). So a shape that a model's
        untuned list runs at such a smaller M needs a row of its own next to the
        small-M row, else it silently drops to the default path."""
        small_m = re.compile(r"_psm(?:w|bm)_gfx")
        tuned, untuned = {}, set()
        for path in self._iter_all_config_csvs():
            name = os.path.basename(path)
            if not name.endswith("bf16_tuned_gemm.csv") and not name.endswith(
                "bf16_untuned_gemm.csv"
            ):
                continue
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    # scaleAB and bpreshuffle are part of the tuned-config key: a scaled or
                    # preshuffled M=3 row must not stand in for a plain one
                    shape = (
                        int(row["M"]),
                        int(row["N"]),
                        int(row["K"]),
                        row["bias"],
                        row["dtype"],
                        row["outdtype"],
                        row["scaleAB"],
                        row["bpreshuffle"],
                    )
                    if "untuned" in name:
                        untuned.add(shape)
                    else:
                        key = (row["gfx"], row["cu_num"], *shape)
                        tuned[key] = (os.path.relpath(path, AITER_ROOT), row)
        missing = []
        for key, (rel, row) in tuned.items():
            m = key[2]
            if not small_m.search(row.get("kernelName", "")):
                continue
            for smaller in range(1, m):
                padded = 1 << (smaller - 1).bit_length()
                below = (*key[:2], smaller, *key[3:])
                if padded == m and below[2:] in untuned and below not in tuned:
                    missing.append(f"{rel}: {below} pads to the small-M row of M={m}")
        self.assertFalse(
            missing,
            "small-M rows that leave a smaller M without a row:\n" + "\n".join(missing),
        )

    def test_bf16_batched_no_duplicates(self):
        self._check_no_duplicates("bf16_batched")

    def test_fmoe_no_duplicates(self):
        self._check_no_duplicates(
            "fmoe",
            extra_keys=[
                "act_type",
                "dtype",
                "q_dtype_a",
                "q_dtype_w",
                "q_type",
                "use_g1u1",
                "doweight_stage1",
                "_tag",
            ],
        )

    def test_flydsl_stage2_sort_block_matches_fmoe_config(self):
        """Stage2 must consume the same sorting layout emitted by stage1."""
        tile_pattern = re.compile(r"_t([0-9]+)x[0-9]+x[0-9]+")
        sort_block_pattern = re.compile(r"_sbm([0-9]+)(?:_|$)")
        mismatches = []

        for root, _, files in os.walk(CONFIGS_DIR):
            for filename in files:
                if "tuned_fmoe" not in filename or not filename.endswith(".csv"):
                    continue
                path = os.path.join(root, filename)
                df = pd.read_csv(path)
                if "block_m" not in df.columns or "kernelName2" not in df.columns:
                    continue
                for index, row in df.iterrows():
                    kernel_name = str(row["kernelName2"])
                    if not kernel_name.startswith("flydsl_moe2_"):
                        continue
                    tile_match = tile_pattern.search(kernel_name)
                    if tile_match is None:
                        continue
                    sort_block_match = sort_block_pattern.search(kernel_name)
                    sort_block_m = int(
                        sort_block_match.group(1)
                        if sort_block_match is not None
                        else tile_match.group(1)
                    )
                    block_m = int(row["block_m"])
                    if sort_block_m != block_m:
                        relative_path = os.path.relpath(path, AITER_ROOT)
                        mismatches.append(
                            f"{relative_path}:{index + 2}: block_m={block_m}, "
                            f"sort_block_m={sort_block_m}, kernelName2={kernel_name}"
                        )

        self.assertFalse(
            mismatches,
            "FlyDSL stage2 sorting layout mismatches:\n" + "\n".join(mismatches),
        )

    def test_flydsl_stage2_fp8_route_out_rows(self):
        """A stage 2 name that selects FP8 route output (a v1 ``_fp8`` suffix, or
        ``fp8`` in a v2 name's output field) must parse and be a reduce kernel.
        A v2 name must also sit on a row with doweight_stage1=0: the v2 reduction
        applies the route weights, which doweight_stage1 rows leave out of stage 2."""
        spec = importlib.util.spec_from_file_location(
            "mxfp4_kname",
            os.path.join(AITER_ROOT, "aiter", "ops", "flydsl", "mxfp4_kname.py"),
        )
        kname = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kname)
        v1_fp8 = re.compile(r"_fp8(?:_sbm[0-9]+)?$")
        problems = []
        for path in self._iter_all_config_csvs(tuned_only=True):
            base = os.path.basename(path)
            if not re.search(r"tuned.*_f(h)?moe", base):
                continue
            fhmoe = "fhmoe" in base
            df = pd.read_csv(path)
            if not {"kernelName2", "doweight_stage1"} <= set(df.columns):
                continue
            rel = os.path.relpath(path, AITER_ROOT)
            for index, row in df.iterrows():
                name = str(row["kernelName2"])
                if name.startswith("flydsl_moe2_layout_"):
                    try:
                        cfg = kname.parse_flydsl_v2_gemm2_kernel(name)
                    except ValueError:
                        cfg = None
                    if cfg is None:
                        problems.append(f"{rel}:{index + 2}: {name} does not parse")
                        continue
                    fp8, reduce = cfg["out_dtype"] == "fp8", cfg["epilog"] == "reduce"
                    v2 = True
                elif name.startswith("flydsl_moe2_") and v1_fp8.search(name):
                    # The tuner appends _fp8 to the whole base name, so the base may
                    # carry _bnt / _xcd / _persist after _reduce.
                    fp8, reduce, v2 = True, "_reduce" in v1_fp8.sub("", name), False
                else:
                    continue
                if not fp8:
                    continue
                if fhmoe:
                    problems.append(f"{rel}:{index + 2}: {name} in an FHMoE table")
                if not reduce:
                    problems.append(f"{rel}:{index + 2}: {name} is not a reduce kernel")
                if v2 and str(row["doweight_stage1"]).strip() in ("1", "True", "true"):
                    problems.append(f"{rel}:{index + 2}: {name} with doweight_stage1")
        self.assertFalse(
            problems, "FP8 route-output stage 2 rows:\n" + "\n".join(problems)
        )

    def _iter_all_config_csvs(self, *, tuned_only: bool = False):
        for root, _, files in os.walk(CONFIGS_DIR):
            for filename in sorted(files):
                if not filename.endswith(".csv"):
                    continue
                if tuned_only and "untuned" in filename:
                    continue
                yield os.path.join(root, filename)

    def test_no_git_conflict_markers(self):
        """Scan every CSV under aiter/configs/ (including model_configs/)."""
        for path in self._iter_all_config_csvs():
            rel = os.path.relpath(path, AITER_ROOT)
            with self.subTest(csv=rel), open(
                path, encoding="utf-8", errors="replace"
            ) as f:
                content = f.read()
                for marker in ["<<<<<<<", "=======", ">>>>>>>"]:
                    self.assertNotIn(
                        marker, content, f"{rel}: git conflict marker '{marker}' found"
                    )

    def test_no_invalid_times(self):
        for name in self.TUNED_CSVS:
            with self.subTest(csv=name):
                df = self._load_csv(name)
                if "us" not in df.columns:
                    continue
                us = pd.to_numeric(df["us"], errors="coerce")
                bad = df[us <= 0]
                self.assertEqual(
                    len(bad), 0, f"{name}: {len(bad)} rows with us <= 0:\n{bad.head(5)}"
                )

    def test_error_ratios_within_bounds(self):
        """Ensure errRatio <= 0.2 across all tuned CSVs including model_configs/."""
        for path in self._iter_all_config_csvs(tuned_only=True):
            rel = os.path.relpath(path, AITER_ROOT)
            with self.subTest(csv=rel), open(path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    continue
                err_col = next(
                    (c for c in reader.fieldnames if c.strip() == "errRatio"), None
                )
                if err_col is None:
                    continue
                high = []
                for lineno, row in enumerate(reader, start=2):
                    raw = (row.get(err_col) or "").strip()
                    if not raw:
                        continue
                    try:
                        val = (
                            float(raw[:-1]) / 100.0 if raw.endswith("%") else float(raw)
                        )
                    except ValueError:
                        continue
                    if val > 0.2:
                        high.append((lineno, raw))
                self.assertEqual(
                    high,
                    [],
                    f"{rel}: {len(high)} rows with errRatio > 0.2 (first 5): "
                    f"{high[:5]}",
                )

    def test_untuned_csvs_exist(self):
        untuned_files = [
            "a8w8_untuned_gemm.csv",
            "a8w8_bpreshuffle_untuned_gemm.csv",
            "a8w8_blockscale_untuned_gemm.csv",
            "a6w6_blockscale_untuned_gemm.csv",
            "a6w4_asm_untuned_gemm.csv",
            "a4w6_asm_untuned_gemm.csv",
            "a8w8_untuned_batched_gemm.csv",
            "bf16_untuned_batched_gemm.csv",
            "untuned_fmoe.csv",
        ]
        for f in untuned_files:
            with self.subTest(file=f):
                path = os.path.join(CONFIGS_DIR, f)
                self.assertTrue(os.path.exists(path), f"Missing: {f}")

    def test_all_csvs_parseable_with_consistent_columns(self):
        """Every config CSV must have a unique header and consistent column counts."""
        for path in self._iter_all_config_csvs():
            rel = os.path.relpath(path, AITER_ROOT)
            with self.subTest(csv=rel), open(path, encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                self.assertIsNotNone(header, f"{rel}: empty CSV file")
                stripped = [c.strip() for c in header]
                self.assertEqual(
                    len(stripped),
                    len(set(stripped)),
                    f"{rel}: duplicate header columns: {stripped}",
                )
                expected_cols = len(stripped)
                for lineno, row in enumerate(reader, start=2):
                    if not row or all(not c.strip() for c in row):
                        continue
                    self.assertEqual(
                        len(row),
                        expected_cols,
                        f"{rel}:{lineno}: expected {expected_cols} columns, "
                        f"got {len(row)}",
                    )

    def test_all_tuned_csvs_no_nonfinite_us(self):
        """Catch NaN / inf / -inf latency rows in both top-level and model_configs/."""
        for path in self._iter_all_config_csvs(tuned_only=True):
            rel = os.path.relpath(path, AITER_ROOT)
            with self.subTest(csv=rel), open(path, encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    continue
                us_col = next((c for c in reader.fieldnames if c.strip() == "us"), None)
                if us_col is None:
                    continue
                bad_rows = []
                for lineno, row in enumerate(reader, start=2):
                    raw = (row.get(us_col) or "").strip()
                    if not raw:
                        continue
                    try:
                        val = float(raw)
                    except ValueError:
                        bad_rows.append((lineno, raw))
                        continue
                    if math.isnan(val) or math.isinf(val):
                        bad_rows.append((lineno, raw))
                self.assertEqual(
                    bad_rows,
                    [],
                    f"{rel}: non-finite or unparseable us values (first 5): "
                    f"{bad_rows[:5]}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
