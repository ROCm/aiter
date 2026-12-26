# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Level 1: the ``full_n_tile`` column of the gfx950 f4gemm table and its codegen (no GPU).

``asm_gemm_a4w4.cu`` ``get_heuristic_kernel`` must not pick a kernel that gives wrong
results for a partial last N tile. ``hsa/gfx950/f4gemm/f4gemm_bf16_per1x32Fp4.csv`` marks
those kernels with ``full_n_tile = 1``; ``hsa/codegen.py`` turns the column into the
``f4gemmConfig::full_n_tile`` field the heuristic reads, and gives the field the value 0
when a table has no such column, so the C++ always compiles.

Run:
    python3 op_tests/tuning_tests/test_a4w4_asm_full_n_tile.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
HSA = REPO / "hsa"
F4GEMM_CSV = HSA / "gfx950" / "f4gemm" / "f4gemm_bf16_per1x32Fp4.csv"

# Measured on gfx950 (all 35 bpreshuffle kernels at N = 32..1536, K = 1024 and 5120,
# relative L2 error against torch): only these two give wrong results (0.3-0.9) unless
# N % tile_N == 0. The split-K 256x256 and 128x512 kernels and the persistent 256x256
# kernel stay at the bf16 split-K noise floor (about 4e-3).
FULL_N_TILE = {(192, 256), (224, 256)}

ADD_CFG_ROW = re.compile(r"ADD_CFG\(([^\n]*?), \"gfx950\"")
ADD_CFG_COLUMNS = re.compile(r"#define ADD_CFG\(([^)]*), arch,")


def config_rows(header):
    """[{column: value}] of the gfx950 rows in the generated header (the struct holds the
    union of the columns of every f4gemm table, so rows are read by column name)."""
    columns = [c.strip() for c in ADD_CFG_COLUMNS.search(header).group(1).split(",")]
    rows = []
    for row in ADD_CFG_ROW.findall(header):
        values = [v.strip().strip('"') for v in row.split(",")]
        rows.append(dict(zip(columns, values, strict=True)))
    return rows


def generate(hsa_dir, out_dir):
    """Run codegen.py of ``hsa_dir`` for f4gemm and return the generated header text."""
    os.makedirs(out_dir, exist_ok=True)
    env = {**os.environ, "AITER_GPU_ARCHS": "gfx950"}
    subprocess.run(
        [sys.executable, str(Path(hsa_dir) / "codegen.py"), "-m", "f4gemm"]
        + ["-o", str(out_dir)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    return (Path(out_dir) / "asm_f4gemm_configs.hpp").read_text()


class TestFullNTileColumn(unittest.TestCase):
    def test_flags_are_exactly_the_measured_kernels(self):
        df = pd.read_csv(F4GEMM_CSV, comment="#")
        flagged = {
            (int(r.tile_M), int(r.tile_N))
            for r in df.itertuples()
            if r.full_n_tile and r.bpreshuffle
        }
        self.assertEqual(flagged, FULL_N_TILE)
        self.assertEqual(set(df["full_n_tile"]), {0, 1})

    def test_flagged_kernels_are_not_split_k(self):
        # 192x256 and 224x256 are the non-split-K kernels of the table
        df = pd.read_csv(F4GEMM_CSV, comment="#")
        for r in df[df["full_n_tile"] == 1].itertuples():
            self.assertEqual((r.splitK, r.ps), (0, 0))


class TestCodegen(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_generated_flags_match_the_table(self):
        header = generate(HSA, self.tmp_path / "real")
        self.assertIn("int full_n_tile;", header)
        flagged = {
            (int(r["tile_M"]), int(r["tile_N"]))
            for r in config_rows(header)
            if int(r["full_n_tile"])
        }
        self.assertEqual(flagged, FULL_N_TILE)

    def test_field_exists_when_no_table_has_the_column(self):
        fake = self.tmp_path / "hsa"
        (fake / "gfx950" / "f4gemm").mkdir(parents=True)
        shutil.copy(HSA / "codegen.py", fake / "codegen.py")
        (fake / "gfx950" / "f4gemm" / "t.csv").write_text(
            "tile_M,tile_N,splitK,bpreshuffle,ps,knl_name,co_name\n"
            "32,128,0,1,0,_ZN5aiter1aE,a.co\n"
        )
        header = generate(fake, self.tmp_path / "fake_out")
        self.assertIn("int full_n_tile;", header)
        rows = config_rows(header)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["full_n_tile"], "0")


if __name__ == "__main__":
    unittest.main()
