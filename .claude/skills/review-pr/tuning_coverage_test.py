"""Run tuning_coverage.py against throwaway Git repos."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("tuning_coverage.py")
IN, OUT = "M,N,K,bias\n", "gfx,cu_num,M,N,K,bias,kernelName,us\n"
TUNED, UNTUNED = "cfg/bf16_tuned_gemm.csv", "cfg/bf16_untuned_gemm.csv"


class TuningCoverageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "t@example.invalid")
        self.git("config", "user.name", "T")

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self, files):
        for name, text in files.items():
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / name).write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-qm", "c")
        return self.git("rev-parse", "HEAD")

    def scan(self, inputs, tuned, extra=None):
        base = self.commit(
            {
                UNTUNED: IN + "1,2,3,False\n9,9,9,False\n",
                TUNED: OUT + "gfx950,256,1,2,3,False,k,4\ngfx950,256,9,9,9,False,k,4\n",
            }
        )
        head = self.commit({UNTUNED: IN + inputs, TUNED: OUT + tuned, **(extra or {})})
        r = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.repo), base, head],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def test_four_directions(self):
        out = self.scan(
            "1,2,3,False\n4,4,4,False\n",  # 9 removed, 4 added
            "gfx950,256,9,9,9,False,k,4\ngfx950,256,7,8,9,False,k,4\n",
        )  # 1 removed
        self.assertIn(
            f"TUNED_NOT_IN_UNTUNED {TUNED} <-> {UNTUNED} [key: M, N, K, bias]: 1", out
        )
        self.assertIn(
            f'{TUNED}:3: {{"M": "7", "N": "8", "K": "9", "bias": "False"}}', out
        )
        self.assertIn(f"{TUNED}@base:2:", out)
        self.assertIn("UNTUNED_NOT_IN_TUNED", out)  # 4,4,4
        self.assertIn("TUNED_REMOVED_UNTUNED_KEPT", out)  # 1,2,3
        self.assertIn("UNTUNED_REMOVED_TUNED_KEPT", out)  # 9,9,9

    def test_matched_retuned_and_respelled_rows_are_quiet(self):
        out = self.scan(
            "1,2,3,False\n9,9,9,False\n4,5,6,False\n",
            "gfx950,256,1,2,3,False,k2,2\ngfx942,304,9,9,9,FALSE,k,3\n"
            "gfx950,256,9,9,9,False,k,4\ngfx950,256,4,5,6.0,false,k,2\n",
        )
        self.assertIn("No tuned/untuned row mismatches", out)

    def test_moe_quant_type_spellings_match(self):
        moe_in, moe_out = "token,q_type\n", "cu_num,token,q_type,us\n"
        base = self.commit(
            {"m/x_untuned_fmoe.csv": moe_in, "m/x_tuned_fmoe.csv": moe_out}
        )
        head = self.commit(
            {
                "m/x_untuned_fmoe.csv": moe_in + "16,QuantType.per_128x128\n",
                "m/x_tuned_fmoe.csv": moe_out + "256,16,QuantType.per_1x128,3\n",
            }
        )
        r = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.repo), base, head],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertIn("No tuned/untuned row mismatches", r.stdout)

    def test_unpaired_and_ambiguous_names(self):
        out = self.scan(
            "1,2,3,False\n9,9,9,False\n",
            "gfx950,256,1,2,3,False,k,4\ngfx950,256,9,9,9,False,k,4\n",
            {
                "cfg/fp8_tuned_moe.csv": OUT,
                "cfg/bf16_untuned_moe.csv": IN,
                "cfg/moe_bf16_untuned.csv": IN,
                "cfg/bf16_tuned_moe.csv": OUT,
            },
        )
        self.assertIn("UNPAIRED cfg/fp8_tuned_moe.csv: no untuned CSV", out)
        self.assertIn("UNPAIRED cfg/bf16_tuned_moe.csv: several untuned CSVs", out)

    def test_new_tuned_without_untuned(self):
        existing = "cfg/old_unpaired_tuned_gemm.csv"
        added = "cfg/new_unpaired_tuned_gemm.csv"
        base = self.commit({existing: OUT + "gfx950,256,1,2,3,False,k,4\n"})
        head = self.commit(
            {
                existing: OUT
                + "gfx950,256,1,2,3,False,k,4\ngfx950,256,4,5,6,False,k,3\n",
                added: OUT + "gfx950,256,7,8,9,False,k,2\n",
            }
        )
        r = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.repo), base, head],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"NEW_TUNED_WITHOUT_UNTUNED {added}: no untuned CSV", r.stdout)
        self.assertIn(f"UNPAIRED {existing}: no untuned CSV", r.stdout)


if __name__ == "__main__":
    unittest.main()
