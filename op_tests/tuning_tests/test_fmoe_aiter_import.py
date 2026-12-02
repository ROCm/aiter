# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""fmoe tuner modules import aiter at module level, and the entry points start.

aiter is also a Python builtin (3.10+). A module that only does
`from aiter import X` and then calls `aiter.get_hip_quant(...)` imports fine
and passes ruff (F821 sees the builtin), but raises AttributeError when the
line runs. In the tuner that error only marks the candidate as failed. That
check reads the source: nothing is imported or run.

--help on gemm_moe_tune.py and on python -m aiter.tuning.moe imports the whole
tuner and exits before any GPU work. CPU only, but it needs torch.
"""

import ast
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
TUNER_DIRS = [
    REPO_ROOT / "aiter" / "tuning",
    REPO_ROOT / "csrc" / "ck_gemm_moe_2stages_codegen",
]


def aiter_uses_without_module_import(source):
    """Return the lines reading aiter.<name> if the module body has no `import aiter`."""
    tree = ast.parse(source)
    if any(
        isinstance(stmt, ast.Import)
        and any(alias.name == "aiter" and alias.asname is None for alias in stmt.names)
        for stmt in tree.body
    ):
        return []
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "aiter"
    )


class TestFmoeAiterImport(unittest.TestCase):
    def test_check_finds_aiter_without_module_import(self):
        source = (
            "from aiter import QuantType\n"
            "\n"
            "def run(q_type=QuantType.per_1x128):\n"
            "    return aiter.get_hip_quant(q_type)\n"
        )
        self.assertEqual(aiter_uses_without_module_import(source), [4])
        self.assertEqual(
            aiter_uses_without_module_import("import aiter\n" + source), []
        )
        local_import = "def other():\n    import aiter\n\n\n" + source
        self.assertEqual(aiter_uses_without_module_import(local_import), [8])

    def test_tuner_modules_import_aiter(self):
        files = sorted(p for d in TUNER_DIRS for p in d.rglob("*.py"))
        self.assertTrue(files)
        found = [
            f"{path.relative_to(REPO_ROOT)}:{line}"
            for path in files
            for line in aiter_uses_without_module_import(path.read_text())
        ]
        self.assertEqual(found, [])


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestFmoeEntryPoints(unittest.TestCase):
    def test_both_entry_points_start(self):
        # By path, Python puts the script's folder first on sys.path, not the
        # cwd: without REPO_ROOT on PYTHONPATH an installed aiter would run.
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(REPO_ROOT), env.get("PYTHONPATH")) if p
        )
        for args in (
            ["csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py", "--help"],
            ["-m", "aiter.tuning.moe", "--help"],
        ):
            with self.subTest(args=args):
                proc = subprocess.run(
                    [sys.executable, *args],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
                self.assertIn("--swiglu_limit", proc.stdout)

    def test_shim_exports_the_tuner_objects(self):
        from aiter.tuning.moe.fused_moe import FmoeTuner, main
        from aiter.tuning.moe.grouped import GroupedFmoeTuner
        from aiter.tuning.moe.mxfp4 import Mxfp4FlydslTuner
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        expected = {
            "FmoeTuner": FmoeTuner,
            "GroupedFmoeTuner": GroupedFmoeTuner,
            "Mxfp4FlydslTuner": Mxfp4FlydslTuner,
            "main": main,
        }
        self.assertEqual(sorted(gemm_moe_tune.__all__), sorted(expected))
        for name, obj in expected.items():
            self.assertIs(getattr(gemm_moe_tune, name), obj, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
