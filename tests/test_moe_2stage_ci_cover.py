# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only regressions for the test_moe_2stage standard-profile kernel cover.

The standard CI profile validates each tuned-CSV kernel launch once
(_iter_kernel_cover_cases in op_tests/test_moe_2stage.py). The key that decides
which rows are dropped lives in _csv_case_kernels; dropping a field from it
silently widens what PR CI skips. These tests pin that key.

Run with ``python tests/test_moe_2stage_ci_cover.py`` or pytest. No torch,
aiter, FlyDSL or GPU is imported: the functions are AST-extracted from the
op_test and run against a stub logger.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "op_tests/test_moe_2stage.py"
NAMES = {"_csv_case_kernels", "_csv_validated_kernels", "_iter_kernel_cover_cases"}


def _load():
    source = SCRIPT.read_text()
    tree = ast.parse(source)
    nodes = []
    for node in tree.body:
        is_function = isinstance(node, ast.FunctionDef) and node.name in NAMES
        is_global = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in NAMES for t in node.targets
        )
        if is_function or is_global:
            nodes.append(node)
    module = ast.Module(body=nodes, type_ignores=[])
    logger = SimpleNamespace(info=lambda *args: None)
    namespace = {"aiter": SimpleNamespace(logger=logger)}
    exec(compile(module, str(SCRIPT), "exec"), namespace)  # noqa: S102
    missing = NAMES - namespace.keys()
    assert not missing, f"not found in {SCRIPT}: {sorted(missing)}"
    return source, namespace


BASE = {
    "dtype": "torch.bfloat16",
    "qType": "QuantType.per_1x32",
    "AQDType": "torch.float4_e2m1fn_x2",
    "WQDType": "torch.float4_e2m1fn_x2",
    "hidden_pad": 0,
    "intermediate_pad": 0,
    "actType": "ActivationType.Silu",
    "disable_stage1_bias": True,
    "disable_stage2_bias": True,
    "model_dim": 7168,
    "inter_dim": 512,
    "token": 1,
    "E": 256,
    "topk": 8,
}
EXTRAS = {"kernelName1": "s1_kernel", "kernelName2": "s2_kernel"}


def _case(extras=None, **overrides):
    kwargs = dict(BASE, **overrides)
    return kwargs, dict(EXTRAS, **(extras or {}))


class KernelCoverTest(unittest.TestCase):
    def setUp(self):
        self.source, ns = _load()
        self.ns = ns
        ns["_csv_validated_kernels"].clear()

    def _run(self, cases, succeed=lambda kwargs, extras: True):
        """Drive the filter like the case loop: record kernels after a result."""
        kept = []
        for kwargs, extras in self.ns["_iter_kernel_cover_cases"](iter(cases)):
            kept.append((kwargs, extras))
            if succeed(kwargs, extras):
                self.ns["_csv_validated_kernels"].update(
                    self.ns["_csv_case_kernels"](kwargs, extras)
                )
        return kept

    def test_repeat_row_dropped(self):
        # Token, non-rerouted shape, E and topk are not part of the key.
        kept = self._run(
            [
                _case(),
                _case(token=64),
                _case(model_dim=4096, inter_dim=1024),
                _case(E=128, topk=4),
            ]
        )
        self.assertEqual(len(kept), 1)

    def test_key_fields_kept(self):
        variants = {
            "new stage-2 name": _case({"kernelName2": "other_s2"}),
            "new stage-1 name": _case({"kernelName1": "other_s1"}),
            "dtype": _case(dtype="torch.float16"),
            "qType": _case(qType="QuantType.per_Token"),
            "AQDType": _case(AQDType="torch.float8_e4m3fn"),
            "WQDType": _case(WQDType="torch.float8_e4m3fn"),
            "hidden_pad": _case(hidden_pad=128),
            "intermediate_pad": _case(intermediate_pad=64),
            "actType": _case(actType="ActivationType.Swiglu"),
            "stage-1 bias": _case(disable_stage1_bias=False),
            "stage-2 bias": _case(disable_stage2_bias=False),
        }
        for label, case in variants.items():
            with self.subTest(label):
                self.ns["_csv_validated_kernels"].clear()
                kept = self._run([_case(), case])
                self.assertEqual(len(kept), 2, f"{label} change was dropped")

    def test_rerouted_shape_kept(self):
        # inter_dim % 256 != 0 can be rerouted to another FlyDSL kernel.
        kept = self._run(
            [
                _case(inter_dim=320),
                _case(inter_dim=320, token=64),
                _case(inter_dim=192),
                _case(model_dim=4096, inter_dim=320),
            ]
        )
        self.assertEqual([k["inter_dim"] for k, _ in kept], [320, 192, 320])

    def test_runtime_skip_rekept(self):
        # A case skipped at run time records nothing; the next row re-runs it.
        first = [True]

        def succeed(kwargs, extras):
            ok = not first[0]
            first[0] = False
            return ok

        kept = self._run([_case(), _case(token=64), _case(token=128)], succeed)
        self.assertEqual([k["token"] for k, _ in kept], [1, 64])

    def test_no_kernel_names_never_dropped(self):
        empty = {"kernelName1": "", "kernelName2": ""}
        kept = self._run([_case(empty), _case(empty)])
        self.assertEqual(len(kept), 2)

    def test_case_loop_records_after_result(self):
        self.assertIn(
            "_csv_validated_kernels.update(_csv_case_kernels(kwargs, extras))",
            self.source,
        )


if __name__ == "__main__":
    unittest.main()
