# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only regression tests for wheel prebuild recipes and GEMM dispatch."""

import ast
import csv
import functools
import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(  # noqa: S102 - trusted checkout function, without setup.py side effects
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


class TestPrebuildSourceFlags(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.flags = {
            "*attention_64rows_h16.cu": [
                "-fno-gpu-flush-denormals-to-zero",
                "-mllvm",
                "--amdgpu-kernarg-preload-count=0",
            ],
            "*attention_64rows_*.cu": ["-ffast-math"],
        }
        config = {
            "module_attention": {
                "srcs": ["'attention_64rows_h16.cu'"],
                "flags_extra_hip_per_source": self.flags,
            },
            "module_plain": {"srcs": ["'plain.cu'"]},
        }
        (Path(directory.name) / "optCompilerConfig.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        self.get_args = load_function(
            REPO_ROOT / "aiter/jit/core.py",
            "get_args_of_build",
            {
                "json": json,
                "os": os,
                "this_dir": directory.name,
                "CK_3RDPARTY_DIR": directory.name,
                "is_experimental_enabled": lambda: False,
            },
        )
        self.build_module = mock.Mock()
        self.prebuild = load_function(
            REPO_ROOT / "setup.py",
            "build_one_module",
            {
                "core": SimpleNamespace(build_module=self.build_module),
                "PREBUILD_KERNELS": 1,
            },
        )

    def test_all_modules_preserve_source_flags(self):
        modules, _ = self.get_args("all")
        self.assertEqual(len(modules), 2)
        for module in modules:
            with self.subTest(module=module["md_name"]):
                direct = self.get_args(module["md_name"])
                self.assertEqual(
                    module["flags_extra_hip_per_source"],
                    direct["flags_extra_hip_per_source"],
                )
                # First matching glob wins, so order must also survive.
                self.assertEqual(
                    list(module["flags_extra_hip_per_source"]),
                    list(direct["flags_extra_hip_per_source"]),
                )
        self.assertEqual(modules[0]["flags_extra_hip_per_source"], self.flags)
        self.assertEqual(modules[1]["flags_extra_hip_per_source"], {})

    def test_prebuild_forwards_source_flags(self):
        module = self.get_args("module_attention")
        self.prebuild(module)
        self.assertEqual(
            self.build_module.call_args.kwargs["flags_extra_hip_per_source"],
            self.flags,
        )
        self.assertEqual(module["flags_extra_hip"], [])

    def test_prebuild_accepts_legacy_module_without_source_flags(self):
        module = self.get_args("module_plain")
        module.pop("flags_extra_hip_per_source")
        self.prebuild(module)
        self.assertEqual(
            self.build_module.call_args.kwargs["flags_extra_hip_per_source"], {}
        )


class TestGfx950GemmPrebuild(unittest.TestCase):
    def setUp(self):
        self.recipes = runpy.run_path(
            str(REPO_ROOT / "aiter/jit/utils/gemm_recipes.py")
        )
        self.plan = load_function(
            REPO_ROOT / "setup.py", "_gfx950_gemm_prebuild", self.recipes
        )
        self.config = SimpleNamespace(
            AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE="preshuffle.csv"
        )
        recipes = json.loads(
            (REPO_ROOT / "aiter/jit/optCompilerConfig.json").read_text(encoding="utf-8")
        )
        self.modules = [
            {
                "md_name": name,
                "srcs": [src.rstrip("'") for src in recipe.get("srcs", [])],
                "flags_extra_cc": recipe.get("flags_extra_cc", []),
                "blob_gen_cmd": recipe.get("blob_gen_cmd", ""),
            }
            for name, recipe in recipes.items()
        ]

    def test_other_targets_and_modes(self):
        for targets in ([], ["gfx942"], ["gfx1250"], ["gfx942", "gfx950"]):
            self.assertIs(
                self.plan(self.modules, targets, 1, self.config), self.modules
            )
        for mode in (0, 2, 3):
            self.assertIs(
                self.plan(self.modules, ["gfx950"], mode, self.config), self.modules
            )

    def test_gfx950_only(self):
        before = {m["md_name"]: m for m in self.modules}
        result = self.plan(self.modules, ["gfx950"], 1, self.config)
        after = {m["md_name"]: m for m in result}
        self.assertEqual(len(after), len(before) - 6)
        self.assertEqual(len(result), len(after))
        for name in (
            "module_gemm_a8w8_bpreshuffle",
            "module_gemm_a8w8_bpreshuffle_fused_quant",
            "module_batched_gemm_a8w8",
            "module_batched_gemm_bf16",
            "module_deepgemm",
            "module_gemm_a8w8_blockscale_bpreshuffle_cktile",
        ):
            self.assertIn(name, before)
            self.assertNotIn(name, after)
        tile = "module_gemm_a8w8_bpreshuffle_cktile"
        self.assertEqual(after[tile], before[tile])
        self.assertEqual(after["module_deepgemm_opus"], before["module_deepgemm_opus"])
        self.assertEqual(
            after["module_batched_gemm_bf16_tune"],
            before["module_batched_gemm_bf16_tune"],
        )
        variants = after.keys() - before.keys()
        self.assertEqual(len(variants), 5)
        for name in variants:
            self.assertTrue(name.endswith("_bf16"))
            original = before[name.removesuffix("_bf16")]
            self.assertNotIn("--output-dtype bf16", original["blob_gen_cmd"])
            self.assertIn("--output-dtype bf16", after[name]["blob_gen_cmd"])
            self.assertIn("-DAITER_CK_GEMM_BF16_ONLY", after[name]["flags_extra_cc"])
            self.assertFalse(any("lookup_fp16" in src for src in after[name]["srcs"]))
        self.assertIn(
            '--bpreshuffle-tune-file "preshuffle.csv"',
            after["module_gemm_a8w8_blockscale_cktile_bf16"]["blob_gen_cmd"],
        )

    def test_runtime_pairs_fp16_jit_with_bf16_prebuild(self):
        recipes = {m["md_name"]: m for m in self.modules}
        core = SimpleNamespace(
            AITER_REBUILD=0,
            get_module=mock.Mock(),
            AITER_CONFIGS=self.config,
            get_args_of_build=mock.Mock(side_effect=recipes.__getitem__),
        )
        torch = SimpleNamespace(bfloat16=object(), float16=object())
        with mock.patch.dict(
            "sys.modules",
            {"torch": torch, "aiter.jit": SimpleNamespace(core=core)},
        ):
            factory = load_function(
                REPO_ROOT / "aiter/ops/gemm_op_common.py",
                "_ck_gemm_prebuilt",
                {**self.recipes, "__package__": "aiter.ops", "functools": functools},
            )
            out = SimpleNamespace(dtype=torch.float16)
            for module in self.plan(self.modules, ["gfx950"], 1, self.config):
                if module["md_name"] in recipes:
                    continue
                name = module["md_name"].removesuffix("_bf16")
                select = factory(name)
                # FP16 may be requested before the first BF16 call.
                fp16 = select(None, None, None, None, out)
                self.assertEqual(fp16["md_name"], name + "_fp16")
                self.assertIn("--output-dtype fp16", fp16["blob_gen_cmd"])
                self.assertIn("-DAITER_CK_GEMM_FP16_ONLY", fp16["flags_extra_cc"])
                self.assertFalse(any("lookup_bf16" in src for src in fp16["srcs"]))
                self.assertEqual(
                    set(fp16["srcs"]) | set(module["srcs"]), set(recipes[name]["srcs"])
                )
                if name.endswith("_cktile"):
                    self.assertIn(
                        '--bpreshuffle-tune-file "preshuffle.csv"', fp16["blob_gen_cmd"]
                    )
                out.dtype = torch.bfloat16
                self.assertEqual(
                    select(None, None, None, None, Out=out), {"md_name": name + "_bf16"}
                )
                out.dtype = torch.float16
                self.assertEqual(select(None, None, None, None, out), fp16)
                core.get_module.assert_called_once_with(name + "_bf16")
                core.get_args_of_build.assert_called_once_with(name)
                core.get_module.reset_mock()
                core.get_args_of_build.reset_mock()

            core.get_module.side_effect = ModuleNotFoundError
            select = factory("missing")
            for out.dtype in (torch.float16, torch.bfloat16):
                self.assertEqual(select(None, None, None, None, out), {})
            core.get_args_of_build.assert_not_called()
            core.AITER_REBUILD = 1
            self.assertIsNone(factory("rebuild"))

    def test_kimi_prebuild_follows_selected_table(self):
        needs = load_function(
            REPO_ROOT / ".github/scripts/prebuild_atom_kimi_k3.py",
            "needs_cktile",
            {"csv": csv, "EXPECTED_ARCH": "gfx950"},
        )
        table = "gfx,libtype\ngfx942,cktile\ngfx950,flydsl\n"
        for extra in ("", "gfx950,cktile\n"):
            with mock.patch("builtins.open", mock.mock_open(read_data=table + extra)):
                self.assertEqual(needs("tuned.csv"), bool(extra))


if __name__ == "__main__":
    unittest.main()
