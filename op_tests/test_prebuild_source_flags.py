# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only regression tests for wheel prebuild recipes and GEMM dispatch."""

import ast
import functools
import glob
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
import types
import typing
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
    TILE = "module_gemm_a8w8_blockscale_cktile"
    SHUFFLED = "module_gemm_a8w8_blockscale_bpreshuffle_cktile"
    SHARED = TILE + "_shared"

    def setUp(self):
        self.plan = load_function(REPO_ROOT / "setup.py", "_gfx950_gemm_prebuild", {})
        self.config = SimpleNamespace(
            AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE="preshuffle.csv"
        )
        self.recipes = json.loads(
            (REPO_ROOT / "aiter/jit/optCompilerConfig.json").read_text(encoding="utf-8")
        )
        self.modules = [
            {
                "md_name": name,
                "srcs": recipe.get("srcs", []),
                "flags_extra_cc": recipe.get("flags_extra_cc", []),
                "blob_gen_cmd": recipe.get("blob_gen_cmd", ""),
            }
            for name, recipe in self.recipes.items()
        ]

    def test_other_targets(self):
        for targets in ([], ["gfx942"], ["gfx1250"], ["gfx942", "gfx950"]):
            self.assertIs(self.plan(self.modules, targets, self.config), self.modules)

    def test_gfx950_only(self):
        before = {m["md_name"]: m for m in self.modules}
        result = self.plan(self.modules, ["gfx950"], self.config)
        after = {m["md_name"]: m for m in result}
        self.assertEqual(len(result), len(after))
        # A public op, the default dispatch or a tuner can reach every other
        # module, so dropping one would move its build to first use.
        self.assertEqual(
            before.keys() - after.keys(),
            {
                "module_gemm_a8w8_bpreshuffle",
                "module_gemm_a8w8_bpreshuffle_fused_quant",
                self.TILE,
                self.SHUFFLED,
            },
        )
        self.assertEqual(after.keys() - before.keys(), {self.SHARED})
        for name in after.keys() & before.keys():
            self.assertIs(after[name], before[name])
        shared, tile = after[self.SHARED], before[self.TILE]
        self.assertEqual(shared["srcs"], tile["srcs"])
        self.assertEqual(
            shared["blob_gen_cmd"],
            tile["blob_gen_cmd"] + ' --bpreshuffle-tune-file "preshuffle.csv"',
        )
        self.assertIn("-DAITER_CKTILE_BOTH_LAYOUTS", shared["flags_extra_cc"])

    def test_layouts_differ_only_in_binding_and_table(self):
        """One module can replace both only while their recipes match."""
        tile, shuffled = self.recipes[self.TILE], self.recipes[self.SHUFFLED]
        self.assertEqual(tile["srcs"][1:], shuffled["srcs"][1:])
        ignored = ("srcs", "blob_gen_cmd")
        self.assertEqual(
            {k: v for k, v in tile.items() if k not in ignored},
            {k: v for k, v in shuffled.items() if k not in ignored},
        )
        self.assertEqual(
            tile["blob_gen_cmd"].replace(
                "BLOCKSCALE_FILE", "BLOCKSCALE_BPRESHUFFLE_FILE"
            ),
            shuffled["blob_gen_cmd"],
        )

    def test_runtime_selects_shared_module(self):
        built, rebuilt = {self.SHARED}, set()

        def load(name):
            if name not in built:
                raise ModuleNotFoundError(name)

        core = SimpleNamespace(
            AITER_REBUILD=0,
            rebuilded_list=[],
            get_module=mock.Mock(side_effect=load),
            _is_current_build=lambda name: name in rebuilt,
        )
        with mock.patch.dict("sys.modules", {"aiter.jit": SimpleNamespace(core=core)}):
            factory = load_function(
                REPO_ROOT / "aiter/ops/gemm_op_a8w8.py",
                "_shared_cktile",
                {"__package__": "aiter.ops", "functools": functools},
            )
            shared = {"md_name": self.SHARED}
            for module in (self.TILE, self.SHUFFLED):
                select = factory(module)
                self.assertEqual(select(None, Out=None), shared)
                self.assertEqual(select(None, Out=None), shared)
                core.get_module.assert_called_once_with(self.SHARED)
                core.get_module.reset_mock()

            select = factory(self.SHUFFLED)
            self.assertEqual(select(), shared)
            # A tuner turns rebuilds on after import and off after its run.
            core.AITER_REBUILD = 2
            self.assertIsNone(select())
            core.rebuilded_list.append(self.SHUFFLED)
            core.AITER_REBUILD = 0
            self.assertIsNone(select())
            # Later processes keep using the rebuilt module, for its layout only.
            core.rebuilded_list.clear()
            rebuilt.add(self.SHUFFLED)
            self.assertIsNone(factory(self.SHUFFLED)())
            self.assertEqual(factory(self.TILE)(), shared)
            # Wheels for other targets have no shared module.
            built.clear()
            self.assertIsNone(factory(self.TILE)())


class TestReadOnlyInstall(unittest.TestCase):
    """First-use JIT when the package directory is not writable.

    Runs the real loader from core.py. Modules are Python stubs, so
    JIT_LIB_EXT is ".py" and the stub text stands in for the offload arch.
    """

    PACKAGE = "aiter_readonly_stub"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.wheel = root / self.PACKAGE / "jit"
        self.wheel.mkdir(parents=True)
        for path in (self.wheel, self.wheel.parent):
            (path / "__init__.py").touch()
        self.cache = root / "home/.aiter/jit"
        self.record = root / "amd_aiter-1.dist-info/RECORD"
        self.record.parent.mkdir()
        self.record.write_text("one", encoding="utf-8")
        self.writable = self.build_fails = False
        for patch in (
            mock.patch.object(sys, "path", [str(root), *sys.path]),
            mock.patch.object(sys, "dont_write_bytecode", True),
            mock.patch.dict(sys.modules),
            mock.patch.dict(os.environ),
            mock.patch.object(os, "access", lambda *_: self.writable),
            mock.patch.object(os.path, "expanduser", lambda _: str(root / "home")),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("AITER_JIT_DIR", None)
        sys.modules["torch"] = SimpleNamespace()
        self.start_process()

    def stub(self, directory, name, origin, arch="gfx950"):
        (directory / f"{name}.py").write_text(
            f"def op():\n    'Members: stub'\n    return '{origin}', '{arch}'\n",
            encoding="utf-8",
        )

    def start_process(self):
        """Reset per-process loader state and keep both directories."""
        for name in list(sys.modules):
            if name.startswith((self.PACKAGE, "module_stub")):
                del sys.modules[name]
        importlib.invalidate_caches()
        self.builds = []

        def build_module(name, *_args, **_kwargs):
            self.builds.append(name)
            if self.build_fails:
                return  # as for a rank that waited on a failed build
            jit_dir = Path(self.core["get_user_jit_dir"]())
            (jit_dir / "build").mkdir(exist_ok=True)
            self.stub(jit_dir, name, "built")
            self.core["_stamp_build"](name)
            importlib.invalidate_caches()

        def offload_archs(path):
            path = Path(path)
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            return {arch for arch in ("gfx942", "gfx950") if arch in text}

        build_args = (
            "srcs",
            "flags_extra_cc",
            "flags_extra_hip",
            "blob_gen_cmd",
            "extra_include",
            "extra_ldflags",
            "verbose",
            "is_standalone",
            "torch_exclude",
        )
        self.core = {
            "__package__": f"{self.PACKAGE}.jit",
            "__mds": {},
            "AITER_LOG_MORE": 0,
            "AITER_REBUILD": 0,
            "AITER_ROOT_DIR": str(self.wheel.parents[1]),
            "Any": typing.Any,
            "Callable": typing.Callable,
            "JIT_LIB_EXT": ".py",
            "Path": Path,
            "_so_offload_archs": offload_archs,
            "build_module": build_module,
            "check_numa": lambda: None,
            "functools": functools,
            "glob": glob,
            "hashlib": hashlib,
            "get_args_of_build": lambda _name: {
                **dict.fromkeys(build_args),
                "is_python_module": True,
            },
            "get_gfx_runtime": lambda: "gfx950",
            "importlib": importlib,
            "logger": logging.getLogger("test"),
            "os": os,
            "rebuilded_list": [],
            "shutil": shutil,
            "sys": sys,
            "this_dir": str(self.wheel),
            "torch_compile_guard": lambda **_: lambda func: func,
            "types": types,
        }
        for name in (
            "get_user_jit_dir",
            "_is_read_only_install",
            "_package_id",
            "_build_stamp",
            "_stamp_build",
            "_is_current_build",
            "_module_path",
            "get_module_custom_op",
            "_needs_arch_rebuild",
            "get_module",
            "compile_ops",
        ):
            load_function(REPO_ROOT / "aiter/jit/core.py", name, self.core)

    def call(self, name="module_stub", variant=None):
        def op():
            pass

        gen_func = None if variant is None else lambda: {"md_name": variant}
        return self.core["compile_ops"](name, gen_func=gen_func)(op)()

    def test_first_use_loads_the_build(self):
        self.stub(self.wheel, "module_stub_bf16", "wheel")
        for _ in range(2):
            self.assertEqual(self.call(variant="module_stub_bf16")[0], "wheel")
            self.assertEqual(self.call(variant="module_stub_fp16")[0], "built")
        self.assertEqual(self.builds, ["module_stub_fp16"])
        self.assertFalse((self.wheel / "module_stub_fp16.py").exists())
        self.assertTrue((self.cache / "module_stub_fp16.py").is_file())

    def test_cache_is_reused_until_the_package_changes(self):
        self.cache.mkdir(parents=True)
        self.stub(self.cache, "module_stub", "stale")
        for version in ("one", "two"):
            self.record.write_text(version, encoding="utf-8")
            for builds in (["module_stub"], []):
                self.start_process()
                self.assertEqual(self.call()[0], "built")
                self.assertEqual(self.builds, builds)

    def test_failed_peer_build_does_not_expose_stale_cache(self):
        self.cache.mkdir(parents=True)
        self.stub(self.cache, "module_stub", "stale")
        self.build_fails = True
        with self.assertRaises(ModuleNotFoundError):
            self.call()

    def test_stale_cache_does_not_shadow_the_package(self):
        self.cache.mkdir(parents=True)
        self.stub(self.cache, "module_stub", "stale", "gfx942")
        self.stub(self.wheel, "module_stub", "wheel")
        self.assertEqual(self.call()[0], "wheel")
        self.assertEqual(self.builds, [])

    def test_packaged_module_for_another_arch(self):
        self.stub(self.wheel, "module_stub", "wheel", "gfx942")
        for builds in (["module_stub"], []):
            self.start_process()
            self.assertEqual(self.call(), ("built", "gfx950"))
            self.assertEqual(self.builds, builds)

    def test_requested_rebuild(self):
        self.stub(self.wheel, "module_stub", "wheel")
        self.assertEqual(self.call()[0], "wheel")
        for rebuild, builds in ((1, ["module_stub"]), (0, [])):
            self.start_process()
            self.core["AITER_REBUILD"] = rebuild
            for _ in range(2):
                self.assertEqual(self.call()[0], "built")
            self.assertEqual(self.builds, builds)

    def test_writable_install(self):
        self.writable = True
        for version in ("one", "two"):
            self.record.write_text(version, encoding="utf-8")
            for builds in (["module_stub"], []):
                self.start_process()
                self.assertEqual(self.call()[0], "built")
                self.assertEqual(self.builds, builds)
        # An upgrade that ships the module replaces the JIT build.
        self.stub(self.wheel, "module_stub", "new wheel")
        self.record.write_text("three", encoding="utf-8")
        self.start_process()
        self.assertEqual(self.call()[0], "new wheel")
        self.assertFalse(self.cache.exists())

    def test_read_only_process_uses_stamps_from_the_installer(self):
        for version, origin in (("one", "installer"), ("two", "built")):
            self.start_process()
            self.writable = True
            self.record.write_text("one", encoding="utf-8")
            self.stub(self.wheel, "module_stub", "installer")
            (self.wheel / "build").mkdir(exist_ok=True)
            self.core["_stamp_build"]("module_stub")

            self.start_process()
            self.writable = False
            self.record.write_text(version, encoding="utf-8")
            self.assertEqual(self.call()[0], origin)
            current = self.core["_is_current_build"]("module_stub")
            self.assertTrue(current)

    def test_moved_source_tree_keeps_its_builds(self):
        self.record.unlink()
        self.writable = True
        self.call()
        root = self.wheel.parents[1]
        moved = root.with_name(root.name + "_moved")
        root.rename(moved)
        self.addCleanup(shutil.rmtree, moved)
        self.wheel = moved / self.PACKAGE / "jit"
        sys.path.insert(0, str(moved))
        self.start_process()
        self.assertEqual(self.call()[0], "built")
        self.assertEqual(self.builds, [])

    def test_jit_dir_override(self):
        override = self.cache.parent / "override"
        os.environ["AITER_JIT_DIR"] = str(override)
        for builds in (["module_stub"], []):
            self.start_process()
            self.assertEqual(self.call()[0], "built")
            self.assertEqual(self.builds, builds)
        self.assertTrue((override / "module_stub.py").is_file())
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
