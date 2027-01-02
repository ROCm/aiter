# SPDX-License-Identifier: MIT
"""CPU regression for the Flash CSV overlay. No aiter initialization or JIT."""

import ast
import csv
import functools
import logging
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "aiter"
PROFILE = "AITER_DSV41_PROFILE"
MX = "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm"
BF = "bf16_tuned_gemm"
MOE = "tuned_grouped_fmoe"
TABLES = {
    MX: "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
    BF: "AITER_CONFIG_GEMM_BF16",
    MOE: "AITER_CONFIG_GROUPED_FMOE",
}


def readers(core):
    # Run the actual host readers with fresh per-worker caches, without importing
    # the operator modules' native launch or FlyDSL dependencies.
    ns = {
        "os": os,
        "pd": pd,
        "csv": csv,
        "functools": functools,
        "logger": logging.getLogger(),
        "AITER_CONFIGS": core.AITER_CONFIGS,
        "get_gfx": core.get_gfx_runtime,
        "base_gfx_arch": core.base_gfx_arch,
        "_GROUPED_CONFIG_CACHE": {},
        "torch": SimpleNamespace(bfloat16="torch.bfloat16", float16="torch.float16"),
        "dtypes": SimpleNamespace(bf16="torch.bfloat16", fp16="torch.float16"),
    }
    for file, names in (
        (
            "ops/gemm_op_common.py",
            {
                "mxscale_w_scale_block_cell",
                "with_mxscale_w_scale_block",
                "MXSCALE_W_SCALE_BLOCKS",
            },
        ),
        (
            "ops/gemm_op_a8w8.py",
            {"_load_mxscale_bpreshuffle_tuned", "_MXSCALE_BPRESHUFFLE_KEYS"},
        ),
        ("tuned_gemm.py", {"get_GEMM_A16W16_config_"}),
        (
            "ops/flydsl/grouped_moe_gfx1250.py",
            {
                "_find_grouped_config",
                "_load_grouped_config_rows",
                "grouped_config_path",
                "_dtype_name",
                "_enum_name",
            },
        ),
    ):
        path = ROOT / file
        tree = ast.parse(path.read_text())
        tree.body = [
            node
            for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in names)
            or (
                isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", None) in names
            )
        ]
        code = compile(tree, str(path), "exec")
        FunctionType(code, ns)()  # local host functions only
    return SimpleNamespace(**ns)


class TestFlashTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.cfg = root / "aiter/configs"
        for ctx in (
            patch.dict(
                os.environ,
                {"GPU_ARCHS": "gfx1250", "AITER_JIT_DIR": tmp.name},
                clear=True,
            ),
            patch.object(tempfile, "tempdir", tmp.name),
            patch.object(sys, "path", [str(ROOT), *sys.path]),
            patch.dict(
                sys.modules,
                {
                    "jit.utils.cpp_extension": Mock(),
                    "torch": None,
                    "torch.compiler": None,
                },
            ),
        ):
            ctx.start()
            cls.addClassCleanup(ctx.stop)
        # The plugin-only CPU stub has no spec for jit.core's find_spec.
        if getattr(sys.modules.get("aiter"), "__aiter_stub__", False):
            del sys.modules["aiter"]
        # Do not mutate another test's loaded copy of the build-time package.
        for key in list(sys.modules):
            if (
                key == "jit"
                or key.startswith("jit.")
                and key != "jit.utils.cpp_extension"
            ):
                del sys.modules[key]
        from jit import core

        cls.core = core
        # Duplicate detection can write back to its inputs. Only merge copies.
        for name, env in TABLES.items():
            for src in (
                Path(getattr(core, env)),
                *map(Path, core.model_config_files(name)),
                ROOT / "configs" / (name.replace("tuned", "untuned") + ".csv"),
                ROOT / "configs/dsv41_flash" / (name + ".csv"),
            ):
                dest = cls.cfg / src.relative_to(ROOT / "configs")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
            setattr(core, env, str(cls.cfg / (name + ".csv")))
        core.AITER_ROOT_DIR = tmp.name
        core.get_gfx_runtime = Mock(return_value="gfx1250")
        core.get_cu_num = Mock(return_value=256)
        sys.modules["aiter.jit.core"] = core
        sys.modules["aiter.jit.utils.chip_info"] = core

    def setUp(self):
        ctx = patch.dict(os.environ)
        ctx.start()
        self.addCleanup(ctx.stop)
        self.core.get_gfx_runtime.return_value = "gfx1250"
        self.core.get_cu_num.return_value = 256
        self.config = self.core.AITER_CONFIGS
        self.config.get_config_file.cache_clear()

    def paths(self, profile=None):
        if profile is None:
            os.environ.pop(PROFILE, None)
        else:
            os.environ[PROFILE] = profile
        return {
            k: Path(getattr(self.config, env + "_FILE")) for k, env in TABLES.items()
        }

    def test_scope_and_shared_tempdir(self):
        base = self.paths()
        for name, path in base.items():
            self.assertEqual(
                path, Path(tempfile.gettempdir()) / "aiter_configs" / f"{name}.csv"
            )
        before = {k: p.read_bytes() for k, p in base.items()}
        dep = self.paths("dep4")
        tp = self.paths("tp4_c16")
        self.assertEqual(len({base[MX], dep[MX], tp[MX]}), 3)
        for name in (BF, MOE):
            self.assertEqual(base[name], tp[name])
            self.assertNotEqual(dep[name], base[name])
        for wrong in (None, "", "DEP4", "dep4 ", "tp4", "other"):
            self.assertEqual(self.paths(wrong), base)
        for gfx, cu in (("gfx950", 256), ("gfx1250-strict", 256), ("gfx1250", 128)):
            self.core.get_gfx_runtime.return_value = gfx
            self.core.get_cu_num.return_value = cu
            for p in ("dep4", "tp4_c16"):
                self.assertEqual(self.paths(p), base)
        with patch.object(self.core, "get_gfx_runtime", side_effect=RuntimeError):
            self.assertEqual(self.paths("dep4"), base)
        self.assertEqual(before, {k: p.read_bytes() for k, p in base.items()})

    def test_explicit_model_scope_precedes_flash_profile(self):
        base = self.paths()
        dep = self.paths("dep4")
        self.addCleanup(self.config.set_model_key, None)
        self.config.set_model_key("other_model")
        for profile in ("tp4_c16", "dep4"):
            self.assertEqual(self.paths(profile), base)
        self.config.set_model_key(None)
        self.assertEqual(self.paths("dep4"), dep)

    def test_flash_overlay_without_model_siblings(self):
        with patch.object(self.core, "model_config_files", return_value=[]):
            self._check_complete_overlay()

    def test_complete_overlay(self):
        self._check_complete_overlay()

    def _check_complete_overlay(self):
        # Check every resulting key, including upstream overlaps, not
        # just the count: the DEP4 full-model indexer aliases TP4 Flash wq_b.
        base = self.paths()
        for profile in ("tp4_c16", "dep4"):
            for name, path in self.paths(profile).items():

                def read(file):
                    return pd.read_csv(file, dtype=str, keep_default_na=False)

                stock = read(base[name])
                keys = self.config._shape_dedup_keys(stock, name)
                expected = stock.set_index(keys).to_dict("index")
                delta = read(self.cfg / "dsv41_flash" / (name + ".csv"))
                if name == MX:
                    self.assertEqual(len(delta), 37)
                elif name == BF:
                    self.assertEqual(len(delta), 7)
                for row in delta.to_dict("records"):
                    self.assertEqual((row["gfx"], row["cu_num"]), ("gfx1250", "256"))
                    tp = name == MX and (row["N"], row["K"]) in {
                        ("1792", "5120"),
                        ("4096", "1280"),
                        ("8192", "1280"),
                        ("5120", "2048"),
                    }
                    dep = name != MX or (row["N"], row["K"]) not in {
                        ("8192", "1280"),
                        ("5120", "2048"),
                    }
                    if {"tp4_c16": tp, "dep4": dep}[profile]:
                        expected[tuple(row[k] for k in keys)] = {
                            k: row.get(k, "") for k in stock.columns if k not in keys
                        }
                actual = read(path)
                self.assertEqual(list(actual), list(stock))
                self.assertEqual(
                    actual.set_index(keys).to_dict("index"),
                    expected,
                )

    def test_real_readers_same_shapes(self):
        snapshots = {}
        upstream = {}
        for profile in (None, "dep4", "tp4_c16", None):
            self.paths(profile)
            ops = readers(self.core)
            mx = ops._load_mxscale_bpreshuffle_tuned()
            bf = ops.get_GEMM_A16W16_config_()
            shared = mx["gfx1250", 256, 4096, 1792, 5120, "32x32"]
            self.assertIn(
                "compute_wmma" if profile else "flydsl_bmm", shared["kernelName"]
            )
            self.assertNotIn(("gfx1250", 256, 6144, 4096, 1280, "32x32"), mx)
            self.assertEqual(
                ("gfx1250", 256, 3072, 8192, 1280, "32x32") in mx, profile == "tp4_c16"
            )
            # Keep the new upstream prefill choices, including their kernel flags.
            for rows in (3072, 8192):
                for n, k in ((1792, 5120), (32768, 1280)):
                    key = ("gfx1250", 256, rows, n, k, "32x32")
                    if profile is None:
                        upstream[key] = mx[key]
                    else:
                        self.assertEqual(mx[key], upstream[key])
            for m in (160, 320, 360, 400, 440, 520, 560, 600, 640):
                key = (
                    "gfx1250",
                    256,
                    m,
                    128,
                    5120,
                    False,
                    "torch.bfloat16",
                    "torch.bfloat16",
                    False,
                    False,
                )
                if m in (160, 320):
                    # The draft router must match the split-K reduction order.
                    if profile is None:
                        upstream[key] = bf[key]
                    else:
                        self.assertEqual(bf[key], upstream[key])
                    sk = 8 if m == 160 else 5
                    self.assertEqual(int(bf[key]["splitK"]), sk)
                    self.assertIn(f"_ks{sk}_", bf[key]["kernelName"])
                else:
                    self.assertEqual(key in bf, profile == "dep4")
            for token in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
                row = ops._find_grouped_config(
                    token_num=token,
                    model_dim=5120,
                    inter_dim=2304,
                    experts=32,
                    topk=-1,
                    activation="ActivationType.Silu",
                    dtype="torch.bfloat16",
                    q_dtype_a="torch.float4_e2m1fn_x2",
                    q_dtype_w="torch.float4_e2m1fn_x2",
                    quant_type="QuantType.per_1x32",
                    ep_fused=True,
                )
                if profile == "dep4":
                    self.assertEqual(row["token"], str(token))
                    if token == 4096:  # Untimed dispatch fallback, not a measurement.
                        self.assertEqual(row["us"], "0")
                else:
                    self.assertIsNone(row)
            snapshots[profile] = len(mx), len(bf)
        m, b = snapshots[None]
        self.assertEqual(snapshots["tp4_c16"], (m + 16, b))
        self.assertEqual(snapshots["dep4"], (m + 20, b + 7))

    def test_explicit_config_wins(self):
        dep = self.paths("dep4")
        for name, env in TABLES.items():
            canonical = self.cfg / (name + ".csv")
            os.environ[env] = str(canonical)
            # As with stock tuners, clear the cache on explicit path changes.
            self.config.get_config_file.cache_clear()
            self.assertEqual(self.paths("dep4")[name], canonical)
            sibling = self.core.model_config_files(name)[0]
            os.environ[env] = os.pathsep.join((str(canonical), sibling))
            self.config.get_config_file.cache_clear()
            custom = self.paths("dep4")[name]
            self.assertEqual(
                custom, Path(tempfile.gettempdir()) / "aiter_configs" / canonical.name
            )
            self.assertNotEqual(custom, dep[name])
            self.assertEqual(self.paths()[name], custom)
            del os.environ[env]
            self.config.get_config_file.cache_clear()
            self.assertEqual(self.paths("dep4")[name], dep[name])


if __name__ == "__main__":
    unittest.main()
