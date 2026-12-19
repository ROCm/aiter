# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Pure-Python unit tests for MegaMoE S1F and compact-dispatch env hooks."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types
import unittest
from unittest import mock

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_MEGA_DIR = _REPO_ROOT / "aiter" / "ops" / "flydsl" / "kernels" / "mega_moe_gfx1250"
_S1F_STAGE1_PATH = _MEGA_DIR / "s1f_stage1.py"
_S1F_CTL_PATH = _MEGA_DIR / "s1f_ctl.py"
_DISPATCH_COMPACT_PATH = _MEGA_DIR / "stages" / "dispatch_compact.py"


def _make_pkg(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = []
    return mod


def _load_modules():
    """Load s1f_stage1, s1f_ctl, and dispatch_compact with lightweight stubs."""
    pkg = "aiter.ops.flydsl.kernels.mega_moe_gfx1250"
    stages_pkg = f"{pkg}.stages"

    # Build minimal stub hierarchy so importing works without ROCm / FlyDSL / mori.
    stubs: dict[str, types.ModuleType] = {}

    aiter_mod = _make_pkg("aiter")
    aiter_mod.ActivationType = types.SimpleNamespace(Silu="Silu", Swiglu="Swiglu")
    aiter_mod.dtypes = types.SimpleNamespace(bf16="bf16", fp4x2="fp4x2", fp8="fp8")
    aiter_mod.logger = mock.MagicMock()
    stubs["aiter"] = aiter_mod
    stubs["aiter.ops"] = _make_pkg("aiter.ops")
    stubs["aiter.ops.flydsl"] = _make_pkg("aiter.ops.flydsl")
    stubs["aiter.ops.flydsl.kernels"] = _make_pkg("aiter.ops.flydsl.kernels")
    stubs["aiter.ops.flydsl.kernels.communication_ops_utils"] = types.ModuleType(
        "aiter.ops.flydsl.kernels.communication_ops_utils"
    )
    buf_ops = types.ModuleType("aiter.ops.flydsl.kernels.buffer_ops")
    buf_ops.buffer_load = mock.MagicMock()
    buf_ops.buffer_store = mock.MagicMock()
    buf_ops.create_buffer_resource_from_addr = mock.MagicMock()
    stubs["aiter.ops.flydsl.kernels.buffer_ops"] = buf_ops

    gemm_common = types.ModuleType("aiter.ops.flydsl.kernels.gemm_common_gfx1250")
    gemm_common.INST_PREFETCH = 0
    gemm_common.prefetch_kernel_code = mock.MagicMock()
    gemm_common.workgroup_barrier = mock.MagicMock()
    stubs["aiter.ops.flydsl.kernels.gemm_common_gfx1250"] = gemm_common

    mxfp4_tdm = types.ModuleType(
        "aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm"
    )
    mxfp4_tdm.build_gemm_a8w4_tdm_task = mock.MagicMock()
    mxfp4_tdm.launch_gemm_a8w4_tdm = mock.MagicMock()
    stubs["aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm"] = mxfp4_tdm

    tensor_shim = types.ModuleType("aiter.ops.flydsl.kernels.tensor_shim")
    tensor_shim._preload_compiled = mock.MagicMock()
    tensor_shim._run_compiled = mock.MagicMock()
    tensor_shim.ptr_arg = mock.MagicMock()
    stubs["aiter.ops.flydsl.kernels.tensor_shim"] = tensor_shim

    stubs[pkg] = _make_pkg(pkg)
    stubs[stages_pkg] = _make_pkg(stages_pkg)

    stubs[f"{pkg}.tdm_prims"] = types.ModuleType(f"{pkg}.tdm_prims")
    compact_plan = types.ModuleType(f"{pkg}.compact_plan")
    compact_plan.PLAN_RUN_ROWS = 8
    compact_plan.RUN_HDR_RUNS = 0
    compact_plan.S1F_SHARED_FIRST = 0
    compact_plan.compact_run_capacity = mock.MagicMock()
    compact_plan.compact_run_header_dwords = mock.MagicMock()
    compact_plan.compact_tile_capacity = mock.MagicMock()
    stubs[f"{pkg}.compact_plan"] = compact_plan

    arena_mod = types.ModuleType(f"{pkg}.arena")
    arena_mod._align_up = lambda n, a: ((n + a - 1) // a) * a
    stubs[f"{pkg}.arena"] = arena_mod

    config_mod = types.ModuleType(f"{pkg}.config")
    config_mod._WAVE_SIZE = 32
    config_mod._COMPACT_ROUTE_UPTO = 1024
    config_mod._COMPACT_ROUTE_SPEC = (384, 16)
    config_mod._DISPATCH_COMPACT = (
        (16, 128, 8, True),
        (64, 256, 8, True),
        (256, 384, 8, True),
        (512, 384, 16, True),
        (None, 256, 8, False),
    )
    config_mod._compact_dispatch_schedule = mock.MagicMock(
        return_value=config_mod._DISPATCH_COMPACT
    )
    stubs[f"{pkg}.config"] = config_mod

    dispatch_tdm = types.ModuleType(f"{pkg}.dispatch_tdm")
    dispatch_tdm._make_dispatch_tdm = mock.MagicMock()
    dispatch_tdm.tdm_max_warps = mock.MagicMock()
    dispatch_tdm.tdm_stage_capacity = mock.MagicMock()
    stubs[f"{pkg}.dispatch_tdm"] = dispatch_tdm

    recipe_mod = types.ModuleType(f"{pkg}.recipe")
    recipe_mod.MegaMoEConfig = object
    stubs[f"{pkg}.recipe"] = recipe_mod

    types_mod = types.ModuleType(f"{pkg}.types")
    types_mod._from_gpu_ptr = mock.MagicMock()
    stubs[f"{pkg}.types"] = types_mod

    base_mod = types.ModuleType(f"{stages_pkg}.base")
    base_mod.BatchLayout = types.SimpleNamespace(EXPERT_GROUPED="EXPERT_GROUPED")
    base_mod.ExpertGrouping = types.SimpleNamespace(COMPACT="COMPACT")
    base_mod._check_recv_token_bound = mock.MagicMock()
    base_mod._Dispatch = type("_Dispatch", (), {})
    base_mod._DispatchBatch = object
    base_mod._EpResources = object
    base_mod._pick = mock.MagicMock()
    stubs[f"{stages_pkg}.base"] = base_mod

    # FlyDSL, mori, and torch stubs.
    stubs["flydsl"] = _make_pkg("flydsl")
    fly_compiler = types.ModuleType("flydsl.compiler")
    fly_compiler.jit = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
    fly_compiler.kernel = lambda fn=None, *a, **kw: (
        fn if fn is not None else (lambda f: f)
    )
    stubs["flydsl.compiler"] = fly_compiler
    fly_expr = _make_pkg("flydsl.expr")
    fly_expr.arith = mock.MagicMock()
    fly_expr.const_expr = lambda x: x
    fly_expr.range_constexpr = range
    fly_rocdl = types.ModuleType("flydsl.expr.rocdl")
    for fn in ("ballot", "ds_bpermute", "readfirstlane", "readlane", "s_nop"):
        setattr(fly_rocdl, fn, mock.MagicMock())
    fly_expr.rocdl = fly_rocdl
    fly_typing = types.ModuleType("flydsl.expr.typing")
    fly_typing.T = mock.MagicMock()
    stubs["flydsl.expr"] = fly_expr
    stubs["flydsl.expr.rocdl"] = fly_rocdl
    stubs["flydsl.expr.typing"] = fly_typing
    stubs["flydsl._mlir"] = _make_pkg("flydsl._mlir")
    stubs["flydsl._mlir"].ir = mock.MagicMock()
    stubs["flydsl._mlir.dialects"] = _make_pkg("flydsl._mlir.dialects")
    stubs["flydsl._mlir.dialects"].llvm = mock.MagicMock()

    stubs["mori"] = _make_pkg("mori")
    stubs["mori.cco"] = _make_pkg("mori.cco")
    stubs["mori.cco.device"] = _make_pkg("mori.cco.device")
    stubs["mori.cco.device.flydsl"] = types.ModuleType("mori.cco.device.flydsl")

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = object
    stubs["torch"] = torch_mod

    def _exec(mod_name: str, path: pathlib.Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module

    with mock.patch.dict(sys.modules, stubs):
        s1f_ctl = _exec(f"{pkg}.s1f_ctl", _S1F_CTL_PATH)
        s1f_stage1 = _exec(f"{pkg}.s1f_stage1", _S1F_STAGE1_PATH)
        dispatch_compact = _exec(
            f"{stages_pkg}.dispatch_compact", _DISPATCH_COMPACT_PATH
        )
    return s1f_stage1, s1f_ctl, dispatch_compact, aiter_mod.logger


class TestS1FStage1EnvHooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.s1f_stage1, cls.s1f_ctl, cls.dispatch_compact, cls.logger = _load_modules()

    def setUp(self) -> None:
        self.logger.reset_mock()

    def test_s1f_block_runs_default_and_override(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AITER_S1F_BLOCK_RUNS", None)
            self.assertEqual(self.s1f_stage1.s1f_block_runs(64), 4)
            self.assertEqual(self.s1f_stage1.s1f_block_runs(512), 2)
            self.assertEqual(self.s1f_stage1.s1f_block_runs(2048), 2)
            self.assertEqual(self.s1f_stage1.s1f_block_runs(4096), 8)

        with mock.patch.dict(os.environ, {"AITER_S1F_BLOCK_RUNS": "4,4,8,16"}):
            self.assertEqual(self.s1f_stage1.s1f_block_runs(128), 4)
            self.assertEqual(self.s1f_stage1.s1f_block_runs(1024), 4)
            self.assertEqual(self.s1f_stage1.s1f_block_runs(2048), 8)
            self.assertEqual(self.s1f_stage1.s1f_block_runs(4096), 16)

    def test_s1f_block_runs_rejects_invalid(self) -> None:
        for bad in ("4,2,2", "4,2,2,8,1", "4,0,2,8", "-1,2,2,8", "a,2,2,8"):
            with (
                self.subTest(bad=bad),
                mock.patch.dict(os.environ, {"AITER_S1F_BLOCK_RUNS": bad}),
                self.assertRaises(ValueError),
            ):
                self.s1f_stage1.s1f_block_runs(256)

    def test_s1f_poll_config_parsing_and_clamping(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AITER_S1F_POLL", None)
            os.environ.pop("AITER_S1F_POLL_SLEEP", None)
            self.assertEqual(self.s1f_stage1.s1f_poll_config(4), (1, 64))
            self.assertEqual(self.s1f_stage1.s1f_poll_config(8), (0, 64))
            self.assertEqual(self.s1f_stage1.s1f_poll_config(16), (0, 64))

        with mock.patch.dict(
            os.environ, {"AITER_S1F_POLL": "auto", "AITER_S1F_POLL_SLEEP": "16"}
        ):
            self.assertEqual(self.s1f_stage1.s1f_poll_config(2), (1, 16))
            self.assertEqual(self.s1f_stage1.s1f_poll_config(16), (0, 16))

        with mock.patch.dict(
            os.environ, {"AITER_S1F_POLL": "1", "AITER_S1F_POLL_SLEEP": "500"}
        ):
            self.assertEqual(self.s1f_stage1.s1f_poll_config(16), (1, 127))

        with mock.patch.dict(
            os.environ, {"AITER_S1F_POLL": "0", "AITER_S1F_POLL_SLEEP": "-5"}
        ):
            self.assertEqual(self.s1f_stage1.s1f_poll_config(2), (0, 0))

        with (
            mock.patch.dict(os.environ, {"AITER_S1F_POLL": "2"}),
            self.assertRaises(ValueError),
        ):
            self.s1f_stage1.s1f_poll_config(16)

        with (
            mock.patch.dict(os.environ, {"AITER_S1F_POLL_SLEEP": "abc"}),
            self.assertRaises(ValueError),
        ):
            self.s1f_stage1.s1f_poll_config(16)

    def test_compact_route_schedule_parsing_and_validation(self) -> None:
        dc = self.dispatch_compact
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AITER_TDM_COMPACT_ROUTE_UPTO", None)
            os.environ.pop("AITER_TDM_COMPACT_ROUTE_SPEC", None)
            sched = dc._resolve_compact_route_schedule(dc._DISPATCH_COMPACT)
            self.assertEqual(sched[-2], (1024, 384, 16, True))
            self.assertEqual(sched[-1], dc._DISPATCH_COMPACT[-1])

        with mock.patch.dict(
            os.environ,
            {
                "AITER_TDM_COMPACT_ROUTE_UPTO": "2048",
                "AITER_TDM_COMPACT_ROUTE_SPEC": "512,8",
            },
        ):
            sched = dc._resolve_compact_route_schedule(dc._DISPATCH_COMPACT)
            self.assertEqual(sched[-2], (2048, 512, 8, True))

        for bad_upto in ("0", "-64", "nope"):
            with (
                self.subTest(bad_upto=bad_upto),
                mock.patch.dict(
                    os.environ,
                    {
                        "AITER_TDM_COMPACT_ROUTE_UPTO": bad_upto,
                        "AITER_TDM_COMPACT_ROUTE_SPEC": "",
                    },
                ),
                self.assertRaises(ValueError),
            ):
                dc._resolve_compact_route_schedule(dc._DISPATCH_COMPACT)

        for bad_spec in ("384", "384,16,2", "0,16", "384,0", "-8,16", "384,-4"):
            with (
                self.subTest(bad_spec=bad_spec),
                mock.patch.dict(
                    os.environ,
                    {
                        "AITER_TDM_COMPACT_ROUTE_UPTO": "",
                        "AITER_TDM_COMPACT_ROUTE_SPEC": bad_spec,
                    },
                ),
                self.assertRaises(ValueError),
            ):
                dc._resolve_compact_route_schedule(dc._DISPATCH_COMPACT)

    def test_compact_route_schedule_warns_when_ignored_on_dedicated_table(self) -> None:
        dc = self.dispatch_compact
        dedicated = ((128, 256, 8, True), (None, 256, 8, False))
        with mock.patch.dict(
            os.environ,
            {
                "AITER_TDM_COMPACT_ROUTE_UPTO": "2048",
                "AITER_TDM_COMPACT_ROUTE_SPEC": "512,8",
            },
        ):
            out = dc._resolve_compact_route_schedule(dedicated)
        self.assertIs(out, dedicated)
        self.logger.warning.assert_called_once()
        msg_args = self.logger.warning.call_args.args
        self.assertIn("AITER_TDM_COMPACT_ROUTE_UPTO", msg_args[1])
        self.assertIn("AITER_TDM_COMPACT_ROUTE_SPEC", msg_args[1])

    def test_launcher_cache_key_includes_poll_and_poll_sleep(self) -> None:
        pkg = "aiter.ops.flydsl.kernels.mega_moe_gfx1250"
        fusion = object.__new__(self.s1f_ctl._Stage1Fusion)
        fusion.launches = {}
        fusion.cu = 256
        fusion.ticket_span = 1024

        arena = mock.MagicMock()
        arena.offset.return_value = 0
        cfg = types.SimpleNamespace(
            rank=0,
            world_size=16,
            experts_per_rank=24,
            topk=6,
            dispatch_token_nbytes=2560,
            dispatch_scale_nbytes=160,
            max_tokens_per_rank=4096,
            hidden_dim=5120,
            geometry=types.SimpleNamespace(inter_dim=2048),
        )
        fusion.d = types.SimpleNamespace(
            config=cfg,
            compact=types.SimpleNamespace(wire_row=2816, cap=1024, max_routes=24576),
            res=types.SimpleNamespace(arena=arena),
        )

        built = []

        def fake_make_s1f_stage1(**kwargs):
            handle = (
                "launcher",
                len(built),
                os.environ.get("AITER_S1F_POLL"),
                os.environ.get("AITER_S1F_POLL_SLEEP"),
            )
            built.append(handle)
            return handle

        kw = {
            "tile_m": 64,
            "producers": 64,
            "group_m": 8,
            "stage1_act": 1,
            "quant_wmma_rep": 1,
            "block_runs": 4,
            "tdm_b_th": 0,
        }
        with (
            mock.patch.dict(sys.modules, {f"{pkg}.s1f_stage1": self.s1f_stage1}),
            mock.patch.object(
                self.s1f_stage1, "make_s1f_stage1", side_effect=fake_make_s1f_stage1
            ),
        ):
            with mock.patch.dict(
                os.environ, {"AITER_S1F_POLL": "0", "AITER_S1F_POLL_SLEEP": "64"}
            ):
                h1 = fusion._launcher(**kw)
                h1_cached = fusion._launcher(**kw)
            self.assertEqual(h1, h1_cached)
            self.assertEqual(len(built), 1)

            with mock.patch.dict(
                os.environ, {"AITER_S1F_POLL": "1", "AITER_S1F_POLL_SLEEP": "64"}
            ):
                h2 = fusion._launcher(**kw)
            self.assertNotEqual(h1, h2)
            self.assertEqual(len(built), 2)

            with mock.patch.dict(
                os.environ, {"AITER_S1F_POLL": "1", "AITER_S1F_POLL_SLEEP": "16"}
            ):
                h3 = fusion._launcher(**kw)
            self.assertNotEqual(h2, h3)
            self.assertEqual(len(built), 3)


if __name__ == "__main__":
    unittest.main()
