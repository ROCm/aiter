# SPDX-License-Identifier: MIT
"""CPU-only checks of AOT inputs and MegaMoE host dispatch, without importing GPU modules."""

import __future__

import ast
import hashlib
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import FunctionType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1] / "aiter"
KERNELS = ROOT / "ops/flydsl/kernels"
MEGA = KERNELS / "mega_moe_gfx1250"
PROFILE = "AITER_DSV41_PROFILE"


def host(file, names, cls=None, **bindings):
    """Load only named host methods; never import or compile any device code."""
    path = MEGA / file
    nodes = ast.parse(path.read_bytes()).body
    if cls:
        nodes = next(
            n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls
        )
    body = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(body) == len(names)
    flags = __future__.annotations.compiler_flag
    ns = {"os": os, "__package__": "_scope", **bindings}
    code = compile(ast.Module(body, []), str(path), "exec", flags=flags)
    FunctionType(code, ns)()
    return NS(**{name: ns[name] for name in names})


class FlydslScope(unittest.TestCase):
    def test_c16_probe_imports(self):
        for source in ("c16_pack.py", "c16_attn_bank.py"):
            tree = ast.parse((KERNELS.parent / source).read_bytes())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not (
                    node.module or ""
                ).startswith("kernels.iod.probe"):
                    continue
                module = KERNELS.parent.joinpath(*node.module.split(".")).with_suffix(
                    ".py"
                )
                body = ast.parse(module.read_bytes()).body
                exports = {n.name for n in body if isinstance(n, ast.FunctionDef)}
                exports.update(
                    t.id
                    for n in body
                    if isinstance(n, ast.Assign)
                    for t in n.targets
                    if isinstance(t, ast.Name)
                )
                with self.subTest(source=source, module=node.module):
                    self.assertFalse({a.name for a in node.names} - exports)

    def test_iod_cache_sources(self):
        caches = runpy.run_path(str(ROOT / "aot/flydsl/sources.py"))["AOT_CACHES"]
        for name in ("grouped_gemm_a8w4_tdm_ext_gfx1250", "moe_route_psum_c16"):
            with self.subTest(name=name):
                sources = caches[name]["sources"]
                self.assertIn("kernels/iod/device.py", sources)
                self.assertIn("kernels/iod/compact_math.py", sources)

    def test_shared_quant_source(self):
        # The AOT source digest is byte-sensitive even to unused helpers.
        caches = runpy.run_path(str(ROOT / "aot/flydsl/sources.py"))
        self.assertEqual(
            hashlib.sha256((KERNELS / "quant_utils.py").read_bytes()).hexdigest(),
            "d1af2f70bbdf0051be2a6136dc14f421dbc042e7ba5773f6852b33aade8a6db8",
        )
        self.assertNotIn(PROFILE, caches["COMMON_ENV"])
        for name in ("bmm_a8w8_mxscale_gfx950", "mega_moe_small_m", "mega_moe_large_m"):
            spec = caches["AOT_CACHES"][name]
            self.assertIn("kernels/quant_utils.py", spec["sources"])
            self.assertNotIn("kernels/quant_iod4_gfx1250.py", spec["sources"])
            self.assertNotIn(PROFILE, spec.get("env", ()))

    def setUp(self):
        env = patch.dict(
            os.environ, {"AITER_DEP4_PHASE2": "1", "GPU_ARCHS": "gfx1250"}, clear=True
        )
        env.start()
        self.addCleanup(env.stop)
        self.device = NS(index=2)
        self.arch = Mock(return_value="gfx1250")
        self.cu = Mock(return_value=256)
        self.torch = NS(
            version=NS(hip="test"),
            device=lambda *_: self.device,
            cuda=NS(current_device=lambda: self.device.index),
        )
        self.config = NS(
            stage1_fused=True,
            stage2_fused=True,
            dispatch_wire="fp4",
            world_size=4,
            hidden_dim=5120,
            geometry=NS(inter_dim=2304),
            topk=6,
            experts_per_rank=96,
            recipe=NS(
                post_expert_norm=False,
                compute=NS(
                    activation="silu",
                    hidden_pad=0,
                    intermediate_pad=0,
                ),
            ),
        )
        self.use_dep4 = host(
            "transport.py",
            ["_use_dep4"],
            torch=self.torch,
            get_gfx_runtime_device=self.arch,
            get_cu_num_device=self.cu,
            ActivationType=NS(Silu="silu"),
        )._use_dep4

    def test_only_explicit_four_rank_recipes(self):
        cfg = self.config
        for profile in (None, "", "DEP4", "dep4 ", "tp4_c16", "1"):
            if profile is not None:
                os.environ[PROFILE] = profile
            self.assertFalse(self.use_dep4(cfg, self.device))
        self.arch.assert_not_called()
        os.environ[PROFILE] = "dep4"
        for topk, epr in ((6, 96), (3, 32)):
            cfg.topk, cfg.experts_per_rank = topk, epr
            self.assertTrue(self.use_dep4(cfg, self.device))
        self.arch.assert_called_with(2)
        self.cu.assert_called_with(2)
        for obj, name, value in (
            (cfg, "world_size", 8),
            (cfg, "world_size", 2),
            (cfg, "topk", 6),
            (cfg, "experts_per_rank", 96),
            (cfg, "hidden_dim", 7168),
            (cfg.geometry, "inter_dim", 2048),
            (cfg, "dispatch_wire", "fp8"),
            (cfg, "stage1_fused", False),
            (cfg, "stage2_fused", False),
            (cfg.recipe, "post_expert_norm", True),
            (cfg.recipe.compute, "hidden_pad", 32),
            (cfg.recipe.compute, "intermediate_pad", 128),
            (cfg.recipe.compute, "activation", "swiglu"),
            (self.torch.version, "hip", None),
        ):
            with self.subTest(name=name, value=value), patch.object(obj, name, value):
                self.assertFalse(self.use_dep4(cfg, self.device))
        for arch, cu in (("gfx950", 256), ("gfx1250-strict", 256), ("gfx1250", 128)):
            self.arch.return_value, self.cu.return_value = arch, cu
            self.assertFalse(self.use_dep4(cfg, self.device))

    def test_protocol_selected_before_preload_and_not_shared_between_instances(self):
        def dispatch(*_):
            fusion = NS(dep4_profile=False)
            return NS(fusion=fusion, build=lambda _: seen.append(fusion.dep4_profile))

        def stage(tag):
            return lambda *_: NS(
                needs_aggregated_reservation=False, build=lambda _: seen.append(tag)
            )

        seen = []
        init = host(
            "transport.py",
            ["__init__"],
            "_EpDispatcher",
            torch=self.torch,
            _stage_classes=lambda _: (dispatch, stage("standard")),
            _capabilities_for=lambda _: None,
            _arena_layout=lambda *_: None,
            _EpResources=lambda _: NS(allocate=lambda *_: None),
            SymmetricArena=lambda *_: None,
            _use_dep4=self.use_dep4,
            read_megakernel=lambda: os.getenv("AITER_MEGAKERNEL") == "1",
        ).__init__
        extension = NS(_FusedScatterCombine=stage("dep4"))
        instances = [NS(), NS(), NS()]
        with patch.dict(sys.modules, {"_scope.stages.combine_dep4": extension}):
            for instance, profile in zip(instances, ("", "dep4", "tp4_c16")):
                os.environ[PROFILE] = profile
                init(instance, self.config, None)
        with patch.dict(
            os.environ, {PROFILE: "dep4", "AITER_MEGAKERNEL": "1"}
        ), self.assertRaisesRegex(ValueError, "AITER_MEGAKERNEL"):
            init(NS(), self.config, None)
        self.assertEqual(seen, [False, "standard", True, "dep4", False, "standard"])
        self.assertEqual([x.dep4_profile for x in instances], [False, True, False])

    def test_default_forward_uses_original_event_order_and_moev2_keys(self):
        order, keys = [], set()
        self.torch.cuda.current_stream = lambda: NS(wait_event=order.append)
        forward = host(
            "mega_moe.py",
            ["forward"],
            "MegaMoEGfx1250",
            torch=self.torch,
            _CompactDispatch=type("Compact", (), {}),
        ).forward
        ep = NS(
            dep4_profile=False,
            _dispatch=object(),
            dispatch=lambda *_a, **_kw: NS(routing=object()),
            prepare=lambda *_: NS(scatter=None),
            combine=lambda *a, **kw: order.append(tuple(kw)),
        )
        mega = NS(
            accepts_shared_producer=False,
            _ep=ep,
            _moev2=lambda args: keys.update(args),
            _megakernel_for=lambda bound: None,
            _staged_routed_scale=lambda weights, scale, *_: (weights, scale),
            _check_inputs=lambda *_: None,
            _check_post_norm=lambda *_: None,
            _resolve_combine_quant=lambda _: 0,
            _compute=lambda *_a, **_kw: order.append("compute"),
        )
        kw = {"w1": None, "w2": None, "w1_scale": None, "w2_scale": None}
        os.environ.pop("AITER_DEP4_PHASE2", None)
        forward(mega, None, None, None, shared_add=object(), shared_ready="event", **kw)
        self.assertEqual(order, ["compute", "event", ("shared_add", "post_norm")])
        self.assertFalse(keys & {"shared_stream", "shared_ready_published", "args"})
        with self.assertRaises(ValueError):
            forward(mega, None, None, None, shared_add=lambda: None, **kw)

    def test_native_shared_experts_and_megakernel_dispatch(self):
        order = []
        self.torch.cuda.current_stream = lambda: NS(wait_event=order.append)
        methods = host(
            "mega_moe.py",
            ["forward", "_megakernel_for", "_staged_routed_scale"],
            "MegaMoEGfx1250",
            torch=self.torch,
            _CompactDispatch=type("Compact", (), {}),
        )
        hidden = NS(shape=(12, 5120), device=self.device)
        shared = NS(
            x=hidden, output=object(), forward=lambda *_: order.append("shared")
        )
        ep = NS(
            dep4_profile=False,
            _dispatch=object(),
            _combine=NS(scales_routed=True, adds_shared=True),
            dispatch=Mock(return_value=NS(routing=None)),
            prepare=lambda *_: NS(scatter=None),
            combine=Mock(),
            drop_pending_plan=lambda: order.append("drop"),
        )
        mega = NS(
            accepts_shared_producer=False,
            _ep=ep,
            _moev2=Mock(return_value=None),
            _check_inputs=lambda *_: None,
            _check_post_norm=lambda *_: None,
            _resolve_combine_quant=lambda _: 0,
            _compute=lambda *a, **kw: order.append("compute"),
            compute=NS(shared_gate_up=lambda: (0.0, False)),
            _situ_floats=(1.0, 1.0),
        )
        mega._megakernel_for = lambda bound: methods._megakernel_for(mega, bound)
        mega._staged_routed_scale = lambda *a: methods._staged_routed_scale(mega, *a)
        scale = NS(contiguous=lambda: "scale")
        weights = {"w1": None, "w2": None, "w1_scale": scale, "w2_scale": scale}
        methods.forward(
            mega, hidden, None, None, **weights, shared_experts=shared, routed_scale=2.0
        )
        self.assertEqual(order, ["compute", "shared"])
        ep.combine.assert_called_once_with(
            None, 0, None, shared_add=shared.output, post_norm=None, routed_scale=2.0
        )
        mk = NS(forward=Mock(side_effect=lambda *a, **kw: order.append("mk")))
        ep.megakernel_for = lambda bound: mk if bound == 48 else None
        methods.forward(
            mega,
            hidden,
            None,
            None,
            **weights,
            recv_token_bound=48,
            shared_ready="event",
            routed_scale=2.0
        )
        self.assertEqual(order[-3:], ["event", "drop", "mk"])
        self.assertEqual(mk.forward.call_args.kwargs["routed_scale"], 2.0)
        ep.dep4_profile = mega.accepts_shared_producer = True
        for extra in ({"shared_experts": shared}, {"routed_scale": 2.0}):
            with self.assertRaisesRegex(ValueError, "DEP4"):
                methods.forward(mega, hidden, None, None, **weights, **extra)
        ep.dispatch.assert_called_once()
        self.assertEqual(mega._moev2.call_count, 2)

    def test_mhc_slot_rejects_cross_device_and_non_target_arch(self):
        self.torch.bfloat16, self.torch.float32 = "bf16", "f32"
        tls = NS(slot=None)
        arm = host(
            "stages/combine_dep4.py",
            ["arm_combine_mhc_epilogue"],
            torch=self.torch,
            _T2A_TLS=tls,
            _CombineMhcEpilogueSlot=NS,
        ).arm_combine_mhc_epilogue

        def tensor(size, dtype="f32"):
            return NS(
                device=self.device,
                dtype=dtype,
                is_cuda=True,
                ndim=3,
                shape=(1, 4, 5120),
                numel=lambda: size,
                is_contiguous=lambda: True,
                data_ptr=lambda: 16,
            )

        pointers = [
            tensor(5120, "bf16"),
            tensor(20480, "bf16"),
            tensor(4),
            tensor(16),
            tensor(4),
        ]
        chip = NS(get_gfx_runtime_device=self.arch)
        with patch.dict(sys.modules, {"aiter.jit.utils.chip_info": chip}):
            self.assertIsNone(arm(2, *pointers))
            self.arch.assert_not_called()
            os.environ[PROFILE] = "dep4"
            self.arch.return_value = "gfx950"
            self.assertIsNone(arm(2, *pointers))
            self.arch.return_value = "gfx1250"
            for pointer in pointers:
                with patch.object(pointer, "device", NS(index=1)):
                    self.assertIsNone(arm(2, *pointers))
                    self.assertIsNone(tls.slot)
            slot = arm(2, *pointers)
            self.assertIs(slot, tls.slot)
            self.assertIs(slot.device, self.device)

    def test_s1f_preload_buckets_ignore_phase2_without_selected_recipe(self):
        methods = host(
            "s1f_ctl.py",
            ["_variant_tokens", "_dep4_phase2", "_dep4_row"],
            "_Stage1Fusion",
            _S1F_LOC_STATIC_MAX_TOKENS=128,
            _DEP4_S1F_ROWS={1: (16, 0, 0), 33: (16, 1, 0), 288: (32, 1, 0)},
        )
        variants = methods._variant_tokens
        fusion = NS(
            dep4_profile=False,
            d=NS(config=NS(max_tokens_per_rank=384, topk=6, experts_per_rank=96)),
            _dep4_phase2=lambda: methods._dep4_phase2(fusion),
            _dep4_row=lambda n: methods._dep4_row(fusion, n),
            _variant=lambda _: (1, 2),
        )
        self.assertEqual(variants(fusion), [0, 129])
        fusion.dep4_profile = True
        self.assertEqual(variants(fusion), [0, 1, 33, 129, 288])
        os.environ["AITER_DEP4_PHASE2"] = "0"
        self.assertEqual(variants(fusion), [0, 129])

    def test_compact_plan_compile_time_guards(self):
        # Check the real DSL branches, not just the mocked launcher below.
        tree = ast.parse((MEGA / "compact_plan.py").read_bytes())
        plan = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "compile_tdm_compact_plan"
        )
        defaults = dict(
            zip((a.arg for a in plan.args.kwonlyargs), plan.args.kw_defaults)
        )
        self.assertIs(ast.literal_eval(defaults["dep4_profile"]), False)

        def check_guard(statement, condition):
            target = ast.dump(ast.parse(statement).body[0])
            guards = [
                ast.dump(branch.test)
                for branch in ast.walk(plan)
                if isinstance(branch, ast.If) and ast.dump(branch.body[0]) == target
            ]
            self.assertEqual(guards, [ast.dump(ast.parse(condition, mode="eval").body)])

        check_guard("kernel_name += '_dep4'", "dep4_profile")
        check_guard(
            "base = buffer_load(rsrc_base, s, vec_width=1, dtype=T.i32)",
            "const_expr(write_tok_map or (dep4_profile and not stage_send))",
        )
        check_guard(
            "packed = arith.select(valid, packed, arith.constant(0))",
            "const_expr(dep4_profile)",
        )

    def test_compact_plan_uses_bound_profile_and_separate_launches(self):
        build = Mock(side_effect=lambda **kwargs: NS(**kwargs))
        plan = NS(
            compile_tdm_compact_plan=build,
            compact_plan_blocks=lambda n: 2,
            compact_plan_waves=lambda **kw: 4,
        )
        self.torch.cuda.is_current_stream_capturing = lambda: False
        select = host(
            "stages/dispatch_compact.py",
            ["_plan_for"],
            "_CompactDispatch",
            torch=self.torch,
            _preload_compiled=Mock(),
        )._plan_for
        select.__globals__["__package__"] = "_scope.stages"
        fusion = NS(
            enabled=True,
            step_off=lambda: False,
            plan_mode=lambda _: True,
            dep4_profile=False,
        )
        dispatch = NS(
            fusion=fusion,
            config=NS(rank=0, world_size=4, experts_per_rank=96, topk=6),
            compact=NS(cap=8192, max_routes=16384, hist_stride=512),
            res=NS(arena=NS(offset=lambda _: 0)),
            _plan_waves_for=lambda _: 4,
            _plan_launches={},
            _plan_args=lambda *a, **kw: (),
        )
        with patch.dict(
            sys.modules,
            {
                "_scope.compact_plan": plan,
                "_scope.s1f_stage1": NS(s1f_flag_m=lambda m: m),
            },
        ):
            os.environ[PROFILE] = "dep4"
            stock = select(dispatch, 32, 0, 768, tok_map=False)
            self.assertNotIn("dep4_profile", vars(stock))
            fusion.dep4_profile = True
            os.environ.pop(PROFILE)
            flash = select(dispatch, 32, 0, 768, tok_map=False)
            self.assertTrue(flash.dep4_profile)
            self.assertIsNot(stock, flash)
            self.assertIs(select(dispatch, 32, 0, 768, tok_map=False), flash)
            fusion.dep4_profile = False
            self.assertIs(select(dispatch, 32, 0, 768, tok_map=False), stock)
            self.assertEqual(build.call_count, 2)

    def test_decode_scope_requires_active_request(self):
        scope = host(
            "stages/combine_dep4.py", ["_in_dep4_decode_scope"]
        )._in_dep4_decode_scope
        active = Mock(return_value=False)
        with patch.dict(sys.modules, {"aiter.ops.flydsl": NS(dep4=NS(active=active))}):
            self.assertFalse(scope())
            active.assert_not_called()
            os.environ[PROFILE] = "dep4"
            self.assertFalse(scope())
            active.return_value = True
            self.assertTrue(scope())
            for phase in ("", "0", "true", "off"):
                os.environ["AITER_DEP4_PHASE2"] = phase
                self.assertFalse(scope())


if __name__ == "__main__":
    unittest.main()
