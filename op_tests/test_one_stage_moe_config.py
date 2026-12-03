# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU-only validation of the one-stage MoE launch contract.

Run directly with Python: importing aiter's package would require torch/ROCm,
so load the dependency-free configuration module by path instead.
"""

import ast
import bisect
import copy
import dataclasses
import importlib.util
import pathlib
import random
import sys
import types
import unittest

_CONFIG_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "aiter/ops/flydsl/kernels/one_stage_moe_gfx1250/config.py"
)
_SPEC = importlib.util.spec_from_file_location("one_stage_moe_config_cpu", _CONFIG_PATH)
config_module = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = config_module
_SPEC.loader.exec_module(config_module)


class OneStageMoeConfigTest(unittest.TestCase):
    """Configurations must reject unsafe geometry without rejecting TG tails."""

    def setUp(self):
        self.config = config_module.OneStageMoeConfig(
            hidden=3072, intermediate=1024, experts=3, cluster_size=8
        )

    def test_cluster_tail_is_legal(self):
        # Stage2 has 12 N tiles: rejecting 12 % 8 would reintroduce the
        # multicast restriction this independent-cluster design removes.
        self.assertEqual(self.config.n_tiles, (8, 12))

    def test_tgs_without_any_stage2_tile_are_legal(self):
        config = dataclasses.replace(self.config, hidden=1024)
        self.assertEqual(config.n_tiles, (8, 4))
        self.assertLess(config.n_tiles[1], config.cluster_size)

    def test_gate_up_width_defines_stage1_alignment(self):
        config = dataclasses.replace(self.config, intermediate=1536)
        self.assertEqual(config.n_tiles, (12, 12))
        config = dataclasses.replace(self.config, intermediate=512)
        self.assertEqual(config.n_tiles, (4, 12))

    def test_two_four_tg_clusters_can_process_independent_work(self):
        config = dataclasses.replace(self.config, cluster_size=4, persistent_clusters=2)
        self.assertEqual(config.persistent_clusters * config.cluster_size, 8)
        self.assertEqual(config.n_tiles[1] // config.cluster_size, 3)

    def test_mismatched_m_ownership_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "same M tile"):
            dataclasses.replace(self.config, stage2=config_module.GemmTile(tile_m=128))

    def test_partial_n_tile_is_rejected_but_cluster_tail_is_not(self):
        with self.assertRaisesRegex(ValueError, "stage1 N"):
            dataclasses.replace(self.config, stage1=config_module.GemmTile(tile_n=768))
        with self.assertRaisesRegex(ValueError, "stage2 N"):
            dataclasses.replace(self.config, stage2=config_module.GemmTile(tile_n=1280))

    def test_layout_and_wave_ownership_constraints(self):
        for changes in (
            {"tile_m": 17},
            {"tile_n": 128},
            {"tile_k": 64},
            {"m_warp": 1, "n_warp": 8},
            {"num_buffers": 0},
            {"waves_per_tensor": 3},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                config_module.GemmTile(**changes)

    def test_invalid_launch_configuration(self):
        for changes in (
            {"hidden": 1536},
            {"intermediate": 0},
            {"experts": 0},
            {"cluster_size": 3},
            {"persistent_clusters": -1},
            {"activation": 0},
            {"a_preshuffled": True, "a_is_fp4": False},
            {"bias1_mode": 4},
            {"tdm_b_th": 7},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dataclasses.replace(self.config, **changes)

    def test_distinct_stage_layouts_keep_same_tg_size(self):
        stage2 = config_module.GemmTile(m_warp=2, n_warp=2)
        config = dataclasses.replace(self.config, stage2=stage2)
        self.assertEqual(config.stage1.wmma_rep, 4)
        self.assertEqual(config.stage2.wmma_rep, 2)

    def test_codegen_changes_have_distinct_cache_keys(self):
        variants = (
            self.config,
            dataclasses.replace(self.config, cluster_size=4),
            dataclasses.replace(self.config, persistent_clusters=2),
            dataclasses.replace(self.config, a_preshuffled=True),
            dataclasses.replace(self.config, a_is_fp4=False),
            dataclasses.replace(self.config, activation=3),
            dataclasses.replace(self.config, bias1_mode=2),
            dataclasses.replace(self.config, stage2=config_module.GemmTile(tile_k=256)),
        )
        cache = {config: index for index, config in enumerate(variants)}
        self.assertEqual(len(cache), len(variants))
        self.assertEqual(cache[dataclasses.replace(self.config)], 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.config.cluster_size = 4


class _ScheduleLowering(ast.NodeTransformer):
    """Interpret the actual kernel's scheduling control flow on a CPU.

    Replace data movement/compute with events and translate DSL scalar selects
    to Python conditionals. This checks ownership and barrier participation,
    not GPU code generation or the hardware memory model.
    """

    def visit_Attribute(self, node):
        if ast.unparse(node) == "fx.block_idx.x":
            return ast.copy_location(ast.Name(id="block_index", ctx=ast.Load()), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "select":
            return ast.copy_location(
                ast.IfExp(
                    test=self.visit(node.func.value),
                    body=self.visit(node.args[0]),
                    orelse=self.visit(node.args[1]),
                ),
                node,
            )
        return self.generic_visit(node)

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call):
            call = node.value
            name = ast.unparse(call.func)
            if name in ("gemm1", "gemm2"):
                # Read the arguments of the production call, rather than
                # maintaining another implementation of the tile scheduler.
                fields = [ast.Constant(name), *copy.deepcopy(call.args[-2:])]
                fields.append(ast.parse("meta_holder[0]", mode="eval").body)
            elif name in (
                "cluster.cluster_barrier",
                "tdm_ops.tensor_wait",
                "rocdl.s_wait_storecnt",
                "comm.fence_agent_release",
                "comm.fence_agent_acquire",
            ):
                fields = [ast.Constant(name)]
            else:
                return self.generic_visit(node)
            return ast.copy_location(
                ast.Expr(value=ast.Yield(value=ast.Tuple(elts=fields, ctx=ast.Load()))),
                node,
            )
        return self.generic_visit(node)


def _schedule_generators(config, ends, capacity):
    """Build one event generator per TG from the production kernel AST."""
    source = ast.parse(_CONFIG_PATH.with_name("kernel.py").read_text(encoding="utf-8"))
    kernel = copy.deepcopy(
        next(
            node
            for node in ast.walk(source)
            if isinstance(node, ast.FunctionDef) and node.name == "kernel"
        )
    )
    kernel.decorator_list = []
    kernel.returns = None
    # All pointer arguments not referenced by scheduling are removed with the
    # GEMM call. Keep the actual loops, expert bisect, and barrier placement.
    kernel.args = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg=name) for name in ("block_index", "psum", "capacity")],
        kwonlyargs=[],
        kw_defaults=[],
        defaults=[],
    )
    kernel = _ScheduleLowering().visit(kernel)
    fx = types.SimpleNamespace(
        Int32=int,
        recast_iter=lambda dtype, ptr: ptr,
        SharedAllocator=lambda **kwargs: types.SimpleNamespace(
            allocate=lambda *args: types.SimpleNamespace(_ptr=None)
        ),
    )
    import math

    namespace = {
        "fx": fx,
        "config": config,
        "cluster_size": config.cluster_size,
        "tile_m": config.stage1.tile_m,
        "n_tiles1": config.n_tiles[0],
        "n_tiles2": config.n_tiles[1],
        "arena_bytes": 0,
        "lds_holder": [None],
        "const_expr": bool,
        "range_constexpr": range,
        "math": math,
    }
    module = ast.fix_missing_locations(ast.Module(body=[kernel], type_ignores=[]))
    # Execute only the checked-in scheduler AST; there is no external input.
    exec(  # noqa: S102
        compile(module, str(_CONFIG_PATH.with_name("kernel.py")), "exec"), namespace
    )
    clusters = config.persistent_clusters or capacity // config.stage1.tile_m
    # Holders stand for compile-time SSA bindings. Give each interpreted TG
    # its own holder, as the generated kernel gives each TG its own registers.
    generators = []
    for block in range(clusters * config.cluster_size):
        local = dict(namespace, meta_holder=[None], lds_holder=[None])
        function = types.FunctionType(namespace["kernel"].__code__, local)
        generators.append(function(block, ends, capacity))
    return generators


class OneStageMoeScheduleTest(unittest.TestCase):
    """Check producer completeness under arbitrary progress of cluster peers."""

    def test_schedule_ownership_and_progress(self):
        cases = 0
        for cluster_size in (4, 8):
            for pool in (0, 1, 2, 7):
                for hidden, inter, bn1, bn2 in (
                    (3072, 1536, 256, 256),  # Both stages: 12 tiles on eight TGs.
                    (1024, 512, 512, 512),  # TGs idle for an entire stage.
                    (4096, 3072, 256, 512),  # Different stage tile counts.
                ):
                    for ends in ([0, 0, 0, 0], [3, 64, 129, 192], [1, 64, 265, 320]):
                        config = config_module.OneStageMoeConfig(
                            hidden=hidden,
                            intermediate=inter,
                            experts=4,
                            cluster_size=cluster_size,
                            persistent_clusters=pool,
                            stage1=config_module.GemmTile(tile_n=bn1),
                            stage2=config_module.GemmTile(tile_n=bn2),
                        )
                        with self.subTest(config=config, ends=ends):
                            self._check_schedule(config, ends, seed=cases)
                        cases += 1
        self.assertEqual(cases, 72)

    def _check_schedule(self, config, ends, seed):
        capacity = 384  # Includes allocated clusters with no live work.
        generators = _schedule_generators(config, ends, capacity)
        runnable = set(range(len(generators)))
        waiting = {}
        produced = set()
        consumed = set()
        histories = [[] for _ in generators]
        rng = random.Random(seed)
        while runnable:
            block = rng.choice(sorted(runnable))
            try:
                event = next(generators[block])
            except StopIteration:
                runnable.remove(block)
                continue
            history = histories[block]
            kind = event[0]
            if kind in ("gemm1", "gemm2"):
                _, m_tile, n_tile, (expert, rows) = event
                row = m_tile * config.stage1.tile_m
                self.assertEqual(expert, bisect.bisect_right(ends, row))
                self.assertEqual(rows, min(config.stage1.tile_m, ends[expert] - row))
                tiles = produced if kind == "gemm1" else consumed
                self.assertNotIn((m_tile, n_tile), tiles)
                if kind == "gemm2":
                    self.assertTrue(
                        all((m_tile, n) in produced for n in range(config.n_tiles[0])),
                        "stage2 read before all stage1 N tiles were published",
                    )
                    self.assertIn("comm.fence_agent_acquire", history)
                tiles.add((m_tile, n_tile))
            elif kind == "cluster.cluster_barrier":
                # Every stage1 boundary must follow both completion waits and
                # the publication fence. Persistent end-of-stage2 barriers
                # have GEMM2/acquire as their preceding event instead.
                if history and history[-1] == "comm.fence_agent_release":
                    self.assertEqual(
                        history[-3:],
                        [
                            "tdm_ops.tensor_wait",
                            "rocdl.s_wait_storecnt",
                            "comm.fence_agent_release",
                        ],
                    )
                cluster_id = block // config.cluster_size
                peers = waiting.setdefault(cluster_id, set())
                peers.add(block)
                runnable.remove(block)
                if len(peers) == config.cluster_size:
                    runnable.update(peers)
                    del waiting[cluster_id]
            history.append(kind)
        self.assertFalse(waiting, "cluster peers diverged or exited before a barrier")
        live_tiles = (ends[-1] + config.stage1.tile_m - 1) // config.stage1.tile_m
        self.assertEqual(
            produced,
            {(m, n) for m in range(live_tiles) for n in range(config.n_tiles[0])},
        )
        self.assertEqual(
            consumed,
            {(m, n) for m in range(live_tiles) for n in range(config.n_tiles[1])},
        )


if __name__ == "__main__":
    unittest.main()
