# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU-only validation of the one-stage MoE launch contract.

Run directly with Python: importing aiter's package would require torch/ROCm,
so load the dependency-free configuration module by path instead.
"""

import ast
import bisect
import contextlib
import copy
import dataclasses
import functools
import hashlib
import importlib.util
import math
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
    """Configurations reject unsafe geometry independently of worker count."""

    def setUp(self):
        self.config = config_module.OneStageMoeConfig(
            hidden=3072, intermediate=1024, experts=3, workers=8
        )

    def test_flash_ep4_shape(self):
        tile = config_module.GemmTile(tile_m=32)
        config = config_module.OneStageMoeConfig(
            hidden=5120, intermediate=2304, experts=96, stage1=tile, stage2=tile
        )
        self.assertEqual(config.n_tiles, (18, 20))

    def test_worker_count_does_not_constrain_n_tiles(self):
        self.assertEqual(self.config.n_tiles, (8, 12))
        config = dataclasses.replace(self.config, hidden=1024, workers=7)
        self.assertEqual(config.n_tiles, (8, 4))

    def test_gate_up_width_defines_stage1_alignment(self):
        config = dataclasses.replace(self.config, intermediate=1536)
        self.assertEqual(config.n_tiles, (12, 12))
        config = dataclasses.replace(self.config, intermediate=512)
        self.assertEqual(config.n_tiles, (4, 12))

    def test_workspace_capacity_and_static_task_overflow(self):
        self.assertEqual(self.config.workspace_words(384, 256), 6 * 32)
        for capacity, workers in ((0, 1), (65, 1), (64, 0), (64, 2**31)):
            with self.subTest(capacity=capacity, workers=workers), self.assertRaises(
                ValueError
            ):
                self.config.workspace_words(capacity, workers)
        with self.assertRaisesRegex(ValueError, "int32"):
            self.config.workspace_words(2**31, 1)
        wide = dataclasses.replace(self.config, hidden=1024 * 1024)
        with self.assertRaisesRegex(ValueError, "int32"):
            wide.workspace_words(64 * 1024 * 1024, 1)

    def test_bytemap_reserves_one_byte_per_producer(self):
        for n_tiles in (8, 128, 130, 256):
            config = dataclasses.replace(self.config, intermediate=n_tiles * 128)
            stride = ((n_tiles + 127) // 128) * 128
            self.assertEqual(config.completion_stride_bytes, stride)
            self.assertEqual(config.workspace_words(384, 256) * 4, 6 * stride)

    def test_mismatched_m_ownership_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "same M tile"):
            dataclasses.replace(self.config, stage2=config_module.GemmTile(tile_m=128))

    def test_partial_n_tile_is_rejected(self):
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
            {"hidden": 1664},
            {"intermediate": 0},
            {"experts": 0},
            {"workers": -1},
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
            dataclasses.replace(self.config, workers=4),
            dataclasses.replace(self.config, workers=2),
            dataclasses.replace(self.config, a_preshuffled=True),
            dataclasses.replace(self.config, a_is_fp4=False),
            dataclasses.replace(self.config, activation=3),
            dataclasses.replace(self.config, bias1_mode=2),
            dataclasses.replace(self.config, tdm_as_in_prologue=True),
            dataclasses.replace(self.config, overlap_output_store=True),
            dataclasses.replace(self.config, stage2=config_module.GemmTile(tile_k=256)),
        )
        cache = {config: index for index, config in enumerate(variants)}
        self.assertEqual(len(cache), len(variants))
        self.assertEqual(cache[dataclasses.replace(self.config)], 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.config.workers = 4


class OneStageEpConfigTest(unittest.TestCase):
    """Local token counts size work but never select the collective protocol."""

    def config(self, tokens=128, experts=1):
        return config_module.OneStageEpConfig(
            arena_handle=4096,
            combine_input_offset=256,
            barrier_offset=0,
            slot_stride_bytes=16384,
            destination_stride=8192 * 6,
            rank=0,
            world_size=4,
            topk=6,
            token_count=tokens,
            shared_up=(tokens, 4608, 5120, 64, 128, 128, 3, experts),
            shared_down=(tokens, 5120, 2304, 64, 128, 128, 3, experts),
        )

    def test_multiple_shared_experts_and_partial_m(self):
        ep = self.config(tokens=65, experts=2)
        self.assertEqual(ep.shared_task_counts, (144, 160))
        self.assertEqual(ep.workspace_words(512), 512 + 1 + 144 + 160)

    def test_coordinator_cannot_be_the_only_worker(self):
        with self.assertRaisesRegex(ValueError, "coordinator"):
            self.config().workspace_words(1)

    def test_collective_geometry_is_independent_of_local_tokens(self):
        a, b = self.config(tokens=64), self.config(tokens=513)
        for field in (
            "arena_handle",
            "combine_input_offset",
            "barrier_offset",
            "slot_stride_bytes",
            "destination_stride",
            "world_size",
        ):
            self.assertEqual(getattr(a, field), getattr(b, field))
        self.assertNotEqual(a.shared_task_counts, b.shared_task_counts)

    def test_shared_stages_must_agree(self):
        ep = self.config()
        for down in (
            (),
            (129, 5120, 2304, 64, 128, 128, 3, 1),
            (128, 5120, 2304, 32, 128, 128, 3, 1),
            (128, 5120, 2304, 64, 128, 128, 3, 2),
        ):
            with self.subTest(down=down), self.assertRaises(ValueError):
                dataclasses.replace(ep, shared_down=down)


class OneStageLauncherCacheTest(unittest.TestCase):
    """Exercise production closures using the pinned compiler's scalar rule."""

    def setUp(self):
        source = ast.parse(
            (_CONFIG_PATH.parent / "kernel.py").read_text(encoding="utf-8")
        )
        factory = next(
            node
            for node in source.body
            if isinstance(node, ast.FunctionDef) and node.name == "make_one_stage_moe"
        )

        def jit(function):
            function.compile_hints = {}
            return function

        namespace = {
            "functools": functools,
            "hashlib": hashlib,
            "flyc": types.SimpleNamespace(jit=jit),
            "fx": types.SimpleNamespace(
                Pointer=object, Int32=int, Float32=float, Stream=object
            ),
            "OneStageMoeConfig": config_module.OneStageMoeConfig,
            "launch_gemm_a8w4_tdm": types.SimpleNamespace(compile_hints={}),
        }
        module = ast.Module(body=[factory], type_ignores=[])
        exec(compile(module, "kernel.py", "exec"), namespace)  # noqa: S102
        self.factory = namespace["make_one_stage_moe"]

    def closure_key(self, function):
        fields = []
        for name, cell in zip(function.__code__.co_freevars, function.__closure__):
            value = cell.cell_contents
            if isinstance(value, (int, float, bool, str, tuple, type(None))):
                fields.append((name, value))
            elif isinstance(value, types.FunctionType):
                fields.append((name, self.closure_key(value)))
        return tuple(fields)

    def test_rank_arena_shared_and_geometry_isolate_compiled_artifacts(self):
        config = config_module.OneStageMoeConfig(5120, 2304, 96)
        ep = OneStageEpConfigTest().config()
        variants = (
            ep,
            dataclasses.replace(ep, rank=1),
            dataclasses.replace(ep, arena_handle=8192),
            dataclasses.replace(ep, shared_up=(), shared_down=()),
            OneStageEpConfigTest().config(tokens=65),
            OneStageEpConfigTest().config(experts=2),
        )
        keys = {self.closure_key(self.factory(config, variant)) for variant in variants}
        self.assertEqual(len(keys), len(variants))

    def test_standalone_codegen_options_isolate_compiled_artifacts(self):
        config = config_module.OneStageMoeConfig(5120, 2304, 96)
        variants = (
            config,
            dataclasses.replace(config, activation=2),
            dataclasses.replace(config, bias1_mode=1),
            dataclasses.replace(config, a_is_fp4=False),
            dataclasses.replace(config, stage1=config_module.GemmTile(tile_k=256)),
        )
        keys = {self.closure_key(self.factory(variant)) for variant in variants}
        self.assertEqual(len(keys), len(variants))


# Model every polling lane plus one representative of each other wave.
_THREAD_INDICES = (*range(32), 32, 64, 96)
_PARTICIPANTS = len(_THREAD_INDICES)


class _ScheduleLowering(ast.NodeTransformer):
    """Turn the production scheduler into per-thread CPU event generators."""

    def visit_If(self, node):
        if ast.unparse(node.test) == "const_expr(shared_mainloop)":
            self.in_shared_mainloop = True
            node.body = [
                item for stmt in node.body for item in self._visit_statements(stmt)
            ]
            self.in_shared_mainloop = False
            node.orelse = [
                item for stmt in node.orelse for item in self._visit_statements(stmt)
            ]
            return node
        return self.generic_visit(node)

    def _visit_statements(self, node):
        result = self.visit(node)
        return result if isinstance(result, list) else [result]

    def visit_Attribute(self, node):
        if ast.unparse(node) == "fx.thread_idx.x":
            return ast.copy_location(ast.Name(id="thread_index", ctx=ast.Load()), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        name = ast.unparse(node.func)
        if name == "rocdl.readfirstlane":
            return self.visit(node.args[1])
        if name in ("fx.generic_load", "fx.generic_store"):
            fields = [ast.Constant(name), *copy.deepcopy(node.args)]
            fields.extend(copy.deepcopy(kw.value) for kw in node.keywords)
            # dtype is only a type annotation in this simulation.
            fields = [
                field
                for field in fields
                if ast.unparse(field) not in ("fx.Int32", "fx.Int8")
            ]
            return ast.copy_location(
                ast.Yield(value=ast.Tuple(elts=fields, ctx=ast.Load())), node
            )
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
            if name in ("set_stage_meta", "set_before_issue"):
                return ast.copy_location(ast.Pass(), node)
            if name == "set_tile_meta":
                return ast.copy_location(
                    ast.Assign(
                        targets=[ast.parse("meta_holder[0] = None").body[0].targets[0]],
                        value=ast.Tuple(elts=copy.deepcopy(call.args), ctx=ast.Load()),
                    ),
                    node,
                )
            if name in ("finish_task", "prepare_task"):
                return ast.copy_location(
                    ast.Expr(value=ast.YieldFrom(value=self.generic_visit(call))), node
                )
            if name in ("gemm1", "gemm2"):
                shared = getattr(self, "in_shared_mainloop", False)
                kind = (
                    ast.parse("'gemm1' if first else 'gemm2'", mode="eval").body
                    if shared
                    else ast.Constant(name)
                )
                fields = [kind, *copy.deepcopy(call.args[-2:])]
                fields.append(ast.parse("meta_holder[0]", mode="eval").body)
                # The deferred body calls prepare_task before its first input
                # load and leaves output completion to the next task or exit.
                body_event = ast.Expr(
                    value=ast.Yield(value=ast.Tuple(elts=fields, ctx=ast.Load()))
                )
                completion = [
                    ast.Expr(
                        value=ast.Yield(
                            value=ast.Tuple(elts=[ast.Constant(event)], ctx=ast.Load())
                        )
                    )
                    for event in (
                        "rocdl.s_wait_storecnt",
                        "tdm_ops.tensor_wait",
                        "workgroup_barrier",
                    )
                ]
                overlap = ast.parse("config.overlap_output_store", mode="eval").body
                return [
                    ast.If(
                        test=overlap,
                        body=[
                            ast.Expr(
                                value=ast.YieldFrom(
                                    value=ast.parse(
                                        "prepare_task(ticket, m_tile)", mode="eval"
                                    ).body
                                )
                            )
                        ],
                        orelse=[],
                    ),
                    body_event,
                    ast.If(
                        test=ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(overlap)),
                        body=completion,
                        orelse=[],
                    ),
                ]
            elif name in (
                "workgroup_barrier",
                "tdm_ops.tensor_wait",
                "rocdl.s_wait_storecnt",
                "rocdl.s_sleep",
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
    """Interpret actual control flow with independent polling lanes and waves."""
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
    kernel.args = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg=name) for name in ("thread_index", "psum", "capacity")],
        kwonlyargs=[],
        kw_defaults=[],
        defaults=[],
    )
    kernel = _ScheduleLowering().visit(kernel)
    fx = types.SimpleNamespace(
        Int32=int,
        Int64=int,
        Int8=int,
        recast_iter=lambda dtype, ptr: ptr,
        AtomicOrdering=types.SimpleNamespace(
            Monotonic="monotonic", Release="release", Acquire="acquire"
        ),
    )
    namespace = {
        "fx": fx,
        "config": config,
        "tile_m": config.stage1.tile_m,
        "n_tiles1": config.n_tiles[0],
        "n_tiles2": config.n_tiles[1],
        "arena_bytes": 0,
        "block": 128,
        "completion_ptr": lambda workspace, m, n: (
            m * config.completion_stride_bytes + n
        ),
        "range_constexpr": range,
        "const_expr": bool,
        "shared_mainloop": eval(
            compile(
                ast.Expression(
                    next(
                        node.value
                        for node in ast.walk(source)
                        if isinstance(node, ast.Assign)
                        and any(
                            isinstance(t, ast.Name) and t.id == "shared_mainloop"
                            for t in node.targets
                        )
                    )
                ),
                "<shared_mainloop>",
                "eval",
            ),
            {"config": config, "ep": None},
        ),
        "math": math,
        "workspace": None,
        "ep": None,
        "ep_rowmap": None,
        "workers": config.workers,
        "rocdl": types.SimpleNamespace(SyncScope=types.SimpleNamespace(Agent="agent")),
    }
    module = ast.fix_missing_locations(ast.Module(body=[kernel], type_ignores=[]))
    # Only checked-in scheduling code is executed; no external input is used.
    exec(  # noqa: S102
        compile(module, str(_CONFIG_PATH.with_name("kernel.py")), "exec"), namespace
    )
    generators = []
    for block in range(config.workers):
        arena = [None]
        local_fx = copy.copy(fx)
        local_fx.block_idx = types.SimpleNamespace(x=block)
        local_fx.SharedAllocator = lambda arena=arena, **kwargs: types.SimpleNamespace(
            allocate=lambda *args: types.SimpleNamespace(_ptr=arena)
        )
        for thread_index in _THREAD_INDICES:
            local = dict(
                namespace,
                fx=local_fx,
                meta_holder=[None],
                lds_holder=[None],
                stage_holder=[None],
            )
            function = types.FunctionType(namespace["kernel"].__code__, local)
            generators.append(function(thread_index, ends, capacity))
    return generators


class OneStageMoeScheduleTest(unittest.TestCase):
    """Model static ownership, completion bytes, and independently advancing waves."""

    def test_schedule_ownership_and_progress(self):
        cases = 0
        for workers, residency in ((1, 1), (7, 7), (32, 32), (64, 64)):
            for hidden, inter, bn1, bn2 in (
                (3072, 1536, 256, 256),
                (1024, 512, 512, 512),
                (4096, 3072, 256, 512),
            ):
                for ends in ([0, 0, 0, 0], [0, 64, 64, 129], [64, 192, 192, 265]):
                    config = config_module.OneStageMoeConfig(
                        hidden=hidden,
                        intermediate=inter,
                        experts=4,
                        workers=workers,
                        stage1=config_module.GemmTile(tile_n=bn1),
                        stage2=config_module.GemmTile(tile_n=bn2),
                    )
                    with self.subTest(config=config, ends=ends, residency=residency):
                        self._check_schedule(config, ends, residency, seed=cases)
                    cases += 1
        self.assertEqual(cases, 36)

    def test_deferred_completion_before_polling_and_exit(self):
        # Cover empty work, idle workers, producer-only workers, and the
        # producer-to-consumer transition with independently advancing waves.
        for workers in (1, 7, 64):
            for ends in ([0, 0, 0, 0], [0, 64, 64, 129]):
                config = config_module.OneStageMoeConfig(
                    hidden=512,
                    intermediate=256,
                    experts=4,
                    workers=workers,
                    overlap_output_store=True,
                )
                with self.subTest(workers=workers, ends=ends):
                    self._check_schedule(config, ends, workers, seed=workers)

    def test_32_experts_384_producers(self):
        config = config_module.OneStageMoeConfig(
            hidden=2048,
            intermediate=1536,
            experts=32,
            workers=256,
        )
        self._check_schedule(config, [64 * (i + 1) for i in range(32)], 256, seed=72)

    def test_bytemap_spans_poll_batches_and_cache_lines(self):
        for n_tiles in (40, 130):
            config = config_module.OneStageMoeConfig(
                hidden=1024,
                intermediate=n_tiles * 128,
                experts=1,
                workers=7,
            )
            with self.subTest(n_tiles=n_tiles):
                self._check_schedule(config, [17], 7, seed=n_tiles)

    def test_oversubscribed_static_pool_can_deadlock(self):
        config = config_module.OneStageMoeConfig(
            hidden=256, intermediate=256, experts=1, workers=2
        )
        with self.assertRaisesRegex(AssertionError, "deadlock"):
            self._check_schedule(config, [64], 1, seed=1)

    def _check_schedule(self, config, ends, residency, seed):
        capacity = max(384, (ends[-1] + 63) // 64 * 64)
        generators = _schedule_generators(config, ends, capacity)
        rng = random.Random(seed)
        pending = list(range(config.workers))
        rng.shuffle(pending)  # No block-index launch-order assumption.
        runnable, resident, finished = set(), set(), set()
        barriers, sleepers, poll_rows, replies = {}, {}, {}, {}
        histories = [[] for _ in generators]
        wave_tasks = {}
        writer_completion = {}
        produced, consumed, published = set(), set(), set()
        counters = [0] * (4 * config.workspace_words(capacity, config.workers))
        live_tiles = (ends[-1] + 63) // 64
        producer_count = live_tiles * config.n_tiles[0]
        iterations = 0
        while pending or resident:
            while pending and len(resident) < residency:
                block = pending.pop()
                resident.add(block)
                runnable.update(
                    range(block * _PARTICIPANTS, block * _PARTICIPANTS + _PARTICIPANTS)
                )
            self.assertTrue(
                runnable, "deadlock: resident consumers or divergent barriers"
            )
            iterations += 1
            self.assertLess(iterations, 2000000, "scheduler failed to terminate")
            wave = rng.choice(sorted(runnable))
            block = wave // _PARTICIPANTS
            try:
                event = generators[wave].send(replies.pop(wave, None))
            except StopIteration:
                runnable.remove(wave)
                finished.add(wave)
                if all(
                    peer in finished
                    for peer in range(
                        block * _PARTICIPANTS, block * _PARTICIPANTS + _PARTICIPANTS
                    )
                ):
                    resident.remove(block)
                continue
            kind = event[0]
            history = histories[wave]
            if kind in ("gemm1", "gemm2"):
                _, m_tile, n_tile, (expert, rows) = event
                row = m_tile * 64
                self.assertEqual(expert, bisect.bisect_right(ends, row))
                self.assertEqual(rows, min(64, ends[expert] - row))
                task = (
                    m_tile * config.n_tiles[0] + n_tile
                    if kind == "gemm1"
                    else producer_count + m_tile * config.n_tiles[1] + n_tile
                )
                self.assertEqual(task % config.workers, block)
                tiles = produced if kind == "gemm1" else consumed
                key = (m_tile, n_tile, wave % _PARTICIPANTS)
                self.assertNotIn(key, tiles)
                if kind == "gemm2":
                    self.assertEqual(
                        counters[
                            m_tile
                            * config.completion_stride_bytes : m_tile
                            * config.completion_stride_bytes
                            + config.n_tiles[0]
                        ],
                        [1] * config.n_tiles[0],
                    )
                    self.assertEqual(history[-1:], ["workgroup_barrier"])
                    self.assertTrue(
                        all((m_tile, n) in published for n in range(config.n_tiles[0]))
                    )
                wave_tasks[wave] = (m_tile, n_tile)
                tiles.add(key)
            elif kind == "fx.generic_store":
                _, word, value, ordering, scope = event
                self.assertEqual(
                    wave % _PARTICIPANTS, 0, "only thread zero may publish"
                )
                self.assertEqual((value, ordering, scope), (1, "monotonic", "agent"))
                m_tile, n_tile = wave_tasks[wave]
                self.assertEqual(word, m_tile * config.completion_stride_bytes + n_tile)
                self.assertEqual(counters[word], 0, "each byte has a single writer")
                self.assertNotIn((m_tile, n_tile), published)
                for peer in range(
                    block * _PARTICIPANTS, block * _PARTICIPANTS + _PARTICIPANTS
                ):
                    self.assertEqual(
                        writer_completion[(m_tile, n_tile, peer)],
                        [
                            "rocdl.s_wait_storecnt",
                            "tdm_ops.tensor_wait",
                            "workgroup_barrier",
                        ],
                    )
                published.add((m_tile, n_tile))
                counters[word] = value
                for sleeper, waiting_word in list(sleepers.items()):
                    if waiting_word == word:
                        runnable.add(sleeper)
                        del sleepers[sleeper]
            elif kind == "fx.generic_load":
                _, word, ordering, scope, volatile = event
                self.assertEqual(
                    (ordering, scope, volatile), ("monotonic", "agent", True)
                )
                poll_rows[wave] = (word, counters[word])
                replies[wave] = counters[word]
            elif kind == "rocdl.s_sleep":
                word, observed = poll_rows[wave]
                # Do not lose a publication occurring between load and sleep.
                if counters[word] == observed:
                    sleepers[wave] = word
                    runnable.remove(wave)
            elif kind == "workgroup_barrier":
                if history and history[-1] == "tdm_ops.tensor_wait":
                    m_tile, n_tile = wave_tasks[wave]
                    writer_completion[(m_tile, n_tile, wave)] = history[-2:] + [kind]
                waiting = barriers.setdefault(block, set())
                waiting.add(wave)
                runnable.remove(wave)
                if len(waiting) == _PARTICIPANTS:
                    runnable.update(waiting)
                    del barriers[block]
            history.append(kind)
        self.assertFalse(barriers)
        self.assertFalse(sleepers)
        self.assertEqual(
            published,
            {(m, n) for m in range(live_tiles) for n in range(config.n_tiles[0])},
        )
        for tiles, count in (
            (produced, config.n_tiles[0]),
            (consumed, config.n_tiles[1]),
        ):
            self.assertEqual(
                tiles,
                {
                    (m, n, w)
                    for m in range(live_tiles)
                    for n in range(count)
                    for w in range(_PARTICIPANTS)
                },
            )
        expected = [0] * len(counters)
        for m_tile, n_tile in published:
            expected[m_tile * config.completion_stride_bytes + n_tile] = 1
        self.assertEqual(counters, expected)


class OneStageMoeHostTest(unittest.TestCase):
    """Execute the real wrapper with tensor/stream stubs, without torch or a GPU."""

    def setUp(self):
        self.config = config_module.OneStageMoeConfig(
            hidden=2048,
            intermediate=1536,
            experts=1,
        )
        self.current_stream = types.SimpleNamespace(device="cuda:0")
        self.other_stream = types.SimpleNamespace(device="cuda:0")
        self.active_stream = self.current_stream
        self.workspaces = []
        self.events = []

        class Tensor:
            def __init__(self, count, dtype="uint8", shape=None):
                self.count = count
                self.dtype = dtype
                self.shape = shape or (count,)
                self.ndim = len(self.shape)
                self.device = "cuda:0"
                self.is_cuda = True

            def numel(self):
                return self.count

            def element_size(self):
                return {"bf16": 2, "fp16": 2, "int32": 4}.get(self.dtype, 1)

            def is_contiguous(self):
                return True

            def data_ptr(self):
                return 4096

        @contextlib.contextmanager
        def stream_context(stream):
            previous = self.active_stream
            self.active_stream = stream
            try:
                yield
            finally:
                self.active_stream = previous

        def zeros(count, dtype, device):
            self.assertIs(self.active_stream, self.other_stream)
            self.assertEqual((dtype, device), ("int32", "cuda:0"))
            workspace = Tensor(count, dtype)
            workspace.values = [0] * count
            self.workspaces.append(workspace)
            self.events.append("reset")
            return workspace

        def run_compiled(launcher, *args):
            self.assertIs(self.active_stream, args[-1])
            self.assertIs(args[-1], self.other_stream)
            workspace = args[12]
            workers, capacity = args[13:15]
            self.assertEqual(workers, self.config.workers or 128)
            self.assertEqual(
                workspace.numel(), self.config.workspace_words(capacity, workers)
            )
            self.assertFalse(any(workspace.values))
            workspace.values[:] = [99] * workspace.numel()
            self.events.append("launch")

        torch = types.SimpleNamespace(
            Tensor=Tensor,
            float16="fp16",
            bfloat16="bf16",
            int32="int32",
            float32="fp32",
            zeros=zeros,
            cuda=types.SimpleNamespace(
                Stream=type(self.current_stream),
                stream=stream_context,
                device=lambda device: contextlib.nullcontext(),
                current_stream=lambda device: self.current_stream,
                get_device_properties=lambda device: types.SimpleNamespace(
                    gcnArchName="gfx1250",
                    multi_processor_count=128,
                ),
            ),
        )
        source = ast.parse(
            (_CONFIG_PATH.parents[2] / "one_stage_moe.py").read_text(encoding="utf-8")
        )
        wrappers = [node for node in source.body if isinstance(node, ast.FunctionDef)]
        wrapper = wrappers[0]
        wrapper.body = [
            node for node in wrapper.body if not isinstance(node, ast.ImportFrom)
        ]
        self.launcher = types.SimpleNamespace()

        def compile_only(launcher, *args):
            self.assertEqual(args[:13], (None,) * 13)
            return types.SimpleNamespace(max_blocks_per_cu=lambda: 5)

        namespace = {
            "flyc": types.SimpleNamespace(
                compile=compile_only, from_c_void_p=lambda dtype, pointer: None
            ),
            "torch": torch,
            "fx": types.SimpleNamespace(Int32="int32"),
            "OneStageMoeConfig": config_module.OneStageMoeConfig,
            "make_one_stage_moe": lambda config: self.launcher,
            "ptr_arg": lambda tensor, dtype: tensor,
            "_run_compiled": run_compiled,
        }
        module = ast.fix_missing_locations(ast.Module(body=wrappers, type_ignores=[]))
        exec(compile(module, "one_stage_moe.py", "exec"), namespace)  # noqa: S102
        self.wrapper = namespace["flydsl_one_stage_moe"]
        out = Tensor(64 * 2048, "bf16", (64, 2048))
        # Oversized descriptors do not allocate tensor storage in this model.
        self.args = [
            out,
            *[Tensor(16 * 1024 * 1024) for _ in range(8)],
            Tensor(1, "int32"),
        ]

    def test_reset_precedes_every_launch_on_selected_stream(self):
        for _ in range(2):
            result = self.wrapper(
                *self.args, config=self.config, stream=self.other_stream
            )
            self.assertIs(result, self.args[0])
        self.assertEqual(self.events, ["reset", "launch", "reset", "launch"])
        self.assertIsNot(self.workspaces[0], self.workspaces[1])
        self.assertIs(self.active_stream, self.current_stream)

    def test_explicit_worker_count(self):
        self.config = dataclasses.replace(self.config, workers=7)
        self.wrapper(*self.args, config=self.config, stream=self.other_stream)
        self.assertEqual(self.events, ["reset", "launch"])

    def test_oversized_worker_pool_rejected_before_dispatch(self):
        self.config = dataclasses.replace(self.config, workers=641)
        with self.assertRaisesRegex(ValueError, "compiled residency limit=640"):
            self.wrapper(*self.args, config=self.config, stream=self.other_stream)
        self.assertEqual(self.events, ["reset"])

    def test_foreign_stream_rejected_before_reset(self):
        stream = types.SimpleNamespace(device="cuda:1")
        with self.assertRaisesRegex(ValueError, "stream must"):
            self.wrapper(*self.args, config=self.config, stream=stream)
        self.assertFalse(self.events)


if __name__ == "__main__":
    unittest.main()
