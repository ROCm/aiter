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

    def test_worker_count_does_not_constrain_n_tiles(self):
        self.assertEqual(self.config.n_tiles, (8, 12))
        config = dataclasses.replace(self.config, hidden=1024, workers=7)
        self.assertEqual(config.n_tiles, (8, 4))

    def test_gate_up_width_defines_stage1_alignment(self):
        config = dataclasses.replace(self.config, intermediate=1536)
        self.assertEqual(config.n_tiles, (12, 12))
        config = dataclasses.replace(self.config, intermediate=512)
        self.assertEqual(config.n_tiles, (4, 12))

    def test_workspace_capacity_and_terminal_ticket_overflow(self):
        self.assertEqual(self.config.workspace_words(384, 256), 7 * 32)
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
            {"hidden": 1536},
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
            dataclasses.replace(self.config, stage2=config_module.GemmTile(tile_k=256)),
        )
        cache = {config: index for index, config in enumerate(variants)}
        self.assertEqual(len(cache), len(variants))
        self.assertEqual(cache[dataclasses.replace(self.config)], 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.config.workers = 4


class _ScheduleLowering(ast.NodeTransformer):
    """Turn the production scheduler into per-wave CPU event generators."""

    def visit_Attribute(self, node):
        if ast.unparse(node) == "fx.thread_idx.x":
            return ast.copy_location(ast.Name(id="thread_index", ctx=ast.Load()), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        name = ast.unparse(node.func)
        if name == "rocdl.readfirstlane":
            return self.visit(node.args[1])
        if name in ("fx.atomic_add", "fx.generic_load"):
            fields = [ast.Constant(name), *copy.deepcopy(node.args)]
            fields.extend(copy.deepcopy(kw.value) for kw in node.keywords)
            # dtype is only a type annotation in this simulation.
            fields = [field for field in fields if ast.unparse(field) != "fx.Int32"]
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
            if name in ("gemm1", "gemm2"):
                fields = [ast.Constant(name), *copy.deepcopy(call.args[-2:])]
                fields.append(ast.parse("meta_holder[0]", mode="eval").body)
            elif name in (
                "workgroup_barrier",
                "tdm_ops.tensor_wait",
                "rocdl.s_wait_storecnt",
                "comm.fence_agent_release",
                "comm.fence_agent_acquire",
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
    """Interpret actual control flow, with four independently progressing waves."""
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
        "range_constexpr": range,
        "math": math,
        "COUNTER_STRIDE": config_module.COUNTER_STRIDE,
        "workspace": None,
        "_counter_ptr": lambda workspace, word: word,
        "rocdl": types.SimpleNamespace(SyncScope=types.SimpleNamespace(Agent="agent")),
    }
    module = ast.fix_missing_locations(ast.Module(body=[kernel], type_ignores=[]))
    # Only checked-in scheduling code is executed; no external input is used.
    exec(  # noqa: S102
        compile(module, str(_CONFIG_PATH.with_name("kernel.py")), "exec"), namespace
    )
    generators = []
    for _ in range(config.workers):
        ticket_lds = [None]
        local_fx = copy.copy(fx)
        local_fx.SharedAllocator = (
            lambda ticket=ticket_lds, **kwargs: types.SimpleNamespace(
                allocate=lambda *args: types.SimpleNamespace(_ptr=ticket)
            )
        )
        for wave in range(4):
            local = dict(namespace, fx=local_fx, meta_holder=[None], lds_holder=[None])
            function = types.FunctionType(namespace["kernel"].__code__, local)
            generators.append(function(wave * 32, ends, capacity))
    return generators


class OneStageMoeScheduleTest(unittest.TestCase):
    """Model atomic tickets, slow writer waves, barriers, and limited residency."""

    def test_schedule_ownership_and_progress(self):
        cases = 0
        for workers, residency in ((1, 1), (7, 2), (32, 7), (64, 64)):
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

    def test_32_experts_384_producers(self):
        config = config_module.OneStageMoeConfig(
            hidden=2048,
            intermediate=1536,
            experts=32,
            workers=256,
        )
        self._check_schedule(config, [64 * (i + 1) for i in range(32)], 64, seed=72)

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
        produced, consumed, published = set(), set(), set()
        counters = [0] * config.workspace_words(capacity, config.workers)
        live_tiles = (ends[-1] + 63) // 64
        producer_count = live_tiles * config.n_tiles[0]
        claims = []
        iterations = 0
        while pending or resident:
            while pending and len(resident) < residency:
                block = pending.pop()
                resident.add(block)
                runnable.update(range(block * 4, block * 4 + 4))
            self.assertTrue(
                runnable, "deadlock: resident consumers or divergent barriers"
            )
            iterations += 1
            self.assertLess(iterations, 200000, "scheduler failed to terminate")
            wave = rng.choice(sorted(runnable))
            block = wave // 4
            try:
                event = generators[wave].send(replies.pop(wave, None))
            except StopIteration:
                runnable.remove(wave)
                finished.add(wave)
                if all(peer in finished for peer in range(block * 4, block * 4 + 4)):
                    resident.remove(block)
                continue
            kind = event[0]
            history = histories[wave]
            if kind in ("gemm1", "gemm2"):
                _, m_tile, n_tile, (expert, rows) = event
                row = m_tile * 64
                self.assertEqual(expert, bisect.bisect_right(ends, row))
                self.assertEqual(rows, min(64, ends[expert] - row))
                tiles = produced if kind == "gemm1" else consumed
                key = (m_tile, n_tile, wave % 4)
                self.assertNotIn(key, tiles)
                if kind == "gemm2":
                    self.assertEqual(counters[(m_tile + 1) * 32], config.n_tiles[0])
                    self.assertEqual(
                        history[-2:], ["workgroup_barrier", "comm.fence_agent_acquire"]
                    )
                    self.assertTrue(
                        all((m_tile, n) in published for n in range(config.n_tiles[0]))
                    )
                wave_tasks[wave] = (m_tile, n_tile)
                tiles.add(key)
            elif kind == "fx.atomic_add":
                _, word, value, ordering, scope = event
                self.assertEqual(wave % 4, 0, "only thread zero may increment")
                self.assertEqual((value, scope), (1, "agent"))
                replies[wave] = counters[word]
                if word == 0:
                    self.assertEqual(ordering, "monotonic")
                    claims.append(counters[0])
                    if counters[0] >= producer_count:
                        self.assertGreaterEqual(len(claims), producer_count + 1)
                else:
                    self.assertEqual(ordering, "release")
                    m_tile, n_tile = wave_tasks[wave]
                    self.assertEqual(word, (m_tile + 1) * 32)
                    self.assertNotIn((m_tile, n_tile), published)
                    for peer in range(block * 4, block * 4 + 4):
                        self.assertEqual(wave_tasks[peer], (m_tile, n_tile))
                        # Other waves may already have entered the next ticket
                        # barrier, but must first finish their publish barrier.
                        sequence = histories[peer]
                        release = (
                            len(sequence)
                            - 1
                            - sequence[::-1].index("comm.fence_agent_release")
                        )
                        self.assertEqual(
                            sequence[release - 2 : release + 2],
                            [
                                "tdm_ops.tensor_wait",
                                "rocdl.s_wait_storecnt",
                                "comm.fence_agent_release",
                                "workgroup_barrier",
                            ],
                        )
                    published.add((m_tile, n_tile))
                counters[word] += value
                for sleeper, waiting_word in list(sleepers.items()):
                    if waiting_word == word:
                        runnable.add(sleeper)
                        del sleepers[sleeper]
            elif kind == "fx.generic_load":
                _, word, ordering, scope, volatile = event
                self.assertEqual(
                    (ordering, scope, volatile), ("acquire", "agent", True)
                )
                self.assertEqual(wave % 4, 0)
                poll_rows[wave] = (word, counters[word])
                replies[wave] = counters[word]
            elif kind == "rocdl.s_sleep":
                word, observed = poll_rows[wave]
                # Do not lose a publication occurring between load and sleep.
                if counters[word] == observed:
                    sleepers[wave] = word
                    runnable.remove(wave)
            elif kind == "workgroup_barrier":
                waiting = barriers.setdefault(block, set())
                waiting.add(wave)
                runnable.remove(wave)
                if len(waiting) == 4:
                    runnable.update(waiting)
                    del barriers[block]
            history.append(kind)
        self.assertFalse(barriers)
        self.assertFalse(sleepers)
        self.assertEqual(
            claims, list(range(live_tiles * sum(config.n_tiles) + config.workers))
        )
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
                    for w in range(4)
                },
            )
        self.assertEqual(
            counters[32::32][:live_tiles], [config.n_tiles[0]] * live_tiles
        )
        self.assertTrue(all(value == 0 for value in counters[32::32][live_tiles:]))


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
        wrapper = next(
            node for node in source.body if isinstance(node, ast.FunctionDef)
        )
        wrapper.body = [
            node for node in wrapper.body if not isinstance(node, ast.ImportFrom)
        ]
        namespace = {
            "torch": torch,
            "OneStageMoeConfig": config_module.OneStageMoeConfig,
            "make_one_stage_moe": lambda config: config,
            "ptr_arg": lambda tensor: tensor,
            "_run_compiled": run_compiled,
        }
        module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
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

    def test_foreign_stream_rejected_before_reset(self):
        stream = types.SimpleNamespace(device="cuda:1")
        with self.assertRaisesRegex(ValueError, "stream must"):
            self.wrapper(*self.args, config=self.config, stream=stream)
        self.assertFalse(self.events)


if __name__ == "__main__":
    unittest.main()
