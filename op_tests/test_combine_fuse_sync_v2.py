# SPDX-License-Identifier: MIT
"""CPU regression tests for Wave-5 Combine Fuse-Sync V2 and DSpark RTK untuned split-K."""

from __future__ import annotations

import ast
import os
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

try:
    import torch
except ImportError:  # pragma: no cover - CPU control-plane fallback without torch

    class _FakeTensor:
        def __init__(self, shape, dtype=None, device="cuda:0", ptr=65536):
            self.shape = tuple(shape if isinstance(shape, (tuple, list)) else (shape,))
            self.dtype = dtype
            self.device = device
            self._ptr = ptr

        def __setitem__(self, _idx, _val):
            pass

        def data_ptr(self):
            return self._ptr

        def is_contiguous(self):
            return True

        def dim(self):
            return len(self.shape)

    torch = NS(
        int32="int32",
        int64="int64",
        bfloat16="bfloat16",
        float32="float32",
        Tensor=_FakeTensor,
        zeros=lambda shape, dtype=None, device="cuda:0": _FakeTensor(
            shape, dtype=dtype, device=device
        ),
        cuda=NS(
            is_current_stream_capturing=lambda: False,
            current_stream=lambda *_a, **_k: NS(wait_event=lambda _e: None),
        ),
    )

ROOT = Path(__file__).resolve().parents[1]
MOE_DIR = ROOT / "aiter/ops/flydsl/kernels/mega_moe_gfx1250"
RTK_PATH = ROOT / "aiter/ops/flydsl/kernels/dspark_rtk_gfx1250.py"


def _load_ast_defs(path: Path, wanted: set[str], **bindings):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selected = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if name in wanted:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if getattr(tgt, "id", None) in wanted:
                    selected.append(node)
                    break
        elif (
            isinstance(node, ast.AnnAssign)
            and getattr(node.target, "id", None) in wanted
        ):
            selected.append(node)
    tree.body = selected
    exec(compile(tree, str(path), "exec"), bindings)  # noqa: S102
    return NS(**bindings)


class TestCombineFuseSyncV2(unittest.TestCase):
    def _build_stage_env(self):
        comb_defs = _load_ast_defs(
            MOE_DIR / "combine.py",
            {
                "DIRECT_ELEMS_PER_LANE",
                "DIRECT_BLOCK_THREADS",
                "DIRECT_ADAPTIVE_WIDTHS",
                "DIRECT_PERSISTENT_BLOCKS_RESERVED_PER_XCC",
                "FAST_SYNC_MAX_EFF_RECV",
                "FAST_SYNC_DECODE_MAX_EFF_RECV",
                "SYNC_TICKET_SHIFT",
                "SYNC_TICKET_SPAN",
                "SYNC_TICKET_LOG2_SHARDS",
                "SYNC_TICKET_SHARDS",
                "SYNC_STATE_I64_WORDS",
                "COMBINE_LDS_BUDGET",
                "combine_direct_block_threads",
                "combine_direct_reduce_blocks",
            },
        )
        calls = []

        def mk_stub(tag):
            def factory(**kw):
                fn = NS(tag=tag, kw=kw, _cf=None)
                return fn

            return factory

        def preload_compiled(fn, *args):
            # Mirror tensor_shim._preload_compiled: compile-only, does NOT set fn._cf!
            return None

        def run_compiled(fn, *args):
            calls.append((fn.tag, fn.kw, args))

        stage_ns = _load_ast_defs(
            MOE_DIR / "stages/combine_fused.py",
            {
                "_COMBINE_TOKENS_PER_BLOCK",
                "_COMBINE_CHUNKS_PER_ITER",
                "_COMBINE_QUANT_TOKENS_PER_BLOCK",
                "_COMBINE_QUANT_CHUNKS_PER_ITER",
                "_combine_tile",
                "_COMBINE_STATS",
                "_COMBINE_BT_HITS",
                "_T2A_TLS",
                "_MHC_EPILOGUE_ARMED_EVER",
                "_CombineMhcEpilogueSlot",
                "arm_combine_mhc_epilogue",
                "clear_combine_mhc_epilogue",
                "combine_stats",
                "reset_combine_stats",
                "_FusedScatterCombine",
            },
            os=os,
            logging=__import__("logging"),
            threading=threading,
            torch=torch,
            fx=NS(Stream=lambda s: s),
            __package__="aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages",
            _preload_compiled=preload_compiled,
            _run_compiled=run_compiled,
            _COMBINE_CHUNK_ELEMS=256,
            COMBINE_LDS_BUDGET=comb_defs.COMBINE_LDS_BUDGET,
            DIRECT_ADAPTIVE_WIDTHS=comb_defs.DIRECT_ADAPTIVE_WIDTHS,
            DIRECT_BLOCK_THREADS=comb_defs.DIRECT_BLOCK_THREADS,
            DIRECT_PERSISTENT_BLOCKS_RESERVED_PER_XCC=comb_defs.DIRECT_PERSISTENT_BLOCKS_RESERVED_PER_XCC,
            FAST_SYNC_DECODE_MAX_EFF_RECV=comb_defs.FAST_SYNC_DECODE_MAX_EFF_RECV,
            FAST_SYNC_MAX_EFF_RECV=comb_defs.FAST_SYNC_MAX_EFF_RECV,
            SYNC_STATE_I64_WORDS=comb_defs.SYNC_STATE_I64_WORDS,
            SYNC_TICKET_SHARDS=comb_defs.SYNC_TICKET_SHARDS,
            SYNC_TICKET_SPAN=comb_defs.SYNC_TICKET_SPAN,
            _make_combine_direct_fused_sync_reduce=mk_stub("fuse_v1"),
            _make_combine_direct_fused_sync_reduce_v2=mk_stub("fuse_v2"),
            _make_combine_direct_reduce=mk_stub("direct"),
            _make_combine_direct_reduce_t2a=mk_stub("direct_t2a"),
            _make_combine_fused_reduce=mk_stub("quant"),
            _make_combine_fused_sync=mk_stub("sync"),
            _make_shared_ready_publish=lambda: NS(tag="pub", kw={}, _cf=None),
            combine_direct_block_threads=comb_defs.combine_direct_block_threads,
            combine_direct_reduce_blocks=comb_defs.combine_direct_reduce_blocks,
            combine_reduce_lds_bytes=lambda **kw: 32768,
            _WAVE_SIZE=32,
            _COMBINE_WIRE_QUANT={"bf16": 0},
            MegaMoEConfig=object,
            Stage2ScatterContext=NS,
            BatchLayout=frozenset({"TOKEN", "EXPERT_GROUPED"}),
            Routing=NS,
            _ComputeTarget=NS,
            _DispatchBatch=NS,
            _EpResources=NS,
            _in_dep4_decode_scope=lambda: True,
        )
        return stage_ns, calls

    def test_v2_fuses_adaptive_bt_and_t2a_and_falls_back_safely_on_unwarmed_capture(
        self,
    ):
        stage_ns, calls = self._build_stage_env()
        capturing = {"val": False}
        cfg = NS(
            rank=0,
            world_size=4,
            topk=6,
            hidden_dim=5120,
            max_tokens_per_rank=1024,
            combine_quant_bit_modes=(0,),
            combine_slot_stride_bytes=10240,
            combine_slot_stride_for=lambda _b: 10240,
            recipe=NS(post_expert_norm=False, post_expert_norm_zero_centered=False),
        )
        res = NS(
            arena=NS(
                handle=111,
                offset=lambda _n: 2048,
                local_ptr=lambda _n: 4096,
            ),
            total_recv=torch.zeros((1,), dtype=torch.int32),
            combine_output=torch.zeros((640, 5120), dtype=torch.bfloat16),
            output=lambda n: f"out_{n}",
        )
        fake_stream = NS(waited=[])
        fake_stream.wait_event = lambda ev: fake_stream.waited.append(ev)

        env = {
            "AITER_COMBINE_FUSE_SYNC": "0",
            "AITER_COMBINE_FUSE_SYNC_V2": "1",
            "AITER_COMBINE_ADAPTIVE_BLOCK": "1",
            "AITER_COMBINE_MHC_EPILOGUE": "1",
        }
        with (
            patch.dict(
                "sys.modules",
                {
                    "aiter.jit.utils.chip_info": NS(get_cu_num=lambda: 256),
                    "aiter.aot": NS(),
                    "aiter.aot.flydsl": NS(),
                    "aiter.aot.flydsl.call_warm_up": NS(_enabled=lambda: False),
                    "aiter.ops": NS(),
                    "aiter.ops.flydsl": NS(),
                    "aiter.ops.flydsl.kernels": NS(),
                    "aiter.ops.flydsl.kernels.mega_moe_gfx1250": NS(),
                    "aiter.ops.flydsl.kernels.mega_moe_gfx1250.warmup": NS(
                        try_preload=lambda *_a, **_k: None
                    ),
                },
            ),
            patch.dict(os.environ, env, clear=False),
            patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                side_effect=lambda: capturing["val"],
            ),
            patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        ):
            stage_ns.reset_combine_stats()
            comb = stage_ns._FusedScatterCombine(cfg)
            comb.build(res)
            self.assertTrue(comb._track_tickets)
            self.assertTrue(comb._fuse_sync_v2)
            self.assertFalse(comb._fuse_sync_v1)

            # Precompile before graph capture without any eager _cf launch (verifies M2 fix:
            # ensure_compiled warms ep_modes (0, 1, 2) via _preloaded even when _cf is None).
            comb.ensure_compiled(0, True, False)

            capturing["val"] = True
            expected_bt = {
                48: 64,
                80: 64,
                96: 64,
                192: 128,
                320: 256,
                384: 256,
                640: 512,
            }
            # M3 fix: bt=512 caps at self._max_persistent_blocks (504 at cu=256) to preserve CU reservation.
            expected_blks = {
                48: 480,
                80: 800,
                96: 960,
                192: 960,
                320: 800,
                384: 960,
                640: 504,
            }
            sh = torch.zeros((640, 5120), dtype=torch.bfloat16)
            for m, bt in expected_bt.items():
                calls.clear()
                fake_stream.waited.clear()
                slot = stage_ns._CombineMhcEpilogueSlot(
                    ep_mode=2,
                    tokens=m,
                    out_ptr=8192,
                    res_ptr=16384,
                    pm_ptr=24576,
                    cm_ptr=32768,
                    pre_ptr=40960,
                    expects_shared=True,
                )
                stage_ns._T2A_TLS.slot = slot
                out = comb.finish(
                    NS(token_count=m),
                    0,
                    shared_add=sh,
                    shared_ready="ev_sh",
                )
                self.assertEqual(out, f"out_{m}")
                self.assertTrue(slot.consumed)
                self.assertEqual(fake_stream.waited, ["ev_sh"])
                self.assertEqual(len(calls), 1)
                tag, kw, args = calls[0]
                self.assertEqual(tag, "fuse_v2")
                self.assertEqual(kw["block_threads"], bt)
                self.assertEqual(kw["ep_mode"], 2)
                self.assertEqual(args[-2], expected_blks[m])
                stage_ns.clear_combine_mhc_epilogue(slot)

            st = stage_ns.combine_stats()
            self.assertEqual(st["fuse_sync_v2_hits"], 7)
            self.assertEqual(st["t2a_collapse_hits"], 7)

            # Un-warmed add_shared=False variant during capture must NOT JIT-compile;
            # it falls back cleanly to preloaded sync (track_tickets=True) + direct_reduces_by_bt.
            calls.clear()
            comb.finish(NS(token_count=48), 0, shared_add=None, shared_ready=None)
            self.assertEqual([c[0] for c in calls], ["sync", "direct"])
            self.assertTrue(calls[0][1]["track_tickets"])

    def test_unbuilt_stage_instance_compat_for_wave1_ut(self):
        """Regression for object.__new__(_FusedScatterCombine) in test_mega_moe_comm_wave1.py."""
        stage_ns, _calls = self._build_stage_env()
        preloaded = []
        stage_ns._FusedScatterCombine._preload_once.__globals__["_preload_compiled"] = (
            lambda fn, *_a, **_k: preloaded.append(fn)
        )
        st = object.__new__(stage_ns._FusedScatterCombine)
        st.config = NS(rank=0)
        st._post_norm = False
        st._track_tickets = False
        st._preloaded = set()
        st._sync_state = torch.zeros((16,), dtype=torch.int64)
        st._shared_publish = NS(name="shared_publish")
        st._sync_with_shared = NS(name="sync_with_shared")
        st._sync_with_shared_fast = NS(name="sync_with_shared_fast")
        st.res = NS(
            arena=NS(handle=123, local_ptr=lambda _k: 456),
            combine_output=torch.zeros((4, 16), dtype=torch.bfloat16),
        )
        with (
            patch.dict(
                os.environ,
                {
                    "AITER_MEGA_EVENTLESS_SHARED": "1",
                    "AITER_COMBINE_FAST_SYNC": "1",
                    "AITER_COMBINE_ADAPTIVE_BLOCK": "0",
                },
                clear=False,
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "current_stream", return_value=None),
        ):
            st.ensure_compiled(0, True, wait_shared_flag=False)
        self.assertEqual(
            [x.name for x in preloaded],
            ["shared_publish", "sync_with_shared", "sync_with_shared_fast"],
        )

    def test_dspark_rtk_strict_0ulp_split_k_and_max_rows(self):
        import csv
        import functools

        csv_rows = {}
        csv_path = ROOT / "aiter/configs/model_configs/dsv41_bf16_tuned_gemm.csv"
        with csv_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if (
                    row["gfx"] == "gfx1250"
                    and int(row["N"]) == 128
                    and int(row["K"]) == 5120
                ):
                    csv_rows[int(row["M"])] = row

        def fake_tuned(**kw):
            r = csv_rows.get(kw["M"])
            if r is None:
                return None
            return {
                "libtype": r["libtype"],
                "kernelName": r["kernelName"],
                "splitK": int(r["splitK"]),
            }

        rtk_defs = _load_ast_defs(
            RTK_PATH,
            {"EXPERTS", "HIDDEN", "MAX_FUSED_ROWS", "_stock_tdm_split_k"},
            functools=functools,
            get_GEMM_A16W16_tuned_config=fake_tuned,
        )
        self.assertEqual(rtk_defs.MAX_FUSED_ROWS, 640)
        for m, exp_sk in (
            (5, 8),
            (40, 8),
            (80, 8),
            (160, 5),
            (240, 8),
            (280, 5),
            (320, 8),
            (360, 8),
            (400, 8),
            (440, 8),
            (480, 8),
            (520, 5),
            (560, 5),
            (600, 5),
            (640, 5),
        ):
            self.assertEqual(rtk_defs._stock_tdm_split_k(m, 256), exp_sk, m)
        # H1 fix: untuned rows MUST return None instead of inventing a split-K.
        self.assertIsNone(rtk_defs._stock_tdm_split_k(333, 256))
        self.assertIsNone(rtk_defs._stock_tdm_split_k(999, 256))

    def test_dep4_dspark_rows_preserve_reserve_bytes(self):
        from contextlib import contextmanager
        from functools import cache
        from typing import NamedTuple

        dep4_defs = _load_ast_defs(
            ROOT / "aiter/ops/flydsl/dep4.py",
            {
                "_PAGE",
                "_GRAIN",
                "_MIN_ROWS",
                "_MAX_ROWS",
                "_Q",
                "_IDX",
                "_IDX_FLASH",
                "_O",
                "_A",
                "_QKV",
                "_DOWN",
                "_GATE",
                "_SHAPES",
                "_INDEX_SHAPES",
                "_DENSE",
                "_pages",
                "_LADDERS",
                "_OVERRIDES",
                "_select_entry",
                "_CACHE_LIMIT",
                "RESERVE_BYTES",
                "reserve_bytes",
            },
            os=os,
            threading=threading,
            contextmanager=contextmanager,
            cache=cache,
            Path=Path,
            NamedTuple=NamedTuple,
            torch=torch,
        )
        for m in (35, 40, 80, 160, 280, 320, 360, 400, 440, 520, 560, 600, 640):
            for shape in (
                dep4_defs._QKV,
                dep4_defs._A,
                dep4_defs._O,
                dep4_defs._GATE,
                dep4_defs._DOWN,
            ):
                self.assertTrue(dep4_defs._select_entry(m, shape), (shape, m))
        expected_mib = {
            6: 6528,
            12: 6528,
            24: 6528,
            30: 6624,
            48: 7984,
            96: 7984,
            144: 9824,
            192: 11504,
            240: 13184,
            288: 14544,
            384: 16704,
            480: 16704,
            576: 17184,
            768: 17184,
        }
        for m, mib in expected_mib.items():
            self.assertEqual(dep4_defs.reserve_bytes(m, 40, 8), mib * 2**20, m)

    def test_dep4_s1f_decode_rows_override(self):
        import ast
        from types import SimpleNamespace as NS

        root = (
            Path(__file__).resolve().parents[1]
            / "aiter/ops/flydsl/kernels/mega_moe_gfx1250"
        )
        s1f_stage_tree = ast.parse((root / "s1f_stage1.py").read_text(encoding="utf-8"))
        st_names = {
            "_tpr_bucket",
            "s1f_producers",
            "s1f_block_runs",
            "S1F_PRODUCERS",
            "S1F_BLOCK_RUNS",
            "N_XCC",
            "s1f_domain_queues_fit",
        }
        s1f_stage_tree.body = [
            n
            for n in s1f_stage_tree.body
            if getattr(n, "name", None) in st_names
            or (
                isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) in st_names
            )
        ]
        st_ns = {"make_s1f_stage1": lambda **kw: NS(kw=kw)}
        exec(compile(s1f_stage_tree, "s1f_stage1.py", "exec"), st_ns)  # noqa: S102
        stage = NS(**st_ns)

        ctl_tree = ast.parse((root / "s1f_ctl.py").read_text(encoding="utf-8"))
        ctl_names = {
            "_Stage1Fusion",
            "_s1f_packed_a_ok",
            "s1f_packed_a_fits",
            "s1f_packed_a_op_stores",
            "_S1F_RUN_ROWS",
            "_S1F_STORECNT_MAX",
            "_S1F_TILE_N",
            "_S1F_TILE_K",
            "_S1F_VARIANTS",
            "_S1F_WARPS",
            "_S1F_GEMM_OPTS",
            "_s1f_gemm_opts",
            "_s1f_warps",
            "_s1f_mode",
            "_s1f_xcc_queues",
            "_s1f_loc_queues",
            "_s1f_loc_static",
            "_S1F_XCC_QUEUE_MAX_TILE_M",
            "_S1F_LOC_QUEUE_MIN_TILE_M",
            "_S1F_LOC_STATIC_MAX_TOKENS",
            "_S1F_LOC_STATIC_MAX_TILE_M",
            "_S1F_GROUP_M",
            "_DEP4_S1F_ROWS",
        }
        ctl_tree.body = [
            n
            for n in ctl_tree.body
            if getattr(n, "name", None) in ctl_names
            or (
                isinstance(n, ast.Assign)
                and any(
                    getattr(e, "id", None) in ctl_names
                    for t in n.targets
                    for e in getattr(t, "elts", [t])
                )
            )
            or (
                isinstance(n, ast.AnnAssign)
                and getattr(n.target, "id", None) in ctl_names
            )
        ]
        ctl_ns = {
            "__package__": "aiter.ops.flydsl.kernels.mega_moe_gfx1250",
            "os": os,
            "_WAVE_SIZE": 32,
        }
        exec(compile(ctl_tree, "s1f_ctl.py", "exec"), ctl_ns)  # noqa: S102
        mod = NS(**ctl_ns)

        dep = NS(active=lambda: True)
        cfg = NS(
            rank=0,
            world_size=4,
            experts_per_rank=96,
            topk=6,
            hidden_dim=5120,
            geometry=NS(inter_dim=2304),
            dispatch_wire="fp4",
            max_tokens_per_rank=1024,
            dispatch_token_nbytes=2560,
            dispatch_scale_nbytes=160,
        )
        disp = NS(
            config=cfg,
            compact=NS(max_routes=24576, cap=16384, wire_row=2816),
            res=NS(arena=NS(offset=lambda _: 0)),
        )
        mods = {
            "aiter.ops.flydsl.kernels.mega_moe_gfx1250": NS(),
            "aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_stage1": stage,
            "aiter.ops.flydsl": NS(dep4=dep),
            "aiter.ops.flydsl.kernels": NS(),
            "aiter.ops.flydsl.kernels.tensor_shim": NS(
                _compile_only=lambda fn, *a: fn.kw
            ),
        }
        with patch.dict("sys.modules", mods), patch.dict(
            os.environ, {"AITER_DEP4_PHASE2": "1"}, clear=True
        ):
            f = mod._Stage1Fusion(disp)
            f.cu, f.ticket_span, f.ctl = 256, 512, NS(device=0)
            keys = {(16, 1, 1, 0, 0, 4), (16, 1, 1, 1, 0, 4), (32, 1, 2, 1, 0, 4)}
            f._precompile(keys, lambda tile, loc: ())
            for decode in (True, False):
                dep.active = lambda _d=decode: _d
                for t in (6, 32, 48, 96, 144, 192, 240, 288, 336, 384):
                    m, bth = (16, 0) if t <= 32 else (16, 1) if t <= 128 else (32, 1)
                    got = f._launcher(
                        tile_m=m,
                        tokens=t,
                        group_m=8,
                        stage1_act=1,
                        quant_wmma_rep=m // 16,
                        tdm_b_th=bth,
                        tdm_as_in_prologue=0,
                        iod_loc=4,
                    ).kw
                    tuned = decode and (1 <= t <= 128 or t in {288, 336, 384})
                    self.assertEqual(got["group_m"], 16 if tuned else 8, (decode, t))
                    self.assertEqual(got["loc_static"], 0 if tuned else 1, (decode, t))
                    if tuned:
                        self.assertEqual(got["block_runs"], 2)

    def test_build_preloads_and_publish_shared_ready_does_not_preload(self):
        stage_ns, calls = self._build_stage_env()
        preloaded_calls = []
        cfg = NS(
            rank=0,
            world_size=4,
            topk=6,
            hidden_dim=5120,
            max_tokens_per_rank=1024,
            combine_quant_bit_modes=(0,),
            combine_slot_stride_bytes=10240,
            combine_slot_stride_for=lambda _b: 10240,
            recipe=NS(post_expert_norm=False, post_expert_norm_zero_centered=False),
        )
        res = NS(
            arena=NS(handle=111, offset=lambda _n: 2048, local_ptr=lambda _n: 4096),
            total_recv=torch.zeros((1,), dtype=torch.int32),
            combine_output=torch.zeros((64, 5120), dtype=torch.bfloat16),
        )
        mods = {
            "aiter.jit.utils.chip_info": NS(get_cu_num=lambda: 256),
            "aiter.aot": NS(),
            "aiter.aot.flydsl": NS(),
            "aiter.aot.flydsl.call_warm_up": NS(_enabled=lambda: True),
            "aiter.ops": NS(),
            "aiter.ops.flydsl": NS(),
            "aiter.ops.flydsl.kernels": NS(),
            "aiter.ops.flydsl.kernels.mega_moe_gfx1250": NS(),
            "aiter.ops.flydsl.kernels.mega_moe_gfx1250.warmup": NS(
                try_preload=lambda desc, fn: preloaded_calls.append((desc, fn))
            ),
        }
        with (
            patch.dict("sys.modules", mods),
            patch.object(torch.cuda, "current_stream", return_value="stream0"),
        ):
            comb = stage_ns._FusedScatterCombine(cfg)
            self.assertEqual(len(preloaded_calls), 0)
            comb.build(res)
            self.assertEqual(len(preloaded_calls), 1)
            self.assertEqual(preloaded_calls[0][0], "the gfx1250 MegaMoE combine")
            self.assertEqual(preloaded_calls[0][1].__self__, comb)
            calls.clear()
            comb.publish_shared_ready()
            self.assertEqual(len(preloaded_calls), 1)
            self.assertEqual([c[0] for c in calls], ["pub"])

    def test_dp_logits_peer_exchange_skips_collective_off_gfx1250_or_env_zero(self):
        car_path = ROOT / "aiter/dist/device_communicators/custom_all_reduce.py"
        tree = ast.parse(car_path.read_text(encoding="utf-8"))
        cls_node = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "CustomAllreduce"
        )
        fn_node = next(
            n
            for n in cls_node.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_init_dp_logits_peer_exchange"
        )
        mod_tree = ast.Module(body=[fn_node], type_ignores=[])
        collective_calls = []
        ns = {
            "os": os,
            "_FLY_IMPORT_OK": True,
            "all_ranks_agree_on_plan": lambda *a, **k: (
                collective_calls.append((a, k)) or False
            ),
        }
        exec(compile(mod_tree, str(car_path), "exec"), ns)  # noqa: S102
        init_fn = ns["_init_dp_logits_peer_exchange"]

        stub_gfx942 = NS(
            disabled=False, _is_gfx1250=False, fully_connected=True, group="g"
        )
        with patch.dict(
            os.environ,
            {"ATOM_DP_LM_HEAD_MODE": "allgather", "ATOM_DP_LOGITS_PEER_EXCHANGE": "1"},
            clear=False,
        ):
            init_fn(stub_gfx942, 4)
        self.assertEqual(collective_calls, [])

        stub_gfx1250 = NS(
            disabled=False, _is_gfx1250=True, fully_connected=True, group="g"
        )
        with patch.dict(
            os.environ,
            {
                "ATOM_DP_LM_HEAD_MODE": "allgather",
                "ATOM_DP_LOGITS_PEER_EXCHANGE": "1",
                "AITER_DP_LOGITS_PEER_EXCHANGE": "0",
            },
            clear=False,
        ):
            init_fn(stub_gfx1250, 4)
        self.assertEqual(len(collective_calls), 1)
        self.assertEqual(collective_calls[0][0][0], "disabled_or_unsupported")

        with patch.dict(
            os.environ,
            {
                "ATOM_DP_LM_HEAD_MODE": "allgather",
                "ATOM_DP_LOGITS_PEER_EXCHANGE": "1",
                "AITER_DP_LOGITS_PEER_EXCHANGE": "1",
            },
            clear=False,
        ):
            init_fn(stub_gfx1250, 4)
        self.assertEqual(len(collective_calls), 2)
        self.assertIsInstance(collective_calls[1][0][0], dict)

    def test_post_w4_cflags_and_device_consistency(self):
        pw4_path = ROOT / "aiter/ops/dsv41_post_w4.py"

        class _DevTensor:
            is_cuda = True
            dtype = "bf16"

            def __init__(self, dev, shape):
                self.device = NS(type="cuda", name=dev)
                self.shape = shape
                self.ndim = len(shape)

            def is_contiguous(self):
                return True

            def stride(self, _d):
                return 1

            def data_ptr(self):
                return 65536

            def reshape(self, *s):
                return _DevTensor(self.device.name, s)

        from contextlib import nullcontext

        reached_ext = []
        fake_torch = NS(
            Tensor=_DevTensor,
            bfloat16="bf16",
            float32="f32",
            version=NS(hip="6.3"),
            cuda=NS(
                get_device_properties=lambda _d: NS(gcnArchName="gfx1250:sramecc-"),
                device=lambda _d: nullcontext(),
                is_current_stream_capturing=lambda: False,
            ),
        )
        pw4_defs = _load_ast_defs(
            pw4_path,
            {
                "_CFLAGS",
                "_STATS",
                "_is_gfx1250",
                "try_rmsnorm_mxfp8_bf16",
                "try_mhc_post_reduce_mxfp8_tap",
            },
            os=os,
            torch=fake_torch,
            get_post_w4_ext=lambda **_k: (reached_ext.append(1) and None),
        )
        self.assertEqual(
            pw4_defs._CFLAGS, ["-O3", "-ffast-math", "-fno-finite-math-only"]
        )

        x0 = _DevTensor("cuda:0", (4, 5120))
        w1 = _DevTensor("cuda:1", (5120,))
        self.assertIsNone(pw4_defs.try_rmsnorm_mxfp8_bf16(x0, w1, 1e-6))
        self.assertEqual(reached_ext, [])

        w0 = _DevTensor("cuda:0", (5120,))
        w0.device = x0.device
        self.assertIsNone(pw4_defs.try_rmsnorm_mxfp8_bf16(x0, w0, 1e-6))
        self.assertEqual(reached_ext, [1])

        # M-9: try_mhc_post_reduce_mxfp8_tap rejects undersized out_codes/out_scales
        def _numel_from_shape(sh):
            p = 1
            for d in sh:
                p *= d
            return p

        _DevTensor.numel = lambda self: _numel_from_shape(self.shape)
        dev = x0.device
        x_mhc = _DevTensor("cuda:0", (4, 5120))
        res_mhc = _DevTensor("cuda:0", (4, 4, 5120))
        pm_mhc = _DevTensor("cuda:0", (4, 4))
        pm_mhc.dtype = "f32"
        cm_mhc = _DevTensor("cuda:0", (4, 16))
        cm_mhc.dtype = "f32"
        bad_codes = _DevTensor("cuda:0", (4, 5120))
        good_scales = _DevTensor("cuda:0", (4, 3 * (5120 // 32)))
        for t in (x_mhc, res_mhc, pm_mhc, cm_mhc, bad_codes, good_scales):
            t.device = dev
        reached_ext.clear()
        self.assertFalse(
            pw4_defs.try_mhc_post_reduce_mxfp8_tap(
                out_bf16=None,
                out_codes=bad_codes,
                out_scales=good_scales,
                x=x_mhc,
                residual=res_mhc,
                post_mix=pm_mhc,
                comb_mix=cm_mhc,
                tap_col_offset=5120,
            )
        )
        self.assertEqual(reached_ext, [])

    def test_phase2_zero_disables_decode_scope_and_unarmed_epilogue_skips_preload(self):
        cf_path = (
            ROOT / "aiter/ops/flydsl/kernels/mega_moe_gfx1250/stages/combine_fused.py"
        )
        gg_path = ROOT / "aiter/ops/flydsl/grouped_gemm_mxfp4.py"
        cf_defs = _load_ast_defs(cf_path, {"_in_dep4_decode_scope"}, os=os)
        gg_defs = _load_ast_defs(gg_path, {"_in_dep4_decode_scope"}, os=os)
        for fn in (cf_defs._in_dep4_decode_scope, gg_defs._in_dep4_decode_scope):
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(fn())
            for off_val in ("0", "false", "off", "no"):
                with patch.dict(os.environ, {"AITER_DEP4_PHASE2": off_val}, clear=True):
                    self.assertFalse(fn())

        # I-2: hidden_dim=5120 compiles 0 mhc_t2a launchers unless armed or explicitly enabled
        tree = ast.parse(cf_path.read_text(encoding="utf-8"))
        cls_node = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "_FusedScatterCombine"
        )
        methods = {
            n.name: n
            for n in cls_node.body
            if isinstance(n, ast.FunctionDef)
            and n.name
            in (
                "_has_preload_failed",
                "_is_capture_ready",
                "_preload_once",
                "ensure_compiled",
            )
        }
        preloaded = []
        ns = {
            "os": os,
            "logging": __import__("logging"),
            "torch": NS(
                cuda=NS(
                    is_current_stream_capturing=lambda: False, current_stream=lambda: 0
                )
            ),
            "fx": NS(Stream=lambda s: s),
            "_preload_compiled": lambda fn, *a: (
                preloaded.append(fn) or (lambda *x: None)
            ),
            "_MHC_EPILOGUE_ARMED_EVER": False,
            "DIRECT_BLOCK_THREADS": 256,
            "DIRECT_ADAPTIVE_WIDTHS": (64, 128, 256, 512),
        }
        for m in methods.values():
            exec(  # noqa: S102
                compile(ast.Module(body=[m], type_ignores=[]), str(cf_path), "exec"), ns
            )
        comb = NS(
            _post_norm=False,
            _fuse_sync_v1=False,
            _fuse_sync_v2=False,
            supports_shared_ready_publish=True,
            _track_tickets=False,
            _direct_reduces_by_bt={},
            _direct_reduces_t2a={
                (1, False): NS(),
                (1, True): NS(),
                (2, False): NS(),
                (2, True): NS(),
            },
            _get_t2a_reduce=lambda ep, sh, bt: NS(tag=(ep, sh, bt), _cf=None),
            config=NS(hidden_dim=5120, rank=0),
            res=NS(
                arena=NS(handle=1, local_ptr=lambda _k: 0),
                combine_output=NS(data_ptr=lambda: 0),
            ),
            _sync_state=NS(data_ptr=lambda: 0),
        )
        comb._has_preload_failed = lambda fn: ns["_has_preload_failed"](comb, fn)
        comb._is_capture_ready = lambda fn: ns["_is_capture_ready"](comb, fn)
        comb._preload_once = lambda fn, *a, **kw: ns["_preload_once"](
            comb, fn, *a, **kw
        )
        with patch.dict(os.environ, {}, clear=True):
            ns["ensure_compiled"](comb, 0, False, False)
        self.assertEqual(preloaded, [])
        ns["_MHC_EPILOGUE_ARMED_EVER"] = True
        with patch.dict(os.environ, {}, clear=True):
            ns["ensure_compiled"](comb, 0, False, False)
        self.assertEqual(len(preloaded), 2)

        # R-1: failed optional preload marks _preload_failed and _is_capture_ready returns False
        ns["_preload_compiled"] = lambda *_a: (_ for _ in ()).throw(
            RuntimeError("boom")
        )
        bad_fn = NS(_cf=None)
        comb._preload_once(bad_fn, optional=True)
        self.assertFalse(comb._is_capture_ready(bad_fn))
        with self.assertRaises(RuntimeError):
            comb._preload_once(NS(_cf=None), optional=False)


if __name__ == "__main__":
    unittest.main()
