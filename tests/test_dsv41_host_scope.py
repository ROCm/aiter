# SPDX-License-Identifier: MIT
"""CPU-only dispatch tests. No torch, FlyDSL, native modules or GPU required."""

import __future__

import ast
import math
import os
import struct
import sys
import unittest
from contextlib import nullcontext
from numbers import Real
from pathlib import Path
from types import FunctionType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1] / "aiter"
FLY = ROOT / "ops/flydsl"
DIST = ROOT / "dist/device_communicators"
PROFILE = "AITER_DSV41_PROFILE"
GPU = NS(type="cuda", index=2)


def load(path, names, ns, cls=None):
    """Execute the actual Python dispatch bodies with stubbed launch dependencies."""
    body = ast.parse(path.read_text()).body
    if cls:
        body = next(
            n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls
        )
    funcs = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(funcs) == len(names)
    for fn in funcs:
        fn.decorator_list = []
    flags = __future__.annotations.compiler_flag
    code = compile(ast.Module(funcs, []), str(path), "exec", flags=flags)
    FunctionType(code, ns)()
    return type(cls, (), {fn.name: ns[fn.name] for fn in funcs}) if cls else NS(**ns)


class Tensor:
    is_meta = False

    def __init__(self, *shape, dtype="bf16", device=GPU):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.is_cuda = device.type == "cuda"

    def dim(self):
        return len(self.shape)

    def size(self, i):
        return self.shape[i]

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 2

    def is_contiguous(self):
        return True


class HostScope(unittest.TestCase):
    def setUp(self):
        env = patch.dict(
            os.environ,
            {
                "GPU_ARCHS": "gfx1250",
                "AITER_PREFER_LAMPORT_PLAIN_AR": "1",
                "AITER_PREFILL_IOD": "1",
                "AITER_C16_PHASE2": "1",
                "AITER_DEP4_PHASE2": "1",
                "AITER_EPS_DIRECT": "1",
            },
            clear=True,
        )
        env.start()
        self.addCleanup(env.stop)
        self.arch = Mock(return_value="gfx1250")
        self.torch = NS(
            Tensor=Tensor,
            bfloat16="bf16",
            float16="f16",
            float32="f32",
            int32="i32",
            uint8="u8",
            dtype=str,
            version=NS(hip="test"),
            cuda=NS(current_device=lambda: 2, is_available=lambda: True),
        )
        self.ns = {
            "torch": self.torch,
            "get_gfx_runtime_device": self.arch,
            "os": os,
            "__package__": "_scope",
            "math": math,
            "struct": struct,
            "Real": Real,
        }
        self.modules = {"_scope": NS()}
        modules = patch.dict(sys.modules, self.modules)
        modules.start()
        self.addCleanup(modules.stop)

    def test_flash_profile_admission(self):
        c16 = load(FLY / "c16_phase2.py", ["enabled"], {"os": os})
        self.modules["_scope"].c16_phase2 = c16
        compatible = Mock(return_value=True)
        cfg = NS(enabled=(), kill_switch=False)
        sys.modules["aiter"] = NS(plugin=NS(_config=lambda: cfg))
        asm = Mock(return_value=True)
        sys.modules["aiter.jit.utils.asm_guard"] = NS(is_gfx1250_asm_supported=asm)
        node_arch = Mock(return_value="gfx1250")
        self.torch.device = lambda kind, index=None: (
            kind if index is None else NS(type=kind, index=index)
        )
        self.torch.cuda.device_count = lambda: 4
        self.torch.cuda.get_device_properties = lambda idx: NS(
            gcnArchName=self.arch(idx)
        )
        sys.modules["aiter.ops.mla_sparse_prefill"] = load(
            ROOT / "ops/mla_sparse_prefill.py",
            ["_v41_runtime_arch"],
            dict(self.ns, get_gfx_runtime=node_arch),
        )
        sys.modules["_scope.grouped_moe_gfx1250"] = NS(
            tp4_compact_compatible=compatible
        )
        partition = Mock(return_value=True)
        dep = load(
            FLY / "dep4.py",
            ["enabled", "dsv41_flash_profile", "validate_dsv41_flash_profile"],
            dict(self.ns, partition_supported=partition),
        )
        validate = dep.validate_dsv41_flash_profile
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(c16.enabled() or dep.enabled())
            for expected in ("tp4_c16", "dep4", "", "DEP4"):
                with self.assertRaises(ValueError):
                    validate(expected)
            for profile, selected, other in (
                ("tp4_c16", "AITER_C16_PHASE2", "AITER_DEP4_PHASE2"),
                ("dep4", "AITER_DEP4_PHASE2", "AITER_C16_PHASE2"),
            ):
                os.environ[PROFILE] = profile
                self.assertIsNone(validate(profile))
                self.assertEqual(c16.enabled(), profile == "tp4_c16")
                self.assertEqual(dep.enabled(), profile == "dep4")
                with patch.dict(os.environ, {selected: "1", other: "0"}):
                    validate(profile)
                for override in ({selected: "0"}, {selected: "false"}, {other: "1"}):
                    with patch.dict(os.environ, override), self.assertRaises(
                        ValueError
                    ):
                        validate(profile)
                with self.assertRaises(ValueError):
                    validate("dep4" if profile == "tp4_c16" else "tp4_c16")
            partition.assert_not_called()
            validate("dep4", 0)
            partition.assert_called_once_with(0)
            partition.return_value = False
            with self.assertRaisesRegex(ValueError, "partition"):
                validate("dep4", 1)
            for key, wrong in (
                ("AITER_MEGAKERNEL", "1"),
                ("AITER_MOE_LOC", "1"),
                ("AITER_MOE_LOC", "2"),
                ("AITER_MOE_LOC", "3"),
                ("AITER_MOE_LOC", "invalid"),
                ("AITER_MOE_LOC", "off"),
                ("AITER_MOE_LOC", "none"),
                ("AITER_MOE_LOC", " 0 "),
                ("AITER_MOE_LOC", " "),
                ("AITER_IOD_PLACE", "0"),
                ("AITER_PREFILL_IOD", "1"),
                ("AITER_PREFILL_IOD", "invalid"),
                ("AITER_COMBINE_FUSE_SYNC", "1"),
                ("AITER_MEGA_S1F", "0"),
            ):
                with patch.dict(os.environ, {key: wrong}), self.assertRaisesRegex(
                    ValueError, key
                ):
                    validate("dep4")
            mega = load(FLY / "mega_iod_locality.py", ["mode"], {"os": os})
            for value in ("", "0"):
                with patch.dict(os.environ, AITER_MOE_LOC=value):
                    validate("dep4")
                    self.assertEqual(mega.mode(), 0)
            for profile in ("", "tp4_c16", "dep4"):
                for value in ("off", "none"):
                    with patch.dict(
                        os.environ, {PROFILE: profile, "AITER_MOE_LOC": value}
                    ), self.assertRaisesRegex(ValueError, "AITER_MOE_LOC"):
                        mega.mode()
            for value in ("", "0"):
                with patch.dict(os.environ, AITER_PREFILL_IOD=value):
                    validate("dep4")
            with patch.dict(os.environ, AITER_MLA_SPARSE_V41_H16_ASM="0"):
                validate("dep4")
            os.environ[PROFILE] = "tp4_c16"
            for value in ("", "0", "true"):
                with patch.dict(
                    os.environ, AITER_MLA_SPARSE_V41_H16_ASM=value
                ), self.assertRaisesRegex(ValueError, "H16_ASM"):
                    validate("tp4_c16")
            cfg.enabled = ("provider",)
            with self.assertRaisesRegex(ValueError, "plugins"):
                validate("tp4_c16")
            cfg.kill_switch = True
            with patch.dict(os.environ, AITER_MLA_SPARSE_V41_H16_ASM="1"):
                validate("tp4_c16")
            self.arch.assert_not_called()
            asm.assert_not_called()
            validate("tp4_c16", 0)
            self.arch.assert_called_once_with(0)
            asm.return_value = False
            with self.assertRaisesRegex(ValueError, "device 2"):
                validate("tp4_c16", 2)
            asm.return_value = True
            node_arch.return_value = "gfx950"
            with self.assertRaisesRegex(ValueError, "device 0"):
                validate("tp4_c16", 0)
            node_arch.return_value = "gfx1250-strict"
            self.arch.return_value = "gfx1250-strict"
            with self.assertRaisesRegex(ValueError, "device 1"):
                validate("tp4_c16", 1)
            compatible.return_value = False
            with self.assertRaisesRegex(ValueError, "tuning"):
                validate("tp4_c16")

    def test_c16_copy_buffers_before_launch(self):
        self.torch.float8_e4m3fn = "e4m3"
        self.torch.float8_e8m0fnu = "e8m0"
        self.torch.empty = Mock(return_value=Mock())
        scatter, gather = Mock(), Mock()
        self.ns.update(
            _scatter_routes={(288, 5): scatter}, _weighted_gather={(48, 10): gather}
        )
        ops = load(FLY / "c16_copy.py", ["materialize", "vhalf"], self.ns)
        routes = Tensor(48, 6, dtype="i32")
        weights = Tensor(48, 6, dtype="f32")
        grouped = Tensor(1, 4608, 5120)
        out = Tensor(48, 5120)
        payload = Tensor(48, 5120, dtype="e4m3")
        scale = Tensor(48, 160, dtype="u8")
        for bad in (
            Tensor(1),
            Tensor(47, 5120),
            Tensor(48, 5120, device=NS(type="cpu")),
        ):
            with self.assertRaises(ValueError):
                ops.vhalf(grouped, routes, weights, bad)
        with self.assertRaises(ValueError):
            ops.vhalf(grouped, Tensor(48, 6, dtype="f32"), weights, out)
        with self.assertRaises(ValueError):
            ops.materialize(payload, Tensor(48, 159, dtype="u8"), routes, 4608)
        with self.assertRaises(ValueError):
            ops.materialize(payload, scale, Tensor(48, 6, 0, dtype="i32"), 4608)
        with self.assertRaises(ValueError):
            ops.materialize(payload, scale, routes, 4607)
        other = NS(type="cuda", index=1)
        for bad in (Tensor(48, 6, dtype="f64"), Tensor(48, 6, device=other)):
            with self.assertRaises(ValueError):
                ops.vhalf(grouped, routes, bad, out)
        with self.assertRaises(ValueError):
            ops.materialize(
                payload, Tensor(48, 160, dtype="u8", device=other), routes, 4608
            )
        for tensor in (payload, scale, routes):
            with patch.object(
                tensor, "is_contiguous", return_value=False
            ), self.assertRaises(ValueError):
                ops.materialize(payload, scale, routes, 4608)
        for tensor in (grouped, routes, weights, out):
            with patch.object(
                tensor, "is_contiguous", return_value=False
            ), self.assertRaises(ValueError):
                ops.vhalf(grouped, routes, weights, out)
        for n, rows in ((97, 4608), (48, 8208)):
            ids = Tensor(n, 6, dtype="i32")
            with self.assertRaises(ValueError):
                ops.materialize(
                    Tensor(n, 5120, dtype="e4m3"), Tensor(n, 160, dtype="u8"), ids, rows
                )
            with self.assertRaises(ValueError):
                ops.vhalf(
                    Tensor(1, rows, 5120),
                    ids,
                    Tensor(n, 6, dtype="f32"),
                    Tensor(n, 5120),
                )
        gather.assert_not_called()
        scatter.assert_not_called()
        self.torch.empty.assert_not_called()
        self.assertIs(ops.vhalf(grouped, routes, weights, out), out)
        payload.view = scale.view = Mock()
        ops.materialize(payload, scale, routes, 4608)
        gather.assert_called_once()
        scatter.assert_called_once()

    def test_lamport_vote_and_shapes(self):
        def vote(votes, value, group):
            votes[:] = [value] * 4
            if dissent:
                votes[-1] = (value[0], (dissent, False))

        self.ns.update(
            dist=NS(all_gather_object=vote),
            plans_agree=lambda *a, **k: False,
            logger=Mock(),
            _LAMPORT_AR_1SHOT_MAX_BYTES={4: 1 << 20},
        )
        car = load(
            DIST / "custom_all_reduce.py",
            [
                "_init_fly_oneshot",
                "_tp4_policy",
                "_tp4_tensor",
                "_lamport_1shot_cap_bytes",
                "should_lamport_ar_gather_reduce_add",
                "lamport_ar_gather_reduce_add",
            ],
            self.ns,
            "CustomAllreduce",
        )()
        car.disabled, car.world_size, car.device, car.group = False, 4, GPU, object()
        car._is_gfx1250, car._lamport_ar_max_bytes = True, 1 << 20
        car._fly_oneshot_plan = lambda: "off"
        grouped, ids, weights = (
            Tensor(6400, 5120),
            Tensor(96, 6, dtype="i32"),
            Tensor(96, 6),
        )
        for profile, gfx, dissent, expected in (
            ("", "gfx1250", False, False),
            ("dep4", "gfx1250", False, False),
            ("tp4_c16", "gfx1250-strict", False, False),
            ("tp4_c16", "gfx1250", 1 << 19, False),
            ("tp4_c16", "gfx1250", False, True),
        ):
            os.environ[PROFILE], self.arch.return_value = profile, gfx
            car._init_fly_oneshot()
            self.assertEqual(car._tp4_plain, expected)
            self.assertEqual(
                car.should_lamport_ar_gather_reduce_add(grouped, ids, weights), expected
            )
        car.world_size = 8
        with self.assertRaises(ValueError):
            car.lamport_ar_gather_reduce_add(grouped, ids, weights)

    def test_plain_ar_priority(self):
        ca = NS(
            disabled=False,
            _tp4_plain=True,
            _tp4_tensor=lambda _: True,
            should_custom_plain_ar=lambda *_: True,
            select_lamport_ar=lambda _: (False, False),
            lamport_all_reduce=lambda *_: "lamport",
            custom_all_reduce=lambda *_: "stock",
        )
        comm = load(
            DIST / "communicator_cuda.py", ["all_reduce"], self.ns, "CudaCommunicator"
        )()
        comm.ca_comm, comm.gluon_ar_plain, comm.qr_comm = ca, None, None
        for shape in ((96, 7168), (0, 5120), (96, 1, 5120)):
            self.assertEqual(comm.all_reduce(Tensor(*shape)), "stock")
        for rows in (96, 97, 512):
            self.assertEqual(comm.all_reduce(Tensor(rows, 5120)), "lamport")
        ca.select_lamport_ar = lambda _: None
        self.assertEqual(comm.all_reduce(Tensor(512, 5120)), "stock")
        ca.select_lamport_ar = lambda _: (False, False)
        ca._tp4_plain = False
        self.assertEqual(comm.all_reduce(Tensor(96, 5120)), "stock")

    def _grouped_launcher(self):
        stock = "_scope.kernels.mxfp4_preshuffle_gfx1250_tdm"
        sys.modules[stock] = NS(
            launch_gemm_a8w4_tdm="stock",
            launch_gemm_a8w4_tdm_ep=None,
            placed_tdm_counts_fit=lambda *_: True,
        )
        sys.modules[stock + "_ext"] = NS(
            launch_gemm_a8w4_tdm="ext", launch_gemm_a8w4_tdm_ep=None
        )
        sys.modules["_scope.iod_locality"] = NS(
            lookup=lambda *_: (0, 0),
            phase_table=None,
            schedule_fits=None,
            mode=None,
        )
        sys.modules["_scope.mega_iod_locality"] = NS(placed_tile=lambda _: None)
        self.torch.cuda.Stream = type("Stream", (), {})
        launch = Mock()
        self.ns.update(
            fx=NS(BFloat16="bf16", Int32=int),
            ptr_arg=lambda t, *_: t,
            _run_compiled=launch,
            _SUPPORTED_CLUSTER_M=(1, 2, 4),
            _SUPPORTED_CLUSTER_N=(1, 2, 3, 4),
        )
        gemm = load(
            FLY / "grouped_gemm_mxfp4.py",
            [
                "flydsl_grouped_gemm_a8w4_masked",
                "_select_bool_env",
                "_select_tdm_b_th",
                "_select_cluster_m",
                "_select_cluster_n",
                "_select_num_waves_per_tensor_tdm",
                "resolve_persistent_workers",
                "_in_dep4_decode_scope",
            ],
            self.ns,
        )
        return gemm, launch

    def test_compact_tail_and_stock_abi(self):
        gemm, launch = self._grouped_launcher()
        args = [Tensor(16)] * 6
        kwargs = {
            "n_experts": 384,
            "contiguous_m": 16,
            "N": 5120,
            "K": 576,
            "tile_k": 128,
            "stream": 0,
        }
        for profile in ("", "dep4", "tp4_c16"):
            os.environ[PROFILE] = profile
            gemm.flydsl_grouped_gemm_a8w4_masked(*args, **kwargs)
            self.assertEqual(launch.call_args.args[0], "stock")
            self.assertEqual(len(launch.call_args.kwargs["specialization_key"]), 10)
            self.assertEqual(
                launch.call_args.kwargs["specialization_key"][-2:], ((), 2)
            )
            self.assertEqual(len(launch.call_args.args), 73)
        gemm.flydsl_grouped_gemm_a8w4_masked(*args, **kwargs, tp4_compact=True)
        self.assertEqual(launch.call_args.args[0], "ext")
        self.assertEqual(launch.call_args.args[-3:], (0, 0, 0))
        self.arch.return_value = "gfx950"
        with self.assertRaises(ValueError):
            gemm.flydsl_grouped_gemm_a8w4_masked(*args, **kwargs, tp4_compact=True)

    def test_wide_eps_cold_cache_falls_back(self):
        self._grouped_launcher()
        os.environ.update(AITER_DSV41_PROFILE="dep4", AITER_MOE_LOC_PW="1024")
        self.torch.cuda.stream = lambda _: nullcontext()
        self.torch.cuda.is_current_stream_capturing = lambda: False
        self.modules["_scope"].dep4 = NS(active=lambda: True, preparing=lambda: False)
        sys.modules["_scope.kernels.tensor_shim"] = NS(
            torch_stream=lambda s: s, _launcher_on=lambda fn, device: fn
        )
        sys.modules["_scope.kernels.mega_moe_gfx1250.s1f_stage1"] = NS(s1f_flag_m=int)
        sys.modules["_scope.iod_locality"] = NS(
            lookup=lambda *_: (1, 4),
            phase_table=None,
            schedule_fits=lambda *_: True,
            mode=lambda: 1,
        )
        stock = "_scope.kernels.mxfp4_preshuffle_gfx1250_tdm"
        sys.modules[stock].launch_gemm_a8w4_tdm_ep = lambda: "scatter"
        sys.modules[stock + "_ext"].launch_gemm_a8w4_tdm_ep = lambda: "ext_scatter"
        scatter = NS(
            shared_experts=None,
            world_size=4,
            max_tokens_per_rank=768,
            combine_quant_bits=0,
            compact_layout=True,
            compact_align_m=64,
            compact_recv_bound=3072,
            arena_handle=1,
            combine_input_offset=0,
            slot_stride_bytes=16384,
        )
        for sealed, reason in ((True, "sealed"), (False, "unprepared")):
            self.ns.update(_EPS_SEALED=sealed, _EPS_FALLBACKS={})
            self.ns["flydsl_grouped_gemm_a8w4_masked"](
                *([Tensor(16)] * 6),
                n_experts=96,
                contiguous_m=64,
                N=5120,
                K=2304,
                tile_k=128,
                stream=0,
                stage2_scatter=scatter,
                ep_destination_stride=768 * 6,
                eps_tile_src=Tensor(1, dtype="i32"),
            )
            self.assertEqual(self.ns["_run_compiled"].call_args.args[0], "scatter")
            self.assertEqual(self.ns["_EPS_FALLBACKS"], {reason + "_miss_tm64": 1})

    def test_prefill_iod(self):
        class Stock(Exception):
            pass

        self.ns.update(
            mxscale_w_scale_block=lambda *_: "32x32",
            dtypes=NS(bf16="bf16"),
            get_mxscale_bpreshuffle_config=Mock(side_effect=Stock),
        )
        iod = Mock(return_value=True)
        sys.modules["_scope.gemm_iod_prefill"] = NS(try_run_prefill_iod=iod)
        run = load(ROOT / "ops/gemm_op_a8w8.py", ["_gemm_mxscale_bpreshuffle"], self.ns)
        for profile, gfx, m, n, k, hit in (
            ("", "gfx1250", 3072, 32768, 1280, False),
            ("tp4_c16", "gfx1250", 3072, 32768, 1280, False),
            ("dep4", "gfx950", 3072, 32768, 1280, False),
            ("dep4", "gfx1250", 3072, 8192, 1280, False),
            ("dep4", "gfx1250", 255, 32768, 1280, False),
            ("dep4", "gfx1250", 3072, 32768, 1280, True),
            ("dep4", "gfx1250", 14336, 5120, 8192, True),
        ):
            os.environ[PROFILE], self.arch.return_value = profile, gfx
            args = (
                Tensor(m, k),
                Tensor(n, k),
                Tensor(m, k // 32),
                Tensor(n // 32, k // 32),
                Tensor(m, n),
            )
            iod.reset_mock()
            if hit:
                self.assertIs(run._gemm_mxscale_bpreshuffle(*args), args[-1])
            else:
                with self.assertRaises(Stock):
                    run._gemm_mxscale_bpreshuffle(*args)
            self.assertEqual(iod.called, hit)

    def test_h16_auto_pin_inverse_and_h64(self):
        self.ns.update(
            dtypes=NS(fp8="fp8", fp4x2="fp4"),
            _E8M0=("u8",),
            _V41_ASM_ROPE_DIM=64,
            _V41_ASM_ROPE_DTYPE="bf16",
            _OPUS_V41_KERNELS={},
            _v41_runtime_arch=self.arch,
            is_gfx1250_family=lambda g: g == "gfx1250",
            is_gfx1250_asm_supported=lambda: True,
            _check_backend=Mock(),
            _v41_tensor_layout=lambda *_: "contiguous",
            _asm_sparse_prefill_v41_h16=Mock(return_value="h16"),
        )
        mla = load(
            ROOT / "ops/mla_sparse_prefill.py",
            [
                "_v41_asm_eligible",
                "_v41_opus_eligible",
                "get_mla_sparse_prefill_v41_backend",
                "mla_sparse_prefill_v41",
                "try_mla_v41_h16_inv_rope",
            ],
            self.ns,
        )
        checks = load(
            ROOT / "ops/mla_sparse_prefill_v41_asm.py",
            ["_check_v41_h16_splits"],
            self.ns,
        )
        self.ns["_v41_asm"] = checks
        scale = 1 / math.sqrt(512)
        q, kv, u8 = (
            Tensor(48, 16, 512, dtype="fp8"),
            Tensor(4, 512, dtype="fp8"),
            Tensor(4, dtype="u8"),
        )
        args = (q, u8, u8, u8, u8, u8, kv, u8, u8, u8, None, scale)
        self.assertFalse(
            mla.try_mla_v41_h16_inv_rope(
                *args,
                positions=None,
                cos_cache=None,
                sin_cache=None,
                x_fp8=None,
                x_scale=None,
            )
        )
        for backend in (None, "asm"):
            for profile, gfx, split, hit in (
                ("", "gfx1250", None, False),
                ("dep4", "gfx1250", 1, False),
                ("tp4_c16", "gfx950", 1, False),
                ("tp4_c16", "gfx1250", 2, False),
                ("tp4_c16", "gfx1250", 1, True),
            ):
                os.environ[PROFILE], self.arch.return_value = profile, gfx
                kw = {"out": q, "num_kv_splits": split, "backend": backend}
                if hit:
                    self.assertEqual(mla.mla_sparse_prefill_v41(*args, **kw), "h16")
                elif split == 2:
                    with self.assertRaisesRegex(ValueError, "H16 asm supports S1 only"):
                        mla.mla_sparse_prefill_v41(*args, **kw)
                else:
                    with self.assertRaises(RuntimeError):
                        mla.mla_sparse_prefill_v41(*args, **kw)
        os.environ.pop(PROFILE)
        self.assertEqual(
            mla.get_mla_sparse_prefill_v41_backend(
                GPU,
                (48, 64, 512),
                unified_kv_dtype="u8",
                q_dtype="bf16",
                softmax_scale=scale,
            ),
            "asm",
        )

    def test_placed_projection_profiles(self):
        cfg = {
            "tile_n": 128,
            "tile_k": 128,
            "k_pipe": 0,
            "b_nt": 0,
            "cluster_m": 1,
            "cluster_n": 1,
            "pipelined": 0,
        }
        self.ns.update(
            _parse_bmm_mx32_kernel_name_cached=lambda n: (
                (None, "bad") if n.endswith("_pl") else (cfg, None)
            )
        )
        bmm = load(
            FLY / "batched_gemm_a8w8_gfx1250.py",
            [
                "_run_placed_projection",
                "parse_bmm_mx32_kernel_name",
                "_parse_placed_mx32_kernel_name",
            ],
            self.ns,
        )
        self.assertEqual(bmm.parse_bmm_mx32_kernel_name("stock"), cfg)
        self.assertIsNone(bmm.parse_bmm_mx32_kernel_name("stock_pl"))
        c16, dep4 = Mock(), Mock()
        self.modules["_scope"].c16_phase2 = NS(
            active=lambda: True, attention_config=c16
        )
        self.modules["_scope"].dep4 = NS(
            active=lambda: True,
            projection_name=dep4,
            _Q=(1, 32768, 1280),
            _IDX_FLASH=(1, 4096, 1280),
            _A=(),
            _O=(),
            _GATE=(),
            _QKV=(),
            _DOWN=(),
        )
        for profile, gfx, n, expected in (
            ("", "gfx1250", 4096, (False, False)),
            ("DEP4", "gfx1250", 4096, (False, False)),
            ("dep4", "gfx1250-strict", 4096, (False, False)),
            ("dep4", "gfx1250", 8192, (False, False)),
            ("tp4_c16", "gfx1250", 4096, (True, False)),
            ("dep4", "gfx1250", 4096, (False, True)),
        ):
            os.environ[PROFILE], self.arch.return_value = profile, gfx
            c16.reset_mock()
            dep4.reset_mock()
            c16.return_value = dep4.return_value = None
            x = Tensor(48, 1, 1280)
            self.assertFalse(
                bmm._run_placed_projection(
                    x, Tensor(1, n, 1280), x, x, x, None, "", "bf16"
                )
            )
            self.assertEqual((c16.called, dep4.called), expected)
        self.assertIsNone(bmm.parse_bmm_mx32_kernel_name("stock_pl"))
        self.assertEqual(bmm._parse_placed_mx32_kernel_name("stock_pl")["pipelined"], 1)
        self.assertEqual(bmm.parse_bmm_mx32_kernel_name("stock"), cfg)

    def test_eps_provenance_and_stride(self):
        active = Mock(return_value=True)
        self.modules["_scope"].dep4 = NS(active=active)
        gemm = load(FLY / "grouped_gemm_mxfp4.py", ["_in_dep4_decode_scope"], self.ns)
        scatter = NS(world_size=4, max_tokens_per_rank=96)
        for profile, gfx, world, experts, topk, decode, expected in (
            ("", "gfx1250", 4, 96, 6, True, False),
            ("tp4_c16", "gfx1250", 4, 96, 6, True, False),
            ("dep4", "gfx950", 4, 96, 6, True, False),
            ("dep4", "gfx1250", 8, 96, 6, True, False),
            ("dep4", "gfx1250", 4, 96, 3, True, False),
            ("dep4", "gfx1250", 4, 96, 6, False, False),
            ("dep4", "gfx1250", 4, 96, 6, True, True),
            ("dep4", "gfx1250", 4, 32, 3, True, True),
        ):
            os.environ[PROFILE], self.arch.return_value = profile, gfx
            scatter.world_size, active.return_value = world, decode
            self.assertEqual(
                gemm._in_dep4_decode_scope(Tensor(), scatter, experts, 96 * topk),
                expected,
            )

    def test_tp4_compact_requires_explicit_recipe(self):
        self.modules["_scope"].c16_phase2 = NS(
            enabled=lambda: True, moe_args=lambda *_: None
        )
        self.ns["tp4_compact_compatible"] = lambda: True
        self.ns.update(
            ActivationType=NS(Silu=1),
            _flydsl_dispatch_context=lambda: None,
            _grouped_a8w4_tdm_moe=Mock(return_value="compact"),
        )
        moe = load(
            FLY / "grouped_moe_gfx1250.py", ["tp4_compact_moe", "_tp4_tiles"], self.ns
        )
        weights = [
            Tensor(*s)
            for s in (
                (384, 1152, 2560),
                (384, 5120, 288),
                (384, 36, 5120),
                (384, 160, 640),
            )
        ]
        for w in weights:
            w.element_size = lambda: 1
        args = (Tensor(48, 5120), *weights[:2], Tensor(48, 6), Tensor(48, 6))
        kw = {
            "w1_scale": weights[2],
            "w2_scale": weights[3],
            "activation": 1,
            "swiglu_limit": 10,
            "decode": True,
        }
        for profile, gfx in (
            ("", "gfx1250"),
            ("dep4", "gfx1250"),
            ("tp4_c16", "gfx950"),
        ):
            os.environ[PROFILE], self.arch.return_value = profile, gfx
            with self.assertRaises(ValueError):
                moe.tp4_compact_moe(*args, **kw)
        self.arch.return_value = "gfx1250"
        with self.assertRaises(ValueError):
            moe.tp4_compact_moe(*args[:-1], Tensor(48, 3), **kw)
        self.assertEqual(moe.tp4_compact_moe(*args, **kw), "compact")
        self.assertTrue(moe._grouped_a8w4_tdm_moe.call_args.kwargs["tp4_compact"])


if __name__ == "__main__":
    unittest.main()
