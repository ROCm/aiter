# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-rank gfx1250 compact EP scatter: S1F descriptors vs. stock psum."""

import ast
import importlib.util
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "aiter/ops/flydsl"
MEGA = ROOT / "kernels/mega_moe_gfx1250"


class _DeviceTensor(torch.Tensor):
    """CPU storage with device metadata for host guards; never launch with it."""

    device = torch.device("cuda:2")
    is_cuda = True


def _host_ids(size):
    return torch.zeros(size, dtype=torch.int32, device="cpu").as_subclass(_DeviceTensor)


@pytest.fixture
def host(monkeypatch):
    """Exercise real host selection and pointer ordering without ROCm or a JIT."""
    for name in (
        "AITER_DSV41_PROFILE",
        "AITER_DEP4_PHASE2",
        "AITER_EPS_DIRECT",
        "AITER_GROUPED_GEMM_MXFP4_EXT",
        "AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM",
        "AITER_TDM_NUM_BUFFERS",
        "AITER_TDM_NUM_BUFFERS2",
        "AITER_FLYDSL_MMA_PRIO",
        "AITER_EPS_PW_OVERRIDE",
    ):
        monkeypatch.delenv(name, raising=False)

    def module(name, **attrs):
        obj = ModuleType(name)
        vars(obj).update(attrs)
        monkeypatch.setitem(sys.modules, name, obj)
        return obj

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        obj = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, obj)
        spec.loader.exec_module(obj)
        return obj

    prefix = "_grouped_host"
    fx = module(
        "flydsl.expr",
        Stream=lambda x: x,
        Float16=torch.float16,
        BFloat16=torch.bfloat16,
        Uint8=torch.uint8,
        Int32=int,
        Int64=torch.int64,
    )
    module("flydsl.expr.typing", T=SimpleNamespace(i32="i32"))
    mlir = module("flydsl._mlir")
    dialects = module(
        "flydsl._mlir.dialects", llvm=module("flydsl._mlir.dialects.llvm")
    )
    mlir.dialects = dialects
    fx.typing = sys.modules["flydsl.expr.typing"]
    module("flydsl", expr=fx, _mlir=mlir)
    module(
        "aiter.jit.utils.chip_info",
        get_gfx_runtime_device=Mock(return_value="gfx1250"),
        get_cu_num=lambda: 256,
    )
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", Mock(return_value=False)
    )
    package = module(prefix, __path__=[str(ROOT)])
    package.dep4 = load(prefix + ".dep4", ROOT / "dep4.py")
    load(prefix + ".shared_expert", ROOT / "shared_expert.py")
    module(prefix + ".kernels", __path__=[str(ROOT / "kernels")])
    module(prefix + ".kernels.iod", __path__=[str(ROOT / "kernels/iod")])
    load(prefix + ".kernels.iod.compact_math", ROOT / "kernels/iod/compact_math.py")
    load(prefix + ".kernels.iod.device", ROOT / "kernels/iod/device.py")
    mega = prefix + ".kernels.mega_moe_gfx1250"
    module(mega, __path__=[str(MEGA)])
    types = load(mega + ".types", MEGA / "types.py")
    iod = load(prefix + ".iod_locality", ROOT / "iod_locality.py")
    module(prefix + ".mega_iod_locality", placed_tile=lambda _: None)
    stage = module(mega + ".s1f_stage1")
    tree = ast.parse((MEGA / "s1f_stage1.py").read_text())
    tree.body = [
        n
        for n in tree.body
        if (
            isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "") in {"FLAG_M", "FLAG_M_SMALL"}
        )
        or (isinstance(n, ast.FunctionDef) and n.name == "s1f_flag_m")
    ]
    FunctionType(compile(tree, "s1f_stage1.py", "exec"), vars(stage))()
    module(
        prefix + ".kernels.tensor_shim",
        _launcher_on=lambda fn, device: fn,
        _run_compiled=Mock(),
        current_stream_arg=lambda: 0,
        torch_stream=lambda s: s,
        ptr_arg=lambda t, *args: t,
    )
    stock = module(
        prefix + ".kernels.mxfp4_preshuffle_gfx1250_tdm",
        launch_gemm_a8w4_tdm="stock",
        launch_gemm_a8w4_tdm_ep=lambda: "scatter",
    )
    path = ROOT / "kernels/mxfp4_preshuffle_gfx1250_tdm.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"tdm_wave_groups", "placed_tdm_counts_fit"}
    ]
    FunctionType(compile(tree, str(path), "exec"), vars(stock))()
    module(
        prefix + ".kernels.mxfp4_preshuffle_gfx1250_tdm_ext",
        launch_gemm_a8w4_tdm="stock_ext",
        launch_gemm_a8w4_tdm_ep=lambda: "scatter_ext",
    )
    grouped = load(prefix + ".grouped_gemm_mxfp4", ROOT / "grouped_gemm_mxfp4.py")
    return grouped, iod, stage, types.Stage2ScatterContext


E, N, K = 8, 5120, 2304
ROUTES, STRIDE = 256, 16384
CAP = ROUTES + E * 128
GEOMETRY = {"npes": 1, "experts_per_rank": E, "max_routes": ROUTES}


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for name in (
        "AITER_TDM_B_TH",
        "AITER_TDM_NEXT_STAGE_PREFETCH",
        "AITER_GROUPED_GEMM_AS_PROLOGUE",
        "AITER_FLYDSL_PERSISTENT_WORKERS",
        "AITER_FLYDSL_PERSISTENT_WORKERS1",
        "AITER_FLYDSL_PERSISTENT_WORKERS2",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AITER_MOE_LOC_PW", "1024")
    monkeypatch.setenv("AITER_FLYDSL_MXFP4_CLUSTER_N", "1")
    monkeypatch.setenv("AITER_FLYDSL_MXFP4_CLUSTER_M", "1")


def _observe_modes(monkeypatch, grouped):
    modes = []
    original = grouped._run_compiled

    def run(exe, *args, specialization_key):
        if len(specialization_key) == 12:
            assert args[-3:] == specialization_key[-3:]
            modes.append(args[-1])
        else:
            assert len(specialization_key) == 10
            modes.append(0)
        return original(exe, *args, specialization_key=specialization_key)

    monkeypatch.setattr(grouped, "_run_compiled", run)
    return modes


def test_direct_selector(monkeypatch, host):
    """Exercise host guards independently of stock kernel shape restrictions."""
    grouped, iod_locality, s1f_stage1, Stage2ScatterContext = host
    # Wide bucket: exercise the non-profiled EPS path, not the seven decode keys.
    dep4 = sys.modules[grouped.__package__ + ".dep4"]
    ids = _host_ids(96)
    rows = 32768
    src = _host_ids(rows // 16)
    ctx = Stage2ScatterContext(
        17, 256, STRIDE, 1024, 4, ids, True, compact_align_m=16, compact_recv_bound=4096
    )
    stride = 6 * ctx.max_tokens_per_rank
    monkeypatch.setattr(iod_locality, "lookup", lambda *args: (1, 4))
    monkeypatch.setattr(iod_locality, "mode", lambda: 1)
    launch = grouped._run_compiled

    def check(expected, *, scoped=True, prepare=True, inputs=None, **kwargs):
        opts = {
            "n_experts": 96,
            "contiguous_m": rows,
            "N": N,
            "K": K,
            "tile_m": 16,
            "tile_n": 512,
            "tile_k": 128,
            "stage2_scatter": ctx,
            "ep_destination_stride": stride,
            "ep_row_map": ids,
            "eps_tile_src": src,
            "waves_per_tensor_tdm": 2,
            "stream": 0,
        } | kwargs
        inputs = inputs or [ids] * 6
        launch.reset_mock()
        with dep4.decode_scope(prepare=prepare) if scoped else nullcontext():
            grouped.flydsl_grouped_gemm_a8w4_masked(*inputs, **opts)
        launch.assert_called_once()
        args, kw = launch.call_args
        key = kw["specialization_key"]
        if expected:
            assert args[0] == "scatter_ext" and args[26] is src
            assert len(key) == 12 and key[-4] == ids.device.index
            assert key[-3:] == args[-3:] == (0, 0, expected)
        else:
            stock = "scatter" if opts["stage2_scatter"] is not None else "stock"
            assert args[0] == stock and len(key) == 10 and len(args) == 73
            assert key[-1] == inputs[0].device.index
            assert key[-2] == args[-7]
            if not key[-2]:
                assert args[-1] == 0 and all(a is args[22] for a in args[-6:-1])
            assert args[26] is opts.get("quant_scale", inputs[0])
            assert not any(arg is src for arg in args)

    phase = _host_ids(16)
    table = Mock(return_value=phase)
    monkeypatch.setattr(iod_locality, "phase_table", table)
    check(0, waves_per_tensor_tdm=4)
    assert launch.call_args.kwargs["specialization_key"][3][3] == 2
    assert launch.call_args.args[55] is ids
    table.assert_not_called()
    check(0)  # No opt-ins: stock ABI, even with an eligible descriptor.
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    check(0)
    for value in ("", "unknown", "0", "direct", "true", "01"):
        monkeypatch.setenv("AITER_EPS_DIRECT", value)
        check(0)
    monkeypatch.setenv("AITER_EPS_DIRECT", "1")
    inputs = [_host_ids(96) for _ in range(6)]
    row_map = _host_ids((rows, 2))
    check(8, inputs=inputs, ep_row_map=row_map)
    grouped.get_gfx_runtime_device.assert_called_once_with(ids.device.index)

    # Use the real stage-2 spec/buffers, bypassing only CUDA preparation.
    cls = sys.modules[grouped.__package__ + ".shared_expert"].SharedExperts
    shared = cls.__new__(cls)
    shared.x = torch.empty((2, N), device="cpu")
    shared.output = torch.empty((1, 2, N), dtype=torch.bfloat16, device="cpu")
    shared.a2 = torch.ones((1, 2, 128), device="cpu")
    shared.a2[:, 1] = -2
    shared.a2 = shared.a2.to(torch.float8_e4m3fn)
    # Constant B is invariant under the stock (16, 16) preshuffle.
    shared.w2 = torch.full((1, N, 128), 0.5, device="cpu").to(torch.float8_e4m3fn)
    shared.w_scale_1x32 = False
    shared.a2_scale = torch.full((1, 2, 4), 127, dtype=torch.uint8, device="cpu")
    shared.w2_scale = torch.full((1, N // 32, 4), 127, dtype=torch.uint8, device="cpu")
    shared.a2_scale[0, 1, 0] = 128
    shared.w2_scale[0, 1, 0] = 126
    shared_ctx = replace(ctx, shared_experts=shared)

    def dequant(values, scales):
        factors = torch.exp2(scales.float() - 127)
        return values.float() * factors.repeat_interleave(32, -1)

    def shared_launch(enabled):
        monkeypatch.setenv("AITER_EPS_DIRECT", enabled)
        check(0, inputs=inputs, ep_row_map=row_map, stage2_scatter=shared_ctx)
        args, kw = launch.call_args
        key = kw["specialization_key"]
        assert key[5][4] == key[5][-1] == 0 and key[5][-2] == 1
        assert args[18] is inputs[5] and args[40] is row_map
        spec, out, a, b, sa, sb, m = args[-7:]
        assert key[-2:] == (spec, ids.device.index)
        assert spec == (1, N, 128, False) and m == 2
        assert out is shared.output and a is shared.a2 and b is shared.w2
        assert sa is shared.a2_scale and sb is shared.w2_scale
        # CPU reference for shared-down columns 0 and 32, not a kernel result.
        x = dequant(a[0, :m], sa[0, :m])
        w = dequant(b[0, :64:32], sb[0, :2])
        assert (x @ w.T).tolist() == [[64, 56], [-160, -128]]
        return args, kw

    assert shared_launch("0") == shared_launch("1")

    foreign = sys.modules[grouped.__package__ + ".mega_iod_locality"]
    with monkeypatch.context() as patch:
        patch.setattr(foreign, "placed_tile", lambda _: (256, 256))
        with pytest.raises(ValueError, match="megakernels"):
            check(0)
        launch.assert_not_called()
    check(0, scoped=False)
    check(0, prepare=False)
    assert grouped.eps_direct_stats()["fallbacks_by_reason"] == {
        "unprepared_miss_tm16": 1
    }
    for name, wrong in (("AITER_DSV41_PROFILE", "tp4_c16"), ("AITER_DEP4_PHASE2", "0")):
        with monkeypatch.context() as patch:
            patch.delenv(name)
            check(8 if name == "AITER_DEP4_PHASE2" else 0)
            patch.setenv(name, wrong)
            check(0)
    with monkeypatch.context() as patch:
        patch.setattr(grouped, "get_gfx_runtime_device", lambda _: "gfx942")
        check(0)
    with monkeypatch.context() as patch:
        patch.setattr(torch.version, "hip", None)
        check(0)
    cpu = torch.zeros(96, dtype=torch.int32)
    check(
        0,
        inputs=[cpu] * 6,
        ep_row_map=cpu,
        eps_tile_src=torch.zeros(rows // 16, dtype=torch.int32),
    )
    for idx in range(6):
        inputs = [ids] * 6
        inputs[idx] = cpu
        check(0, inputs=inputs)
    check(0, ep_row_map=cpu)
    for tile in (32, 64):
        check(8, tile_m=tile, stage2_scatter=replace(ctx, compact_align_m=tile))
    check(0, stage2_scatter=replace(ctx, combine_quant_bits=8))
    check(0, m_expert_tile_map=ids)
    check(0, packed_expert_map=1)
    check(0, post_gemm2_rmsnorm=True)
    for tile in (96, 128, 256):
        check(0, tile_m=tile, stage2_scatter=replace(ctx, compact_align_m=tile))
    for invalid in (
        None,
        src[:-1],
        src.long(),
        src.repeat(2)[::2],
        torch.empty(src.shape, dtype=torch.int32, device="meta"),
    ):
        check(0, eps_tile_src=invalid)
    check(0, stage2_scatter=None)
    check(0, stage2_scatter=replace(ctx, compact_layout=False))
    check(0, stage2_scatter=replace(ctx, compact_align_m=32))
    for world_size in (1, 2, 8, 9):
        check(0, stage2_scatter=replace(ctx, world_size=world_size))
    for bad_stride in (0, 3 * ctx.max_tokens_per_rank, stride - 1, stride + 1):
        check(0, ep_destination_stride=bad_stride)
    # The 32-expert/top-3 communicator is valid DEP4, but not EPS mode 8.
    check(0, n_experts=32, ep_destination_stride=3 * ctx.max_tokens_per_rank)
    check(0, n_experts=8)
    check(0, K=2048)
    check(0, N=4096)
    check(0, gemm_stage=1)
    check(0, n_experts=256)
    check(0, m_align=32)
    check(0, stage1_act=1, gemm_stage=2)
    check(0, stage1_quant_out=1)
    check(0, quant_scale=ids)
    monkeypatch.setenv("AITER_FLYDSL_MXFP4_CLUSTER_N", "2")
    check(0)
    monkeypatch.setenv("AITER_FLYDSL_MXFP4_CLUSTER_N", "1")
    monkeypatch.setenv("AITER_FLYDSL_MXFP4_CLUSTER_M", "2")
    monkeypatch.setenv("AITER_MOE_LOC_PW", "2048")
    check(0)
    monkeypatch.setenv("AITER_FLYDSL_MXFP4_CLUSTER_M", "1")
    monkeypatch.setenv("AITER_MOE_LOC_PW", "512")
    check(0)
    monkeypatch.setenv("AITER_MOE_LOC_PW", "1024")
    monkeypatch.setattr(iod_locality, "mode", lambda: 2)
    check(0)
    monkeypatch.setattr(iod_locality, "mode", lambda: 1)
    with monkeypatch.context() as patch:
        patch.setattr(s1f_stage1, "s1f_flag_m", lambda tile: 32)
        check(0)
    check(8)
    table.assert_not_called()
    with monkeypatch.context() as patch:
        patch.setattr(iod_locality, "lookup", lambda *args: (2, 4))
        for expected in (0, 8):
            check(expected, scoped=bool(expected))
            assert launch.call_args.args[55] is phase
            assert launch.call_args.kwargs["specialization_key"][5][-2] == 2
        assert table.call_count == 2
    # A half-k128 tail alone never opts an unrelated scatter into the TP4 ABI.
    monkeypatch.setattr(iod_locality, "lookup", lambda *args: (0, 0))
    check(0)
    check(0, K=2368)
    for value in ("1", "0"):
        monkeypatch.setenv("AITER_GROUPED_GEMM_MXFP4_EXT", value)
        check(0, K=2368)


def test_eps_preload_wave_count(host, monkeypatch):
    grouped, iod, _, _ = host
    monkeypatch.setattr(iod, "lookup", lambda *a: (1, 4))
    monkeypatch.setattr(iod, "mode", lambda: 1)
    ids = _host_ids(96)
    grouped.flydsl_grouped_gemm_a8w4_masked(
        *([ids] * 6),
        n_experts=96,
        contiguous_m=2048,
        N=N,
        K=K,
        tile_m=64,
        tile_n=512,
        tile_k=128,
        tdm_as_in_prologue=1,
        waves_per_tensor_tdm=4,
        stream=0,
    )
    base = grouped._run_compiled.call_args.kwargs["specialization_key"]
    assert base[-2:] == ((), ids.device.index)
    base = base[:-2]
    assert base[3][3:5] == (4, 1)
    for make_spec in (grouped._eps_spec, grouped._eps_stock_spec):
        for profile in grouped._EPS_PROFILES:
            tdm = make_spec(base, profile)[3]
            assert tdm[3] == (4 if tdm[4] else 2)


def test_c16_route_device_cache(host, monkeypatch):
    grouped, _, _, _ = host
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    factory = Mock()
    scan = grouped.__package__ + ".kernels.moe_contiguous_psum_c16"
    monkeypatch.setitem(
        sys.modules, scan, SimpleNamespace(build_c16_route_psum_module=factory)
    )
    path = ROOT / "grouped_moe_gfx1250.py"
    tree = ast.parse(path.read_bytes())
    tree.body = [n for n in tree.body if getattr(n, "name", None) == "_c16_route_psum"]
    ns = dict(
        vars(grouped),
        torch=SimpleNamespace(
            version=torch.version, int32=torch.int32, empty=Mock(return_value=Mock())
        ),
    )
    FunctionType(compile(tree, str(path), "exec"), ns)()
    ids = _host_ids(48 * 6).view(48, 6)
    for index in (0, 1, 0):
        monkeypatch.setattr(_DeviceTensor, "device", torch.device("cuda", index))
        ns["_c16_route_psum"](ids, 6336, None, None)
        factory.lazy.assert_called_with(False, False, ids.device)


@pytest.mark.parametrize("first", [4, 24, 96, 192, 576, 1536])
@pytest.mark.parametrize("backend", [1, 2])
@pytest.mark.parametrize("waves", [2, 4])
def test_decode_preload_and_seal(host, monkeypatch, first, backend, waves):
    """Preload strips live pointers/streams, preserves the decode profiles, and seals."""
    grouped, iod, _, context = host
    monkeypatch.setenv("AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM", str(waves))
    grouped.reset_eps_direct_stats()
    grouped.seal_eps_direct(False)
    prefix = grouped.__package__
    shim = sys.modules[prefix + ".kernels.tensor_shim"]
    ext = sys.modules[prefix + ".kernels.mxfp4_preshuffle_gfx1250_tdm_ext"]
    stock_mod = sys.modules[prefix + ".kernels.mxfp4_preshuffle_gfx1250_tdm"]

    class FakePtr:
        def __init__(self, element_type, ptr, address_space=0, alignment=16):
            self.element_type = element_type
            self.ptr = ptr
            self.address_space = address_space
            self.alignment = alignment

    class FakeStream:
        _is_stream_param = True

        def __init__(self, handle):
            self.handle = handle

    exe = ModuleType("cold_launcher")
    stock_exe = Mock(name="stock_ep")
    stock_exe._cf_by_specialization = {}
    ext.launch_gemm_a8w4_tdm_ep = lambda: exe
    stock_mod.launch_gemm_a8w4_tdm_ep = lambda: stock_exe
    shim.PointerJitArg = FakePtr
    monkeypatch.setattr(grouped, "ptr_arg", lambda t, dt=torch.uint8: FakePtr(dt, t))
    dep4 = sys.modules[prefix + ".dep4"]
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setenv("AITER_EPS_DIRECT", "1")
    capturing = torch.cuda.is_current_stream_capturing
    shim._preload_compiled = Mock(return_value=None)
    shim.ir = Mock()
    shim.ir.Context.current = None
    shim.flyc = Mock()
    monkeypatch.setattr(iod, "mode", lambda: 1)
    ids = _host_ids(96)
    src = _host_ids(128)
    ctx = context(17, 256, STRIDE, 512, 4, ids, True)
    phase = _host_ids(16)
    monkeypatch.setattr(iod, "lookup", lambda *a: (backend, 4))
    monkeypatch.setattr(iod, "phase_table", lambda w: phase)
    expected = {
        4: (16, 256, 4, 0, 0, 1024, 0),
        8: (16, 256, 3, 0, 0, 1024, 0),
        16: (16, 256, 2, 0, 0, 1024, 0),
        24: (16, 512, 4, 0, 1, 1024, 0),
        25: (16, 512, 2, 0, 1, 1024, 0),
        96: (16, 512, 2, 0, 1, 1024, 0),
        128: (16, 512, 2, 0, 1, 1024, 0),
        192: (16, 512, 2, 0, 1, 1024, 0),
        384: (16, 512, 2, 0, 1, 1024, 0),
        385: (16, 512, 2, 0, 1, 1024, 0),
        576: (32, 512, 2, 1, 1, 1024, 0),
        1024: (32, 512, 2, 1, 1, 1024, 0),
        1536: (32, 512, 2, 1, 1, 1024, 0),
        2048: (64, 512, 2, 1, 1, 1024, 0),
    }
    launches = []

    def check_args(args, key, *, placeholder=False):
        if placeholder:
            assert all(a.ptr is None for a in args if isinstance(a, FakePtr))
            assert isinstance(args[6], FakeStream) and args[6].handle is None
        else:
            assert args[54].ptr is (phase if backend == 2 else ids)
            assert isinstance(args[25], FakePtr) and args[25].ptr is src
            assert isinstance(args[6], FakeStream) and args[6].handle == 99
        assert args[-3:] == (0, 0, 8)
        assert len(key) == 12 and key[-4:] == (ids.device.index, 0, 0, 8)
        assert args[36:38] == (6 * ctx.max_tokens_per_rank, 4)
        assert args[8:17] == key[0] and args[26:32] == key[3]
        assert args[29] == (waves if args[30] else 2)
        assert args[32:39] == key[4] and args[42:54] == key[5]
        assert (args[55], args[57:65]) == key[6:8]
        assert (args[9], args[52]) == (args[57], backend)
        return tuple(args[i] for i in (9, 10, 15, 30, 31, 46, 64))

    def run(launcher, *args, specialization_key):
        assert launcher is exe
        launches.append(check_args(args, specialization_key))
        if grouped.eps_direct_stats()["sealed"]:
            assert callable(exe._cf_by_specialization[specialization_key])
        else:
            exe._cf_by_specialization[specialization_key] = Mock()

    monkeypatch.setattr(grouped, "_run_compiled", run)

    def call(recv, arena=17, *, prepare=False, scoped=True):
        with dep4.decode_scope(prepare=prepare) if scoped else nullcontext():
            dispatch(recv, arena)

    def dispatch(recv, arena):
        tm, tn, *_ = expected[recv]
        grouped.flydsl_grouped_gemm_a8w4_masked(
            *([ids] * 6),
            n_experts=96,
            contiguous_m=2048,
            N=N,
            K=K,
            tile_m=tm,
            tile_n=tn,
            tile_k=65536 // tn,
            a_is_fp4=1,
            num_buffers=2,
            tdm_b_th=int(tm != 16),
            tdm_as_in_prologue=int(tm == 64),
            stage2_scatter=replace(
                ctx, arena_handle=arena, compact_align_m=tm, compact_recv_bound=recv
            ),
            ep_destination_stride=6 * ctx.max_tokens_per_rank,
            ep_row_map=ids,
            eps_tile_src=src,
            stream=FakeStream(99),
        )

    # Unprepared decode steps must not trigger 7-kernel preload JIT.
    monkeypatch.setattr(grouped, "_run_compiled", Mock())
    call(first)
    assert shim.flyc.compile.call_count == 0
    assert grouped._run_compiled.call_args.args[0] is stock_exe
    grouped.reset_eps_direct_stats()
    monkeypatch.setattr(grouped, "_run_compiled", run)

    # Warmup preloads all 6 peer profiles with null pointers and null streams.
    call(first, prepare=True)
    assert launches == [expected[first]]
    assert len(exe._cf_by_specialization) == 7
    for invocation, key in zip(
        shim.flyc.compile.call_args_list, exe._cf_by_specialization
    ):
        assert invocation.kwargs == {"compile_only": True}
        assert (
            check_args(invocation.args[1:], key, placeholder=True) in expected.values()
        )
    assert shim.flyc.compile.call_count == 6
    capturing.return_value = True
    grouped.seal_eps_direct()
    for recv, policy in expected.items():
        call(recv)
        assert launches[-1] == policy
    assert shim.flyc.compile.call_count == 6
    assert grouped.eps_direct_stats()["fallbacks_total"] == 0

    # Cold stock handle under capture raises explicitly; prewarmed stock falls back cleanly.
    monkeypatch.setattr(grouped, "_run_compiled", Mock())
    with pytest.raises(RuntimeError, match="cold stock handle"):
        call(first, arena=18)
    capturing.return_value = False
    call(first, arena=18)
    assert grouped._run_compiled.call_args.args[0] is stock_exe
    assert grouped._run_compiled.call_args.args[26].ptr is ids

    stock_key = grouped._run_compiled.call_args.kwargs["specialization_key"]
    assert stock_key[-2:] == ((), ids.device.index)
    stock_exe._cf_by_specialization[stock_key] = Mock()
    capturing.return_value = True
    grouped._run_compiled.reset_mock()
    call(first, arena=18)
    args, kw = grouped._run_compiled.call_args
    assert args[0] is stock_exe and len(args) == 73 and args[-1] == 0
    assert kw["specialization_key"] == stock_key
    capturing.return_value = False
    grouped.seal_eps_direct(False)
    monkeypatch.setattr(grouped, "_run_compiled", Mock())
    call(first, scoped=False)
    assert grouped._run_compiled.call_args.args[0] is stock_exe
    # Even a warm specialization must not leak across an unset profile.
    monkeypatch.delenv("AITER_DSV41_PROFILE")
    grouped._run_compiled.reset_mock()
    call(first, prepare=True)
    grouped._run_compiled.assert_called_once()
    args, kw = grouped._run_compiled.call_args
    assert args[0] is stock_exe and args[26].ptr is ids
    assert len(kw["specialization_key"]) == 10 and shim.flyc.compile.call_count == 6


@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("placed", [False, True])
def test_c16_launch_identity(host, monkeypatch, up, placed):
    grouped, iod, _, _ = host
    ids = _host_ids(3072 if placed else 896)
    slot = _host_ids(1) if placed else None
    opts = {
        "n_experts": 384,
        "contiguous_m": 6336,
        "N": 1152 if up else 5120,
        "K": 5120 if up else 576,
        "tile_m": 16,
        "tile_n": 128 if up else 256,
        "tile_k": 128,
        "n_warp": 2,
        "num_buffers": 2,
        "stage1_act": int(up),
        "stage1_quant_out": int(up),
        "quant_scale": ids if up else None,
        "c16_direct": True,
        "c16_slot": slot,
        "stream": 0,
    }

    def call(*, inputs=None, **extra):
        grouped.flydsl_grouped_gemm_a8w4_masked(
            *(inputs or [ids] * 6), **(opts | extra)
        )

    # An explicit private layout cannot silently run on the stock ABI.
    for profile in (None, "dep4"):
        if profile is not None:
            monkeypatch.setenv("AITER_DSV41_PROFILE", profile)
        with pytest.raises(ValueError, match="invalid compact TP4 GEMM dispatch"):
            call()
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    call()
    grouped.get_gfx_runtime_device.assert_called_once_with(ids.device.index)
    args, kwargs = grouped._run_compiled.call_args
    assert args[0] == "stock_ext" and args[-3:] == (1, int(placed), 0)
    assert kwargs["specialization_key"][-4:] == (ids.device, *args[-3:])
    if placed:
        assert args[22] is slot
    for extra in (
        {"m_expert_tile_map": ids},
        {"packed_expert_map": 1},
        {"n_warp": 4},
        {"contiguous_m": 8208},
        {"tile_m": 32},
        {"c16_slot": None if placed else _host_ids(1)},
    ):
        with pytest.raises(ValueError, match="invalid C16 direct GEMM geometry"):
            call(**extra)
    cpu = torch.empty(ids.shape, dtype=torch.int32)
    for extra in (
        {"n_experts": 96},
        {"gemm_stage": 2 if up else 1},
        {"K": opts["K"] + 128},
        {"out_is_f16": 1},
        {"a_is_fp4": 1},
        {"inputs": [cpu] * 6},
        {"inputs": [cpu] + [ids] * 5},
    ):
        with pytest.raises(ValueError, match="invalid compact TP4 GEMM dispatch"):
            call(**extra)
    if placed:
        with pytest.raises(ValueError, match="invalid C16 stream phase slot"):
            call(c16_slot=cpu[:1])
    with monkeypatch.context() as patch:
        patch.setattr(torch.version, "hip", None)
        with pytest.raises(ValueError, match="invalid compact TP4 GEMM dispatch"):
            call()
    with monkeypatch.context() as patch:
        patch.setattr(grouped, "get_gfx_runtime_device", lambda _: "gfx942")
        with pytest.raises(ValueError, match="invalid compact TP4 GEMM dispatch"):
            call()
    assert grouped._run_compiled.call_count == 1
    assert not iod.supported(1152, 5120)
    assert not iod.supported(5120, 576)


def test_tp4_tail_selector(host, monkeypatch):
    """K576 selects the extension only for an explicit compact TP4 stage 2."""
    grouped, _, _, _ = host
    ids = _host_ids(384)
    launch = grouped._run_compiled

    def call(compact):
        launch.reset_mock()
        grouped.flydsl_grouped_gemm_a8w4_masked(
            *([ids] * 6),
            n_experts=384,
            contiguous_m=6336,
            N=5120,
            K=576,
            tile_m=16,
            tile_n=256,
            tile_k=128,
            n_warp=2,
            tp4_compact=compact,
            stream=0,
        )
        launch.assert_called_once()
        return launch.call_args

    baseline, kw = call(False)
    assert baseline[0] == "stock" and len(baseline) == 73
    assert len(kw["specialization_key"]) == 10
    with pytest.raises(ValueError, match="invalid compact TP4 GEMM dispatch"):
        call(True)
    launch.assert_not_called()
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    assert call(False) == (baseline, kw)
    args, ext_kw = call(True)
    assert args == ("stock_ext", *baseline[1:-7], 0, 0, 0)
    assert ext_kw["specialization_key"] == (
        *kw["specialization_key"][:-2],
        ids.device,
        0,
        0,
        0,
    )
    with monkeypatch.context() as patch:
        patch.setattr(_DeviceTensor, "device", torch.device("cuda:1"))
        assert call(True)[1]["specialization_key"] != ext_kw["specialization_key"]
        assert call(False)[1]["specialization_key"] == (
            *kw["specialization_key"][:-1],
            1,
        )
    with monkeypatch.context() as patch:
        for key in (
            "AITER_FLYDSL_MXFP4_CLUSTER_M",
            "AITER_FLYDSL_MXFP4_CLUSTER_N",
            "AITER_FLYDSL_PERSISTENT_WORKERS2",
            "AITER_FLYDSL_NUM_WAVES_PER_TENSOR_TDM",
            "AITER_FLYDSL_MMA_PRIO",
            "AITER_TDM_B_TH",
            "AITER_TDM_NEXT_STAGE_PREFETCH",
            "AITER_GROUPED_GEMM_AS_PROLOGUE",
        ):
            patch.setenv(key, "")
        assert call(True) == (args, ext_kw)
        with pytest.raises(ValueError, match="CLUSTER_N"):
            call(False)
    monkeypatch.setenv("AITER_GROUPED_GEMM_MXFP4_EXT", "0")
    with pytest.raises(ValueError, match="requires the grouped GEMM extension"):
        call(True)
    launch.assert_not_called()
    assert call(False) == (baseline, kw)


@pytest.mark.parametrize("rows", [1, 32, 33, 48, 72, 96, 97, 512, 513, 4096, 16384])
def test_c16_tile_policy(rows):
    tree = ast.parse((ROOT / "grouped_moe_gfx1250.py").read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_tp4_tiles"
    ]
    ns = {}
    FunctionType(compile(tree, "grouped_moe_gfx1250.py", "exec"), ns)()
    tiles = ns["_tp4_tiles"]
    cfg = tiles(rows, True)
    assert cfg["c16_direct"] == (rows in (48, 72, 96))
    assert not tiles(rows, False)["c16_direct"]
    assert cfg["tile_k2"] == 128 and cfg["tile_n2"] == 256
    assert cfg["tile_m"] == cfg["tile_m2"] == (16 if rows <= 512 else 64)
    assert cfg["n_warp2"] == (2 if rows <= 512 else 4)
    assert 1152 % cfg["tile_n"] == 0
    for bad in (0, 16385):
        with pytest.raises(ValueError):
            tiles(bad, True)


def test_c16_descriptor_deque():
    # Every rank visits the same physical work once even with a partial octet.
    for tiles in (0, 1, 2, 3, 7, 8, 9, 192, 383, 384, 396, 512):
        for cols in (9, 20):
            count = tiles * cols
            for phi in range(8):
                tasks = []
                for bid in range(count):
                    lane = (bid + phi) & 7
                    rank = (bid >> 3) * 4 + (lane & 3)
                    task = rank if lane < 4 else count - 1 - rank
                    full = count & -8
                    if bid >= full:
                        task = (full >> 1) + bid - full
                    tasks.append(task)
                assert sorted(tasks) == list(range(count))


def test_c16_pair_scale_roundtrip(monkeypatch):
    # Exercise fractional scale granules without allocating full expert weights.
    pack = _load_pack(monkeypatch)
    for kind in (2, 3):
        step = pack.SHAPES[kind][0]
        weights = torch.randint(256, (384, step), dtype=torch.uint8)
        back = pack.unpack_stage(pack.stage(weights, kind), kind)
        assert torch.equal(back.reshape_as(weights), weights)
    with pytest.raises(ValueError, match="S2 tail"):
        pack.pack(None, None, None, torch.zeros(384, 160, 640, dtype=torch.uint8), 2)


def _load_pack(monkeypatch):
    spec = importlib.util.spec_from_file_location("_pack_host", ROOT / "c16_pack.py")
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return pack


def _bytes(size, value):
    return torch.full((size,), value, dtype=torch.uint8, device="cuda")


@pytest.fixture(scope="module")
def placed():
    if not torch.cuda.is_available():
        pytest.skip("requires gfx1250")
    pytest.importorskip("mori.cco")
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl import iod_locality

    if get_gfx_runtime() != "gfx1250":
        pytest.skip("requires gfx1250")
    w = _bytes(E * N * K // 2, 0).view(E, N, K // 2)
    for expert, weight in enumerate(w):
        weight.fill_((expert + 1) * 17)
    scales = _bytes(E * N * K // 32, 127).view(E, N, K // 32)
    pair = iod_locality.place(w, scales, E)
    assert pair is not None
    return pair


@pytest.fixture
def arena(placed):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import compact_plan
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import SymmetricArena

    Communicator = pytest.importorskip("mori.cco").Communicator
    hist = compact_plan.compact_hist_stride(**GEOMETRY)
    regions = [("hist", 8 * hist), ("done", 8), ("slots", CAP * STRIDE)]
    comm = Communicator.init(1, 0, Communicator.get_unique_id(), per_rank_vmm=1 << 30)
    try:
        window = SymmetricArena(comm, regions)
        try:
            window.zero()
            yield window
        finally:
            torch.cuda.synchronize()
            window.close()
    finally:
        comm.destroy()


def _ints(count):
    return torch.zeros(count, dtype=torch.int32, device="cuda")


def _routing_plan(arena, align):
    """Capture the real S1F producer, including its persistent slot and generation."""
    from aiter.ops.flydsl.kernels import tensor_shim
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import compact_plan, s1f_stage1

    flag = s1f_stage1.s1f_flag_m(align)
    launch = compact_plan.compile_tdm_compact_plan(
        **GEOMETRY,
        rank=0,
        topk=1,
        tile_m=flag,
        align_m=align,
        compact_cap=CAP,
        off_hist=arena.offset("hist"),
        off_done=arena.offset("done"),
        hist_stride=compact_plan.compact_hist_stride(**GEOMETRY),
        hist_pingpong=False,
        plan_blocks=1,
        plan_waves=16,
        s1f=True,
        write_tok_map=False,
    )
    ids, psum, src = _ints(ROUTES), _ints(E), _ints(CAP // flag)
    runs = compact_plan.compact_run_buffer_dwords(**GEOMETRY, s1f=True)
    # Keep every raw-pointer owner alive for both graphs and all replays.
    state = (ids, _ints(ROUTES), _ints(E), _ints(E), _ints(E), psum, _ints(4))
    outputs = (_ints(ROUTES), _ints(runs), src)

    def plan():
        tensor_shim._run_compiled(
            launch,
            arena.handle,
            *(t.data_ptr() for t in state),
            0,
            ROUTES,
            *(t.data_ptr() for t in outputs),
            0,
            0,
            tensor_shim.current_stream_arg(),
        )

    return plan, ids, psum, src


@pytest.mark.parametrize(
    "tile,align,descriptor,expected",
    [
        (16, 16, True, 8),
        (32, 32, True, 8),
        (64, 64, True, 8),
        (128, 128, True, 0),
        (32, 32, False, 0),
        (32, 64, True, 0),
        (128, 256, False, 0),
    ],
)
def test_routing_replay(monkeypatch, placed, arena, tile, align, descriptor, expected):
    from aiter.ops.flydsl import dep4
    from aiter.ops.flydsl import grouped_gemm_mxfp4 as grouped
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import (
        Stage2ScatterContext,
        _from_gpu_ptr,
    )

    modes = _observe_modes(monkeypatch, grouped)
    plan, ids, psum, src = _routing_plan(arena, align)
    slots = _from_gpu_ptr(arena.local_ptr("slots"), (CAP, STRIDE), torch.int8)
    ctx = Stage2ScatterContext(
        arena.handle,
        arena.offset("slots"),
        STRIDE,
        CAP,
        1,
        ids,
        compact_layout=True,
        compact_align_m=align,
    )
    # Map each physical row to its own slot, including padding. A stray write
    # into an inactive tile must be observable even after a shrinking replay.
    row_map = _ints(2 * CAP).view(CAP, 2)
    row_map[:, 0] = torch.arange(CAP, device="cuda")
    row_map[:, 1].view(torch.float32).fill_(1.0)
    w, scales = placed
    out = torch.empty((CAP, N), dtype=torch.bfloat16, device="cuda")
    a = _bytes(CAP * K // 2, 0x22)
    a_scales = _bytes(CAP * K // 32, 127)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def scatter():
        grouped.flydsl_grouped_gemm_a8w4_masked(
            out,
            a,
            w,
            a_scales,
            scales,
            psum,
            n_experts=E,
            contiguous_m=CAP,
            N=N,
            K=K,
            tile_m=tile,
            tile_n=256 if tile == 128 else 512,
            tile_k=256 if tile == 128 else 128,
            num_buffers=2,
            a_is_fp4=1,
            waves_per_tensor_tdm=2,
            stage2_scatter=ctx,
            ep_destination_stride=CAP,
            ep_row_map=row_map,
            m_align=align if align != tile else 0,
            eps_tile_src=src if descriptor else None,
        )

    def capture(enabled, mode):
        monkeypatch.setenv("AITER_EPS_DIRECT", str(enabled))
        with dep4.decode_scope(prepare=True):
            plan()
            scatter()
        graph = torch.cuda.CUDAGraph()
        with dep4.decode_scope(), torch.cuda.graph(graph, stream=stream):
            plan()
            scatter()
        assert modes[-2:] == [mode, mode]
        return graph

    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    with torch.cuda.stream(stream):
        # Negative control: real 4-rank production gate rejects 1-rank E=8.
        capture(1, 0)

        # Single-GPU kernel ABI harness: 4-rank selector is verified above and
        # in test_direct_selector; exercise warm-handle capture & bounds on 1 GPU.
        with monkeypatch.context() as mp:
            mp.setattr(grouped, "_in_dep4_decode_scope", lambda *_a: dep4.active())
            base = capture(0, 0)
            candidate = capture(1, expected)
            for counts in (
                (17, 0, 9, 0, 0, 0, 0, 3),
                (0, 2, 0, 0, 0, 0, 0, 0),
                (65, 1, 0, 33, 0, 0, 16, 7),
                (1, 0, 0, 0, 0, 0, 19, 0),
                (0,) * E,
            ):
                routes = [e for e, count in enumerate(counts) for _ in range(count)]
                routes += [-1] * (ROUTES - len(routes))
                ids.copy_(torch.tensor(routes, dtype=torch.int32, device="cuda"))
                ends, start = [], 0
                for count in counts:
                    ends.append(start + count)
                    start = (ends[-1] + align - 1) // align * align
                assert start <= CAP
                slots.fill_(0x5A)
                base.replay()
                assert psum.tolist() == ends
                ref = slots.clone()
                assert (ref != 0x5A).any(dim=1).sum().item() == sum(counts)
                slots.fill_(0x5A)
                candidate.replay()
                assert psum.tolist() == ends
                assert torch.equal(slots, ref), counts

            if expected == 8:
                with dep4.decode_scope():
                    _check_bounds(mp, scatter, tile, slots, psum, src, modes)

        # Restored production gate still rejects 1-rank E=8 even with warm handles.
        capture(1, 0)


def _check_bounds(monkeypatch, scatter, tile, slots, psum, src, modes):
    # Exactly enough descriptors, including a live final tile. Invalid words
    # suppress only their own tile; an impossible psum tail suppresses the grid.
    assert src.numel() * tile == CAP
    psum.fill_(CAP)
    src.fill_((tile << 16) | 1)
    monkeypatch.setenv("AITER_EPS_DIRECT", "0")
    slots.fill_(0x5A)
    scatter()
    ref = slots.clone()
    assert (ref != 0x5A).any(dim=1).all().item()
    monkeypatch.setenv("AITER_EPS_DIRECT", "1")
    invalid = ((1 << 16) | (E << 8) | 1, 1, ((tile + 1) << 16) | 1, -1)
    for i, word in enumerate(invalid):
        src[2 * i + 1] = word
        ref[(2 * i + 1) * tile : (2 * i + 2) * tile].fill_(0x5A)
    slots.fill_(0x5A)
    scatter()
    assert modes[-2:] == [0, 8]
    assert torch.equal(slots, ref)
    for tail in (-1, CAP + 1):
        psum[-1] = tail
        slots.fill_(0x5A)
        scatter()
        assert (slots == 0x5A).all().item()


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HIP"
)
def test_tp4_compact_byte_replay(monkeypatch):
    """Exercise both C16 route layouts, prequant materialization and live counts."""
    from aiter import ActivationType
    from aiter.ops.flydsl import c16_phase2, dep4
    from aiter.ops.flydsl.grouped_moe_gfx1250 import tp4_compact_moe

    if not dep4.partition_supported(torch.cuda.current_device()):
        pytest.skip("requires gfx1250 SPX/NPS1")
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    monkeypatch.setenv("AITER_C16_PHASE2", "1")

    # B inputs are arbitrary finite FP4 bytes in the shuffled layout.
    def weight(*shape):
        return torch.randint(256, shape, device="cuda", dtype=torch.uint8)

    w1, w2 = weight(384, 1152, 2560), weight(384, 5120, 288)
    rng = torch.Generator(device="cpu").manual_seed(132)
    s1 = torch.randint(
        122, 126, (384, 36, 5120), generator=rng, device="cpu", dtype=torch.uint8
    )
    s2 = torch.randint(
        122, 126, (384, 160, 640), generator=rng, device="cpu", dtype=torch.uint8
    )
    s2.view(384, 160, 5, 32, 4)[:, :, 4, :, 2:] = 127
    s1, s2 = s1.to("cuda"), s2.to("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in (33, 48, 72, 96):
            route_w = torch.rand((m, 6), device="cuda")
            ids = (
                torch.arange(m * 6, device="cuda", dtype=torch.int32).reshape(m, 6)
                % 384
            )
            x = torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16)
            for prequant in (False, True):
                payload = x.to(torch.float8_e4m3fn) if prequant else x
                scale = (
                    torch.full((m, 160), 127, device="cuda", dtype=torch.uint8)
                    if prequant
                    else None
                )
                count = torch.full((1,), m, device="cuda", dtype=torch.int32)

                def run(
                    decode,
                    payload=payload,
                    route_w=route_w,
                    ids=ids,
                    count=count,
                    scale=scale,
                ):
                    return tp4_compact_moe(
                        payload,
                        w1,
                        w2,
                        route_w,
                        ids,
                        w1_scale=s1,
                        w2_scale=s2,
                        activation=ActivationType.Silu,
                        swiglu_limit=10.0,
                        decode=decode,
                        num_local_tokens=count,
                        x_scale=scale,
                    )

                # Reference uses the same physical K576 layout without a placed bank.
                run(prequant)
                misses = c16_phase2.stats()["stock_fallbacks"]
                with c16_phase2.decode_scope(prepare=True):
                    run(True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        actual = run(True)
                assert c16_phase2.stats()["stock_fallbacks"] == misses
                for live in (m, 1, 0, m - 3):
                    count.fill_(live)
                    expected = run(prequant)
                    graph.replay()
                    assert torch.equal(
                        actual[:live].view(torch.uint8),
                        expected[:live].view(torch.uint8),
                    )
                    assert not torch.count_nonzero(actual[live:]).item()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
