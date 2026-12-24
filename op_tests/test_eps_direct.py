# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-rank gfx1250 compact EP scatter: S1F descriptors vs. stock psum."""

import ast
import importlib.util
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "aiter/ops/flydsl"
MEGA = ROOT / "kernels/mega_moe_gfx1250"


@pytest.fixture
def host(monkeypatch):
    """Exercise real host selection and pointer ordering without ROCm or a JIT."""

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
        Int32=torch.int32,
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
    module(prefix, __path__=[str(ROOT)])
    module(prefix + ".kernels", __path__=[str(ROOT / "kernels")])
    module(prefix + ".kernels.iod", __path__=[str(ROOT / "kernels/iod")])
    load(prefix + ".kernels.iod.device", ROOT / "kernels/iod/device.py")
    mega = prefix + ".kernels.mega_moe_gfx1250"
    module(mega, __path__=[str(MEGA)])
    types = load(mega + ".types", MEGA / "types.py")
    iod = load(prefix + ".iod_locality", ROOT / "iod_locality.py")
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
    exec(compile(tree, "s1f_stage1.py", "exec"), vars(stage))  # noqa: S102
    module(
        prefix + ".kernels.tensor_shim",
        _run_compiled=Mock(),
        current_stream_arg=lambda: 0,
        ptr_arg=lambda t, *args: t,
    )
    module(
        prefix + ".kernels.mxfp4_preshuffle_gfx1250_tdm",
        launch_gemm_a8w4_tdm="stock",
        launch_gemm_a8w4_tdm_ep=lambda: "scatter",
    )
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
        if len(specialization_key) in (11, 12):
            assert args[-3:] == specialization_key[-3:]
            modes.append(args[-1])
        else:
            assert len(specialization_key) == 8
            modes.append(0)
        return original(exe, *args, specialization_key=specialization_key)

    monkeypatch.setattr(grouped, "_run_compiled", run)
    return modes


def test_direct_selector(monkeypatch, host):
    """Exercise host guards independently of stock kernel shape restrictions."""
    grouped, iod_locality, s1f_stage1, Stage2ScatterContext = host
    ids = torch.empty(E, dtype=torch.int32)
    src = torch.empty(CAP // 16, dtype=torch.int32)
    ctx = Stage2ScatterContext(0, 0, STRIDE, CAP, 1, ids, True, compact_align_m=16)
    monkeypatch.setattr(iod_locality, "lookup", lambda *args: (ids, 1, 4))
    monkeypatch.setattr(iod_locality, "mode", lambda: 1)
    launch = grouped._run_compiled
    modes = _observe_modes(monkeypatch, grouped)

    def check(expected, **kwargs):
        opts = {
            "n_experts": E,
            "contiguous_m": CAP,
            "N": N,
            "K": K,
            "tile_m": 16,
            "tile_n": 512,
            "tile_k": 128,
            "stage2_scatter": ctx,
            "eps_tile_src": src,
            "waves_per_tensor_tdm": 2,
            "stream": 0,
        }
        grouped.flydsl_grouped_gemm_a8w4_masked(*([ids] * 6), **(opts | kwargs))
        assert modes.pop() == expected
        args = launch.call_args.args
        if expected:
            assert args[0] == "scatter_ext" and any(arg is src for arg in args)
        else:
            assert args[0] in ("stock", "scatter") and not any(
                arg is src for arg in args
            )

    monkeypatch.delenv("AITER_EPS_DIRECT", raising=False)
    check(0)
    for value in ("", "unknown", "0", "direct", "true", "01"):
        monkeypatch.setenv("AITER_EPS_DIRECT", value)
        check(0)
    monkeypatch.setenv("AITER_EPS_DIRECT", "1")
    check(8)
    for tile in (32, 64):
        check(8, tile_m=tile, stage2_scatter=replace(ctx, compact_align_m=tile))
    check(0, stage2_scatter=replace(ctx, combine_quant_bits=8))
    check(0, m_expert_tile_map=ids)
    check(0, packed_expert_map=1)
    check(0, post_gemm2_rmsnorm=True)
    for tile in (96, 128, 256):
        check(0, tile_m=tile, stage2_scatter=replace(ctx, compact_align_m=tile))
    for invalid in (None, src[:-1], src.long(), src.repeat(2)[::2], src.to("meta")):
        check(0, eps_tile_src=invalid)
    check(0, stage2_scatter=None)
    check(0, stage2_scatter=replace(ctx, compact_layout=False))
    check(0, stage2_scatter=replace(ctx, compact_align_m=32))
    check(0, stage2_scatter=replace(ctx, world_size=9))
    check(8, stage2_scatter=replace(ctx, world_size=8))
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
    monkeypatch.setattr(s1f_stage1, "s1f_flag_m", lambda tile: 32)
    check(0)
    # K % 128 != 0 escape hatch: AITER_GROUPED_GEMM_MXFP4_EXT=1 (default) routes to
    # scatter_ext; AITER_GROUPED_GEMM_MXFP4_EXT=0 falls back to stock scatter.
    monkeypatch.delenv("AITER_GROUPED_GEMM_MXFP4_EXT", raising=False)
    grouped.flydsl_grouped_gemm_a8w4_masked(
        *([ids] * 6),
        n_experts=E,
        contiguous_m=CAP,
        N=N,
        K=2368,
        tile_m=16,
        tile_n=512,
        tile_k=128,
        stage2_scatter=ctx,
        eps_tile_src=src,
        waves_per_tensor_tdm=2,
        stream=0,
    )
    assert launch.call_args.args[0] == "scatter_ext"
    monkeypatch.setenv("AITER_GROUPED_GEMM_MXFP4_EXT", "0")
    grouped.flydsl_grouped_gemm_a8w4_masked(
        *([ids] * 6),
        n_experts=E,
        contiguous_m=CAP,
        N=N,
        K=2368,
        tile_m=16,
        tile_n=512,
        tile_k=128,
        stage2_scatter=ctx,
        eps_tile_src=src,
        waves_per_tensor_tdm=2,
        stream=0,
    )
    assert launch.call_args.args[0] == "scatter"


@pytest.mark.parametrize("first", [4, 24, 96, 192, 576, 1536])
def test_decode_preload_and_seal(host, monkeypatch, first):
    """Preload strips live pointers/streams, preserves 768 under LOC_PW=1024, and seals."""
    grouped, iod, _, context = host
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
    active = Mock(return_value=True)
    preparing = Mock(return_value=True)
    scope = ModuleType(prefix + ".dep4")
    scope.active, scope.preparing = active, preparing
    monkeypatch.setitem(sys.modules, scope.__name__, scope)
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setenv("AITER_EPS_DIRECT", "1")
    # Default serving script exports AITER_MOE_LOC_PW=1024; 768 profile must still apply.
    monkeypatch.setenv("AITER_MOE_LOC_PW", "1024")
    for key in (
        "AITER_TDM_NUM_BUFFERS",
        "AITER_TDM_NUM_BUFFERS2",
        "AITER_FLYDSL_MMA_PRIO",
        "AITER_EPS_PW_OVERRIDE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    capturing = Mock(return_value=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    shim.torch_stream = lambda s: s
    shim._preload_compiled = Mock(return_value=None)
    shim.ir = Mock()
    shim.ir.Context.current = None
    shim.flyc = Mock()
    monkeypatch.setattr(iod, "mode", lambda: 1)
    ids = torch.zeros(96, dtype=torch.int32)
    src = torch.zeros(128, dtype=torch.int32)
    ctx = context(17, 256, STRIDE, 384, 4, ids, True)
    monkeypatch.setattr(iod, "lookup", lambda *a: (ids, 1, 4))
    chip_info = ModuleType("aiter.jit.utils.chip_info")
    chip_info.get_cu_num = lambda: 256
    monkeypatch.setitem(sys.modules, chip_info.__name__, chip_info)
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
            assert isinstance(args[25], FakePtr) and args[25].ptr is src
            assert isinstance(args[6], FakeStream) and args[6].handle == 99
        assert args[-3:] == (0, 0, 8)
        assert args[8:17] == key[0] and args[26:32] == key[3]
        assert args[32:39] == key[4] and args[42:54] == key[5]
        assert (args[55], args[57:65]) == key[6:8]
        assert (args[9], args[52]) == (args[57], 1)
        return tuple(args[i] for i in (9, 10, 15, 30, 31, 46, 64))

    def run(launcher, *args, specialization_key):
        assert launcher is exe
        launches.append(check_args(args, specialization_key))
        if grouped.eps_direct_stats()["sealed"]:
            assert callable(exe._cf_by_specialization[specialization_key])
        else:
            exe._cf_by_specialization[specialization_key] = Mock()

    monkeypatch.setattr(grouped, "_run_compiled", run)

    def call(recv, arena=17):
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
            eps_tile_src=src,
            stream=FakeStream(99),
        )

    # Unprepared decode steps must not trigger 7-kernel preload JIT.
    preparing.return_value = False
    monkeypatch.setattr(grouped, "_run_compiled", Mock())
    call(first)
    assert shim.flyc.compile.call_count == 0
    assert grouped._run_compiled.call_args.args[0] is stock_exe
    grouped.reset_eps_direct_stats()
    monkeypatch.setattr(grouped, "_run_compiled", run)
    preparing.return_value = True

    # Warmup preloads all 6 peer profiles with null pointers and null streams.
    call(first)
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
    preparing.return_value = False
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

    grouped.seal_eps_direct(False)
    active.return_value = False
    monkeypatch.setattr(grouped, "_run_compiled", Mock())
    call(first)
    assert grouped._run_compiled.call_args.args[0] is stock_exe


@pytest.mark.parametrize("up", [False, True])
@pytest.mark.parametrize("placed", [False, True])
def test_c16_launch_identity(host, up, placed):
    grouped, iod, _, _ = host
    ids = torch.empty(3072 if placed else 896, dtype=torch.int32)
    slot = torch.empty(1, dtype=torch.int32) if placed else None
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

    def call(**extra):
        grouped.flydsl_grouped_gemm_a8w4_masked(*([ids] * 6), **(opts | extra))

    call()
    args, kwargs = grouped._run_compiled.call_args
    assert args[0] == "stock_ext" and args[-3:] == (1, int(placed), 0)
    assert kwargs["specialization_key"][-3:] == args[-3:]
    if placed:
        assert args[22] is slot
    for extra in (
        {"m_expert_tile_map": ids},
        {"packed_expert_map": 1},
        {"n_warp": 4},
        {"contiguous_m": 8208},
        {"tile_m": 32},
        {"c16_slot": None if placed else torch.empty(1, dtype=torch.int32)},
    ):
        with pytest.raises(ValueError):
            call(**extra)
    assert grouped._run_compiled.call_count == 1
    assert not iod.supported(1152, 5120)
    assert not iod.supported(5120, 576)


@pytest.mark.parametrize("rows", [1, 32, 33, 48, 72, 96, 97, 512, 513, 4096, 16384])
def test_c16_tile_policy(rows):
    tree = ast.parse((ROOT / "grouped_moe_gfx1250.py").read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_tp4_tiles"
    ]
    ns = {}
    exec(compile(tree, "grouped_moe_gfx1250.py", "exec"), ns)  # noqa: S102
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


def _aligned(size, value):
    from aiter.ops.flydsl import iod_locality

    page = iod_locality.PAGE
    buf = _bytes(size + page, value)
    return buf.narrow(0, -buf.data_ptr() % page, size)


@pytest.fixture(scope="module")
def placed():
    if not torch.cuda.is_available():
        pytest.skip("requires gfx1250")
    pytest.importorskip("mori.cco")
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl import iod_locality

    if get_gfx_runtime() != "gfx1250":
        pytest.skip("requires gfx1250")
    w = _aligned(E * N * K // 2, 0).view(E, N, K // 2)
    for expert, weight in enumerate(w):
        weight.fill_((expert + 1) * 17)
    scales = _aligned(E * N * K // 32, 127).view(E, N // 32, K)
    assert iod_locality.place(w, scales, E)
    try:
        yield w, scales
    finally:
        iod_locality._PLACED.pop(w.data_ptr())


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
        plan()
        scatter()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            plan()
            scatter()
        assert modes[-2:] == [mode, mode]
        return graph

    with torch.cuda.stream(stream):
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
            _check_bounds(monkeypatch, scatter, tile, slots, psum, src, modes)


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
    monkeypatch.setenv("AITER_C16_PHASE2", "1")

    # B inputs are arbitrary finite FP4 bytes in the shuffled layout.
    def weight(*shape):
        return torch.randint(256, shape, device="cuda", dtype=torch.uint8)

    w1, w2 = weight(384, 1152, 2560), weight(384, 5120, 288)
    s1 = torch.full((384, 36, 5120), 124, device="cuda", dtype=torch.uint8)
    s2 = torch.full((384, 160, 640), 124, device="cuda", dtype=torch.uint8)
    s2.view(384, 160, 5, 32, 4)[:, :, 4, :, 2:] = 127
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
