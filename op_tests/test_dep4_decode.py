# SPDX-License-Identifier: MIT
"""Decode provenance, layout guards and back-to-back graph ownership."""

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path
from types import FunctionType, ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch


def _cpu_modules():
    """Import the real Python selectors without AITER's HIP initialization."""
    root = Path(__file__).resolve().parents[1]
    packages = {}
    for name in (
        "aiter",
        "aiter.aot",
        "aiter.aot.flydsl",
        "aiter.ops",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.kernels",
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250",
        "aiter.jit",
        "aiter.jit.utils",
        "aiter.utility",
    ):
        package = ModuleType(name)
        package.__path__ = [str(root.joinpath(*name.split(".")))]
        packages[name] = package
    # Restore only these imports. Removing unrelated extension modules loaded
    # by torch during collection can cause duplicate registrations later.
    with pytest.MonkeyPatch.context() as mp:
        for name, package in packages.items():
            mp.setitem(sys.modules, name, package)
        for name in (
            "aiter.jit.utils.lds_capacity",
            "aiter.jit.utils.hip_runtime",
            "aiter.utility.graph_alloc",
            "aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250",
            "aiter.ops.flydsl.batched_gemm_a8w8_gfx1250",
            "aiter.ops.flydsl.c16_attn_bank",
            "aiter.ops.flydsl.c16_phase2",
            "aiter.ops.flydsl.dep4",
        ):
            mp.setitem(sys.modules, name, None)
            del sys.modules[name]
        from aiter.jit.utils.lds_capacity import get_lds_capacity_bytes

        chip_info = SimpleNamespace(
            get_cu_num=lambda: 256,
            get_gfx=lambda: "gfx1250",
            get_gfx_runtime=lambda: "gfx1250",
            get_gfx_runtime_device=lambda index: "gfx1250" if index == 0 else "gfx950",
            get_lds_capacity_bytes=get_lds_capacity_bytes,
        )
        packages["aiter.jit.utils.chip_info"] = chip_info
        mp.setitem(sys.modules, "aiter.jit.utils.chip_info", chip_info)
        mp.setitem(
            sys.modules,
            "aiter.aot.flydsl.aot_launch",
            SimpleNamespace(aot_factory=lambda name: lambda factory: factory),
        )
        _flyc_stub = SimpleNamespace(compile=lambda fn: fn, kernel=lambda fn: fn)
        _fx_stub = SimpleNamespace(
            Tensor=object, Stream=object, Int32=object, Int64=object
        )
        _flydsl_pkg = SimpleNamespace(compiler=_flyc_stub, expr=_fx_stub)
        _shim_stub = SimpleNamespace(
            _launcher_on=lambda exe, device: exe,
            _run_compiled=lambda *a, **k: None,
            current_stream_arg=lambda *a, **k: None,
            ptr_arg=lambda *a, **k: None,
        )
        for _mod_name, _mod_val in (
            ("flydsl", _flydsl_pkg),
            ("flydsl.compiler", _flyc_stub),
            ("flydsl.expr", _fx_stub),
            ("aiter.ops.flydsl.kernels.tensor_shim", _shim_stub),
        ):
            mp.setitem(sys.modules, _mod_name, _mod_val)
            packages[_mod_name] = _mod_val
        import ast

        gc_src = root / "aiter/ops/flydsl/kernels/gemm_common_gfx1250.py"
        gc_tree = ast.parse(gc_src.read_text(encoding="utf-8"))
        gc_names = {
            "DS_WAIT_LIMIT",
            "COMPUTE_A8W8_PROFILES",
            "L2_PREFETCH_LEAD",
            "cluster_dims_valid",
            "gemm_a8w8_use_quadrant",
            "gemm_a8w8_k_pipe_valid",
            "gemm_a8w8_pipelined_valid",
            "compute_kernel_k_pair",
            "compute_l2_prefetch_cfg_valid",
        }
        gc_tree.body = [
            n
            for n in gc_tree.body
            if getattr(n, "name", None) in gc_names
            or (
                isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) in gc_names
            )
        ]
        gc_mod = ModuleType("aiter.ops.flydsl.kernels.gemm_common_gfx1250")
        FunctionType(compile(gc_tree, str(gc_src), "exec"), vars(gc_mod))()
        packages[gc_mod.__name__] = gc_mod
        mp.setitem(sys.modules, gc_mod.__name__, gc_mod)
        from aiter.ops.flydsl import (
            batched_gemm_a8w8_gfx1250,
            c16_attn_bank,
            c16_phase2,
            dep4,
        )
        from aiter.utility import graph_alloc

        # The gate heuristic imports the tuner lazily, after collection.
        dense = "aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250"
        packages[dense] = sys.modules[dense]
        return (
            batched_gemm_a8w8_gfx1250,
            c16_attn_bank,
            c16_phase2,
            dep4,
            graph_alloc,
            packages,
        )


if torch.version.hip is None:
    bmm, c16_attn_bank, c16_phase2, dep4, graph_alloc, _packages = _cpu_modules()

    @pytest.fixture(autouse=True)
    def _cpu_imports(monkeypatch):
        # Lazy relative imports inside the dispatchers must see the same modules.
        for name, module in _packages.items():
            monkeypatch.setitem(sys.modules, name, module)
        for module in (bmm, c16_attn_bank, c16_phase2, dep4, graph_alloc):
            monkeypatch.setitem(sys.modules, module.__name__, module)

else:
    from aiter.ops.flydsl import batched_gemm_a8w8_gfx1250 as bmm
    from aiter.ops.flydsl import c16_attn_bank, c16_phase2, dep4
    from aiter.utility import graph_alloc


@pytest.fixture
def placed_device(monkeypatch):
    # Model only the host parser's selected device, never enable GPU allocation.
    monkeypatch.setattr(
        bmm,
        "get_gfx_runtime_device",
        lambda index: "gfx1250" if index == 0 else "gfx950",
    )
    monkeypatch.setattr(
        bmm,
        "torch",
        SimpleNamespace(
            version=SimpleNamespace(hip="test"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                device=lambda device: nullcontext(),
                current_stream=lambda device: torch.cuda.current_stream(device),
                is_current_stream_capturing=lambda: torch.cuda.is_current_stream_capturing(),
            ),
        ),
    )


@pytest.mark.parametrize("profile", ["dep4", "tp4_c16"])
def test_pipeline_parser_requires_profile(placed_device, monkeypatch, profile):
    name = "flydsl_bmm_mxfp8_32_wmma_t" + next(iter(dep4._TILES.values()))
    parse = bmm._parse_placed_mx32_kernel_name
    monkeypatch.delenv("AITER_DSV41_PROFILE", raising=False)
    assert parse(name) is None
    # Mainline's regular pipelined BMM is independent of placement.
    assert bmm.parse_bmm_mx32_kernel_name(name)["pipelined"] == 1
    monkeypatch.setenv("AITER_DSV41_PROFILE", profile)
    assert parse(name)["pipelined"] == 1
    assert not bmm.gate_up_silu_kernel_ok(name)
    assert parse(name + "_pl") is None
    assert bmm.parse_bmm_mx32_kernel_name(name + "_pl") is None
    for suffix in ("_pd2_pl", "_bnt_pl"):
        assert parse(name.removesuffix("_pl") + suffix) is None
    short = bmm.bmm_mx32_kernel_name(128, 256, 128, 2, 2, 4) + "_pl"
    assert parse(short)["pipelined"] == 1
    assert bmm._parse_bmm_mx32_kernel_name_cached(short)[1] is not None
    monkeypatch.setattr(bmm.torch.cuda, "current_device", lambda: 1)
    assert parse(name) is None
    assert bmm.parse_bmm_mx32_kernel_name(name)["pipelined"] == 1


@pytest.mark.parametrize(
    "raw", [None, "", " ", "0", " off ", "none", "tp4_c16", "dep4"]
)
def test_dsv41_flash_profile(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv("AITER_DSV41_PROFILE", raising=False)
    else:
        monkeypatch.setenv("AITER_DSV41_PROFILE", raw)
    expected = raw if raw in ("tp4_c16", "dep4") else None
    assert dep4.dsv41_flash_profile() == expected


@pytest.mark.parametrize("raw", ["DEP4", " dep4", "tp4_c16 ", "OFF", "1", "other"])
def test_invalid_flash_profile(monkeypatch, raw):
    monkeypatch.setenv("AITER_DSV41_PROFILE", raw)
    for read in (
        dep4.dsv41_flash_profile,
        lambda: dep4.validate_dsv41_flash_profile("dep4"),
    ):
        with pytest.raises(ValueError, match="Unsupported AITER_DSV41_PROFILE") as exc:
            read()
        assert repr(raw) in str(exc.value)


def test_scope(monkeypatch):
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    with pytest.raises(ValueError), dep4.decode_scope():
        assert dep4.active()
        with ThreadPoolExecutor(1) as pool:
            assert not pool.submit(dep4.active).result()
        monkeypatch.setenv("AITER_DEP4_PHASE2", "0")
        with dep4.decode_scope():
            assert not dep4.active()
        assert dep4.active()
        raise ValueError
    assert not dep4.active()


def test_gate_selection_unchanged(monkeypatch):
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setenv("AITER_C16_PHASE2", "1")
    monkeypatch.setattr(bmm, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    if torch.version.hip is None:
        # Use the actual dedicated CSV and heuristic, without native padded-M lookup.
        monkeypatch.setitem(
            sys.modules,
            "aiter.ops.gemm_op_common",
            SimpleNamespace(
                find_padded_m_row=lambda t, key, m, n, k: (t.get(key(m)), m)
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "aiter.ops.gemm_op_a8w8",
            SimpleNamespace(get_mxscale_bpreshuffle_config=lambda *args: None),
        )
    for rows in (48, 72, 96, 144, 336, 512):
        args = (rows, 4608, 5120)
        monkeypatch.delenv("AITER_DSV41_PROFILE", raising=False)
        stock = bmm.gate_up_silu_kernel_for(*args)
        assert bmm.gate_up_silu_kernel_ok(stock)
        if rows in (48, 512):
            assert stock == bmm._gate_up_silu_dedicated_tuned(*args)
        for profile in ("dep4", "tp4_c16"):
            monkeypatch.setenv("AITER_DSV41_PROFILE", profile)
            with dep4.decode_scope(), c16_phase2.decode_scope(prepare=True):
                assert bmm.gate_up_silu_kernel_for(*args) == stock


@pytest.mark.parametrize("role", c16_attn_bank.SHAPES)
def test_attention_layouts(monkeypatch, role, placed_device):
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    monkeypatch.setenv("AITER_C16_PHASE2", "1")
    shape = c16_attn_bank.SHAPES[role]
    w = torch.empty(shape, dtype=torch.float8_e4m3fn)
    # Distinguish native 16-row blocks, K stages and grain pairs.
    w.view(torch.uint8).random_(generator=torch.Generator().manual_seed(7))
    dst = torch.empty(w.numel(), dtype=torch.uint8)
    pages = -(-w.nbytes // c16_attn_bank.PAGE)
    phase = np.arange(pages, dtype=np.uint8) % 2
    assert c16_phase2.attention_name(w, 48) is None
    with c16_phase2.decode_scope():
        exact = c16_phase2._EXACT[role]
        for rows in range(99):
            expected = None
            if 18 <= rows <= 96 and rows in exact:
                expected = exact[rows]
            elif 32 < rows <= 96:
                bucket = 48 if rows <= 48 else 72 if rows <= 72 else 96
                expected = (c16_phase2.NAMES[bucket][role], 0)
            assert c16_phase2.attention_config(w, rows) == expected
            assert c16_phase2.attention_name(w, rows) == (
                expected[0] if expected else None
            )
        rows = (18, 24, 30, 36, 42, 48, 72, 96)
        distances = {
            "wqkv_a": (None, None, None, 0, 0, 0, 0, 0),
            "wq_b": (2, 3, 3, 1, 1, 1, 1, 0),
            "wo_a": (0, 0, 0, 0, 0, 0, 0, 1),
            "wo_b": (0, 1, 1, 1, 1, 1, 0, 0),
            "indexer.wq_b": (2, 2, 1, 1, 1, 1, 1, 1),
        }
        assert {m: entry[1] for m, entry in exact.items()} == {
            m: d for m, d in zip(rows, distances[role], strict=True) if d is not None
        }
        for name, dist in exact.values():
            cfg = bmm.parse_bmm_mx32_kernel_name(name)
            assert cfg["pipelined"] and dist in range(4)
            if dist:
                assert cfg["tile_k"] % 256 == 0
                assert cfg["m_warp"] * cfg["n_warp"] == 4
        for name in {name for _, name in c16_phase2._LAYOUTS[role]}:
            cfg = bmm.parse_bmm_mx32_kernel_name(name)
            tn, tk = cfg["tile_n"], cfg["tile_k"]
            assert not shape[1] % (8 * tn) and not shape[2] % tk
            assert shape[2] // tk >= cfg["num_buffers"]
            assert bmm.mx32_lds_bytes(cfg, True) <= bmm._LDS_BYTES
            mask = c16_attn_bank._pack(dst, w, role, tn, tk, phase)
            assert mask == sum(1 << i for i in range(1, pages, 2))


def test_c16_requested_layout_first(monkeypatch, placed_device):
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    monkeypatch.setenv("AITER_C16_PHASE2", "1")
    w = _Weight(c16_attn_bank.SHAPES["wo_b"])
    monkeypatch.setattr(c16_phase2, "placed_cache", {})
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []

    def lookup(cache, key, weights, make, cost):
        calls.append(key[1:])
        cache[key] = None
        if len(calls) == 1:
            return SimpleNamespace(weight=w, mask=5), 7, None

    monkeypatch.setattr(c16_phase2, "_lookup", lookup)
    with c16_phase2.decode_scope(prepare=True):
        name = c16_phase2.attention_name(w, 18)
        cfg = bmm.parse_bmm_mx32_kernel_name(name)
        assert c16_phase2.attention_args(w, 18, name, cfg) == (w, 5, 7)
    assert calls == [(64, 512), (128, 512)]


def test_c16_grain_addresses(monkeypatch, placed_device):
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    for role, (b, n, k) in c16_attn_bank.SHAPES.items():
        for name in {name for _, name in c16_phase2._LAYOUTS[role]}:
            cfg = bmm.parse_bmm_mx32_kernel_name(name)
            tn, tk = cfg["tile_n"], cfg["tile_k"]
            grains = tn * tk // c16_attn_bank.G
            tiles = k // tk
            units = np.arange(b * (n // tn))[:, None]
            for dist in range(4):
                kt = np.minimum(np.arange(tiles) + dist, tiles - 1)
                base = ((units >> 1) * tiles + kt) * grains
                for g in range(grains):
                    q = base + g
                    for page in range(-(-(b * n * k) // c16_attn_bank.PAGE)):
                        half = (
                            ((1 << page) >> (base >> 6))
                            ^ (base >> 2)
                            ^ (base >> 5)
                            ^ units
                        ) & 1
                        flip = ((q >> 6 == page) ^ (q >> 2) ^ (q >> 5)) & 1
                        assert np.array_equal(half, flip ^ (units & 1))
                        last = ((2 * q + half) << 14) + 31 * 256 + 8192
                        assert last.max() < b * n * k


def test_dep4_fused_shape():
    name = bmm.bmm_mx32_kernel_name(64, 64, 512, 2, 2, 3)
    cfg = bmm.parse_bmm_mx32_kernel_name(name)
    assert dep4._eligible(dep4._A, 73, True, cfg)
    assert not dep4._eligible(dep4._A, 73, False, cfg)
    assert not dep4._eligible(dep4._Q, 73, True, cfg)
    assert not dep4._eligible(dep4._A, 73, True, {**cfg, "num_buffers": 9})


class _Weight:
    is_cuda = True
    device = torch.device("cuda", 0)
    dtype = torch.float8_e4m3fn
    _version = 0

    def __init__(self, shape):
        self.shape = shape
        self.nbytes = int(np.prod(shape))

    def is_inference(self):
        return False

    def is_contiguous(self):
        return True

    def element_size(self):
        return 1

    def data_ptr(self):
        return id(self)

    def detach(self):
        return self


def test_gate_default_placement_and_fallback(monkeypatch, placed_device):
    """Exercise the validated public gate path with host-only tensor descriptors."""

    class Operand(_Weight):
        def dim(self):
            return len(self.shape)

        def stride(self):
            return (self.shape[1], 1)

        def unsqueeze(self, axis):
            return Operand(self.shape[:axis] + (1,) + self.shape[axis:])

        def data_ptr(self):
            return 16

    m, n, k = 48, 4608, 5120
    x, w = Operand((m, k)), Operand((n, k))
    sx, sw = Operand((m, k // 32)), Operand((n // 32, k // 32))
    out, sy = Operand((m, n // 2)), Operand((m, n // 64))
    sx.dtype = sw.dtype = sy.dtype = torch.uint8
    name = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3)
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setattr(bmm, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(bmm, "gate_up_silu_kernel_for", lambda *args: name)
    monkeypatch.setattr(bmm, "_ptr_arg", lambda t: t)
    monkeypatch.setattr(bmm, "_fx", SimpleNamespace(Stream=lambda s: s))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    stock, packed, slot = object(), object(), object()
    placed = SimpleNamespace(_cf_by_specialization={})
    monkeypatch.setattr(bmm, "_placed_launcher", placed)
    monkeypatch.setattr(bmm, "gemm_a8w8_launcher", SimpleNamespace(lazy=lambda: stock))
    calls = []

    def check_scale(t, key, owner, shape):
        if t.shape != shape:
            raise RuntimeError(key)

    def resolve(weight, rows, fused, selected, parse):
        assert weight.shape == dep4._GATE and rows == m and fused and selected == name
        return (
            dep4.projection_name(weight, rows, fused, selected, parse),
            packed,
            7,
            slot,
        )

    def record(exe, *args, specialization_key):
        calls.append((exe, args, specialization_key))
        if exe is placed:
            placed._cf_by_specialization[specialization_key] = object()

    monkeypatch.setattr(bmm, "_check_e8m0", check_scale)
    monkeypatch.setattr(dep4, "resolve", resolve)
    monkeypatch.setattr(bmm, "_run_compiled", record)

    def run(limit=7.49, explicit=None):
        result = bmm.run_gate_up_silu_mxfp8_32_gfx1250(
            x, w, sx, sw, out, sy, limit, explicit
        )
        assert result is out and len(calls) == 1
        return calls.pop()

    baseline = run()
    assert baseline[0] is stock and baseline[1][2] is w
    with dep4.decode_scope():
        assert run() == baseline  # cold, unprepared specialization
    with dep4.decode_scope(prepare=True):
        assert run(explicit=name) == baseline
        assert run(0.0)[0] is stock and run(float("inf"))[0] is stock
        with pytest.raises(ValueError, match="unsupported kernel"):
            run(explicit=name + "_pl")
        with monkeypatch.context() as mp:
            mp.setattr(sw, "shape", (1, 1))
            with pytest.raises(RuntimeError, match="w_scale"):
                run()
        exe, args, spec = run()
        assert exe is placed and args[0] is out and args[2] is packed
        assert args[1].shape == (m, 1, k) and args[3:5] == (sx, sw)
        assert args[7:12] == (n, k, k // 32, k, n // 2)
        assert args[20:26] == (sy, True, 1, False, 7, slot)
        assert args[26:] == (dep4.prefetch_for(m, dep4._GATE), True, True, 7.49)
        assert spec[-3:] == ("partial", True, 7.49)
    with dep4.decode_scope():
        assert run()[0] is placed
        assert run(10.0)[0] is stock  # a different limit needs its own handle
        for profile in ("tp4_c16", ""):
            monkeypatch.setenv("AITER_DSV41_PROFILE", profile)
            assert run() == baseline


@pytest.mark.parametrize("rows", [72, 144, 513])
@pytest.mark.parametrize("pipelined", [0, 1])
def test_cold_fallback_preserves_stock_launch(
    monkeypatch, rows, pipelined, placed_device
):
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.delenv("AITER_C16_PHASE2", raising=False)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(bmm, "_placed_launcher", None)
    monkeypatch.setattr(bmm, "_fx", SimpleNamespace(Stream=lambda s: s))
    monkeypatch.setattr(bmm, "_ptr_arg", lambda t: t)
    monkeypatch.setattr(bmm, "_check_e8m0", lambda *args: None)
    monkeypatch.setattr(
        bmm,
        "_check_bmm_operands",
        lambda *args, **kwargs: (rows, 1, 32768, 1280, "bf16"),
    )
    stock = object()
    monkeypatch.setattr(bmm, "gemm_a8w8_launcher", SimpleNamespace(lazy=lambda: stock))
    calls = []
    monkeypatch.setattr(
        bmm, "_run_compiled", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    w = _Weight(dep4._Q)
    x = SimpleNamespace(shape=(rows, 1, 1280), device=w.device, is_cuda=True)
    out = SimpleNamespace(device=w.device)
    scale = SimpleNamespace(device=w.device)
    name = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3)
    if pipelined:
        name += "_pl"
    with dep4.decode_scope(prepare=True):
        assert (
            bmm.run_bmm_a8w8_mxfp8_32_gfx1250(x, w, scale, scale, out, name, True)
            is out
        )
    ((args, kwargs),) = calls
    assert args[0] is stock and args[3] is w and args[1] is out
    assert len(args) == 42 and len(kwargs["specialization_key"]) == 22
    assert args[13:16] == (64, 128, 256)
    assert args[36:] == (False, 0.0, False, False, 0.0, pipelined)
    assert kwargs["specialization_key"][-1] == pipelined
    assert bmm._placed_launcher is None


@pytest.mark.parametrize("shape", (dep4._Q, dep4._A, dep4._O))
def test_prepared_dispatch(monkeypatch, shape, placed_device):
    """CPU: run the real resolver and dispatch, substituting only device operations."""
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.delenv("AITER_C16_PHASE2", raising=False)
    stream = SimpleNamespace(cuda_stream=9, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    for key in ("placed_cache", "_used", "_ready", "_eager", "_captures"):
        monkeypatch.setattr(dep4, key, {})
    monkeypatch.setattr(dep4, "_rejected", set())
    monkeypatch.setattr(dep4, "partition_supported", lambda index: True)
    monkeypatch.setattr(dep4, "_refill", lambda pool, dev: pool.append(object()))
    monkeypatch.setattr(torch, "full", lambda *args, **kwargs: object())
    w = _Weight(shape)
    packed = object()
    calls = []

    def pack(src, tn, tk):
        assert not capturing
        calls.append("pack")
        return dep4._View(src, src._version, packed, 7)

    def latch(slot, stream, index, prepare):
        calls.append("warm latch" if prepare else "live latch")
        return True

    def capture_slot(dev):
        calls.append("capture latch")
        return dep4._ready[dev.index][-1]

    monkeypatch.setattr(dep4, "_pack", pack)
    monkeypatch.setattr(dep4, "_latch", latch)
    monkeypatch.setattr(dep4, "_capture_slot", capture_slot)
    launcher = SimpleNamespace(_cf_by_specialization={})
    monkeypatch.setattr(bmm, "_placed_launcher", launcher)
    monkeypatch.setattr(bmm, "_ptr_arg", lambda t: t)
    monkeypatch.setattr(bmm, "_fx", SimpleNamespace(Stream=lambda s: s))
    b, n, k = shape
    buf = SimpleNamespace(device=w.device)
    scale_out = buf if shape == dep4._A else None

    def run_compiled(exe, *args, specialization_key):
        assert exe is launcher and args[2] is packed
        assert args[7:12] == (n, k, b * (k // 32), b * k, b * n)
        assert args[19] == b and args[21] == (scale_out is not None)
        assert args[-3:-1] == (False, 7)
        assert (args[-1] is dep4._ready[0][-1]) == capturing
        if capturing:
            assert specialization_key in exe._cf_by_specialization
        exe._cf_by_specialization[specialization_key] = object()
        calls.append("gemm")

    monkeypatch.setattr(bmm, "_run_compiled", run_compiled)
    stock = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3)

    def run(rows=145, output="bf16"):
        x = SimpleNamespace(shape=(rows, b, k), device=w.device, is_cuda=True)
        return bmm._run_placed_projection(x, w, buf, buf, buf, scale_out, stock, output)

    with dep4.decode_scope():
        assert not run() and not calls
    with dep4.decode_scope(prepare=True):
        capturing = True
        assert not run() and not calls
        capturing = False
        assert not run(5) and not run(769) and not calls
        assert run() and calls == ["pack", "warm latch", "gemm"]
    calls.clear()
    with dep4.decode_scope(prepare=False):
        assert run() and calls == ["live latch", "gemm"]
        calls.clear()
        capturing = True
        assert not run(output="f16") and not calls
        assert run() and calls == ["capture latch", "gemm"]
        calls.clear()
        w._version += 1
        assert not run() and not calls


@pytest.mark.parametrize("role", c16_attn_bank.SHAPES)
def test_c16_prepared_only(monkeypatch, role, placed_device):
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    monkeypatch.setenv("AITER_C16_PHASE2", "1")
    w = _Weight(c16_attn_bank.SHAPES[role])
    b, _, k = w.shape
    x = SimpleNamespace(shape=(48, b, k), device=w.device, is_cuda=True)
    buf = SimpleNamespace(device=w.device)
    stream = SimpleNamespace(cuda_stream=7, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    for key in ("placed_cache", "_used", "_ready", "_eager", "_captures", "_fallbacks"):
        monkeypatch.setattr(c16_phase2, key, {})
    monkeypatch.setattr(c16_phase2, "_capture_id", lambda handle: 27)
    monkeypatch.setattr(c16_phase2, "_refresh", lambda *args: True)
    monkeypatch.setattr(c16_phase2, "_CACHE_LIMIT", 1 << 30)
    monkeypatch.setattr(
        torch,
        "full",
        lambda shape, *args, **kwargs: torch.zeros(shape, dtype=torch.int32),
    )
    packed = object()
    monkeypatch.setattr(
        c16_phase2, "Bank", lambda *args: SimpleNamespace(weight=packed, mask=11)
    )
    launcher = SimpleNamespace(_cf_by_specialization={})
    monkeypatch.setattr(bmm, "_placed_launcher", launcher)
    monkeypatch.setattr(bmm, "_ptr_arg", lambda t: t)
    monkeypatch.setattr(bmm, "_fx", SimpleNamespace(Stream=lambda s: s))

    def launch(exe, *args, specialization_key):
        assert args[2] is packed and args[23:25] == (True, 11)
        name, dist = c16_phase2.attention_config(w, x.shape[0])
        assert args[26:] == ((dist,) if dist else ())
        assert specialization_key[3] == name
        assert specialization_key[6:] == args[26:]
        if capturing:
            assert specialization_key in exe._cf_by_specialization
        exe._cf_by_specialization[specialization_key] = object()

    monkeypatch.setattr(bmm, "_run_compiled", launch)

    def run():
        return bmm._run_placed_projection(
            x,
            w,
            buf,
            buf,
            buf,
            buf if role == "wo_a" else None,
            "stock",
            "bf16",
        )

    # Exercise overlapping shapes without allowing a second placed lookup,
    # including unplaced C16 small rows (m=12) where DEP4 has an active entry.
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setattr(
        dep4, "projection_name", lambda *args: pytest.fail("unexpected DEP4 retry")
    )
    with dep4.decode_scope(), c16_phase2.decode_scope(prepare=True):
        x.shape = (12, b, k)
        assert not run()
        x.shape = (48, b, k)
        assert run()
    with dep4.decode_scope(), c16_phase2.decode_scope():
        capturing = True
        x.shape = (72, b, k)
        if c16_phase2.attention_config(w, 48) != c16_phase2.attention_config(w, 72):
            assert not run() and not c16_phase2._captures
            assert c16_phase2.stats(0)["stock_fallbacks"] == 1
        x.shape = (48, b, k)
        assert run() and run()
        assert len(c16_phase2._captures) == 1


@pytest.mark.parametrize("rows,shape", list(dep4._TILES))
def test_layout_checks(rows, shape, monkeypatch, placed_device):
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    tile = dep4._TILES[rows, shape]
    cfg = bmm.parse_bmm_mx32_kernel_name("flydsl_bmm_mxfp8_32_wmma_t" + tile)
    assert dep4._eligible(shape, rows, False, cfg)
    for key, value in (
        ("split_k", 2),
        ("cluster_n", 2),
        ("tile_n", 96),
        ("tile_k", 32),
    ):
        assert not dep4._eligible(shape, rows, False, {**cfg, key: value})
    assert not dep4._eligible(shape, rows, True, cfg)
    assert not dep4._eligible(shape, 5, False, cfg)
    assert dep4._eligible(shape, 6, False, cfg)
    assert dep4._eligible(shape, 768, False, cfg)
    assert not dep4._eligible(shape, 769, False, cfg)
    assert not dep4._eligible(shape, 0, False, cfg)
    assert not dep4._eligible(shape, rows, False, None)
    assert dep4.reserve_bytes(384, 40) <= dep4.RESERVE_BYTES
    assert dep4.reserve_bytes(768, 40) <= dep4.RESERVE_BYTES


def test_refill_one_spare(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device: type("S", (), {"synchronize": lambda: None}),
    )
    pool = [torch.tensor([-8, -1], dtype=torch.int32)]
    dep4._refill(pool, "cpu")
    dep4._refill(pool, "cpu")
    assert len({s.data_ptr() for s in pool}) == len(pool) == 512
    assert all(s.tolist() == [-8, -1] for s in pool)
    assert all(b.data_ptr() - a.data_ptr() == 128 for a, b in pairwise(pool[1:]))
    del pool[384:]
    dep4._refill(pool, "cpu")
    assert len(pool) == 384
    pool.pop()
    dep4._refill(pool, "cpu")
    assert len(pool) == 512


def test_all_gfx1250_32x32_bmm_csv_rows_parse_cleanly():
    import csv

    cfg_dir = Path(__file__).resolve().parents[1] / "aiter/configs/model_configs"
    csv_files = sorted(cfg_dir.glob("*a8w8_blockscale_mxscale_bpreshuffle*.csv"))
    assert csv_files
    checked = 0
    for csv_path in csv_files:
        with csv_path.open(encoding="utf-8") as fh:
            for line_no, row in enumerate(csv.DictReader(fh), start=2):
                if (
                    row.get("gfx") != "gfx1250"
                    or row.get("w_scale_block") != "32x32"
                    or row.get("libtype") != "flydsl"
                ):
                    continue
                name = row["kernelName"]
                checked += 1
                if bmm.is_compute_wmma_kernel_name(name):
                    continue
                cfg, err = bmm._parse_bmm_mx32_kernel_name_cached(name)
                assert (
                    err is None and cfg is not None
                ), f"{csv_path.name}:{line_no} failed stock BMM parse: {err}"
    assert checked > 0


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires HIP graphs",
)
@pytest.mark.parametrize("m", (1, 2, 4, 5, 6, 12, 18, 24, 36, 48, 72))
def test_small_rows_bypass_stock(monkeypatch, m):
    if not dep4.partition_supported(torch.cuda.current_device()):
        pytest.skip("requires gfx1250 SPX/NPS1")
    monkeypatch.delenv("AITER_C16_PHASE2", raising=False)
    monkeypatch.setattr(bmm, "_placed_launcher", None)
    attempts = []
    dispatch = bmm._run_placed_projection

    def track(*args, **kwargs):
        attempts.append(args[0].shape[0])
        return dispatch(*args, **kwargs)

    monkeypatch.setattr(bmm, "_run_placed_projection", track)
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setattr(dep4, "placed_cache", {})
    monkeypatch.setattr(dep4, "_used", {})
    monkeypatch.setattr(dep4, "_ready", {})
    monkeypatch.setattr(dep4, "_rejected", set())
    monkeypatch.setattr(dep4, "_pack", lambda *args: pytest.fail("unexpected bank"))
    resolve = dep4.resolve
    calls = []

    def observe(w, rows, *args):
        result = resolve(w, rows, *args)
        calls.append((rows, torch.cuda.is_current_stream_capturing(), result))
        return result

    monkeypatch.setattr(dep4, "resolve", observe)
    slots = len(dep4._slots)
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        w = torch.randn(dep4._Q, device="cuda", dtype=torch.float16).to(
            torch.float8_e4m3fn
        )
        ws = torch.full((1, 1024, 40), 125, dtype=torch.uint8, device="cuda")
        run = bmm.run_bmm_a8w8_mxfp8_32_gfx1250
        x = torch.randn((m, 1, 1280), device="cuda").to(w.dtype)
        xs = torch.full((m, 1, 40), 125, dtype=torch.uint8, device="cuda")
        y = torch.empty((m, 1, 32768), dtype=torch.bfloat16, device="cuda")
        args = (x, w, xs, ws, y)
        ref = run(*args, w_scale_32x32=True).view(torch.uint8).clone()
        attempts.clear()
        calls.clear()
        with dep4.decode_scope(prepare=False):
            y.zero_()
            run(*args, w_scale_32x32=True)
            assert torch.equal(y.view(torch.uint8), ref)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run(*args, w_scale_32x32=True)
            y.zero_()
            graph.replay()
            assert torch.equal(y.view(torch.uint8), ref)
        assert attempts == ([] if m < 6 else [m, m])
        if m < 6:
            with dep4.decode_scope(prepare=True):
                run(*args, w_scale_32x32=True)
            assert not attempts
        assert not calls
        assert len(dep4._slots) == slots and not dep4._ready
        assert not dep4.placed_cache and not dep4._used and not dep4._rejected


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires HIP graphs",
)
@pytest.mark.parametrize(
    "failure", ["cold", "partition", "probe", "oom", "budget", "live", None]
)
def test_paired_graphs(monkeypatch, failure):
    if not dep4._partition(torch.cuda.current_device()):
        pytest.skip("requires gfx1250 SPX/NPS1")
    from aiter.ops.flydsl.kernels import dep4 as kernels

    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setattr(dep4, "_rejected", set())
    if failure == "budget":
        monkeypatch.setattr(dep4, "_CACHE_LIMIT", 0)
    if failure == "partition":
        monkeypatch.setattr(dep4, "_partition", lambda index: False)
    probes = []
    if failure == "probe":
        monkeypatch.setattr(
            kernels, "probe_pages", lambda buf: probes.append(buf.data_ptr())
        )
    if failure == "oom":

        def unavailable(*args):
            raise torch.OutOfMemoryError

        monkeypatch.setattr(dep4, "_pack", unavailable)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.inference_mode():
        w = torch.randn(dep4._Q, device="cuda", dtype=torch.float16).to(
            torch.float8_e4m3fn
        )
        original = w.view(torch.uint8).clone()
        slots = len(dep4._slots)
        graphs = []
        for m in [145] if failure else range(73, 93):
            x = torch.randn((m, 1, 1280), device="cuda").to(w.dtype)
            xs = torch.full((m, 1, 40), 125, dtype=torch.uint8, device="cuda")
            ws = torch.full((1, 1024, 40), 125, dtype=torch.uint8, device="cuda")
            y = torch.empty((m, 1, 32768), dtype=torch.bfloat16, device="cuda")
            args = (x, w, xs, ws, y)
            run = bmm.run_bmm_a8w8_mxfp8_32_gfx1250
            ref = run(*args, w_scale_32x32=True).clone()
            with dep4.decode_scope(prepare=failure != "live"):
                if failure != "cold":
                    run(*args, w_scale_32x32=True)
                if failure == "probe":
                    run(*args, w_scale_32x32=True)
                    assert len(probes) == len(set(probes)) == 5
                for _ in range(2):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=s):
                        run(*args, w_scale_32x32=True)
                        run(*args, w_scale_32x32=True)  # Same segment: no second latch.
                    graphs.append((graph, args, ref))
        fresh = dep4._slots[slots:]
        assert (
            len({t.data_ptr() for t in fresh}) == len(fresh) == (0 if failure else 40)
        )
        assert all(t.tolist() == [-8, -1] for t in fresh)
        streams = [torch.cuda.Stream() for _ in range(4)]
        for i, (graph, args, ref) in enumerate(graphs):
            replay = streams[i % len(streams)]
            replay.wait_stream(s)
            with torch.cuda.stream(replay):
                args[-1].zero_()
                graph.replay()
                assert torch.equal(args[-1].view(torch.uint8), ref.view(torch.uint8))
            s.wait_stream(replay)
        assert all(0 <= t[0].item() < 8 and t[1].item() == -1 for t in fresh)
        assert torch.equal(w.view(torch.uint8), original)


def test_invalidate_layouts_and_accounting(monkeypatch):
    a, b = torch.zeros(4), torch.zeros(8)
    views = {(1, 128, 256): a, (1, 256, 128): a, (2, 64, 512): b}
    cost = sum(t.nbytes + dep4._PAGE for t in views.values())
    monkeypatch.setattr(
        dep4, "placed_cache", {k: dep4._View(t, 0, t, 0) for k, t in views.items()}
    )
    monkeypatch.setattr(dep4, "_rejected", {(1, 64, 512), (2, 128, 512)})
    monkeypatch.setattr(dep4, "_used", {None: cost})
    monkeypatch.setattr(dep4, "_captures", {(0, 1, 2): object()})
    with pytest.raises(RuntimeError, match="raw pointers"):
        dep4.invalidate(1)
    assert len(dep4.placed_cache) == 3 and dep4._used == {None: cost}
    dep4._captures.clear()
    dep4.invalidate(1)
    assert list(dep4.placed_cache) == [(2, 64, 512)]
    assert dep4._rejected == {(2, 128, 512)}
    assert dep4._used == {None: b.nbytes + dep4._PAGE}
    dep4.invalidate()
    assert not dep4.placed_cache and not dep4._rejected and not dep4._used


def test_launch_error_retains_slot(monkeypatch):
    device = torch.device("cuda", 0)
    stream = SimpleNamespace(cuda_stream=8)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    slot = torch.tensor([-8, -1], dtype=torch.int32)
    pool = [slot]
    monkeypatch.setattr(dep4, "_ready", {device.index: pool})
    monkeypatch.setattr(dep4, "_captures", {})
    monkeypatch.setattr(graph_alloc, "_capture_id", lambda stream: 1)

    def fail(*args, **kwargs):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(dep4, "_latch", fail)
    with pytest.raises(RuntimeError, match="compile failed"):
        dep4._capture_slot(device)
    assert len(pool) == 1 and pool[0] is slot and not dep4._captures
    monkeypatch.setattr(dep4, "_latch", lambda *args: False)
    assert dep4._capture_slot(device) is None
    assert len(pool) == 1 and pool[0] is slot and not dep4._captures
    monkeypatch.setattr(dep4, "_slots", [])
    monkeypatch.setattr(dep4, "_latch", lambda *args: True)
    assert dep4._capture_slot(device) is slot
    assert dep4._capture_slot(device) is slot
    assert not pool and len(dep4._slots) == 1
    stream.cuda_stream += 1
    assert dep4._capture_slot(device) is None


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires HIP graphs",
)
def test_segmented_capture_pool(monkeypatch):
    index = torch.cuda.current_device()
    if not dep4.partition_supported(index):
        pytest.skip("requires gfx1250 SPX/NPS1")
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.setattr(dep4, "_ready", {})
    monkeypatch.setattr(dep4, "_rejected", set())
    captures = []
    original = dep4.resolve

    def observe(*args):
        result = original(*args)
        if torch.cuda.is_current_stream_capturing():
            captures.append(result)
        return result

    monkeypatch.setattr(dep4, "resolve", observe)
    stream = torch.cuda.Stream()
    with (
        torch.inference_mode(),
        torch.cuda.stream(stream),
        dep4.decode_scope(prepare=True),
    ):
        w = torch.randn(dep4._Q, device="cuda", dtype=torch.float16).to(
            torch.float8_e4m3fn
        )
        m = 145
        x = torch.randn((m, 1, 1280), device="cuda").to(w.dtype)
        xs = torch.full((m, 1, 40), 125, dtype=torch.uint8, device="cuda")
        ws = torch.full((1, 1024, 40), 125, dtype=torch.uint8, device="cuda")
        y = torch.empty((m, 1, 32768), dtype=torch.bfloat16, device="cuda")

        def run():
            return bmm.run_bmm_a8w8_mxfp8_32_gfx1250(
                x, w, xs, ws, y, w_scale_32x32=True
            )

        ref = run().clone()  # The only eager warmup for all segments.
        assert len(dep4._ready[index]) == 512
        graphs = []
        for _ in range(260):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            run()
            graph.capture_end()
            graphs.append(graph)
        assert len(captures) == 260 and all(r is not None for r in captures)
        slots = [r[-1] for r in captures]
        assert len({t.data_ptr() for t in slots}) == 260
        assert len(dep4._ready[index]) == 252
        assert torch.stack(slots).tolist() == [[-8, -1]] * 260
        for graph in graphs:
            y.zero_()
            graph.replay()
            assert torch.equal(y.view(torch.uint8), ref.view(torch.uint8))
        assert all(0 <= a < 8 and b == -1 for a, b in torch.stack(slots).tolist())


def test_c16_moe_latch_miss_does_not_pin_map(monkeypatch):
    w = _Weight((1, 2, 3))
    key = (w.data_ptr(),)
    bank = c16_phase2._Views((w,), object(), 0)
    scratch, slot = object(), object()
    bank.pool.append(scratch)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=5)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(c16_phase2, "_capture_id", lambda stream: 9)
    monkeypatch.setattr(c16_phase2, "_moe_cache", {key: bank})
    monkeypatch.setattr(c16_phase2, "_ready", {0: [slot]})
    monkeypatch.setattr(c16_phase2, "_captures", {})
    monkeypatch.setattr(c16_phase2, "_fallbacks", {})
    monkeypatch.setattr(c16_phase2, "_refresh", lambda *args: False)

    def lookup():
        return c16_phase2._lookup(c16_phase2._moe_cache, key, (w,), None, 0)

    assert lookup() is None
    assert bank.pool == [scratch] and not bank.captured
    assert c16_phase2._ready[0] == [slot] and not c16_phase2._captures
    monkeypatch.setattr(c16_phase2, "_refresh", lambda *args: True)
    assert lookup() == lookup() == (bank.value, slot, scratch)
    assert not bank.pool and len(bank.captured) == 1
    assert not c16_phase2._ready[0]


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HIP"
)
@pytest.mark.parametrize("role", tuple(c16_attn_bank.SHAPES))
def test_c16_projection_bytes(monkeypatch, role):
    if not dep4.partition_supported(torch.cuda.current_device()):
        pytest.skip("requires gfx1250 SPX/NPS1")
    monkeypatch.setenv("AITER_DSV41_PROFILE", "tp4_c16")
    monkeypatch.setenv("AITER_C16_PHASE2", "1")
    monkeypatch.delenv("AITER_DEP4_PHASE2", raising=False)
    b, n, k = c16_attn_bank.SHAPES[role]
    fp8 = torch.float8_e4m3fn
    w = torch.randn((b, n, k), device="cuda", dtype=torch.bfloat16).to(fp8)
    ws = torch.randint(
        123, 130, (b, n // 32, k // 32), device="cuda", dtype=torch.uint8
    )
    calls = []
    launch = bmm._run_placed_projection

    def observe(*args, **kwargs):
        result = launch(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(bmm, "_run_placed_projection", observe)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in (18, 24, 30, 33, 36, 42, 48, 72, 96):
            with c16_phase2.decode_scope():
                if c16_phase2.attention_name(w, m) is None:
                    continue
            x = torch.randn((m, b, k), device="cuda", dtype=torch.bfloat16).to(fp8)
            xs = torch.randint(
                123, 130, (m, b, k // 32), device="cuda", dtype=torch.uint8
            )
            out = torch.empty(
                (m + 2, b, n), device="cuda", dtype=fp8 if b == 2 else torch.bfloat16
            )
            scales = (
                torch.empty((m + 2, b * n // 32), device="cuda", dtype=torch.uint8)
                if b == 2
                else None
            )
            buffers = [out.view(torch.uint8)] + ([] if scales is None else [scales])

            def run(x=x, xs=xs, out=out, scales=scales):
                bmm.run_bmm_a8w8_mxfp8_32_gfx1250(
                    x,
                    w,
                    xs,
                    ws,
                    out[1:-1],
                    None,
                    True,
                    None if scales is None else scales[1:-1],
                )

            before = c16_phase2.stats()["stock_fallbacks"]
            calls.clear()
            with c16_phase2.decode_scope(prepare=True):
                run()
            graph = torch.cuda.CUDAGraph()
            with c16_phase2.decode_scope(), torch.cuda.graph(graph, stream=stream):
                run()
            assert calls == [True, True]
            assert c16_phase2.stats()["stock_fallbacks"] == before
            for _ in range(2):
                xs.random_(123, 130)
                for buf in buffers:
                    buf.fill_(0xA5)
                with c16_phase2.decode_scope(False):
                    run()
                refs = [buf[1:-1].clone() for buf in buffers]
                for buf in buffers:
                    buf.fill_(0x5A)
                graph.replay()
                for buf, ref in zip(buffers, refs, strict=True):
                    assert torch.equal(buf[1:-1], ref)
                    assert (buf[[0, -1]] == 0x5A).all().item()
    stream.synchronize()


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HIP"
)
def test_probe_pages_under_stream_traffic():
    from threading import Event

    from aiter.ops.flydsl.dep4 import probe_pages

    dev = torch.cuda.current_device()
    if not dep4.partition_supported(dev):
        pytest.skip("requires gfx1250 SPX/NPS1")
    raw = torch.empty(42 << 20, dtype=torch.uint8, device=dev)
    buf = raw.narrow(0, -raw.data_ptr() % (2 << 20), 40 << 20).zero_()
    reference = probe_pages(buf)
    assert reference is not None and reference.shape == (20,)
    stream = torch.cuda.Stream(device=dev)
    ready, stop = Event(), Event()

    def traffic():
        with torch.cuda.device(dev), torch.cuda.stream(stream):
            # Intermittent 8 MiB RMW bursts emulate startup traffic. A fully
            # saturated memory bus does not provide a latency signal.
            scratch = torch.zeros(2 << 20, device=dev, dtype=torch.int32)
            batches = 0
            while not stop.is_set():
                scratch.add_(1)
                stream.synchronize()
                batches += 1
                ready.set()
                stop.wait(0.0005)
            return batches

    with ThreadPoolExecutor(1) as pool:
        worker = pool.submit(traffic)
        try:
            assert ready.wait(30)
            for _ in range(20):
                np.testing.assert_array_equal(probe_pages(buf), reference)
        finally:
            stop.set()
            assert worker.result() > 1


@pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(), reason="requires HIP"
)
def test_dep4_wo_a_concurrent_replay_bytes(monkeypatch):
    if not dep4.partition_supported(torch.cuda.current_device()):
        pytest.skip("requires gfx1250 SPX/NPS1")
    monkeypatch.setenv("AITER_DSV41_PROFILE", "dep4")
    monkeypatch.setenv("AITER_DEP4_PHASE2", "1")
    monkeypatch.delenv("AITER_C16_PHASE2", raising=False)
    b, n, k = dep4._A  # (8, 1024, 4096)
    fp8 = torch.float8_e4m3fn
    w0 = torch.randn((b, n, k), device="cuda", dtype=torch.bfloat16).to(fp8)
    ws0 = torch.randint(
        123, 130, (b, n // 32, k // 32), device="cuda", dtype=torch.uint8
    )
    w1 = torch.randn((b, n, k), device="cuda", dtype=torch.bfloat16).to(fp8)
    ws1 = torch.randint(
        123, 130, (b, n // 32, k // 32), device="cuda", dtype=torch.uint8
    )
    calls = []
    launch = bmm._run_placed_projection

    def observe(*args, **kwargs):
        result = launch(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(bmm, "_run_placed_projection", observe)
    s0 = torch.cuda.Stream()
    s1 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    s1.wait_stream(torch.cuda.current_stream())
    for m in (36, 96, 144, 192, 240, 288, 384):
        x0 = torch.randn((m, b, k), device="cuda", dtype=torch.bfloat16).to(fp8)
        xs0 = torch.randint(123, 130, (m, b, k // 32), device="cuda", dtype=torch.uint8)
        out0 = torch.empty((m + 2, b, n), device="cuda", dtype=fp8)
        sc0 = torch.empty((m + 2, b * n // 32), device="cuda", dtype=torch.uint8)

        x1 = torch.randn((m, b, k), device="cuda", dtype=torch.bfloat16).to(fp8)
        xs1 = torch.randint(123, 130, (m, b, k // 32), device="cuda", dtype=torch.uint8)
        out1 = torch.empty((m + 2, b, n), device="cuda", dtype=fp8)
        sc1 = torch.empty((m + 2, b * n // 32), device="cuda", dtype=torch.uint8)

        def run0(x0=x0, xs0=xs0, out0=out0, sc0=sc0):
            bmm.run_bmm_a8w8_mxfp8_32_gfx1250(
                x0, w0, xs0, ws0, out0[1:-1], None, True, sc0[1:-1]
            )

        def run1(x1=x1, xs1=xs1, out1=out1, sc1=sc1):
            bmm.run_bmm_a8w8_mxfp8_32_gfx1250(
                x1, w1, xs1, ws1, out1[1:-1], None, True, sc1[1:-1]
            )

        with torch.cuda.stream(s0):
            run0()
        with torch.cuda.stream(s1):
            run1()
        s0.synchronize()
        s1.synchronize()
        ref_out0, ref_sc0 = out0[1:-1].view(torch.uint8).clone(), sc0[1:-1].clone()
        ref_out1, ref_sc1 = out1[1:-1].view(torch.uint8).clone(), sc1[1:-1].clone()

        dep4.reset_stats()
        calls.clear()
        with torch.cuda.stream(s0), dep4.decode_scope(prepare=True):
            run0()
        with torch.cuda.stream(s1), dep4.decode_scope(prepare=True):
            run1()
        g0 = torch.cuda.CUDAGraph()
        g1 = torch.cuda.CUDAGraph()
        with dep4.decode_scope(), torch.cuda.graph(g0, stream=s0):
            run0()
        with dep4.decode_scope(), torch.cuda.graph(g1, stream=s1):
            run1()
        assert calls == [True, True, True, True], (m, calls)
        assert dep4.stats()["fallbacks_total"] == 0, m

        # Concurrent dual-stream back-to-back graph replay exercises LDS-to-TDM
        # store ordering across resident waves.
        for _ in range(8):
            with torch.cuda.stream(s0):
                out0.view(torch.uint8).fill_(0x5A)
                sc0.fill_(0x5A)
                g0.replay()
            with torch.cuda.stream(s1):
                out1.view(torch.uint8).fill_(0xA5)
                sc1.fill_(0xA5)
                g1.replay()
            s0.synchronize()
            s1.synchronize()
            assert torch.equal(out0[1:-1].view(torch.uint8), ref_out0), m
            assert torch.equal(sc0[1:-1], ref_sc0), m
            assert (out0.view(torch.uint8)[[0, -1]] == 0x5A).all().item(), m
            assert (sc0[[0, -1]] == 0x5A).all().item(), m
            assert torch.equal(out1[1:-1].view(torch.uint8), ref_out1), m
            assert torch.equal(sc1[1:-1], ref_sc1), m
            assert (out1.view(torch.uint8)[[0, -1]] == 0xA5).all().item(), m
            assert (sc1[[0, -1]] == 0xA5).all().item(), m


def test_pack_honors_first_call_kernel_probe_patch(monkeypatch):
    """Patching kernels.dep4.probe_pages before the first _pack() must take effect."""
    import sys
    import types

    import aiter.ops.flydsl as flydsl_pkg

    def orig_fn(buf):
        return [0]

    def fail_probe(_buf):
        raise AssertionError("dep4.probe_pages should not run when patched")

    seen = []
    fake_kdep4 = types.ModuleType("aiter.ops.flydsl.kernels.dep4")
    fake_kdep4._ORIG_PROBE_PAGES = orig_fn
    fake_kdep4.probe_pages = lambda buf: seen.append(buf.nbytes)
    fake_kernels = types.ModuleType("aiter.ops.flydsl.kernels")
    fake_kernels.dep4 = fake_kdep4
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.kernels", fake_kernels)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.kernels.dep4", fake_kdep4)
    monkeypatch.setattr(flydsl_pkg, "kernels", fake_kernels, raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_k: None)
    monkeypatch.setattr(dep4, "probe_pages", fail_probe)

    w = torch.zeros((2 * dep4._GRAIN,), dtype=torch.uint8)
    assert dep4._pack(w, 32, 128) is None
    assert seen == [dep4._PAGE] * 8  # partial-page tensor retries 8 times


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
