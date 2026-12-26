# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host behavior of the gfx1250 persistent kernel: launch ordering, warmup and
the LDS fallback. No GPU needed."""

import importlib
import math
from types import SimpleNamespace

import pytest
import torch
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")
install_mori_stand_in()

from aiter import ActivationType, QuantType
from aiter.jit import core
from aiter.ops.flydsl import iod_locality, mega_iod_locality
from aiter.ops.flydsl.kernels import tensor_shim
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe, transport
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import host


@pytest.fixture(autouse=True)
def _megakernel_on(monkeypatch):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")


def _k3(world, routed=896, shared=2):
    """Kimi-K3: top-16, ``shared`` replicas a rank, SiTUv2."""
    return mega_moe.MegaMoEConfig(
        recipe=mega_moe.MegaMoERecipe.from_legacy(
            stage1_fused=True,
            stage2_fused=True,
            dispatch_wire="fp4",
            combine_quant="none",
            activation=ActivationType.Situv2,
            gate_mode=mega_moe.GateMode.INTERLEAVE.value,
            quant_type=QuantType.per_1x32,
            swiglu_limit=0.0,
        ),
        geometry=mega_moe.MegaMoEGeometry(
            rank=0,
            world_size=world,
            model_dim=3584,
            inter_dim=3072,
            experts=routed + shared * world,
            topk=16 + shared,
            max_tokens_per_rank=1024,
        ),
    )


def test_external_output_waits_before_persistent_launch(monkeypatch):
    calls = []
    event = object()
    stream = SimpleNamespace(wait_event=lambda e: calls.append(("wait", e)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    mega = object.__new__(mega_moe.MegaMoEGfx1250)
    mega._moev2 = lambda args: None
    mega._resolve_combine_quant = lambda wire: 0
    mega._check_inputs = mega._check_post_norm = lambda *args: None
    mega._situ_floats = lambda: (1.0, 1.0)
    shared = torch.ones(2, 5120, dtype=torch.bfloat16)

    def launch(*args, **kwargs):
        calls.append(("launch", kwargs["shared_add"] is shared))
        return shared

    mega._ep = SimpleNamespace(
        megakernel_for=lambda bound: SimpleNamespace(forward=launch),
        drop_pending_plan=lambda: calls.append("drop"),
    )
    result = mega.forward(
        shared,
        None,
        None,
        w1=None,
        w2=None,
        w1_scale=None,
        w2_scale=None,
        shared_add=shared,
        shared_ready=event,
    )
    assert result is shared
    assert calls == [("wait", event), "drop", ("launch", True)]


def test_mhc_cold_and_cached_ranks_take_same_barrier(monkeypatch):
    mhc = importlib.import_module("aiter.ops.mega_mhc")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls = []
    name = "module_mega_mhc_stream_h5120"

    def load(module):
        assert module == name
        calls.append("load")
        if "build" not in calls:
            raise ModuleNotFoundError(module)

    def build(module):
        assert module == name
        calls.append("build")

    monkeypatch.setattr(core, "get_module", load)
    monkeypatch.setattr(core, "build_ctypes_module", build)
    geo = SimpleNamespace(inter_dim=2304, experts=384, max_tokens_per_rank=1024)
    cfg = SimpleNamespace(geometry=geo, hidden_dim=5120, topk=6)
    comm = SimpleNamespace(barrier=lambda: calls.append("barrier"))
    warm = mhc._precompile_stream_h5120
    warm.cache_clear()
    try:
        transport._warm_dsv_mhc(cfg, comm)
        assert not calls
        geo.max_tokens_per_rank = 2048
        transport._warm_dsv_mhc(cfg, comm)
        transport._warm_dsv_mhc(cfg, comm)
        warm.cache_clear()  # another process, same prebuilt library
        transport._warm_dsv_mhc(cfg, comm)
        assert calls == [
            "load",
            "build",
            "load",
            "barrier",
            "barrier",
            "load",
            "barrier",
        ]
        cfg.hidden_dim = 7168
        transport._warm_dsv_mhc(cfg, comm)
        assert calls.count("barrier") == 3
    finally:
        warm.cache_clear()


@pytest.mark.parametrize("name", ["place_w13", "place_w2"])
def test_legacy_iod_loader_keeps_registries_separate(monkeypatch, name):
    calls = []
    weight, scale = torch.empty(1), torch.empty(1)
    place = getattr(iod_locality, name)
    monkeypatch.setattr(
        mega_iod_locality, name, lambda *args: calls.append(args) or True
    )
    monkeypatch.setattr(mega_iod_locality, "mode", lambda: 0)
    assert not place(weight, scale, 96)
    assert not calls
    monkeypatch.setattr(mega_iod_locality, "mode", lambda: 1)
    assert place(weight, scale, 96)
    assert calls == [(weight, scale, 96)]
    monkeypatch.setattr(iod_locality, "is_placed", lambda w: True)
    with pytest.raises(ValueError, match="grouped MoE"):
        place(weight, scale, 96)
    assert len(calls) == 1


@pytest.mark.parametrize("shared", [2, 0])
def test_packed_segment_table_fits_the_small_stream_tile(monkeypatch, shared):
    """4 CTAs a CU run STREAM on the packed (3-column) table, not on 4 columns."""
    config = _k3(8, shared=shared)
    variants = mk.compact_variants(config)
    assert [v[3] for v in variants] == [4, 2]
    assert all(mk.stream_reason(config, *v[2:]) is None for v in variants)
    monkeypatch.setattr(mk, "STREAM_SEG_PACK", {None: 0})
    small = mk.compact_variants(config)[0]
    assert small[3] == 4 and mk.stream_reason(config, *small[2:]) is not None


def test_packed_table_needs_three_whole_copy_rounds():
    """The producers copy the table 16 bytes a thread over 4 waves: three
    columns of 128 or 256 positions do not split evenly, so those keep four."""
    small, large = _k3(4, routed=56), _k3(4, routed=448)
    assert (mk.stream_npos(small), mk.stream_seg_cols(small)) == (128, 4)
    assert (mk.stream_npos(large), mk.stream_seg_cols(large)) == (512, 3)


def _kernel(fits, tile=None):
    """A MegaKernel with a faked builder and compile: ``fits(tile)`` says
    whether the tile's LDS fits. No arena, device or JIT."""
    k = object.__new__(host.MegaKernel)
    k.layout = "compact"
    k.config = SimpleNamespace(experts_per_rank=226)
    k.tile = tile or {
        "tile_m": 128,
        "num_buffers": 3,
        "tile_k2": 128,
        "num_buffers2": 4,
    }
    k._launches = {}
    k._rung = 0
    k._ladder = None
    k._lined_up = False
    k.enabled = True
    k.res = SimpleNamespace(
        arena=SimpleNamespace(_communicator=SimpleNamespace(barrier=lambda: None))
    )
    k._activation = lambda: (3, float("inf"))
    k.compiled = []

    def build(stage1_act, placed, shared, routed_scale, external_add, next_eps):
        return dict(k.pipeline_tile())  # the "launcher" carries its tile

    k._build = build
    return k


@pytest.fixture
def compile_with(monkeypatch):
    def install(k, fits):
        def preload(launch, *args, **kw):
            k.compiled.append((launch["num_buffers"], launch["num_buffers2"]))
            if not fits(launch):
                raise ValueError("2 CTAs of 163904 B LDS do not fit one CU")

        monkeypatch.setattr(tensor_shim, "_preload_compiled", preload)
        return k

    return install


def test_pipeline_ladder_is_deepest_first_and_never_deeper():
    k = _kernel(
        None, {"tile_m": 16, "num_buffers": 4, "tile_k2": 128, "num_buffers2": 2}
    )
    got = [(t["num_buffers"], t["num_buffers2"]) for t in k._pipeline_ladder()]
    assert got[0] == (4, 2)
    assert set(got) == {(a, 2) for a in (2, 3, 4)}
    assert [a + b for a, b in got] == sorted((a + b for a, b in got), reverse=True)
    assert len(set(got)) == len(got)
    assert all(t["tile_m"] == 16 for t in k._pipeline_ladder())


def test_pipeline_ladder_then_halves_a_deep_gemm2_k_tile():
    """The 16-row slots tile (GEMM2 512 x 256, 2 stages) at EP4 with 896
    experts: its LDS is GEMM2's at the shallowest pipeline, so the ladder
    goes on with 128-deep GEMM2 k-tiles, up to the same bytes in flight."""
    k = _kernel(
        None, {"tile_m": 16, "num_buffers": 4, "tile_k2": 256, "num_buffers2": 2}
    )
    ladder = k._pipeline_ladder()
    deep = [t for t in ladder if t["tile_k2"] == 256]
    half = [t for t in ladder if t["tile_k2"] == 128]
    assert ladder[: len(deep)] == deep and len(deep) == 3
    assert max(t["num_buffers2"] for t in half) == 4
    assert min(t["num_buffers2"] for t in half) == 2
    assert half[-1]["num_buffers"] == 2 and half[-1]["num_buffers2"] == 2


def test_line_up_takes_the_deepest_pipeline_that_fits(compile_with):
    k = _kernel(None)
    compile_with(k, lambda t: t["num_buffers"] + t["num_buffers2"] <= 6)
    with pytest.warns(UserWarning, match="do not fit the CU's LDS"):
        launch = k._line_up(3, ())
    assert k.compiled[0] == (3, 4)  # the configured tile is tried first
    assert k.compiled[-1][0] + k.compiled[-1][1] == 6
    assert (launch["num_buffers"], launch["num_buffers2"]) == k.compiled[-1]
    assert k._lined_up
    # The rung sticks: the next launcher (another placement) starts from it.
    assert k.pipeline_tile()["num_buffers"] == launch["num_buffers"]
    assert k._line_up(3, (), (1, 1, 1, 1))["num_buffers2"] == launch["num_buffers2"]


def test_other_compile_errors_are_not_swallowed(monkeypatch):
    k = _kernel(None)

    def preload(launch, *args, **kw):
        raise ValueError("hidden 100 / inter 3 do not tile")

    monkeypatch.setattr(tensor_shim, "_preload_compiled", preload)
    with pytest.raises(ValueError, match="do not tile"):
        k._line_up(3, ())
    assert k._rung == 0


def test_line_up_raises_when_the_shallowest_pipeline_does_not_fit(compile_with):
    k = _kernel(
        None, {"tile_m": 16, "num_buffers": 3, "tile_k2": 128, "num_buffers2": 2}
    )
    compile_with(k, lambda t: False)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="do not fit"):
        k._line_up(3, ())
    assert k._rung == len(k._pipeline_ladder()) - 1
    assert not k._lined_up


@pytest.mark.parametrize("warm_plain_first", [False, True])
def test_shared_lds_fallback_at_trace_time(monkeypatch, warm_plain_first):
    """Shared LDS fails during preload, including after a plain layer lined up."""
    k = _kernel(None)
    calls, barriers = [], []
    k.res.arena._communicator.barrier = lambda: barriers.append(True)
    k._build = lambda act, placed, shared, scale, external_add, eps: shared
    tuned = (128, 256, 128, 3, 2)
    spec = (1, 3072, 0.0, tuned, False, 24, True, True)

    def preload(shared, *args):
        calls.append(shared)
        if shared and shared[3][0] > 64:
            raise ValueError("2 CTAs of 163904 B LDS do not fit one CU")

    monkeypatch.setattr(tensor_shim, "_preload_compiled", preload)
    if warm_plain_first:
        k._line_up(3, ())
    result = k._line_up(3, (), shared=spec)
    assert [s[3] for s in calls if s] == [tuned, *host.SH_FALLBACK_TILES]
    # The fallback resets placement/CTA tuning, not the weight scale layout.
    assert result == (
        *spec[:3],
        host.SH_FALLBACK_TILES[-1],
        False,
        host.SH_CTAS,
        False,
        True,
    )
    assert k._rung == 0 and barriers == [True]
    calls.clear()
    assert k._line_up(3, (), shared=spec) is result
    assert calls == [] and barriers == [True]


def test_shared_compile_error_not_cached_or_retried(monkeypatch):
    k = _kernel(None)
    spec = (1, 3072, 0.0, (128, 256, 128, 3, 2), False, 128, False)

    def fail(*args):
        k.compiled.append(True)
        raise ValueError("unrelated compiler diagnostic")

    monkeypatch.setattr(tensor_shim, "_preload_compiled", fail)
    with pytest.raises(ValueError, match="unrelated"):
        k._line_up(3, (), shared=spec)
    assert k.compiled == [True] and not k._launches and not k._lined_up


@pytest.mark.parametrize(
    "beta,linear,expected",
    [(None, None, (4, 25)), (3, None, (3, 25)), (None, 9, (4, 9)), (2, 5, (2, 5))],
)
def test_situ_defaults_match_grouped(beta, linear, expected):
    mega = object.__new__(mega_moe.MegaMoEGfx1250)
    mega.recipe = _k3(8).recipe
    mega.situ_beta, mega.situ_linear_beta = beta, linear
    assert mega._situ_floats() == expected


def test_staged_warmup_does_not_read_device_betas():
    warmed = []
    ep = object.__new__(transport._EpDispatcher)
    ep._dispatch = SimpleNamespace(warmup=lambda *args: warmed.append(args))
    ep.slots = ep.compact = None
    mega = object.__new__(mega_moe.MegaMoEGfx1250)
    mega.recipe, mega._ep = _k3(8).recipe, ep
    # Meta tensors fail on the same scalar read that synchronizes a GPU.
    mega.situ_beta = mega.situ_linear_beta = torch.empty((), device="meta")
    mega.warmup_compact_plan(1536)
    assert warmed == [(1536, None)]


def test_warmup_compiles_actual_placement_and_shared_variant(monkeypatch):
    k = _kernel(None)
    k.config = _k3(8, shared=0)
    k.ctl = torch.empty(16, dtype=torch.uint8)
    k.scratch = SimpleNamespace(ptr=lambda name: k.ctl.data_ptr())
    k.rows = 128
    k.res.arena.handle = 4096
    k._build = lambda act, placed, shared, scale, add, eps: (
        (placed, shared, scale, add) if eps is None else (placed, shared, eps)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: 0)
    monkeypatch.setattr(
        tensor_shim, "_preload_compiled", lambda f, *a: k.compiled.append(f)
    )
    weights = tuple(torch.empty(16, dtype=torch.uint8) for _ in range(4))
    placed = (2, 1, 1, 1)

    def placement(w1, s1, w2, s2):
        assert [v.data_ptr() for v in (w1, w2, s1, s2)] == [
            v.data_ptr() for v in weights
        ]
        return (None, None), placed

    k._placement = placement
    se = SimpleNamespace(
        x=torch.empty(192, 3584, device="meta"),
        a2=torch.empty(192, 3072, device="meta"),
        output=torch.empty(1, 192, 3584, device="meta"),
    )
    ep = object.__new__(transport._EpDispatcher)
    ep._dispatch = SimpleNamespace(warmup=lambda *args: None)
    ep.megakernel_for = lambda bound: k
    mega = object.__new__(mega_moe.MegaMoEGfx1250)
    mega.recipe, mega._ep = k.config.recipe, ep
    mega.situ_beta = mega.situ_linear_beta = None
    mega.warmup_compact_plan(1536)
    for _ in range(2):
        mega.warmup_compact_plan(1536, weights=weights)
        mega.warmup_compact_plan(1536, weights=weights, shared_add=True)
        mega.warmup_compact_plan(1536, weights=weights, shared_experts=se)
        mega.warmup_compact_plan(
            1536, weights=weights, shared_experts=se, routed_scale=2.0
        )
    spec = k._shared_spec(se, 192)
    assert k.compiled == [
        ((0, 1, 0, 1), (), 1.0, False),
        (placed, (), 1.0, False),
        (placed, (), 1.0, True),
        (placed, spec, 1.0, False),
        (placed, spec, 2.0, False),
    ]
    # Internal shared experts keep the separate norm; hidden 3584 does too.
    mega.warmup_compact_plan(1536, weights=weights, next_norm_eps=1e-6)
    assert len(k.compiled) == 5
    monkeypatch.setattr(k, "fuses_norm", lambda se=None: se is None)
    for _ in range(2):
        mega.warmup_compact_plan(1536, weights=weights, next_norm_eps=1e-6)
    assert k.compiled[5:] == [(placed, (), 1e-6)]
    with pytest.raises(ValueError, match="mutually exclusive"):
        mega.warmup_compact_plan(1536, shared_experts=se, shared_add=True)
    assert mega._situ_cached == (4, 25)


def test_portable_situv2_compiles_for_gfx950(monkeypatch):
    """Exercise LLVM instruction selection for MegaMoEInternode without a GPU."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    from aiter.ops.flydsl.kernels.buffer_ops import (
        buffer_store,
        create_buffer_resource_from_addr,
    )
    from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
        batched_situv2,
        situv2_consts,
    )

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")

    @flyc.kernel
    def probe(out: fx.Int64, gate: fx.Float32, up: fx.Float32):
        # Runtime operands and an observable store keep LLVM from folding
        # away the activation before checking target features.
        consts = situv2_consts(fx.Float32(4.0), fx.Float32(25.0))
        values = batched_situv2(
            [(gate, up)], consts=consts, range_constexpr=range_constexpr
        )
        buffer_store(values[0], create_buffer_resource_from_addr(out), fx.Int32(0))

    @flyc.jit
    def run(out: fx.Int64, gate: fx.Float32, up: fx.Float32):
        probe(out, gate, up).launch(grid=(1, 1, 1), block=(1, 1, 1))

    assert flyc.get_backend().target.arch == "gfx950"
    assert flyc.compile(run, 0, 1.0, 2.0, compile_only=True) is not None


def test_portable_situv2_does_not_require_native_tanh(monkeypatch):
    """The shared helper must work with gfx950's exp2/rcp-only instruction set."""
    from aiter.ops.flydsl.kernels import gemm_common_gfx1250 as common

    ops = SimpleNamespace(
        sched_barrier=lambda _: None,
        exp2=lambda _, x: 2.0**x,
        rcp=lambda _, x: 1.0 / x,
    )
    monkeypatch.setattr(common, "rocdl", ops)
    monkeypatch.setattr(common, "T", SimpleNamespace(f32=float))
    monkeypatch.setattr(common, "fx", SimpleNamespace(Float32=float))
    monkeypatch.setattr(common, "as_ir_value", lambda x: x)
    consts = common.situv2_consts(4.0, 25.0)
    pairs = [(-5.0, 3.0), (0.0, 1.0), (3.0, -2.0)]
    expected = [
        4 * math.tanh(g / 4) / (1 + math.exp(-g)) * 25 * math.tanh(u / 25)
        for g, u in pairs
    ]
    assert common.batched_situv2(
        pairs, consts=consts, range_constexpr=range
    ) == pytest.approx(expected)
    ops.tanh = lambda _, x: math.tanh(x)
    assert common.batched_situv2_gfx1250(
        pairs, consts=consts, range_constexpr=range
    ) == pytest.approx(expected)
