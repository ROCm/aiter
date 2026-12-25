# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The megakernel's Kimi-K3 rules and its LDS fallback -- no GPU needed.

Kimi-K3 (3584 x 3072 latent MoE, 896 routed experts, top-16 and 2 shared
replicas a rank, SiTUv2) keys SLOTS_ROWS_MAX and COMPACT_SMALL_ROWS_MAX by
experts per rank: 114 at EP8 (112 routed + 2 shared replicas), 112 at EP8
routed only, 226 at EP4, 58 at EP16. The rules are measured at EP8 only;
these tests pin that the key is the one a real instance has, and that no
other EP size takes it.
"""

import math
import types

import pytest
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")
install_mori_stand_in()

from aiter import ActivationType, QuantType
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as MM
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import host
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel.protocol import epr_pad

K3_ROUTED, K3_SHARED, K3_TOPK = 896, 2, 16
K3_SHAPE = (3584, 3072)


@pytest.fixture(autouse=True)
def _megakernel_on(monkeypatch):
    """The megakernel is off by default and read per call; this module's tests
    turn it on without leaking it into the arena tests of other modules."""
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")


def _k3(world, max_tpr=1024, routed=K3_ROUTED, shared=K3_SHARED):
    recipe = MM.MegaMoERecipe.from_legacy(
        stage1_fused=True,
        stage2_fused=True,
        dispatch_wire="fp4",
        combine_quant="none",
        activation=ActivationType.Situv2,
        gate_mode=MM.GateMode.INTERLEAVE.value,
        quant_type=QuantType.per_1x32,
        swiglu_limit=0.0,
    )
    geometry = MM.MegaMoEGeometry(
        rank=0,
        world_size=world,
        model_dim=K3_SHAPE[0],
        inter_dim=K3_SHAPE[1],
        experts=routed + shared * world,
        topk=K3_TOPK + shared,
        max_tokens_per_rank=max_tpr,
    )
    return MM.MegaMoEConfig(recipe=recipe, geometry=geometry)


def _rows(config, tokens_per_rank):
    """Rows an expert at tokens_per_rank, the way config counts them."""
    return tokens_per_rank * config.world_size * config.topk / config.geometry.experts


@pytest.mark.parametrize(
    "world, epr, padded", [(4, 226, 256), (8, 114, 128), (16, 58, 64)]
)
def test_k3_experts_per_rank(world, epr, padded):
    """896 routed experts and 2 shared replicas a rank: the key's third field."""
    config = _k3(world)
    assert config.experts_per_rank == epr
    assert epr_pad(epr) == padded


def test_k3_checkpoint_896_experts_key():
    """The rules are written for the real checkpoint (896 routed experts); a
    448-expert K3 at EP4 simulates EP8 (112 + 2 a rank) and takes the same key."""
    real_ep8 = _k3(8)
    sim_ep8 = _k3(4, routed=K3_ROUTED // 2)
    assert real_ep8.experts_per_rank == sim_ep8.experts_per_rank == 114
    assert (*K3_SHAPE, 114) in mk.SLOTS_ROWS_MAX
    assert (*K3_SHAPE, 114) in mk.COMPACT_SMALL_ROWS_MAX


@pytest.mark.parametrize("world", [4, 8, 16])
def test_k3_slots_tokens_follow_the_key(world):
    config = _k3(world)
    got = mk.slots_tokens(config)
    if (*K3_SHAPE, config.experts_per_rank) in mk.SLOTS_ROWS_MAX:
        rows = mk.SLOTS_ROWS_MAX[(*K3_SHAPE, config.experts_per_rank)]
        assert got == rows * config.geometry.experts // (world * config.topk)
        # The cap is at most the rows the rule allows, and the next token passes it.
        assert _rows(config, got) <= rows < _rows(config, got + 1)
    else:
        # No rule: the receive cap over the world size, at most the instance's.
        assert got == min(mk.SLOTS_RECV // world, config.geometry.max_tokens_per_rank)


@pytest.mark.parametrize(
    "shared, epr, slots, small",
    [(2, 114, 171, 405), (0, 112, 182, 392)],
)
def test_k3_ep8_slots_and_compact_boundaries(shared, epr, slots, small):
    """EP8, with 2 shared replicas a rank or routed only: slots up to its
    SLOTS_ROWS_MAX rows, the small compact tile up to its
    COMPACT_SMALL_ROWS_MAX rows, the large tile above."""
    config = _k3(8, shared=shared)
    assert config.experts_per_rank == epr
    assert mk.slots_tokens(config) == slots
    variants = mk.compact_variants(config)
    assert [v[2]["tile_m"] for v in variants] == [64, 128]
    assert variants[0][0] == mk.slots_recv_cap(config) == 8 * slots
    assert variants[0][1] == variants[1][0] == 8 * small


@pytest.mark.parametrize("shared", [2, 0])
def test_k3_ep8_small_tile_streams_on_four_ctas_packed(shared):
    """At 896 experts (912 or 896 positions, padded to 1024) the small tile's
    STREAM producer fits 4 CTAs a CU with the packed (3-column) segment
    table; with four columns it does not."""
    config = _k3(8, shared=shared)
    assert mk.stream_npos(config) == 1024
    assert mk.stream_seg_cols(config) == 3
    assert mk.stream_table_lds(config) == (3 * 1024 + 32) * 4
    real = mk.compact_variants(config)
    assert [v[3] for v in real] == [4, 2]
    for _, _, tile, ctas in real:
        assert mk.stream_reason(config, tile, ctas) is None
    saved = dict(mk.STREAM_SEG_PACK)
    try:
        mk.STREAM_SEG_PACK.clear()
        mk.STREAM_SEG_PACK[None] = 0
        assert mk.stream_seg_cols(config) == 4
        small = mk.compact_variants(config)[0]
        assert small[3] == 4 and mk.stream_reason(config, *small[2:]) is not None
    finally:
        mk.STREAM_SEG_PACK.clear()
        mk.STREAM_SEG_PACK.update(saved)


def test_packed_table_needs_three_whole_copy_rounds():
    """The producers copy the table 16 bytes a thread over 4 waves: three
    columns of 128 or 256 positions do not split evenly, so those keep four."""
    small = _k3(4, routed=56)  # 4 x 16 positions -> 128
    assert mk.stream_npos(small) == 128
    assert mk.stream_seg_cols(small) == 4
    sim = _k3(4, routed=K3_ROUTED // 2)  # 456 positions -> 512
    assert mk.stream_seg_cols(sim) == 3


def test_k3_ep4_keeps_the_unkeyed_rules():
    """EP4 (226 experts a rank) has no K3 rule: slots serves its whole receive
    cap and compact starts past it with the large tile."""
    config = _k3(4)
    assert mk.slots_tokens(config) == mk.SLOTS_RECV // 4
    variants = mk.compact_variants(config)
    assert [v[2]["tile_m"] for v in variants] == [128]
    assert variants[0][0] == mk.SLOTS_RECV


def test_k3_has_no_row_thresholds_for_the_slots_tile():
    """The slots tile follows tokens a rank, not 448-expert rows."""
    assert (*K3_SHAPE,) not in mk.SLOTS_TILE_M64_ROWS
    assert (*K3_SHAPE,) not in mk.SLOTS_TILE_M32_ROWS
    assert K3_SHAPE not in mk.COMPACT_LARGE_ONLY


# -- the LDS fallback ----------------------------------------------------------
# The CU's LDS is checked when a launcher is traced (_preload_compiled), so the
# fallback lives in MegaKernel._line_up, over a faked compile.
from aiter.ops.flydsl.kernels import tensor_shim


def _lds_error():
    return ValueError("2 CTAs of 163904 B LDS do not fit one CU")


def _kernel(fits, tile=None):
    """A MegaKernel with a faked builder and compile: ``fits(tile)`` says
    whether the tile's LDS fits. No arena, device or JIT."""
    k = object.__new__(host.MegaKernel)
    k.layout = "compact"
    k.config = types.SimpleNamespace(experts_per_rank=226)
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
    k.res = types.SimpleNamespace(
        arena=types.SimpleNamespace(
            _communicator=types.SimpleNamespace(barrier=lambda: None)
        )
    )
    k._activation = lambda: (3, float("inf"))
    k.compiled = []

    def build(stage1_act, placed, shared, routed_scale, external_add):
        return dict(k.pipeline_tile())  # the "launcher" carries its tile

    k._build = build
    return k


@pytest.fixture
def compile_with(monkeypatch):
    def install(k, fits):
        def preload(launch, *args, **kw):
            k.compiled.append((launch["num_buffers"], launch["num_buffers2"]))
            if not fits(launch):
                raise _lds_error()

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


def test_line_up_without_pressure_warns_nothing(compile_with, recwarn):
    k = _kernel(None)
    compile_with(k, lambda t: True)
    launch = k._line_up(3, ())
    assert k.compiled == [(3, 4)]
    assert (launch["num_buffers"], launch["num_buffers2"]) == (3, 4)
    assert not recwarn.list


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
    k._build = lambda act, placed, shared, scale, external_add: shared
    tuned = (128, 256, 128, 3, 2)
    spec = (1, 3072, 0.0, tuned, False, 24, True, True)

    def preload(shared, *args):
        calls.append(shared)
        if shared and shared[3][0] > 64:
            raise _lds_error()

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
    mega = object.__new__(MM.MegaMoEGfx1250)
    mega.recipe = _k3(8).recipe
    mega.situ_beta, mega.situ_linear_beta = beta, linear
    assert mega._situ_floats() == expected


def test_staged_warmup_does_not_read_device_betas():
    import torch

    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import transport

    warmed = []
    ep = object.__new__(transport._EpDispatcher)
    ep._dispatch = types.SimpleNamespace(warmup=lambda *args: warmed.append(args))
    ep.slots = ep.compact = None
    mega = object.__new__(MM.MegaMoEGfx1250)
    mega.recipe, mega._ep = _k3(8).recipe, ep
    # Meta tensors fail on the same scalar read that synchronizes a GPU.
    mega.situ_beta = mega.situ_linear_beta = torch.empty((), device="meta")
    mega.warmup_compact_plan(1536)
    assert warmed == [(1536, None)]


def test_warmup_compiles_actual_placement_and_shared_variant(monkeypatch):
    import torch

    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import transport

    k = _kernel(None)
    k.config = _k3(8, shared=0)
    k.ctl = k.a2 = k.a2_scale = k.route = torch.empty(16, dtype=torch.uint8)
    k.rows = 128
    k.res.arena.handle = 4096
    k._build = lambda act, placed, shared, scale, add: (placed, shared, scale, add)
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
    se = types.SimpleNamespace(
        x=torch.empty(192, 3584, device="meta"),
        a2=torch.empty(192, 3072, device="meta"),
        output=torch.empty(1, 192, 3584, device="meta"),
    )
    ep = object.__new__(transport._EpDispatcher)
    ep._dispatch = types.SimpleNamespace(warmup=lambda *args: None)
    ep.megakernel_for = lambda bound: k
    mega = object.__new__(MM.MegaMoEGfx1250)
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

    ops = types.SimpleNamespace(
        sched_barrier=lambda _: None,
        exp2=lambda _, x: 2.0**x,
        rcp=lambda _, x: 1.0 / x,
    )
    monkeypatch.setattr(common, "rocdl", ops)
    monkeypatch.setattr(common, "T", types.SimpleNamespace(f32=float))
    monkeypatch.setattr(common, "fx", types.SimpleNamespace(Float32=float))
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
