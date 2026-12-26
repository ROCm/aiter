# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEGfx1250's recipe, its checks, and the arena it sizes -- no GPU needed.

The multi-GPU behaviour lives in op_tests/multigpu_tests/test_mega_moe_gfx1250.py;
this covers what is pure: the recipe and how the legacy flags map to it, what is
rejected and with which words, the arena layout over a grid of geometries
against a mori faked from what its plans describe(), required_vmm_bytes, and
the recv-token bound both dispatches check.
"""

import dataclasses
import itertools
import sys
import types

import numpy as np
import pytest
import torch
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")
install_mori_stand_in()

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils import chip_info
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import (
    arena,
    mori_caps,
    recipe,
    s1f_ctl,
    transport,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as MM
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.compact_plan import (
    compact_done_nbytes,
    compact_hist_stride,
    compact_row_capacity,
)

D, C = MM.DispatchKind, MM.CombineKind
COMPACT_TILE = 64


# -- a mori, faked: what its plans describe(), by the EpRegion* rules ----------
def _align(n, a):
    return (n + a - 1) // a * a


def _push_land_rows(ws, mtpr, topk):
    return mtpr * min(ws, topk)


def _push_wire(hidden):
    return _align(hidden // 2 + hidden // 32, 128)


class _DescribedPlan:
    dispatch = True

    @classmethod
    def describe(cls, *, arch=None, **kw):
        assert arch == "gfx1250"
        ws, mr, topk = kw["world_size"], kw["max_recv"], kw["num_expert_per_token"]
        info = {
            "region.tokOff": 4,
            "region.recvNum": 8 * ws,
            "region.recvToSrc": mr * 4,
            "region.outIdx": mr * topk * 4,
            "region.outWts": mr * topk * 4,
            "region.xdb": 8 * ws,
        }
        if cls.dispatch:
            stride = _align(kw["scale_bytes"], 128)
            elem = 2 if kw["dtype"] == torch.bfloat16 else 1
            info["region.dispOut"] = mr * kw["hidden_dim"] * elem
            info["region.outScales"] = mr * stride
            info["stagingBytes"] = 4096
            info["scaleStride"] = stride
            return info
        out = mr * kw["hidden_dim"] * 2
        if kw["combine_fp4"]:
            rows = _push_land_rows(ws, kw["max_tok_per_rank"], topk)
            out += rows * _push_wire(kw["hidden_dim"])
            # No overlapped-reduce flags on a wide EP.
            if 4 <= ws <= 32:
                out += rows * 8
        info["region.outTok"] = out
        return info


class _DescribedCombine(_DescribedPlan):
    dispatch = False


def _arena_regions(*infos, region_names=None):
    need = {}
    for info in infos:
        for k, v in info.items():
            if k.startswith("region."):
                need[k[7:]] = max(need.get(k[7:], 0), v)
    return [(region_names.get(k, k), n) for k, n in need.items() if n]


def _lookup(ws, hidden, topk, dtype, experts_per_rank, quant_type="none"):
    return {
        "schedule": [(32, 64, 4, 64, 8), (None, 128, 8, 128, 16)],
        "dispatch_block_num": 64,
        "warp_num_per_block": 8,
        "combine_block_num": 64,
        "combine_warp_num_per_block": 8,
    }


def _install_mori(monkeypatch, describe=True):
    """Fake mori's EP modules, so _mori_capabilities() probes them."""
    plans = types.SimpleNamespace(
        EpDispatchPlan=_DescribedPlan if describe else type("Plan", (), {}),
        EpCombinePlan=_DescribedCombine if describe else type("Plan", (), {}),
    )
    if describe:
        plans.arena_regions = _arena_regions
    backend = types.SimpleNamespace(
        _XDB_FLAG_SLOTS=256,
        TokOffExt=types.SimpleNamespace(wanted=lambda world: False),
    )
    package = types.ModuleType("mori.ops.dispatch_combine_v2")
    package.ep_plans, package.hip_backend = plans, backend
    modules = {
        "mori": types.ModuleType("mori"),
        "mori.ops": types.ModuleType("mori.ops"),
        "mori.ops.dispatch_combine_v2": package,
        "mori.ops.dispatch_combine_v2.ep_plans": plans,
        "mori.ops.dispatch_combine_v2.hip_backend": backend,
        "mori.ops.dispatch_combine_v2.hip_tuning_configs": types.SimpleNamespace(
            lookup=_lookup
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    mori_caps._mori_capabilities.cache_clear()


@pytest.fixture
def mori(monkeypatch):
    _install_mori(monkeypatch)
    monkeypatch.setenv("AITER_TDM_TILE_M", str(COMPACT_TILE))
    monkeypatch.delenv("AITER_TDM_TILE_M2", raising=False)
    yield mori_caps._mori_capabilities()
    mori_caps._mori_capabilities.cache_clear()


# -- the layout, region by region, in the arena's order --------------------------
def _reference_regions(config, tile_m):
    """Every region the pairing lays out, sized by hand."""
    recipe, ws = config.recipe, config.world_size
    max_recv, topk = config.max_recv, config.topk
    compact = recipe.dispatch is D.COMPACT
    if compact:
        rows = compact_row_capacity(
            max_recv=max_recv,
            topk=topk,
            experts_per_rank=config.experts_per_rank,
            tile_m=tile_m,
        )
        wire_row = _align(
            config.dispatch_token_nbytes + config.dispatch_scale_nbytes, 128
        )
    else:
        rows, wire_row = max_recv, config.dispatch_token_nbytes
    regions = [
        ("tok_off", 4),
        ("recv_num", 2 * ws * 4),
        ("recv_to_src_token", max_recv * 4),
        ("out_idx", max_recv * topk * 4),
        ("out_wts", max_recv * topk * 4),
        ("disp_out", rows * wire_row),
        ("cross_device_barrier", ws * 8),
    ]
    if config.is_quant_dispatch_wire and not compact:
        regions.append(
            ("disp_out_scales", rows * _align(config.dispatch_scale_nbytes, 128))
        )
    if compact:
        hist = compact_hist_stride(
            npes=ws,
            experts_per_rank=config.experts_per_rank,
            max_routes=config.max_tokens_per_rank * topk,
        )
        regions += [
            ("ep_rowmap", (rows + 1) * 8),
            ("compact_hist", 2 * hist * 4),
            ("compact_done", compact_done_nbytes()),
        ]
    if recipe.combine is C.FUSED_SCATTER:
        comb_inp = config.max_tokens_per_rank * topk * config.combine_slot_stride_bytes
    else:
        comb_inp = max_recv * config.hidden_dim * 2
        if config.combine_quant_bits:
            land = _push_land_rows(ws, config.max_tokens_per_rank, topk)
            comb_inp += land * _push_wire(config.hidden_dim)
            if 4 <= ws <= 32:
                comb_inp += land * 8
    regions.append(("comb_inp", comb_inp))
    # The stage-1 kernel's per-tile arrival flags, laid down last: one 256 B
    # flag word (a 4 B slot per rank) for every 16-row tile of the compact rows.
    if compact and s1f_ctl.allocates_flags(config) and ws * 4 <= 256:
        regions.append(("tile_flag", -(-rows // 16) * 256))
    return regions


PAIRINGS = [
    # (dispatch, combine, dispatch_wire, combine_wires)
    *[
        (D.MORI, C.FUSED_SCATTER, w, cw)
        for w in ("bf16", "fp8", "fp4")
        for cw in (("bf16",), ("bf16", "fp8"), ("bf16", "fp4"))
    ],
    *[
        (D.MORI, C.MORI, w, cw)
        for w in ("bf16", "fp8", "fp4")
        for cw in (("bf16",), ("bf16", "fp4"))
    ],
    *[
        (D.COMPACT, C.FUSED_SCATTER, w, cw)
        for w in ("fp8", "fp4")
        for cw in (("bf16",), ("bf16", "fp8"), ("bf16", "fp4"))
    ],
]
GEOMETRIES = list(
    itertools.product(
        (2, 4, 8, 64),  # world_size
        (2048, 7168),  # hidden
        (4, 8),  # topk
        (1, 16, 256),  # max_tokens_per_rank
        (8, 32),  # experts_per_rank
    )
)


def _geometry(ws, hidden, topk, mtpr, epr, rank=0):
    return MM.MegaMoEGeometry(
        rank=rank,
        world_size=ws,
        model_dim=hidden,
        inter_dim=1024,
        experts=ws * epr,
        topk=topk,
        max_tokens_per_rank=mtpr,
    )


def _config(dispatch, combine, wire, wires, *geometry, rank=0):
    recipe = MM.MegaMoERecipe(
        dispatch=dispatch, combine=combine, dispatch_wire=wire, combine_wires=wires
    )
    return MM.MegaMoEConfig(recipe=recipe, geometry=_geometry(*geometry, rank=rank))


def _cases():
    for pairing, geometry in itertools.product(PAIRINGS, GEOMETRIES):
        try:
            yield pairing, geometry, _config(*pairing, *geometry)
        except ValueError:
            continue  # a shape this pairing refuses, e.g. mori's fp4 at hidden 2048


def test_layout(mori):
    checked = 0
    for pairing, geometry, config in _cases():
        got = transport._arena_layout(
            config, transport._capabilities_for(config.recipe)
        )
        want = arena._ArenaLayout.of(_reference_regions(config, COMPACT_TILE))
        assert got == want, (pairing, geometry)
        checked += 1
    assert checked > 500


def test_required_vmm_bytes(mori):
    for pairing, geometry, config in _cases():
        ws, hidden, topk, mtpr, epr = geometry
        need = MM.MegaMoEGfx1250.required_vmm_bytes(config.recipe, config.geometry)
        layout = transport._arena_layout(
            config, transport._capabilities_for(config.recipe)
        )
        assert need == arena._cco_alloc_bytes(layout.total_bytes, 2 << 20)
        assert need % (2 << 20) == 0 and need >= layout.total_bytes
        # The keyword form names neither the wires nor the combine.
        bound = MM.MegaMoEGfx1250.required_vmm_bytes(
            world_size=ws,
            hidden_dim=hidden,
            max_tokens_per_rank=mtpr,
            experts=ws * epr,
            topk=topk,
            stage1_fused=config.recipe.dispatch is D.COMPACT,
        )
        assert bound >= need, (pairing, geometry)


@pytest.mark.parametrize("stage1_fused", [False, True])
def test_keyword_bound_refuses_a_shape_no_recipe_runs(mori, stage1_fused):
    # hidden 100: no quantizing wire (100 % 32), and bf16 rows are not 16 B aligned.
    with pytest.raises(ValueError, match="no recipe with stage1_fused="):
        MM.MegaMoEGfx1250.required_vmm_bytes(
            world_size=4,
            hidden_dim=100,
            max_tokens_per_rank=16,
            experts=32,
            topk=8,
            stage1_fused=stage1_fused,
        )


def test_mori_without_describe_is_refused(monkeypatch):
    _install_mori(monkeypatch, describe=False)
    try:
        with pytest.raises(RuntimeError, match=r"ROCm/mori#844"):
            mori_caps._mori_capabilities()
    finally:
        mori_caps._mori_capabilities.cache_clear()


def test_cco_rounding():
    g = 2 << 20
    assert arena._cco_alloc_bytes(1, g) == g
    assert arena._cco_alloc_bytes(g, g) == g
    assert arena._cco_alloc_bytes(g + 1, g) == 2 * g
    big = (2 << 30) + 1
    assert arena._cco_alloc_bytes(big, 1 << 20) == _align(big, 2 << 20)


# -- the recipe ------------------------------------------------------------------
def test_from_legacy():
    R = MM.MegaMoERecipe
    assert R.from_legacy(dispatch_wire="fp4") == R(dispatch_wire="fp4")
    r = R.from_legacy(stage1_fused=True, dispatch_wire="fp8", combine_quant="mxfp4")
    assert (r.dispatch, r.combine, r.combine_wires) == (
        D.COMPACT,
        C.FUSED_SCATTER,
        ("bf16", "fp4"),
    )
    r = R.from_legacy(stage2_fused=False, dispatch_backend="mori", dispatch_wire="bf16")
    assert (r.dispatch, r.combine, r.combine_wires) == (D.MORI, C.MORI, ("bf16",))
    assert r.combine_quant == "none"
    r = R.from_legacy(swiglu_limit=10, hidden_pad=64)
    assert r.compute == MM.ExpertComputeConfig(swiglu_limit=10.0, hidden_pad=64)


def test_from_legacy_reads_env(monkeypatch):
    monkeypatch.setenv("MEGA_DISPATCH_WIRE", "fp8")
    monkeypatch.setenv("MEGA_COMBINE_QUANT", "mxfp8")
    r = MM.MegaMoERecipe.from_legacy()
    assert r.dispatch_wire == "fp8" and r.combine_wires == ("bf16", "fp8")
    # Named arguments win over the environment.
    r = MM.MegaMoERecipe.from_legacy(dispatch_wire="bf16", combine_quant="none")
    assert r.dispatch_wire == "bf16" and r.combine_wires == ("bf16",)


def test_recipe_is_a_cache_key():
    R, X = MM.MegaMoERecipe, MM.ExpertComputeConfig
    a = R(dispatch_wire="fp4", combine_wires=("fp4", "bf16"))
    b = R(
        dispatch="mori",
        combine="fused_scatter",
        dispatch_wire="fp4",
        combine_wires=["bf16", "fp4"],
        compute=X(gate_mode="interleave", swiglu_limit=0),
    )
    assert a == b and hash(a) == hash(b) and a.combine_wires == ("bf16", "fp4")
    assert len({a, b, R(dispatch_wire="fp8")}) == 2
    assert R(compute=X(swiglu_limit=7)) != R()
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.dispatch_wire = "bf16"
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.compute.swiglu_limit = 1.0


REJECTED = [
    (
        {"dispatch": "compact", "combine": "mori", "dispatch_wire": "fp4"},
        (
            "combine=mori does not accept the expert_grouped rows "
            "dispatch=compact delivers; combine=fused_scatter does"
        ),
    ),
    (
        {"dispatch": "compact", "dispatch_wire": "bf16"},
        "dispatch=compact carries an fp8 or fp4 dispatch_wire, got 'bf16'",
    ),
    (
        {"combine": "mori", "combine_wires": ("bf16", "fp8")},
        (
            "combine=mori offers the ('bf16', 'fp4') wires, "
            "got combine_wires=('bf16', 'fp8')"
        ),
    ),
    (
        {"combine_wires": ("fp4",)},
        "combine_wires must be ('bf16',) or bf16 plus one of fp8/fp4",
    ),
    (
        {"dispatch_wire": "int8"},
        "dispatch_wire must be one of ('bf16', 'fp8', 'fp4'), got 'int8'",
    ),
]


@pytest.mark.parametrize("fields,message", REJECTED)
def test_recipe_rejected(fields, message):
    with pytest.raises(ValueError) as error:
        MM.MegaMoERecipe(**fields)
    assert message in str(error.value)


COMPUTE_REJECTED = [
    ({"gate_mode": "separated"}, "requires gate_mode=INTERLEAVE"),
    ({"quant_type": QuantType.per_Token}, "requires quant_type=per_1x32"),
    ({"activation": ActivationType.Gelu}, "does not support activation="),
    ({"hidden_pad": -1}, "padding must be non-negative"),
    ({"swiglu_limit": -1.0}, "swiglu_limit must be non-negative"),
]


@pytest.mark.parametrize("fields,message", COMPUTE_REJECTED)
def test_compute_rejected(fields, message):
    with pytest.raises(ValueError, match=message):
        MM.ExpertComputeConfig(**fields)


LEGACY_REJECTED = [
    (
        {"stage1_fused": False, "dispatch_backend": "flydsl"},
        (
            "dispatch_backend='flydsl' does not match stage1_fused=False: the flydsl "
            "dispatch runs only as the compact plan (stage1_fused=True), and "
            "stage1_fused=False dispatches through mori"
        ),
    ),
    (
        {"dispatch_backend": "tdm"},
        "dispatch_backend must be 'flydsl' or 'mori', got 'tdm'",
    ),
    (
        {"combine_quant": "fp4"},
        "combine_quant must be one of ('none', 'mxfp8', 'mxfp4'), got 'fp4'",
    ),
    # The flags become a recipe, which is checked as any recipe is.
    (
        {"stage1_fused": True, "stage2_fused": False, "dispatch_wire": "fp4"},
        "combine=mori does not accept the expert_grouped rows",
    ),
]


@pytest.mark.parametrize("flags,message", LEGACY_REJECTED)
def test_legacy_rejected(flags, message):
    with pytest.raises(ValueError) as error:
        MM.MegaMoERecipe.from_legacy(**flags)
    assert message in str(error.value)


def test_rejected_by_geometry(mori):
    with pytest.raises(ValueError, match="mori's fp4 combine needs hidden_dim % 1024"):
        _config(D.MORI, C.MORI, "bf16", ("bf16", "fp4"), 4, 1536, 8, 16, 8)
    with pytest.raises(ValueError, match="the combine reduce tiles hidden in"):
        _config(D.MORI, C.FUSED_SCATTER, "bf16", ("bf16",), 4, 7200, 8, 16, 8)
    with pytest.raises(ValueError, match=r"rank=4 must be in \[0, 4\)"):
        _config(D.MORI, C.FUSED_SCATTER, "bf16", ("bf16",), 4, 7168, 8, 16, 8, rank=4)
    with pytest.raises(ValueError, match="must be divisible by world_size"):
        MM.MegaMoEGeometry(
            rank=0,
            world_size=3,
            model_dim=7168,
            inter_dim=1024,
            experts=8,
            topk=2,
            max_tokens_per_rank=4,
        )


# -- the recv-token bound: both dispatches refuse what the arena cannot hold -----
@pytest.mark.parametrize(
    "dispatch,wire", [(D.MORI, "bf16"), (D.MORI, "fp4"), (D.COMPACT, "fp4")]
)
def test_recv_token_bound_out_of_range(mori, dispatch, wire):
    config = _config(dispatch, C.FUSED_SCATTER, wire, ("bf16",), 4, 7168, 8, 16, 8)
    stage_cls = recipe._stage_classes(config.recipe)[0]
    stage = stage_cls(config, transport._capabilities_for(config.recipe))
    x = torch.zeros(4, 7168, dtype=torch.bfloat16)
    ids = torch.zeros(4, 8, dtype=torch.int32)
    wts = torch.zeros(4, 8, dtype=torch.float32)
    over = config.max_recv + 1
    message = rf"recv_token_bound must be in \(0, {config.max_recv}\], got"
    with pytest.raises(ValueError, match="^" + message):
        stage.dispatch(x, wts, ids, recv_token_bound=over)
    with pytest.raises(ValueError, match="^" + message):
        stage.dispatch(x, wts, ids, recv_token_bound=0)
    with pytest.raises(ValueError, match="^next_" + message):
        stage.dispatch(x, wts, ids, next_topk_ids=ids, next_recv_token_bound=over)
    with pytest.raises(ValueError, match="^" + message):
        stage.prefetch(ids, over)
    with pytest.raises(ValueError, match="^" + message):
        stage.warmup(over)


def test_compact_plan_limits():
    # A wave per peer in one block of at most 32 waves.
    with pytest.raises(ValueError, match="runs a wave per peer"):
        _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 64, 7168, 8, 16, 8)
    # An LDS histogram of at most 1024 (rank, expert) segments.
    with pytest.raises(ValueError, match="at most 1024"):
        _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 32, 7168, 8, 16, 64)


def test_compact_default_bound_is_the_capacity(mori):
    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 4, 7168, 8, 16, 8)
    stage = recipe._stage_classes(config.recipe)[0](config, None)
    # What a rank receives depends on its peers' token counts, not its own.
    assert stage._recv_bound(None) == config.max_recv
    assert stage._recv_bound(5) == 5


def test_compact_refuses_a_plan_started_for_another_alignment(mori):
    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 4, 7168, 8, 16, 8)
    stage = recipe._stage_classes(config.recipe)[0](config, None)
    stage._plan_pending, stage._pending_align = True, COMPACT_TILE // 2
    x = torch.zeros(4, 7168, dtype=torch.bfloat16)
    ids = torch.zeros(4, 8, dtype=torch.int32)
    wts = torch.zeros(4, 8, dtype=torch.float32)
    with pytest.raises(ValueError, match="the compact plan already started"):
        stage.dispatch(x, wts, ids, recv_token_bound=8)


# -- m_tile(): the per-expert row alignment forward() pads to -------------------
def test_compact_m_tile_honors_tile_m_override(mori, monkeypatch):
    """AITER_TDM_TILE_M is read per call, not cached at construction."""
    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 4, 7168, 8, 16, 8)
    stage = recipe._stage_classes(config.recipe)[0](config, None)
    assert stage.align_m_for(8) == COMPACT_TILE
    monkeypatch.setenv("AITER_TDM_TILE_M", str(COMPACT_TILE // 4))
    monkeypatch.setenv("AITER_TDM_TILE_M2", str(COMPACT_TILE // 4))
    assert stage.align_m_for(8) == COMPACT_TILE // 4


def _fake_find_grouped_config(monkeypatch, GM, row):
    """Replace _find_grouped_config with a stub that returns ``row`` (or None)
    and records its calls, so a caller's CSV-row lookup is checked by what it
    asks for, not by whatever a real tuned CSV happens to carry for this shape
    on the test machine -- and without the real function's own lru_cache (keyed
    on arguments only, not on a live get_gfx()) aliasing two scenarios that
    resolve to the same q_dtype_a."""
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return None if row is None else dict(row)

    monkeypatch.setattr(GM, "_find_grouped_config", fake)
    return calls


def _resolve_tdm(monkeypatch, row, **overrides):
    """``(resolve_tdm_tiles(...), the CSV lookups it made)`` for a V4.1-Flash
    EP shape (fp8 activations, fused scatter), the lookup answering ``row``;
    ``overrides`` replace any of those keys."""
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    calls = _fake_find_grouped_config(monkeypatch, GM, row)
    kwargs = {
        "csv_token_count": 37,
        "split_m": None,
        "model_dim": 7168,
        "inter_dim": 1024,
        "experts": 8,
        "topk": -1,
        "activation": ActivationType.Silu,
        "dtype": dtypes.bf16,
        "q_dtype_a": dtypes.fp8,
        "q_dtype_w": dtypes.fp4x2,
        "quant_type": QuantType.per_1x32,
        "ep_fused": True,
    }
    kwargs.update(overrides)
    return GM.resolve_tdm_tiles(**kwargs), calls


# -- resolve_tdm_tiles(): the GEMM's own CSV-row + env-override derivation ------
def test_resolve_tdm_tiles_csv_miss_configures_no_tile(monkeypatch):
    """A CSV miss with no env override sets no tile: _grouped_a8w4_tdm_moe's own
    defaults then apply, and may still be narrowed."""
    (cfg_row, tdm_kw), _ = _resolve_tdm(monkeypatch, None)
    assert cfg_row is None
    assert tdm_kw == {"tiles_configured": False}


def test_resolve_tdm_tiles_sparse_row_precedence(monkeypatch):
    """Every knob a sparse row leaves blank falls back the documented way:
    the *2 stage to the (CSV-or-default) stage-1 value, tile_n/tile_k/m_warp/
    num_buffers to their own hard defaults."""
    (_, tdm_kw), _ = _resolve_tdm(monkeypatch, {"tile_m": "40"})
    assert tdm_kw["tile_m"] == 40
    assert tdm_kw["tile_n"] == 4 * 64  # int(n_warp=4) * 64
    assert tdm_kw["tile_k"] == 128
    assert tdm_kw["m_warp"] == 1
    assert tdm_kw["n_warp"] == 4
    assert tdm_kw["num_buffers"] == 2
    assert tdm_kw["tile_m2"] == 40  # follows tile_m
    assert tdm_kw["tile_n2"] == 256  # follows tile_n
    assert tdm_kw["tile_k2"] == 128  # follows tile_k
    assert tdm_kw["m_warp2"] == 1  # follows m_warp
    assert tdm_kw["n_warp2"] == 4  # follows n_warp
    assert tdm_kw["num_buffers2"] == 2  # follows num_buffers
    assert (tdm_kw["cluster_m"], tdm_kw["cluster_n"], tdm_kw["cluster_m2"]) == (
        -1,
        -1,
        -1,
    )
    assert tdm_kw["cluster_n2"] == -1  # follows cluster_n
    assert tdm_kw["waves_per_tensor_tdm"] == -1
    assert tdm_kw["waves_per_tensor_tdm2"] == -1  # follows waves_per_tensor_tdm
    for key in (
        "next_stage_prefetch",
        "tdm_as_in_prologue",
        "tdm_b_th",
        "lds_soa_load_interleave",
        "defer_output_store_wait2",
        "mma_prio",
        "persistent_contiguous_tasks2",
        "packed_expert_map",
        "reuse_resident_b2",
        "rolled_drain",
        "a_preshuffle",
        "persistent_workers",
        "persistent_workers2",
    ):
        assert tdm_kw[key] == 0, key
    assert tdm_kw["ds_first_n"] == -1
    assert (tdm_kw["k_waves1"], tdm_kw["k_waves2"]) == (1, 1)
    assert tdm_kw["tiles_configured"] is True  # cfg_row is not None


def test_resolve_tdm_tiles_dense_row_and_eligibility(monkeypatch):
    """Every column a dense row sets passes straight through; persistent_workers2
    is omitted (not resolved to 0) when persistent_workers2_eligible is False."""
    row = {
        "tile_m": "16",
        "tile_n": "96",
        "tile_k": "64",
        "m_warp": "2",
        "n_warp": "6",
        "num_buffers": "5",
        "tile_m2": "24",
        "tile_n2": "112",
        "tile_k2": "80",
        "m_warp2": "3",
        "n_warp2": "7",
        "num_buffer_stage2": "9",
        "cluster_m": "2",
        "cluster_n": "3",
        "cluster_m2": "4",
        "cluster_n2": "5",
        "waves_per_tensor_tdm": "11",
        "waves_per_tensor_tdm2": "13",
        "next_stage_prefetch": "1",
        "tdm_as_in_prologue": "1",
        "tdm_b_th": "2",
        "lds_soa_load_interleave": "1",
        "defer_output_store_wait2": "1",
        "ds_first_n1": "3",
        "mma_prio1": "1",
        "persistent_contiguous_tasks2": "1",
        "packed_expert_map": "1",
        "reuse_resident_b2": "1",
        "rolled_drain": "1",
        "split_k1": "2",
        "split_k2": "4",
        "a_preshuffle": "1",
        "persistent_workers": "1",
        "persistent_workers2": "1",
    }
    (_, eligible_kw), _ = _resolve_tdm(
        monkeypatch, row, persistent_workers2_eligible=True
    )
    want = {
        "tile_m": 16,
        "tile_n": 96,
        "tile_k": 64,
        "m_warp": 2,
        "n_warp": 6,
        "num_buffers": 5,
        "tile_m2": 24,
        "tile_n2": 112,
        "tile_k2": 80,
        "m_warp2": 3,
        "n_warp2": 7,
        "num_buffers2": 9,
        "cluster_m": 2,
        "cluster_n": 3,
        "cluster_m2": 4,
        "cluster_n2": 5,
        "waves_per_tensor_tdm": 11,
        "waves_per_tensor_tdm2": 13,
        "next_stage_prefetch": 1,
        "tdm_as_in_prologue": 1,
        "tdm_b_th": 2,
        "lds_soa_load_interleave": 1,
        "defer_output_store_wait2": 1,
        "ds_first_n": 3,
        "mma_prio": 1,
        "persistent_contiguous_tasks2": 1,
        "packed_expert_map": 1,
        "reuse_resident_b2": 1,
        "rolled_drain": 1,
        "k_waves1": 2,
        "k_waves2": 4,
        "a_preshuffle": 1,
        "persistent_workers": 1,
        "persistent_workers2": 1,
        "tiles_configured": True,
    }
    assert eligible_kw == want

    (_, ineligible_kw), _ = _resolve_tdm(
        monkeypatch, row, persistent_workers2_eligible=False
    )
    assert "persistent_workers2" not in ineligible_kw
    assert {**ineligible_kw, "persistent_workers2": 1} == want


@pytest.mark.parametrize(
    "env, a4w4, want",
    [
        # Stage-1 overrides win over the CSV row; stage 2 follows them unless
        # its own override is set.
        (
            {
                "AITER_TDM_TILE_M": "32",
                "AITER_TDM_TILE_K2": "256",
                "AITER_TDM_M_WARP": "4",
            },
            False,
            {"tile_m": 32, "tile_m2": 32, "tile_k2": 256, "m_warp": 4, "m_warp2": 4},
        ),
        # Stage-2 overrides alone win over the CSV's stage 2 and leave stage 1.
        (
            {"AITER_TDM_TILE_M2": "48", "AITER_TDM_M_WARP2": "3"},
            False,
            {"tile_m": 16, "tile_m2": 48, "m_warp": 2, "m_warp2": 3, "n_warp": 6},
        ),
        # The A preshuffle override applies on the a4w4 arm only.
        ({"AITER_GROUPED_A4W4_A_PRESHUFFLE": "1"}, True, {"a_preshuffle": 1}),
        ({"AITER_GROUPED_A4W4_A_PRESHUFFLE": "1"}, False, {"a_preshuffle": 0}),
    ],
)
def test_resolve_tdm_tiles_env_overrides(monkeypatch, env, a4w4, want):
    """An AITER_TDM_* override wins over the CSV row, a stage-2 knob without
    its own override follows the (possibly overridden) stage-1 one."""
    row = {
        "tile_m": "16",
        "tile_m2": "32",
        "tile_n": "96",
        "m_warp": "2",
        "m_warp2": "2",
        "n_warp": "6",
        "a_preshuffle": "0",
    }
    for name in ("AITER_TDM_TILE_M", "AITER_TDM_TILE_M2"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    (_, tdm_kw), _ = _resolve_tdm(
        monkeypatch,
        row,
        q_dtype_a=dtypes.fp4x2 if a4w4 else dtypes.fp8,
        is_grouped_a4w4=a4w4,
    )
    assert {key: tdm_kw[key] for key in want} == want
    assert tdm_kw["tiles_configured"] is True


# -- resolve_strict_q_dtype_a(): the one gfx1250-strict a4w4->a8w4 rule --------
def test_resolve_strict_q_dtype_a_is_a_no_op_off_strict_or_fp4x2():
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    assert (
        GM.resolve_strict_q_dtype_a(dtypes.fp4x2, gfx="gfx1250", a1_scale_given=False)
        == dtypes.fp4x2
    )
    assert (
        GM.resolve_strict_q_dtype_a(
            dtypes.fp8, gfx="gfx1250-strict", a1_scale_given=False
        )
        == dtypes.fp8
    )


def test_resolve_strict_q_dtype_a_falls_back_or_raises():
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    assert (
        GM.resolve_strict_q_dtype_a(
            dtypes.fp4x2, gfx="gfx1250-strict", a1_scale_given=False
        )
        == dtypes.fp8
    )
    with pytest.raises(NotImplementedError, match="ROCm/aiter#8527"):
        GM.resolve_strict_q_dtype_a(
            dtypes.fp4x2, gfx="gfx1250-strict", a1_scale_given=True
        )


# -- _compact_gemm_tiles(): a thin caller of resolve_tdm_tiles -----------------
@pytest.mark.parametrize("recv_bound", [None, 5])
@pytest.mark.parametrize("wire", ["fp4", "fp8"])
def test_compact_gemm_tiles_matches_resolve_tdm_tiles(monkeypatch, wire, recv_bound):
    """tile_m/tile_m2/m_warp2 follow resolve_tdm_tiles's CSV row exactly for a
    representative (nonzero) row, with and without a recv bound splitting the
    arena-capacity bucket, and tdm_b_th goes through _select_tdm_b_th. No AITER_TDM_*
    env override here (no mori fixture): that case is its own test below."""
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
        _compact_gemm_tiles,
    )

    monkeypatch.delenv("AITER_TDM_TILE_M", raising=False)
    monkeypatch.delenv("AITER_TDM_TILE_M2", raising=False)
    config = _config(D.COMPACT, C.FUSED_SCATTER, wire, ("bf16",), 4, 7168, 8, 16, 8)
    row = {
        "tile_m": "32",
        "tile_m2": "48",
        "m_warp": "2",
        "m_warp2": "4",
        "tdm_b_th": "3",
        "tdm_as_in_prologue": "1",
    }
    monkeypatch.delenv("AITER_GROUPED_GEMM_AS_PROLOGUE", raising=False)
    calls = _fake_find_grouped_config(monkeypatch, GM, row)
    tile_m, tile_m2, m_warp2, tdm_b_th, as_pro = _compact_gemm_tiles(
        config, recv_bound=recv_bound
    )
    assert (tile_m, tile_m2, m_warp2) == (32, 48, 4)
    assert tdm_b_th == 3
    assert as_pro == 1
    # AITER_GROUPED_GEMM_AS_PROLOGUE overrides the row's A-scale prologue.
    monkeypatch.setenv("AITER_GROUPED_GEMM_AS_PROLOGUE", "0")
    assert _compact_gemm_tiles(config, recv_bound=recv_bound)[4] == 0
    monkeypatch.delenv("AITER_GROUPED_GEMM_AS_PROLOGUE")
    # The compact dispatch always passes its own recv bound (the arena capacity
    # when not given) as both the CSV token count and split_m, EP-agnostic topk,
    # ep_fused=True, and the wire's own q_dtype_a (never the bf16 one).
    want_csv = config.max_recv if recv_bound is None else recv_bound
    assert calls[-1]["token_num"] == GM._get_padded_m(want_csv)
    assert calls[-1]["split_m"] == want_csv
    assert calls[-1]["topk"] == -1
    assert calls[-1]["ep_fused"] is True
    assert calls[-1]["q_dtype_a"] == (dtypes.fp4x2 if wire == "fp4" else dtypes.fp8)


def test_compact_gemm_tiles_tile_m_env_override_skips_s1f_widening(mori, monkeypatch):
    """AITER_TDM_TILE_M (COMPACT_TILE, set by the mori fixture) wins over the
    CSV row and skips the fp4 wire's S1F prefill widening."""
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
        _compact_gemm_tiles,
    )

    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 4, 7168, 8, 16, 8)
    _fake_find_grouped_config(monkeypatch, GM, {"tile_m": "16"})
    tile_m, tile_m2, _, _, _ = _compact_gemm_tiles(config, recv_bound=8)
    assert tile_m == COMPACT_TILE  # the env override, not the CSV row's 16
    assert tile_m2 == COMPACT_TILE


# -- the GEMM calls the shared resolvers with the right arguments --------------
def _stub_grouped_gemm_internals(monkeypatch, GM):
    """Replace resolve_tdm_tiles and _grouped_a8w4_tdm_moe with recorders, so
    grouped_gemm_gfx1250_a8w4 can be driven on CPU tensors without reaching any
    kernel: if a future change stops calling resolve_tdm_tiles for either dispatch
    kind, these asserts (checking what it was called with) fail."""
    resolver_calls = []

    def fake_resolver(**kwargs):
        resolver_calls.append(kwargs)
        return {"tile_m": "32"}, {"tile_m": 32}

    tdm_calls = []

    def fake_tdm_moe(*args, **kwargs):
        tdm_calls.append(kwargs)
        return torch.zeros(
            (args[0].shape[0], kwargs["model_dim"]), dtype=torch.bfloat16
        )

    monkeypatch.setattr(GM, "resolve_tdm_tiles", fake_resolver)
    monkeypatch.setattr(GM, "_grouped_a8w4_tdm_moe", fake_tdm_moe)
    monkeypatch.setattr(GM, "get_gfx", lambda: "gfx1250")
    return resolver_calls, tdm_calls


def _grouped_gemm_call(**overrides):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext

    model_dim, topk, experts = 7168, 8, 8
    tokens = int(overrides.pop("tokens", 4))
    kwargs = {
        "hidden_states": torch.zeros(tokens, model_dim, dtype=torch.bfloat16),
        "w1": torch.zeros(1, dtype=torch.uint8),
        "w2": torch.zeros(1, dtype=torch.uint8),
        "topk_weight": torch.zeros(tokens, topk, dtype=torch.float32),
        "topk_ids": torch.zeros(tokens, topk, dtype=torch.int32),
        "E": experts,
        "model_dim": model_dim,
        "inter_dim": 1024,
        "dtype": dtypes.bf16,
        "activation": ActivationType.Silu,
        "quant_type": QuantType.per_1x32,
        "q_dtype_a": dtypes.fp8,
        "q_dtype_w": torch.uint8,
        "isG1U1": True,
        "doweight_stage1": False,
        "w1_scale": torch.zeros(1),
        "w2_scale": torch.zeros(1),
        "expert_mask": torch.zeros(experts, dtype=torch.int32),
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "bias1": None,
        "bias2": None,
    }
    kwargs.update(overrides)
    return kwargs, Stage2ScatterContext


def test_grouped_gemm_calls_resolver_with_compact_csv_tokens(monkeypatch):
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    resolver_calls, tdm_calls = _stub_grouped_gemm_internals(monkeypatch, GM)
    kwargs, Stage2ScatterContext = _grouped_gemm_call(tokens=4)
    ctx = Stage2ScatterContext(
        arena_handle=1,
        combine_input_offset=0,
        slot_stride_bytes=128,
        max_tokens_per_rank=16,
        world_size=4,
        source_token_map=torch.zeros(1, dtype=torch.int32),
        compact_layout=True,
        compact_recv_bound=37,
    )
    GM.set_flydsl_dispatch_context(ctx)
    try:
        out = GM.grouped_gemm_gfx1250_a8w4(**kwargs, stage2_scatter=ctx)
    finally:
        GM.set_flydsl_dispatch_context(None)
    assert out is not None
    assert len(resolver_calls) == 1 and len(tdm_calls) == 1
    # The compact context's own recv bound splits the CSV bucket, not token_num.
    assert resolver_calls[0]["csv_token_count"] == 37
    assert resolver_calls[0]["split_m"] == 37
    assert resolver_calls[0]["topk"] == -1  # EP-agnostic
    assert resolver_calls[0]["ep_fused"] is True


def test_grouped_gemm_calls_resolver_with_mori_csv_tokens(monkeypatch):
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    resolver_calls, tdm_calls = _stub_grouped_gemm_internals(monkeypatch, GM)
    kwargs, Stage2ScatterContext = _grouped_gemm_call(tokens=5)
    scatter = Stage2ScatterContext(
        arena_handle=1,
        combine_input_offset=0,
        slot_stride_bytes=128,
        max_tokens_per_rank=16,
        world_size=4,
        source_token_map=torch.zeros(1, dtype=torch.int32),
    )
    GM.set_flydsl_dispatch_context(None)  # mori never sets a dispatch_context
    out = GM.grouped_gemm_gfx1250_a8w4(**kwargs, stage2_scatter=scatter)
    assert out is not None
    assert len(resolver_calls) == 1 and len(tdm_calls) == 1
    # No compact context: the CSV bucket follows topk_ids' own row count, and
    # nothing splits it.
    assert resolver_calls[0]["csv_token_count"] == 5  # tokens, from _grouped_gemm_call
    assert resolver_calls[0]["split_m"] is None
    assert resolver_calls[0]["topk"] == -1
    assert resolver_calls[0]["ep_fused"] is True  # stage2_scatter is not None


# -- MegaMoEGfx1250.m_tile() on the compact dispatch --------------------------
def test_compact_m_tile_follows_recv_token_bound(mori, monkeypatch):
    """align_m_for() resolves the tile of the given bound, not the capacity's."""
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    monkeypatch.delenv("AITER_TDM_TILE_M", raising=False)
    real = GM.resolve_tdm_tiles

    def by_bound(**kw):
        _, tdm_kw = real(**kw)
        tdm_kw["tile_m"] = tdm_kw["tile_m2"] = 16 if kw["csv_token_count"] <= 8 else 64
        return None, tdm_kw

    _fake_find_grouped_config(monkeypatch, GM, None)
    monkeypatch.setattr(GM, "resolve_tdm_tiles", by_bound)
    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp8", ("bf16",), 4, 7168, 8, 16, 8)
    assert config.max_recv > 8
    stage = recipe._stage_classes(config.recipe)[0](config, None)
    moe = object.__new__(MM.MegaMoEGfx1250)
    moe._ep = types.SimpleNamespace(_dispatch=stage)
    assert MM.MegaMoEGfx1250.m_tile(moe, 5) == 16
    assert MM.MegaMoEGfx1250.m_tile(moe) == 64


# -- m_tile() parity with the GEMM forward() runs -------------------------------
class _AlignSeen(Exception):
    pass


def _gemm_align(monkeypatch, GM, moe, bound):
    """The row alignment the real `_compute` -> `fused_moe` ->
    `grouped_gemm_gfx1250_a8w4` path picks for a mori batch of ``bound`` rows,
    read at its first use (`_tdm_align_up`), before any kernel launches."""

    def _seen(value, align):
        raise _AlignSeen(align)

    monkeypatch.setattr(GM, "_tdm_align_up", _seen)
    config = moe._config
    epr, hidden, inter = (
        config.experts_per_rank,
        config.hidden_dim,
        config.geometry.inter_dim,
    )
    topk = config.topk
    w1 = torch.zeros(epr, 2 * inter, hidden // 2, dtype=torch.uint8)
    w2 = torch.zeros(epr, hidden, inter // 2, dtype=torch.uint8)
    s1 = torch.zeros(epr, 2 * inter, hidden // 32, dtype=torch.uint8)
    s2 = torch.zeros(epr, hidden, inter // 32, dtype=torch.uint8)
    wire = config.dispatch_wire_spec.quant_dtype
    cols = hidden // 2 if wire == dtypes.fp4x2 else hidden
    x = (
        torch.zeros(bound, cols, dtype=torch.bfloat16)
        if wire is None
        else torch.zeros(bound, cols, dtype=torch.uint8).view(wire)
    )
    scales = (
        None if wire is None else torch.zeros(bound, hidden // 32, dtype=torch.uint8)
    )
    batch = types.SimpleNamespace(
        x=x,
        topk_weights=torch.zeros(bound, topk, dtype=torch.float32),
        topk_ids=torch.zeros(bound, topk, dtype=torch.int32),
        scales=scales,
        num_local_tokens=torch.tensor([bound], dtype=torch.int32),
    )
    fused = moe.recipe.combine == C.FUSED_SCATTER
    target = types.SimpleNamespace(
        output=None,
        scatter=(
            GM.Stage2ScatterContext(
                arena_handle=0,
                combine_input_offset=0,
                slot_stride_bytes=config.combine_slot_stride_bytes,
                max_tokens_per_rank=config.max_tokens_per_rank,
                world_size=config.world_size,
                source_token_map=torch.zeros(bound, topk, dtype=torch.int32),
            )
            if fused
            else None
        ),
        dispatch_context=None,
    )
    with pytest.raises(_AlignSeen) as seen:
        MM.MegaMoEGfx1250._compute(
            moe,
            batch,
            target,
            w1=w1,
            w2=w2,
            w1_scale=s1,
            w2_scale=s2,
            bias1=None,
            bias2=None,
            a1_scale=None,
            a2_scale=None,
        )
    return seen.value.args[0]


@pytest.mark.parametrize("gfx", ["gfx1250", "gfx1250-strict"])
@pytest.mark.parametrize("combine", [C.FUSED_SCATTER, C.MORI])
@pytest.mark.parametrize("wire", ["bf16", "fp8", "fp4"])
@pytest.mark.parametrize(
    "row", [None, {"tile_m": "32"}, {"tile_m": "32", "tile_m2": "64"}]
)
def test_mori_m_tile_matches_the_gemm_forward_runs(
    monkeypatch, gfx, combine, wire, row
):
    """m_tile() on the mori dispatch equals the row alignment the real
    `_compute` -> `fused_moe` -> `grouped_gemm_gfx1250_a8w4` path picks, from
    the same CSV lookup, for both combines (``ep_fused`` is a CSV key), on
    every wire, with and without a tuned row, and on
    gfx1250-strict (the a4w4 -> a8w4 fallback, which the fp4 wire's own
    scales refuse)."""
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    calls = _fake_find_grouped_config(monkeypatch, GM, row)
    monkeypatch.setattr(GM, "get_gfx", lambda: gfx)
    import aiter.fused_moe as FM

    monkeypatch.setattr(FM, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: gfx)
    config = _config(D.MORI, combine, wire, ("bf16",), 4, 7168, 8, 16, 8)
    moe = object.__new__(MM.MegaMoEGfx1250)
    moe._config, moe.recipe = config, config.recipe
    moe._ep = types.SimpleNamespace(_dispatch=object())
    moe.expert_mask = torch.ones(config.experts_per_rank * 4, dtype=torch.int32)
    strict = gfx == "gfx1250-strict"
    if strict and wire == "fp4":
        with pytest.raises(NotImplementedError, match="pre-quantized fp4"):
            MM.MegaMoEGfx1250.m_tile(moe, 5)
        with pytest.raises(NotImplementedError, match="pre-quantized fp4"):
            _gemm_align(monkeypatch, GM, moe, 5)
        return
    # gfx1250 picks fp4 activations for the bf16 wire; strict falls back to fp8.
    want_q = dtypes.fp8 if strict or wire == "fp8" else dtypes.fp4x2
    for bound in (5, config.max_recv):
        del calls[:]
        tile = MM.MegaMoEGfx1250.m_tile(moe, bound)
        assert tile == _gemm_align(monkeypatch, GM, moe, bound), bound
        # The same CSV lookup, key for key, so a row keyed on any of them
        # reaches both.
        assert len(calls) == 2 and calls[0] == calls[1], calls
        assert (calls[0]["q_dtype_a"], calls[0]["dtype"]) == (want_q, dtypes.bf16)
        if row is None:
            assert tile == 64  # the GEMM's own default tile


def test_resolve_grouped_tiles_falls_back_before_the_lookup(monkeypatch):
    """On gfx1250-strict the a4w4 call becomes a8w4 before its CSV lookup, and
    the a4w4-only A preshuffle override no longer applies."""
    import aiter.ops.flydsl.grouped_moe_gfx1250 as GM

    monkeypatch.setenv("AITER_GROUPED_A4W4_A_PRESHUFFLE", "1")
    calls = _fake_find_grouped_config(monkeypatch, GM, {"tile_m": "32"})
    kwargs = {
        "q_dtype_a": dtypes.fp4x2,
        "is_grouped_a4w4": True,
        "a1_scale_given": False,
        "csv_token_count": 37,
        "split_m": None,
        "model_dim": 7168,
        "inter_dim": 1024,
        "experts": 8,
        "topk": -1,
        "activation": ActivationType.Silu,
        "dtype": dtypes.bf16,
        "q_dtype_w": dtypes.fp4x2,
        "quant_type": QuantType.per_1x32,
        "ep_fused": True,
    }
    native = GM.resolve_grouped_tiles(gfx="gfx1250", **kwargs)
    strict = GM.resolve_grouped_tiles(gfx="gfx1250-strict", **kwargs)
    assert (native.q_dtype_a, native.is_grouped_a4w4) == (dtypes.fp4x2, True)
    assert (strict.q_dtype_a, strict.is_grouped_a4w4) == (dtypes.fp8, False)
    assert [c["q_dtype_a"] for c in calls] == [dtypes.fp4x2, dtypes.fp8]
    assert (native.tdm_kw["a_preshuffle"], strict.tdm_kw["a_preshuffle"]) == (1, 0)
    assert native.align_m == strict.align_m == 32


def _slots_cfg(world, experts, topk, hidden=6144, inter=3072, max_tpr=16384):
    geo = types.SimpleNamespace(
        experts=experts, inter_dim=inter, max_tokens_per_rank=max_tpr
    )
    return types.SimpleNamespace(
        world_size=world,
        topk=topk,
        hidden_dim=hidden,
        experts_per_rank=experts // world,
        geometry=geo,
    )


def test_slots_variants_split_the_steps_of_a_shape_with_tile_steps(monkeypatch):
    """MiniMax-M3.1 (SLOTS_TILE_STEPS): an instance sized for large steps runs
    a kernel per tile, each over its own receive bounds, not one tile."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setattr(
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl.iod_placement_reason",
        lambda: None,
    )
    cfg = _slots_cfg(8, 128, 4)
    v = mk.slots_variants(cfg)
    assert [t["tile_m"] for _, _, t in v] == [16, 32, 64]
    # (recv_lo, recv_hi]: 13 and 23 rows an expert at 128 experts, top-4.
    assert [(lo, hi) for lo, hi, _ in v] == [(-1, 416), (416, 736), (736, 2048)]
    # The kernels share the slots, so they are aligned to the largest tile.
    assert mk.slots_cap(cfg) % 64 == 0
    assert mk.slots_ctl_region(0) == "slots_ctl"
    assert mk.slots_ctl_region(2) == "slots_ctl2"
    # Every bound up to the cap is served by exactly one kernel.
    for b in range(2049):
        assert sum(lo < b <= hi for lo, hi, _ in v) == 1


@pytest.mark.parametrize("placed", [None, "placed"])
def test_slots_variants_dsv41_flash_step_tiles(monkeypatch, placed):
    """DSV4.1 Flash at EP4: a real instance (slots cap 512 tokens per rank,
    768 placed) runs each step on its own tile, not the cap's 64-row one."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setattr(
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl.iod_placement_reason",
        lambda: placed,
    )
    cfg = _slots_cfg(4, 384, 6, hidden=5120, inter=2304)
    v = mk.slots_variants(cfg)
    assert [(t["tile_m"], t["tile_n"]) for _, _, t in v] == [
        (16, 256),
        (16, 512),
        (32, 512),
        (64, 512),
    ]
    cap = mk.slots_recv_cap(cfg)
    assert cap == (3072 if placed else 2048)
    assert [(lo, hi) for lo, hi, _ in v] == [
        (-1, 256),
        (256, 512),
        (512, 1024),
        (1024, cap),
    ]
    if placed:
        assert all(mk._reads_placed(t, cfg) for _, _, t in v)
    # A bench-sized instance (max_tpr = the step) keeps its one tile.
    small = _slots_cfg(4, 384, 6, hidden=5120, inter=2304, max_tpr=64)
    assert [t for _, _, t in mk.slots_variants(small)] == [mk.slots_tile(small)]


def test_slots_variants_one_kernel_without_steps_or_in_a_small_instance(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setattr(
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl.iod_placement_reason",
        lambda: None,
    )
    # No steps for the shape (Kimi-K3): the instance's one tile, as before.
    k3 = _slots_cfg(8, 912, 18, hidden=3584)
    v = mk.slots_variants(k3)
    assert len(v) == 1 and v[0][0] == -1 and v[0][1] == mk.slots_recv_cap(k3)
    assert v[0][2] == mk.slots_tile(k3)
    # An instance whose cap is inside the first step has one kernel.
    small = _slots_cfg(8, 128, 4, max_tpr=32)
    v = mk.slots_variants(small)
    assert len(v) == 1 and v[0][2] == mk.slots_tile(small)
    # IOD-placed weights keep the instance's one tile.
    monkeypatch.setattr(
        "aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl.iod_placement_reason",
        lambda: "placed",
    )
    assert len(mk.slots_variants(_slots_cfg(8, 128, 4))) == 1


@pytest.mark.parametrize(
    "activation, limit, want",
    [
        (ActivationType.Silu, 0.0, (0.0, False)),
        (ActivationType.Silu, 7.0, (7.0, False)),
        (ActivationType.Situv2, 0.0, (0.0, False)),
        # SwiGLU-OAI (MiniMax-M3.1): the routed stage 1 clamps at 7.0 when the
        # recipe names no limit, so the fused shared gate/up does too.
        (ActivationType.Swiglu, 0.0, (7.0, True)),
        (ActivationType.Swiglu, 5.0, (5.0, True)),
    ],
)
def test_shared_gate_up_follows_the_routed_activation(activation, limit, want):
    compute = recipe.ExpertComputeConfig(activation=activation, swiglu_limit=limit)
    assert compute.shared_gate_up() == want


def _dsv_ep4_config(max_tpr, **overrides):
    geo = MM.MegaMoEGeometry(
        rank=0,
        world_size=4,
        model_dim=5120,
        inter_dim=2304,
        experts=384,
        topk=6,
        max_tokens_per_rank=max_tpr,
    )
    return MM.MegaMoEConfig(
        recipe=MM.MegaMoERecipe.from_legacy(
            stage1_fused=True,
            stage2_fused=True,
            dispatch_wire="fp4",
            combine_quant="none",
        ),
        geometry=dataclasses.replace(geo, **overrides),
    )


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize(
    "capacity", [32, 96, 97, 128, 192, 256, 257, 8192, 16384, 32768]
)
def test_dsv_ep16_ranges_and_placement(monkeypatch, placed, capacity):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "1" if placed else "0")
    monkeypatch.setattr(
        s1f_ctl, "iod_placement_reason", lambda: "placed" if placed else None
    )
    cfg = _dsv_ep4_config(capacity, world_size=16)
    slots, compact = mk.slots_variants(cfg), mk.compact_variants(cfg)
    assert mk.slots_reason(cfg) is None
    assert slots[-1][1] == min(192 if placed else 128, capacity) * 16
    variants = slots + compact
    assert variants[0][0] == -1
    assert variants[-1][1] == (cfg.max_recv if placed else 16 * min(capacity, 8192))
    assert all(a[1] == b[0] for a, b in itertools.pairwise(variants))
    assert all(lo < hi and "ep4" not in t for lo, hi, t, *_ in variants)
    if placed:
        assert all(mk._reads_placed(v[2], cfg) for v in variants)
        assert all(v[2]["tile_n2"] == 256 for v in slots)
        if capacity > 96:
            assert [(v[1] // 16, v[2]["tile_m"]) for v in slots] == [
                (96, 32),
                (min(capacity, 192), 64),
            ]
    for _, _, tile in slots:
        assert (tile.get("weight_th") == (1, 1)) == (tile["tile_m"] == 32)
    if compact:
        assert mk.compact_reason(cfg) is None
        for i, (lo, hi, tile, ctas) in enumerate(compact):
            if placed or lo >= 256 * 16:
                assert tile["tile_m"] == 128
                assert mk.stream_reason(cfg, tile, ctas) is None
            else:
                assert tile["tile_m"] == 64 and hi == 16 * min(256, capacity)
            assert mk.compact_ctl_region(i) in mk.compact_regions(cfg)


@pytest.mark.parametrize(
    "profile,limit",
    [("", 192), ("1", 384), ("1.25", 384), ("1.251", 192), ("3.6", 192)],
)
def test_ep16_profile_limits(monkeypatch, profile, limit):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "1")
    monkeypatch.setenv("AITER_EP16_RANK_LOAD", profile)
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    for cap in (192, 256, 384, 512):
        cfg = _dsv_ep4_config(cap, world_size=16)
        slots = mk.slots_variants(cfg)
        assert slots[-1][1] == min(limit, cap) * 16 == mk.slots_cap(cfg)
        assert slots[-1][2]["tile_m"] == 64
        assert mk._reads_placed(slots[-1][2], cfg)
        rows, _ = mk.slots_row_regions(cfg)
        assert mk.slots_regions(cfg)[rows] == 24 * mk.slots_cap(cfg) * mk.wire_row(cfg)
        compact = mk.compact_variants(cfg)
        assert rows == ("disp_out" if compact else "slots_rows")
        if cap > limit:
            assert compact[0][:2] == (limit * 16, cap * 16)
        else:
            assert not compact
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: None)
    assert mk.slots_tokens(cfg) == 128


@pytest.mark.parametrize("placed", [True, False])
@pytest.mark.parametrize("capacity", [2048, 2049, 8192, 32768])
def test_ep16_helper_bound_and_scratch(monkeypatch, placed, capacity):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", str(int(placed)))
    monkeypatch.setenv("AITER_EP16_EPLB", "1")
    monkeypatch.setattr(
        s1f_ctl, "iod_placement_reason", lambda: "placed" if placed else None
    )
    cfg = _dsv_ep4_config(capacity, world_size=16)
    variants = mk.compact_variants(cfg)
    regions = mk.compact_regions(cfg)
    assert len(variants) <= mk.COMPACT_MAX_KERNELS
    assert variants[-1][1] == 16 * (capacity if placed else min(capacity, 8192))
    assert all(a[1] == b[0] for a, b in itertools.pairwise(variants))
    for idx, (lo, hi, tile, ctas) in enumerate(variants):
        if hi <= 2048 * 16:
            assert "ep4" not in tile
            continue
        assert lo == 2048 * 16 and tile["tile_m"] == 128
        assert tile["ep4"] == ("iod" if placed else "plain")
        assert mk.stream_reason(cfg, tile, ctas) is None
        caps = mk.compact_caps(cfg, hi, 128)
        flags = mk.stream_flag_rel(npes=16, experts_per_rank=24)
        end = flags + 256 * mk.stream_tile_cap(caps, 128)
        assert (
            regions[mk.compact_ctl_region(idx)]
            == end + mk.ep4_shard(tile["ep4"])["size"]
        )


def test_dsv_ep16_guard_and_ep8_helper(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: None)
    ep8 = _dsv_ep4_config(16384, world_size=8)
    assert mk.compact_variants(ep8)[-1][2]["ep4"] == "plain"
    for cfg in (
        _dsv_ep4_config(16384, world_size=16, experts=400),
        _dsv_ep4_config(16384, world_size=16, topk=8),
        _dsv_ep4_config(32769, world_size=16),
    ):
        assert not mk._dsv_stream(cfg)
        assert mk.compact_variants(cfg)[-1][1] == 16 * mk.COMPACT_MAX_TOKENS - 1
    cfg = _dsv_ep4_config(16384, world_size=16)
    for mode in ("2", "3"):
        monkeypatch.setenv("AITER_MOE_LOC", mode)
        assert not mk._dsv_stream(cfg)
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    monkeypatch.setenv("AITER_MEGAKERNEL", "0")
    assert not mk.slots_regions(cfg) and not mk.compact_regions(cfg)


@pytest.mark.parametrize(
    "tpr", [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
)
def test_dsv_ep4_receive_bounds_and_helper(monkeypatch, tpr):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "1")
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    cfg = _dsv_ep4_config(tpr)
    slots, compact = mk.slots_variants(cfg), mk.compact_variants(cfg)
    assert mk.slots_reason(cfg) is None
    assert mk.slots_recv_cap(cfg) == 4 * min(tpr, 128)
    intervals = [(v[0], v[1]) for v in slots + compact]
    assert intervals[0][0] == -1 and intervals[-1][1] == 4 * tpr
    assert all(a[1] == b[0] for a, b in itertools.pairwise(intervals))
    assert all(lo < hi for lo, hi in intervals)
    assert all(mk._reads_placed(v[2], cfg) for v in slots + compact)
    regions = mk.compact_regions(cfg)
    if tpr <= 128:
        assert not compact and not regions
        return
    assert mk.compact_reason(cfg) is None
    assert [(v[2]["tile_m"], v[3]) for v in compact] == [(128, 2)]
    if tpr >= 1280:
        # ATOM dummy ranks contribute one row each beside the active rank.
        assert compact[0][0] < sum((1, 1, 1, 1280)) <= compact[0][1]
    for index, (_, hi, tile, ctas) in enumerate(compact):
        assert tile["ep4"] and mk.stream_reason(cfg, tile, ctas) is None
        m = tile["tile_m"]
        cap = mk.compact_caps(cfg, hi, m)
        end = mk.stream_flag_rel(npes=4, experts_per_rank=96)
        end += 256 * mk.stream_tile_cap(cap, m)
        assert end % 256 == 0 and cap < 1 << 24
        # A helper never grows the activation capacity. Its payload planes
        # occupy 800+50+360+24 granules, after the generation and phase rows.
        extra = 1024 + 1234 * 16384 if m == 128 else 0
        assert regions[mk.compact_ctl_region(index)] == end + extra
    if tpr == 32768:
        assert cfg.max_recv == 131072
        assert cfg.combine_slot_stride_for(0) * tpr * cfg.topk == 3 << 30


def test_dsv_ep4_keeps_other_recipes_and_modes_on_their_paths(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "1")
    monkeypatch.setattr(s1f_ctl, "iod_placement_reason", lambda: "placed")
    for cfg in (
        _dsv_ep4_config(8192, world_size=2),
        _dsv_ep4_config(8192, experts=388, topk=7),
        _dsv_ep4_config(8192, topk=8),
        _dsv_ep4_config(32769),
    ):
        assert not mk._dsv_ep4(cfg)
        assert not any(t.get("ep4") for _, _, t, _ in mk.compact_variants(cfg))
    cfg = _dsv_ep4_config(8192)
    for mode in ("2", "3"):
        monkeypatch.setenv("AITER_MOE_LOC", mode)
        assert mk.compact_variants(cfg)[-1][1] == 4 * mk.COMPACT_MAX_TOKENS - 1
    monkeypatch.setenv("AITER_MOE_LOC", "1")
    monkeypatch.setenv("AITER_MEGAKERNEL", "0")
    assert not mk.slots_regions(cfg) and not mk.compact_regions(cfg)


@pytest.mark.parametrize("tpr", [8192, 16384, 32768])
def test_dsv_ep4_plain_prefill(monkeypatch, tpr):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.delenv("AITER_MOE_LOC", raising=False)
    cfg = _dsv_ep4_config(tpr)
    assert mk.compact_reason(cfg) is None
    lo, hi, tile, _ = mk.compact_variants(cfg)[-1]
    assert lo == 2048 and hi == 4 * tpr
    assert tile["ep4"] == "plain"
    spec = mk.ep4_shard(tile["ep4"])
    assert spec["lds"] <= 163840 - 576
    assert spec["size"] == 256 + 3 * 5120 * 2304 * 17 // 32
    for i, size in enumerate(spec["sizes"]):
        assert 30 * 4 * 4 * spec["chunks"][i] == size
        assert spec["offsets"][i] == 256 + sum(spec["sizes"][:i])
    # Models sized below the existing staged cutoff keep the original
    # unplaced single-launch kernels and no extra arena allocation.
    assert not mk._dsv_ep4(_dsv_ep4_config(8191))


@pytest.mark.parametrize("nt,kt", [(9, 40), (10, 18)])
def test_dsv_ep4_local_and_helper_phases(monkeypatch, nt, kt):
    """Exercise the real host table builder without materializing the weights."""
    from aiter.ops.flydsl import mega_iod_locality as iod

    # The 64 KiB-aligned start can be two pairs into a quartet. Then
    # different halves of one 512 x 128 tile need distinct mask bits.
    phase = np.random.default_rng(42).integers(2, size=544)
    monkeypatch.setattr(iod, "_probe", lambda t: (phase, 0, np.ones(8), ()))
    monkeypatch.setattr(iod, "_gather", lambda *args: None)
    monkeypatch.setattr(iod, "_scatter", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    storage = torch.empty(256 << 10, dtype=torch.uint8, device="cpu")
    start = ((64 << 10) - storage.data_ptr()) % (128 << 10)
    byte = storage[start : start + 1]
    w = byte.expand(96, nt * 512, kt * 64)
    sc = byte.expand(96, nt * 512, kt * 4)
    monkeypatch.setenv("AITER_MOE_LOC", "1")
    monkeypatch.setenv("AITER_MEGAKERNEL", "0")
    native = iod._place(w, sc, 96, nt * 512, kt * 128, 512, 128, 2).numpy()
    assert native.shape == (96 * nt, 8)
    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    table = iod._place(w, sc, 96, nt * 512, kt * 128, 512, 128, 2).numpy()
    assert table.shape == (2 * 96 * nt, 8)
    assert np.array_equal(table[: 96 * nt], native)
    domain, unit = iod._units(96, nt, 2)
    expert, col = np.divmod(np.arange(96 * nt), nt)
    q0 = (byte.data_ptr() % iod.PAGE) // (2 * iod.GRAN)
    assert q0 % 4 == 2

    def home(q):
        q = q + q0
        return (domain ^ phase[q >> 6] ^ (q >> 2) ^ (q >> 5)) & 1

    local, moved = table[96 * nt :].reshape(2, -1, 4)
    for copy, rows in enumerate((local, moved)):
        # Translate an offset in the copied plane back to a source granule.
        if nt == 9:
            first = 90 * (expert // 2) + np.where(col == 8, 40, 40 * (expert & 1))
            b_start, s_start = first * 16, first
        else:
            b_start, s_start = 360 * expert, 2 * ((90 * expert) // 8)
        b0, s0 = rows[:, 3] & 65535, rows[:, 3] >> 16
        for j in range(2 * kt):
            bit = (rows[:, (j // 2) & 1] >> (j // 4)) & 1
            q = 2 * unit * kt + j
            assert np.array_equal(2 * (b0 + j) + bit + copy * b_start, 2 * q + home(q))
        for j in range(kt):
            bit = (rows[:, 2] >> (j // 2)) & 1
            g = s0 + j
            expected = unit * kt + j
            assert np.array_equal(
                16 * (g // 8) + 8 * bit + g % 8 + copy * s_start * 8,
                16 * (expected // 8) + 8 * home(expected // 8) + expected % 8,
            )


@pytest.fixture
def ep4_math(monkeypatch):
    """Run the kernel's lane arithmetic on vectors of CPU integers."""
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import protocol

    class Lanes(np.ndarray):
        def select(self, yes, no):
            return np.where(self, yes, no).view(Lanes)

    def lanes(value):
        return np.asarray(value, dtype=np.int64).view(Lanes)

    monkeypatch.setattr(protocol, "fx", types.SimpleNamespace(Int32=lanes, Int64=lanes))
    return protocol, lanes


def test_dsv_ep4_mixed_claims(ep4_math):
    p, lanes = ep4_math
    # Real XCC rotation permutes the static prefix, not its membership.
    for rotation in range(8):
        bids = lanes([0, *range(129, 512)])
        prefix = np.where(bids, bids - 128, 0)
        tickets = (prefix & -8) + p._xcc_lane(bids, rotation)
        assert np.array_equal(np.sort(tickets), np.arange(384))

    # Four rotations of the odd W1 column. Every 608-item strip covers
    # exactly 16*18 up-projection and 16*20 down-projection items. Its
    # down tiles refer to the up tiles issued three strips earlier.
    q = lanes(np.arange(8))
    prologue = 3 * 16 * 18
    u1 = prologue + 4 * 16 * 18
    positions = p._xcc_mixed(lanes(np.arange(4 * 76)[:, None]), q, prologue, u1)
    assert np.array_equal(np.sort(positions.ravel()), np.arange(prologue, u1 + 4 * 320))
    for j, strip in enumerate(positions.reshape(4, 76, 8)):
        first = strip < u1
        assert np.all(strip[first] // 288 == j + 3)
        assert np.all((strip[~first] - u1) // 320 == j)
        assert np.array_equal(first.sum(axis=0), np.where(q // 2 == j, 48, 32))


def test_dsv_ep4_striped_close(monkeypatch, ep4_math):
    p, lanes = ep4_math
    lay = p.ctl_layout(
        npes=4, experts_per_rank=96, mt_cap=6240, workers=512, compact=True
    )
    base = lay["gate_r"] + (512 - 32) * p.GATE_STRIDE
    counters = np.zeros(lay["words"], dtype=np.int32)

    def atomic(addr, delta):
        words = addr // 4
        assert np.all(words > lay["gate_r"] + 128 * p.GATE_STRIDE)
        assert np.all(words < lay["seg_cnt"])
        old = counters[words].copy()
        counters[words] += delta
        return old

    monkeypatch.setattr(p.comm_ops, "atomic_add_agent", atomic)
    ids = lanes(np.arange(32))
    total = np.zeros(32, dtype=np.int64)
    for wave in range(16):
        # Even a stripe with every GEMM2 item of the widest admitted
        # instance fits. Empty CTAs still count toward the last arrival.
        units = lanes(np.where((ids == 7) & (wave == 0), 6240 * 20 + 1, 0))
        total += units
        emitted = p._close_stripe(0, base, ids + wave * 32, units)
        assert np.all(emitted == (total if wave == 15 else 0))


@pytest.mark.parametrize("fusion", [True, False])
def test_precompile_plan_over_cutoff_and_short_csv_interval(monkeypatch, fusion):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import warmup
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
        _CompactDispatch,
    )

    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 4, 7168, 8, 4096, 8)
    monkeypatch.setenv("AITER_S1F_MAX_RECV", "3072")
    monkeypatch.setattr(warmup.call_warm_up, "_enabled", lambda: True)
    monkeypatch.setattr(
        warmup.grouped,
        "_load_grouped_config_rows",
        lambda: [{"token": "3501.0"}, {"token": "3502"}],
    )
    d = object.__new__(_CompactDispatch)
    d.config = config
    d._step = saved = object()
    d.fusion = types.SimpleNamespace(
        enabled=fusion,
        max_recv=lambda: 3072,
        step_reasons=lambda st: [],
        plan_mode=lambda align: True,
        launch_keys=set(),
    )

    def step(b):
        return types.SimpleNamespace(
            recv_bound=b,
            align_m=32 if b == 3502 else 64,
            quant_wmma_rep=1,
            g1_tdm_b_th=0,
            g1_tdm_as_in_prologue=0,
        )

    d._step_for = step
    d._plan_waves_for = lambda tok: 16 if tok < 2000 else 32
    hits = set()

    def plan(align, slot, tok, **kw):
        hits.add((align, slot, None if tok is None else d._plan_waves_for(tok)))

    d._plan_for = plan
    d._precompile_plans()
    assert d._step is saved
    for slot in (0, 1):
        assert {(32, slot, None), (64, slot, None)} <= hits
        if fusion:
            assert {(64, slot, 16), (64, slot, 32)} <= hits


@pytest.mark.parametrize("fusion", [True, False])
def test_precompile_plans_warm_up_part_is_optional(monkeypatch, fusion):
    """A failure in the warm-up's plain plans is logged, not raised (strict
    raises); the S1F plans stay required, and nothing runs with S1F and the
    warm-up both off."""
    from aiter.aot.flydsl import call_warm_up
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import warmup
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
        _CompactDispatch,
    )

    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 4, 7168, 8, 4096, 8)
    monkeypatch.setattr(call_warm_up, "_enabled", lambda: True)
    monkeypatch.setattr(call_warm_up, "_logged", set())
    monkeypatch.delenv(call_warm_up.STRICT_ENV, raising=False)
    monkeypatch.setattr(warmup.grouped, "_load_grouped_config_rows", list)
    d = object.__new__(_CompactDispatch)
    d.config = config
    d._step = None
    d.fusion = types.SimpleNamespace(
        enabled=fusion,
        max_recv=lambda: 1024,
        step_reasons=lambda st: [],
        plan_mode=lambda align: True,
        launch_keys=set(),
    )
    d._step_for = lambda b: types.SimpleNamespace(
        recv_bound=b,
        align_m=64,
        quant_wmma_rep=1,
        g1_tdm_b_th=0,
        g1_tdm_as_in_prologue=0,
    )
    d._plan_waves_for = lambda tok: 16

    def plain_fails(align, slot, tok, **kw):
        if tok is None:
            raise RuntimeError("a plain plan failure")

    d._plan_for = plain_fails
    warned = []
    monkeypatch.setattr(warmup.logger, "warning", lambda msg, **kw: warned.append(msg))
    d._precompile_plans()
    assert len(warned) == 1 and "dispatch plans" in warned[0]
    monkeypatch.setenv(call_warm_up.STRICT_ENV, "1")
    with pytest.raises(RuntimeError, match="a plain plan failure"):
        d._precompile_plans()
    monkeypatch.delenv(call_warm_up.STRICT_ENV)

    def fused_fails(align, slot, tok, **kw):
        if tok is not None:
            raise RuntimeError("an S1F plan failure")

    d._plan_for = fused_fails
    if fusion:
        with pytest.raises(RuntimeError, match="an S1F plan failure"):
            d._precompile_plans()
    else:
        d._precompile_plans()
    monkeypatch.setattr(call_warm_up, "_enabled", lambda: False)
    calls = []
    d._plan_for = lambda *a, **kw: calls.append(a)
    d._precompile_plans()
    assert bool(calls) == fusion
    assert all(tok is not None for _, _, tok in calls)


def test_compact_preload_uses_real_arena_both_wires_and_no_collectives(monkeypatch):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels import tensor_shim as ts
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import stages, warmup

    config = _config(
        D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16", "fp8"), 4, 7168, 8, 4096, 8
    )
    monkeypatch.setenv("AITER_MEGA_S1F", "0")
    monkeypatch.setattr(warmup.grouped, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(
        warmup.grouped,
        "_load_grouped_config_rows",
        lambda: [{"token": "3501"}, {"token": "3502"}],
    )

    def choose(**kw):
        m = 32 if kw["split_m"] == 3502 else 64
        return {"tile_m": str(m), "tile_m2": str(m)}

    monkeypatch.setattr(warmup.grouped, "_find_grouped_config", choose)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: fx.Stream(0))
    monkeypatch.setattr(ts, "current_raw_stream", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    disp = stages._CompactDispatch(config)
    combine = stages._FusedScatterCombine(config)
    combine.res = types.SimpleNamespace(
        arena=types.SimpleNamespace(handle=73, offset=lambda _: 16)
    )
    mega = object.__new__(MM.MegaMoEGfx1250)
    mega.recipe, mega.geometry, mega._config = config.recipe, config.geometry, config
    mega._ep = types.SimpleNamespace(_dispatch=disp, prepare=combine.prepare)
    seen = set()

    def collect(exe, *args, specialization_key=None):
        assert ts._preload_scope.get()
        if specialization_key is not None:
            gemm, _, _, _, ep, *_ = specialization_key
            if ep[0]:
                seen.add((gemm[1], ep[1], ep[-1]))

    from aiter.ops.flydsl import grouped_gemm_mxfp4

    monkeypatch.setattr(grouped_gemm_mxfp4, "_run_compiled", collect)
    monkeypatch.setattr(warmup.grouped, "_run_compiled", collect)
    warmup._preload(mega, (None, None))
    assert seen == {(m, 73, bits) for m in (32, 64) for bits in (0, 8)}


@pytest.mark.parametrize("placed", [(0, 1), (1, 2), (1, 4, "grouped")])
def test_s1f_preload_uses_live_policy_without_launching(monkeypatch, placed):
    import inspect
    from types import SimpleNamespace as NS

    import flydsl.expr as fx

    from aiter.ops.flydsl import mega_iod_locality as iod_locality
    from aiter.ops.flydsl.kernels import tensor_shim as ts
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_ctl, s1f_stage1

    cfg = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 8, 7168, 6, 4096, 48)
    dispatch = NS(
        config=cfg,
        recv_scales=torch.empty(2, 16, dtype=torch.uint8),
        recv_x=torch.empty(2, 16, dtype=torch.uint8),
        res=NS(arena=NS(handle=77)),
    )
    fusion = s1f_ctl._Stage1Fusion(dispatch)
    fusion.enabled = True
    fusion.ctl = torch.empty(1, dtype=torch.int32)
    fusion.launch_keys = {(64, 2, 0, 0), (128, 4, 1, 0)}
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fx.Stream(0))
    monkeypatch.setattr(fusion, "_variant", lambda n: (4, 8 if n == 3502 else 2))
    monkeypatch.setattr(s1f_ctl, "gemm1_requant_disabled", lambda: False)
    # The IOD-placed W1 a run launches on: AITER_MOE_LOC's layout, or the
    # grouped one of moe_shuffle_weight_scale.
    grouped = placed[-1] == "grouped"
    monkeypatch.setattr(iod_locality, "mode", lambda: int(placed == (1, 2)))
    monkeypatch.setattr(fusion, "_w1_placed_guess", lambda: placed[1] if grouped else 0)
    handles = {}

    def launcher(**kw):
        assert kw["placed"] == placed
        key = (kw["tile_m"], fusion._variant(kw["tokens"])[1])
        return handles.setdefault(key, NS())

    built = []
    ran = []

    def compile_only(launch, *args):
        built.append(args)
        return lambda *args: ran.append(args)

    monkeypatch.setattr(ts, "_compile_only", compile_only)
    monkeypatch.setattr(fusion, "_launcher", launcher)
    fusion.preload()
    fusion.preload()
    assert len(built) == 4 and not ran and not fusion.precompiled
    # What preload passes is what the launcher takes.
    source = inspect.getsource(s1f_stage1.make_s1f_stage1)
    params = source.split("    def launch(\n")[1].split("\n    ):")[0]
    assert {len(args) for args in built} == {len(params.splitlines())}
    assert set(handles) == {(64, 2), (64, 8), (128, 2), (128, 8)}
    fusion._run(handles[64, 2], built[0])
    assert len(ran) == 1


def _s1f_queues(monkeypatch, tile_m, tokens, placed, inter=2304):
    """(xcc_queues, loc_queues, loc_static) the launcher builds stage 1 with."""
    from types import SimpleNamespace as NS

    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_stage1

    seen = {}
    monkeypatch.setattr(s1f_stage1, "make_s1f_stage1", lambda **kw: seen.update(kw))
    monkeypatch.setattr(s1f_ctl, "_s1f_warps", lambda *args: (1, 4))
    monkeypatch.setattr(s1f_ctl, "_s1f_gemm_opts", lambda *args: {})
    config = NS(
        rank=0,
        world_size=4,
        experts_per_rank=96,
        topk=6,
        hidden_dim=5120,
        dispatch_token_nbytes=2560,
        dispatch_scale_nbytes=160,
        max_tokens_per_rank=8192,
        geometry=NS(inter_dim=inter),
    )
    fusion = s1f_ctl._Stage1Fusion(
        NS(
            config=config,
            compact=NS(wire_row=2816, cap=65536, max_routes=49152),
            res=NS(arena=NS(offset=lambda name: 0)),
        )
    )
    fusion.cu = 256
    monkeypatch.setattr(fusion, "_variant", lambda n: (128, 8))
    fusion._launcher(
        tile_m=tile_m,
        tokens=tokens,
        group_m=8,
        stage1_act=1,
        quant_wmma_rep=1,
        tdm_b_th=0,
        placed=placed,
    )
    assert (seen["b_placed"], seen["loc_group"]) == placed[:2]
    assert seen["grouped_layout"] == (placed[-1] == "grouped")
    return seen["xcc_queues"], seen["loc_queues"], seen["loc_static"]


_GROUPED = (1, 4, "grouped")


def test_s1f_queue_policy(monkeypatch):
    """The GEMM1 queues each step gets: domain queues for the grouped placed
    W1 only, walked with a fixed stride on the small steps."""
    for name in ("XCC_QUEUE", "LOC_QUEUE", "LOC_STATIC"):
        monkeypatch.delenv(f"AITER_MEGA_S1F_{name}", raising=False)
    for tile_m, tokens, want in (
        (32, 192, (0, 1, 1)),
        (96, 768, (0, 1, 1)),
        (128, 1024, (0, 1, 1)),
        (128, 1025, (0, 1, 0)),
        (256, 512, (0, 1, 0)),
        (64, 1536, (1, 1, 0)),
    ):
        assert _s1f_queues(monkeypatch, tile_m, tokens, _GROUPED) == want
        # Unplaced, and the megakernels' layout: the global order.
        assert _s1f_queues(monkeypatch, tile_m, tokens, (0, 1)) == (0, 0, 0)
        assert _s1f_queues(monkeypatch, tile_m, tokens, (1, 2)) == (0, 0, 0)
    # An odd n-tile count cannot be halved between the domains.
    assert _s1f_queues(monkeypatch, 32, 192, _GROUPED, inter=2176) == (0, 0, 0)


def test_s1f_queue_overrides(monkeypatch):
    monkeypatch.setenv("AITER_MEGA_S1F_LOC_STATIC", "0")
    assert _s1f_queues(monkeypatch, 128, 192, _GROUPED) == (0, 1, 0)
    monkeypatch.setenv("AITER_MEGA_S1F_LOC_QUEUE", "0")
    assert _s1f_queues(monkeypatch, 128, 192, _GROUPED) == (0, 0, 0)
    monkeypatch.setenv("AITER_MEGA_S1F_XCC_QUEUE", "1")
    monkeypatch.setenv("AITER_MEGA_S1F_LOC_QUEUE", "auto")
    assert _s1f_queues(monkeypatch, 128, 192, _GROUPED) == (1, 1, 0)
    assert _s1f_queues(monkeypatch, 128, 192, (0, 1)) == (1, 0, 0)
    monkeypatch.setenv("AITER_MEGA_S1F_XCC_QUEUE", "2")
    with pytest.raises(ValueError, match="AITER_MEGA_S1F_XCC_QUEUE"):
        _s1f_queues(monkeypatch, 128, 192, (0, 1))


@pytest.mark.parametrize("post_norm", [False, True])
def test_combine_preload_builds_the_reducers_finish_launches(monkeypatch, post_norm):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels import rmsnorm_gfx1250
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import combine_fused

    wires = ("bf16",) if post_norm else ("bf16", "fp8")
    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", wires, 4, 7168, 8, 4096, 8)
    combine = combine_fused._FusedScatterCombine(config)
    combine._post_norm = post_norm
    combine._reduces, combine._sync = {}, "sync"
    combine.res = types.SimpleNamespace(arena=types.SimpleNamespace(handle=73))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: fx.Stream(0))
    monkeypatch.setattr(rmsnorm_gfx1250, "preload_rmsnorm_gfx1250", lambda h: None)
    ran = []
    monkeypatch.setattr(combine_fused, "_run_compiled", lambda *a: ran.append(a))
    combine._preload()
    bits = (0,) if post_norm else (0, 8)
    assert set(combine._reduces) == {
        (b, n, post_norm, 1.0) for b in bits for n in (0, 1)
    }
    assert [a[0] for a in ran] == ["sync", *combine._reduces.values()]
    if not post_norm:
        scaled = combine._reduce(0, 1, routed_scale=2.0)
        assert scaled is not combine._reduce(0, 1)
        assert scaled is combine._reduce(0, 1, routed_scale=2.0)
    with pytest.raises(ValueError, match="routed_scale"):
        combine._reduce(0 if post_norm else 8, 0, post_norm=post_norm, routed_scale=2.0)


def test_s1f_rank_local_iod_fallback_keeps_collectives_in_step(monkeypatch):
    from types import SimpleNamespace as NS

    import flydsl.expr as fx

    from aiter.ops.flydsl import iod_locality as iod
    from aiter.ops.flydsl.kernels import tensor_shim as ts

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(s1f_ctl, "s1f_prefill_tile", lambda *args: 0)
    data = torch.empty(16, dtype=torch.uint8)
    phase = torch.empty(4, dtype=torch.int32)
    placed = (phase, 1, iod.GROUP)
    unplaced = (None, 0, 0)
    builds, launches, barriers = [], [], []

    def compile_only(launch, *args):
        builds.append(launch.loc)
        assert len(args) == 26  # includes six shared expert pointers
        return lambda *live: launches.append((launch.loc, live[17]))

    monkeypatch.setattr(ts, "_compile_only", compile_only)

    def run_rank(first, second):
        comm = NS(barrier=lambda: barriers.append(len(launches)))
        dispatch = NS(
            config=NS(),
            compact=NS(wire_row=16),
            _step=NS(align_m=64, recv_bound=8, g1_tdm_b_th=0, g1_tdm_as_in_prologue=0),
            _slot_bufs=lambda slot: {"send_list": data, "runs": data, "tile_src": data},
            res=NS(arena=NS(handle=77, _communicator=comm)),
        )
        fusion = s1f_ctl._Stage1Fusion(dispatch)
        fusion.ctl = torch.zeros(16, dtype=torch.int32)
        fusion.launch_keys = {(64, 1, 0, 0), (96, 1, 1, 1)}
        handles = {}

        def launcher(*, tile_m, placed, **kw):
            iod_loc = placed[1] if placed[0] else 0
            return handles.setdefault((tile_m, iod_loc), NS(loc=iod_loc))

        monkeypatch.setattr(fusion, "_launcher", launcher)
        monkeypatch.setattr(fusion, "_variant_tokens", lambda: [8])
        monkeypatch.setattr(fusion, "_w1_placed_guess", lambda: iod.GROUP)
        monkeypatch.setattr(s1f_ctl, "_s1f_expected_placement", lambda cfg: (0, 1))
        for layout in (first, second):
            monkeypatch.setattr(iod, "lookup", lambda *args, layout=layout: layout)
            fusion.step = {
                "token_count": 8,
                "slot": 0,
                "payload_ptr": 0,
                "scale_ptr": 0,
                "wts_ptr": 0,
            }
            fusion.gemm1(
                *([data] * 6),
                n_experts=96,
                contiguous_m=64,
                N=4608,
                K=5120,
                a_is_fp4=1,
                stage1_act=1,
                stage1_quant_out=1,
                quant_scale=data,
                row_major_ascale=1,
                a_row_stride_bytes=16,
                a_scale_row_stride_bytes=16,
                stream=fx.Stream(0),
            )

    # Only one rank changes layout between layers, in either direction.
    run_rank(placed, placed)
    run_rank(placed, unplaced)
    run_rank(unplaced, placed)
    assert barriers == [0, 2, 4]  # exactly once per rank, before its first GEMM
    assert builds == [0, iod.GROUP] * 6
    assert launches == [(iod.GROUP, 8)] * 3 + [(0, 8)] * 2 + [(iod.GROUP, 8)]


@pytest.mark.parametrize("fused", [False, True])
def test_construction_warm_up_is_unbiased_local_and_optional(monkeypatch, fused):
    from types import SimpleNamespace as NS

    from aiter.aot.flydsl import call_warm_up
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import warmup

    mega = object.__new__(MM.MegaMoEGfx1250)
    preloaded = []
    fusion = NS(preload=lambda: preloaded.append("s1f"))
    mega._config = NS(stage1_fused=fused)
    mega._ep = NS(_dispatch=NS(fusion=fusion))
    mega.geometry = _geometry(4, 7168, 8, 4096, 8)
    monkeypatch.setattr(call_warm_up, "_enabled", lambda: True)
    monkeypatch.setattr(call_warm_up, "_logged", set())
    monkeypatch.delenv(call_warm_up.STRICT_ENV, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    seen = []

    def build(mega, biases):
        seen.append(biases)

    monkeypatch.setattr(warmup, "_preload", build)
    warmup.warm_up(mega)
    assert seen == [(None, None)]
    assert preloaded == (["s1f"] if fused else [])

    def fail(mega, biases):
        raise RuntimeError("a build failure")

    # A failure is logged once and left to the first launch; strict raises.
    monkeypatch.setattr(warmup, "_preload", fail)
    warned = []
    monkeypatch.setattr(warmup.logger, "warning", lambda msg, **kw: warned.append(msg))
    warmup.warm_up(mega)
    warmup.warm_up(mega)
    assert len(warned) == 1 and "in-process warm-up failed" in warned[0]
    monkeypatch.setenv(call_warm_up.STRICT_ENV, "1")
    with pytest.raises(RuntimeError, match="a build failure"):
        warmup.warm_up(mega)
    monkeypatch.setattr(call_warm_up, "_enabled", lambda: False)
    warmup.warm_up(mega)


def test_recv_bounds_include_a_non_power_of_two_capacity():
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import warmup

    config = _config(D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 4, 7168, 8, 4096, 8)
    assert int(config.max_recv) in warmup.recv_bounds(config)
