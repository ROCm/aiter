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
import inspect
import itertools
import sys
import types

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


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((1, 16, 2), torch.float32),  # A byte view would look like [1,16,8].
        ((1, 32, 8), torch.uint8),  # 16x32 blocks
        ((1, 16, 7), torch.uint8),  # wrong K
        ((2, 512, 8), torch.uint8),  # wrong expert count
    ],
)
def test_shared_checkpoint_rejects_invalid_scales(shape, dtype):
    from aiter.ops.flydsl.shared_expert import shuffle_shared_gate_up

    w1 = torch.empty(1, 512, 256, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="weight scale"):
        shuffle_shared_gate_up(w1, torch.empty(shape, dtype=dtype))


@pytest.mark.parametrize("down_rows", [1, 32])
@pytest.mark.parametrize("rows", [1, 32])
def test_shared_checkpoint_packing_preserves_scale_groups(monkeypatch, rows, down_rows):
    from unittest.mock import patch

    with patch.dict("os.environ"):
        from op_tests.multigpu_tests import bench_mega_moe as bench

    pipeline = object.__new__(bench.DeviceMoEPipeline)
    pipeline.ct, pipeline.hdim, pipeline.dev = 1, 256, "cpu"
    fp8 = torch.float8_e4m3fn
    w1 = torch.randint(-8, 9, (1, 512, 256)).to(fp8)
    w2 = torch.randint(-8, 9, (1, 256, 256)).to(fp8)
    s1 = torch.randint(120, 128, (1, 512 // rows, 8), dtype=torch.uint8)
    s2 = torch.randint(120, 128, (1, 256 // down_rows, 8), dtype=torch.uint8)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    raw_s1 = s1.view(dtypes.fp8_e8m0) if rows == 1 else s1
    shared = pipeline._pack_shared(torch.empty(1, 256), ((w1, raw_s1), (w2, s2)))
    assert shared.scale_rows == (rows, down_rows)
    order = torch.arange(512).view(2, -1, rows).transpose(0, 1).flatten()
    scale_order = torch.arange(512 // rows).view(2, -1).t().flatten()

    def unpack(scale, block_rows):
        if block_rows == 32:
            return scale
        return scale.view(-1, 2, 32, 4).transpose(1, 2).reshape_as(scale)

    assert torch.equal(unpack(shared.w1_scale, rows), s1.index_select(1, scale_order))
    assert torch.equal(unpack(shared.w2_scale, down_rows), s2)
    if down_rows == 32:
        assert shared.w2_scale is s2
    expected = bench.shuffle_weight(w1.index_select(1, order), layout=(16, 16))
    assert torch.equal(shared.w1.view(torch.uint8), expected.view(torch.uint8))
    expected_down = bench.shuffle_weight(w2, layout=(16, 16))
    assert torch.equal(shared.w2.view(torch.uint8), expected_down.view(torch.uint8))


def test_benchmark_prefetch_uses_forward_bound_for_uneven_ranks(monkeypatch):
    from unittest.mock import Mock, patch

    # Importing the benchmark sets defaults for its standalone process.
    with patch.dict("os.environ"):
        from op_tests.multigpu_tests import bench_mega_moe as bench

    monkeypatch.setattr(bench, "_PLAN_PREFETCH", True)
    pipeline = object.__new__(bench.DeviceMoEPipeline)
    x = torch.ones(1, 256)
    pipeline.mega = Mock(return_value=x)
    pipeline.n_layers = 1
    pipeline.routings = [(object(), object())]
    pipeline.layer_factory = None
    pipeline.packed_layers = [(None,) * 4]
    pipeline.shared_layers = [None]
    pipeline.combine_quant = "none"
    # EP4 capacity is 2048, but 515 tokens can select a different tile.
    pipeline.fp8_shared = None
    pipeline.recv_bound = sum((512, 1, 1, 1))
    pipeline._pipeline(x)
    pipeline.mega.prefetch_compact_plan.assert_called_once_with(
        pipeline.routings[0][0], 515
    )
    assert pipeline.mega.call_args.kwargs["recv_token_bound"] == 515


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
    combine._gemm2_sync = types.SimpleNamespace(consumed=True)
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
    assert not combine._gemm2_sync.consumed
    assert seen == {(m, 73, bits) for m in (32, 64) for bits in (0, 8)}


def test_s1f_preload_uses_live_policy_without_launching(monkeypatch):
    from types import SimpleNamespace as NS

    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels import tensor_shim as ts
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_ctl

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
    handles = {}

    def launcher(**kw):
        assert kw["iod_loc"] == 0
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
    assert all(len(args) == 20 for args in built)
    assert len(built) == 4 and not ran and not fusion.precompiled
    assert set(handles) == {(64, 2), (64, 8), (128, 2), (128, 8)}
    fusion._run(handles[64, 2], built[0])
    assert len(ran) == 1


def test_s1f_rank_local_iod_fallback_keeps_collectives_in_step(monkeypatch):
    from types import SimpleNamespace as NS

    from aiter.ops.flydsl import iod_locality as iod
    from aiter.ops.flydsl.kernels import tensor_shim as ts
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_stage1
    from aiter.ops.flydsl.kernels.mxfp4_preshuffle_gfx1250_tdm import (
        launch_gemm_a8w4_tdm,
    )
    from aiter.ops.flydsl.shared_expert import SharedExperts

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(s1f_ctl, "s1f_prefill_tile", lambda *args: 0)
    data = torch.empty(16, dtype=torch.uint8)
    phase = torch.empty(4, dtype=torch.int32)
    monkeypatch.setattr(iod, "phase_table", lambda w: phase)
    placed, unplaced, loc1 = (1, iod.GROUP), (0, 0), (2, iod.GROUP)
    builds, launches = [], []

    make_stage1 = s1f_stage1.make_s1f_stage1
    variants = {}

    def make_launcher(**kwargs):
        launch = make_stage1(**kwargs)
        group = kwargs["loc_group"] if kwargs["grouped_layout"] else 0
        variants[launch] = (
            -group if kwargs["b_placed"] == 2 else group,
            kwargs["shared_up"],
        )
        return launch

    def compile_only(launch, *args):
        loc, up = variants[launch]
        names = tuple(inspect.signature(launch.func).parameters)
        assert len(names) == len(args) == (26 if up else 20)
        assert names[-1] == "stream"
        assert args[-1].value == 12345
        assert launch.compile_hints == launch_gemm_a8w4_tdm.compile_hints
        builds.append((loc, up))
        assert args[6].dtype == (torch.int32 if loc else torch.uint8)

        def run(*live):
            tokens = live[17]
            assert live[-1].value == 12345
            if up:
                assert up[3] == (64 if tokens <= 64 else 128)
            launches.append((loc, tokens))

        return run

    monkeypatch.setattr(ts, "_compile_only", compile_only)
    monkeypatch.setattr(s1f_stage1, "make_s1f_stage1", make_launcher)

    def prepare_shared(tokens, experts, scale_rows):
        # Exercise tile selection and host pointer packing with CPU storage.
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "is_cuda", True)
            return SharedExperts(
                torch.empty(tokens, 256, dtype=torch.float8_e4m3fn),
                torch.empty(tokens, 8, dtype=torch.uint8),
                torch.empty(experts, 512, 256, dtype=torch.float8_e4m3fn),
                torch.empty(experts, 512 // scale_rows, 8, dtype=torch.uint8),
                torch.empty(experts, 256, 256, dtype=torch.float8_e4m3fn),
                torch.empty(experts, 8, 8, dtype=torch.uint8),
            )

    def signed_group(layout):
        backend, group = layout
        return -group if backend == 2 else group

    def run_rank(first, second, next_tokens):
        barriers = []
        builds.clear()
        launches.clear()
        comm = NS(barrier=lambda: barriers.append((len(builds), len(launches))))
        config = _config(
            D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16",), 2, 5120, 6, 65, 96
        )
        wire_row = s1f_ctl._wire_row(config)
        dispatch = NS(
            config=config,
            compact=NS(wire_row=wire_row, cap=1024, max_routes=1024),
            _step=NS(
                align_m=64, recv_bound=128, g1_tdm_b_th=0, g1_tdm_as_in_prologue=0
            ),
            _slot_bufs=lambda slot: {"send_list": data, "runs": data, "tile_src": data},
            res=NS(arena=NS(handle=77, offset=lambda _: 0, _communicator=comm)),
        )
        fusion = s1f_ctl._Stage1Fusion(dispatch)
        fusion.cu = 256
        fusion.ticket_span = 512
        fusion.ctl = torch.zeros(16, dtype=torch.int32)
        fusion.launch_keys = {(64, 1, 0, 0), (96, 1, 1, 1)}
        # W1 scale layout can change with no change in expert count or W1 shape.
        for layout, tokens, experts, rows in (
            (first, 64, 0, 32),
            (second, next_tokens, 0, 32),
            (first, 64, 1, 32),
            (second, next_tokens, 1, 32),
            (second, next_tokens, 2, 32),
            (second, next_tokens, 2, 1),
        ):
            shared = prepare_shared(tokens, experts, rows) if experts else None
            if shared is not None and not tokens:
                assert shared.forward() is shared.output
            monkeypatch.setattr(iod, "lookup", lambda *args, layout=layout: layout)
            fusion.step = {
                "token_count": tokens,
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
                a_row_stride_bytes=wire_row,
                a_scale_row_stride_bytes=wire_row,
                stream=12345,
                shared_experts=shared,
            )
        # Two GEMM tiles across three layouts, plus two gate/up tiles per shared shape.
        assert barriers == [(6, 0), (18, 2), (30, 4), (42, 5)]
        assert {loc for loc, _ in builds} == {-iod.GROUP, 0, iod.GROUP}
        assert {up[-2:] for _, up in builds if up} == {(32, 1), (32, 2), (1, 2)}
        first_launch = (signed_group(first), 64)
        second_launch = (signed_group(second), next_tokens)
        assert launches == [first_launch, second_launch] * 2 + [second_launch] * 2

    run_rank(placed, placed, 65)
    run_rank(placed, unplaced, 0)
    run_rank(unplaced, placed, 63)
    run_rank(loc1, placed, 0)
    run_rank(unplaced, loc1, 65)


@pytest.mark.parametrize("shape, device", [((1, 256), "cpu"), ((2, 256), "meta")])
def test_validate_shared_rejects_mismatched_input(shape, device):
    from unittest.mock import Mock

    ep = object.__new__(transport._EpDispatcher)
    ep._combine = Mock()
    shared = types.SimpleNamespace(
        x=torch.empty(shape, device=device), output=torch.empty(1, 2, 256)
    )
    with pytest.raises(ValueError, match="shared expert input"):
        ep.validate_shared(shared, torch.empty(2, 256))
    ep._combine.preload_shared.assert_not_called()


@pytest.mark.parametrize(
    "eligible, activation",
    [
        (True, ActivationType.Swiglu),
        (False, ActivationType.Swiglu),
        (False, ActivationType.Situv2),
    ],
)
def test_forward_runs_shared_experts_once(eligible, activation):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext

    x = torch.empty(2, 256)
    ids = torch.empty(2, dtype=torch.int32)
    shared = NS(x=x, output=x.unsqueeze(0), forward=Mock())
    scatter = Stage2ScatterContext(77, 16, 16384, 8192, 4, ids)
    target = NS(scatter=scatter, dispatch_context=scatter)
    ep = object.__new__(transport._EpDispatcher)
    ep.slots = ep.compact = None
    if activation == ActivationType.Situv2:
        ep.slots = Mock()  # Routed SiTUv2 can use slots, shared SiTUv2 cannot.
    ep._combine = Mock(adds_shared=True)
    ep.dispatch, ep.prepare, ep.combine = Mock(), Mock(), Mock()
    ep._dispatch = Mock(spec=MM._CompactDispatch, fusion=Mock())
    fusion = ep._dispatch.fusion
    fusion.eligible.return_value = eligible
    ep.prepare.return_value = target
    mega = object.__new__(MM.MegaMoEGfx1250)
    mega._ep, mega._check_inputs, mega._compute = ep, Mock(), Mock()
    mega.situ_beta, mega.situ_linear_beta = 3.0, 5.0
    mega.recipe = NS(
        compute=NS(activation=activation, swiglu_limit=2.0),
        post_expert_norm=False,
    )
    mega.forward(x, x, ids, w1=x, w2=x, w1_scale=x, w2_scale=x, shared_experts=shared)
    ep._combine.preload_shared.assert_called_once_with(1)
    assert target.dispatch_context is target.scatter
    if eligible:
        target.scatter.stage1_gemm1()
        fusion.gemm1.assert_called_once_with(shared_experts=shared)
        assert target.scatter.shared_gemm2 == (shared, ep._combine._gemm2_sync)
        shared.forward.assert_not_called()
    else:
        assert target.scatter.stage1_gemm1 is target.scatter.shared_gemm2 is None
        shared.forward.assert_called_once_with(
            2.0, activation=activation, situ_beta=3.0, situ_linear_beta=5.0
        )
    assert ep.combine.call_args.kwargs["shared_add"] is shared.output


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


def test_shared_combine_preload_is_per_expert_count(monkeypatch):
    from aiter.aot.flydsl import call_warm_up
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.combine_fused import (
        _FusedScatterCombine,
    )

    combine = object.__new__(_FusedScatterCombine)
    combine._tiles = {0: 64, 8: 64}
    combine._reduces = {}
    combine._post_norm = False
    calls = []

    def preload(counts):
        calls.append(counts)
        for count in counts:
            for bits in combine._tiles:
                combine._reduces[bits, count, 1.0] = object()

    monkeypatch.setattr(combine, "_preload", preload)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(call_warm_up, "_enabled", lambda: False)
    combine.preload_shared(2)
    assert not calls
    monkeypatch.setattr(call_warm_up, "_enabled", lambda: True)
    for count in (1, 2, 2, 3):
        combine.preload_shared(count)
    assert calls == [(2,), (3,)]

    def fail(counts):
        raise RuntimeError("preload failed")

    monkeypatch.setattr(combine, "_preload", fail)
    monkeypatch.setattr(call_warm_up, "_logged", set())
    monkeypatch.delenv(call_warm_up.STRICT_ENV, raising=False)
    combine.preload_shared(4)
    monkeypatch.setenv(call_warm_up.STRICT_ENV, "1")
    with pytest.raises(RuntimeError, match="preload failed"):
        combine.preload_shared(4)


@pytest.mark.parametrize("bits", [0, 8])
def test_shared_combine_selects_eager_reducers_and_validates_stacks(monkeypatch, bits):
    from types import SimpleNamespace as NS

    from aiter.aot.flydsl import call_warm_up
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages import combine_fused as mod

    config = _config(
        D.COMPACT, C.FUSED_SCATTER, "fp4", ("bf16", "fp8"), 4, 7168, 8, 16, 8
    )
    combine = mod._FusedScatterCombine(config)
    monkeypatch.setattr(call_warm_up, "_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: 0)
    monkeypatch.setattr(mod, "_make_combine_fused_sync", lambda **kw: "sync")
    monkeypatch.setattr(
        combine, "_make_reduce", lambda bits, count, scale=1.0: (bits, count, scale)
    )
    calls = []
    monkeypatch.setattr(mod, "_run_compiled", lambda exe, *args: calls.append(exe))
    combine.build(
        NS(
            arena=NS(handle=1, offset=lambda _: 0, local_ptr=lambda _: 0),
            total_recv=torch.empty(1),
            combine_output=torch.empty(1),
            output=lambda n: None,
        )
    )
    assert set(combine._reduces) == {(b, c, 1.0) for b in (0, 8) for c in (0, 1)}
    routing = NS(token_count=2)
    hidden = config.hidden_dim
    for shape, count in [
        (None, 0),
        ((3, hidden), 1),
        ((1, 2, hidden), 1),
        ((2, 2, hidden), 2),
    ]:
        shared = None if shape is None else torch.empty(shape, dtype=torch.bfloat16)
        combine.finish(routing, bits, shared_add=shared)
        assert calls[-2:] == ["sync", (bits, count, 1.0)]
    assert (bits, 2, 1.0) in combine._reduces
    if not bits:
        combine.finish(routing, bits, shared_add=shared, routed_scale=2.0)
        assert calls[-1] == (bits, 2, 2.0)
        combine.finish(routing, bits, shared_add=shared)
        assert calls[-1] == (bits, 2, 1.0)
    for shape in [(2, hidden), (1, 2, hidden)]:
        with pytest.raises(ValueError, match="shared_add"):
            combine.finish(
                routing,
                bits,
                shared_add=torch.empty(shape, dtype=torch.bfloat16, device="meta"),
            )
    for shape in [(1, hidden), (0, 2, hidden), (1, 3, hidden), (2, 2, hidden - 1)]:
        with pytest.raises(ValueError, match="shared_add"):
            combine.finish(
                routing, bits, shared_add=torch.empty(shape, dtype=torch.bfloat16)
            )


@pytest.mark.parametrize(
    "layers, masks, want",
    [
        (["stock"], None, (0,)),
        (["compact", "stock"], None, (0, 4)),
        (["stock", "loc1"], None, (0, -4)),
        (["loc1", "compact"], None, (0, 4, -4)),
        (["stock"], [0, 0, 0, 0], (0,)),
        (["stock"], [0, 1, 0, 1], (0, 4)),
        (["loc1"], [2, 0, 2, 0], (0, -4)),
        (["compact"], [1, 0, 2, 0], (0, 4, -4)),
    ],
)
def test_s1f_layout_union(layers, masks, want):
    calls = []

    def gather(local):
        calls.append(local)
        return masks

    mask = int("compact" in layers) | (2 * int("loc1" in layers))
    plan = s1f_ctl._s1f_layout_groups(mask, 4 if masks else 1, gather)
    assert plan == want
    assert calls == ([masks[0]] if masks else [])


def test_s1f_layout_union_unknown_peers():
    plan = s1f_ctl._s1f_layout_groups
    assert plan(0, 4) == (0, 4, -4)
    with pytest.raises(ValueError):
        plan(0, 4, lambda local: [0, 1])
    with pytest.raises(ValueError):
        plan(0, 4, lambda local: [0, 1, 2, 7])


def test_s1f_uses_bound_ep_group_only(monkeypatch):
    from types import SimpleNamespace as NS

    from aiter.ops.flydsl import iod_locality as il

    cfg = NS(geometry=NS(world_size=2, rank=0), experts_per_rank=96)
    group = object()
    comm = NS(_aiter_ep_cpu_group=group)
    calls = []

    def gather(out, local, group):
        calls.append((local, group))
        out[:] = [local, 2]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(il, "live_layout_mask", lambda *a: 1)
    auto = s1f_ctl._live_s1f_groups
    weight = torch.empty(1)
    assert auto(cfg, comm, weight, 4608, 5120, 0) == (0, 4, -4)
    assert auto(cfg, NS(), weight, 4608, 5120, 0) == (0, 4, -4)
    assert calls == [(1, group)]
    cfg.geometry.world_size = 1
    assert auto(cfg, comm, weight, 4608, 5120, 4) == (0, 4)
    assert calls == [(1, group)]
