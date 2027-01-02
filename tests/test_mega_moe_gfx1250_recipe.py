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
    assert len(built) == 4 and not ran and not fusion.precompiled
    assert set(handles) == {(64, 2), (64, 8), (128, 2), (128, 8)}
    fusion._run(handles[64, 2], built[0])
    assert len(ran) == 1


def test_s1f_rank_local_iod_fallback_keeps_collectives_in_step(monkeypatch):
    from types import SimpleNamespace as NS

    import flydsl.expr as fx

    from aiter.ops.flydsl import iod_locality as iod
    from aiter.ops.flydsl.kernels import tensor_shim as ts

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(s1f_ctl, "s1f_prefill_tile", lambda *args: 0)
    data = torch.empty(16, dtype=torch.uint8)
    placed = (1, iod.GROUP)
    unplaced = (0, 0)
    builds, launches, barriers = [], [], []

    def compile_only(launch, *args):
        builds.append(launch.loc)
        assert len(args) == 20 and args[5].dtype == torch.uint8
        assert args[6].dtype == (torch.int32 if launch.loc else torch.uint8)
        return lambda *live: launches.append((launch.loc, live[17]))

    monkeypatch.setattr(ts, "_compile_only", compile_only)

    def run_rank(first, second):
        comm = NS(barrier=lambda: barriers.append(len(launches)))
        dispatch = NS(
            config=NS(geometry=NS(world_size=4, rank=0), experts_per_rank=96),
            compact=NS(wire_row=16),
            _step=NS(align_m=64, recv_bound=8, g1_tdm_b_th=0, g1_tdm_as_in_prologue=0),
            _slot_bufs=lambda slot: {"send_list": data, "runs": data, "tile_src": data},
            res=NS(arena=NS(handle=77, _communicator=comm)),
        )
        fusion = s1f_ctl._Stage1Fusion(dispatch)
        fusion.ctl = torch.zeros(16, dtype=torch.int32)
        fusion.launch_keys = {(64, 1, 0, 0), (96, 1, 1, 1)}
        handles = {}

        def launcher(*, tile_m, iod_loc, **kw):
            return handles.setdefault((tile_m, iod_loc), NS(loc=iod_loc))

        monkeypatch.setattr(fusion, "_launcher", launcher)
        monkeypatch.setattr(fusion, "_variant_tokens", lambda: [8])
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
    loc1 = (2, iod.GROUP)
    monkeypatch.setattr(
        iod, "phase_table", lambda w: torch.zeros(16, dtype=torch.int32)
    )
    run_rank(placed, placed)
    run_rank(placed, unplaced)
    run_rank(unplaced, placed)
    run_rank(loc1, placed)
    run_rank(unplaced, loc1)
    assert barriers == [0, 2, 4, 6, 8]  # exactly once per rank, before its first GEMM
    assert builds == [-iod.GROUP, 0, iod.GROUP] * 10
    assert launches == [(iod.GROUP, 8)] * 3 + [(0, 8)] * 2 + [(iod.GROUP, 8)] + [
        (-iod.GROUP, 8),
        (iod.GROUP, 8),
        (0, 8),
        (-iod.GROUP, 8),
    ]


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


# -- megakernel grouped iod_locality (AITER_IOD_PLACE=1) -----------------------


def _mk_config(cap=2048, world=4, experts=384, hidden=5120, inter=2304):
    rec = MM.MegaMoERecipe.from_legacy(
        stage1_fused=True,
        stage2_fused=True,
        dispatch_wire="fp4",
        combine_quant="none",
        activation=ActivationType.Silu,
        gate_mode=MM.GateMode.INTERLEAVE.value,
        quant_type=QuantType.per_1x32,
        swiglu_limit=0.0,
    )
    geo = MM.MegaMoEGeometry(0, world, hidden, inter, experts, 6, cap)
    return MM.MegaMoEConfig(recipe=rec, geometry=geo)


def _mk_host(cfg, tile):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import host

    obj = object.__new__(host.MegaKernel)
    obj.__dict__.update(
        config=cfg,
        tile=dict(tile),
        layout="slots",
        stream=False,
        cap=128,
        rows=128,
        mt_cap=8,
        row=2880,
        regions=("slots_rows", "slots_rowmap", "slots_ctl"),
        workers=512,
        ctas_per_cu=2,
        _launches={},
        _ladder=None,
        _rung=0,
        _lined_up=True,
    )
    return obj


def test_megakernel_placement_iod_compact_loc1_and_mixed_refusal(monkeypatch):
    from aiter.ops.flydsl import iod_locality as il
    from aiter.ops.flydsl import mega_iod_locality as mil

    cfg = _mk_config()
    tile = {
        "tile_m": 64,
        "tile_n": 256,
        "tile_k": 128,
        "num_buffers": 3,
        "tile_n2": 512,
        "tile_k2": 128,
        "num_buffers2": 3,
    }
    mk_obj = _mk_host(cfg, tile)
    w1, s1 = torch.empty(16, dtype=torch.uint8), torch.empty(16, dtype=torch.uint8)
    w2, s2 = torch.empty(16, dtype=torch.uint8), torch.empty(16, dtype=torch.uint8)
    t1, t2 = torch.zeros(16, dtype=torch.int32), torch.ones(16, dtype=torch.int32)
    want_w1 = (w1, s1, 4608, 5120, 256, 128)
    want_w2 = (w2, s2, 5120, 2304, 512, 128)
    il_calls, mil_calls = [], []
    placed_map, mil_map = {}, {}
    tabs = {w1.data_ptr(): t1, w2.data_ptr(): t2}

    def fake_il_lookup(w, sc, n, k, tn, tk):
        il_calls.append((w, sc, n, k, tn, tk))
        return placed_map.get(w.data_ptr(), (0, 0))

    def fake_mil_lookup(w, sc, n, k, tn, tk):
        mil_calls.append((w, sc, n, k, tn, tk))
        return mil_map.get(w.data_ptr(), (None, 0, 0))

    monkeypatch.setattr(il, "is_placed", lambda w: w.data_ptr() in placed_map)
    monkeypatch.setattr(il, "lookup", fake_il_lookup)
    monkeypatch.setattr(il, "phase_table", lambda w: tabs[w.data_ptr()])
    monkeypatch.setattr(mil, "lookup", fake_mil_lookup)

    # Unplaced -> canonical 6-tuple with grouped_layout=False, exact lookup args.
    assert mk_obj._placement(w1, s1, w2, s2) == (
        (None, None),
        (0, 1, 0, 1, False, False),
    )
    assert mil_calls == [want_w1, want_w2]

    # iod_locality Compact (code=1), LOC1 (code=2), mixed Compact+LOC1, partial.
    placed_map.update({w1.data_ptr(): (1, il.GROUP), w2.data_ptr(): (1, il.GROUP)})
    il_calls.clear()
    assert mk_obj._placement(w1, s1, w2, s2) == (
        (None, None),
        (1, il.GROUP, 1, il.GROUP, False, True),
    )
    assert il_calls == [want_w1, want_w2]

    placed_map.update({w1.data_ptr(): (2, il.GROUP), w2.data_ptr(): (2, il.GROUP)})
    got_tabs, got_placed = mk_obj._placement(w1, s1, w2, s2)
    assert got_tabs == (t1, t2) and got_placed == (2, 4, 2, 4, False, True)

    placed_map[w1.data_ptr()] = (1, il.GROUP)
    got_tabs, got_placed = mk_obj._placement(w1, s1, w2, s2)
    assert got_tabs == (None, t2) and got_placed == (1, 4, 2, 4, False, True)

    del placed_map[w2.data_ptr()]
    mil_calls.clear()
    assert mk_obj._placement(w1, s1, w2, s2) == (
        (None, None),
        (1, 4, 0, 1, False, True),
    )
    assert mil_calls == [want_w2]

    # Mixed iod_locality + mega_iod_locality refused in both directions.
    mil_map[w2.data_ptr()] = (t2, 1, 2)
    with pytest.raises(ValueError, match="Cannot mix iod_locality"):
        mk_obj._placement(w1, s1, w2, s2)

    placed_map.clear()
    placed_map[w2.data_ptr()] = (1, il.GROUP)
    mil_map.clear()
    mil_map[w1.data_ptr()] = (t1, 1, 2)
    mil_calls.clear()
    with pytest.raises(ValueError, match="Cannot mix iod_locality"):
        mk_obj._placement(w1, s1, w2, s2)
    assert mil_calls == [want_w1]

    # Legacy mega_iod_locality preserves grouped_layout=False and ep4_predecoded.
    placed_map.clear()
    mk_obj.tile["ep4"] = "iod"
    epr = cfg.experts_per_rank
    ep4_t1 = torch.zeros(epr * 9 * 16, dtype=torch.int32)
    ep4_t2 = torch.zeros(epr * 10 * 16, dtype=torch.int32)
    mil_map.update({w1.data_ptr(): (ep4_t1, 1, 2), w2.data_ptr(): (ep4_t2, 1, 2)})
    assert mk_obj._placement(w1, s1, w2, s2) == (
        (ep4_t1, ep4_t2),
        (1, 2, 1, 2, True, False),
    )


def test_megakernel_build_and_cache_key_forward_grouped_layout(monkeypatch):
    from aiter.ops.flydsl.kernels import tensor_shim as ts
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import host

    tile = {
        "tile_m": 64,
        "tile_n": 256,
        "tile_k": 128,
        "num_buffers": 3,
        "tile_n2": 512,
        "tile_k2": 128,
        "num_buffers2": 3,
    }
    mk_obj = _mk_host(_mk_config(), tile)
    mk_obj.res = types.SimpleNamespace(
        arena=types.SimpleNamespace(offset=lambda n: 0, handle=7, size=lambda n: 4096),
        combine_input_offset=0,
        combine_slot_stride=10240,
    )
    seen = []
    monkeypatch.setattr(
        host, "make_megakernel", lambda **kw: seen.append(kw) or ("L", len(seen))
    )
    monkeypatch.setattr(ts, "_preload_compiled", lambda fn, *a: None)

    variants = [
        (0, 1, 0, 1, False, False),
        (1, 4, 1, 4, False, True),
        (2, 4, 2, 4, False, True),
        (1, 2, 1, 2, True, False),
    ]
    for placed in variants:
        mk_obj._launcher(1, placed, (), ())
    mk_obj._launcher(1, (0, 1, 0, 1, False, False), (), ())
    assert len(mk_obj._launches) == 4 and len(seen) == 4
    keys = (
        "b_placed1",
        "loc_group1",
        "b_placed2",
        "loc_group2",
        "ep4_predecoded",
        "grouped_layout",
    )
    assert [tuple(kw[k] for k in keys) for kw in seen] == variants


def _probe_make_megakernel(monkeypatch, **overrides):
    import flydsl.compiler as flyc

    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import kernel

    got = {"tdm": []}

    class Stop(Exception):
        pass

    def fake_kctx(*args, **static):
        if not args:
            got["static"] = static
        return types.SimpleNamespace(**static)

    def fake_tdm(**kw):
        got["tdm"].append(kw)
        return (None, 128, f"g{len(got['tdm'])}", None, {"arena": 65536})

    def fake_kernel(*, name, **kw):
        got["kname"] = name
        raise Stop()

    monkeypatch.setattr(kernel, "KCtx", fake_kctx)
    monkeypatch.setattr(kernel, "build_gemm_a8w4_tdm_task", fake_tdm)
    monkeypatch.setattr(
        kernel.shared,
        "build_shared_tasks",
        lambda *a, **k: (None, None, "_sh", 65536),
    )
    monkeypatch.setattr(flyc, "jit", lambda fn: fn)
    monkeypatch.setattr(flyc, "kernel", fake_kernel)
    base = {
        "rank": 0,
        "npes": 4,
        "experts": 384,
        "experts_per_rank": 96,
        "topk": 6,
        "model_dim": 5120,
        "inter_dim": 2304,
        "max_tok_per_rank": 2048,
        "cap": 2048,
        "row_stride": 2880,
        "off_disp": 0,
        "off_rowmap": 0,
        "off_ctl": 0,
        "off_comb_inp": 0,
        "comb_slot_stride": 10240,
        "arena_handle": 0,
        "stage1_act": 1,
        "workers": 512,
        "tile_m": 64,
        "tile_n": 256,
        "tile_k": 128,
        "num_buffers": 3,
        "tile_n2": 512,
        "tile_k2": 128,
        "num_buffers2": 3,
    }
    base.update(overrides)
    import inspect

    launch = kernel.make_megakernel(**base)
    nargs = len(inspect.signature(launch).parameters)
    with pytest.raises(Stop):
        launch(*([None] * nargs))
    return got


def test_megakernel_grouped_layout_queues_tdm_sfx_and_ep4_refusal(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import kernel

    assert kernel._placed_kw(0, 4, True) == {}
    assert kernel._placed_kw(1, 4, True) == {
        "b_placed": 1,
        "loc_group": 4,
        "grouped_layout": True,
    }
    assert kernel._grouped_run(1, 4, 256) == 4 and kernel._grouped_run(2, 4, 512) == 2
    assert kernel._grouped_run(1, 4, 128) == 0 and kernel._grouped_run(0, 4, 256) == 0

    # Compact (bp=1) and LOC1 (bp=2) slots: R1S=4, R2S=2, X1S=0, SLOC=1, distinct kname.
    knames = []
    for bp in (1, 2):
        got = _probe_make_megakernel(
            monkeypatch,
            b_placed1=bp,
            loc_group1=4,
            b_placed2=bp,
            loc_group2=4,
            grouped_layout=True,
        )
        st = got["static"]
        assert (st["R1S"], st["R2S"], st["X1S"], st["SLOC"]) == (4, 2, 0, 1)
        assert all(
            d["grouped_layout"] is True and d["b_placed"] == bp and d["loc_group"] == 4
            for d in got["tdm"]
        )
        knames.append(got["kname"])
    unp = _probe_make_megakernel(monkeypatch)["kname"]
    leg = _probe_make_megakernel(
        monkeypatch,
        b_placed1=1,
        loc_group1=2,
        b_placed2=1,
        loc_group2=2,
    )["kname"]
    assert "_gl" not in unp and "_lg" not in unp
    assert "_bp11_lg22" in leg and "_gl" not in leg
    assert "_bp11_gl1_lg44" in knames[0] and "_bp22_gl1_lg44" in knames[1]

    # Partial placed/unplaced and odd NT1=9 disable SLOC with no ZeroDivisionError.
    mix = _probe_make_megakernel(
        monkeypatch,
        b_placed1=1,
        loc_group1=4,
        b_placed2=0,
        loc_group2=1,
        grouped_layout=True,
    )
    assert mix["static"]["SLOC"] == 0 and "grouped_layout" not in mix["tdm"][1]
    odd = _probe_make_megakernel(
        monkeypatch,
        tile_n=512,
        b_placed1=1,
        loc_group1=4,
        b_placed2=1,
        loc_group2=4,
        grouped_layout=True,
    )
    assert odd["static"]["SLOC"] == 0

    # Compact STREAM odd EPR=25 -> CLOC=1; XQ (DSR1 NT1=16, NT2=28) -> LOC=1.
    cloc = _probe_make_megakernel(
        monkeypatch,
        layout="compact",
        mt_cap=512,
        stream=True,
        npes=16,
        experts=400,
        experts_per_rank=25,
        tile_m=128,
        tile_k=256,
        tile_n2=256,
        tile_k2=256,
        b_placed1=1,
        loc_group1=4,
        b_placed2=1,
        loc_group2=4,
        grouped_layout=True,
    )["static"]
    assert (cloc["R1S"], cloc["R2S"], cloc["X1S"], cloc["CLOC"]) == (4, 4, 0, 1)

    # Compact STREAM + shared_experts (SE=1, SH_NCTA=144): CLOC stays 1 on both
    # grouped iod_locality and mega_iod_locality, and turns off when GD <= 0.
    se144 = (1, 2304, 0.0, (128, 256, 128, 3, 2), False, 144, True, False)
    cloc_se = _probe_make_megakernel(
        monkeypatch,
        npes=16,
        experts=448,
        experts_per_rank=28,
        layout="compact",
        stream=True,
        mt_cap=32,
        tile_m=128,
        tile_k=256,
        tile_n2=256,
        tile_k2=256,
        producers=64,
        shared_experts=se144,
        b_placed1=1,
        loc_group1=4,
        b_placed2=1,
        loc_group2=4,
        grouped_layout=True,
    )["static"]
    assert (cloc_se["SE"], cloc_se["SH_CTAS"], cloc_se["CLOC"]) == (1, 144, 1)
    cloc_se_leg = _probe_make_megakernel(
        monkeypatch,
        npes=16,
        experts=448,
        experts_per_rank=28,
        layout="compact",
        stream=True,
        mt_cap=32,
        tile_m=128,
        tile_k=256,
        tile_n2=256,
        tile_k2=256,
        producers=64,
        shared_experts=se144,
        b_placed1=1,
        loc_group1=2,
        b_placed2=1,
        loc_group2=2,
        grouped_layout=False,
    )["static"]
    assert (cloc_se_leg["SE"], cloc_se_leg["CLOC"]) == (1, 1)
    # Boundary G // 8 == KB + KT: G=256 (32), P=128 (KB=17), SH_NCTA=120 (KT=15) -> 0;
    # SH_NCTA=112 (KT=14) -> 1.
    for sh_ctas, want_cloc in ((120, 0), (112, 1)):
        se_b = (1, 2304, 0.0, (128, 256, 128, 3, 2), False, sh_ctas, False, False)
        got_b = _probe_make_megakernel(
            monkeypatch,
            npes=16,
            experts=448,
            experts_per_rank=28,
            layout="compact",
            stream=True,
            mt_cap=32,
            workers=256,
            tile_m=128,
            tile_k=256,
            tile_n2=256,
            tile_k2=256,
            producers=128,
            shared_experts=se_b,
            b_placed1=1,
            loc_group1=4,
            b_placed2=1,
            loc_group2=4,
            grouped_layout=True,
        )["static"]
        assert got_b["CLOC"] == want_cloc

    xq = _probe_make_megakernel(
        monkeypatch,
        layout="compact",
        mt_cap=512,
        stream=True,
        model_dim=7168,
        inter_dim=2048,
        experts=256,
        experts_per_rank=64,
        topk=8,
        row_stride=3840,
        comb_slot_stride=14336,
        tile_m=128,
        tile_k=256,
        tile_n2=256,
        tile_k2=256,
        b_placed1=2,
        loc_group1=4,
        b_placed2=2,
        loc_group2=4,
        grouped_layout=True,
    )["static"]
    assert (xq["R1"], xq["R2"], xq["LOC"]) == (4, 4, 1)

    # grouped_layout=True disables PHASE and refuses ep4="iod".
    ph = _probe_make_megakernel(
        monkeypatch,
        max_tok_per_rank=128,
        cap=128,
        tile_m=32,
        ep4="plain",
        ep4_predecoded=True,
        b_placed1=1,
        loc_group1=2,
        b_placed2=1,
        loc_group2=2,
        grouped_layout=True,
    )["static"]
    assert ph["PHASE"] is False
    with pytest.raises(ValueError, match="unexpected DSV4.1"):
        _probe_make_megakernel(
            monkeypatch,
            max_tok_per_rank=128,
            cap=128,
            tile_m=32,
            ep4="iod",
            b_placed1=1,
            loc_group1=4,
            b_placed2=1,
            loc_group2=4,
            grouped_layout=True,
        )


@pytest.mark.parametrize("nt", [2, 6, 10, 14, 16, 18, 20, 28, 32])
@pytest.mark.parametrize("tile_n,r", [(256, 4), (512, 2)])
def test_domain_n_tile_matches_iod_locality_and_mega_iod_locality(nt, tile_n, r):
    from aiter.ops.flydsl import iod_locality as il
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import protocol

    step = tile_n // 256
    dom = il.column_domains(nt * step, il.GROUP)
    seen = []
    for d in (0, 1):
        got = [
            protocol._domain_n_tile(d, k, r, nt, int, lambda c, a, b: a if c else b)
            for k in range(nt // 2)
        ]
        seen.extend(got)
        assert all(int(c) == d for n in got for c in dom[n * step : (n + 1) * step])
        if nt % r == 0:
            nrun = nt // r
            full = nrun - (nrun % 2)
            want = [
                i for run in range(d, full, 2) for i in range(run * r, (run + 1) * r)
            ]
            if nrun % 2:
                want.extend(
                    range(full * r + d * (r // 2), full * r + (d + 1) * (r // 2))
                )
            assert got == want
    assert sorted(seen) == list(range(nt))


def test_s1f_ctl_and_megakernel_config_under_grouped_iod(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import config as mk

    monkeypatch.setenv("AITER_MEGAKERNEL", "1")
    monkeypatch.setenv("AITER_MOE_LOC", "0")
    monkeypatch.setenv("AITER_IOD_PLACE", "1")
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx1250")

    assert "AITER_IOD_PLACE" in s1f_ctl.iod_placement_reason()
    assert s1f_ctl._s1f_expected_placement(_mk_config()) == (0, 1)
    # Shape placed by iod_locality (K=384) whose K S1F tile_k=256 cannot read.
    bad_s1f = _config(D.MORI, C.MORI, "bf16", ("bf16",), 4, 384, 6, 256, 384)
    assert any("AITER_IOD_PLACE" in r for r in s1f_ctl.blocking_reasons(bad_s1f))
    # Shape left unplaced by iod_locality (K=9344 > 64*128, not div by 256) passes.
    unplaced_s1f = _config(D.MORI, C.MORI, "bf16", ("bf16",), 4, 9344, 6, 2304, 384)
    assert not any(
        "AITER_IOD_PLACE" in r for r in s1f_ctl.blocking_reasons(unplaced_s1f)
    )
    unplaced_cfg = _mk_config(hidden=9216, inter=2304)

    assert mk._is_grouped_iod() is True
    cfg_ep4 = _mk_config(cap=128, world=4, experts=384)
    assert mk._dsv_ep4(cfg_ep4) is True
    assert mk._slots_tile(cfg_ep4, 128)["ep4"] == "plain"
    for cfg in (_mk_config(cap=8192, world=4), _mk_config(cap=2048, world=8)):
        assert all(
            t["ep4"] == "plain" for _, _, t, _ in mk.compact_variants(cfg) if "ep4" in t
        )
    assert mk._slots_tile(_mk_config(cap=2048, world=8), 64)["ep4"] == "plain"
    monkeypatch.setenv("AITER_EP16_EPLB", "1")
    assert mk.compact_variants(_mk_config(cap=4096, world=16))[-1][2]["ep4"] == "plain"
    monkeypatch.delenv("AITER_EP16_EPLB")

    good_tile = {"tile_n": 256, "tile_k": 128, "tile_n2": 512, "tile_k2": 128}
    bad_w1 = {"tile_n": 256, "tile_k": 64, "tile_n2": 512, "tile_k2": 128}
    bad_w2 = {"tile_n": 256, "tile_k": 128, "tile_n2": 512, "tile_k2": 64}
    assert mk._reads_placed(good_tile, cfg_ep4) is True
    assert mk._reads_placed(bad_w1, cfg_ep4) is False
    assert mk._reads_placed(bad_w2, cfg_ep4) is False
    assert mk._reads_placed(bad_w1, unplaced_cfg) is True

    monkeypatch.setenv("AITER_MOE_LOC", "1")
    assert "AITER_MOE_LOC" in s1f_ctl.iod_placement_reason()
    assert mk._is_grouped_iod() is False
    assert mk._slots_tile(cfg_ep4, 128)["ep4"] == "iod"
    assert s1f_ctl._s1f_expected_placement(cfg_ep4)[0] > 0

    monkeypatch.setenv("AITER_MOE_LOC", "0")
    monkeypatch.setenv("AITER_IOD_PLACE", "0")
    assert s1f_ctl.iod_placement_reason() is None
    assert mk._reads_placed(good_tile, cfg_ep4) is False
    assert mk._dsv_ep4(cfg_ep4) is False

    monkeypatch.setenv("AITER_IOD_PLACE", "1")
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    assert s1f_ctl.iod_placement_reason() is None


def test_cloc_gemm_queue_with_shared_experts_covers_every_item_once(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.megakernel import protocol

    assert protocol.cloc_layout(512, 64, 144) == (9, 18, 148)
    assert protocol.cloc_layout(512, 64, 0) == (9, 0, 220)
    assert protocol.cloc_layout(256, 128, 120) == (17, 15, 0)
    assert protocol.cloc_layout(256, 128, 112) == (17, 14, 4)

    class _I32(int):
        def __new__(cls, v):
            return super().__new__(cls, int(v))

        def __add__(self, o):
            return _I32(int(self) + int(o))

        def __sub__(self, o):
            return _I32(int(self) - int(o))

        def __mul__(self, o):
            return _I32(int(self) * int(o))

        def __floordiv__(self, o):
            return _I32(int(self) // int(o))

        def __rshift__(self, o):
            return _I32(int(self) >> int(o))

        def __lshift__(self, o):
            return _I32(int(self) << int(o))

        def __and__(self, o):
            return _I32(int(self) & int(o))

        def __or__(self, o):
            return _I32(int(self) | int(o))

        def __lt__(self, o):
            return _I32(int(self) < int(o))

        def __le__(self, o):
            return _I32(int(self) <= int(o))

        def __gt__(self, o):
            return _I32(int(self) > int(o))

        def __ge__(self, o):
            return _I32(int(self) >= int(o))

        def __eq__(self, o):
            return _I32(int(self) == int(o))

        def __ne__(self, o):
            return _I32(int(self) != int(o))

        def select(self, a, b):
            return _I32(a if int(self) else b)

    lds = {}
    q_heads = {}
    seen_initial = {}
    rot_box = [0]

    def fake_atomic(_rsrc, off, val, _scope):
        k = int(off)
        old = q_heads.get(k, 0)
        q_heads[k] = old + int(val)
        return _I32(old)

    def fake_store_lds(addr, val):
        lds[int(addr)] = int(val)

    def fake_load_lds(addr):
        return _I32(lds.get(int(addr), 0))

    class _StopAfterInit(Exception):
        pass

    def fake_g1(*args):
        raise _StopAfterInit()

    monkeypatch.setattr(protocol, "const_expr", bool)
    monkeypatch.setattr(
        protocol,
        "fx",
        types.SimpleNamespace(Int32=_I32, Int64=_I32, Float32=float),
    )
    monkeypatch.setattr(
        protocol,
        "comm_ops",
        types.SimpleNamespace(store_i32_lds=fake_store_lds, load_i32_lds=fake_load_lds),
    )
    monkeypatch.setattr(
        protocol,
        "rocdl",
        types.SimpleNamespace(
            s_wait_dscnt=lambda _n: None,
            s_barrier_signal=lambda _n: None,
            s_barrier_wait=lambda _n: None,
        ),
    )
    monkeypatch.setattr(protocol, "_buffer_atomic_add_ret", fake_atomic)
    monkeypatch.setattr(protocol, "_uniform", lambda x: _I32(x))
    monkeypatch.setattr(protocol, "launch_rotation", lambda: _I32(rot_box[0]))
    monkeypatch.setattr(
        protocol, "create_buffer_resource_from_addr", lambda *a, **k: None
    )

    G, P, NSH = 512, 64, 144
    NT1, NT2, N_MT = 18, 20, 14
    U = N_MT * (NT1 + NT2)
    h0 = protocol.CTL_QHEAD * 4
    h1 = protocol.CTL_QHEAD1 * 4

    init_u = {}

    def stop_while(_before, _after, *, result_names=(), result_values=()):
        init_u.update({k: int(v) for k, v in zip(result_names, result_values)})
        raise _StopAfterInit()

    monkeypatch.setitem(
        protocol.gemm_queue.__globals__, "scf_while_dispatch", stop_while
    )

    for rot in (0, 3):
        rot_box[0] = rot
        q_heads.clear()
        seen_initial.clear()
        for bid in range(G):
            lds.clear()
            kc = types.SimpleNamespace(
                COMPACT=True,
                DEFER_SC=0,
                EARLY=0,
                EPR=28,
                EPR_CH=1,
                G=G,
                GATE_P=0,
                GATE_R=0,
                H=5120,
                MT_PER_E=1,
                N1=4608,
                NT1=NT1,
                NT2=NT2,
                POLL_SL=1,
                TM=128,
                addr_ctl=_I32(0),
                alive=lambda _t: _I32(1),
                arg_a2=None,
                arg_a2_scale=None,
                arg_disp=None,
                arg_disp_scale=None,
                arg_rowmap=None,
                arg_w1=None,
                arg_w1_scale=None,
                arg_w2=None,
                arg_w2_scale=None,
                bc=_I32(0),
                bid=_I32(bid),
                loc1=(),
                loc2=(),
                f32_swiglu_limit=0.0,
                g1_task=fake_g1,
                g2_task=fake_g1,
                g1h_task=fake_g1,
                g2h_task=fake_g1,
                f32_situ_beta=0.0,
                f32_situ_linear_beta=0.0,
                gen=_I32(1),
                i32_rows=_I32(128),
                is_t0=True,
                lane=_I32(0),
                lds_end=_I32(1024),
                lds_rows=_I32(2048),
                meta1_holder=[None],
                meta2_holder=[None],
                par=_I32(0),
                ready1_holder=[None],
                ready2_holder=[None],
                rsrc_ctl=None,
                rsrc_actl=None,
                spin_end=lambda: _I32(0),
                spin_fail=lambda _s: None,
                wait_gate=lambda *a: None,
                STREAM=True,
                npes=16,
                SPLIT=False,
                HALF=False,
                SLOT_DECODE=False,
                P=P,
                SUB=1,
                TILE_CAP=32,
                is_prod=(1 <= bid <= P),
                peer_va=lambda _r, _o: _I32(0),
                rank=_I32(0),
                FLAG_OFF=0,
                addr_tsrc=_I32(0),
                SF=0,
                XQ=0,
                CLOC=1,
                SE=1,
                SH_CTAS=NSH,
                SLOC=0,
                G2E=0,
                X1S=0,
                R1S=4,
                R2S=4,
                GM1=8,
                GM2=8,
                PHASE=False,
                COPY_OK=False,
            )
            init_u.clear()
            try:
                protocol.gemm_queue(kc, _I32(N_MT))
                raise AssertionError("expected scf_while_dispatch stop")
            except _StopAfterInit:
                seen_initial[bid] = (dict(lds), init_u["u"])

        # Every dynamic CTA (bid < 72 or bid >= 368) claimed from domain heads
        # (starting at GD=148), never hitting SHQ (which would write SQ-NSH).
        dyn_bids = [b for b in range(G) if b < 72 or b >= G - NSH]
        stat_bids = [b for b in range(G) if 72 <= b < G - NSH]
        assert len(dyn_bids) == 72 + NSH and len(stat_bids) == 296
        assert set(q_heads) == {h0, h1}
        assert q_heads[h0] + q_heads[h1] == len(dyn_bids)
        ll0 = N_MT * (NT1 // 2 + NT2 // 2)
        assert ll0 == 266
        all_items = [seen_initial[b][1] for b in range(G)]
        # All 512 CTAs get 512 distinct in-range items (296 static + 216 dynamic).
        assert len(set(all_items)) == G
        assert all(0 <= i < U for i in all_items)
        # Static CTAs bijectively cover [0, 148) on domain 0 and [266, 414) on domain 1.
        stat_items = {seen_initial[b][1] for b in stat_bids}
        assert stat_items == set(range(148)) | set(range(ll0, ll0 + 148))
        assert all(not seen_initial[b][0] for b in stat_bids)
        # Dynamic CTAs (producers + shared CTAs) claim strictly at w >= GD=148.
        dyn_items = [seen_initial[b][1] for b in dyn_bids]
        assert all(
            list(seen_initial[b][0].values()) == [seen_initial[b][1]] for b in dyn_bids
        )
        for item in dyn_items:
            w = item if item < ll0 else item - ll0
            assert 148 <= w < ll0
