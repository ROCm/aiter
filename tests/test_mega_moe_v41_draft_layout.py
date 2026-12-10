# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-V4.1-Flash DSpark draft MoE (128 experts, topk 3): its EP8 layout (16 experts a rank) on the fused
routes, and the BF16 return of every default route -- no GPU needed.

By default (combine_wire "auto" or "bf16") the EP8 layout keeps main's routes: calls up to 1024 rows a rank take the
small-input route (SMALL_M_LAYOUT_MAX_MTPR), larger ones the staged route, and no large-input kernel is built, so every
route returns BF16 rows. Only combine_wire="fp8" opts in to the large-input kernel (LARGE_M_FP8_OPT_IN_LAYOUTS), with
A4W4 at the capacities from 2048 (never with A8W4, LARGE_M_LAYOUT_QUANTS, nor at 1024): calls above 1024 rows then take
it, with the 48-expert EP8 V4.1-Flash large-input tune and FP8 combine rows (the output is BF16). The small-input
configs are the 48-expert EP8 tune with a BF16 GEMM2 return on every rank (BF16_RETURN_LAYOUTS), and the staged
route's p2p_quant "auto" resolves to "none" at every capacity. The draft MoE on 1, 2 or 4 ranks (128 / 64 / 32 experts
a rank) has no fused route; its staged route returns BF16 rows the same way. The target-model layouts keep their
returns. The multi-GPU check (8 ranks: the return format of each route's configs, a hot-expert small-input call with
no rank sending FP8 rows and, under combine_wire="fp8", a large-input call, each against the fp32 reference) is
op_tests/multigpu_tests/test_mega_moe_v2.py --suite ci.
"""

import types
from contextlib import contextmanager
from dataclasses import fields, replace
from unittest import mock

import pytest

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")

import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
    FUSED_TOKEN_BUCKETS,
    LARGE_M_MIN_TOKENS,
    LARGE_M_MTPRS,
    P2P_FP8_MIN_MTPR,
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    ROUTE_STAGED,
    SMALL_M_MAX_MTPR,
    TOKEN_BUCKETS,
    build_mega_moe_bundle_plan,
    default_small_m_mtprs,
    fused_layout_supported,
    large_m_buckets,
    large_m_layout_mtpr,
    large_m_runtime_knobs,
    select_fused_config,
    select_mega_moe_config,
    small_m_max_mtpr,
    small_m_route_max_tokens,
)

DRAFT = {
    "arch": "gfx950:sramecc+:xnack-",
    "world_size": 8,
    "model_dim": 5120,
    "inter_dim": 2304,
    "experts": 128,
    "topk": 3,
    "quant": "a8w4",
    "swiglu_limit": 10.0,
}
DRAFT_SHAPE = {
    "world_size": 8,
    "experts_per_rank": 16,
    "model_dim": 5120,
    "inter_dim": 2304,
}
V41_FLASH_EP8_SHAPE = dict(DRAFT_SHAPE, experts_per_rank=48)
SMALL_MTPRS = (256, 512)
DRAFT_SMALL_MAX = 1024
# The draft MoE (128 experts) on 4 ranks: the EP8 layout's routes, with the EP4 target tune.
DRAFT_EP4 = dict(DRAFT, world_size=4)
DRAFT_EP4_SHAPE = dict(DRAFT_SHAPE, world_size=4, experts_per_rank=32)
# The draft MoE on 1 and 2 ranks: staged route only.
STAGED_DRAFT_SHAPES = [
    dict(DRAFT_SHAPE, world_size=world, experts_per_rank=128 // world)
    for world in (1, 2)
]
# The target model (384 experts) on 8, 4 and 2 ranks, V4-Pro, and V4.1-Flash EP8 with EPLB redundant experts.
TARGET_SHAPES = [
    {},
    V41_FLASH_EP8_SHAPE,
    dict(V41_FLASH_EP8_SHAPE, world_size=4, experts_per_rank=96),
    dict(V41_FLASH_EP8_SHAPE, world_size=2, experts_per_rank=192),
    dict(V41_FLASH_EP8_SHAPE, experts_per_rank=49),
]


def _buckets(mtpr):
    return [b for b in FUSED_TOKEN_BUCKETS if b <= mtpr]


@contextmanager
def _without_ep8_table():
    # ... and without the 48-expert layout's A8W4 decode knobs (the 512 bucket, the 256 bucket of the 512-token
    # runtime), which the draft layout does not take either.
    table = cfg._V41_FLASH_EP8_SMALL_KNOBS
    decode = (
        cfg._tune_v41_flash_ep8_a8w4_small,
        cfg._tune_v41_flash_ep8_small_256_of_512,
        cfg._tune_v41_flash_ep8_small_512,
    )
    cfg._V41_FLASH_EP8_SMALL_KNOBS = {}
    cfg._tune_v41_flash_ep8_a8w4_small = lambda config, *_: config
    cfg._tune_v41_flash_ep8_small_256_of_512 = lambda config, *_: config
    cfg._tune_v41_flash_ep8_small_512 = lambda config, *_: config
    cfg._fused_config.cache_clear()
    try:
        yield
    finally:
        cfg._V41_FLASH_EP8_SMALL_KNOBS = table
        (
            cfg._tune_v41_flash_ep8_a8w4_small,
            cfg._tune_v41_flash_ep8_small_256_of_512,
            cfg._tune_v41_flash_ep8_small_512,
        ) = decode
        cfg._fused_config.cache_clear()


def test_layout_gate():
    assert fused_layout_supported(**DRAFT)
    assert fused_layout_supported(**DRAFT_EP4)
    for field, value in (
        ("experts", 136),
        ("topk", 4),
        ("world_size", 2),
        ("model_dim", 7168),
    ):
        assert not fused_layout_supported(**{**DRAFT, field: value}), field
        assert not fused_layout_supported(**{**DRAFT_EP4, field: value}), field


def test_ep4_draft_takes_the_ep4_tune():
    """The EP4 draft layout: the EP4 target tune with BF16 rows, the 1024 bucket the 512 bucket's; no large-input
    capacity."""
    for quant in ("a8w4", "a4w4"):
        for mtpr in (256, 512, 1024):
            for bucket in _buckets(mtpr):
                config = select_fused_config(
                    bucket, mtpr, quant=quant, **DRAFT_EP4_SHAPE
                )
                assert (
                    config.fused_stage1.bf16_rows_always and config.p2p_quant == "none"
                )
                # The EP4 tune's launch protocol (_tune_v41_flash_ep4_small).
                k1 = config.fused_stage1
                assert (k1.direct_done, k1.tok_counters, k1.bf16_head_tokens) == (
                    8,
                    True,
                    4,
                )
    assert small_m_max_mtpr(**DRAFT_EP4_SHAPE) == DRAFT_SMALL_MAX
    for mtpr in LARGE_M_MTPRS:
        assert not large_m_layout_mtpr(mtpr, **DRAFT_EP4_SHAPE)


def test_large_m_capacities():
    """By default ("auto" / "bf16") the draft layout builds no large-input kernel at any capacity, as on main, and
    select_fused_config has no config above its 1024-row small-input runtime. combine_wire="fp8" opts in: the A4W4
    large-input kernel at the large-input capacities its small-input runtimes do not reach (from 2048), as the
    48-expert layout of the same dims; not at 1024 and never with A8W4 (LARGE_M_LAYOUT_QUANTS: not measured). Its
    configs send FP8 combine rows (the output is BF16). The 48-expert layout ignores the wire.
    """
    assert cfg.V41_FLASH_EP8_DRAFT_LAYOUT not in cfg.SMALL_M_ONLY_LAYOUTS
    assert cfg.LARGE_M_LAYOUT_QUANTS == {cfg.V41_FLASH_EP8_DRAFT_LAYOUT: ("a4w4",)}
    assert cfg.LARGE_M_FP8_OPT_IN_LAYOUTS == {cfg.V41_FLASH_EP8_DRAFT_LAYOUT}
    for mtpr in LARGE_M_MTPRS:
        above = mtpr > DRAFT_SMALL_MAX
        for quant in ("a8w4", "a4w4"):
            assert not large_m_layout_mtpr(mtpr, quant=quant, **DRAFT_SHAPE)
            for wire in DEFAULT_WIRES:
                assert not large_m_layout_mtpr(
                    mtpr, quant=quant, combine_wire=wire, **DRAFT_SHAPE
                )
            for wire in WIRES:
                assert large_m_layout_mtpr(
                    mtpr, quant=quant, combine_wire=wire, **V41_FLASH_EP8_SHAPE
                )
        assert (
            large_m_layout_mtpr(mtpr, quant="a4w4", combine_wire="fp8", **DRAFT_SHAPE)
            == above
        )
        assert not large_m_layout_mtpr(
            mtpr, quant="a8w4", combine_wire="fp8", **DRAFT_SHAPE
        )
        if above:
            large = select_fused_config(
                1, mtpr, quant="a4w4", combine_wire="fp8", **DRAFT_SHAPE
            )
            assert large.p2p_quant == "fp8_blockwise_1x32", mtpr
            assert not large.fused_stage1.bf16_rows_always, mtpr
            for quant, wire in [("a8w4", "fp8")] + [
                (q, w) for q in ("a8w4", "a4w4") for w in DEFAULT_WIRES
            ]:
                with pytest.raises(ValueError):
                    select_fused_config(
                        1, mtpr, quant=quant, combine_wire=wire, **DRAFT_SHAPE
                    )
            with pytest.raises(ValueError):
                select_fused_config(1, mtpr, quant="a4w4", **DRAFT_SHAPE)
        else:
            for quant in ("a8w4", "a4w4"):
                for wire in WIRES:
                    small = select_fused_config(
                        1, mtpr, quant=quant, combine_wire=wire, **DRAFT_SHAPE
                    )
                    assert small.p2p_quant == "none"
                    assert small.fused_stage1.bf16_rows_always
    for quant in ("a8w4", "a4w4"):
        for wire in WIRES:
            assert not large_m_layout_mtpr(
                512, quant=quant, combine_wire=wire, **DRAFT_SHAPE
            )
            assert not large_m_layout_mtpr(
                512, quant=quant, combine_wire=wire, **V41_FLASH_EP8_SHAPE
            )


@pytest.mark.parametrize("mtpr", [m for m in LARGE_M_MTPRS if m > DRAFT_SMALL_MAX])
def test_large_m_configs_are_the_ep8_tune(mtpr):
    """Under combine_wire="fp8", every bucket an A4W4 large-input runtime launches: the 48-expert EP8 V4.1-Flash
    large-input config, knob for knob (_DRAFT_LARGE_TUNE_LAYOUTS), so the buckets of a capacity share one runtime
    (large_m_runtime_knobs).
    """
    knobs = set()
    for bucket in large_m_buckets(mtpr):
        draft = select_fused_config(
            bucket, mtpr, quant="a4w4", combine_wire="fp8", **DRAFT_SHAPE
        )
        target = select_fused_config(bucket, mtpr, quant="a4w4", **V41_FLASH_EP8_SHAPE)
        assert draft == target, bucket
        knobs.add(large_m_runtime_knobs(draft))
    assert len(knobs) == 1


def _instance_plan(mtpr, quant, wire):
    """The bundle plan of a routed draft MegaMoEV2 (the layout's default small-input runtimes) built with ``wire``."""
    small = cfg.instance_small_m_mtprs(None, True, **DRAFT_SHAPE)
    large = large_m_layout_mtpr(mtpr, quant=quant, combine_wire=wire, **DRAFT_SHAPE)
    plan = build_mega_moe_bundle_plan(
        mtpr,
        a_dtype="fp4" if quant == "a4w4" else "fp8",
        small_m_mtprs=small,
        large_m=large and wire != "bf16",
        **DRAFT_SHAPE,
    )
    return plan


@pytest.mark.parametrize("quant", ["a4w4", "a8w4"])
@pytest.mark.parametrize("wire", DEFAULT_WIRES)
def test_default_wire_keeps_mains_routes(wire, quant):
    """The default: at every capacity (128..32768) and for every max_tokens 0..capacity, a routed draft instance takes
    main's route -- the small-input runtime of the smallest capacity that holds the call (up to 1024 rows a rank),
    staged above -- with no large-input kernel and no large-input config. So every route returns BF16 rows (the
    staged and small-input returns are pinned below)."""
    for mtpr in CAPACITIES:
        plan = _instance_plan(mtpr, quant, wire)
        assert not plan.large_m, mtpr
        top = max(plan.small_m_mtprs, default=0)
        assert top <= DRAFT_SMALL_MAX
        for max_tokens in range(mtpr + 1):
            if max_tokens <= top:
                capacity = min(m for m in plan.small_m_mtprs if m >= max_tokens)
                expected = (ROUTE_SMALL_M, capacity)
            else:
                expected = (ROUTE_STAGED, mtpr)
            assert plan.route_for(max_tokens) == expected, (mtpr, max_tokens)
        if mtpr > DRAFT_SMALL_MAX:
            for tokens in (1, mtpr):
                with pytest.raises(ValueError):
                    select_fused_config(
                        tokens, mtpr, quant=quant, combine_wire=wire, **DRAFT_SHAPE
                    )


@pytest.mark.parametrize("quant", ["a4w4", "a8w4"])
def test_fp8_wire_opts_in_the_large_route(quant):
    """combine_wire="fp8": with A4W4 every capacity from 2048 builds the large-input kernel and routes every call
    above 1024 rows a rank to it (FP8 combine rows), the calls up to 1024 to the small-input runtimes. The 1024 and
    smaller capacities, and A8W4 at every capacity, keep the default routes."""
    assert {m for m in LARGE_M_MTPRS if m > DRAFT_SMALL_MAX} == set(CAPACITIES) - {
        m for m in CAPACITIES if m <= DRAFT_SMALL_MAX
    }
    for mtpr in CAPACITIES:
        plan = _instance_plan(mtpr, quant, "fp8")
        large = quant == "a4w4" and mtpr > DRAFT_SMALL_MAX
        assert plan.large_m == large, mtpr
        top = max(plan.small_m_mtprs, default=0)
        for max_tokens in range(mtpr + 1):
            if max_tokens <= top:
                capacity = min(m for m in plan.small_m_mtprs if m >= max_tokens)
                expected = (ROUTE_SMALL_M, capacity)
            elif large:
                expected = (ROUTE_LARGE_M, mtpr)
            else:
                expected = (ROUTE_STAGED, mtpr)
            assert plan.route_for(max_tokens) == expected, (mtpr, max_tokens)
        if large:
            config = select_fused_config(
                mtpr, mtpr, quant=quant, combine_wire="fp8", **DRAFT_SHAPE
            )
            assert config.p2p_quant == "fp8_blockwise_1x32"


def test_small_m_max_mtpr():
    """The draft layout's small-input route reaches 1024 rows a rank; every other layout keeps SMALL_M_MAX_MTPR."""
    assert small_m_max_mtpr(**DRAFT_SHAPE) == DRAFT_SMALL_MAX == 1024
    assert default_small_m_mtprs(**DRAFT_SHAPE) == (256, 512, 1024)
    for shape in [s for s in TARGET_SHAPES if s] + STAGED_DRAFT_SHAPES:
        assert small_m_max_mtpr(**shape) == SMALL_M_MAX_MTPR, shape
        assert default_small_m_mtprs(**shape) == (256, 512), shape
    assert small_m_max_mtpr(8, 48, 7168, 3072) == SMALL_M_MAX_MTPR
    # The other small-input-only layout (MiniMax-M3.1 EP4) stays at 512.
    assert small_m_max_mtpr(*cfg.M31_EP4_LAYOUT) == SMALL_M_MAX_MTPR
    with pytest.raises(ValueError):
        cfg.small_m_mtprs_for(1024, (256, 512, 1024))
    assert cfg.small_m_mtprs_for(1024, (256, 512, 1024), max_mtpr=1024) == (
        256,
        512,
        1024,
    )


def test_instance_small_m_mtprs():
    """The one default MegaMoEV2 and MegaV2Spec both build: pinned capacities win, routed takes the layout's
    default (up to 1024 on the draft layout), unrouted builds none."""
    draft = tuple(DRAFT_SHAPE.values())
    assert cfg.instance_small_m_mtprs(None, True, **DRAFT_SHAPE) == (256, 512, 1024)
    assert cfg.instance_small_m_mtprs(None, False, **DRAFT_SHAPE) == ()
    assert cfg.instance_small_m_mtprs([256], True, *draft) == (256,)
    assert cfg.instance_small_m_mtprs((), True, *draft) == ()
    for shape in [s for s in TARGET_SHAPES if s] + STAGED_DRAFT_SHAPES:
        assert cfg.instance_small_m_mtprs(None, True, **shape) == (256, 512), shape


@pytest.mark.parametrize("mtpr", [b for b in TOKEN_BUCKETS if b >= 16])
@pytest.mark.parametrize("small", [(256, 512), (256, 512, 1024)], ids=["s512", "s1024"])
@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("quant", ["a4w4", "a8w4"])
def test_route_for_every_max_tokens(mtpr, small, wire, quant):
    """As MegaMoEV2 builds it: the small-input route up to 1024 rows a rank (and its runtimes' capacity); above, the
    staged route by default ("auto" / "bf16", as on main), and the A4W4 large-input route at a large-input capacity
    from 2048 only under combine_wire="fp8" (A8W4 stays staged under every wire).
    """
    a_dtype = "fp4" if quant == "a4w4" else "fp8"
    has_large = large_m_layout_mtpr(mtpr, quant=quant, combine_wire=wire, **DRAFT_SHAPE)
    plan = build_mega_moe_bundle_plan(
        mtpr, a_dtype=a_dtype, small_m_mtprs=small, large_m=has_large, **DRAFT_SHAPE
    )
    assert plan.large_m == has_large
    assert has_large == (
        wire == "fp8"
        and quant == "a4w4"
        and mtpr in LARGE_M_MTPRS
        and mtpr > DRAFT_SMALL_MAX
    )
    limit = small_m_route_max_tokens(mtpr, tuple(DRAFT_SHAPE.values()), a_dtype)
    assert plan.small_m_max_tokens == limit
    # Every instance keeps the small-input runtimes up to 1024 rows.
    assert limit == DRAFT_SMALL_MAX
    probes = {0, 1, 3, 255, 256, 257, 511, 512, 513, 520, 767, 768, 1023, 1024}
    probes |= {1025, LARGE_M_MIN_TOKENS, limit, limit + 1, mtpr - 1, mtpr}
    for max_tokens in sorted(probes):
        if not 0 <= max_tokens <= mtpr:
            continue
        route, capacity = plan.route_for(max_tokens)
        small_ok = max_tokens <= max(plan.small_m_mtprs)
        if small_ok and (max_tokens <= limit or not has_large):
            assert route == ROUTE_SMALL_M, max_tokens
            assert capacity == min(m for m in plan.small_m_mtprs if m >= max_tokens)
        elif has_large:
            assert (route, capacity) == (ROUTE_LARGE_M, mtpr), max_tokens
        else:
            assert route == ROUTE_STAGED, max_tokens


def test_small_m_1024_configs():
    """The 1024-token runtime: buckets up to 512 run the 512-token runtime's configs, the 1024 bucket the 512 bucket's
    (one launch protocol, BF16 rows on every rank)."""
    for bucket in _buckets(1024):
        config = select_fused_config(bucket, 1024, **DRAFT_SHAPE)
        ref = select_fused_config(min(bucket, 512), 512, **DRAFT_SHAPE)
        assert config == ref, bucket
        assert config.fused_stage1.bf16_rows_always and config.p2p_quant == "none"
    for quant in ("a8w4", "a4w4"):
        assert select_fused_config(
            1024, 1024, quant=quant, **DRAFT_SHAPE
        ) == select_fused_config(512, 512, quant=quant, **DRAFT_SHAPE)


@pytest.mark.parametrize("mtpr", SMALL_MTPRS)
def test_small_m_configs_are_the_ep8_tune_with_bf16_rows(mtpr):
    """Each bucket: the 48-expert EP8 tune (without its per-bucket table) with every rank returning BF16 rows."""
    with _without_ep8_table():
        base = {
            b: select_fused_config(b, mtpr, **V41_FLASH_EP8_SHAPE)
            for b in _buckets(mtpr)
        }
    for bucket in _buckets(mtpr):
        draft = select_fused_config(bucket, mtpr, **DRAFT_SHAPE)
        ref = base[bucket]
        k1 = replace(ref.fused_stage1, bf16_rows_always=True)
        assert draft.stage1 == ref.stage1, bucket
        assert draft.stage2 == ref.stage2, bucket
        assert draft.p2p_quant == ref.p2p_quant, bucket
        assert draft.fused_stage2 == ref.fused_stage2, bucket
        assert draft.fused_stage1 == k1, bucket


@pytest.mark.parametrize("mtpr", SMALL_MTPRS)
def test_small_m_buckets_share_one_protocol(mtpr):
    protocols = set()
    for bucket in _buckets(mtpr):
        k = select_fused_config(bucket, mtpr, **DRAFT_SHAPE).fused_stage1
        assert k.bf16_rows_always, bucket
        assert k.en_order == 0, bucket
        protocols.add(
            (
                k.dedup_rows,
                bool(k.direct_done),
                k.tok_counters,
                k.bf16_head_tokens,
                k.bf16_rows_always,
            )
        )
    assert len(protocols) == 1


@pytest.mark.parametrize("mtpr", [b for b in TOKEN_BUCKETS if b >= 16])
def test_staged_route_returns_bf16_at_every_capacity(mtpr):
    """The draft layout's staged route sends BF16 rows back (p2p_quant "none") for every bucket of every
    capacity, also from P2P_FP8_MIN_MTPR on, where "auto" picks FP8 rows for other layouts; the 48-expert layout
    keeps them."""
    plan = build_mega_moe_bundle_plan(mtpr, **DRAFT_SHAPE)
    assert {entry.config.p2p_quant for entry in plan.entries} == {"none"}
    assert {key.p2p_quant for key in plan.stage2_variants} == {"none"}
    assert not any(entry.config.stage2.aligned_pair for entry in plan.entries)
    main = build_mega_moe_bundle_plan(mtpr, **V41_FLASH_EP8_SHAPE)
    expect = "fp8_blockwise_1x32" if mtpr >= P2P_FP8_MIN_MTPR else "none"
    assert {entry.config.p2p_quant for entry in main.entries} == {expect}
    for entry, main_entry in zip(plan.entries, main.entries):
        bucket = entry.token_bucket
        # Only the return format (and the FP8-only aligned-pair Stage2 it rules out) differs from the base config
        # of the same dims: the draft layout has no staged tune of its own.
        base = select_mega_moe_config(bucket, mtpr, p2p_quant="none", **DRAFT_SHAPE)
        assert entry.config == base, bucket
        assert main_entry.token_bucket == bucket


def test_staged_route_explicit_p2p_quant_kept():
    """Only "auto" resolves to BF16 rows: an explicit p2p_quant is the caller's."""
    config = select_mega_moe_config(
        64, 16384, p2p_quant="fp8_blockwise_1x32", **DRAFT_SHAPE
    )
    assert config.p2p_quant == "fp8_blockwise_1x32"


@pytest.mark.parametrize("mtpr", SMALL_MTPRS)
def test_other_layouts_keep_their_returns(mtpr):
    """bf16_rows_always and the BF16 staged return are the draft layout's: every other fused layout keeps the
    rows-received choice and the "auto" staged return."""
    assert cfg.BF16_RETURN_LAYOUTS == frozenset(
        {
            (8, 16, 5120, 2304),
            (4, 32, 5120, 2304),
            (2, 64, 5120, 2304),
            (1, 128, 5120, 2304),
        }
    )
    for shape in TARGET_SHAPES:
        for bucket in _buckets(mtpr):
            assert not select_fused_config(
                bucket, mtpr, **shape
            ).fused_stage1.bf16_rows_always
        for big in (1024, 16384):
            assert (
                select_mega_moe_config(64, big, **shape).p2p_quant
                == "fp8_blockwise_1x32"
            )


@pytest.mark.parametrize(
    "shape", STAGED_DRAFT_SHAPES, ids=lambda s: f"ep{s['world_size']}"
)
def test_staged_draft_layouts_have_no_fused_route(shape):
    layout = dict(DRAFT, world_size=shape["world_size"])
    assert not fused_layout_supported(**layout)
    for mtpr in (256, 512, 16384):
        plan = build_mega_moe_bundle_plan(mtpr, **shape)
        assert plan.small_m_mtprs == () and not plan.large_m
        assert plan.route_for(min(10, mtpr))[0] == ROUTE_STAGED


@pytest.mark.parametrize(
    "shape", STAGED_DRAFT_SHAPES, ids=lambda s: f"ep{s['world_size']}"
)
@pytest.mark.parametrize("mtpr", [b for b in TOKEN_BUCKETS if b >= 16])
def test_staged_draft_layouts_return_bf16_at_every_capacity(shape, mtpr):
    """The draft MoE on 1 / 2 / 4 ranks (the DEP4 / DEP2 draft instance has a 16384-token capacity, where "auto"
    picked FP8 rows) returns BF16 rows on its staged route; only the return format and the FP8-only aligned-pair
    Stage2 differ from what "auto" picked before."""
    plan = build_mega_moe_bundle_plan(mtpr, **shape)
    assert {entry.config.p2p_quant for entry in plan.entries} == {"none"}
    assert {key.p2p_quant for key in plan.stage2_variants} == {"none"}
    assert not any(entry.config.stage2.aligned_pair for entry in plan.entries)
    for entry in plan.entries:
        bucket = entry.token_bucket
        assert entry.config == select_mega_moe_config(
            bucket, mtpr, p2p_quant="none", **shape
        ), bucket
        fp8 = select_mega_moe_config(
            bucket, mtpr, p2p_quant="fp8_blockwise_1x32", **shape
        )
        assert entry.config.stage1 == fp8.stage1, bucket
        if not fp8.stage2.aligned_pair:
            assert entry.config.stage2 == fp8.stage2, bucket
        # An explicit p2p_quant is the caller's.
        assert fp8.p2p_quant == "fp8_blockwise_1x32"


def test_knob_defaults_off():
    k = {f.name: f.default for f in fields(cfg.FusedStage1Knobs)}
    assert k["bf16_rows_always"] is False
    assert "fp8_rows_always" not in k


@pytest.mark.parametrize("mtpr", SMALL_MTPRS + (DRAFT_SMALL_MAX,))
def test_direct_fixed_slot(mtpr):
    """The small-input kernel dispatches the draft layout into fixed slots, as the 48-expert one."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
        _use_direct_fixed_slot,
    )

    cap = 8 * mtpr
    assert _use_direct_fixed_slot(8, 16, mtpr, cap, 32)
    assert _use_direct_fixed_slot(8, 48, mtpr, cap, 32)
    assert not _use_direct_fixed_slot(8, 17, mtpr, cap, 32)


class _Stop(Exception):
    """Ends a constructor at the decision under test, before it allocates."""


def _mega_modules():
    """mega_moe_v2 and mega_moe_large_m, importable on a CPU host (mori's stand-in where mori is not installed)."""
    from mori_stand_in import install_mori_stand_in

    install_mori_stand_in()
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_large_m, mega_moe_v2

    return mega_moe_v2, mega_moe_large_m


@pytest.mark.parametrize("wire", WIRES)
def test_megamoev2_asks_with_its_combine_wire(wire):
    """MegaMoEV2 hands its own combine_wire to the one decision site, so only an instance built with "fp8" gets
    the draft's large-input kernel."""
    v2, _ = _mega_modules()
    seen = []

    def decide(*args, **kwargs):
        seen.append(kwargs)
        raise _Stop

    props = types.SimpleNamespace(multi_processor_count=256)
    with mock.patch.object(v2, "large_m_layout_mtpr", decide), mock.patch.object(
        v2, "get_gfx_runtime", return_value=DRAFT["arch"]
    ), mock.patch.object(
        v2.torch.cuda, "get_device_properties", return_value=props
    ), pytest.raises(
        _Stop
    ):
        v2.MegaMoEV2(
            rank=0,
            world_size=8,
            model_dim=5120,
            inter_dim=2304,
            experts=128,
            topk=3,
            quant="a4w4",
            w1=None,
            w1_scale=None,
            w2=None,
            w2_scale=None,
            max_tok_per_rank=8192,
            swiglu_limit=10.0,
            routed=True,
            combine_wire=wire,
        )
    assert len(seen) == 1
    assert seen[0]["combine_wire"] == wire and seen[0]["quant"] == "a4w4"


@pytest.mark.parametrize("mtpr", [m for m in LARGE_M_MTPRS if m > DRAFT_SMALL_MAX])
def test_large_runtime_is_the_fp8_wire(mtpr):
    """LargeMRuntime sends FP8 combine rows, so it asks as the combine_wire="fp8" instance: its config look-ups
    (indexed_payload, ends_all_ranks, _config_for) return the draft's opt-in large-input configs, which the default
    wire refuses, and its constructor guard accepts the A4W4 draft from 2048."""
    _, lm = _mega_modules()
    shape = {"world_size": 8, "model_dim": 5120, "inter_dim": 2304, "experts": 128}
    fp8 = select_fused_config(1, mtpr, quant="a4w4", combine_wire="fp8", **DRAFT_SHAPE)
    assert lm.LargeMRuntime.indexed_payload(
        max_tok_per_rank=mtpr, a_dtype="fp4", **shape
    ) == (fp8.fused_stage1.dedup_rows)
    assert lm.LargeMRuntime.ends_all_ranks(
        max_tok_per_rank=mtpr, topk=3, a_dtype="fp4", **shape
    ) == (not fp8.fused_stage2.comb_tok_wait)
    runtime = object.__new__(lm.LargeMRuntime)
    runtime.mtpr, runtime.world_size, runtime.epr = mtpr, 8, 16
    runtime.model_dim, runtime.inter_dim, runtime._a_dtype = 5120, 2304, "fp4"
    for tokens in (1, LARGE_M_MIN_TOKENS, mtpr):
        assert runtime._config_for(tokens) == select_fused_config(
            tokens, mtpr, quant="a4w4", combine_wire="fp8", **DRAFT_SHAPE
        )
    real, seen = lm.large_m_layout_mtpr, []

    def decide(*args, **kwargs):
        seen.append(kwargs)
        assert real(*args, **kwargs)
        raise _Stop

    with mock.patch.object(
        lm, "get_gfx_runtime", return_value=DRAFT["arch"]
    ), mock.patch.object(lm, "large_m_layout_mtpr", decide), pytest.raises(_Stop):
        lm.LargeMRuntime(
            rank=0,
            topk=3,
            quant="a4w4",
            w1=None,
            w1_scale=None,
            w2=None,
            w2_scale=None,
            max_tok_per_rank=mtpr,
            swiglu_limit=10.0,
            **shape,
        )
    assert len(seen) == 1 and seen[0]["combine_wire"] == "fp8"


@pytest.mark.parametrize("quant, mtpr", [("a4w4", 1024), ("a8w4", 8192)])
def test_large_runtime_refuses_the_draft_outside_the_opt_in(quant, mtpr):
    """The draft at its 1024 capacity or with A8W4 has no large-input kernel under any wire: the guard refuses and
    says the route is opt-in."""
    _, lm = _mega_modules()
    with mock.patch.object(
        lm, "get_gfx_runtime", return_value=DRAFT["arch"]
    ), pytest.raises(ValueError, match="opt-in"):
        lm.LargeMRuntime(
            rank=0,
            world_size=8,
            model_dim=5120,
            inter_dim=2304,
            experts=128,
            topk=3,
            quant=quant,
            w1=None,
            w1_scale=None,
            w2=None,
            w2_scale=None,
            max_tok_per_rank=mtpr,
            swiglu_limit=10.0,
        )
