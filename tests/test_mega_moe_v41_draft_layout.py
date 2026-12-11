# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-V4.1-Flash DSpark draft MoE (128 experts, topk 3): BF16 return on every route, and its EP8 / EP4 / EP2 /
EP1 layouts (16 / 32 / 64 / 128 experts a rank) on the fused routes -- no GPU needed.

Calls up to 1024 rows a rank (SMALL_M_LAYOUT_MAX_MTPR) take the small-input route, larger ones the large-input
route, whose configs send BF16 rows (large_m_bf16_wire). Every route returns BF16 rows (BF16_RETURN_LAYOUTS): the
small-input configs are the 48-expert EP8 tune with a BF16 GEMM2 return on every rank, and the staged route's
p2p_quant "auto" resolves to "none" at every capacity. The target-model layouts keep their returns. The multi-GPU
check (8 ranks: the BF16 return of the configs, and the 1024-row small-input runtime on a hot-expert route against the fp32
reference, no rank sending FP8 rows) is op_tests/multigpu_tests/test_mega_moe_v2.py --suite ci.
"""

import types
from contextlib import contextmanager
from dataclasses import fields, replace
from unittest import mock

import pytest

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")

from mega_moe_tuned_layouts import select_tuned_config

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
# The draft MoE (128 experts) on 4 and 2 ranks: the EP8 layout's routes, with the EP4 target tune.
DRAFT_EP4 = dict(DRAFT, world_size=4)
DRAFT_EP4_SHAPE = dict(DRAFT_SHAPE, world_size=4, experts_per_rank=32)
DRAFT_EP2 = dict(DRAFT, world_size=2)
DRAFT_EP2_SHAPE = dict(DRAFT_SHAPE, world_size=2, experts_per_rank=64)
# The draft MoE on one rank (128 experts): the EP4 target tune, as on 4 and 2 ranks.
DRAFT_EP1 = dict(DRAFT, world_size=1)
DRAFT_EP1_SHAPE = dict(DRAFT_SHAPE, world_size=1, experts_per_rank=128)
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
    """Every draft layout has its tune; other experts, top-k or dims are untuned layouts on the fused routes (the
    default configs), 16 ranks are past the kernels' limit."""
    keys = ("world_size", "model_dim", "inter_dim", "experts", "topk")
    for draft in (DRAFT, DRAFT_EP4, DRAFT_EP2, DRAFT_EP1):
        assert fused_layout_supported(**draft)
        assert tuple(draft[k] for k in keys) in cfg.TUNED_LAYOUTS
        for field, value in (
            ("experts", 136),
            ("topk", 4),
            ("model_dim", 7168),
        ):
            other = {**draft, field: value}
            assert fused_layout_supported(**other), field
            assert tuple(other[k] for k in keys) not in cfg.TUNED_LAYOUTS, field
        other = {**draft, "world_size": 16}
        assert "world_size=16" in cfg.fused_limit_violation(**other)


@pytest.mark.parametrize(
    "shape",
    (DRAFT_EP4_SHAPE, DRAFT_EP2_SHAPE, DRAFT_EP1_SHAPE),
    ids=("ep4", "ep2", "ep1"),
)
def test_ep4_ep2_ep1_drafts_take_the_ep4_tune(shape):
    """The EP4, EP2 and EP1 draft layouts: the EP4 target tune with BF16 rows, the 1024 bucket the 512 bucket's; the
    large-input capacities past 1024 rows."""
    for quant in ("a8w4", "a4w4"):
        for mtpr in (256, 512, 1024):
            for bucket in _buckets(mtpr):
                config = select_tuned_config(bucket, mtpr, quant=quant, **shape)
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
    assert small_m_max_mtpr(**shape) == DRAFT_SMALL_MAX


def test_large_m_capacities_send_bf16_rows():
    """The large-input capacities past the 1024-token small-input one; every config of the layout, large-input ones
    included (large_m_bf16_wire), sends BF16 rows."""
    for shape in (DRAFT_SHAPE, DRAFT_EP4_SHAPE, DRAFT_EP2_SHAPE, DRAFT_EP1_SHAPE):
        for mtpr in LARGE_M_MTPRS:
            large = mtpr > DRAFT_SMALL_MAX
            assert large_m_layout_mtpr(mtpr, **shape) == large
            for quant in ("a8w4", "a4w4"):
                for bucket in large_m_buckets(mtpr) if large else _buckets(mtpr):
                    config = select_tuned_config(bucket, mtpr, quant=quant, **shape)
                    assert config.p2p_quant == "none", (shape, mtpr, bucket)
                    assert large or config.fused_stage1.bf16_rows_always
    for mtpr in LARGE_M_MTPRS:
        # The 48-expert layout of the same dims keeps every large-input capacity.
        assert large_m_layout_mtpr(mtpr, **V41_FLASH_EP8_SHAPE)
    assert not large_m_layout_mtpr(512, **V41_FLASH_EP8_SHAPE)


def test_ep2_draft_orders_rows_from_3072_tokens():
    """The EP2 draft's large-input kernels take the ordered schedule from cfg.EP2_DRAFT_BIG_TOKENS tokens a rank (the
    rows an expert V4.1-Flash EP2 holds at its 12288); V4.1-Flash EP2 keeps its own threshold.
    """
    ep2 = dict(DRAFT_EP2_SHAPE, experts_per_rank=192)
    for quant in ("a8w4", "a4w4"):
        for mtpr in LARGE_M_MTPRS[1:]:
            for bucket in large_m_buckets(mtpr):
                draft = select_tuned_config(
                    bucket, mtpr, quant=quant, **DRAFT_EP2_SHAPE
                )
                target = select_tuned_config(bucket, mtpr, quant=quant, **ep2)
                assert draft.fused_stage1.big_tokens == cfg.EP2_DRAFT_BIG_TOKENS
                assert target.fused_stage1.big_tokens == 12288


def test_small_m_max_mtpr():
    """The draft layout's small-input route reaches 1024 rows a rank; every other layout keeps SMALL_M_MAX_MTPR."""
    for shape in (DRAFT_SHAPE, DRAFT_EP1_SHAPE):
        assert small_m_max_mtpr(**shape) == DRAFT_SMALL_MAX == 1024
        assert default_small_m_mtprs(**shape) == (256, 512, 1024)
    for shape in [s for s in TARGET_SHAPES if s]:
        assert small_m_max_mtpr(**shape) == SMALL_M_MAX_MTPR, shape
        assert default_small_m_mtprs(**shape) == (256, 512), shape
    assert small_m_max_mtpr(8, 48, 7168, 3072) == SMALL_M_MAX_MTPR
    # MiniMax-M3.1 EP4 stays at 512.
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
    for shape in [s for s in TARGET_SHAPES if s]:
        assert cfg.instance_small_m_mtprs(None, True, **shape) == (256, 512), shape
    assert cfg.instance_small_m_mtprs(None, True, **DRAFT_EP1_SHAPE) == (256, 512, 1024)


@pytest.mark.parametrize("mtpr", [b for b in TOKEN_BUCKETS if b >= 16])
@pytest.mark.parametrize("small", [(256, 512), (256, 512, 1024)], ids=["s512", "s1024"])
def test_route_for_every_max_tokens(mtpr, small):
    """As MegaMoEV2 builds it (default_small_m_mtprs): small-input route up to 1024 rows a rank, the large-input one
    above on its capacities (past 1024 rows), staged on the others."""
    plan = build_mega_moe_bundle_plan(
        mtpr, a_dtype=a_dtype, small_m_mtprs=small, large_m=has_large, **DRAFT_SHAPE
    )
    assert plan.large_m == (mtpr > DRAFT_SMALL_MAX)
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
            assert route == (
                ROUTE_LARGE_M if plan.large_m else ROUTE_STAGED
            ), max_tokens


def test_small_m_1024_configs():
    """The 1024-token runtime: buckets up to 512 run the 512-token runtime's configs, the 1024 bucket the 512 bucket's
    (one launch protocol, BF16 rows on every rank)."""
    for bucket in _buckets(1024):
        config = select_tuned_config(bucket, 1024, **DRAFT_SHAPE)
        ref = select_tuned_config(min(bucket, 512), 512, **DRAFT_SHAPE)
        assert config == ref, bucket
        assert config.fused_stage1.bf16_rows_always and config.p2p_quant == "none"
    for quant in ("a8w4", "a4w4"):
        assert select_tuned_config(
            1024, 1024, quant=quant, **DRAFT_SHAPE
        ) == select_tuned_config(512, 512, quant=quant, **DRAFT_SHAPE)


@pytest.mark.parametrize("mtpr", SMALL_MTPRS)
def test_small_m_configs_are_the_ep8_tune_with_bf16_rows(mtpr):
    """Each bucket: the 48-expert EP8 tune (without its per-bucket table) with every rank returning BF16 rows."""
    with _without_ep8_table():
        base = {
            b: select_tuned_config(b, mtpr, **V41_FLASH_EP8_SHAPE)
            for b in _buckets(mtpr)
        }
    for bucket in _buckets(mtpr):
        draft = select_tuned_config(bucket, mtpr, **DRAFT_SHAPE)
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
        k = select_tuned_config(bucket, mtpr, **DRAFT_SHAPE).fused_stage1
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
            assert not select_tuned_config(
                bucket, mtpr, **shape
            ).fused_stage1.bf16_rows_always
        for big in (1024, 16384):
            assert (
                select_mega_moe_config(64, big, **shape).p2p_quant
                == "fp8_blockwise_1x32"
            )


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_one_rank_takes_the_fused_routes(quant):
    """The one-rank draft (128 experts on the rank): a routed instance builds the small-input runtimes up to 1024 rows
    and the large-input kernel at its larger capacities, so every call with max_tokens takes a fused route.
    """
    draft = dict(DRAFT_EP1, quant=quant)
    assert fused_layout_supported(**draft)
    for mtpr in (256, 512, 1024, *LARGE_M_MTPRS):
        plan = cfg.instance_bundle_plan(mtpr, **draft)
        assert plan.small_m_mtprs == cfg.small_m_mtprs_for(
            mtpr, (256, 512, 1024), max_mtpr=DRAFT_SMALL_MAX
        ), mtpr
        assert plan.large_m == (mtpr > DRAFT_SMALL_MAX), mtpr
        for max_tokens in sorted({0, 1, 255, 256, 513, 1024, 1025, mtpr}):
            if max_tokens <= mtpr:
                route, _ = plan.route_for(max_tokens)
                expect = (
                    ROUTE_SMALL_M if max_tokens <= DRAFT_SMALL_MAX else ROUTE_LARGE_M
                )
                assert route == expect, (mtpr, max_tokens)


@pytest.mark.parametrize(
    "shape",
    (DRAFT_EP4_SHAPE, DRAFT_EP2_SHAPE, DRAFT_EP1_SHAPE),
    ids=lambda s: f"ep{s['world_size']}",
)
@pytest.mark.parametrize("mtpr", [b for b in TOKEN_BUCKETS if b >= 16])
def test_narrow_draft_layouts_stage_bf16_at_every_capacity(shape, mtpr):
    """The draft MoE on 4 / 2 / 1 ranks (the DEP4 / DEP2 draft instance has a 16384-token capacity, where "auto"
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
    """The small-input kernel dispatches the draft layout into fixed slots, as the 48-expert one: any 1..256 experts a
    rank with a capacity of every source row."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
        _use_direct_fixed_slot,
    )

    for world, epr in ((8, 16), (4, 32), (2, 64), (1, 128), (8, 48)):
        assert _use_direct_fixed_slot(world, epr, mtpr, world * mtpr, 32), world
    assert _use_direct_fixed_slot(8, 17, mtpr, 8 * mtpr, 32)
    assert not _use_direct_fixed_slot(8, 257, mtpr, 8 * mtpr, 32)
    assert not _use_direct_fixed_slot(8, 16, mtpr, 4 * mtpr, 32)
