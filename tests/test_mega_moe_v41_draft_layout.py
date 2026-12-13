# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-V4.1-Flash DSpark draft MoE (128 experts, topk 3): its EP8 layout (16 experts a rank) on both fused
routes, and the BF16 return of its staged and small-input routes -- no GPU needed.

The EP8 layout is a fused layout of both kernels: calls up to SMALL_M_ROUTE_MAX_TOKENS rows a rank take the
small-input route (its runtimes reach 1024 rows a rank, SMALL_M_LAYOUT_MAX_MTPR), larger ones the large-input route
(staged on an instance without it, e.g. combine_wire="bf16"). The small-input configs are the 48-expert EP8 tune with
a BF16 GEMM2 return on every rank (BF16_RETURN_LAYOUTS), and the staged route's p2p_quant "auto" resolves to "none"
at every capacity. The large-input configs are the 48-expert EP8 V4.1-Flash large-input tune with FP8 combine rows
(the output is BF16); the 1024-token capacity, both a small- and a large-input one, names its route with
select_fused_config(large_m=). The draft MoE on 1, 2 or 4 ranks (128 / 64 / 32 experts a rank) has no fused route;
its staged route returns BF16 rows the same way. The target-model layouts keep their returns. The multi-GPU check
(8 ranks: the return format of each route's configs, a hot-expert small-input call with no rank sending FP8 rows
and a large-input call, each against the fp32 reference) is op_tests/multigpu_tests/test_mega_moe_v2.py --suite ci.
"""

from contextlib import contextmanager
from dataclasses import fields, replace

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
# The draft MoE (128 experts) on 1, 2 and 4 ranks: staged route only.
STAGED_DRAFT_SHAPES = [
    dict(DRAFT_SHAPE, world_size=world, experts_per_rank=128 // world)
    for world in (1, 2, 4)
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
    for field, value in (
        ("experts", 136),
        ("topk", 4),
        ("world_size", 4),
        ("model_dim", 7168),
    ):
        assert not fused_layout_supported(**{**DRAFT, field: value}), field


def test_large_m_capacities():
    """The draft layout has the large-input kernel at every large-input capacity, as the 48-expert layout of the
    same dims. Its 1024-token capacity is a small-input one unless large_m=True names the large-input route; the
    large-input configs send FP8 combine rows (the output is BF16)."""
    assert cfg.V41_FLASH_EP8_DRAFT_LAYOUT not in cfg.SMALL_M_ONLY_LAYOUTS
    for mtpr in LARGE_M_MTPRS:
        assert large_m_layout_mtpr(mtpr, **DRAFT_SHAPE)
        assert large_m_layout_mtpr(mtpr, **V41_FLASH_EP8_SHAPE)
        for quant in ("a8w4", "a4w4"):
            large = select_fused_config(
                1, mtpr, quant=quant, large_m=True, **DRAFT_SHAPE
            )
            assert large.p2p_quant == "fp8_blockwise_1x32", (mtpr, quant)
            assert not large.fused_stage1.bf16_rows_always, (mtpr, quant)
            if mtpr > DRAFT_SMALL_MAX:
                assert select_fused_config(1, mtpr, quant=quant, **DRAFT_SHAPE) == large
                with pytest.raises(ValueError):
                    select_fused_config(
                        1, mtpr, quant=quant, large_m=False, **DRAFT_SHAPE
                    )
            else:
                small = select_fused_config(1, mtpr, quant=quant, **DRAFT_SHAPE)
                assert small.p2p_quant == "none" and small.fused_stage1.bf16_rows_always
                assert small == select_fused_config(
                    1, mtpr, quant=quant, large_m=False, **DRAFT_SHAPE
                )
    assert not large_m_layout_mtpr(512, **DRAFT_SHAPE)
    assert not large_m_layout_mtpr(512, **V41_FLASH_EP8_SHAPE)
    with pytest.raises(ValueError):
        select_fused_config(1, 512, large_m=True, **DRAFT_SHAPE)
    with pytest.raises(ValueError):
        select_fused_config(
            1, 1024, large_m=True, **dict(zip(DRAFT_SHAPE, cfg.M31_EP4_LAYOUT))
        )


@pytest.mark.parametrize("quant", ["a8w4", "a4w4"])
@pytest.mark.parametrize("mtpr", LARGE_M_MTPRS)
def test_large_m_configs_are_the_ep8_tune(mtpr, quant):
    """Every bucket a large-input runtime launches: the 48-expert EP8 V4.1-Flash large-input config, knob for knob
    (_DRAFT_LARGE_TUNE_LAYOUTS), so the buckets of a capacity share one runtime (large_m_runtime_knobs).
    """
    knobs = set()
    for bucket in large_m_buckets(mtpr):
        draft = select_fused_config(
            bucket, mtpr, quant=quant, large_m=True, **DRAFT_SHAPE
        )
        target = select_fused_config(bucket, mtpr, quant=quant, **V41_FLASH_EP8_SHAPE)
        assert draft == target, bucket
        knobs.add(large_m_runtime_knobs(draft))
    assert len(knobs) == 1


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
@pytest.mark.parametrize("large", [True, False], ids=["large", "no_large"])
def test_route_for_every_max_tokens(mtpr, small, large):
    """As MegaMoEV2 builds it: the small-input route up to SMALL_M_ROUTE_MAX_TOKENS rows a rank (and its runtimes'
    capacity), the large-input route above at a large-input capacity; staged above the small-input runtimes on an
    instance without the large-input kernel (large=False: combine_wire="bf16")."""
    has_large = large and large_m_layout_mtpr(mtpr, **DRAFT_SHAPE)
    plan = build_mega_moe_bundle_plan(
        mtpr, small_m_mtprs=small, large_m=has_large, **DRAFT_SHAPE
    )
    assert plan.large_m == has_large == (large and mtpr in LARGE_M_MTPRS)
    limit = small_m_route_max_tokens(mtpr, tuple(DRAFT_SHAPE.values()), "fp8")
    assert plan.small_m_max_tokens == limit
    # The 1024-token instance gives the large-input kernel its calls from 577 rows a rank; larger instances keep
    # the small-input runtimes up to 1024 rows.
    assert limit == (576 if mtpr == 1024 else DRAFT_SMALL_MAX)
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
