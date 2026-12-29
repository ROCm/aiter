# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-V4.1-Flash DSpark draft MoE (128 experts, topk 3): BF16 return on every route, and its EP8 / EP4 / EP2 /
EP1 layouts (16 / 32 / 64 / 128 experts a rank) on the fused routes -- no GPU needed.

Calls up to 1024 rows a rank (SMALL_M_LAYOUT_MAX_MTPR) take the small-input route, larger ones the large-input
route, whose configs send BF16 rows (large_m_bf16_wire). Every route returns BF16 rows (BF16_RETURN_LAYOUTS): the
small-input configs are the 48-expert EP8 tune with a BF16 GEMM2 return on every rank. The target-model layouts
keep their returns. The multi-GPU
check (8 ranks: the BF16 return of the configs, and the 1024-row small-input runtime on a hot-expert route against the fp32
reference, no rank sending FP8 rows; under combine_wire="fp8" a large-input call) is
op_tests/multigpu_tests/test_mega_moe_v2.py --suite ci. Under combine_wire="fp8" (MegaMoEV2's opt-in,
LARGE_M_FP8_OPT_IN) the EP8 A4W4 large-input configs keep the EP8 V4.1-Flash tune's FP8 combine rows.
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
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    SMALL_M_MAX_MTPR,
    default_small_m_mtprs,
    fused_layout_supported,
    large_m_bf16_wire,
    large_m_buckets,
    large_m_layout_mtpr,
    select_fused_config,
    small_m_max_mtpr,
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
    default configs)."""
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


@pytest.mark.parametrize(
    "shape",
    (DRAFT_SHAPE, DRAFT_EP4_SHAPE, DRAFT_EP2_SHAPE, DRAFT_EP1_SHAPE),
    ids=("ep8", "ep4", "ep2", "ep1"),
)
def test_draft_layouts_send_bf16_rows(shape):
    """Every config of a draft layout sends BF16 rows: the small-input ones up to 1024 rows a rank (the EP4, EP2 and
    EP1 drafts on the EP4 target tune), the large-input ones past it (large_m_bf16_wire).
    """
    assert small_m_max_mtpr(**shape) == DRAFT_SMALL_MAX
    for quant in ("a8w4", "a4w4"):
        for mtpr in (256, 512, *LARGE_M_MTPRS):
            large = mtpr > DRAFT_SMALL_MAX
            assert mtpr < 1024 or large_m_layout_mtpr(mtpr, **shape) == large
            for bucket in large_m_buckets(mtpr) if large else _buckets(mtpr):
                config = select_fused_config(bucket, mtpr, quant=quant, topk=3, **shape)
                k1 = config.gemm1_knobs
                assert config.p2p_quant == "none", (mtpr, bucket)
                assert large or k1.bf16_rows_always, (mtpr, bucket)
                if not large and shape["world_size"] != 8:
                    # The EP4 tune's launch protocol (_tune_v41_flash_ep4_small).
                    protocol = (k1.direct_done, k1.tok_counters, k1.bf16_head_tokens)
                    assert protocol == (8, True, 4), (mtpr, bucket)
    # The 48-expert layout of the same dims keeps every large-input capacity.
    assert all(large_m_layout_mtpr(m, **V41_FLASH_EP8_SHAPE) for m in LARGE_M_MTPRS)
    assert not large_m_layout_mtpr(512, **V41_FLASH_EP8_SHAPE)


@pytest.mark.parametrize("mtpr", [m for m in LARGE_M_MTPRS if m > DRAFT_SMALL_MAX])
def test_fp8_wire_keeps_the_large_input_fp8_rows(mtpr):
    """combine_wire="fp8" (MegaMoEV2's opt-in, LARGE_M_FP8_OPT_IN): the EP8 A4W4 draft's large-input configs are
    those of the default wire without large_m_bf16_wire, FP8 combine rows included; A8W4 and the other draft widths
    keep BF16 rows."""
    for bucket in large_m_buckets(mtpr):
        fp8 = select_fused_config(
            bucket, mtpr, quant="a4w4", topk=3, combine_wire="fp8", **DRAFT_SHAPE
        )
        auto = select_fused_config(bucket, mtpr, quant="a4w4", topk=3, **DRAFT_SHAPE)
        bf16 = large_m_bf16_wire(fp8, DRAFT_SHAPE["experts_per_rank"])
        assert fp8.p2p_quant != "none" and bf16 == auto, bucket
        for quant, shape in (("a8w4", DRAFT_SHAPE), ("a4w4", DRAFT_EP4_SHAPE)):
            config = select_fused_config(
                bucket, mtpr, quant=quant, topk=3, combine_wire="fp8", **shape
            )
            assert config.p2p_quant == "none", (quant, shape)


def test_ep2_draft_orders_rows_from_3072_tokens():
    """The EP2 draft's large-input kernels take the ordered schedule from cfg.EP2_DRAFT_BIG_TOKENS tokens a rank (the
    rows an expert V4.1-Flash EP2 holds at its 12288); V4.1-Flash EP2 keeps its own threshold.
    """
    ep2 = dict(DRAFT_EP2_SHAPE, experts_per_rank=192)
    for quant in ("a8w4", "a4w4"):
        for mtpr in LARGE_M_MTPRS[1:]:
            for bucket in large_m_buckets(mtpr):
                draft = select_fused_config(
                    bucket, mtpr, quant=quant, topk=3, **DRAFT_EP2_SHAPE
                )
                target = select_fused_config(bucket, mtpr, quant=quant, **ep2)
                assert draft.gemm1_knobs.big_tokens == cfg.EP2_DRAFT_BIG_TOKENS
                assert target.gemm1_knobs.big_tokens == 12288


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
    """The one default MegaMoEV2 and MegaV2Spec both build: pinned capacities win, else the layout's default (up
    to 1024 on the draft layout)."""
    draft = tuple(DRAFT_SHAPE.values())
    assert cfg.instance_small_m_mtprs(None, **DRAFT_SHAPE) == (256, 512, 1024)
    assert cfg.instance_small_m_mtprs([256], *draft) == (256,)
    assert cfg.instance_small_m_mtprs((), *draft) == ()
    for shape in [s for s in TARGET_SHAPES if s]:
        assert cfg.instance_small_m_mtprs(None, **shape) == (256, 512), shape
    assert cfg.instance_small_m_mtprs(None, **DRAFT_EP1_SHAPE) == (256, 512, 1024)


@pytest.mark.parametrize("mtpr", [b for b in FUSED_TOKEN_BUCKETS if b >= 16])
@pytest.mark.parametrize("small", [(256, 512), (256, 512, 1024)], ids=["s512", "s1024"])
def test_route_for_every_max_tokens(mtpr, small):
    """As MegaMoEV2 builds it (small_m_mtprs): small-input route up to its last capacity, the large-input one above
    on its capacities (past 1024 rows), or at its first one (2048) past small-input capacities that end below a smaller
    capacity."""
    reach = cfg.small_m_mtprs_for(mtpr, small, max_mtpr=DRAFT_SMALL_MAX)
    on_large = large_m_layout_mtpr(mtpr, **DRAFT_SHAPE)
    assert on_large == (mtpr > DRAFT_SMALL_MAX and mtpr in LARGE_M_MTPRS)
    large = mtpr if on_large else (0 if max(reach) >= mtpr else 2 * DRAFT_SMALL_MAX)
    plan = cfg.instance_bundle_plan(mtpr, num_cu=256, small_m_mtprs=small, **DRAFT)
    assert (plan.small_m_mtprs, plan.large_m_mtpr) == (reach, large)
    probes = {0, 1, 3, 255, 256, 257, 511, 512, 513, 520, 767, 768, 1023, 1024}
    probes |= {1025, LARGE_M_MIN_TOKENS, mtpr - 1, mtpr}
    for max_tokens in sorted(probes):
        if not 0 <= max_tokens <= mtpr:
            continue
        route, capacity = plan.route_for(max_tokens)
        if max_tokens <= max(reach):
            assert route == ROUTE_SMALL_M, max_tokens
            assert capacity == min(m for m in reach if m >= max_tokens)
        else:
            assert (route, capacity) == (ROUTE_LARGE_M, large), max_tokens


def test_small_m_1024_configs():
    """The 1024-token runtime: buckets up to 512 run the 512-token runtime's configs, the 1024 bucket the 512 bucket's
    (one launch protocol, BF16 rows on every rank)."""
    for bucket in _buckets(1024):
        config = select_fused_config(bucket, 1024, topk=3, **DRAFT_SHAPE)
        ref = select_fused_config(min(bucket, 512), 512, topk=3, **DRAFT_SHAPE)
        assert config == ref, bucket
        assert config.gemm1_knobs.bf16_rows_always and config.p2p_quant == "none"
    for quant in ("a8w4", "a4w4"):
        assert select_fused_config(
            1024, 1024, quant=quant, topk=3, **DRAFT_SHAPE
        ) == select_fused_config(512, 512, quant=quant, topk=3, **DRAFT_SHAPE)


@pytest.mark.parametrize("mtpr", SMALL_MTPRS)
def test_small_m_configs_are_the_ep8_tune_with_bf16_rows(mtpr):
    """Each bucket: the 48-expert EP8 tune (without its per-bucket table) with every rank returning BF16 rows."""
    with _without_ep8_table():
        base = {
            b: select_fused_config(b, mtpr, **V41_FLASH_EP8_SHAPE)
            for b in _buckets(mtpr)
        }
    for bucket in _buckets(mtpr):
        draft = select_fused_config(bucket, mtpr, topk=3, **DRAFT_SHAPE)
        ref = base[bucket]
        k1 = replace(ref.gemm1_knobs, bf16_rows_always=True)
        assert draft.gemm1 == ref.gemm1, bucket
        assert draft.gemm2 == ref.gemm2, bucket
        assert draft.p2p_quant == ref.p2p_quant, bucket
        assert draft.gemm2_knobs == ref.gemm2_knobs, bucket
        assert draft.gemm1_knobs == k1, bucket


@pytest.mark.parametrize("mtpr", SMALL_MTPRS)
def test_small_m_buckets_share_one_protocol(mtpr):
    protocols = set()
    for bucket in _buckets(mtpr):
        k = select_fused_config(bucket, mtpr, topk=3, **DRAFT_SHAPE).gemm1_knobs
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


@pytest.mark.parametrize("mtpr", SMALL_MTPRS)
def test_other_layouts_keep_their_returns(mtpr):
    """bf16_rows_always and the BF16 large-input return are the draft layout's: every other fused layout keeps the
    rows-received choice and its large-input FP8 return."""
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
            ).gemm1_knobs.bf16_rows_always
        for big in (1024, 16384):
            config = select_fused_config(large_m_buckets(big)[0], big, **shape)
            assert config.p2p_quant == "fp8_blockwise_1x32", (shape, big)


def test_knob_defaults_off():
    k = {f.name: f.default for f in fields(cfg.Gemm1Knobs)}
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
