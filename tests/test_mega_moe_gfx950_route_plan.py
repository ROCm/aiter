# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEV2 on gfx950: route selection, one plan picks the route of every call -- no GPU needed.

Every EP rank must take the same route for a call, so the plan's choice may
depend only on EP-wide inputs (the plan and the call's max_tokens). The
multi-GPU behaviour of each route (EP8 DeepSeek-V4-Pro, EP8 / EP4 / EP2 DeepSeek-V4.1-Flash)
lives in op_tests/multigpu_tests/test_mega_moe_v2.py: --suite size for the
pinned staged and large-input routes, --suite routes for the instance that
serves all three.
"""

import pytest
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")
install_mori_stand_in()

import hashlib
import types
from dataclasses import astuple, fields, replace

from mega_moe_tuned_layouts import select_tuned_config

from aiter.aot.flydsl import mega_moe as aot
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
    DEFAULT_SMALL_M_MTPRS,
    FUSED_LAYOUTS,
    FUSED_QUANTS,
    FUSED_TOKEN_BUCKETS,
    LARGE_M_MIN_TOKENS,
    LARGE_M_MTPRS,
    MAX_MTPR_CLASS,
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    ROUTE_STAGED,
    TOKEN_BUCKETS,
    FusedStage1Knobs,
    FusedStage2Knobs,
    build_mega_moe_bundle_plan,
    fused_layout_supported,
    fused_limit_violation,
    instance_bundle_plan,
    large_m_buckets,
    large_m_layout_mtpr,
    nearest_token_bucket,
    select_mega_moe_config,
    small_m_cu_supported,
    small_m_mtprs_for,
)

V4_PRO = {
    "arch": "gfx950:sramecc+:xnack-",
    "world_size": 8,
    "model_dim": 7168,
    "inter_dim": 3072,
    "experts": 384,
    "topk": 6,
    "quant": "a8w4",
    "swiglu_limit": 10.0,
}
# EP4 DeepSeek-V4.1-Flash: 96 experts a rank.
V41_FLASH_EP4 = dict(V4_PRO, world_size=4, model_dim=5120, inter_dim=2304, experts=384)
V41_FLASH_EP4_SHAPE = {
    "world_size": 4,
    "experts_per_rank": 96,
    "model_dim": 5120,
    "inter_dim": 2304,
}
# EP2 DeepSeek-V4.1-Flash: 192 experts a rank.
V41_FLASH_EP2 = dict(V41_FLASH_EP4, world_size=2)
V41_FLASH_EP2_SHAPE = {
    "world_size": 2,
    "experts_per_rank": 192,
    "model_dim": 5120,
    "inter_dim": 2304,
}
# EP8 DeepSeek-V4.1-Flash: V4-Pro's 48 experts a rank with V4.1-Flash's dims.
V41_FLASH_EP8 = dict(V4_PRO, model_dim=5120, inter_dim=2304)
V41_FLASH_EP8_SHAPE = {
    "world_size": 8,
    "experts_per_rank": 48,
    "model_dim": 5120,
    "inter_dim": 2304,
}
# EP8 Kimi-K2.6: V4-Pro's 48 experts a rank and hidden dim, a 2048 inter dim, top-8, SiLU without a clamp.
KIMI_K26 = dict(V4_PRO, inter_dim=2048, topk=8, swiglu_limit=0.0)
KIMI_K26_SHAPE = {
    "world_size": 8,
    "experts_per_rank": 48,
    "model_dim": 7168,
    "inter_dim": 2048,
}
# EP8 DeepSeek-R1 (A4W4) / DeepSeek-V3 (A8W4): 32 experts a rank, K2.6's dims and top-8, SiLU without a clamp.
R1_V3 = dict(KIMI_K26, experts=256)
R1_V3_SHAPE = dict(KIMI_K26_SHAPE, experts_per_rank=32)

# EP8 / EP4 Muse Spark: 32 / 64 experts a rank, top-8, unclamped SwiGLU; A4W4 and the large-input kernel only.
MUSE_SPARK = dict(
    V4_PRO,
    model_dim=4096,
    inter_dim=4096,
    experts=256,
    topk=8,
    quant="a4w4",
    swiglu_limit=0.0,
)
MUSE_SPARK_WORLDS = (8, 4)


def _muse_spark_shape(world):
    return {
        "world_size": world,
        "experts_per_rank": 256 // world,
        "model_dim": 4096,
        "inter_dim": 4096,
    }


MTPRS = tuple(b for b in TOKEN_BUCKETS if b >= 16)


def _plan(mtpr, *, small=DEFAULT_SMALL_M_MTPRS, large=None):
    return build_mega_moe_bundle_plan(
        mtpr,
        small_m_mtprs=small,
        large_m=mtpr in LARGE_M_MTPRS if large is None else large,
    )


def test_m31_fused_layout():
    """EP4 MiniMax-M3.1: its tune with SwiGLU-OAI (clamped) and both quants, the large-input route on every capacity
    past the small-input ones, BF16 rows on every rank of the small-input route."""
    m31 = dict(
        V4_PRO, world_size=4, model_dim=6144, inter_dim=3072, experts=128, topk=4
    )
    m31.update(act="swigluoai", swiglu_limit=7.0)
    for quant in ("a8w4", "a4w4"):
        assert fused_layout_supported(**{**m31, "quant": quant})
    # SwiGLU-OAI needs its clamp.
    assert not fused_layout_supported(**{**m31, "swiglu_limit": 0.0})
    shape = {
        "world_size": 4,
        "experts_per_rank": 32,
        "model_dim": 6144,
        "inter_dim": 3072,
    }
    assert all(large_m_layout_mtpr(mtpr, **shape) for mtpr in LARGE_M_MTPRS)
    for quant in ("a8w4", "a4w4"):
        for mtpr in (256, 512):
            for tokens in (1, 104, mtpr):
                config = select_tuned_config(tokens, mtpr, **shape, quant=quant)
                assert config.fused_stage1.bf16_rows_always


def test_m31_ep8_fused_layout():
    """EP8 MiniMax-M3.1 (16 experts a rank): SwiGLU-OAI at 7, both quants, the large-input route on every capacity
    past the small-input ones, BF16 rows on every rank of the small-input route."""
    m31 = dict(V4_PRO, model_dim=6144, inter_dim=3072, experts=128, topk=4)
    m31.update(act="swigluoai", swiglu_limit=7.0)
    for quant in ("a8w4", "a4w4"):
        assert fused_layout_supported(**{**m31, "quant": quant})
    shape = {
        "world_size": 8,
        "experts_per_rank": 16,
        "model_dim": 6144,
        "inter_dim": 3072,
    }
    assert all(large_m_layout_mtpr(mtpr, **shape) for mtpr in LARGE_M_MTPRS)
    for quant in ("a8w4", "a4w4"):
        for mtpr in (256, 512):
            for tokens in (1, 104, mtpr):
                config = select_tuned_config(tokens, mtpr, **shape, quant=quant)
                assert config.fused_stage1.bf16_rows_always


def test_bf16_wire_drops_aligned_pair_stage2():
    """p2p_quant="none" (combine_wire="bf16") takes the plain Stage2 where "auto" tunes the FP8-only aligned pair."""
    hits = 0
    for epr, dim, inter, world in (
        (48, 7168, 3072, 8),
        (96, 5120, 2304, 4),
        (32, 7168, 2048, 8),
    ):
        shape = {
            "experts_per_rank": epr,
            "model_dim": dim,
            "inter_dim": inter,
            "world_size": world,
        }
        for mtpr in LARGE_M_MTPRS:
            for bucket in (b for b in TOKEN_BUCKETS if b <= mtpr):
                auto = select_mega_moe_config(bucket, mtpr, **shape)
                bf16 = select_mega_moe_config(bucket, mtpr, p2p_quant="none", **shape)
                assert bf16.p2p_quant == "none" and not bf16.stage2.aligned_pair
                hits += auto.stage2.aligned_pair
    assert hits, "no aligned-pair config left to exercise"


def test_fused_layout_gate():
    """The fused routes serve every layout within the kernels' hard limits (fused_limit_violation), tuned or not
    (an untuned layout runs the default configs); a layout past one is refused with a message naming the limit.
    """
    for layout in (V4_PRO, V41_FLASH_EP4, V41_FLASH_EP2, V41_FLASH_EP8):
        for quant in ("a8w4", "a4w4"):
            assert fused_layout_supported(**{**layout, "quant": quant})
    # Mixes of the tuned shapes, other world sizes, clamps, acts and top-k: untuned layouts, still fused.
    for field, value in (
        ("world_size", 4),
        ("world_size", 2),
        ("model_dim", 6144),
        ("model_dim", 3584),
        ("inter_dim", 2048),
        ("inter_dim", 1536),
        ("experts", 424),
        ("experts", 2048),
        ("topk", 8),
        ("topk", 16),
        ("swiglu_limit", 0.0),
        ("act", "situv2"),
    ):
        layout = {**V4_PRO, field: value}
        assert fused_layout_supported(**layout), field
        assert fused_limit_violation(**layout) is None, field
    for field, value, limit in (
        ("arch", "gfx942", "gfx950"),
        ("world_size", 16, "world_size=16"),
        ("world_size", 6, "world_size=6"),
        ("experts", 388, "experts=388"),
        ("experts", 8 * 257, "experts=2056"),
        ("topk", 0, "topk=0"),
        ("topk", 17, "topk=17"),
        ("model_dim", 7168 + 256, "model_dim=7424"),
        ("model_dim", 8192 + 512, "model_dim=8704"),
        ("inter_dim", 3072 + 128, "inter_dim=3200"),
        ("quant", "a8w8", "quant='a8w8'"),
        ("act", "gelu", "act='gelu'"),
        ("swiglu_limit", -1.0, "swiglu_limit=-1.0"),
    ):
        layout = {**V4_PRO, field: value}
        assert not fused_layout_supported(**layout), field
        assert limit in fused_limit_violation(**layout), field
    assert "swigluoai" in fused_limit_violation(
        **{**V4_PRO, "act": "swigluoai", "swiglu_limit": 0.0}
    )
    for mtpr in (1, 2, 256, 512, *LARGE_M_MTPRS):
        assert fused_limit_violation(**V4_PRO, mtpr=mtpr) is None, mtpr
    for mtpr in (0, 3, 2 * LARGE_M_MTPRS[-1]):
        assert "max_tok_per_rank" in fused_limit_violation(**V4_PRO, mtpr=mtpr), mtpr
    assert small_m_cu_supported(256) and not small_m_cu_supported(128)


# DeepSeek-V4.1-Flash (world_size, R) with R EPLB redundant experts the fused routes serve (every R <= 64 the
# world size divides), and the ones the routed-instance tests build (ATOM's profiles, odd experts a rank, R=64).
V41_FLASH_REDUNDANT = {w: tuple(range(w, 65, w)) for w in (8, 4, 2)}
V41_FLASH_ROUTED_REDUNDANT = {8: (8, 24, 64), 4: (4, 64), 2: (2, 32, 64)}
_V41_FLASH = {
    8: (V41_FLASH_EP8, V41_FLASH_EP8_SHAPE),
    4: (V41_FLASH_EP4, V41_FLASH_EP4_SHAPE),
    2: (V41_FLASH_EP2, V41_FLASH_EP2_SHAPE),
}


def _v41_flash_shape(world, redundant):
    return dict(_V41_FLASH[world][1], experts_per_rank=(384 + redundant) // world)


@pytest.mark.parametrize("world", (8, 4, 2))
def test_v41_flash_redundant_experts(world):
    """384 + R experts take the fused routes for every R the world size divides, the served R (TUNED_LAYOUTS) with the
    R=0 layout's configs."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        FUSED_QUANTS,
        TUNED_LAYOUTS,
        v41_flash_base_layout,
    )
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
        _use_direct_fixed_slot,
    )

    layout, base = _V41_FLASH[world]
    layout_dims = (layout["model_dim"], layout["inter_dim"])
    served = {0, *V41_FLASH_REDUNDANT[world]}
    for redundant in range(-8, 80):
        for quant in FUSED_QUANTS:
            kwargs = {**layout, "experts": 384 + redundant, "quant": quant}
            supported = fused_layout_supported(**kwargs)
            assert supported == ((384 + redundant) % world == 0), (redundant, quant)
            tuned = (world, *layout_dims, 384 + redundant, 6) in TUNED_LAYOUTS
            assert tuned == (redundant in served), (redundant, quant)
    # V4-Pro EP8 epr52 (its own EPLB profile, 416 experts like V4.1-Flash R=32) is not in the family.
    assert v41_flash_base_layout(8, 52, 7168, 3072) is None
    for redundant in served - {0}:
        shape = _v41_flash_shape(world, redundant)
        epr = shape["experts_per_rank"]
        assert _use_direct_fixed_slot(world, epr, 512, world * 512, 64)
        for mtpr in (128, 256, 512, *LARGE_M_MTPRS):
            for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
                for quant in FUSED_QUANTS:
                    config = select_tuned_config(bucket, mtpr, quant=quant, **shape)
                    assert config == select_tuned_config(
                        bucket, mtpr, quant=quant, **base
                    ), (redundant, mtpr, bucket, quant)
                    # The large-input plan's waves each take at most 64 of the (now more) local experts.
                    if config.fused_stage1.bucket_pairs:
                        assert -(-epr // (config.stage1.num_waves - 1)) <= 64


def test_v4_pro_redundant_experts():
    """EP8 DeepSeek-V4-Pro with 384 + R experts takes the fused routes for every R the world size divides, its EPLB
    profiles (R 32 / 64) with the R=0 layout's configs."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        FUSED_QUANTS,
        TUNED_LAYOUTS,
        V4_PRO_FUSED_REDUNDANT,
        fused_base_layout,
    )

    for redundant in range(-8, 80):
        for quant in FUSED_QUANTS:
            supported = fused_layout_supported(
                **{**V4_PRO, "experts": 384 + redundant, "quant": quant}
            )
            assert supported == (redundant % 8 == 0), redundant
            tuned = (8, 7168, 3072, 384 + redundant, 6) in TUNED_LAYOUTS
            assert tuned == (redundant in V4_PRO_FUSED_REDUNDANT), redundant
    base = {"world_size": 8, "model_dim": 7168, "inter_dim": 3072}
    for redundant in V4_PRO_FUSED_REDUNDANT[1:]:
        epr = (384 + redundant) // 8
        assert fused_base_layout(8, epr, 7168, 3072) == (8, 48, 7168, 3072)
        for mtpr in (256, 512, *LARGE_M_MTPRS):
            for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
                for quant in FUSED_QUANTS:
                    config = select_tuned_config(
                        bucket, mtpr, quant=quant, experts_per_rank=epr, **base
                    )
                    assert config == select_tuned_config(
                        bucket, mtpr, quant=quant, experts_per_rank=48, **base
                    ), (redundant, mtpr, bucket, quant)


def test_small_m_capacities_pruned_to_reachable():
    assert small_m_mtprs_for(8192) == (256, 512)
    assert small_m_mtprs_for(512) == (256, 512)
    assert small_m_mtprs_for(256) == (256,)
    assert small_m_mtprs_for(128) == (256,)
    assert small_m_mtprs_for(128, (128, 256, 512)) == (128,)
    with pytest.raises(ValueError):
        small_m_mtprs_for(8192, (1024,))
    with pytest.raises(ValueError):
        small_m_mtprs_for(8192, (384,))


@pytest.mark.parametrize("mtpr", MTPRS)
def test_route_for_every_max_tokens(mtpr):
    plan = _plan(mtpr)
    small = plan.small_m_mtprs
    for max_tokens in sorted(
        {0, 1, 2, 3, 255, 256, 257, 511, 512, 513, 1023, 1024, mtpr - 1, mtpr}
    ):
        if not 0 <= max_tokens <= mtpr:
            continue
        route, capacity = plan.route_for(max_tokens)
        if small and max_tokens <= small[-1]:
            assert route == ROUTE_SMALL_M
            assert capacity == min(m for m in small if m >= max_tokens)
        elif plan.large_m:
            assert (route, capacity) == (ROUTE_LARGE_M, mtpr)
        else:
            assert (route, capacity) == (ROUTE_STAGED, mtpr)
    with pytest.raises(ValueError):
        plan.route_for(mtpr + 1)
    with pytest.raises(ValueError):
        plan.route_for(-1)


def test_small_route_max_tokens():
    """EP8 V4.1-Flash at capacity 1024: the small-input route up to 408 rows, the large-input kernel from 409."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        SMALL_M_ROUTE_MAX_TOKENS,
        V41_FLASH_EP8_LAYOUT,
    )

    assert SMALL_M_ROUTE_MAX_TOKENS == {(V41_FLASH_EP8_LAYOUT, 1024): 408}
    world, epr, model_dim, inter_dim = V41_FLASH_EP8_LAYOUT
    shape = {
        "world_size": world,
        "experts_per_rank": epr,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
    }

    def plan(mtpr, large=True, **kw):
        return build_mega_moe_bundle_plan(
            mtpr, small_m_mtprs=DEFAULT_SMALL_M_MTPRS, large_m=large, **{**shape, **kw}
        )

    flash = plan(1024)
    assert flash.route_for(256) == (ROUTE_SMALL_M, 256)
    assert flash.route_for(408) == (ROUTE_SMALL_M, 512)
    assert flash.route_for(409) == (ROUTE_LARGE_M, 1024)
    assert flash.route_for(512) == (ROUTE_LARGE_M, 1024)
    # Other capacities, other layouts and an instance without the large-input kernel keep 512.
    assert plan(4096).route_for(512) == (ROUTE_SMALL_M, 512)
    for epr in (49, 50, 52):
        eplb = plan(1024, experts_per_rank=epr)
        assert eplb.route_for(408) == (ROUTE_SMALL_M, 512)
        assert eplb.route_for(409) == (ROUTE_LARGE_M, 1024)
    assert plan(1024, large=False).route_for(512) == (ROUTE_SMALL_M, 512)
    assert _plan(1024).route_for(512) == (ROUTE_SMALL_M, 512)


def test_route_exclusions():
    plan = _plan(8192)
    assert plan.route_for(100) == (ROUTE_SMALL_M, 256)
    # A call the small-input route cannot take goes to the large-input route, whatever its rows.
    assert _plan(8192, small=(256,)).route_for(300) == (ROUTE_LARGE_M, 8192)
    assert _plan(8192, small=()).route_for(1) == (ROUTE_LARGE_M, 8192)
    assert plan.route_for(4096) == (ROUTE_LARGE_M, 8192)
    # MegaMoEV2 itself takes the staged route when a call passes no max_tokens.
    assert plan.route_for(plan.mtpr) == (ROUTE_LARGE_M, 8192)
    staged_only = _plan(8192, small=(), large=False)
    assert all(
        staged_only.route_for(t) == (ROUTE_STAGED, 8192) for t in (0, 1, 512, 8192)
    )


def _no_fresh(config):
    """The config without the knobs set per measured bucket (unit_fresh; epi_lean bit 4 and epi_vec)."""
    return replace(
        config,
        fused_stage1=replace(
            config.fused_stage1,
            unit_fresh=False,
            epi_lean=config.fused_stage1.epi_lean & ~16,
        ),
        fused_stage2=replace(config.fused_stage2, unit_fresh=False, epi_vec=False),
    )


@pytest.mark.parametrize("layout", ("v41_flash_ep8", "v41_flash_ep4", "v41_flash_ep2"))
@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_unit_fresh_buckets(layout, quant):
    """The GEMM1 tiles and GEMM2 units compute their lane address vectors per unit at the buckets where that was
    measured: EP8 up to 1024 rows, 4096 and 16384; EP2 4096 and 16384; EP4 4096."""
    shape = _ROUTED_LAYOUTS[layout]
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_tuned_config(bucket, mtpr, quant=quant, **shape)
            fresh = {
                "v41_flash_ep8": bucket <= 1024 or bucket in (4096, 16384),
                "v41_flash_ep4": bucket == 4096,
                "v41_flash_ep2": bucket in (4096, 16384),
            }[layout]
            assert config.fused_stage1.unit_fresh == fresh, (mtpr, bucket)
            assert config.fused_stage2.unit_fresh == fresh, (mtpr, bucket)
            tight = bucket <= 1024 and layout == "v41_flash_ep8"
            assert config.fused_stage2.epi_vec == tight, (mtpr, bucket)
            assert bool(config.fused_stage1.epi_lean & 16) == tight, (mtpr, bucket)


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize(
    "layout",
    (
        "v4_pro_ep8",
        "v41_flash_ep8",
        "v41_flash_ep4",
        "v41_flash_ep2",
        "r1_v3_ep8",
        "kimi_k3_ep8",
    ),
)
def test_large_m_capacities_share_one_tune(layout, quant):
    """Every layout builds the large-input kernel at every LARGE_M_MTPRS capacity, each launching at a token bucket
    the config the capacity of 16384 launches there (its tunes measured at 8192 / 16384 carry over unchanged). At
    32768 every config sends a token row to a destination once (dedup_rows): a route-major payload would not fit
    the symmetric heap. EP8 Kimi-K3 (both quants) takes _tune_ep8_h7168_large with xcd_n2 (A4W4 also khalf_pipe);
    at MAX_MTPR_CLASS it runs without GEMM2 skip_pad and the 128-row GEMM2 units (LargeMRuntime checks the runtime
    knobs; the digests pin the rest).
    """
    shape = _ROUTED_LAYOUTS[layout]
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_tuned_config(bucket, mtpr, quant=quant, **shape)
            if mtpr == MAX_MTPR_CLASS:
                assert config.fused_stage1.dedup_rows, bucket
            tuned = min(bucket, 16384)
            reference = select_tuned_config(tuned, 16384, quant=quant, **shape)
            decode = layout == "v41_flash_ep8" and bucket <= 1024
            free = mtpr == 1024
            if decode and quant == "a8w4":
                # The decode buckets take the A4W4 decode tune; the GEMM1 epilogue's staging addresses are per tile
                # in its kernels without the in-kernel shared expert (epi_lean bit 3), and its ordered senders
                # (a sender covers 512 of the capacity's 8 * mtpr items; none from 8192 tokens) send a row at a time.
                a4w4 = select_tuned_config(bucket, mtpr, quant="a4w4", **shape)
                senders = max(48, mtpr // 64) if mtpr <= 4096 else 0
                assert config.fused_stage1.epi_lean == a4w4.fused_stage1.epi_lean | 8
                assert config == replace(
                    a4w4,
                    fused_stage1=replace(
                        a4w4.fused_stage1,
                        epi_lean=config.fused_stage1.epi_lean,
                        claim_under=2,
                        presend_order=(senders, 1, 8) if senders else (),
                        shared_fused=(
                            128,
                            128,
                            256,
                            111 if free else 159,
                            1,
                            0,
                            20,
                            1,
                            159,
                            1,
                            3 if free else 0,
                            int(free),
                            0,
                        ),
                        shared_fused_skew=(0, 0) if free else (),
                    ),
                    # ... and its early workgroups leave GEMM1 after 5/16 of it at every capacity, on the base
                    # schedule at its end (the A4W4 capacity of 1024 leaves earlier there).
                    fused_stage2=replace(
                        a4w4.fused_stage2,
                        early_p=5,
                        early_p_base=reference.fused_stage2.early_p_base,
                    ),
                ), (mtpr, bucket)
                continue
            if decode and quant == "a4w4" and not free:
                # The decode buckets of the other capacities: the smallest capacity's tune but for its launch
                # protocol (handshake, count round, histogram gate) and per-token combine start, which follow the
                # capacity, with the ordered senders the capacity's items need and every consumer on a shared unit
                # ahead of the gate.
                small = select_tuned_config(bucket, 1024, quant=quant, **shape)
                senders = max(40, mtpr // 64) if mtpr <= 4096 else 0
                assert config == replace(
                    small,
                    fused_stage1=replace(
                        small.fused_stage1,
                        free_launch=False,
                        early_counts=False,
                        fast_gate=False,
                        presend_order=(senders, 2, 8) if senders else (),
                        shared_fused=(128, 128, 256, 159, 1, 0, 0, 0, 159, 1, 0, 0, 0),
                        shared_fused_skew=(),
                        shared_comb_tile=False,
                        order_tokens_sh=0,
                        order_tokens_max=0,
                    ),
                    fused_stage2=replace(
                        small.fused_stage2,
                        comb_tok_wait=False,
                        comb_split=2,
                        early_p=5,
                        early_p_base=reference.fused_stage2.early_p_base,
                    ),
                ), (mtpr, bucket)
                continue
            if mtpr == 1024 and layout == "v41_flash_ep8" and quant == "a4w4":
                reference = replace(
                    reference,
                    fused_stage1=replace(
                        reference.fused_stage1,
                        exact_chunks=False,
                        shared_fused=(),
                        presend_order=(),
                        unit_fresh=False,
                        claim_under=0,
                    ),
                    fused_stage2=replace(
                        reference.fused_stage2,
                        comb_split=1,
                        unit128=0,
                        unit128_a_look=0,
                        unit128_gate=False,
                        unit_fresh=False,
                        early_p=7,
                    ),
                )
                # The 1024 capacity: per-token combine, no handshake or count round.
                assert config.fused_stage1.presend_order == (40, 2, 8)
                # ... and its early GEMM2 workgroups leave GEMM1 after 4/16 of it on either schedule.
                assert (
                    config.fused_stage2.early_p == config.fused_stage2.early_p_base == 4
                )
                assert config.fused_stage2.comb_tok_wait
                assert not reference.fused_stage2.comb_tok_wait
                assert config.fused_stage1.free_launch
                assert not reference.fused_stage1.free_launch
                assert (
                    config.fused_stage1.fast_gate
                    and not reference.fused_stage1.fast_gate
                )
                config = replace(
                    config,
                    fused_stage1=replace(
                        config.fused_stage1,
                        fast_gate=False,
                        free_launch=False,
                        early_counts=False,
                        exact_chunks=False,
                        shared_fused=(),
                        shared_fused_skew=(),
                        shared_comb_tile=False,
                        order_tokens_sh=0,
                        order_tokens_max=0,
                        presend_order=(),
                        unit_fresh=False,
                        claim_under=0,
                    ),
                    fused_stage2=replace(
                        config.fused_stage2,
                        comb_tok_wait=False,
                        comb_split=1,
                        unit128=0,
                        unit128_a_look=0,
                        unit128_gate=False,
                        unit_fresh=False,
                        early_p=reference.fused_stage2.early_p,
                        early_p_base=reference.fused_stage2.early_p_base,
                    ),
                )
            if layout == "v41_flash_ep2" and bucket == MAX_MTPR_CLASS:
                # EP2's 32768-token bucket has its own in-kernel shared expert plan (A4W4: the dense launches).
                plan = config.fused_stage1.shared_fused
                assert plan != reference.fused_stage1.shared_fused
                assert bool(plan) == (quant == "a8w4")
                config = replace(
                    config,
                    fused_stage1=replace(
                        config.fused_stage1,
                        shared_fused=reference.fused_stage1.shared_fused,
                        shared_kernel_16ths=reference.fused_stage1.shared_kernel_16ths,
                    ),
                )
            if layout == "kimi_k3_ep8":
                k1, k2 = config.fused_stage1, config.fused_stage2
                assert k1.dedup_rows and k1.xcd_n and k1.xcd_n2
                assert k1.khalf_pipe == (quant == "a4w4")
                if mtpr == MAX_MTPR_CLASS:
                    assert not k2.skip_pad and not k2.unit128, bucket
                    config = replace(config, fused_stage2=reference.fused_stage2)
                else:
                    assert k2.skip_pad and k2.unit128 == 1, (mtpr, bucket)
            # unit_fresh is per bucket (test_unit_fresh_buckets): the 32768 bucket does not take the 16384 one's.
            assert _no_fresh(config) == _no_fresh(reference), (mtpr, bucket)
    with pytest.raises(ValueError):
        select_tuned_config(
            2 * MAX_MTPR_CLASS, 2 * MAX_MTPR_CLASS, quant=quant, **shape
        )


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize(
    "layout",
    ("v4_pro_ep8", "v41_flash_ep8", "v41_flash_ep4", "v41_flash_ep2", "r1_v3_ep8"),
)
def test_large_m_small_calls_take_the_min_tokens_config(layout, quant):
    """A large-input call of fewer than LARGE_M_MIN_TOKENS rows launches the config of LARGE_M_MIN_TOKENS, one the
    runtime builds (large_m_buckets); every large-input tune keeps that config up to 1024 rows, so it is the one of
    the call's own bucket too."""
    shape = _ROUTED_LAYOUTS[layout]
    for mtpr in LARGE_M_MTPRS:
        floor = select_tuned_config(LARGE_M_MIN_TOKENS, mtpr, quant=quant, **shape)
        assert (
            nearest_token_bucket(LARGE_M_MIN_TOKENS, FUSED_TOKEN_BUCKETS)
            == large_m_buckets(mtpr)[0]
        )
        for tokens in (0, 1, 2, 3, 100, 256, 511, 512, 700, 1024):
            if tokens <= mtpr:
                assert (
                    select_tuned_config(tokens, mtpr, quant=quant, **shape) == floor
                ), (mtpr, tokens)


@pytest.mark.parametrize("mtpr", MTPRS)
def test_ep4_route_for_every_max_tokens(mtpr):
    """EP4 V4.1-Flash: small-input up to 512 rows a rank, large-input beyond at every large capacity."""
    plan = build_mega_moe_bundle_plan(
        mtpr,
        experts_per_rank=96,
        model_dim=5120,
        inter_dim=2304,
        world_size=4,
        small_m_mtprs=DEFAULT_SMALL_M_MTPRS,
        large_m=mtpr in LARGE_M_MTPRS,
    )
    for max_tokens in sorted({0, 1, 256, 257, 512, 513, 768, 1024, mtpr - 1, mtpr}):
        if not 0 <= max_tokens <= mtpr:
            continue
        route, capacity = plan.route_for(max_tokens)
        if max_tokens <= plan.small_m_mtprs[-1]:
            assert route == ROUTE_SMALL_M, max_tokens
        elif plan.large_m:
            assert (route, capacity) == (ROUTE_LARGE_M, mtpr), max_tokens
        else:
            assert (route, capacity) == (ROUTE_STAGED, mtpr), max_tokens


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize(
    "layout", ("ep8", "ep4", "ep2", "ep8f", "ep8r32", "ep4r64", "ep2r32", "k3")
)
def test_large_m_buffers_fit_32bit_offsets(layout, quant):
    """Every large-input capacity keeps its buffer-resource views inside 32-bit offsets and its encodings in
    their bit fields (the kernel and LargeMRuntime raise past them; this pins the margin).
    """
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import (
        LargeMRuntime,
        large_m_kernel_specs,
    )

    world_size, epr, model_dim, inter_dim = {
        "ep8": (8, 48, 7168, 3072),
        "ep4": (4, 96, 5120, 2304),
        "ep2": (2, 192, 5120, 2304),
        "ep8f": (8, 48, 5120, 2304),
        # V4.1-Flash with the most redundant experts each world size serves.
        "ep8r32": (8, 52, 5120, 2304),
        "ep4r64": (4, 112, 5120, 2304),
        "ep2r32": (2, 208, 5120, 2304),
        # EP8 Kimi-K3, top-16.
        "k3": (8, 112, 3584, 3072),
    }[layout]
    topk = 16 if layout == "k3" else 6
    a_dtype = "fp4" if quant == "a4w4" else "fp8"
    # Packed FP4 payload rows hold two values a byte.
    row_bytes = model_dim // 2 if a_dtype == "fp4" else model_dim
    for mtpr in LARGE_M_MTPRS:
        config = select_tuned_config(
            mtpr,
            mtpr,
            world_size=world_size,
            experts_per_rank=epr,
            model_dim=model_dim,
            inter_dim=inter_dim,
            quant=quant,
        )
        num_valid_max, payload_rows, payload_row_bytes, _ = (
            LargeMRuntime.payload_capacity(
                world_size=world_size,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=world_size * epr,
                topk=topk,
                max_tok_per_rank=mtpr,
                a_dtype=a_dtype,
            )
        )
        assert payload_row_bytes == row_bytes, (layout, mtpr)
        # dedup_rows writes and GEMM1 reads payload rows [0, world_size * mtpr) only: one row a source token.
        if config.fused_stage1.dedup_rows:
            assert payload_rows == world_size * mtpr + 1, (layout, mtpr)
            assert world_size * mtpr * row_bytes < 1 << 31, (layout, mtpr)
        else:
            assert payload_rows == num_valid_max, (layout, mtpr)
        s2_spec, _ = large_m_kernel_specs(
            config,
            model_dim=model_dim,
            inter_dim=inter_dim,
            topk=topk,
            npes=world_size,
            mtpr=mtpr,
            experts_per_rank=epr,
            num_valid_max=num_valid_max,
        )
        spec = dict(s2_spec)
        assert spec["comb_inp_nbytes"] < 1 << 31, (layout, mtpr)
        if layout == "k3" and mtpr == MAX_MTPR_CLASS:
            # The closest to the ABI of any layout (derive_stage2_emit_constants).
            assert spec["comb_inp_nbytes"] == 1_946_157_056
        assert world_size * mtpr <= 1 << 24, (layout, mtpr)
        k1, k2 = config.fused_stage1, config.fused_stage2
        if k1.tag_counts:
            assert mtpr < 1 << 16
        scale_cols = (inter_dim // 32 + 7) // 8 * 8
        assert num_valid_max * scale_cols + 8192 < 1 << 31, (layout, mtpr)
        assert config.stage1.use_tile_resource or num_valid_max * inter_dim < 1 << 31
        if k1.bucket_pairs:
            assert world_size * epr * mtpr * 4 < 1 << 31, (layout, mtpr)
        if k2.scale_stage:
            nbytes = (
                spec["max_g2_m_blocks"] * (model_dim // spec["BN"]) * spec["BM"] * 16
            )
            assert nbytes < 1 << 31, (layout, mtpr)
        if k2.skip_pad:
            # GEMM2's claim-outcome bytes (one a claimed m-block, an m-tile with ungated 128-row units: the
            # kernel's G2_CLASS_N) fit in the A-scale LDS; m-blocks grow with the experts.
            short_rows = spec.get("g1_short_rows", 0) if spec.get("g1_fold_tail") else 0
            scale_bytes = (config.stage1.sort_block_m + short_rows) * (model_dim // 32)
            u128 = spec.get("g2_u128")
            class_n = spec["max_g2_m_blocks"]
            if u128 and not (int(u128[0]) == 2 and bool(u128[3])):
                class_n = -(-class_n // 2)
            assert 32 + class_n <= scale_bytes, (layout, mtpr)


@pytest.mark.parametrize("mtpr", MTPRS)
def test_v41ep8_route_for_every_max_tokens(mtpr):
    """EP8 V4.1-Flash: small-input up to 512 rows a rank (408 at capacity 1024), large-input beyond at every large
    capacity."""
    plan = build_mega_moe_bundle_plan(
        mtpr,
        experts_per_rank=48,
        model_dim=5120,
        inter_dim=2304,
        world_size=8,
        small_m_mtprs=DEFAULT_SMALL_M_MTPRS,
        large_m=mtpr in LARGE_M_MTPRS,
    )
    for max_tokens in sorted({0, 1, 256, 257, 512, 513, 768, 1024, mtpr - 1, mtpr}):
        if not 0 <= max_tokens <= mtpr:
            continue
        route, capacity = plan.route_for(max_tokens)
        if max_tokens <= min(plan.small_m_mtprs[-1], plan.small_m_max_tokens):
            assert route == ROUTE_SMALL_M, max_tokens
        elif plan.large_m:
            assert (route, capacity) == (ROUTE_LARGE_M, mtpr), max_tokens
        else:
            assert (route, capacity) == (ROUTE_STAGED, mtpr), max_tokens


def test_large_m_capacity_validated():
    for mtpr in MTPRS:
        if mtpr in LARGE_M_MTPRS:
            assert _plan(mtpr).large_m
        else:
            with pytest.raises(ValueError):
                _plan(mtpr, large=True)


# Every EP8 V4-Pro A8W4 fused launch config (the untuned small-input configs and
# the hidden-7168 large-input tune): a change must be a tune's. On a mismatch
# the assertion shows the current table.
_FUSED_CASES = (
    (256, 0),
    (256, 1),
    (256, 2),
    (256, 3),
    (256, 5),
    (256, 16),
    (256, 17),
    (256, 100),
    (256, 128),
    (256, 200),
    (256, 255),
    (256, 256),
    (512, 0),
    (512, 1),
    (512, 2),
    (512, 3),
    (512, 5),
    (512, 16),
    (512, 17),
    (512, 100),
    (512, 128),
    (512, 200),
    (512, 255),
    (512, 256),
    (512, 300),
    (512, 511),
    (512, 512),
    (1024, 1024),
    (2048, 2048),
    (4096, 4096),
    (8192, 8192),
    (16384, 16384),
)
_FUSED_DIGEST = "5467b3295abc920a9fa0ad48950d9de80cb45f0ed949f74fb75dff10a33eabcd"


def test_fused_configs_unchanged():
    table = {}
    for mtpr, tokens in _FUSED_CASES:
        config = select_tuned_config(tokens, mtpr)
        table[(mtpr, tokens)] = (
            astuple(config.stage1),
            astuple(config.stage2),
            config.p2p_quant,
        )
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _FUSED_DIGEST, table


@pytest.mark.parametrize("mtpr", MTPRS)
def test_no_hint_takes_staged(mtpr):
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)  # _route needs only the plan and the capacity
    moe.mtpr, moe._bundle_plan = mtpr, _plan(mtpr)
    for rows in sorted({0, 1, min(128, mtpr), mtpr}):
        assert moe._route(rows, None) == (ROUTE_STAGED, mtpr)


def test_max_tokens_is_the_route_switch():
    """A call of a routed instance without max_tokens keeps main's staged route; with it, the fused route of route_for."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)
    moe.mtpr, moe._bundle_plan = 8192, _plan(8192)
    assert moe._route(7, None) == (ROUTE_STAGED, 8192)
    assert moe._route(7, 300) == (ROUTE_SMALL_M, 512)
    assert moe._route(4096, 4096) == (ROUTE_LARGE_M, 8192)


@pytest.mark.parametrize("mtpr", MTPRS)
def test_staged_m_tile_follows_rank_rows(mtpr):
    """On the staged route (max_tokens=None) m_tile() is the sort_block_m of the config of the rank's rows (an idle
    rank's: 1 row); an instance without fused routes refuses max_tokens."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)
    moe.mtpr, moe._bundle_plan = mtpr, _plan(mtpr, small=(), large=False)
    for rows in sorted({0, 1, 3, min(48, mtpr), mtpr}):
        expected = select_mega_moe_config(max(rows, 1), mtpr).stage1.sort_block_m
        assert moe.m_tile(None, rows) == expected, rows
    with pytest.raises(
        ValueError, match="no fused route of this instance takes the call"
    ):
        moe.m_tile(mtpr, 1)


def test_ep8_h7168_fused_configs():
    """EP8 V4-Pro A8W4 and Kimi-K2.6 small-input kernels take the EP8 V4.1-Flash tune's
    knobs without its per-bucket table and its A8W4 decode knobs (_tune_v41_flash_ep8_a8w4_small, the 256 bucket
    of the 512-token runtime), with their own tables; at every capacity their large-input kernels take one
    hidden-7168 tune (V4-Pro's with _with_v4_pro_a8w4_gemm_pipe), with dedup rows.
    """
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg

    k26_table = cfg._K26_EP8_SMALL_KNOBS
    table = cfg._V41_FLASH_EP8_SMALL_KNOBS
    decode = (
        cfg._tune_v41_flash_ep8_a8w4_small,
        cfg._tune_v41_flash_ep8_small_256_of_512,
        cfg._tune_v41_flash_ep8_small_512,
    )
    # Without K2.6's own table (test_kimi_k26_small_m_bucket_knobs covers it).
    cfg._K26_EP8_SMALL_KNOBS = {}
    cfg._fused_config.cache_clear()
    try:
        k26_cases = {
            (mtpr, tokens): select_tuned_config(tokens, mtpr, **KIMI_K26_SHAPE)
            for mtpr, tokens in _FUSED_CASES
        }
        cfg._V41_FLASH_EP8_SMALL_KNOBS = {}
        cfg._tune_v41_flash_ep8_a8w4_small = lambda config, *_: config
        cfg._tune_v41_flash_ep8_small_256_of_512 = lambda config, *_: config
        cfg._tune_v41_flash_ep8_small_512 = lambda config, *_: config
        cfg._fused_config.cache_clear()
        _check_ep8_h7168_fused_configs(k26_cases)
    finally:
        cfg._K26_EP8_SMALL_KNOBS = k26_table
        cfg._V41_FLASH_EP8_SMALL_KNOBS = table
        (
            cfg._tune_v41_flash_ep8_a8w4_small,
            cfg._tune_v41_flash_ep8_small_256_of_512,
            cfg._tune_v41_flash_ep8_small_512,
        ) = decode
        cfg._fused_config.cache_clear()


@pytest.mark.parametrize(
    "name, shape, quant",
    (
        ("_K26_EP8_SMALL_KNOBS", KIMI_K26_SHAPE, "a8w4"),
        ("_R1_EP8_SMALL_KNOBS", R1_V3_SHAPE, "a8w4"),
        ("_R1_EP8_SMALL_KNOBS", R1_V3_SHAPE, "a4w4"),
    ),
)
def test_ep8_h7168_small_m_bucket_knobs(name, shape, quant):
    """The per-bucket small-input tables of EP8 Kimi-K2.6 (_K26_EP8_SMALL_KNOBS) and R1 / V3 (_R1_EP8_SMALL_KNOBS)
    set rank-local knobs only, so every bucket keeps the launch protocol (direct done, tok_done counters, BF16 head
    rows) of the EP8 V4.1-Flash tune without its table, and the knobs it sets are the table's.
    """
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg

    tuned = {
        (mtpr, b): select_tuned_config(b, mtpr, quant=quant, **shape)
        for mtpr in (256, 512)
        for b in FUSED_TOKEN_BUCKETS
        if b <= mtpr
    }
    table = getattr(cfg, name)
    setattr(cfg, name, {})
    cfg._fused_config.cache_clear()
    try:
        for (mtpr, b), config in tuned.items():
            plain = select_tuned_config(b, mtpr, quant=quant, **shape)
            assert config == cfg._with_bucket_knobs(plain, table.get(b)), (mtpr, b)
            for field in (
                "direct_done",
                "tok_counters",
                "tok_done",
                "bf16_head_tokens",
            ):
                assert getattr(config.fused_stage1, field) == getattr(
                    plain.fused_stage1, field
                ), (mtpr, b, field)
    finally:
        setattr(cfg, name, table)
        cfg._fused_config.cache_clear()


def _check_ep8_h7168_fused_configs(k26_cases):
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg

    for mtpr, tokens in _FUSED_CASES:
        config = select_tuned_config(tokens, mtpr)
        knobs = (config.fused_stage1, config.fused_stage2)
        k26 = k26_cases[(mtpr, tokens)]
        assert k26 == select_tuned_config(tokens, mtpr, **KIMI_K26_SHAPE)
        if mtpr in LARGE_M_MTPRS:
            v4 = cfg._with_v4_pro_a8w4_gemm_pipe(k26)
            assert knobs == (v4.fused_stage1, v4.fused_stage2), (mtpr, tokens)
            assert config.fused_stage1.dedup_rows, (mtpr, tokens)
        else:
            flash = select_tuned_config(tokens, mtpr, **V41_FLASH_EP8_SHAPE)
            assert (k26.fused_stage1, k26.fused_stage2) == (
                flash.fused_stage1,
                flash.fused_stage2,
            ), (mtpr, tokens)
            bucket = nearest_token_bucket(max(tokens, 1), FUSED_TOKEN_BUCKETS)
            table = cfg._V4_PRO_EP8_SMALL_KNOBS.get(bucket, {})
            assert knobs == (
                replace(flash.fused_stage1, **table.get("fused_stage1", {})),
                replace(flash.fused_stage2, **table.get("fused_stage2", {})),
            ), (mtpr, tokens)


def _tuned(net):
    """Whether the layout of ``net`` (V4_PRO's keys) has a tune (TUNED_LAYOUTS)."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import TUNED_LAYOUTS

    keys = ("world_size", "model_dim", "inter_dim", "experts", "topk")
    return tuple(net[k] for k in keys) in TUNED_LAYOUTS


def test_kimi_k26_fused_layout():
    """EP8 Kimi-K2.6 takes the fused routes on its tune with both quants, whatever its SwiGLU clamp."""
    assert fused_layout_supported(**KIMI_K26)
    assert fused_layout_supported(**dict(KIMI_K26, quant="a4w4"))
    assert _tuned(KIMI_K26) and _tuned(dict(KIMI_K26, swiglu_limit=10.0))


def test_kimi_k26_large_m_capacities():
    """EP8 Kimi-K2.6 launches at every capacity's token bucket the config the capacity of 16384 launches there,
    MAX_MTPR_CLASS included: with unit128 GEMM2 skip_pad keeps one class byte an m-tile, which fits at top-8.
    """
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_tuned_config(bucket, mtpr, quant="a8w4", **KIMI_K26_SHAPE)
            tuned = select_tuned_config(
                min(bucket, 16384), 16384, quant="a8w4", **KIMI_K26_SHAPE
            )
            if mtpr == MAX_MTPR_CLASS:
                assert config.fused_stage1.dedup_rows, bucket
            k2 = config.fused_stage2
            assert k2.skip_pad and k2.unit128 == 1, (mtpr, bucket)
            assert config == tuned, (mtpr, bucket)


# EP8 / EP4 GLM-5.2 (256 experts, top-8, SiLU without a clamp) on the EP8 Kimi-K2.6 tune, and EP8
# V4-Pro with its shared expert fused (392 experts, top-7) on the EP8 V4-Pro tune: (network, the tune's shape).
_BORROWED_TUNES = {
    "glm52": (dict(KIMI_K26, experts=256, model_dim=6144), KIMI_K26_SHAPE),
    "glm52_ep4": (
        dict(KIMI_K26, experts=256, model_dim=6144, world_size=4),
        KIMI_K26_SHAPE,
    ),
    "v4_pro_shared": (
        dict(V4_PRO, experts=392, topk=7),
        dict(KIMI_K26_SHAPE, inter_dim=3072),
    ),
}


def _shape_of(net):
    return {
        "world_size": net["world_size"],
        "experts_per_rank": net["experts"] // net["world_size"],
        "model_dim": net["model_dim"],
        "inter_dim": net["inter_dim"],
    }


@pytest.mark.parametrize("name", sorted(_BORROWED_TUNES))
def test_borrowed_tune_layouts(name):
    """Fused with both quants; every config is the borrowed tune's. Each on 2 ranks or with another top-k is untuned:
    fused on the default configs."""
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        FUSED_QUANTS,
        fused_base_layout,
    )

    net, base = _BORROWED_TUNES[name]
    shape = _shape_of(net)
    for quant in FUSED_QUANTS:
        assert fused_layout_supported(**{**net, "quant": quant})
    assert _tuned(net)
    for other in ({**net, "world_size": 2}, {**net, "topk": net["topk"] - 1}):
        assert fused_layout_supported(**other) and not _tuned(other)
    assert fused_base_layout(*shape.values()) == tuple(base.values())
    for mtpr in (256, 512, *LARGE_M_MTPRS):
        large = mtpr in LARGE_M_MTPRS
        assert large_m_layout_mtpr(mtpr, **shape) == large
        buckets = large_m_buckets(mtpr) if large else _small_buckets(mtpr)
        for bucket in buckets:
            for quant in FUSED_QUANTS:
                expected = select_tuned_config(bucket, mtpr, quant=quant, **base)
                if not large:
                    # The small-input m-tile follows the EP group's rows (_small_m_block_m).
                    block_m = cfg._small_m_block_m(bucket, shape["world_size"])
                    expected = replace(
                        expected,
                        stage1=replace(expected.stage1, sort_block_m=block_m),
                        stage2=replace(expected.stage2, block_m=block_m),
                    )
                assert (
                    select_tuned_config(bucket, mtpr, quant=quant, **shape) == expected
                ), (mtpr, bucket, quant)


def _small_buckets(mtpr):
    return [b for b in FUSED_TOKEN_BUCKETS if b <= mtpr]


@pytest.mark.parametrize("mtpr", (512, 1024, 32768))
@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("name", sorted(_BORROWED_TUNES))
def test_borrowed_tune_routed_instances(name, quant, mtpr):
    """A routed instance of each layout (built offline, as the AOT replay does) builds its small-input runtimes and,
    at a large-input capacity, the large-input one: every call with max_tokens takes a fused route.
    """
    import torch

    from aiter.aot.flydsl import mega_moe as aot
    from aiter.aot.flydsl.dry_run import dry_run

    net, _ = _BORROWED_TUNES[name]
    shape = _shape_of(net)
    job = {k: shape[k] for k in ("experts_per_rank", "model_dim", "inter_dim")}
    device = torch.device("cuda", 0)
    with dry_run(aot.ARCH, aot.NUM_CU, name=aot.DEVICE_NAME), aot._fake_shmem(device):
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

        moe = MegaMoEV2(
            rank=0,
            world_size=net["world_size"],
            model_dim=net["model_dim"],
            inter_dim=net["inter_dim"],
            experts=net["experts"],
            topk=net["topk"],
            quant=quant,
            max_tok_per_rank=mtpr,
            swiglu_limit=net["swiglu_limit"],
            routed=True,
            **aot._weights(job, device),
        )
    assert moe._bundle_plan.small_m_mtprs == small_m_mtprs_for(mtpr)
    assert (moe._large_m is not None) == (mtpr in LARGE_M_MTPRS)
    for max_tokens in (0, 1, 256, 257, 512, 513, mtpr):
        if max_tokens <= mtpr:
            assert moe._route(min(max_tokens, 1), max_tokens)[0] != ROUTE_STAGED


# Fused knobs added after the digests below were pinned (stream_w with the EP2 V4.1-Flash tune; the large-input
# launch-protocol knobs free_launch / early_counts / early_presend / source_plan, exact_chunks and wave_tasks;
# bf16_rows_always and en_order with the V4.1-Flash draft layout and per-bucket tables; the decode knobs): they enter
# the table only when set, so a pinned digest changes only where a config sets one.
_LATE_KNOBS = (
    "fast_gate",
    "order_tokens_sh",
    "order_tokens_max",
    "shared_fused_skew",
    "shared_comb_tile",
    "unit128_pre",
    "claim_pre",
    "stream_w",
    "free_launch",
    "early_counts",
    "early_presend",
    "source_plan",
    "exact_chunks",
    "wave_tasks",
    "n_major",
    "local_counts",
    "g1_pair",
    "g1_pair_first",
    "sh_slice_w",
    "g1_cache_follow",
    "g2_steal",
    "comb_fp8_flat",
    "wide_fp8",
    "n_major_halves",
    "shared_dispatch_cu",
    "shared_tile",
    "shared_dispatch_xcd",
    "comb_hot_reducers",
    "comb_reducers",
    "comb_flag_first",
    "g2_spread",
    "prod_cnt_first",
    "shared_kernel_16ths",
    "bf16_rows_always",
    "en_order",
    "presend_order",
    "unit_fresh",
    "claim_under",
    "epi_vec",
    "epi_tight",
    "khalf_pipe",
    "xcd_n2",
)


def _knob_table(config):
    return (
        astuple(config.stage1),
        astuple(config.stage2),
        config.p2p_quant,
        tuple(
            (f.name, getattr(config.fused_stage1, f.name))
            for f in fields(FusedStage1Knobs)
            if f.name not in _LATE_KNOBS
            or getattr(config.fused_stage1, f.name) != f.default
        ),
        tuple(
            (f.name, getattr(config.fused_stage2, f.name))
            for f in fields(FusedStage2Knobs)
            if f.name not in _LATE_KNOBS
            or getattr(config.fused_stage2, f.name) != f.default
        ),
    )


# The EP4 V4.1-Flash fused configs, as ported from 28ee7fcd (its _tune_v41_flash_ep4 on the post-processed
# small-input configs and on the large-input config at MTPR 8192), with the per-bucket table
# (_V41_FLASH_EP4_SMALL_KNOBS) at 32, 64 and 128 tokens. On a mismatch the assertion shows the current table.
_EP4_FUSED_DIGEST = "ba1439794b21d96ea2fe63f5babb3d8a7e5f233431c10b35fecc631fcd9be238"


def test_ep4_fused_configs_unchanged():
    table = {}
    for mtpr, tokens in _FUSED_CASES:
        if mtpr in (256, 512, 8192):
            table[(mtpr, tokens)] = _knob_table(
                select_tuned_config(tokens, mtpr, **V41_FLASH_EP4_SHAPE)
            )
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _EP4_FUSED_DIGEST, table


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("mtpr", (256, 512))
def test_ep4_small_m_buckets_share_one_protocol(mtpr, quant):
    """The ranks of a launch may pick different buckets: the knobs that change what ranks and launches
    exchange are the same in every bucket (SmallMRuntime asserts it too)."""
    protocols = set()
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
        k = select_tuned_config(
            bucket, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE
        ).fused_stage1
        protocols.add(
            (
                bool(k.direct_done),
                k.tok_counters,
                k.bf16_head_tokens,
            )
        )
        # tok_done adds to the per-token counters every bucket clears.
        assert not k.tok_done or k.tok_counters
    assert protocols == {(True, True, 4)}
    # A tok_done bucket (1 and 4 tokens) and one without it run on the same counters.
    assert select_tuned_config(
        1, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE
    ).fused_stage1.tok_done
    assert not select_tuned_config(
        16, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE
    ).fused_stage1.tok_done
    # A tok_done reducer waits for valid routes x its own GEMM2 n-blocks, which every tok_done sender counts.
    tok_done_block_n = {
        config.stage2.block_n
        for config in (
            select_tuned_config(b, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE)
            for b in FUSED_TOKEN_BUCKETS
            if b <= mtpr
        )
        if config.fused_stage1.tok_done
    }
    assert tok_done_block_n == {256}


# The EP8 V4.1-Flash fused configs (_tune_v41_flash_ep8_small / _large). On a mismatch the assertion shows the
# current table. Pinned with the ring GEMM cores at every small-input bucket and the per-bucket table
# (_V41_FLASH_EP8_SMALL_KNOBS) from 8 to 256 tokens.
_V41EP8_FUSED_DIGEST = (
    "e6ceda2e47588213a46d4896eb5e5ca7be4fe48dce3f5fbaf2596afceaa20e54"
)


def test_v41ep8_fused_configs_unchanged():
    table = {}
    for mtpr, tokens in _FUSED_CASES:
        if mtpr in (1024, 2048, 4096):
            continue
        table[(mtpr, tokens)] = _knob_table(
            select_tuned_config(tokens, mtpr, **V41_FLASH_EP8_SHAPE)
        )
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _V41EP8_FUSED_DIGEST, table


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("mtpr", (256, 512))
def test_v41ep8_small_m_buckets_share_one_protocol(mtpr, quant):
    """As at EP4: the knobs that change what ranks and launches exchange are the same in every bucket."""
    protocols = set()
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
        config = select_tuned_config(bucket, mtpr, quant=quant, **V41_FLASH_EP8_SHAPE)
        k = config.fused_stage1
        protocols.add(
            (
                bool(k.direct_done),
                k.tok_counters,
                k.bf16_head_tokens,
                k.local_counts,
            )
        )
        assert not k.tok_done or (k.tok_counters and config.stage2.block_n == 256)
    # The 512-token runtime takes its route slots from rank-local counters, in every bucket.
    assert protocols == {(True, True, 4, mtpr == 512)}


@pytest.mark.parametrize("mtpr", (256, 512))
def test_v41ep8_a4w4_small_decode_knobs(mtpr):
    """The EP8 V4.1-Flash A4W4 256 and 512 buckets run a hot expert's units column by column, store FP8 rows two
    a store and combine them with one load round; the 512 bucket also pairs m-tiles in GEMM1 and runs the columns
    in two halves. The A8W4 512 bucket takes the same knobs without the pair unit; the other buckets do not.
    In the 512-token runtime the 256 bucket (257..383 rows) takes the 512 bucket's shared_in knobs (A4W4) or its
    whole config but the unit order (A8W4).
    """
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
        a4 = select_tuned_config(bucket, mtpr, quant="a4w4", **V41_FLASH_EP8_SHAPE)
        k1, k2 = a4.fused_stage1, a4.fused_stage2
        on = bucket in (256, 512)
        knobs = (k1.n_major, k2.comb_fp8_flat, k2.wide_fp8)
        assert knobs == ((2, True, True) if on else (0, False, False)), bucket
        assert (k1.g1_pair, k1.n_major_halves) == (bucket == 512, bucket == 512), bucket
        # ... the first claims in pairs too, and on a rank without a hot expert the XCDs that run the shared
        # GEMM1 units take a smaller slice of the routed units.
        assert (k1.g1_pair_first, k1.sh_slice_w) == (
            (True, 60) if bucket == 512 else (False, 0)
        ), bucket
        # shared_in at the 512 bucket: fewer producers, so its GEMM1 units find CUs without one.
        shared = bucket == 512 or (bucket, mtpr) == (256, 512)
        assert k1.shared_dispatch_cu == (128 if shared else 0), bucket
        assert k1.shared_dispatch_xcd == shared, bucket
        # ... in 128-row m-tiles, and a rank with a hot expert reduces on its whole grid.
        assert k1.shared_tile == ((128, 64, 128) if shared else ()), bucket
        assert k2.comb_hot_reducers == (512 if bucket == 512 else 0), bucket
        # ... at the 512 bucket (and 257..383 rows) every rank does, and the flag leaves before the counter reset.
        assert k2.comb_reducers == (512 if shared else 0), bucket
        assert k2.comb_flag_first == shared, bucket
        # A pair claim leaves GEMM2 its own claim word.
        assert not k1.g1_pair or k2.early_k > 0
        # The 512-token runtime: rank-local route slots (one protocol, so every bucket), and GEMM2 row stores that
        # spread each pass over the tile.
        assert k1.local_counts == (mtpr == 512)
        assert k1.prod_cnt_first == (mtpr == 512)
        assert k1.epi_tight == ({256: 27, 512: 11}.get(bucket, 0) if mtpr == 512 else 0)
        assert k1.g1_cache_follow == (mtpr == 512 and bucket in (256, 512))
        assert k2.g2_spread == (mtpr == 512)
        a8 = select_tuned_config(bucket, mtpr, quant="a8w4", **V41_FLASH_EP8_SHAPE)
        k1, k2 = a8.fused_stage1, a8.fused_stage2
        on = bucket == 512 or (bucket, mtpr) == (256, 512)
        if (bucket, mtpr) == (256, 512):
            # ... with the bucket's own unit order (its per-bucket table entry) for the ranks without a hot expert.
            top = select_tuned_config(512, mtpr, quant="a8w4", **V41_FLASH_EP8_SHAPE)
            assert (k1.en_order, top.fused_stage1.en_order) == (7, 0)
            assert a8 == replace(
                top,
                fused_stage1=replace(
                    top.fused_stage1,
                    en_order=k1.en_order,
                    g1_pair=False,
                    g1_pair_first=False,
                    sh_slice_w=0,
                ),
            )
        knobs = (k1.n_major, k1.n_major_halves, k2.comb_fp8_flat, k2.wide_fp8)
        assert knobs == (
            (2, True, True, True) if on else (0, False, False, False)
        ), bucket
        # The A8W4 512-token runtime takes the A4W4 one's protocol, and its combine knobs where the A4W4 buckets do.
        # ... and the pair unit in the kernel with the shared expert only.
        assert (k1.g1_pair, k1.g1_pair_first, k1.sh_slice_w) == (
            (2, True, 60) if bucket == 512 else (False, False, 0)
        ), bucket
        assert (k1.local_counts, k1.prod_cnt_first, k2.g2_spread) == (mtpr == 512,) * 3
        assert k1.epi_tight == (11 if mtpr == 512 and bucket in (256, 512) else 0)
        assert k1.g1_cache_follow == (mtpr == 512 and bucket in (256, 512))
        assert (k2.comb_reducers, k2.comb_flag_first) == (
            (512, True) if mtpr == 512 and bucket in (256, 512) else (0, False)
        ), bucket
        # shared_in: an FP8 row is twice the bytes, so the 512-token runtime keeps 5 XCDs of producers.
        assert k1.shared_dispatch_cu == (
            (160 if mtpr == 512 else 128) if on else 0
        ), bucket
        assert k1.shared_dispatch_xcd == on, bucket
        assert k1.shared_tile == ((128, 64, 128) if on else ()), bucket
        assert k2.comb_hot_reducers == (512 if on else 0), bucket


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize(
    "shape",
    ({}, V41_FLASH_EP8_SHAPE, V41_FLASH_EP4_SHAPE, V41_FLASH_EP2_SHAPE),
    ids=("v4_pro_ep8", "v41_flash_ep8", "v41_flash_ep4", "v41_flash_ep2"),
)
def test_small_m_ring_geometry(shape, quant):
    """Every small-input kernel runs the ring GEMM cores (32-row m-tiles up to 128 tokens an EP group, else 64;
    256-wide GEMM1 units and GEMM2 tiles) on a co-resident grid: two CTAs a CU need two waves a SIMD.
    """
    world_size = shape.get("world_size", 8)
    for mtpr in (256, 512):
        for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
            config = select_tuned_config(bucket, mtpr, quant=quant, **shape)
            s1, s2 = config.stage1, config.stage2
            block_m = 32 if bucket * world_size <= 128 else 64
            assert s1.sort_block_m == s2.block_m == block_m, (mtpr, bucket)
            assert s1.tile_n == 64 * s1.num_waves and s2.block_n == 256, (mtpr, bucket)
            grid_mult = min(s1.grid_mult, 2)
            assert grid_mult == 1 or s1.waves_per_eu_hint >= 2, (mtpr, bucket)


def test_ep4_dispatch_cus_cover_two_expert_waves():
    """96 experts a rank are two 64-expert waves: twice the EP8 producers of the untuned kernel, capped at 224 (the
    buckets of the EP4 per-bucket table take its producer count)."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        _V41_FLASH_EP4_SMALL_KNOBS,
        _fixed_dispatch_cu,
    )

    for tokens in (1, 4, 8, 16, 32, 64, 128, 256, 512):
        ep8 = _fixed_dispatch_cu(tokens)
        ep4 = select_tuned_config(
            tokens, 512, **V41_FLASH_EP4_SHAPE
        ).stage1.num_dispatch_cu
        table = _V41_FLASH_EP4_SMALL_KNOBS.get(tokens, {}).get("stage1", {})
        assert ep4 == table.get("num_dispatch_cu", min(224, 2 * ep8)), tokens
    # 96 from the 4096 bucket (recorded prefill routing).
    for tokens, cus in ((2048, 192), (4096, 96), (8192, 96), (16384, 96)):
        assert (
            select_tuned_config(
                tokens, 16384, **V41_FLASH_EP4_SHAPE
            ).stage1.num_dispatch_cu
            == cus
        )


@pytest.mark.parametrize("mtpr", (256, 512))
def test_small_m_token_rows_live_in_the_payload_arena(mtpr):
    """The token rows sit past the fixed slots of the payload arena, inside u32 buffer offsets."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
        _TOKEN_REGION_END,
        SmallMRuntime,
    )

    def rows(world_size, model_dim, inter_dim):
        return SmallMRuntime.payload_capacity(
            world_size=world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=384,
            topk=6,
            max_tok_per_rank=mtpr,
        )

    ep8 = rows(8, 7168, 3072)
    ep4 = rows(4, 5120, 2304)
    # Every layout adds one row per (source rank, token) to the fixed slots.
    assert ep8[1] == 48 * (8 * mtpr) + 256 + 8 * mtpr
    assert ep8[1] * ep8[2] <= _TOKEN_REGION_END
    assert ep4[1] == 96 * (4 * mtpr) + 256 + 4 * mtpr
    assert ep4[1] * ep4[2] <= _TOKEN_REGION_END
    ep8f = rows(8, 5120, 2304)
    assert ep8f[1] == 48 * (8 * mtpr) + 256 + 8 * mtpr
    assert ep8f[1] * ep8f[2] <= _TOKEN_REGION_END


def test_route_payload_sharing():
    """The EP8 V4.1-Flash large-input runtime ends with an all-rank barrier, so it shares the instance's payload
    arena; the EP4 and EP8 V4-Pro small- (tok_done) and large-input (comb_tok_wait) runtimes can end before their
    peers, so they keep their own.
    """
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import LargeMRuntime
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime

    ep8 = {
        "world_size": 8,
        "model_dim": 7168,
        "inter_dim": 3072,
        "experts": 384,
        "topk": 6,
    }
    ep4 = {
        "world_size": 4,
        "model_dim": 5120,
        "inter_dim": 2304,
        "experts": 384,
        "topk": 6,
    }
    for mtpr in DEFAULT_SMALL_M_MTPRS:
        assert not SmallMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep8)
        assert not SmallMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep4)
    for mtpr in LARGE_M_MTPRS:
        assert not LargeMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep8)
        assert not LargeMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep4)
    # EP8 V4.1-Flash takes EP4's tok_done (its small-input runtime keeps its own payload) but not its
    # comb_tok_wait (the large-input runtime shares the instance's payload arena), except at the smallest
    # capacity, whose decode tune starts the combine per token.
    ep8f = dict(ep8, model_dim=5120, inter_dim=2304)
    for mtpr in DEFAULT_SMALL_M_MTPRS:
        assert not SmallMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep8f)
    for mtpr in LARGE_M_MTPRS:
        assert LargeMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep8f) == (
            mtpr > 1024
        )


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("mtpr", (256, 512))
def test_ep2_small_m_buckets_share_one_protocol(mtpr, quant):
    """EP2 V4.1-Flash: one launch protocol over every bucket and one GEMM2 block_n over the tok_done buckets."""
    protocols, tok_done_block_n = set(), set()
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
        config = select_tuned_config(bucket, mtpr, quant=quant, **V41_FLASH_EP2_SHAPE)
        k = config.fused_stage1
        protocols.add(
            (
                bool(k.direct_done),
                k.tok_counters,
                k.bf16_head_tokens,
            )
        )
        assert not k.tok_done or k.tok_counters
        # Producers are split evenly over the 2 destinations and leave consumers.
        assert 0 < config.stage1.num_dispatch_cu < 256, bucket
        assert config.stage1.num_dispatch_cu % 2 == 0, bucket
        if k.tok_done:
            tok_done_block_n.add(config.stage2.block_n)
    assert protocols == {(True, True, 4)}
    assert len(tok_done_block_n) == 1


def test_ep2_large_m_config():
    """EP2 V4.1-Flash large-input kernel: producers below the CU count and split over the 2 destinations, and a
    batched dispatch, whose token-scale reads are bounded by the scale buffer (they fault otherwise).
    """
    for mtpr in LARGE_M_MTPRS:
        config = select_tuned_config(mtpr, mtpr, **V41_FLASH_EP2_SHAPE)
        assert 0 < config.stage1.num_dispatch_cu < 256
        assert config.stage1.num_dispatch_cu % 2 == 0
        assert config.fused_stage1.batch_rows
    # EP4 and EP8 V4.1-Flash (whose tune builds on EP4's) and the EP8 hidden-7168 tune batch their rows too, so their
    # reads are bounded as well (batched reads always are).
    for shape in (V41_FLASH_EP4_SHAPE, V41_FLASH_EP8_SHAPE, KIMI_K26_SHAPE):
        for mtpr in LARGE_M_MTPRS:
            knobs = select_tuned_config(mtpr, mtpr, **shape).fused_stage1
            assert knobs.batch_rows


@pytest.mark.parametrize("mtpr", (256, 512))
def test_ep2_small_m_token_rows_live_in_the_payload_arena(mtpr):
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
        _TOKEN_REGION_END,
        SmallMRuntime,
    )

    _nvm, rows, row_bytes, _ = SmallMRuntime.payload_capacity(
        world_size=2,
        model_dim=5120,
        inter_dim=2304,
        experts=384,
        topk=6,
        max_tok_per_rank=mtpr,
    )
    assert rows == 192 * (2 * mtpr) + 256 + 2 * mtpr
    assert rows * row_bytes <= _TOKEN_REGION_END


def test_ep2_routes_keep_their_own_payload():
    """The EP2 small- (tok_done) and large-input (comb_tok_wait) runtimes can end before their peer."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import LargeMRuntime
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime

    ep2 = {
        "world_size": 2,
        "model_dim": 5120,
        "inter_dim": 2304,
        "experts": 384,
        "topk": 6,
    }
    for mtpr in DEFAULT_SMALL_M_MTPRS:
        assert not SmallMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep2)
    for mtpr in LARGE_M_MTPRS:
        assert not LargeMRuntime.ends_all_ranks(max_tok_per_rank=mtpr, **ep2)


@pytest.mark.parametrize("mtpr", MTPRS)
def test_ep2_route_for_every_max_tokens(mtpr):
    """EP2 V4.1-Flash: small-input up to 512 rows a rank, large-input beyond at every large capacity."""
    plan = build_mega_moe_bundle_plan(
        mtpr,
        experts_per_rank=192,
        model_dim=5120,
        inter_dim=2304,
        world_size=2,
        small_m_mtprs=DEFAULT_SMALL_M_MTPRS,
        large_m=mtpr in LARGE_M_MTPRS,
    )
    for max_tokens in sorted({0, 1, 256, 257, 512, 513, 1024, mtpr - 1, mtpr}):
        if not 0 <= max_tokens <= mtpr:
            continue
        route, capacity = plan.route_for(max_tokens)
        if max_tokens <= plan.small_m_mtprs[-1]:
            assert route == ROUTE_SMALL_M, max_tokens
        elif plan.large_m:
            assert (route, capacity) == (ROUTE_LARGE_M, mtpr), max_tokens
        else:
            assert (route, capacity) == (ROUTE_STAGED, mtpr), max_tokens


# The EP2 V4.1-Flash fused configs (_tune_v41_flash_ep2_small / _large). On a mismatch the assertion shows the
# current table.
_EP2_FUSED_DIGEST = "cd91845b8b5b79418e851bbd05b44383006ea8a28fbedd3d38712d9143e3a6d0"


def test_ep2_fused_configs_unchanged():
    table = {}
    for mtpr in (256, 512):
        for tokens in sorted(
            {t for m, t in _FUSED_CASES if m == mtpr}
            | {b for b in FUSED_TOKEN_BUCKETS if b <= mtpr}
        ):
            table[(mtpr, tokens)] = _knob_table(
                select_tuned_config(tokens, mtpr, **V41_FLASH_EP2_SHAPE)
            )
    for mtpr in (8192, 16384):
        table[(mtpr, mtpr)] = _knob_table(
            select_tuned_config(mtpr, mtpr, **V41_FLASH_EP2_SHAPE)
        )
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _EP2_FUSED_DIGEST, table


_ROUTED_LAYOUTS = {
    "v4_pro_ep8": {
        "world_size": 8,
        "experts_per_rank": 48,
        "model_dim": 7168,
        "inter_dim": 3072,
    },
    "v41_flash_ep8": V41_FLASH_EP8_SHAPE,
    "v41_flash_ep4": V41_FLASH_EP4_SHAPE,
    "v41_flash_ep2": V41_FLASH_EP2_SHAPE,
    **{
        f"v41_flash_ep{world}_r{redundant}": _v41_flash_shape(world, redundant)
        for world, redundants in V41_FLASH_ROUTED_REDUNDANT.items()
        for redundant in redundants
    },
    "r1_v3_ep8": R1_V3_SHAPE,
    # EP8 Kimi-K3: 896 experts (112 a rank), 3584x3072 (_ROUTED_INSTANCE_KW: top-16, SiTUv2).
    "kimi_k3_ep8": {
        "world_size": 8,
        "experts_per_rank": 112,
        "model_dim": 3584,
        "inter_dim": 3072,
    },
}
# The MegaMoEV2 arguments besides the shape a routed layout's instance takes: top-6 with SwiGLU clamped at 10 unless
# listed; EP8 DeepSeek-R1 / V3 runs top-8 without a clamp, EP8 Kimi-K3 top-16 with SiTUv2 (the K3 checkpoint's
# constants) without a clamp.
_ROUTED_INSTANCE_KW = {
    "r1_v3_ep8": {"topk": R1_V3["topk"], "swiglu_limit": R1_V3["swiglu_limit"]},
    "kimi_k3_ep8": {
        "topk": 16,
        "swiglu_limit": 0.0,
        "act": aot.K3_ACT,
        "situ_beta": aot.K3_SITU_BETA,
        "situ_linear_beta": aot.K3_SITU_LINEAR_BETA,
    },
}


def _routed_instance_kw(layout):
    return _ROUTED_INSTANCE_KW.get(layout, {"topk": 6, "swiglu_limit": 10.0})


@pytest.mark.parametrize("mtpr", (128, 1024, 4096, 8192, 16384, 32768))
@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", sorted(_ROUTED_LAYOUTS))
def test_routed_instance_routes(layout, quant, mtpr):
    """A routed instance (built offline, as the AOT replay does) serves up to 512 rows a rank through the
    small-input route and, at a large-input capacity, every other call through the large-input route, for both
    quants. The A4W4 fused routes send FP4 payload rows and write an FP8 GEMM1 output, which the shared
    GEMM1-output arena must hold (the staged A4W4 route writes FP4). A SiTUv2 layout (EP8 Kimi-K3) passes its act
    and constants to both fused runtimes."""
    import torch

    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl.kernels.flydsl_dispatch_combine_intranode_op import (
        group_major_capacity,
    )
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import LargeMRuntime
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_stage1 import stage1_output_nbytes

    shape = _ROUTED_LAYOUTS[layout]
    world, epr = shape["world_size"], shape["experts_per_rank"]
    model_dim, inter_dim = shape["model_dim"], shape["inter_dim"]
    inst = _routed_instance_kw(layout)
    topk = inst["topk"]
    job = {
        "experts_per_rank": epr,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "w1_gate_up": "interleaved",
    }
    device = torch.device("cuda", 0)
    with dry_run(aot.ARCH, aot.NUM_CU, name=aot.DEVICE_NAME), aot._fake_shmem(device):
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

        moe = MegaMoEV2(
            rank=0,
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=world * epr,
            quant=quant,
            max_tok_per_rank=mtpr,
            routed=True,
            **inst,
            **aot._weights(job, device),
        )
    plan = moe._bundle_plan
    if inst.get("act") == "situv2":
        situ = {k: inst[k] for k in ("situ_beta", "situ_linear_beta")}
        if moe._large_m is not None:
            assert moe._large_m._act_kw == {"act": "situv2", **situ}
        for runtime in moe._small_m_runtimes:
            assert runtime.act == "situv2" and runtime._situ_kw == situ
    small = small_m_mtprs_for(mtpr)
    assert plan.small_m_mtprs == small
    large = mtpr in LARGE_M_MTPRS
    assert plan.large_m == large == (moe._large_m is not None)
    assert large == (mtpr != 128)
    row_bytes = model_dim // 2 if quant == "a4w4" else model_dim
    a_dtype = "fp4" if quant == "a4w4" else "fp8"
    if large:
        runtime = moe._large_m
        assert runtime._a_dtype == a_dtype
        assert runtime._s1_op.row_bytes == row_bytes
        assert runtime._s1_rx.shape[1] == row_bytes
        # The large-input route quantizes into the staged route's buffers, as bytes for FP4.
        assert runtime._quant_x.shape == (mtpr, row_bytes)
        assert runtime._quant_x.dtype == (
            torch.uint8 if quant == "a4w4" else torch.float8_e4m3fn
        )
        assert (
            stage1_output_nbytes(runtime._s1_nvm, inter_dim, "fp8")[0]
            <= moe._s1_output_arena[0].numel()
        )
    for runtime in moe._small_m_runtimes:
        assert runtime._s1_op.row_bytes == row_bytes
        assert runtime._s1_rx.shape[1] == row_bytes
        assert (
            stage1_output_nbytes(runtime._s1_nvm, inter_dim, "fp8")[0]
            <= moe._s1_output_arena[0].numel()
        )
    # The shared payload arena holds exactly the largest of the routes that share it (a fused_only plan: not the
    # staged route, which it builds only at a pinned staged call, with storage of its own).
    cfg = moe.comb_cfg
    staged = group_major_capacity(
        world_size=world,
        hidden_dim=model_dim,
        max_tok_per_rank=mtpr,
        experts_per_rank=epr,
        topk=topk,
        data_type=cfg.dispatch_dtype,
        unit_size=cfg.gm_unit_size,
        scale_dim=cfg.scale_dim,
        scale_type_size=cfg.scale_type_size,
        compact=cfg.gm_compact,
        indexed_payload=cfg.gm_indexed_payload,
    )
    assert staged[2] == row_bytes
    fused = {
        "world_size": world,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "experts": world * epr,
        "topk": topk,
    }
    shared = ([] if plan.fused_only else [staged]) + [
        SmallMRuntime.payload_capacity(max_tok_per_rank=m, a_dtype=a_dtype, **fused)
        for m in moe._small_m_shared
    ]
    if moe._large_m_shares_payload:
        shared.append(
            LargeMRuntime.payload_capacity(
                max_tok_per_rank=mtpr, a_dtype=a_dtype, **fused
            )
        )
    if shared:
        assert moe._payload_arena.rx_bytes == max(
            rows * rb for _, rows, rb, _ in shared
        )
    else:
        assert moe._payload_arena is None
    for max_tokens in (0, 1, 128, 129, 256, 257, 512, 513, 4096, mtpr):
        if max_tokens > mtpr:
            continue
        route, capacity = moe._route(min(max_tokens, 1), max_tokens)
        if max_tokens <= min(small[-1], plan.small_m_max_tokens):
            assert route == ROUTE_SMALL_M, max_tokens
            assert capacity == min(m for m in small if m >= max_tokens)
        else:
            assert (route, capacity) == (ROUTE_LARGE_M, mtpr), max_tokens
        # m_tile(): the small-input route's config follows the rank's rows, the large-input route's max_tokens.
        for rows in sorted({min(max_tokens, 1), max_tokens}):
            if route == ROUTE_SMALL_M:
                tokens, config_mtpr = rows, capacity
            else:
                tokens, config_mtpr = max(max_tokens, LARGE_M_MIN_TOKENS), mtpr
            config = select_tuned_config(
                tokens,
                config_mtpr,
                world_size=world,
                experts_per_rank=epr,
                model_dim=model_dim,
                inter_dim=inter_dim,
                quant=quant,
            )
            assert moe.m_tile(max_tokens, rows) == config.stage1.sort_block_m, (
                max_tokens,
                rows,
            )
    # Without max_tokens: the staged route, except on a fused_only plan (EP8 Kimi-K3, staged route not built), where
    # it is a call of the instance capacity.
    if plan.fused_only:
        assert moe.comb_op is None and moe._s1_op is None
        assert moe._route(1, None) == moe._route(1, mtpr)
        if large:
            assert moe._large_m.mtpr == mtpr
            assert (
                moe.m_tile(None, 1)
                == moe._large_m.launch_config(mtpr).stage1.sort_block_m
            )
    else:
        assert moe._route(1, None) == (ROUTE_STAGED, mtpr)


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", sorted(_ROUTED_LAYOUTS))
def test_routed_calls_never_stage(layout, quant):
    """On a fused layout every call of a routed instance (both fused routes built) at a power-of-two capacity up to
    32768 that passes max_tokens takes a fused route: the small-input route up to 512 rows a rank, the large-input
    route for the rest, launching a config its runtime builds. Without the small-input route (small_m_mtprs=()) the
    large-input route takes every call from capacity 1024; below it no fused route does.
    """
    shape = _ROUTED_LAYOUTS[layout]
    for log2 in range(16):
        mtpr = 1 << log2
        plan = build_mega_moe_bundle_plan(
            mtpr,
            a_dtype="fp4" if quant == "a4w4" else "fp8",
            small_m_mtprs=DEFAULT_SMALL_M_MTPRS,
            large_m=mtpr in LARGE_M_MTPRS,
            **shape,
        )
        no_small = build_mega_moe_bundle_plan(
            mtpr,
            a_dtype="fp4" if quant == "a4w4" else "fp8",
            large_m=mtpr in LARGE_M_MTPRS,
            **shape,
        )
        built = large_m_buckets(mtpr)
        for max_tokens in range(mtpr + 1):
            route, _ = plan.route_for(max_tokens)
            assert route != ROUTE_STAGED, (mtpr, max_tokens)
            if route == ROUTE_LARGE_M:
                bucket = nearest_token_bucket(
                    max(max_tokens, LARGE_M_MIN_TOKENS), FUSED_TOKEN_BUCKETS
                )
                assert bucket in built, (mtpr, max_tokens)
            assert no_small.route_for(max_tokens) == (
                (ROUTE_LARGE_M, mtpr) if mtpr in LARGE_M_MTPRS else (ROUTE_STAGED, mtpr)
            ), (mtpr, max_tokens)
        assert plan.fused_only == (layout == "kimi_k3_ep8")


@pytest.mark.parametrize("mtpr", LARGE_M_MTPRS)
@pytest.mark.parametrize("layout", sorted(_ROUTED_LAYOUTS))
def test_large_m_a4w4_config_geometry(layout, mtpr):
    """The A4W4 large-input kernel's config (its layout's A8W4 config unless tuned for A4W4): a GEMM2 reading FP8,
    whole-wave FP4 A copies, and the A8W4 payload geometry other than the row bytes while the A4W4 tune keeps the
    knobs that size the runtime (large_m_runtime_knobs).
    """
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import large_m_runtime_knobs
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import (
        LargeMRuntime,
        _row_block_split,
        large_m_kernel_specs,
    )

    shape = _ROUTED_LAYOUTS[layout]
    world, epr = shape["world_size"], shape["experts_per_rank"]
    model_dim, inter_dim = shape["model_dim"], shape["inter_dim"]
    topk = _routed_instance_kw(layout)["topk"]
    fused = {
        "world_size": world,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "experts": world * epr,
        "topk": topk,
        "max_tok_per_rank": mtpr,
    }
    fp8 = LargeMRuntime.payload_capacity(a_dtype="fp8", **fused)
    fp4 = LargeMRuntime.payload_capacity(a_dtype="fp4", **fused)
    assert fp8[2] == model_dim and fp4[2] == model_dim // 2
    config = select_tuned_config(mtpr, mtpr, quant="a4w4", **shape)
    if large_m_runtime_knobs(config) == large_m_runtime_knobs(
        select_tuned_config(mtpr, mtpr, **shape)
    ):
        assert (fp4[0], fp4[1], fp4[3]) == (fp8[0], fp8[1], fp8[3])
    s2_spec, _ = large_m_kernel_specs(
        config,
        model_dim=model_dim,
        inter_dim=inter_dim,
        topk=topk,
        npes=world,
        mtpr=mtpr,
        experts_per_rank=epr,
        num_valid_max=fp4[0],
    )
    # GEMM2 reads the FP8 GEMM1 output for both quants.
    assert dict(s2_spec)["a_dtype"] == "fp8"
    # The dispatch copies a token row in 64-lane column blocks of 1024 values (a dwordx4 a lane for FP8, a dwordx2
    # for FP4), then a partial block: 512 values of Kimi-K3's 3584 (_row_block_split). The payload producer's
    # wave_tasks copies whole blocks only (it asserts there is no tail), so no config of a row with a tail takes it.
    for unit_i32, row_bytes in ((4, model_dim), (2, model_dim // 2)):
        tiling = (model_dim // 1024, model_dim % 1024 // 16)
        assert _row_block_split(row_bytes // 4, unit_i32) == tiling
    if model_dim % 1024:
        for quant in ("a8w4", "a4w4"):
            for bucket in large_m_buckets(mtpr):
                tuned = select_fused_config(bucket, mtpr, quant=quant, **shape)
                assert not tuned.fused_stage1.wave_tasks, (quant, bucket)
    # The GEMM1 tiles copy whole 64-chunk waves of 16-byte A chunks (FP4 K-steps are 128 bytes).
    k1 = config.fused_stage1
    sbm = config.stage1.sort_block_m
    rows = [sbm]
    if k1.short_tail_rows:
        rows.append(k1.short_tail_rows)
    if k1.mid_tail_rows:
        rows.append(k1.mid_tail_rows)
    if k1.fold_tail:
        rows.append(sbm + k1.short_tail_rows)
    for tile_rows in rows:
        assert tile_rows * (128 // 16) % 64 == 0, tile_rows


def test_fused_config_quant():
    with pytest.raises(ValueError, match="quant"):
        select_tuned_config(1, 512, quant="a16w4")
    # Every fused route and layout serves A4W4 with a config of its own selection.
    for shape in ({}, V41_FLASH_EP4_SHAPE, V41_FLASH_EP2_SHAPE, V41_FLASH_EP8_SHAPE):
        for mtpr in (512, 16384):
            config = select_tuned_config(1, mtpr, quant="a4w4", **shape)
            assert config.p2p_quant == select_tuned_config(1, mtpr, **shape).p2p_quant


_FUSED_SHAPES = ({}, V41_FLASH_EP4_SHAPE, V41_FLASH_EP2_SHAPE, V41_FLASH_EP8_SHAPE)


def test_large_m_buckets():
    assert large_m_buckets(1024) == (512, 1024)
    assert large_m_buckets(16384) == (512, 1024, 2048, 4096, 8192, 16384)
    assert large_m_buckets(32768) == (512, 1024, 2048, 4096, 8192, 16384, 32768)


_EP4_PREFILL_STAGE1 = (
    "hist_wave_groups",
    "plan_spread",
    "ordered_senders",
    "a_look",
    "final_a_align",
    "srcmap_uniform",
    "rows_batch",
    "ascale_wide",
    "claim_batch",
    "w_early",
    "trim_groups",
    "skew_den",
    "shared_fused",
    "shared_kernel_16ths",
)
_EP4_PREFILL_STAGE2 = ("unit128", "unit128_a_look", "ret_merge")


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("shape", _FUSED_SHAPES)
def test_large_m_bucket_configs_share_the_runtime_knobs(shape, quant):
    """A large-input call launches the config of its EP-wide max_tokens; the runtime's buffers and the routes'
    shared storage follow the capacity's config, so every bucket keeps its runtime knobs. A8W4 runs one config
    per capacity but EP8 V4.1-Flash (below) and the EP4 / EP2 V4.1-Flash
    tunes, whose buckets up to 2048 tokens keep streamed W1 loads and GEMM2 claim groups of 8 (stage1.b_nt,
    fused_stage2.m_group) and which
    take their prefill knobs (merged return rows among them) from 4096 tokens, with their skew threshold and the
    in-kernel shared expert at the 4096 / 8192 buckets (EP4: 96 producers there; EP2: early_p 5 from 8192).
    """
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import large_m_runtime_knobs

    for mtpr in LARGE_M_MTPRS:
        capacity = select_tuned_config(mtpr, mtpr, quant=quant, **shape)
        for bucket in large_m_buckets(mtpr):
            config = select_tuned_config(bucket, mtpr, quant=quant, **shape)
            assert large_m_runtime_knobs(config) == large_m_runtime_knobs(capacity)
            if quant == "a8w4":
                if shape in (V41_FLASH_EP4_SHAPE, V41_FLASH_EP2_SHAPE):
                    k1, k2 = capacity.fused_stage1, capacity.fused_stage2
                    same = replace(
                        config,
                        stage1=replace(
                            config.stage1,
                            b_nt=capacity.stage1.b_nt,
                            num_dispatch_cu=capacity.stage1.num_dispatch_cu,
                        ),
                        fused_stage1=replace(
                            config.fused_stage1,
                            **{name: getattr(k1, name) for name in _EP4_PREFILL_STAGE1},
                        ),
                        fused_stage2=replace(
                            config.fused_stage2,
                            m_group=k2.m_group,
                            early_p=k2.early_p,
                            **{name: getattr(k2, name) for name in _EP4_PREFILL_STAGE2},
                        ),
                    )
                    assert _no_fresh(same) == _no_fresh(capacity), (mtpr, bucket)
                    rows = 3 if shape == V41_FLASH_EP4_SHAPE else 5
                    assert config.fused_stage2.ret_merge == (
                        rows if bucket >= 4096 else 0
                    )
                    if shape == V41_FLASH_EP2_SHAPE:
                        assert config.fused_stage2.early_p == (
                            5 if bucket >= 8192 else 7
                        )
                elif shape == V41_FLASH_EP8_SHAPE and bucket <= 1024:
                    # The decode buckets: the A4W4 decode tune (test_large_m_capacities_share_one_tune), with its
                    # in-kernel shared expert; the smallest capacity's ordered senders skip the unit ahead of the
                    # gate and its skewed launches the plan consumers'.
                    assert config == select_tuned_config(
                        1024, mtpr, quant=quant, **shape
                    ), bucket
                    free = mtpr == 1024
                    assert config.fused_stage1.shared_fused[:4] == (
                        128,
                        128,
                        256,
                        111 if free else 159,
                    )
                    assert config.fused_stage1.shared_fused_skew == (
                        (0, 0) if free else ()
                    )
                    assert config.fused_stage2.unit128_gate
                elif shape == V41_FLASH_EP8_SHAPE:
                    # shared_in: the kernel computes the shared expert at 2048 / 4096 / 8192 tokens (wide units).
                    prefill = True
                    plan = config.fused_stage1.shared_fused
                    assert bool(plan) == (bucket in (2048, 4096, 8192)), bucket
                    assert not plan or plan[:4] == (64, 256, 512, 96)
                    # At 8192 the dense launches compute 12/16 of the rows.
                    assert config.fused_stage1.shared_kernel_16ths == (
                        4 if bucket == 8192 else 16
                    )
                    reference = select_tuned_config(
                        2048 if prefill else 1024, 16384, quant=quant, **shape
                    )
                    assert _no_fresh(
                        replace(
                            config,
                            fused_stage1=replace(
                                config.fused_stage1,
                                shared_fused=reference.fused_stage1.shared_fused,
                                shared_kernel_16ths=16,
                            ),
                        )
                    ) == _no_fresh(reference), (mtpr, bucket)
                    assert config.fused_stage1.plan_spread == prefill
                    assert config.fused_stage2.unit128 == (2 if prefill else 0)
                    assert not config.fused_stage2.ret_merge
                else:
                    assert config == capacity, (mtpr, bucket)


# The A4W4 fused configs (_tune_a4w4_small / _tune_a4w4_large on each layout's A8W4 tune), and both quants of EP8
# Kimi-K3: every small-input bucket at MTPR 256 and 512, and every large-input capacity pinned with them
# (_DIGEST_LARGE_MTPRS; the others launch the configs of 16384, test_large_m_capacities_share_one_tune) at each of
# its token buckets. On a mismatch the assertion shows the current table.
_DIGEST_LARGE_MTPRS = {
    "v4_pro_ep8": (1024, 2048, 4096, 8192, 16384),
    "v41_flash_ep8": (1024, 2048, 4096, 8192, 16384),
    "v41_flash_ep4": (8192, 16384),
    "v41_flash_ep2": (8192, 16384),
    "r1_v3_ep8": (1024, 2048, 4096, 8192, 16384, 32768),
    "kimi_k3_ep8": LARGE_M_MTPRS,
}
_A4W4_FUSED_DIGESTS = {
    "v4_pro_ep8": "d11e44f68a1f01020859bcc457d32d93cd6cb4dffb3b4d51401af6c0ba4bf0d0",
    "v41_flash_ep8": "fea2bba619ecfae76780f3e010d470f26b4b2bd514b19a778404a85384de03f8",
    "v41_flash_ep4": "0b70fb3eb45b2b8ae707240bfe37fb630ddccdb79d135c998ef39ca7af8f8130",
    "v41_flash_ep2": "33f3d469fa5c059ce6cffc285e4a2adf967fc55e05c737fc4111a78fd84f90da",
    "r1_v3_ep8": "abf931f945aa3b4d89b6c998026505d25b342da3eb70f7ae9fa408718a09bc95",
    "kimi_k3_ep8": "f4b2fa2386fdde8e86dfe760c38a6f11a88a6beacf9682bef97cfbae318ddf88",
}
_A8W4_FUSED_DIGESTS = {
    "kimi_k3_ep8": "4b90aa6488619c09acfff62548a3b428a69af96961627a48883fa56577b4da3a",
}
_ROUTED_FUSED_DIGESTS = {
    **{(layout, "a4w4"): d for layout, d in _A4W4_FUSED_DIGESTS.items()},
    **{(layout, "a8w4"): d for layout, d in _A8W4_FUSED_DIGESTS.items()},
}


def _fused_digest_table(layout, quant):
    shape = _ROUTED_LAYOUTS[layout]
    table = {}
    for mtpr in (256, 512):
        for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
            table[(mtpr, bucket)] = _knob_table(
                select_tuned_config(bucket, mtpr, quant=quant, **shape)
            )
    for mtpr in _DIGEST_LARGE_MTPRS[layout]:
        for bucket in large_m_buckets(mtpr):
            table[(mtpr, bucket)] = _knob_table(
                select_tuned_config(bucket, mtpr, quant=quant, **shape)
            )
    return table


@pytest.mark.parametrize("layout, quant", sorted(_ROUTED_FUSED_DIGESTS))
def test_routed_fused_configs_unchanged(layout, quant):
    table = _fused_digest_table(layout, quant)
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _ROUTED_FUSED_DIGESTS[(layout, quant)], table


def test_r1_v3_quants_take_one_tune():
    """R1 (A4W4) and V3 (A8W4) take one tune, so the A4W4 digest pins both quants."""
    assert _fused_digest_table("r1_v3_ep8", "a8w4") == _fused_digest_table(
        "r1_v3_ep8", "a4w4"
    )


# Muse Spark's large-input A4W4 configs at every capacity and bucket.
_MUSE_SPARK_FUSED_DIGESTS = {
    8: "1d337c05c01383beb14ff6f7ffa7043a51769a0141301e3ecbbcdb70a15ba0dd",
    4: "7a7a10573882de932eeb6e7224172f63c8f371f8e096ba7597def618d08e98f5",
}


@pytest.mark.parametrize("world", MUSE_SPARK_WORLDS)
def test_muse_spark_fused_configs_unchanged(world):
    table = {
        (mtpr, bucket): _knob_table(
            select_fused_config(bucket, mtpr, quant="a4w4", **_muse_spark_shape(world))
        )
        for mtpr in LARGE_M_MTPRS
        for bucket in large_m_buckets(mtpr)
    }
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _MUSE_SPARK_FUSED_DIGESTS[world], table


@pytest.mark.parametrize(
    "layout",
    sorted(name for name in _ROUTED_LAYOUTS if name.startswith("v41_flash_ep8")),
)
def test_v41ep8_a4w4_large_1024_gemm2_hand_over(layout):
    """EP8 V4.1-Flash A4W4 at the large-input capacity of 1024 (with EPLB replicas too): every bucket's early GEMM2
    workgroups leave GEMM1 after 4/16 of it on either schedule (early_p 3 -> 4, early_p_base 16 -> 4 from the
    previous values). A8W4 and the larger capacities keep 5 / 16.
    """
    shape = _ROUTED_LAYOUTS[layout]
    for bucket in large_m_buckets(1024):
        config = select_fused_config(bucket, 1024, quant="a4w4", **shape)
        assert (config.fused_stage2.early_p, config.fused_stage2.early_p_base) == (
            4,
            4,
        ), bucket
        a8w4 = select_fused_config(bucket, 1024, quant="a8w4", **shape)
        assert (a8w4.fused_stage2.early_p, a8w4.fused_stage2.early_p_base) == (5, 16)
        for mtpr in (2048, 16384):
            other = select_fused_config(bucket, mtpr, quant="a4w4", **shape)
            assert (other.fused_stage2.early_p, other.fused_stage2.early_p_base) == (
                5,
                16,
            )


def test_v41ep8_a4w4_large_1024_only_the_hand_over_changed():
    """Setting the two hand-over knobs of the A4W4 MTPR-1024 configs back to the previous literals (early_p 3,
    early_p_base 16) reproduces the previous v41_flash_ep8 A4W4 digest: nothing else in the table changed.
    """
    shape = _ROUTED_LAYOUTS["v41_flash_ep8"]
    table = {}
    for mtpr in (256, 512):
        for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
            table[(mtpr, bucket)] = _knob_table(
                select_fused_config(bucket, mtpr, quant="a4w4", **shape)
            )
    for mtpr in _DIGEST_LARGE_MTPRS["v41_flash_ep8"]:
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant="a4w4", **shape)
            if mtpr == 1024:
                config = replace(
                    config,
                    fused_stage2=replace(
                        config.fused_stage2, early_p=3, early_p_base=16
                    ),
                )
            table[(mtpr, bucket)] = _knob_table(config)
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert (
        digest == "c96922441647d3128d9e249236c802f478279a7da331ea873f47aa5d3b1eb48d"
    ), table


@pytest.mark.parametrize("mtpr", (1024, 16384))
def test_v41ep8_a4w4_small_buckets_skew_knobs(mtpr):
    """The EP8 V4.1-Flash A4W4 buckets up to 1024 tokens presend a skewed rank's rows and keep a hot expert's W1
    cached, and so do A8W4's at the capacity of 1024; the larger buckets and A8W4's other capacities do not.
    """
    for bucket in large_m_buckets(mtpr):
        a4 = select_tuned_config(
            bucket, mtpr, quant="a4w4", **V41_FLASH_EP8_SHAPE
        ).fused_stage1
        expected = (1024, True) if bucket <= 1024 else (0, False)
        assert (a4.presend_all_tokens, a4.multi_tile_cached_w) == expected, bucket
        a8 = select_tuned_config(
            bucket, mtpr, quant="a8w4", **V41_FLASH_EP8_SHAPE
        ).fused_stage1
        assert (a8.presend_all_tokens, a8.multi_tile_cached_w) == expected, bucket


def test_m_tile_without_max_tokens_is_the_staged_route():
    """m_tile(None, rows) describes forward(max_tokens=None): the staged route's config of the rank's rows."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)
    moe.mtpr, moe._bundle_plan = 8192, _plan(8192)
    for rows in (1, 7, 300, 8192):
        expected = select_mega_moe_config(rows, 8192).stage1.sort_block_m
        assert moe.m_tile(None, rows) == expected, rows
    assert moe.m_tile() == select_mega_moe_config(8192, 8192).stage1.sort_block_m


def _production_profiles():
    """aiter.aot.flydsl.mega_moe.production_jobs keyed (world_size, experts_per_rank, model_dim, inter_dim, topk,
    quant, combine_wire)."""
    from aiter.aot.flydsl import mega_moe as aot

    profiles = {}
    for job in aot.production_jobs():
        key = (
            job["world_size"],
            job["experts_per_rank"],
            job["model_dim"],
            job["inter_dim"],
            job["topk"],
            job["quant"],
            job["combine_wire"],
        )
        profiles[key] = job
    return aot, profiles


def test_production_profiles_route_fused():
    """Every production profile, routed as ATOM builds it (aiter.aot.flydsl.mega_moe) at every power-of-two
    capacity: each call that passes max_tokens takes a fused route, launching a config its kernel has.
    """
    aot, profiles = _production_profiles()
    for key, job in sorted(profiles.items()):
        world, epr, model_dim, inter_dim, topk, quant, wire = key
        for log2 in range(MAX_MTPR_CLASS.bit_length()):
            mtpr = 1 << log2
            plan = instance_bundle_plan(
                mtpr,
                arch=aot.ARCH,
                world_size=world,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=world * epr,
                topk=topk,
                quant=quant,
                swiglu_limit=job["swiglu_limit"],
                act=job["act"],
                routed=True,
                combine_wire=wire,
            )
            launched = set()
            for max_tokens in range(1, mtpr + 1):
                route, capacity = plan.route_for(max_tokens)
                assert route != ROUTE_STAGED, (
                    key,
                    mtpr,
                    max_tokens,
                    route,
                )
                if route == ROUTE_SMALL_M:
                    launched.add((capacity, max_tokens))
                elif route == ROUTE_LARGE_M:
                    launched.add((capacity, max(max_tokens, LARGE_M_MIN_TOKENS)))
            buckets = {
                (capacity, nearest_token_bucket(rows, FUSED_TOKEN_BUCKETS))
                for capacity, rows in launched
            }
            for capacity, bucket in buckets:
                select_tuned_config(
                    bucket,
                    capacity,
                    world_size=world,
                    experts_per_rank=epr,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    quant=quant,
                )


# EP8 Kimi-K3: 896 experts (112 a rank), top-16, 3584x3072, SiTUv2 without a SwiGLU clamp.
KIMI_K3 = dict(
    V4_PRO, model_dim=3584, inter_dim=3072, experts=896, topk=16, swiglu_limit=0.0
)


def test_kimi_k3_fused_layout():
    """EP8 Kimi-K3 takes the fused routes on its tune with A8W4 and A4W4 (SiTUv2 without a clamp): the large-input
    route at every capacity past the small-input ones, one payload row a token and destination (dedup_rows), and
    GEMM2 without skip_pad at MAX_MTPR_CLASS only, where the class bytes of its top-16 m-tiles do not fit."""
    for quant in ("a8w4", "a4w4"):
        assert fused_layout_supported(**dict(KIMI_K3, quant=quant), act="situv2")
    assert _tuned(KIMI_K3)
    shape = {
        "world_size": 8,
        "experts_per_rank": 112,
        "model_dim": 3584,
        "inter_dim": 3072,
    }
    assert all(large_m_layout_mtpr(mtpr, **shape) for mtpr in LARGE_M_MTPRS)
    for quant in ("a8w4", "a4w4"):
        for mtpr in LARGE_M_MTPRS:
            for bucket in large_m_buckets(mtpr):
                config = select_tuned_config(bucket, mtpr, **shape, quant=quant)
                assert config.fused_stage1.dedup_rows
                assert config.fused_stage2.skip_pad == (mtpr < MAX_MTPR_CLASS)


def test_r1_v3_fused_layout():
    """EP8 DeepSeek-R1 / V3 take the fused routes on their tune with A4W4 (R1) and A8W4 (V3); another top-k, world
    size or inter dim is an untuned layout, fused on the default configs."""
    for quant in ("a8w4", "a4w4"):
        assert fused_layout_supported(**dict(R1_V3, quant=quant)) and _tuned(R1_V3)
    for other in (
        dict(R1_V3, topk=6),
        dict(R1_V3, world_size=4),
        dict(R1_V3, inter_dim=3072),
    ):
        assert fused_layout_supported(**other) and not _tuned(other)


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_r1_v3_large_m_configs(quant):
    """EP8 R1 / V3 large-input kernels (both quants) send a token row to a destination once and take the 128-row
    GEMM2 units, K-half-major GEMM1 K-steps (khalf_pipe) and the leaner epilogues (epi_lean bit 4, epi_vec) at every
    capacity (MAX_MTPR_CLASS included: with unit128 GEMM2 skip_pad fits there).
    """
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_tuned_config(bucket, mtpr, quant=quant, **R1_V3_SHAPE)
            assert config.fused_stage1.dedup_rows, (mtpr, bucket)
            k2 = config.fused_stage2
            assert k2.skip_pad and k2.unit128 == 1, (mtpr, bucket)
            assert k2.unit128_a_look == 1, (mtpr, bucket)
            assert config.fused_stage1.khalf_pipe, (mtpr, bucket)
            assert config.fused_stage1.epi_lean & 16 and k2.epi_vec, (mtpr, bucket)


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_r1_v3_small_m_hot_buckets(quant):
    """EP8 R1 / V3 256- and 512-token small-input knobs, both quants and capacities: n_major 2 with the flat FP8
    combine loads and wide FP8 stores; at 512 also GEMM1 pair units with column halves, GEMM2 stealing, 512
    hot-combine reducers and early GEMM2 CTAs."""
    for mtpr, bucket in ((256, 256), (512, 256), (512, 512)):
        config = select_tuned_config(bucket, mtpr, quant=quant, **R1_V3_SHAPE)
        k1, k2 = config.fused_stage1, config.fused_stage2
        assert (k1.en_order, k1.n_major, k2.comb_fp8_flat, k2.wide_fp8) == (
            7,
            2,
            True,
            True,
        ), (mtpr, bucket)
        pair = bucket == 512
        assert (k1.g1_pair, k1.n_major_halves, k1.g2_steal) == (pair,) * 3, (
            mtpr,
            bucket,
        )
        if pair:
            assert (k2.comb_hot_reducers, k2.early_k, k2.early_p) == (512, 2, 12)


# Layouts without a tune (world_size, experts, topk, model_dim, inter_dim): every world size, 64 .. 768 experts
# (8 .. 256 a rank, one to four 64-expert waves), top-1 .. top-16 (more routes than local experts too), and model
# dims that end on a half 1024-column chunk (3584, 2560, 6656).
_UNTUNED_LAYOUTS = (
    (1, 64, 1, 4096, 1536),
    (1, 256, 8, 2048, 1024),
    (2, 64, 8, 7168, 2048),
    (2, 512, 16, 3584, 2560),
    (4, 160, 6, 5120, 2048),
    (4, 256, 4, 2560, 768),
    (8, 128, 4, 4096, 1536),
    (8, 512, 12, 6656, 3328),
    (8, 64, 16, 1536, 512),
    (8, 768, 2, 8192, 4096),
)
_ALL_MTPRS = tuple(1 << b for b in range(16))


def _untuned(world, experts, topk, model_dim, inter_dim, quant):
    return {
        "arch": "gfx950:sramecc+:xnack-",
        "world_size": world,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "experts": experts,
        "topk": topk,
        "quant": quant,
        "swiglu_limit": 0.0,
    }


def _token_rows_refused(world, model_dim, quant, mtpr):
    """Whether world x mtpr dispatched token rows pass the 32-bit buffer offsets GEMM1 reads them through."""
    return world * mtpr * (model_dim // 2 if quant == "a4w4" else model_dim) >= 1 << 31


def _small_fits(world, experts, topk, model_dim, inter_dim, quant):
    """Default small-input capacities whose runtime payload (fixed slots, then token rows) ends within the 32-bit
    buffer offsets."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime

    def payload_bytes(capacity):
        _, rows, row_bytes, _ = SmallMRuntime.payload_capacity(
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            max_tok_per_rank=capacity,
            a_dtype="fp4" if quant == "a4w4" else "fp8",
        )
        return rows * row_bytes

    return tuple(
        capacity
        for capacity in DEFAULT_SMALL_M_MTPRS
        if payload_bytes(capacity) <= (1 << 31) - (1 << 16)
    )


def _combine_nbytes(config, model_dim, mtpr, topk):
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_stage2 import (
        stage2_p2p_row_nbytes,
    )

    row = stage2_p2p_row_nbytes(model_dim, config.p2p_quant)
    align = config.fused_stage2.row_align
    return mtpr * topk * (-(-row // align) * align if align else row)


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", _UNTUNED_LAYOUTS, ids=str)
def test_untuned_layouts_take_the_fused_routes(layout, quant):
    """A layout without a tune takes the fused routes at every power-of-two capacity on the default configs: no call
    with max_tokens runs staged; the small-input configs keep one launch protocol and tok_done up to top-8, the
    large-input ones send a token row to a destination once (dedup_rows: npes x mtpr payload rows at every capacity),
    without skip_pad or the top-k / expert-bound knobs, within the kernels' 32-bit buffer offsets and bit fields.
    """
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import (
        LargeMRuntime,
        large_m_kernel_specs,
    )

    world, experts, topk, model_dim, inter_dim = layout
    net = _untuned(*layout, quant)
    assert fused_layout_supported(**net) and not _tuned(net)
    shape = {
        "world_size": world,
        "experts_per_rank": experts // world,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "topk": topk,
        "quant": quant,
    }
    epr = experts // world
    fits = _small_fits(*layout, quant)
    for mtpr in _ALL_MTPRS:
        small = small_m_mtprs_for(mtpr, fits) if fits else ()
        if _token_rows_refused(world, model_dim, quant, mtpr) or (
            mtpr not in LARGE_M_MTPRS and max(small, default=0) < mtpr
        ):
            with pytest.raises(
                ValueError,
                match=f"max_tok_per_rank={mtpr}: the (dispatched token rows|small-input payload)",
            ):
                instance_bundle_plan(mtpr, **net)
            continue
        plan = instance_bundle_plan(mtpr, **net)
        assert plan.large_m == (mtpr in LARGE_M_MTPRS), mtpr
        assert plan.small_m_mtprs == small, mtpr
        for max_tokens in {0, 1, 256, 257, 512, 513, mtpr // 2, mtpr}:
            if max_tokens <= mtpr:
                assert plan.route_for(max_tokens)[0] != ROUTE_STAGED, (mtpr, max_tokens)
        for capacity in plan.small_m_mtprs:
            configs = [
                cfg.select_fused_config(b, capacity, **shape)
                for b in FUSED_TOKEN_BUCKETS
                if b <= capacity
            ]
            protocols = {
                (k.direct_done, k.tok_counters, k.bf16_head_tokens, k.local_counts)
                for k in (c.fused_stage1 for c in configs)
            }
            assert len(protocols) == 1, (mtpr, capacity)
            for config in configs:
                s1 = config.stage1
                assert topk <= 8 or not config.fused_stage1.tok_done
                assert s1.num_dispatch_cu % world == 0
                assert 0 < s1.num_dispatch_cu < 256 * s1.grid_mult - 1
        if not plan.large_m:
            continue
        configs = [
            cfg.select_fused_config(b, mtpr, **shape) for b in large_m_buckets(mtpr)
        ]
        knobs = {cfg.large_m_runtime_knobs(c) for c in configs}
        assert len(knobs) == 1, mtpr
        nvm, payload_rows, row_bytes, _ = LargeMRuntime.payload_capacity(
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            max_tok_per_rank=mtpr,
            a_dtype="fp4" if quant == "a4w4" else "fp8",
        )
        assert payload_rows == world * mtpr + 1, mtpr
        assert world * mtpr * row_bytes < 1 << 31, mtpr
        for config in configs:
            k1, k2 = config.fused_stage1, config.fused_stage2
            assert k1.dedup_rows and k1.batch_rows, mtpr
            assert not (k2.skip_pad or k2.ret_merge or k1.early_counts), mtpr
            assert config.stage1.num_dispatch_cu % world == 0, mtpr
            if _combine_nbytes(config, model_dim, mtpr, topk) >= 1 << 31:
                # Past the combine input's 32-bit offsets: LargeMRuntime refuses the capacity (see below).
                continue
            spec = dict(
                large_m_kernel_specs(
                    config,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    topk=topk,
                    npes=world,
                    mtpr=mtpr,
                    experts_per_rank=epr,
                    num_valid_max=nvm,
                )[0]
            )
            assert spec["comb_inp_nbytes"] < 1 << 31, mtpr
            assert world * epr * mtpr * 4 < 1 << 31, mtpr
            assert (inter_dim // 32 + 7) // 8 * 8 * nvm + 8192 < 1 << 31, mtpr
            assert config.stage1.use_tile_resource, mtpr
            nbytes = spec["max_g2_m_blocks"] * (model_dim // spec["BN"]) * spec["BM"]
            assert nbytes * 16 < 1 << 31, mtpr


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", _UNTUNED_LAYOUTS, ids=str)
def test_untuned_routed_instances(layout, quant):
    """A routed instance of each untuned layout, built offline as the AOT replay does, at a small-input capacity and
    at the largest one: every call with max_tokens takes a fused route, or the capacity is refused naming the
    32-bit offsets of its dispatched token rows or its combine rows."""
    import torch

    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg
    from aiter.aot.flydsl import mega_moe as aot
    from aiter.aot.flydsl.dry_run import dry_run

    world, experts, topk, model_dim, inter_dim = layout
    job = {
        "experts_per_rank": experts // world,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
    }
    device = torch.device("cuda", 0)
    fits = _small_fits(*layout, quant)
    for mtpr in (512, LARGE_M_MTPRS[-1]):
        small = small_m_mtprs_for(mtpr, fits) if fits else ()
        if _token_rows_refused(world, model_dim, quant, mtpr) or (
            mtpr not in LARGE_M_MTPRS and max(small, default=0) < mtpr
        ):
            with pytest.raises(
                ValueError, match="the (dispatched token rows|small-input payload)"
            ):
                instance_bundle_plan(mtpr, **_untuned(*layout, quant))
            continue
        large = cfg.select_fused_config(
            mtpr,
            mtpr,
            world_size=world,
            experts_per_rank=experts // world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            topk=topk,
            quant=quant,
        )
        refused = (
            mtpr in LARGE_M_MTPRS
            and _combine_nbytes(large, model_dim, mtpr, topk) >= 1 << 31
        )
        with (
            dry_run(aot.ARCH, aot.NUM_CU, name=aot.DEVICE_NAME),
            aot._fake_shmem(device),
        ):
            from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

            def build(mtpr=mtpr):
                return MegaMoEV2(
                    rank=0,
                    world_size=world,
                    model_dim=model_dim,
                    inter_dim=inter_dim,
                    experts=experts,
                    topk=topk,
                    quant=quant,
                    max_tok_per_rank=mtpr,
                    routed=True,
                    **aot._weights(job, device),
                )

            if refused:
                with pytest.raises(ValueError, match="32-bit buffer-resource ABI"):
                    build()
                continue
            moe = build()
        assert moe._bundle_plan.small_m_mtprs == small
        assert (moe._large_m is not None) == (mtpr in LARGE_M_MTPRS)
        for max_tokens in (0, 1, 256, 257, 512, 513, mtpr):
            if max_tokens <= mtpr:
                assert moe._route(min(max_tokens, 1), max_tokens)[0] != ROUTE_STAGED


@pytest.mark.parametrize(
    "field, value, limit",
    (
        ("world_size", 16, "world_size=16"),
        ("world_size", 3, "world_size=3"),
        ("experts", 8 * 257, "experts=2056"),
        ("experts", 100, "experts=100"),
        ("topk", 17, "topk=17"),
        ("model_dim", 4096 + 256, "model_dim=4352"),
        ("model_dim", 8192 + 512, "model_dim=8704"),
        ("inter_dim", 1536 + 128, "inter_dim=1664"),
        ("act", "gelu", "act='gelu'"),
    ),
)
def test_layouts_past_a_kernel_limit_are_refused(field, value, limit):
    """A layout past one of the fused kernels' hard limits is refused at every capacity, naming the limit; so is a
    capacity past 32768 or not a power of two."""
    net = {**_untuned(8, 128, 4, 4096, 1536, "a8w4"), field: value}
    for mtpr in _ALL_MTPRS:
        with pytest.raises(ValueError, match=limit.replace("(", r"\(")):
            instance_bundle_plan(mtpr, **net)
    net = _untuned(8, 128, 4, 4096, 1536, "a8w4")
    for mtpr in (3, 1000, 2 * LARGE_M_MTPRS[-1]):
        with pytest.raises(ValueError, match="max_tok_per_rank"):
            instance_bundle_plan(mtpr, **net)
    # 8 ranks x 32768 FP8 rows of 8192 bytes reach 2^31; FP4 rows (half the bytes) fit.
    net = _untuned(8, 128, 4, 8192, 1536, "a8w4")
    with pytest.raises(ValueError, match="the dispatched token rows"):
        instance_bundle_plan(LARGE_M_MTPRS[-1], **net)
    assert instance_bundle_plan(LARGE_M_MTPRS[-1], **{**net, "quant": "a4w4"}).large_m
    # 96 experts a rank x 8 x 512 FP8 fixed-slot rows of 8192 bytes pass 2^31: the 512-token small-input runtime is
    # left to the large-input route, and an instance of 512 tokens a rank has none.
    net = _untuned(8, 768, 2, 8192, 4096, "a8w4")
    assert instance_bundle_plan(1024, **net).small_m_mtprs == (256,)
    with pytest.raises(
        ValueError, match="max_tok_per_rank=512: the small-input payload"
    ):
        instance_bundle_plan(512, **net)
