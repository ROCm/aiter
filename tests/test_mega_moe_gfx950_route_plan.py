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
    SMALL_M_ONLY_LAYOUTS,
    TOKEN_BUCKETS,
    FusedStage1Knobs,
    FusedStage2Knobs,
    build_mega_moe_bundle_plan,
    fused_layout_supported,
    large_m_buckets,
    large_m_layout_mtpr,
    nearest_token_bucket,
    post_norm_supported,
    select_fused_config,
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


@pytest.mark.parametrize("world", (4, 8))
def test_m31_fused_layout(world):
    """M3.1 uses SwiGLU-OAI at 7, a BF16 return wire and no large-input route."""
    m31 = dict(
        V4_PRO, world_size=world, model_dim=6144, inter_dim=3072, experts=128, topk=4
    )
    m31.update(act="swigluoai", swiglu_limit=7.0)
    assert fused_layout_supported(**m31)
    assert fused_layout_supported(**dict(m31, quant="a4w4"))
    assert not fused_layout_supported(**{**m31, "act": "silu"})
    assert not fused_layout_supported(**{**m31, "swiglu_limit": 10.0})
    assert not fused_layout_supported(**dict(m31, topk=8))
    assert not fused_layout_supported(**{**V41_FLASH_EP4, "act": "swigluoai"})
    shape = {
        "world_size": world,
        "experts_per_rank": 128 // world,
        "model_dim": 6144,
        "inter_dim": 3072,
    }
    assert tuple(shape.values()) in SMALL_M_ONLY_LAYOUTS
    assert not SMALL_M_ONLY_LAYOUTS & {(4, 96, 5120, 2304), (8, 48, 7168, 3072)}
    assert not any(
        large_m_layout_mtpr(mtpr, **shape, quant=quant)
        for mtpr in LARGE_M_MTPRS
        for quant in ("a8w4", "a4w4")
    )
    for quant in ("a8w4", "a4w4"):
        for mtpr in (256, 512):
            for tokens in (b for b in (*FUSED_TOKEN_BUCKETS, 104, 384) if b <= mtpr):
                config = select_fused_config(tokens, mtpr, **shape, quant=quant)
                assert config.fused_stage1.bf16_rows_always
                # Uneven and idle ranks can select different buckets in the same launch.
                assert config.fused_stage1.arrive == (quant == "a8w4")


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
    assert fused_layout_supported(**V4_PRO)
    assert fused_layout_supported(**V41_FLASH_EP4)
    assert fused_layout_supported(**V41_FLASH_EP2)
    assert fused_layout_supported(**V41_FLASH_EP8)
    assert not fused_layout_supported(**{**V41_FLASH_EP2, "experts": 192})
    # Each layout is supported whole: no mix of the shapes.
    assert not fused_layout_supported(**{**V41_FLASH_EP4, "experts": 768})
    assert not fused_layout_supported(**{**V41_FLASH_EP8, "experts": 768})
    assert not fused_layout_supported(**{**V41_FLASH_EP4, "inter_dim": 3072})
    assert not fused_layout_supported(**{**V41_FLASH_EP8, "inter_dim": 3072})
    assert not fused_layout_supported(**{**V41_FLASH_EP8, "model_dim": 7168})
    # A4W4 takes both fused kernels (small- and large-input) on every layout, like A8W4.
    for layout in (V4_PRO, V41_FLASH_EP4, V41_FLASH_EP2, V41_FLASH_EP8):
        assert fused_layout_supported(**{**layout, "quant": "a4w4"})
    for field, value in (
        ("arch", "gfx942"),
        ("world_size", 4),
        ("model_dim", 6144),
        ("inter_dim", 2048),
        ("experts", 416),
        ("topk", 8),
        ("quant", "a8w8"),
        ("swiglu_limit", 0.0),
    ):
        assert not fused_layout_supported(**{**V4_PRO, field: value}), field
    assert not fused_layout_supported(**V4_PRO, act="situv2")
    assert not fused_layout_supported(**V4_PRO, fanout_masks=(3,) * 8)
    assert small_m_cu_supported(256) and not small_m_cu_supported(128)


@pytest.mark.parametrize("world", MUSE_SPARK_WORLDS)
def test_muse_spark_fused_layout(world):
    """Muse Spark: large-input A4W4, no SwiGLU clamp only."""
    muse = dict(MUSE_SPARK, world_size=world)
    assert fused_layout_supported(**muse)
    assert not fused_layout_supported(**dict(muse, quant="a8w4"))
    assert not fused_layout_supported(**dict(muse, swiglu_limit=10.0))
    for mtpr in (256, 512):
        with pytest.raises(ValueError, match="large-input-only"):
            select_fused_config(mtpr, mtpr, quant="a4w4", **_muse_spark_shape(world))
    assert not fused_layout_supported(**dict(MUSE_SPARK, world_size=2))


@pytest.mark.parametrize("world", MUSE_SPARK_WORLDS)
def test_muse_spark_large_m_specs(world):
    """Muse buffers fit 32-bit offsets; skip_pad limits; only a norm instance's Combine spec carries the norm."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import (
        LargeMRuntime,
        large_m_kernel_specs,
    )

    for mtpr in LARGE_M_MTPRS:
        config = select_fused_config(
            mtpr, mtpr, quant="a4w4", **_muse_spark_shape(world)
        )
        num_valid_max, _, _, _ = LargeMRuntime.payload_capacity(
            world_size=world,
            model_dim=4096,
            inter_dim=4096,
            experts=256,
            topk=8,
            max_tok_per_rank=mtpr,
            a_dtype="fp4",
        )
        kw = {
            "model_dim": 4096,
            "inter_dim": 4096,
            "topk": 8,
            "npes": world,
            "mtpr": mtpr,
            "experts_per_rank": 256 // world,
            "num_valid_max": num_valid_max,
        }
        s2_spec, c_spec = large_m_kernel_specs(config, **kw)
        s2 = dict(s2_spec)
        assert s2["comb_inp_nbytes"] < 1 << 31, mtpr
        assert bool(s2.get("g2_skip_pad")) == (world == 4 or mtpr < 32768), mtpr
        assert "post_norm" not in dict(c_spec)
        s2_norm, c_norm = large_m_kernel_specs(
            config, **kw, post_norm=True, post_norm_zero_centered=True
        )
        assert s2_norm == s2_spec
        assert dict(c_norm)["post_norm"] and dict(c_norm)["post_norm_zero_centered"]
        for knobs in ({"comb_split": 2}, {"ret_merge": 2}):
            split = replace(config, fused_stage2=replace(config.fused_stage2, **knobs))
            with pytest.raises(ValueError, match="post_norm excludes"):
                large_m_kernel_specs(split, **kw, post_norm=True)


def _w1_scale_kinds():
    """W1 and scale tensors as their AITER shuffles leave them."""
    import torch

    from aiter.ops.shuffle import (
        shuffle_scale,
        shuffle_scale_a16w4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )

    w = torch.zeros(2, 32, 64, dtype=torch.uint8)
    s = torch.zeros(2 * 32, 8, dtype=torch.uint8)

    def data(t):  # the consumer's handoff: Parameter.data drops the tags
        return torch.nn.Parameter(t, requires_grad=False).data

    return {
        "w1 interleaved": shuffle_weight_a16w4(w, 16, True),
        "w1 a16w4 ggu": shuffle_weight_a16w4(w, 16, False),
        "w1 staged": shuffle_weight(w, (16, 16)),
        "w1 untagged": w.clone(),
        "scale interleaved": shuffle_scale_a16w4(s, 2, True),
        "scale gate_up=False": shuffle_scale_a16w4(s, 2, False),
        "scale staged": shuffle_scale(s),
        "w1 staged .data": data(shuffle_weight(w, (16, 16))),
        "scale interleaved .data": data(shuffle_scale_a16w4(s, 2, True)),
    }


@pytest.mark.parametrize(
    "separated, w1, scale, match",
    [
        # "interleaved" (the default): what every caller passes, tagged or not.
        (False, "w1 interleaved", "scale interleaved", None),
        (False, "w1 untagged", "scale staged", None),
        (False, "w1 staged", "scale interleaved", "w1 is separated"),
        (False, "w1 a16w4 ggu", "scale interleaved", "w1 is separated"),
        (False, "w1 interleaved", "scale gate_up=False", "w1_scale must be"),
        # "separated" (the staged MoE's W1): contradicting tags are refused; absent tags are taken as declared.
        (True, "w1 staged", "scale interleaved", None),
        (True, "w1 interleaved", "scale interleaved", "w1 is interleaved"),
        (True, "w1 staged .data", "scale interleaved .data", None),
        (True, "w1 untagged", "scale staged", None),
        (True, "w1 staged", "scale gate_up=False", "w1_scale must be"),
    ],
)
def test_w1_and_scale_are_checked_against_w1_gate_up(separated, w1, scale, match):
    """_check_w1_tags: contradicting tags are refused; absent tags are taken as declared."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    kinds = _w1_scale_kinds()
    moe = object.__new__(MegaMoEV2)
    moe.w1_gate_up_separated = separated
    if match is None:
        moe._check_w1_tags(kinds[w1], kinds[scale])
    else:
        with pytest.raises(ValueError, match=match):
            moe._check_w1_tags(kinds[w1], kinds[scale])


def test_skip_pad_fits_ascale_lds():
    """Every large-input config with g2_skip_pad, on every fused layout, quant, capacity and
    bucket, keeps one claim byte a GEMM2 m-block after 32 bytes of the A-scale LDS bytes
    (asserted where the kernel compiles): SBM rows, plus the GEMM1 fold_tail's short rows, of
    model_dim / 32 bytes."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import (
        LargeMRuntime,
        large_m_kernel_specs,
    )

    checked = 0
    for world, model_dim, inter_dim, experts, topk in sorted(FUSED_LAYOUTS):
        epr = experts // world
        shape = {"world_size": world, "model_dim": model_dim, "inter_dim": inter_dim}
        for quant in FUSED_QUANTS:
            if not any(
                fused_layout_supported(
                    arch=V4_PRO["arch"],
                    experts=experts,
                    topk=topk,
                    quant=quant,
                    swiglu_limit=limit,
                    **shape,
                )
                for limit in (0.0, 10.0)
            ):
                continue
            for mtpr in LARGE_M_MTPRS:
                if not large_m_layout_mtpr(
                    mtpr, experts_per_rank=epr, quant=quant, **shape
                ):
                    continue
                num_valid_max = LargeMRuntime.payload_capacity(
                    experts=experts,
                    topk=topk,
                    max_tok_per_rank=mtpr,
                    a_dtype="fp4" if quant == "a4w4" else "fp8",
                    **shape,
                )[0]
                for bucket in large_m_buckets(mtpr):
                    config = select_fused_config(
                        bucket, mtpr, experts_per_rank=epr, quant=quant, **shape
                    )
                    s2_spec, _ = large_m_kernel_specs(
                        config,
                        model_dim=model_dim,
                        inter_dim=inter_dim,
                        topk=topk,
                        npes=world,
                        mtpr=mtpr,
                        experts_per_rank=epr,
                        num_valid_max=num_valid_max,
                    )
                    s2 = dict(s2_spec)
                    if not s2.get("g2_skip_pad"):
                        continue
                    rows = s2["SBM"] + (
                        s2["g1_short_rows"] if s2.get("g1_fold_tail") else 0
                    )
                    assert 32 + s2["max_g2_m_blocks"] <= rows * model_dim // 32, (
                        world,
                        epr,
                        model_dim,
                        quant,
                        mtpr,
                        bucket,
                    )
                    checked += 1
    assert checked


# DeepSeek-V4.1-Flash (world_size, R) with R EPLB redundant experts the fused routes serve.
V41_FLASH_REDUNDANT = {8: (8, 16, 32), 4: (8, 16, 32, 64), 2: (8, 16, 32)}
_V41_FLASH = {
    8: (V41_FLASH_EP8, V41_FLASH_EP8_SHAPE),
    4: (V41_FLASH_EP4, V41_FLASH_EP4_SHAPE),
    2: (V41_FLASH_EP2, V41_FLASH_EP2_SHAPE),
}


def _v41_flash_shape(world, redundant):
    return dict(_V41_FLASH[world][1], experts_per_rank=(384 + redundant) // world)


@pytest.mark.parametrize("world", (8, 4, 2))
def test_v41_flash_redundant_experts(world):
    """384 + R experts take the fused routes for the served R only, with the R=0 layout's configs."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        FUSED_QUANTS,
        v41_flash_base_layout,
    )
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
        _use_direct_fixed_slot,
    )

    layout, base = _V41_FLASH[world]
    served = {0, *V41_FLASH_REDUNDANT[world]}
    for redundant in range(-8, 80):
        for quant in FUSED_QUANTS:
            kwargs = {**layout, "experts": 384 + redundant, "quant": quant}
            supported = fused_layout_supported(**kwargs)
            assert supported == (redundant in served), (redundant, quant)
    # V4-Pro EP8 epr52 (its own EPLB profile, 416 experts like V4.1-Flash R=32) is not in the family.
    assert v41_flash_base_layout(8, 52, 7168, 3072) is None
    for redundant in served - {0}:
        shape = _v41_flash_shape(world, redundant)
        epr = shape["experts_per_rank"]
        assert _use_direct_fixed_slot(world, epr, 512, world * 512, 64)
        for mtpr in (128, 256, 512, *LARGE_M_MTPRS):
            for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
                for quant in FUSED_QUANTS:
                    config = select_fused_config(bucket, mtpr, quant=quant, **shape)
                    assert config == select_fused_config(
                        bucket, mtpr, quant=quant, **base
                    ), (redundant, mtpr, bucket, quant)
                    # The large-input plan's waves each take at most 64 of the (now more) local experts.
                    if config.fused_stage1.bucket_pairs:
                        assert -(-epr // (config.stage1.num_waves - 1)) <= 64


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
    assert plan.route_for(100, small_m=False) == (ROUTE_LARGE_M, 8192)
    assert plan.route_for(0, small_m=False) == (ROUTE_LARGE_M, 8192)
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
            config = select_fused_config(bucket, mtpr, quant=quant, **shape)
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
            config = select_fused_config(bucket, mtpr, quant=quant, **shape)
            if mtpr == MAX_MTPR_CLASS:
                assert config.fused_stage1.dedup_rows, bucket
            tuned = min(bucket, 16384)
            reference = select_fused_config(tuned, 16384, quant=quant, **shape)
            decode = layout == "v41_flash_ep8" and bucket <= 1024
            free = mtpr == 1024
            if decode and quant == "a8w4":
                # Decode buckets take the A4W4 tune, with epi_lean bit 3 and ordered senders.
                a4w4 = select_fused_config(bucket, mtpr, quant="a4w4", **shape)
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
                # Other capacities: the 1024 tune, with the launch protocol and senders of this capacity.
                small = select_fused_config(bucket, 1024, quant=quant, **shape)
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
        select_fused_config(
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
        floor = select_fused_config(LARGE_M_MIN_TOKENS, mtpr, quant=quant, **shape)
        assert (
            nearest_token_bucket(LARGE_M_MIN_TOKENS, FUSED_TOKEN_BUCKETS)
            == large_m_buckets(mtpr)[0]
        )
        for tokens in (0, 1, 2, 3, 100, 256, 511, 512, 700, 1024):
            if tokens <= mtpr:
                assert (
                    select_fused_config(tokens, mtpr, quant=quant, **shape) == floor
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
        config = select_fused_config(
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
        config = select_fused_config(tokens, mtpr)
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
        assert moe._route(rows, None, small_m=False) == (ROUTE_STAGED, mtpr)


def test_max_tokens_is_the_route_switch():
    """A call of a routed instance without max_tokens keeps main's staged route; with it, the fused route of route_for."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)
    moe.mtpr, moe._bundle_plan = 8192, _plan(8192)
    assert moe._route(7, None) == (ROUTE_STAGED, 8192)
    assert moe._route(7, None, small_m=False) == (ROUTE_STAGED, 8192)
    assert moe._route(7, 300) == (ROUTE_SMALL_M, 512)
    assert moe._route(7, 300, small_m=False) == (ROUTE_LARGE_M, 8192)
    assert moe._route(4096, 4096) == (ROUTE_LARGE_M, 8192)


@pytest.mark.parametrize("mtpr", MTPRS)
def test_staged_m_tile_follows_rank_rows(mtpr):
    """On the staged route m_tile() is the sort_block_m of the config of the rank's rows (an idle rank's: 1 row)."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)
    moe.mtpr, moe._bundle_plan = mtpr, _plan(mtpr, small=(), large=False)
    for rows in sorted({0, 1, 3, min(48, mtpr), mtpr}):
        expected = select_mega_moe_config(max(rows, 1), mtpr).stage1.sort_block_m
        assert moe.m_tile(mtpr, rows) == expected, rows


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
            (mtpr, tokens): select_fused_config(tokens, mtpr, **KIMI_K26_SHAPE)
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
        (mtpr, b): select_fused_config(b, mtpr, quant=quant, **shape)
        for mtpr in (256, 512)
        for b in FUSED_TOKEN_BUCKETS
        if b <= mtpr
    }
    table = getattr(cfg, name)
    setattr(cfg, name, {})
    cfg._fused_config.cache_clear()
    try:
        for (mtpr, b), config in tuned.items():
            plain = select_fused_config(b, mtpr, quant=quant, **shape)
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
        config = select_fused_config(tokens, mtpr)
        knobs = (config.fused_stage1, config.fused_stage2)
        k26 = k26_cases[(mtpr, tokens)]
        assert k26 == select_fused_config(tokens, mtpr, **KIMI_K26_SHAPE)
        if mtpr in LARGE_M_MTPRS:
            v4 = cfg._with_v4_pro_a8w4_gemm_pipe(k26)
            assert knobs == (v4.fused_stage1, v4.fused_stage2), (mtpr, tokens)
            assert config.fused_stage1.dedup_rows, (mtpr, tokens)
        else:
            flash = select_fused_config(tokens, mtpr, **V41_FLASH_EP8_SHAPE)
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


def test_kimi_k26_fused_layout():
    """EP8 Kimi-K2.6 takes the fused routes with A8W4 and no SwiGLU clamp only."""
    assert fused_layout_supported(**KIMI_K26)
    assert not fused_layout_supported(**dict(KIMI_K26, quant="a4w4"))
    assert not fused_layout_supported(**dict(KIMI_K26, swiglu_limit=10.0))
    assert not fused_layout_supported(**dict(V4_PRO, swiglu_limit=0.0))


def test_kimi_k26_large_m_capacities():
    """EP8 Kimi-K2.6 launches at every capacity's token bucket the config the capacity of 16384 launches there,
    MAX_MTPR_CLASS included: with unit128 GEMM2 skip_pad keeps one class byte an m-tile, which fits at top-8.
    """
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant="a8w4", **KIMI_K26_SHAPE)
            tuned = select_fused_config(
                min(bucket, 16384), 16384, quant="a8w4", **KIMI_K26_SHAPE
            )
            if mtpr == MAX_MTPR_CLASS:
                assert config.fused_stage1.dedup_rows, bucket
            k2 = config.fused_stage2
            assert k2.skip_pad and k2.unit128 == 1, (mtpr, bucket)
            assert config == tuned, (mtpr, bucket)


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
    "arrive",
    "pair_gate",
    "sh_g2_pre",
    "routed_ring",
    "w_reuse",
    "half_trim",
    "tile16",
    "xcd_seam",
    "sh_shard",
    "sh_g1_map",
    "shared_in_only",
    "m31_rows",
    "m31_prepacked",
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
                select_fused_config(tokens, mtpr, **V41_FLASH_EP4_SHAPE)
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
        k = select_fused_config(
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
    assert select_fused_config(
        1, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE
    ).fused_stage1.tok_done
    assert not select_fused_config(
        16, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE
    ).fused_stage1.tok_done
    # A tok_done reducer waits for valid routes x its own GEMM2 n-blocks, which every tok_done sender counts.
    tok_done_block_n = {
        config.stage2.block_n
        for config in (
            select_fused_config(b, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE)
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
            select_fused_config(tokens, mtpr, **V41_FLASH_EP8_SHAPE)
        )
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _V41EP8_FUSED_DIGEST, table


# The EP4 / EP8 MiniMax-M3.1 fused configs (_tune_m31_ep4_small / _tune_m31_ep8_small, with the per-bucket tables
# _M31_A8W4_SMALL_KNOBS and, EP8 A4W4, _M31_EP8_A4W4_SMALL_KNOBS), both quants, every small-input bucket at MTPR 256
# and 512. On a mismatch the assertion shows the current table.
_M31_FUSED_DIGEST = "2b74e8829754601a5afcd6aff191bf0bd8ed0ab1d7536fc4ef249e6f7b754e34"


def test_m31_fused_configs_unchanged():
    table = {}
    for world in (4, 8):
        shape = {
            "world_size": world,
            "experts_per_rank": 128 // world,
            "model_dim": 6144,
            "inter_dim": 3072,
        }
        for quant in ("a8w4", "a4w4"):
            for mtpr in (256, 512):
                for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
                    table[(world, quant, mtpr, bucket)] = _knob_table(
                        select_fused_config(bucket, mtpr, quant=quant, **shape)
                    )
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _M31_FUSED_DIGEST, table


@pytest.mark.parametrize("rows", (64, 128, 192, 256, 320, 384, 512))
def test_m31_full_a4w4_schedules(rows):
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        M31_A4_CAPACITY,
        m31_a4_config,
    )

    cap = 256 if rows <= 256 else 512
    assert M31_A4_CAPACITY[rows] == cap
    base = select_fused_config(
        rows, cap, world_size=8, experts_per_rank=16, model_dim=6144, inter_dim=3072
    )
    for packed in (False, True):
        cfg = m31_a4_config(base, rows, prepacked=packed)
        k = cfg.fused_stage1
        assert (k.m31_rows, k.m31_prepacked) == (rows, packed)
        assert k.arrive and k.bf16_rows_always and k.tok_counters and k.w_reuse
        assert not (k.tok_done or k.bf16_head_tokens or cfg.fused_stage2.wide_fp8)
        if rows < 192:
            assert (cfg.stage1.sort_block_m, cfg.stage2.block_n) == (64, 256)
        else:
            assert (cfg.stage1.sort_block_m, cfg.stage2.block_n) == (128, 128)
            assert k.sh_g1_map == 2 and k.sh_g2_pre and not cfg.fused_stage2.early_k
            assert k.shared_dispatch_cu == (96 if rows == 512 else 128)
    assert not base.fused_stage1.m31_rows
    with pytest.raises(ValueError):
        m31_a4_config(base, rows + 1)


def test_m31_expert_placement():
    from aiter.ops.flydsl.kernels.mega_moe.weights import m31_ep8_expert_order

    assert m31_ep8_expert_order((0, 0)) == tuple(range(128))
    order = m31_ep8_expert_order((0x76543210, 0x01234567))
    for e in range(128):
        offset = e % 16 if e % 16 < 8 else 15 - e % 16
        assert order[e] == (e ^ (offset << 4)) and order[order[e]] == e
    for bad in ((-1, 0), (0, 8), (0, 1 << 32), (1,), (0, 0, 0)):
        with pytest.raises(ValueError):
            m31_ep8_expert_order(bad)


def test_m31_full_a4w4_never_falls_back():
    from types import SimpleNamespace

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    op = MegaMoEV2.__new__(MegaMoEV2)
    op._m31_full_a4w4 = True
    op.post_gemm2_rmsnorm = False
    op._route = lambda rows, bound: (ROUTE_SMALL_M, 512)
    for rows, bound in ((384, 512), (384, None), (383, 383), (384, 384)):
        with pytest.raises(ValueError, match="full M3.1 A4W4"):
            op.forward(
                SimpleNamespace(shape=(rows, 6144)), None, None, max_tokens=bound
            )
    with pytest.raises(ValueError, match="forward_prequant"):
        op.forward_prequant(None, None, None, None)


def test_m31_prepacked_input_contract():
    from types import SimpleNamespace

    import torch

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime

    rt = SimpleNamespace(_m31_full_a4w4=True, dev=torch.device("cpu"))
    cfg = SimpleNamespace(fused_stage1=SimpleNamespace(m31_prepacked=True))
    data = torch.empty(64, 3264, dtype=torch.uint8, device="cpu")

    def ptr(rows):
        return SmallMRuntime._routed_fp4_ptr(
            rt, cfg, 64, SimpleNamespace(routed_fp4=rows), 1, False
        )

    assert ptr(data) == data.data_ptr()
    misaligned = data.new_empty(data.numel() + 1)[1:].view_as(data)
    for bad in (
        None,
        data[:63],
        data[:, :-1].contiguous(),
        data.to(torch.int8),
        misaligned,
        data[:1].expand_as(data),
    ):
        with pytest.raises(ValueError, match="routed_fp4"):
            ptr(bad)
    cfg.fused_stage1.m31_prepacked = False
    assert ptr(None) is None


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("mtpr", (256, 512))
def test_v41ep8_small_m_buckets_share_one_protocol(mtpr, quant):
    """As at EP4: the knobs that change what ranks and launches exchange are the same in every bucket."""
    protocols = set()
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
        config = select_fused_config(bucket, mtpr, quant=quant, **V41_FLASH_EP8_SHAPE)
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
        a4 = select_fused_config(bucket, mtpr, quant="a4w4", **V41_FLASH_EP8_SHAPE)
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
        a8 = select_fused_config(bucket, mtpr, quant="a8w4", **V41_FLASH_EP8_SHAPE)
        k1, k2 = a8.fused_stage1, a8.fused_stage2
        on = bucket == 512 or (bucket, mtpr) == (256, 512)
        if (bucket, mtpr) == (256, 512):
            # ... with the bucket's own unit order (its per-bucket table entry) for the ranks without a hot expert.
            top = select_fused_config(512, mtpr, quant="a8w4", **V41_FLASH_EP8_SHAPE)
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
            config = select_fused_config(bucket, mtpr, quant=quant, **shape)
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
        ep4 = select_fused_config(
            tokens, 512, **V41_FLASH_EP4_SHAPE
        ).stage1.num_dispatch_cu
        table = _V41_FLASH_EP4_SMALL_KNOBS.get(tokens, {}).get("stage1", {})
        assert ep4 == table.get("num_dispatch_cu", min(224, 2 * ep8)), tokens
    # 96 from the 4096 bucket (recorded prefill routing).
    for tokens, cus in ((2048, 192), (4096, 96), (8192, 96), (16384, 96)):
        assert (
            select_fused_config(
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
        config = select_fused_config(bucket, mtpr, quant=quant, **V41_FLASH_EP2_SHAPE)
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
        config = select_fused_config(mtpr, mtpr, **V41_FLASH_EP2_SHAPE)
        assert 0 < config.stage1.num_dispatch_cu < 256
        assert config.stage1.num_dispatch_cu % 2 == 0
        assert config.fused_stage1.batch_rows
    # EP4 and EP8 V4.1-Flash (whose tune builds on EP4's) and the EP8 hidden-7168 tune batch their rows too, so their
    # reads are bounded as well (batched reads always are).
    for shape in (V41_FLASH_EP4_SHAPE, V41_FLASH_EP8_SHAPE, KIMI_K26_SHAPE):
        for mtpr in LARGE_M_MTPRS:
            knobs = select_fused_config(mtpr, mtpr, **shape).fused_stage1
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
                select_fused_config(tokens, mtpr, **V41_FLASH_EP2_SHAPE)
            )
    for mtpr in (8192, 16384):
        table[(mtpr, mtpr)] = _knob_table(
            select_fused_config(mtpr, mtpr, **V41_FLASH_EP2_SHAPE)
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
        for world, redundants in V41_FLASH_REDUNDANT.items()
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
            config = select_fused_config(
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
        if large:
            assert moe._route(min(max_tokens, 1), max_tokens, small_m=False) == (
                ROUTE_LARGE_M,
                mtpr,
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
    route for the rest, launching a config its runtime builds. Without the small-input route (prequantized input, or
    a part without 256 CUs) the large-input route takes every call from capacity 1024; below it such a call stages,
    except where the instance has the small-input route on a FUSED_ONLY_LAYOUTS layout (EP8 Kimi-K3): there a
    prequantized call, which no fused route takes, raises.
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
            expected = (
                (ROUTE_LARGE_M, mtpr) if mtpr in LARGE_M_MTPRS else (ROUTE_STAGED, mtpr)
            )
            assert no_small.route_for(max_tokens) == expected, (mtpr, max_tokens)
            if plan.fused_only and mtpr not in LARGE_M_MTPRS:
                with pytest.raises(ValueError, match="no fused route"):
                    plan.route_for(max_tokens, small_m=False)
            else:
                assert plan.route_for(max_tokens, small_m=False) == expected, (
                    mtpr,
                    max_tokens,
                )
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
    config = select_fused_config(mtpr, mtpr, quant="a4w4", **shape)
    if large_m_runtime_knobs(config) == large_m_runtime_knobs(
        select_fused_config(mtpr, mtpr, **shape)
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
        select_fused_config(1, 512, quant="a16w4")
    # Every fused route and layout serves A4W4 with a config of its own selection.
    for shape in ({}, V41_FLASH_EP4_SHAPE, V41_FLASH_EP2_SHAPE, V41_FLASH_EP8_SHAPE):
        for mtpr in (512, 16384):
            config = select_fused_config(1, mtpr, quant="a4w4", **shape)
            assert config.p2p_quant == select_fused_config(1, mtpr, **shape).p2p_quant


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
        capacity = select_fused_config(mtpr, mtpr, quant=quant, **shape)
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant=quant, **shape)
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
                    assert config == select_fused_config(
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
                    reference = select_fused_config(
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
                select_fused_config(bucket, mtpr, quant=quant, **shape)
            )
    for mtpr in _DIGEST_LARGE_MTPRS[layout]:
        for bucket in large_m_buckets(mtpr):
            table[(mtpr, bucket)] = _knob_table(
                select_fused_config(bucket, mtpr, quant=quant, **shape)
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
        a4 = select_fused_config(
            bucket, mtpr, quant="a4w4", **V41_FLASH_EP8_SHAPE
        ).fused_stage1
        expected = (1024, True) if bucket <= 1024 else (0, False)
        assert (a4.presend_all_tokens, a4.multi_tile_cached_w) == expected, bucket
        a8 = select_fused_config(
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


def test_r1_v3_fused_layout():
    """EP8 DeepSeek-R1 / V3 take the fused routes with A4W4 (R1) and A8W4 (V3), SiLU and no SwiGLU clamp only."""
    for quant in ("a8w4", "a4w4"):
        assert fused_layout_supported(**dict(R1_V3, quant=quant))
        assert not fused_layout_supported(**dict(R1_V3, quant=quant, swiglu_limit=10.0))
        assert not fused_layout_supported(**dict(R1_V3, quant=quant), act="situv2")
    assert not fused_layout_supported(**dict(R1_V3, topk=6))
    assert not fused_layout_supported(**dict(R1_V3, world_size=4))
    assert not fused_layout_supported(**dict(R1_V3, inter_dim=3072))


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_r1_v3_large_m_configs(quant):
    """EP8 R1 / V3 large-input kernels (both quants) send a token row to a destination once and take the 128-row
    GEMM2 units, K-half-major GEMM1 K-steps (khalf_pipe) and the leaner epilogues (epi_lean bit 4, epi_vec) at every
    capacity (MAX_MTPR_CLASS included: with unit128 GEMM2 skip_pad fits there).
    """
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant=quant, **R1_V3_SHAPE)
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
        config = select_fused_config(bucket, mtpr, quant=quant, **R1_V3_SHAPE)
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


# MegaMoEV2's post-GEMM2 norm and w1_gate_up.


def _muse_norm_job(world=8, mtpr=2048):
    from aiter.aot.flydsl import mega_moe as aot

    (job,) = (
        job
        for job in aot.production_jobs()
        if job["post_gemm2_rmsnorm"]
        and (job["world_size"], job["mtpr"]) == (world, mtpr)
    )
    return job


def _build_muse(device, world=8, mtpr=2048, **overrides):
    """The production Muse Spark instance of a job (norm, separated W1), built dry, with constructor
    ``overrides``."""
    from aiter.aot.flydsl import mega_moe as aot
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = _muse_norm_job(world, mtpr)
    return MegaMoEV2(
        **{**aot._moe_kwargs(job), **overrides}, **aot._weights(job, device)
    )


@pytest.fixture
def dry():
    """The AOT dry-run context (FakeTensors on a logical cuda:0) and its device."""
    import torch

    from aiter.aot.flydsl import mega_moe as aot
    from aiter.aot.flydsl.dry_run import dry_run

    device = torch.device("cuda", 0)
    with dry_run(aot.ARCH, aot.NUM_CU, name=aot.DEVICE_NAME), aot._fake_shmem(device):
        yield device


def test_mega_moe_v2_refuses_an_unknown_w1_gate_up(dry):
    with pytest.raises(ValueError, match="w1_gate_up must be"):
        _build_muse(dry, w1_gate_up="gate_first")


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({}, "post_gemm2_rmsnorm: the small-input route"),
        (
            {"post_gemm2_rmsnorm": False, "post_gemm2_rms_zero_centered": False},
            "w1_gate_up='separated': the small-input route",
        ),
    ],
)
def test_norm_and_separated_w1_refuse_small_input_capacities(dry, overrides, match):
    """Norm and separated W1 have no small-input route: their capacities are refused."""
    with pytest.raises(ValueError, match=match):
        _build_muse(dry, small_m_mtprs=(256,), **overrides)


def test_norm_instance_shape(dry):
    """A norm instance builds no small-input route."""
    import torch

    moe = _build_muse(dry)
    assert moe._bundle_plan.small_m_mtprs == ()
    assert moe._small_m_runtimes == []
    assert moe._bundle_plan.large_m and moe._large_m is not None
    assert moe._unit_wts.shape == (moe.mtpr, moe.topk)
    assert moe._unit_wts.dtype == torch.float32
    assert (
        moe.comb_cfg.combine_block_num
        == torch.cuda.get_device_properties(moe.dev).multi_processor_count
    )
    assert moe.comb_cfg.combine_warp_num_per_block == 8


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", sorted(_ROUTED_LAYOUTS))
def test_post_norm_excludes_the_v41_flash_large_input_tunes(layout, quant):
    """V4.1-Flash large-input tunes split columns or merge rows, which the norm excludes."""
    shape = _ROUTED_LAYOUTS[layout]
    unsupported = {
        (mtpr, bucket)
        for mtpr in LARGE_M_MTPRS
        for bucket in large_m_buckets(mtpr)
        if not post_norm_supported(
            select_fused_config(bucket, mtpr, quant=quant, **shape)
        )
    }
    assert bool(unsupported) == layout.startswith("v41_flash"), unsupported
    for world in MUSE_SPARK_WORLDS:
        for mtpr in LARGE_M_MTPRS:
            for bucket in large_m_buckets(mtpr):
                assert post_norm_supported(
                    select_fused_config(
                        bucket, mtpr, quant="a4w4", **_muse_spark_shape(world)
                    )
                )


@pytest.mark.parametrize(
    "shape, mtpr",
    [
        (V41_FLASH_EP8_SHAPE, 8192),
        (V41_FLASH_EP4_SHAPE, 8192),
        (V41_FLASH_EP2_SHAPE, 8192),
    ],
    ids=["ep8", "ep4", "ep2"],
)
def test_norm_instance_refuses_a_v41_flash_layout_at_construction(dry, shape, mtpr):
    """A norm instance with a comb_split / ret_merge bucket is refused at construction."""
    from aiter.aot.flydsl import mega_moe as aot
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = next(
        job
        for job in aot.production_jobs(quants=("a4w4",))
        if job["mtpr"] == mtpr
        and not job["post_gemm2_rmsnorm"]
        and all(job[key] == value for key, value in shape.items())
    )
    kwargs = aot._moe_kwargs(job)
    with pytest.raises(ValueError, match="post_gemm2_rmsnorm: the large-input config"):
        MegaMoEV2(**dict(kwargs, post_gemm2_rmsnorm=True), **aot._weights(job, dry))
    # The same instance without the norm builds.
    MegaMoEV2(**kwargs, **aot._weights(job, dry))


def test_bind_weights_refuses_w1_tags_against_the_layout(dry):
    """bind_weights checks the tags before rebinding."""
    from aiter.aot.flydsl import mega_moe as aot

    moe = _build_muse(dry)
    job = _muse_norm_job()
    interleaved = aot._weights(dict(job, w1_gate_up="interleaved"), dry)
    with pytest.raises(ValueError, match="w1 is interleaved"):
        moe.bind_weights(**interleaved)
    # The matching order still binds.
    moe.bind_weights(**aot._weights(job, dry))


def _norm_stub(mtpr=2048, topk=8, model_dim=64):
    """Norm instance without its constructor (CPU)."""
    import torch

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)
    moe.post_gemm2_rmsnorm, moe.post_gemm2_rms_zero_centered = True, True
    moe._m31_full_a4w4 = False
    moe.mtpr, moe.topk, moe.model_dim = mtpr, topk, model_dim
    moe.dev = torch.device("cpu")
    moe._unit_wts = torch.ones(mtpr, topk)
    moe._bundle_plan = _plan(mtpr, small=(), large=True)
    return moe


def test_post_norm_arguments_are_checked_before_any_launch():
    """Refusals come before dispatch, so no rank waits on a peer that raised."""
    import torch

    moe = _norm_stub()
    weight = torch.ones(moe.model_dim, dtype=torch.bfloat16)
    assert moe._post_norm(weight, 1e-5) == (weight, 1e-5)
    assert moe._post_norm(weight, 1)[1] == 1.0
    bad_weights = [
        ("is required", None),
        ("contiguous bfloat16", weight.float()),
        (
            "contiguous bfloat16",
            torch.ones(2 * moe.model_dim, dtype=torch.bfloat16)[::2],
        ),
        ("must have shape", torch.ones(moe.model_dim + 1, dtype=torch.bfloat16)),
        (
            "must have shape",
            torch.ones(moe.model_dim, dtype=torch.bfloat16, device="meta"),
        ),
    ]
    for match, bad in bad_weights:
        with pytest.raises(ValueError, match=match):
            moe._post_norm(bad, 1e-6)
    with pytest.raises(ValueError, match="contiguous bfloat16"):
        moe._post_norm([1.0] * moe.model_dim, 1e-6)
    for eps in (0, -1e-6, float("nan")):
        with pytest.raises(ValueError, match="eps must be positive"):
            moe._post_norm(weight, eps)
    # Without the norm, a weight is a mistake and none is the call.
    moe.post_gemm2_rmsnorm = False
    assert moe._post_norm(None, 1e-6) is None
    with pytest.raises(ValueError, match="needs post_gemm2_rmsnorm=True"):
        moe._post_norm(weight, 1e-6)


def test_staged_post_norm_sends_unit_weights_and_combines_with_the_routers():
    import torch

    moe = _norm_stub()
    weight = torch.ones(moe.model_dim, dtype=torch.bfloat16)
    wts = torch.rand(5, moe.topk)
    sent, norm = moe._staged_post_norm(wts, 5, (weight, 1e-5))
    assert sent.shape == (5, moe.topk) and bool((sent == 1).all())
    assert sent.data_ptr() == moe._unit_wts.data_ptr()
    assert norm[0] is weight and norm[1] == 1e-5 and norm[2] is wts
    # Without the norm the router weights are the dispatch weights.
    assert moe._staged_post_norm(wts, 5, None) == (wts, None)
    for bad in (
        wts.double(),
        torch.rand(5, 2 * moe.topk)[:, ::2],
        torch.rand(4, moe.topk),
        torch.rand(5, moe.topk, device="meta"),
    ):
        with pytest.raises(ValueError):
            moe._staged_post_norm(bad, 5, (weight, 1e-5))


class _Recorder:
    """Records the calls of the method it replaces."""

    def __init__(self, result="out"):
        self.calls, self.result = [], result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def test_norm_reaches_every_route(monkeypatch):
    """forward() hands (weight, eps) to the route it picks; without a weight it refuses before any launch."""
    import contextlib

    import torch

    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2

    monkeypatch.setattr(mega_moe_v2, "torch_stream", lambda stream: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    moe = _norm_stub()
    weight = torch.ones(moe.model_dim, dtype=torch.bfloat16)
    rows = 5
    x = torch.zeros(rows, moe.model_dim, dtype=torch.bfloat16)
    x_q, scales = torch.zeros(rows, moe.model_dim // 2, dtype=torch.uint8), None
    wts = torch.rand(rows, moe.topk)
    ids = torch.zeros(rows, moe.topk, dtype=torch.int32)
    norm = {"post_gemm2_rms_weight": weight, "post_gemm2_rms_eps": 1e-5}

    # forward(): the route picked by max_tokens, with _post_norm()'s tuple.
    moe._forward_route = forward_route = _Recorder()
    for max_tokens, route in ((None, ROUTE_STAGED), (2048, ROUTE_LARGE_M)):
        forward_route.calls.clear()
        assert moe.forward(x, wts, ids, max_tokens=max_tokens, **norm) == "out"
        ((args, kwargs),) = forward_route.calls
        assert args[0] == (route, 2048) and kwargs["post_norm"] == (weight, 1e-5)
    # shared_in: the dense path adds its rows to the routed ones, the norm still on the routed call.
    shared = torch.ones(rows, moe.model_dim, dtype=torch.bfloat16)
    moe._large_m = types.SimpleNamespace(shared_in_ready=lambda *_: False)
    forward_route.result = torch.zeros(moe.mtpr, moe.model_dim, dtype=torch.bfloat16)
    forward_route.calls.clear()
    out = moe.forward(
        x,
        wts,
        ids,
        max_tokens=2048,
        shared_in=types.SimpleNamespace(dense=lambda: shared),
        **norm,
    )
    assert forward_route.calls[0][1]["post_norm"] == (weight, 1e-5)
    assert bool((out[:rows] == 1).all()) and not bool(out[rows:].any())
    # A norm instance's calls need a weight; nothing launches without one.
    forward_route.calls.clear()
    with pytest.raises(ValueError, match="post_gemm2_rms_weight is required"):
        moe.forward(x, wts, ids, max_tokens=2048)
    with pytest.raises(ValueError, match="post_gemm2_rms_weight is required"):
        moe.forward_prequant(x_q, scales, wts, ids, max_tokens=2048)
    assert not forward_route.calls

    # _launch_route(): the large-input route's keyword is there with the norm and absent without it.
    moe._large_m = large = types.SimpleNamespace(forward=_Recorder())
    moe._launch_route(
        (ROUTE_LARGE_M, 2048), x, wts, ids, True, None, None, 2048, (weight, 1e-5)
    )
    moe._launch_route((ROUTE_LARGE_M, 2048), x, wts, ids, True, None, None, 2048, None)
    assert large.forward.calls[0][1]["post_norm"] == (weight, 1e-5)
    assert "post_norm" not in large.forward.calls[1][1]

    # forward_prequant(): staged through _run_joint, large-input as the keyword.
    moe._run_joint = run_joint = _Recorder()
    assert moe.forward_prequant(x_q, scales, wts, ids, **norm) == "out"
    ((args, kwargs),) = run_joint.calls
    sent = args[2]
    assert sent.data_ptr() == moe._unit_wts.data_ptr() and sent.shape == (
        rows,
        moe.topk,
    )
    assert kwargs["post_norm"][:2] == (weight, 1e-5) and kwargs["post_norm"][2] is wts
    moe._large_m = types.SimpleNamespace(forward_prequant=_Recorder())
    assert moe.forward_prequant(x_q, scales, wts, ids, max_tokens=2048, **norm) == "out"
    ((args, kwargs),) = moe._large_m.forward_prequant.calls
    assert kwargs["post_norm"] == (weight, 1e-5)


# EP8 Kimi-K3: 896 experts (112 a rank), top-16, 3584x3072, SiTUv2 without a SwiGLU clamp.
KIMI_K3 = dict(
    V4_PRO, model_dim=3584, inter_dim=3072, experts=896, topk=16, swiglu_limit=0.0
)


def test_kimi_k3_fused_layout():
    """EP8 Kimi-K3 takes the fused routes with A8W4 and A4W4, SiTUv2 and no SwiGLU clamp only."""
    for quant in ("a8w4", "a4w4"):
        assert fused_layout_supported(**dict(KIMI_K3, quant=quant), act="situv2")
        assert not fused_layout_supported(**dict(KIMI_K3, quant=quant))
        assert not fused_layout_supported(
            **dict(KIMI_K3, quant=quant, swiglu_limit=10.0), act="situv2"
        )
    assert not fused_layout_supported(**dict(KIMI_K3, topk=8), act="situv2")
    assert not fused_layout_supported(**dict(KIMI_K3, world_size=4), act="situv2")
    assert not fused_layout_supported(**KIMI_K26, act="situv2")


# MegaMoEV2 post-combine RMSNorm / Add+RMSNorm (+ residual & MXFP8 output).


def test_post_combine_norm_constructor_and_launchers(dry):
    """Constructor guards, F16 buffer sizing, F23 skip-staged, and launcher signatures."""
    import inspect

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = next(
        j
        for j in aot.production_jobs(quants=("a8w4",))
        if j["world_size"] == 4 and j["experts_per_rank"] == 96 and j["mtpr"] == 8192
    )
    kw4, w4 = aot._moe_kwargs(job), aot._weights(job, dry)
    bad = (
        ({"post_combine_rms_zero_centered": True}, "require post_combine_rmsnorm=True"),
        ({"post_combine_add_residual": True}, "require post_combine_rmsnorm=True"),
        ({"post_combine_quant_fp8": True}, "require post_combine_rmsnorm=True"),
        (
            {"post_gemm2_rmsnorm": True, "post_combine_rmsnorm": True},
            "cannot be combined",
        ),
        (
            {"routed": False, "small_m_mtprs": None, "post_combine_rmsnorm": True},
            "fused-only",
        ),
        (
            {"m31_full_a4w4": True, "post_combine_rmsnorm": True},
            "cannot be combined with m31_full_a4w4",
        ),
    )
    for patch, msg in bad:
        with pytest.raises(ValueError, match=msg):
            MegaMoEV2(**{**kw4, **patch}, **w4)

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime

    m31_job = next(
        j
        for j in aot.production_jobs(quants=("a4w4",))
        if j["world_size"] == 8 and j["model_dim"] == 6144 and j["mtpr"] == 512
    )
    m31_kw = aot._moe_kwargs(m31_job)
    m31_w = aot._weights(m31_job, dry)
    with pytest.raises(ValueError, match="cannot be combined with m31_full_a4w4"):
        SmallMRuntime(
            rank=m31_kw["rank"],
            world_size=m31_kw["world_size"],
            model_dim=m31_kw["model_dim"],
            inter_dim=m31_kw["inter_dim"],
            experts=m31_kw["experts"],
            topk=m31_kw["topk"],
            quant=m31_kw["quant"],
            max_tok_per_rank=512,
            swiglu_limit=m31_kw["swiglu_limit"],
            act=m31_kw["act"],
            m31_full_a4w4=True,
            post_combine_rmsnorm=True,
            **m31_w,
        )

    pc = {
        "post_combine_rmsnorm": True,
        "post_combine_add_residual": True,
        "post_combine_rms_zero_centered": True,
        "post_combine_quant_fp8": True,
    }
    moe0, moe4 = MegaMoEV2(**kw4, **w4), MegaMoEV2(**kw4, **w4, **pc)
    assert moe4._bundle_plan.small_m_mtprs == (256, 512) and moe4._large_m is not None
    assert moe4.comb_op is None and moe4._s1_op is None and moe4._skip_staged
    kw128 = {**kw4, "max_tok_per_rank": 128, "small_m_mtprs": (256,)}
    m128 = MegaMoEV2(
        **kw128, **w4, post_combine_rmsnorm=True, post_combine_quant_fp8=True
    )
    assert m128._post_combine_buffers[0].shape == (256, 5120)
    assert m128._post_combine_buffers[1].shape == (256, 160)

    def _info(h):
        fn = h._aiter_aot.make_exe().func
        kn = next(
            c.cell_contents._name
            for c in fn.__closure__
            if hasattr(c.cell_contents, "_name")
        )
        return fn.__name__, kn, list(inspect.signature(fn).parameters)

    cs = moe0._small_m_runtimes[0].launch_config(128)
    sn, sk, sp = _info(moe0._small_m_runtimes[0]._launcher(cs))
    pn, pk, pp = _info(moe4._small_m_runtimes[0]._launcher(cs))
    qn, qk, qp = _info(moe4._small_m_runtimes[0]._launcher(cs, 1, (32, 64, 128)))
    pc_p = [
        "pc_gain",
        "pc_eps",
        "pc_res_in",
        "pc_res_out",
        "pc_out_fp8",
        "pc_out_scale",
        "stream",
    ]
    assert sn == "launch" and "_pcn" not in sk and sp[-2:] == ["i32_rank", "stream"]
    assert pn == "launch_pc" and pk.endswith("_pcn_pczc_pca_pcq") and pp[-7:] == pc_p
    assert qn == "launch_sh_pc" and "_pcn" in qk and qp[-7:] == pc_p

    cl = moe0._large_m.launch_config(8192)
    ln0, _, lp0 = _info(moe0._large_m._bind_fused_launch(cl)[0])
    ln1, _, lp1 = _info(moe4._large_m._bind_fused_launch(cl)[0])
    assert ln0 == "launch" and lp0[-3:] == ["c_norm_gain", "c_norm_eps", "stream"]
    assert ln1 == "launch_pc"
    assert lp1[-5:] == ["c_res_in", "c_res_out", "c_out_fp8", "c_out_scale", "stream"]


def test_post_combine_norm_large_m_specs():
    """Post-combine norm preserves comb_split/s2_spec and rejects post_norm."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import (
        LargeMRuntime,
        large_m_kernel_specs,
    )

    fl = {
        "post_combine_norm": True,
        "post_combine_zero_centered": True,
        "post_combine_add_residual": True,
        "post_combine_quant_fp8": True,
    }
    cases = (
        (8, V41_FLASH_EP8_SHAPE, "a4w4", 1024, 1024, 4),
        (8, V41_FLASH_EP8_SHAPE, "a4w4", 8192, 1024, 2),
        (4, V41_FLASH_EP4_SHAPE, "a8w4", 8192, 8192, 1),
        (2, V41_FLASH_EP2_SHAPE, "a8w4", 8192, 8192, 1),
    )
    for w, sh, q, mtpr, bkt, exp_sp in cases:
        cfg = select_fused_config(bkt, mtpr, quant=q, **sh)
        m, iv, epr = sh["model_dim"], sh["inter_dim"], sh["experts_per_rank"]
        dt = "fp4" if q == "a4w4" else "fp8"
        nvm = LargeMRuntime.payload_capacity(
            world_size=w,
            model_dim=m,
            inter_dim=iv,
            experts=w * epr,
            topk=6,
            max_tok_per_rank=mtpr,
            a_dtype=dt,
        )[0]
        b = {
            "model_dim": m,
            "inter_dim": iv,
            "topk": 6,
            "npes": w,
            "mtpr": mtpr,
            "experts_per_rank": epr,
            "num_valid_max": nvm,
        }
        s2_off, c_off = large_m_kernel_specs(cfg, **b)
        assert not any(k.startswith("post_combine") for k, _ in c_off)
        s2_on, c_on = large_m_kernel_specs(cfg, **b, **fl)
        cd = dict(c_on)
        assert s2_on == s2_off and cd.get("split", 1) == exp_sp
        assert all(cd[k] is True for k in fl)

    v4p = {
        "world_size": 8,
        "experts_per_rank": 48,
        "model_dim": 7168,
        "inter_dim": 3072,
    }
    cv4 = select_fused_config(8192, 8192, quant="a8w4", **v4p)
    v4b = {**b, "model_dim": 7168, "inter_dim": 3072, "npes": 8, "experts_per_rank": 48}
    with pytest.raises(ValueError, match="post_norm excludes post_combine_norm"):
        large_m_kernel_specs(cv4, **v4b, post_norm=True, post_combine_norm=True)


def _pc_stub(*, mtpr=2048, model_dim=512, add_residual=False, quant_fp8=False):
    import torch

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    moe = object.__new__(MegaMoEV2)
    moe._m31_full_a4w4 = False
    moe.post_gemm2_rmsnorm = moe.post_gemm2_rms_zero_centered = False
    moe.post_combine_rmsnorm, moe.post_combine_rms_zero_centered = True, False
    moe.post_combine_add_residual, moe.post_combine_quant_fp8 = add_residual, quant_fp8
    moe.mtpr, moe.topk, moe.model_dim, moe.dev = mtpr, 6, model_dim, torch.device("cpu")
    moe._bundle_plan = build_mega_moe_bundle_plan(
        mtpr,
        small_m_mtprs=(256, 512),
        large_m=mtpr in LARGE_M_MTPRS,
        experts_per_rank=96,
        model_dim=5120,
        inter_dim=2304,
        world_size=4,
    )
    cap = max((mtpr, *moe._bundle_plan.small_m_mtprs))
    bfp8 = torch.empty(cap, model_dim, dtype=torch.float8_e4m3fn)
    bsc = torch.empty(cap, model_dim // 32, dtype=torch.uint8)
    moe._post_combine_buffers = (bfp8, bsc) if quant_fp8 else None
    return moe


def test_post_combine_norm_validation_aliasing_and_routing(monkeypatch):
    """Validation (weight/eps/aliasing F15/F25), F16/F17/F22 defaults, routing, F14 shared_in."""
    import contextlib
    import types

    import torch

    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2
    from aiter.ops.flydsl.kernels.mega_moe.weights import (
        SharedExpertInput,
        _ValidatedPostCombineNorm,
        resolve_post_combine_norm,
        shared_read_tensors,
    )

    monkeypatch.setattr(mega_moe_v2, "torch_stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    r, d = 8, 512
    moe = _pc_stub(model_dim=d, add_residual=True, quant_fp8=True)
    x, res, ro = (torch.zeros(r, d, dtype=torch.bfloat16) for _ in range(3))
    w, wts = torch.ones(d, dtype=torch.bfloat16), torch.rand(r, 6)
    ids = torch.zeros(r, 6, dtype=torch.int32)
    fp8 = torch.empty(r, d, dtype=torch.float8_e4m3fn)
    sc = torch.empty(r, 16, dtype=torch.uint8)
    bk = torch.zeros(r + 2, d, dtype=torch.bfloat16)
    sb = torch.zeros(r * d * 2, dtype=torch.uint8)
    z16 = [torch.zeros(16, dtype=torch.uint8) for _ in range(4)]
    sh = SharedExpertInput(sb[: r * d].view(r, d), sc, *z16, lambda: None)

    def _v(t, dt, cols):
        return t.view(dt).reshape(-1)[: r * cols].view(r, cols)

    err_cases = (
        ({0: None}, "required"),
        ({0: w.float()}, "contiguous bfloat16"),
        ({1: float("inf")}, "finite"),
        ({1: 0.0}, "finite"),
        ({1: True}, "finite"),
        ({1: 1e-40}, "finite"),
        ({1: 1e39}, "finite"),
        ({2: None, 3: None}, "residual is required"),
        ({2: bk[:r], 3: bk[1 : r + 1]}, "overlaps"),
        ({3: x}, "overlaps"),
        ({3: bk[:r], 7: (("topk_ids", _v(bk, torch.int32, 6)),)}, "overlaps"),
        ({3: bk[:r], 7: (("wts", _v(bk, torch.float32, 6)),)}, "overlaps"),
        ({3: bk[:r], 7: (("scales", _v(bk, torch.uint8, 16)),)}, "overlaps"),
        (
            {3: sb.view(torch.bfloat16).view(r, d), 7: shared_read_tensors(sh)},
            "overlaps",
        ),
        ({5: None}, "both be provided"),
        ({6: False}, r"\(256, 512\)"),
        ({4: _v(ro, torch.float8_e4m3fn, d)}, "overlap"),
        ({7: (("topk_ids", _v(fp8, torch.int32, 6)),)}, "overlaps"),
    )
    for ov, msg in err_cases:
        a = [w, 1e-6, res, ro, fp8, sc, True, ()]
        for idx, val in ov.items():
            a[idx] = val
        with pytest.raises(ValueError, match=msg):
            moe._post_combine_norm(*a[:6], r, 256, a[6], x, read_tensors=a[7])

    # In-place residual, F17 defaulting & strict None reject, F22 fast path, F16 mtpr=128.
    p = moe._post_combine_norm(w, 1e-6, res, res, fp8, sc, r, 256, True, x)
    assert isinstance(p, _ValidatedPostCombineNorm) and p[2] is res and p[3] is res
    ck = {"run_tokens": r, "capacity": 256, "model_dim": d, "device": moe.dev}
    fl = (True, True, True)
    raw = (w, 1e-6, res, ro, None, None)
    df = resolve_post_combine_norm(
        fl, raw, default_buffers=moe._post_combine_buffers, inp=x, **ck
    )
    assert df[4].shape == (r, d) and df[5].shape == (r, 16)
    assert resolve_post_combine_norm(fl, df, **ck) is df
    with pytest.raises(ValueError, match="out_fp8 and out_scale are required"):
        resolve_post_combine_norm(fl, raw, **ck)
    m128 = _pc_stub(mtpr=128, model_dim=d, quant_fp8=True)
    p128 = m128._post_combine_norm(w, 1e-6, None, None, None, None, r, 256, False, x)
    assert p128[4].shape == (256, d) and p128[5].shape == (256, 16)

    # Routing: staged rejected, _moev2 bypassed, small_m & large_m pass validated tuple.
    assert moe._moev2(False, x, None, wts, ids, None, True, None, 256, None) is None
    moe._forward_route = rec = _Recorder()
    fkw = {"post_combine_rms_weight": w, "residual": res, "residual_out": ro}
    with pytest.raises(ValueError, match="fused-only"):
        moe.forward(x, wts, ids, max_tokens=None, **fkw)
    for mt, exp in ((16, (ROUTE_SMALL_M, 256)), (1024, (ROUTE_LARGE_M, 2048))):
        rec.calls.clear()
        moe.forward(x, wts, ids, max_tokens=mt, **fkw)
        assert rec.calls[0][0][0] == exp
        assert isinstance(
            rec.calls[0][1]["post_combine_norm"], _ValidatedPostCombineNorm
        )

    # F14: _forward_shared handles empty rank & unready small_m/large_m shards without raising.
    class _Rt:
        def __init__(self):
            self.calls = []

        def shared_in_ready(self, n, s):
            return 0

        def forward(self, *a, **kw):
            self.calls.append(kw)
            return "ok"

    sh_d = torch.ones(r, d, dtype=torch.bfloat16)
    moe._small_m_runtimes, moe._large_m = [_Rt(), _Rt()], _Rt()
    rec.calls.clear()

    def _fsh(rt, x0, w0, i0, sh_arg, mt):
        return moe._forward_shared(
            rt,
            x0,
            w0,
            i0,
            sh_arg,
            stream=None,
            slice_output=True,
            mask_invalid_slots=None,
            max_tokens=mt,
            post_combine_norm=p,
        )

    sh0 = types.SimpleNamespace(dense=lambda: pytest.fail("no dense on 0 rows"))
    _fsh((ROUTE_SMALL_M, 256), x[:0], wts[:0], ids[:0], sh0, 16)
    assert len(rec.calls) == 1 and rec.calls[0][1]["post_combine_norm"] is p
    sh_o = types.SimpleNamespace(dense=lambda: sh_d)
    assert _fsh((ROUTE_SMALL_M, 256), x, wts, ids, sh_o, 16) == "ok"
    assert moe._small_m_runtimes[0].calls[0]["shared_dense"] is sh_d
    assert _fsh((ROUTE_LARGE_M, 2048), x, wts, ids, sh_o, 1024) == "ok"
    assert moe._large_m.calls[0]["shared_dense"] is sh_d

    moe.post_combine_rmsnorm = False
    moe.post_combine_add_residual = moe.post_combine_quant_fp8 = False
    for bad in ({"post_combine_rms_weight": w}, {"residual": res}, {"out_fp8": fp8}):
        with pytest.raises(ValueError, match="post_combine_rmsnorm=True"):
            moe.forward(x, wts, ids, max_tokens=16, **bad)


def test_post_combine_norm_weight_alias_shared_out_and_stream(monkeypatch):
    """Verify weight aliasing rejection, large_m shared_in out_bf16=None, and SmallM fx.Stream."""
    import contextlib
    import types

    import flydsl.expr as fx
    import torch

    from aiter.ops.flydsl.kernels.mega_moe import (
        mega_moe_large_m,
        mega_moe_small_m,
        mega_moe_v2,
        v41_shared_expert,
    )

    monkeypatch.setattr(mega_moe_v2, "torch_stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())

    r, d = 8, 512
    moe = _pc_stub(model_dim=d, add_residual=True, quant_fp8=True)
    x, res, ro = (torch.zeros(r, d, dtype=torch.bfloat16) for _ in range(3))
    w, wts = torch.ones(d, dtype=torch.bfloat16), torch.rand(r, 6)
    ids = torch.zeros(r, 6, dtype=torch.int32)
    fp8 = torch.empty(r, d, dtype=torch.float8_e4m3fn)
    sc = torch.empty(r, 16, dtype=torch.uint8)
    moe._forward_route = _Recorder()

    # Thread 2: outputs aliasing bound w1 / w1_scale / w2 / w2_scale are rejected everywhere.
    wt_bufs = [torch.zeros(r * d * 2, dtype=torch.uint8) for _ in range(4)]
    moe._bound_w1, moe._bound_w1_scale, moe._bound_w2, moe._bound_w2_scale = wt_bufs
    for idx, name in enumerate(("w1", "w1_scale", "w2", "w2_scale")):
        ro_alias = wt_bufs[idx].view(torch.bfloat16).view(r, d)
        with pytest.raises(ValueError, match=f"residual_out overlaps {name}"):
            moe.forward(
                x,
                wts,
                ids,
                max_tokens=16,
                post_combine_rms_weight=w,
                residual=res,
                residual_out=ro_alias,
            )
    # Direct SmallMRuntime.forward and LargeMRuntime.forward reject weight aliasing too.
    for cls, extra in (
        (mega_moe_small_m.SmallMRuntime, {}),
        (mega_moe_large_m.LargeMRuntime, {"max_tokens": 1024}),
    ):
        rt = object.__new__(cls)
        rt.post_combine_rmsnorm = rt.post_combine_add_residual = True
        rt.post_combine_quant_fp8 = False
        rt.mtpr, rt.model_dim, rt.topk, rt.dev = 2048, d, 6, torch.device("cpu")
        rt._s1_w1, rt._s1_w1_scale, rt.w2, rt.w2_scale = wt_bufs
        rt.comb_op = types.SimpleNamespace(
            combine_output=lambda m: torch.zeros(m, d, dtype=torch.bfloat16)
        )
        with pytest.raises(ValueError, match="residual_out overlaps w2"):
            rt.forward(
                x,
                wts,
                ids,
                **extra,
                post_combine_rms_weight=w,
                residual=res,
                residual_out=wt_bufs[2].view(torch.bfloat16).view(r, d),
            )

    # Thread 5: ready large_m shared_in allocates a fresh output, so x aliasing combine_output is allowed.
    comb_buf = torch.zeros(2048, d, dtype=torch.bfloat16)

    class _LargeStub:
        def __init__(self, ready):
            self.ready, self.calls = ready, []
            self.comb_op = types.SimpleNamespace(combine_output=lambda m: comb_buf)

        def shared_in_ready(self, n, s):
            return self.ready

        def forward(self, *a, **kw):
            self.calls.append(kw)
            return "ok"

    sh_obj = types.SimpleNamespace(
        dense=lambda: torch.zeros(r, d, dtype=torch.bfloat16),
        **{
            a: torch.zeros(16, dtype=torch.uint8)
            for a in (
                "x_fp8",
                "x_scale",
                "gate_up",
                "gate_up_scale",
                "down",
                "down_scale",
            )
        },
    )
    monkeypatch.delenv(v41_shared_expert.V41_SHARED_ENV, raising=False)
    moe._large_m = _LargeStub(True)
    assert (
        moe.forward(
            comb_buf[:r],
            wts,
            ids,
            max_tokens=1024,
            shared_in=sh_obj,
            post_combine_rms_weight=w,
            residual=res,
            residual_out=ro,
            out_fp8=fp8,
            out_scale=sc,
        )
        == "ok"
    )
    # When shared_in is unready (falls back to shared_dense writing combine_output), aliasing is rejected.
    moe._large_m = _LargeStub(False)
    with pytest.raises(ValueError, match="out overlaps inp"):
        moe.forward(
            comb_buf[:r],
            wts,
            ids,
            max_tokens=1024,
            shared_in=sh_obj,
            post_combine_rms_weight=w,
            residual=res,
            residual_out=ro,
            out_fp8=fp8,
            out_scale=sc,
        )

    # Thread 1: SmallMRuntime.forward resolves non-current fx.Stream via torch_stream for copy & launch.
    seen_streams = []
    rt_s = object.__new__(mega_moe_small_m.SmallMRuntime)
    rt_s._m31_full_a4w4 = False
    rt_s.post_combine_rmsnorm = rt_s.post_combine_add_residual = False
    rt_s.post_combine_quant_fp8 = False
    rt_s.mtpr, rt_s.model_dim, rt_s.topk, rt_s.dev = 256, d, 6, torch.device("cpu")
    rt_s._s1_w1 = rt_s._s1_w1_scale = rt_s.w2 = rt_s.w2_scale = None
    rt_s.comb_op = types.SimpleNamespace(
        combine_output=lambda m: torch.zeros(m, d, dtype=torch.bfloat16)
    )
    rt_s.w2_dispatch_table = lambda w2, w2s: None
    rt_s._select_config = lambda n: "cfg"
    rt_s._launch = lambda cfg, n, x0, i0, w0, fx_s, **kw: seen_streams.append(
        ("launch", fx_s.value, kw.get("shared_add"))
    )
    fake_s = types.SimpleNamespace(cuda_stream=4242)
    monkeypatch.setattr(
        mega_moe_small_m,
        "torch_stream",
        lambda s: (
            fake_s
            if isinstance(s, fx.Stream) and s.value == 4242
            else pytest.fail("bad stream")
        ),
    )

    @contextlib.contextmanager
    def _rec_stream(s):
        seen_streams.append(("copy", s.cuda_stream))
        yield

    monkeypatch.setattr(torch.cuda, "stream", _rec_stream)
    rt_s.forward(
        x,
        wts,
        ids,
        stream=fx.Stream(4242),
        shared_dense=torch.ones(r, d, dtype=torch.bfloat16),
    )
    assert seen_streams == [("copy", 4242), ("launch", 4242, True)]


def test_post_combine_norm_preload_shared_add_non_v41(dry, monkeypatch):
    """Thread 4: non-V4.1 post_combine_rmsnorm instances preload dense shared_add=True variants."""
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_large_m
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = next(
        j
        for j in aot.production_jobs(quants=("a8w4",))
        if j["world_size"] == 8 and j["model_dim"] == 7168 and j["mtpr"] == 8192
    )
    moe = MegaMoEV2(
        **aot._moe_kwargs(job), **aot._weights(job, dry), post_combine_rmsnorm=True
    )
    sm_rt, lm_rt = moe._small_m_runtimes[0], moe._large_m
    assert not sm_rt._v41_shared and not lm_rt._v41_shared

    sm_calls, lm_calls = [], []
    monkeypatch.setattr(sm_rt, "_launch", lambda *a, **kw: sm_calls.append(kw))
    monkeypatch.setattr(
        lm_rt, "_run_fused_stage1", lambda *a, **kw: lm_calls.append(kw)
    )
    monkeypatch.setattr(mega_moe_large_m, "_preload_compiled", lambda *a, **kw: None)
    sm_rt.preload_aot_bundle()
    lm_rt.preload_aot_bundle()
    assert any(c.get("shared_add") for c in sm_calls) and any(
        not c.get("shared_add") for c in sm_calls
    )
    assert any(c.get("comb_out") is not None for c in lm_calls) and any(
        c.get("comb_out") is None for c in lm_calls
    )
