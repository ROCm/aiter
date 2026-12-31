# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEV2 on gfx950: route selection, one plan picks the route of every call -- no GPU needed.

Every EP rank must take the same route for a call, so the plan's choice may
depend only on EP-wide inputs (the plan and the call's max_tokens). The
multi-GPU behaviour of each route (EP8 DeepSeek-V4-Pro, EP8 / EP4 / EP2 DeepSeek-V4.1-Flash)
lives in op_tests/multigpu_tests/test_mega_moe_v2.py: --suite size for an
instance per capacity (or the large-input route alone), --suite routes for the
instance that serves both.
"""

import pytest
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl", reason="MegaMoE is built with FlyDSL")
install_mori_stand_in()

import hashlib
import types
from dataclasses import astuple, fields, replace
from itertools import pairwise

from aiter.aot.flydsl import mega_moe as aot
from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
    DEFAULT_SMALL_M_MTPRS,
    FUSED_QUANTS,
    FUSED_TOKEN_BUCKETS,
    LARGE_M_MIN_TOKENS,
    LARGE_M_MTPRS,
    ROUTE_LARGE_M,
    ROUTE_SMALL_M,
    Gemm1Knobs,
    Gemm2Knobs,
    fused_layout_supported,
    fused_limit_violation,
    instance_bundle_plan,
    large_m_buckets,
    large_m_layout_mtpr,
    nearest_token_bucket,
    select_fused_config,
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
    "topk": 8,
}
# EP8 DeepSeek-R1 (A4W4) / DeepSeek-V3 (A8W4): 32 experts a rank, K2.6's dims and top-8, SiLU without a clamp.
R1_V3_SHAPE = dict(KIMI_K26_SHAPE, experts_per_rank=32)
# EP8 / EP4 Muse Spark: 32 / 64 experts a rank, top-8, unclamped SwiGLU; its A4W4 large-input route is tuned.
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
        "topk": 8,
    }


MTPRS = tuple(b for b in FUSED_TOKEN_BUCKETS if b >= 16)


def _plan(mtpr, layout=V4_PRO, *, small=None):
    """The routes of an instance of ``layout`` at capacity ``mtpr`` on 256 CUs (``small``: pinned small-input
    capacities)."""
    return instance_bundle_plan(mtpr, num_cu=256, small_m_mtprs=small, **layout)


@pytest.mark.parametrize("world, epr", ((4, 32), (8, 16)))
def test_m31_fused_layout(world, epr):
    """EP4 / EP8 MiniMax-M3.1: fused with its SwiGLU-OAI at 7, both quants, the large-input route past the
    small-input capacities, BF16 rows on every rank."""
    m31 = dict(
        V4_PRO, world_size=world, model_dim=6144, inter_dim=3072, experts=128, topk=4
    )
    m31.update(act="swigluoai", swiglu_limit=7.0)
    for quant in ("a8w4", "a4w4"):
        assert fused_layout_supported(**{**m31, "quant": quant})
    shape = {
        "world_size": world,
        "experts_per_rank": epr,
        "model_dim": 6144,
        "inter_dim": 3072,
    }
    assert all(large_m_layout_mtpr(mtpr, **shape) for mtpr in LARGE_M_MTPRS)
    for quant in ("a8w4", "a4w4"):
        for mtpr in (256, 512):
            for tokens in (b for b in (*FUSED_TOKEN_BUCKETS, 104, 384) if b <= mtpr):
                config = select_fused_config(tokens, mtpr, **shape, topk=4, quant=quant)
                assert config.gemm1_knobs.bf16_rows_always
                # Uneven and idle ranks can select different buckets in the same launch.
                assert config.gemm1_knobs.arrive == (quant == "a8w4")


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


@pytest.mark.parametrize("world", MUSE_SPARK_WORLDS)
def test_muse_spark_fused_layout(world):
    """Muse Spark is within the fused limits with either quant; its A4W4 large-input route alone is tuned
    (A4W4_LARGE_M_TUNED_LAYOUTS: the GEMM1 fold_tail), A8W4 runs the default large-input configs.
    """
    muse = dict(MUSE_SPARK, world_size=world)
    assert fused_layout_supported(**muse)
    assert fused_layout_supported(**dict(muse, quant="a8w4"))
    assert not _tuned(muse)
    shape = _muse_spark_shape(world)
    for mtpr in LARGE_M_MTPRS:
        assert _plan(mtpr, muse).large_m, mtpr
        for bucket in large_m_buckets(mtpr):
            a4w4 = select_fused_config(bucket, mtpr, quant="a4w4", **shape)
            a8w4 = select_fused_config(bucket, mtpr, quant="a8w4", **shape)
            folds = (a4w4.gemm1_knobs.fold_tail, a8w4.gemm1_knobs.fold_tail)
            assert folds == (16, 0), (mtpr, bucket)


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
        g2_spec, c_spec = large_m_kernel_specs(config, **kw)
        g2 = dict(g2_spec)
        assert g2["comb_inp_nbytes"] < 1 << 31, mtpr
        assert bool(g2.get("g2_skip_pad")) == (world == 4 or mtpr < 32768), mtpr
        assert "post_norm" not in dict(c_spec)
        g2_norm, c_norm = large_m_kernel_specs(
            config, **kw, post_norm=True, post_norm_zero_centered=True
        )
        assert g2_norm == g2_spec
        assert dict(c_norm)["post_norm"] and dict(c_norm)["post_norm_zero_centered"]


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
        "w1 16x16": shuffle_weight(w, (16, 16)),
        "w1 untagged": w.clone(),
        "scale interleaved": shuffle_scale_a16w4(s, 2, True),
        "scale gate_up=False": shuffle_scale_a16w4(s, 2, False),
        "scale 16x16": shuffle_scale(s),
        "w1 16x16 .data": data(shuffle_weight(w, (16, 16))),
        "scale interleaved .data": data(shuffle_scale_a16w4(s, 2, True)),
    }


@pytest.mark.parametrize(
    "separated, w1, scale, match",
    [
        # "interleaved" (the default): what every caller passes, tagged or not.
        (False, "w1 interleaved", "scale interleaved", None),
        (False, "w1 untagged", "scale 16x16", None),
        (False, "w1 16x16", "scale interleaved", "w1 is separated"),
        (False, "w1 a16w4 ggu", "scale interleaved", "w1 is separated"),
        (False, "w1 interleaved", "scale gate_up=False", "w1_scale must be"),
        # "separated" (AITER's 16x16 shuffle_weight W1): contradicting tags are refused; absent tags are taken as
        # declared.
        (True, "w1 16x16", "scale interleaved", None),
        (True, "w1 interleaved", "scale interleaved", "w1 is interleaved"),
        (True, "w1 16x16 .data", "scale interleaved .data", None),
        (True, "w1 untagged", "scale 16x16", None),
        (True, "w1 16x16", "scale gate_up=False", "w1_scale must be"),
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
    """Every large-input config with g2_skip_pad, on every tuned layout, quant, capacity and
    bucket, keeps its class bytes after 32 bytes of the A-scale LDS bytes (asserted where the
    kernel compiles): one a GEMM2 m-block, or an m-tile with ungated g2_u128 (a bit an m-tile with
    g2_u128 mode 1 where bytes do not fit), in SBM rows, plus the GEMM1 fold_tail's short rows, of
    model_dim / 32 bytes."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        A4W4_LARGE_M_TUNED_LAYOUTS,
        TUNED_LAYOUTS,
    )
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import (
        LargeMRuntime,
        large_m_kernel_specs,
    )

    checked = 0
    packed = set()
    layouts = sorted(TUNED_LAYOUTS | A4W4_LARGE_M_TUNED_LAYOUTS)
    for world, model_dim, inter_dim, experts, topk in layouts:
        epr = experts // world
        shape = {"world_size": world, "model_dim": model_dim, "inter_dim": inter_dim}
        for quant in FUSED_QUANTS:
            for mtpr in LARGE_M_MTPRS:
                if not large_m_layout_mtpr(mtpr, experts_per_rank=epr, **shape):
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
                        bucket,
                        mtpr,
                        experts_per_rank=epr,
                        topk=topk,
                        quant=quant,
                        **shape,
                    )
                    g2_spec, _ = large_m_kernel_specs(
                        config,
                        model_dim=model_dim,
                        inter_dim=inter_dim,
                        topk=topk,
                        npes=world,
                        mtpr=mtpr,
                        experts_per_rank=epr,
                        num_valid_max=num_valid_max,
                    )
                    g2 = dict(g2_spec)
                    if not g2.get("g2_skip_pad"):
                        continue
                    u128 = g2.get("g2_u128")
                    gated = bool(u128) and u128[0] == 2 and bool(u128[3])
                    blocks = g2["max_g2_m_blocks"]
                    class_bytes = -(-blocks // 2) if u128 and not gated else blocks
                    rows = g2["SBM"] + (
                        g2["g1_short_rows"] if g2.get("g1_fold_tail") else 0
                    )
                    room = rows * model_dim // 32
                    if u128 and u128[0] == 1 and 32 + class_bytes > room:
                        threads = g2["NW"] * 64
                        class_bytes = -(-class_bytes // (8 * threads)) * threads
                        packed.add((world, epr, model_dim, mtpr))
                    assert 32 + class_bytes <= room, (
                        world,
                        epr,
                        model_dim,
                        quant,
                        mtpr,
                        bucket,
                    )
                    checked += 1
    assert checked
    assert packed == {(8, 112, 3584, 32768)}


@pytest.mark.parametrize("quant", FUSED_QUANTS)
@pytest.mark.parametrize("mtpr", LARGE_M_MTPRS)
def test_kimi_k3_bf16_wire_skip_pad_fits(mtpr, quant):
    """An EP8 Kimi-K3 instance with combine_wire="bf16" runs no 128-row GEMM2 units, so skip_pad needs a class byte a
    GEMM2 m-block: its configs keep skip_pad only at the capacities where those fit the A-scale LDS bytes. At 32768
    its BF16 combine rows are past the 32-bit buffer offsets."""

    def build():
        return _offline_moe(
            8, 112, 3584, 3072, topk=16, quant=quant, max_tok_per_rank=mtpr, act="situv2",
            situ_beta=4.0, situ_linear_beta=25.0, combine_wire="bf16",
        )  # fmt: skip

    if mtpr == 32768:
        with pytest.raises(ValueError, match="32-bit buffer-resource ABI"):
            build()
        return
    runtime = build()._large_m
    for config in runtime._bucket_configs:
        k1, k2 = config.gemm1_knobs, config.gemm2_knobs
        assert config.p2p_quant == "none" and not k2.unit128
        rows = 128 + (k1.short_tail_rows if k1.fold_tail else 0)
        fits = 32 + -(-runtime._g1_nvm // 64) <= rows * 3584 // 32
        assert k2.skip_pad == fits == (mtpr <= 8192)


@pytest.mark.parametrize(
    "act, beta, one_rcp",
    [("situv2", 4.0, True), ("situv2", 1.0, False), ("situv2", 2.0, False), ("silu", 1.0, False)],
)  # fmt: skip
def test_one_reciprocal_situv2_is_of_beta_4(monkeypatch, act, beta, one_rcp):
    """epi_lean bit 5 (EP8 Kimi-K3's tune, set from the layout alone) computes SiTUv2 of beta 4 only: the GEMM1
    epilogue of an instance with another beta keeps the general form."""
    from unittest import mock

    from aiter.ops.flydsl.kernels.mega_moe import gemm_util

    # The constructor reads the thread index, which only exists in a kernel.
    monkeypatch.setattr(gemm_util, "fx", mock.MagicMock())
    epilogue = gemm_util.SiluQuantEpilogue(
        out_rsrc=None, out_scale_rsrc=None, sorted_rsrc=None, tokens=None, inter_dim=3072, m_repeat=1,
        num_acc_n=8, sort_block_m=128, tile_n=512, num_waves=8, lds_out=None, evec=8, out_tensor=object(),
        act=act, situ_beta=beta, lean=32, fused_v8=True,
    )  # fmt: skip
    assert epilogue._situ_1rcp == one_rcp


@pytest.mark.parametrize(
    "missing", (("situ_beta",), ("situ_linear_beta",), ("situ_beta", "situ_linear_beta"))
)  # fmt: skip
def test_situv2_requires_its_betas(missing):
    """act="situv2" without the checkpoint's betas raises instead of running another activation."""
    situ = {"situ_beta": 4.0, "situ_linear_beta": 25.0}
    for name in missing:
        del situ[name]
    with pytest.raises(ValueError, match="requires the checkpoint's situ_beta"):
        _offline_moe(
            8, 112, 3584, 3072, topk=16, quant="a8w4", max_tok_per_rank=1024, act="situv2", **situ
        )  # fmt: skip


def test_situ_betas_are_optional_for_other_acts():
    moe = _offline_moe(8, 48, 7168, 3072, topk=6, quant="a8w4", max_tok_per_rank=1024)
    assert (moe.act, moe.situ_beta, moe.situ_linear_beta) == ("silu", 1.0, 1.0)


# DeepSeek-V4.1-Flash (world_size, R) with R EPLB redundant experts of ATOM's profiles.
V41_FLASH_REDUNDANT = {8: (8, 16, 32), 4: (8, 16, 32, 64), 2: (8, 16, 32)}
_V41_FLASH = {
    8: (V41_FLASH_EP8, V41_FLASH_EP8_SHAPE),
    4: (V41_FLASH_EP4, V41_FLASH_EP4_SHAPE),
    2: (V41_FLASH_EP2, V41_FLASH_EP2_SHAPE),
}


def _v41_flash_shape(world, redundant):
    return dict(_V41_FLASH[world][1], experts_per_rank=(384 + redundant) // world)


@pytest.mark.parametrize(
    "world, net", ((8, "v41"), (4, "v41"), (2, "v41"), (8, "v4_pro"))
)
def test_redundant_experts(world, net):
    """V4.1-Flash / EP8 V4-Pro with 384 + R experts take the fused routes for every R the world size divides, the
    served R (TUNED_LAYOUTS; V4-Pro's EPLB profiles R 32 / 64) with the R=0 layout's configs.
    """
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        FUSED_QUANTS,
        TUNED_LAYOUTS,
        V4_PRO_FUSED_REDUNDANT,
        fused_base_layout,
        v41_flash_base_layout,
    )
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import (
        _use_direct_fixed_slot,
    )

    if net == "v41":
        (layout, base), served = _V41_FLASH[world], set(range(0, 65, world))
        # V4-Pro EP8 epr52 (its own EPLB profile, 416 experts like V4.1-Flash R=32) is not in the family.
        assert v41_flash_base_layout(8, 52, 7168, 3072) is None
    else:
        layout, base = V4_PRO, _ROUTED_LAYOUTS["v4_pro_ep8"]
        served = set(V4_PRO_FUSED_REDUNDANT)
    layout_dims = (layout["model_dim"], layout["inter_dim"])
    for redundant in range(-8, 80):
        for quant in FUSED_QUANTS:
            kwargs = {**layout, "experts": 384 + redundant, "quant": quant}
            supported = fused_layout_supported(**kwargs)
            assert supported == ((384 + redundant) % world == 0), (redundant, quant)
            tuned = (world, *layout_dims, 384 + redundant, 6) in TUNED_LAYOUTS
            assert tuned == (redundant in served), (redundant, quant)
    for redundant in served - {0}:
        epr = (384 + redundant) // world
        shape = dict(base, experts_per_rank=epr)
        if net == "v41":
            assert _use_direct_fixed_slot(world, epr, 512, world * 512, 64)
        else:
            assert fused_base_layout(8, epr, 7168, 3072) == (8, 48, 7168, 3072)
        for mtpr in (128, 256, 512, *LARGE_M_MTPRS):
            for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
                for quant in FUSED_QUANTS:
                    config = select_fused_config(bucket, mtpr, quant=quant, **shape)
                    assert config == select_fused_config(
                        bucket, mtpr, quant=quant, **base
                    ), (redundant, mtpr, bucket, quant)
                    # The large-input plan's waves each take at most 64 of the (now more) local experts.
                    if config.gemm1_knobs.bucket_pairs:
                        assert -(-epr // (config.gemm1.num_waves - 1)) <= 64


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


def test_small_route_max_tokens():
    """EP8 V4.1-Flash at capacity 1024: the large-input kernel from 384 rows with A8W4, from 256 with A4W4. EP8
    Kimi-K3: from 385 rows at every capacity that has it."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        K3_EP8_LAYOUT,
        SMALL_M_ROUTE_MAX_TOKENS,
        V41_FLASH_EP8_LAYOUT,
    )

    assert SMALL_M_ROUTE_MAX_TOKENS == {
        (V41_FLASH_EP8_LAYOUT, 1024, "a4w4"): 408,
        (V41_FLASH_EP8_LAYOUT, 1024, "a4w4", 6): 255,
        (V41_FLASH_EP8_LAYOUT, 1024, "a8w4"): 383,
        **{
            (K3_EP8_LAYOUT, mtpr, quant): 384
            for mtpr in LARGE_M_MTPRS
            for quant in ("a4w4", "a8w4")
        },
    }
    assert V41_FLASH_EP8_LAYOUT == (8, 48, 5120, 2304)

    def plan(mtpr, epr, quant, topk=6):
        return _plan(mtpr, dict(V41_FLASH_EP8, experts=8 * epr, quant=quant, topk=topk))

    for epr in (48, 49, 50, 52, 56):
        for quant, last_small, capacity in (("a8w4", 383, 512), ("a4w4", 255, 256)):
            flash = plan(1024, epr, quant)
            assert flash.route_for(last_small) == (ROUTE_SMALL_M, capacity)
            if quant == "a8w4":
                assert flash.route_for(256) == (ROUTE_SMALL_M, 256)
            for rows in (last_small + 1, 408, 512, 630, 648, 720):
                assert flash.route_for(rows) == (ROUTE_LARGE_M, 1024)
            assert plan(4096, epr, quant).route_for(512) == (ROUTE_SMALL_M, 512)
            assert replace(flash, large_m_mtpr=0).route_for(512) == (ROUTE_SMALL_M, 512)
        # Same dimensions but no tuned decode kernel: keep the previous cutoff.
        for topk in (4, 8):
            other = plan(1024, epr, "a4w4", topk)
            assert other.route_for(408) == (ROUTE_SMALL_M, 512)
            assert other.route_for(409) == (ROUTE_LARGE_M, 1024)
    assert _plan(1024).route_for(512) == (ROUTE_SMALL_M, 512)
    for quant in ("a4w4", "a8w4"):
        for mtpr in LARGE_M_MTPRS:
            k3 = _plan(mtpr, dict(KIMI_K3, quant=quant))
            assert k3.route_for(384) == (ROUTE_SMALL_M, 512)
            assert k3.route_for(385) == (ROUTE_LARGE_M, mtpr)
        assert _plan(512, dict(KIMI_K3, quant=quant)).route_for(512) == (
            ROUTE_SMALL_M,
            512,
        )


@pytest.mark.parametrize("epr,last", [(48, 304), (49, 384)])
def test_v41_ep8_a4w4_small_512_window(epr, last):
    """The 512-row runtime wins again just above 256, but only when built."""
    layout = dict(V41_FLASH_EP8, experts=8 * epr, quant="a4w4")
    plan = _plan(1024, layout)
    assert plan.route_for(255) == (ROUTE_SMALL_M, 256)
    assert plan.route_for(256) == (ROUTE_LARGE_M, 1024)
    for rows in range(257, 409):
        expected = (ROUTE_SMALL_M, 512) if rows <= last else (ROUTE_LARGE_M, 1024)
        assert plan.route_for(rows) == expected, rows
    assert plan.route_for(409) == (ROUTE_LARGE_M, 1024)
    for capacities in ((), (256,)):
        limited = _plan(1024, layout, small=capacities)
        for rows in (256, 257, 264, last):
            assert limited.route_for(rows) == (ROUTE_LARGE_M, 1024)
    assert _plan(1024, layout, small=(512,)).route_for(257) == (ROUTE_SMALL_M, 512)
    assert _plan(2048, layout).route_for(408) == (ROUTE_SMALL_M, 512)
    assert _plan(1024, dict(layout, topk=4)).route_for(408) == (ROUTE_SMALL_M, 512)
    assert _plan(1024, dict(layout, quant="a8w4")).route_for(384) == (
        ROUTE_LARGE_M,
        1024,
    )
    assert _plan(1024, dict(layout, experts=400)).route_for(264) == (
        ROUTE_LARGE_M,
        1024,
    )
    partition = instance_bundle_plan(1024, num_cu=192, **layout)
    assert partition.route_for(264) == (ROUTE_LARGE_M, 1024)


# Gemm1Knobs of the decode schedule at their defaults.
_NO_DECODE = {"decode": False, "decode_shared": (), "skew_den": 0}


@pytest.mark.parametrize("epr", (48, 50))
@pytest.mark.parametrize("quant", FUSED_QUANTS)
def test_v41_ep8_decode_schedule(epr, quant):
    """Only capacity 1024 uses the decode schedule. Sort and GEMM2 block sizes stay unchanged."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import large_m_kernel_specs

    shape = {**V41_FLASH_EP8_SHAPE, "experts_per_rank": epr}
    for capacity in (1024, 2048):
        config = select_fused_config(720, capacity, quant=quant, **shape)
        spec = dict(
            large_m_kernel_specs(
                config,
                model_dim=5120,
                inter_dim=2304,
                topk=6,
                npes=8,
                mtpr=capacity,
                experts_per_rank=epr,
                num_valid_max=8 * capacity * 6 + epr * 128,
            )[0]
        )
        decode = capacity == 1024
        assert ("decode" in spec) == decode
        assert bool(config.gemm1_knobs.decode_shared) == decode
        assert config.gemm1_knobs.skew_den == (16 if decode else 0)
        assert (spec["SBM"], spec["BM"]) == (128, 64)


def test_route_exclusions():
    plan = _plan(8192)
    assert plan.route_for(100) == (ROUTE_SMALL_M, 256)
    # A call the small-input route cannot take goes to the large-input route, whatever its rows.
    assert _plan(8192, small=(256,)).route_for(300) == (ROUTE_LARGE_M, 8192)
    assert _plan(8192, small=()).route_for(1) == (ROUTE_LARGE_M, 8192)
    assert plan.route_for(4096) == (ROUTE_LARGE_M, 8192)
    assert plan.route_for(plan.mtpr) == (ROUTE_LARGE_M, 8192)
    # Small-input capacities that end below the capacity: the large-input kernel takes the rest at its first
    # capacity.
    short = _plan(512, small=(256,))
    assert short.large_m_mtpr == LARGE_M_MTPRS[0]
    assert short.route_for(256) == (ROUTE_SMALL_M, 256)
    assert short.route_for(300) == (ROUTE_LARGE_M, LARGE_M_MTPRS[0])


def _no_fresh(config):
    """The config without the knobs set per measured bucket (unit_fresh; epi_lean bit 4 and epi_vec)."""
    return replace(
        config,
        gemm1_knobs=replace(
            config.gemm1_knobs,
            unit_fresh=False,
            epi_lean=config.gemm1_knobs.epi_lean & ~16,
        ),
        gemm2_knobs=replace(config.gemm2_knobs, unit_fresh=False, epi_vec=False),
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
            assert config.gemm1_knobs.unit_fresh == fresh, (mtpr, bucket)
            assert config.gemm2_knobs.unit_fresh == fresh, (mtpr, bucket)
            tight = bucket <= 1024 and layout == "v41_flash_ep8"
            assert config.gemm2_knobs.epi_vec == tight, (mtpr, bucket)
            assert bool(config.gemm1_knobs.epi_lean & 16) == tight, (mtpr, bucket)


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
    the symmetric heap. EP8 Kimi-K3 (both quants) takes _tune_ep8_h7168_large with xcd_n2 (A4W4 also khalf_pipe)
    and its own knobs a bucket (the digests pin them).
    """
    shape = _ROUTED_LAYOUTS[layout]
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant=quant, **shape)
            if mtpr == LARGE_M_MTPRS[-1]:
                assert config.gemm1_knobs.dedup_rows, bucket
            tuned = min(bucket, 16384)
            reference = select_fused_config(tuned, 16384, quant=quant, **shape)
            decode = layout == "v41_flash_ep8" and bucket <= 1024
            free = mtpr == 1024
            if decode and quant == "a8w4":
                # Decode buckets take the A4W4 tune, with epi_lean bit 3 and ordered senders.
                a4w4 = select_fused_config(bucket, mtpr, quant="a4w4", **shape)
                senders = max(48, mtpr // 64) if mtpr <= 4096 else 0
                assert config.gemm1_knobs.epi_lean == a4w4.gemm1_knobs.epi_lean | 8
                assert config == replace(
                    a4w4,
                    gemm1_knobs=replace(
                        a4w4.gemm1_knobs,
                        epi_lean=config.gemm1_knobs.epi_lean,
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
                    gemm2_knobs=replace(
                        a4w4.gemm2_knobs,
                        early_p=5,
                        early_p_base=reference.gemm2_knobs.early_p_base,
                        m_group_base=0,
                    ),
                ), (mtpr, bucket)
                continue
            if decode and quant == "a4w4" and not free:
                # Other capacities: the 1024 tune, with the launch protocol and senders of this capacity.
                small = select_fused_config(bucket, 1024, quant=quant, **shape)
                senders = max(40, mtpr // 64) if mtpr <= 4096 else 0
                assert config == replace(
                    small,
                    gemm1_knobs=replace(
                        small.gemm1_knobs,
                        **_NO_DECODE,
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
                    gemm2_knobs=replace(
                        small.gemm2_knobs,
                        comb_tok_wait=False,
                        comb_split=2,
                        early_p=5,
                        early_p_base=reference.gemm2_knobs.early_p_base,
                        m_group_base=0,
                    ),
                ), (mtpr, bucket)
                continue
            if mtpr == 1024 and layout == "v41_flash_ep8" and quant == "a4w4":
                reference = replace(
                    reference,
                    gemm1_knobs=replace(
                        reference.gemm1_knobs,
                        exact_chunks=False,
                        shared_fused=(),
                        presend_order=(),
                        unit_fresh=False,
                        claim_under=0,
                    ),
                    gemm2_knobs=replace(
                        reference.gemm2_knobs,
                        comb_split=1,
                        unit128=0,
                        unit128_a_look=0,
                        unit128_gate=False,
                        unit_fresh=False,
                        early_p=7,
                    ),
                )
                # The smallest capacity alone starts its combine per token (its own payload is MiBs there), with
                # two waves a token, and launches without the handshake and the count round; a rank on the skewed
                # schedule runs its full m-tiles as 128-row GEMM2 units and leaves GEMM1 earlier, and its rows leave
                # in the destinations' expert order from the last 40 consumers; with the 128-row unit in the kernel
                # the GEMM1 tiles and GEMM2 units compute their lane address vectors per unit.
                assert config.gemm1_knobs.presend_order == (40, 2, 8)
                # ... and its early GEMM2 workgroups leave GEMM1 after 4/16 of it, 5/16 on the base schedule, whose
                # GEMM2 claims walk groups of 2 m-blocks.
                k2 = config.gemm2_knobs
                assert (k2.early_p, k2.early_p_base, k2.m_group_base) == (4, 5, 2)
                assert config.gemm2_knobs.comb_tok_wait
                assert not reference.gemm2_knobs.comb_tok_wait
                assert config.gemm1_knobs.free_launch
                assert not reference.gemm1_knobs.free_launch
                assert (
                    config.gemm1_knobs.fast_gate and not reference.gemm1_knobs.fast_gate
                )
                config = replace(
                    config,
                    gemm1_knobs=replace(
                        config.gemm1_knobs,
                        **_NO_DECODE,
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
                    gemm2_knobs=replace(
                        config.gemm2_knobs,
                        comb_tok_wait=False,
                        comb_split=1,
                        unit128=0,
                        unit128_a_look=0,
                        unit128_gate=False,
                        unit_fresh=False,
                        early_p=reference.gemm2_knobs.early_p,
                        early_p_base=reference.gemm2_knobs.early_p_base,
                        m_group_base=0,
                    ),
                )
            if layout == "v41_flash_ep2" and bucket == LARGE_M_MTPRS[-1]:
                # EP2's 32768-token bucket has its own in-kernel shared expert plan (A4W4: the dense launches).
                plan = config.gemm1_knobs.shared_fused
                assert plan != reference.gemm1_knobs.shared_fused
                assert bool(plan) == (quant == "a8w4")
                config = replace(
                    config,
                    gemm1_knobs=replace(
                        config.gemm1_knobs,
                        shared_fused=reference.gemm1_knobs.shared_fused,
                        shared_kernel_16ths=reference.gemm1_knobs.shared_kernel_16ths,
                    ),
                )
            if layout == "kimi_k3_ep8":
                k1, k2 = config.gemm1_knobs, config.gemm2_knobs
                assert k1.dedup_rows and k1.xcd_n and k1.xcd_n2
                assert k1.khalf_pipe == (quant == "a4w4")
                assert k2.skip_pad and k2.unit128 == 1, (mtpr, bucket)
                # Buckets of an instance may not mix the handshake with the free launch.
                assert k1.free_launch and k1.early_counts, (mtpr, bucket)
            # unit_fresh is per bucket (test_unit_fresh_buckets): the 32768 bucket does not take the 16384 one's.
            assert _no_fresh(config) == _no_fresh(reference), (mtpr, bucket)
    with pytest.raises(ValueError):
        select_fused_config(
            2 * LARGE_M_MTPRS[-1], 2 * LARGE_M_MTPRS[-1], quant=quant, **shape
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
        if config.gemm1_knobs.dedup_rows:
            assert payload_rows == world_size * mtpr + 1, (layout, mtpr)
            assert world_size * mtpr * row_bytes < 1 << 31, (layout, mtpr)
        else:
            assert payload_rows == num_valid_max, (layout, mtpr)
        g2_spec, _ = large_m_kernel_specs(
            config,
            model_dim=model_dim,
            inter_dim=inter_dim,
            topk=topk,
            npes=world_size,
            mtpr=mtpr,
            experts_per_rank=epr,
            num_valid_max=num_valid_max,
        )
        spec = dict(g2_spec)
        assert spec["comb_inp_nbytes"] < 1 << 31, (layout, mtpr)
        if layout == "k3" and mtpr == LARGE_M_MTPRS[-1]:
            # The closest to the ABI of any layout (derive_gemm2_unit_constants).
            assert spec["comb_inp_nbytes"] == 1_946_157_056
        assert world_size * mtpr <= 1 << 24, (layout, mtpr)
        k1, k2 = config.gemm1_knobs, config.gemm2_knobs
        if k1.tag_counts:
            assert mtpr < 1 << 16
        scale_cols = (inter_dim // 32 + 7) // 8 * 8
        assert num_valid_max * scale_cols + 8192 < 1 << 31, (layout, mtpr)
        assert config.gemm1.use_tile_resource or num_valid_max * inter_dim < 1 << 31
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
            scale_bytes = (config.gemm1.sort_block_m + short_rows) * (model_dim // 32)
            u128 = spec.get("g2_u128")
            class_n = spec["max_g2_m_blocks"]
            if u128 and not (int(u128[0]) == 2 and bool(u128[3])):
                class_n = -(-class_n // 2)
            assert 32 + class_n <= scale_bytes, (layout, mtpr)


def test_large_m_capacity_validated():
    """The large-input kernel runs at a LARGE_M_MTPRS capacity: the instance's, else its first one."""
    for mtpr in MTPRS:
        large = mtpr if mtpr in LARGE_M_MTPRS else LARGE_M_MTPRS[0]
        assert _plan(mtpr, small=()).large_m_mtpr == large, mtpr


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
_FUSED_DIGEST = "4f1c26b105fad750ac1d5148eda3e4532b1748a3a0419aa8414173ae6e3b33b5"


def test_fused_configs_unchanged():
    table = {}
    for mtpr, tokens in _FUSED_CASES:
        config = select_fused_config(tokens, mtpr)
        table[(mtpr, tokens)] = (
            astuple(config.gemm1),
            astuple(config.gemm2),
            config.p2p_quant,
        )
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert digest == _FUSED_DIGEST, table


def test_max_tokens_is_the_route_switch():
    """forward() requires max_tokens, the call's rows on its largest EP rank; it picks the fused route of route_for
    and must cover this rank's rows within the capacity."""
    import inspect

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    param = inspect.signature(MegaMoEV2.forward).parameters["max_tokens"]
    assert param.kind is param.KEYWORD_ONLY and param.default is param.empty
    moe = object.__new__(MegaMoEV2)  # _route needs only the plan and the capacity
    moe.mtpr, moe._bundle_plan = 8192, _plan(8192)
    assert moe._route(7, 300) == (ROUTE_SMALL_M, 512)
    assert moe._route(0, 0) == (ROUTE_SMALL_M, 256)
    assert moe._route(4096, 4096) == (ROUTE_LARGE_M, 8192)
    for rows, max_tokens in ((8, 7), (1, 8193)):
        with pytest.raises(ValueError, match="max_tokens"):
            moe._route(rows, max_tokens)


def test_ep8_h7168_fused_configs(monkeypatch):
    """EP8 V4-Pro A8W4 and Kimi-K2.6 small-input kernels take the EP8 V4.1-Flash tune's
    knobs without its per-bucket table and its A8W4 decode knobs (_tune_v41_flash_ep8_a8w4_small, the 256 bucket
    of the 512-token runtime), with their own tables; at every capacity their large-input kernels take one
    hidden-7168 tune (V4-Pro's with _with_v4_pro_a8w4_gemm_pipe), with dedup rows.
    """
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg

    # Without K2.6's own table (test_ep8_h7168_small_m_bucket_knobs covers it); the finally below clears the cache.
    monkeypatch.setattr(cfg, "_K26_EP8_SMALL_KNOBS", {})
    cfg._fused_config.cache_clear()
    k26_cases = {
        (mtpr, tokens): select_fused_config(tokens, mtpr, **KIMI_K26_SHAPE)
        for mtpr, tokens in _FUSED_CASES
    }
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
        _check_ep8_h7168_fused_configs(k26_cases)
    finally:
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
                assert getattr(config.gemm1_knobs, field) == getattr(
                    plain.gemm1_knobs, field
                ), (mtpr, b, field)
    finally:
        setattr(cfg, name, table)
        cfg._fused_config.cache_clear()


def _check_ep8_h7168_fused_configs(k26_cases):
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg

    for mtpr, tokens in _FUSED_CASES:
        config = select_fused_config(tokens, mtpr)
        knobs = (config.gemm1_knobs, config.gemm2_knobs)
        k26 = k26_cases[(mtpr, tokens)]
        assert k26 == select_fused_config(tokens, mtpr, **KIMI_K26_SHAPE)
        if mtpr in LARGE_M_MTPRS:
            v4 = cfg._with_v4_pro_a8w4_gemm_pipe(k26)
            assert knobs == (v4.gemm1_knobs, v4.gemm2_knobs), (mtpr, tokens)
            assert config.gemm1_knobs.dedup_rows, (mtpr, tokens)
        else:
            flash = select_fused_config(tokens, mtpr, **V41_FLASH_EP8_SHAPE)
            assert (k26.gemm1_knobs, k26.gemm2_knobs) == (
                flash.gemm1_knobs,
                flash.gemm2_knobs,
            ), (mtpr, tokens)
            bucket = nearest_token_bucket(max(tokens, 1), FUSED_TOKEN_BUCKETS)
            table = cfg._V4_PRO_EP8_SMALL_KNOBS.get(bucket, {})
            assert knobs == (
                replace(flash.gemm1_knobs, **table.get("gemm1_knobs", {})),
                replace(flash.gemm2_knobs, **table.get("gemm2_knobs", {})),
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
    32768 included: with unit128 GEMM2 skip_pad keeps one class byte an m-tile, which fits at top-8.
    """
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant="a8w4", **KIMI_K26_SHAPE)
            tuned = select_fused_config(
                min(bucket, 16384), 16384, quant="a8w4", **KIMI_K26_SHAPE
            )
            if mtpr == LARGE_M_MTPRS[-1]:
                assert config.gemm1_knobs.dedup_rows, bucket
            k2 = config.gemm2_knobs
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
        dict(KIMI_K26_SHAPE, inter_dim=3072, topk=6),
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
    """Fused with both quants; every config is the borrowed tune's. Each on 2 ranks or with another top-k is
    untuned: fused on the default configs."""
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
    assert fused_base_layout(*shape.values()) == tuple(base.values())[:4]
    for mtpr in (256, 512, *LARGE_M_MTPRS):
        large = mtpr in LARGE_M_MTPRS
        assert large_m_layout_mtpr(mtpr, **shape) == large
        buckets = (
            large_m_buckets(mtpr)
            if large
            else [b for b in FUSED_TOKEN_BUCKETS if b <= mtpr]
        )
        for bucket in buckets:
            for quant in FUSED_QUANTS:
                expected = select_fused_config(bucket, mtpr, quant=quant, **base)
                if not large:
                    # The small-input m-tile follows the EP group's rows (_small_m_block_m).
                    block_m = cfg._small_m_block_m(bucket, shape["world_size"])
                    expected = replace(
                        expected,
                        gemm1=replace(expected.gemm1, sort_block_m=block_m),
                        gemm2=replace(expected.gemm2, block_m=block_m),
                    )
                assert (
                    select_fused_config(
                        bucket, mtpr, quant=quant, topk=net["topk"], **shape
                    )
                    == expected
                ), (mtpr, bucket, quant)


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
    "decode",
    "decode_shared",
    "decode_short",
    "source_plan",
    "exact_chunks",
    "wave_tasks",
    "tail_cached_w",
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
    "plan_tokens",
    "m_group_base",
    "unit128_trim",
)


def _knob_table(config):
    return (
        astuple(config.gemm1),
        astuple(config.gemm2),
        config.p2p_quant,
        tuple(
            (f.name, getattr(config.gemm1_knobs, f.name))
            for f in fields(Gemm1Knobs)
            if f.name not in _LATE_KNOBS
            or getattr(config.gemm1_knobs, f.name) != f.default
        ),
        tuple(
            (f.name, getattr(config.gemm2_knobs, f.name))
            for f in fields(Gemm2Knobs)
            if f.name not in _LATE_KNOBS
            or getattr(config.gemm2_knobs, f.name) != f.default
        ),
    )


# The EP4 V4.1-Flash fused configs, as ported from 28ee7fcd (its _tune_v41_flash_ep4 on the post-processed
# small-input configs and on the large-input config at MTPR 8192), with the per-bucket table
# (_V41_FLASH_EP4_SMALL_KNOBS) at 32, 64 and 128 tokens. On a mismatch the assertion shows the current table.
_EP4_FUSED_DIGEST = "6b1c680090870acfadcb76643b18054299ca2bf12153ef8a52c2f441fb06fb47"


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
        ).gemm1_knobs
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
    ).gemm1_knobs.tok_done
    assert not select_fused_config(
        16, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE
    ).gemm1_knobs.tok_done
    # A tok_done reducer waits for valid routes x its own GEMM2 n-blocks, which every tok_done sender counts.
    tok_done_block_n = {
        config.gemm2.block_n
        for config in (
            select_fused_config(b, mtpr, quant=quant, **V41_FLASH_EP4_SHAPE)
            for b in FUSED_TOKEN_BUCKETS
            if b <= mtpr
        )
        if config.gemm1_knobs.tok_done
    }
    assert tok_done_block_n == {256}


# The EP8 V4.1-Flash fused configs (_tune_v41_flash_ep8_small / _large). On a mismatch the assertion shows the
# current table. Pinned with the ring GEMM cores at every small-input bucket and the per-bucket table
# (_V41_FLASH_EP8_SMALL_KNOBS) from 8 to 256 tokens.
_V41EP8_FUSED_DIGEST = (
    "14b81126f99a7eca934f08ebfb9f7550a654cb2b4823c79c41c0207e9ffe32f8"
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
_M31_FUSED_DIGEST = "9bd031e51de8331bf9a0ea94ebc0f3ff425856c7c0f490b5e84a3a9edda3ee3a"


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
                        select_fused_config(bucket, mtpr, topk=4, quant=quant, **shape)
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
        rows,
        cap,
        world_size=8,
        experts_per_rank=16,
        model_dim=6144,
        inter_dim=3072,
        topk=4,
    )
    for packed in (False, True):
        cfg = m31_a4_config(base, rows, prepacked=packed)
        k = cfg.gemm1_knobs
        assert (k.m31_rows, k.m31_prepacked) == (rows, packed)
        assert k.arrive and k.bf16_rows_always and k.tok_counters and k.w_reuse
        assert not (k.tok_done or k.bf16_head_tokens or cfg.gemm2_knobs.wide_fp8)
        if rows < 192:
            assert (cfg.gemm1.sort_block_m, cfg.gemm2.block_n) == (64, 256)
        else:
            assert (cfg.gemm1.sort_block_m, cfg.gemm2.block_n) == (128, 128)
            assert k.sh_g1_map == 2 and k.sh_g2_pre and not cfg.gemm2_knobs.early_k
            assert k.shared_dispatch_cu == (96 if rows == 512 else 128)
    assert not base.gemm1_knobs.m31_rows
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


def test_m31_prepacked_input_contract():
    from types import SimpleNamespace

    import torch

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime

    rt = SimpleNamespace(_m31_full_a4w4=True, dev=torch.device("cpu"))
    cfg = SimpleNamespace(gemm1_knobs=SimpleNamespace(m31_prepacked=True))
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
    cfg.gemm1_knobs.m31_prepacked = False
    assert ptr(None) is None


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("mtpr", (256, 512))
def test_v41ep8_small_m_buckets_share_one_protocol(mtpr, quant):
    """As at EP4: the knobs that change what ranks and launches exchange are the same in every bucket."""
    protocols = set()
    for bucket in (b for b in FUSED_TOKEN_BUCKETS if b <= mtpr):
        config = select_fused_config(bucket, mtpr, quant=quant, **V41_FLASH_EP8_SHAPE)
        k = config.gemm1_knobs
        protocols.add(
            (
                bool(k.direct_done),
                k.tok_counters,
                k.bf16_head_tokens,
                k.local_counts,
            )
        )
        assert not k.tok_done or (k.tok_counters and config.gemm2.block_n == 256)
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
        k1, k2 = a4.gemm1_knobs, a4.gemm2_knobs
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
        k1, k2 = a8.gemm1_knobs, a8.gemm2_knobs
        on = bucket == 512 or (bucket, mtpr) == (256, 512)
        if (bucket, mtpr) == (256, 512):
            # ... with the bucket's own unit order (its per-bucket table entry) for the ranks without a hot expert.
            top = select_fused_config(512, mtpr, quant="a8w4", **V41_FLASH_EP8_SHAPE)
            assert (k1.en_order, top.gemm1_knobs.en_order) == (7, 0)
            assert a8 == replace(
                top,
                gemm1_knobs=replace(
                    top.gemm1_knobs,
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
            gemm1, gemm2 = config.gemm1, config.gemm2
            block_m = 32 if bucket * world_size <= 128 else 64
            assert gemm1.sort_block_m == gemm2.block_m == block_m, (mtpr, bucket)
            assert gemm1.tile_n == 64 * gemm1.num_waves and gemm2.block_n == 256, (
                mtpr,
                bucket,
            )
            grid_mult = min(gemm1.grid_mult, 2)
            assert grid_mult == 1 or gemm1.waves_per_eu_hint >= 2, (mtpr, bucket)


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
        ).gemm1.num_dispatch_cu
        table = _V41_FLASH_EP4_SMALL_KNOBS.get(tokens, {}).get("gemm1", {})
        assert ep4 == table.get("num_dispatch_cu", min(224, 2 * ep8)), tokens
    # 96 from the 4096 bucket (recorded prefill routing).
    for tokens, cus in ((2048, 192), (4096, 96), (8192, 96), (16384, 96)):
        assert (
            select_fused_config(
                tokens, 16384, **V41_FLASH_EP4_SHAPE
            ).gemm1.num_dispatch_cu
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
        k = config.gemm1_knobs
        protocols.add(
            (
                bool(k.direct_done),
                k.tok_counters,
                k.bf16_head_tokens,
            )
        )
        assert not k.tok_done or k.tok_counters
        # Producers are split evenly over the 2 destinations and leave consumers.
        assert 0 < config.gemm1.num_dispatch_cu < 256, bucket
        assert config.gemm1.num_dispatch_cu % 2 == 0, bucket
        if k.tok_done:
            tok_done_block_n.add(config.gemm2.block_n)
    assert protocols == {(True, True, 4)}
    assert len(tok_done_block_n) == 1


def test_ep2_large_m_config():
    """EP2 V4.1-Flash large-input kernel: producers below the CU count and split over the 2 destinations, and a
    batched dispatch, whose token-scale reads are bounded by the scale buffer (they fault otherwise).
    """
    for mtpr in LARGE_M_MTPRS:
        config = select_fused_config(mtpr, mtpr, **V41_FLASH_EP2_SHAPE)
        assert 0 < config.gemm1.num_dispatch_cu < 256
        assert config.gemm1.num_dispatch_cu % 2 == 0
        assert config.gemm1_knobs.batch_rows
    # EP4 and EP8 V4.1-Flash (whose tune builds on EP4's) and the EP8 hidden-7168 tune batch their rows too, so their
    # reads are bounded as well (batched reads always are).
    for shape in (V41_FLASH_EP4_SHAPE, V41_FLASH_EP8_SHAPE, KIMI_K26_SHAPE):
        for mtpr in LARGE_M_MTPRS:
            knobs = select_fused_config(mtpr, mtpr, **shape).gemm1_knobs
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


# The EP2 V4.1-Flash fused configs (_tune_v41_flash_ep2_small / _large). On a mismatch the assertion shows the
# current table.
_EP2_FUSED_DIGEST = "423238167b9dc4aa00ac384acc75df354747c583be36f60669f2d2e131f55bbe"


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
    # EP8 Kimi-K3: 896 experts (112 a rank), top-16, 3584x3072 (_ROUTED_INSTANCE_KW: SiTUv2).
    "kimi_k3_ep8": {
        "world_size": 8,
        "experts_per_rank": 112,
        "model_dim": 3584,
        "inter_dim": 3072,
        "topk": 16,
    },
}
# The MegaMoEV2 arguments besides the shape a routed layout's instance takes: top-6 with SwiGLU clamped at 10 unless
# listed; EP8 DeepSeek-R1 / V3 runs top-8 without a clamp, EP8 Kimi-K3 top-16 with SiTUv2 (the K3 checkpoint's
# constants) without a clamp.
_ROUTED_INSTANCE_KW = {
    "r1_v3_ep8": {
        "topk": R1_V3_SHAPE["topk"],
        "swiglu_limit": KIMI_K26["swiglu_limit"],
    },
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


def _offline_moe(world, epr, model_dim, inter_dim, num_cu=256, **kw):
    """A MegaMoEV2 instance built offline, as the AOT replay builds it, on a part of ``num_cu`` CUs."""
    import torch

    from aiter.aot.flydsl import mega_moe as aot
    from aiter.aot.flydsl.dry_run import dry_run

    job = {
        "experts_per_rank": epr,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "w1_gate_up": kw.get("w1_gate_up", "interleaved"),
    }
    device = torch.device("cuda", 0)
    with dry_run(aot.ARCH, num_cu, name=aot.DEVICE_NAME), aot._fake_shmem(device):
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

        return MegaMoEV2(
            rank=0,
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=world * epr,
            **kw,
            **aot._weights(job, device),
        )


@pytest.mark.parametrize("mtpr", (128, 1024, 4096, 8192, 16384, 32768))
@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", sorted(_ROUTED_LAYOUTS))
def test_routed_instance_routes(layout, quant, mtpr):
    """An instance (built offline, as the AOT replay does) serves up to 512 rows a rank through the small-input
    route and, at a large-input capacity, every other call through the large-input route, for both quants. The
    A4W4 fused routes send FP4 payload rows and write an FP8 GEMM1 output, which the shared GEMM1-output arena
    holds. A SiTUv2 layout (EP8 Kimi-K3) passes its act and constants to both fused runtimes.
    """
    import torch

    from aiter.ops.flydsl.kernels.mega_moe.dispatch import gemm1_output_nbytes
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import LargeMRuntime
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime

    shape = _ROUTED_LAYOUTS[layout]
    world, epr = shape["world_size"], shape["experts_per_rank"]
    model_dim, inter_dim = shape["model_dim"], shape["inter_dim"]
    inst = _routed_instance_kw(layout)
    topk = inst["topk"]
    moe = _offline_moe(
        world, epr, model_dim, inter_dim, quant=quant, max_tok_per_rank=mtpr, **inst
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
        assert runtime._g1_op.row_bytes == row_bytes
        assert runtime._g1_rx.shape[1] == row_bytes
        # The large-input route quantizes into its own buffers, as bytes for FP4.
        assert runtime._quant_x.shape == (mtpr, row_bytes)
        assert runtime._quant_x.dtype == (
            torch.uint8 if quant == "a4w4" else torch.float8_e4m3fn
        )
        assert (
            gemm1_output_nbytes(runtime._g1_nvm, inter_dim)[0]
            <= moe._g1_output_arena[0].numel()
        )
    for runtime in moe._small_m_runtimes:
        assert runtime._g1_op.row_bytes == row_bytes
        assert runtime._g1_rx.shape[1] == row_bytes
        assert (
            gemm1_output_nbytes(runtime._g1_nvm, inter_dim)[0]
            <= moe._g1_output_arena[0].numel()
        )
    # The shared payload arena holds exactly the largest of the routes that share it (none: no arena).
    fused = {
        "world_size": world,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "experts": world * epr,
        "topk": topk,
    }
    shared = [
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
        if max_tokens <= small[-1] and (
            max_tokens <= plan.small_m_max_tokens or max_tokens in plan.small_m_window
        ):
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
                topk=topk,
                quant=quant,
            )
            assert moe.m_tile(max_tokens, rows) == config.gemm1.sort_block_m, (
                max_tokens,
                rows,
            )


def test_every_call_takes_a_built_route():
    """Every production profile (aiter.aot.flydsl.mega_moe), borrowed-tune, routed and untuned layout, routed as ATOM
    builds it at every power-of-two capacity up to 32768: each call takes a route the instance built -- the small-input
    route within its configured intervals and capacities, the large-input route for the rest -- launching a config its
    kernel has. Without the small-input route (small_m_mtprs=()) the large-input route takes every call (at its first
    capacity on an instance of a smaller one). Route and token bucket change only at the probed edges.
    """
    from aiter.aot.flydsl import mega_moe as aot

    keys = ("world_size", "model_dim", "inter_dim", "topk", "quant", "swiglu_limit")
    profiles = {
        (
            *(job[k] for k in keys),
            job["act"],
            job["world_size"] * job["experts_per_rank"],
        )
        for job in aot.production_jobs()
    }
    nets = [
        dict(zip((*keys, "act", "experts"), p), arch=aot.ARCH) for p in sorted(profiles)
    ]
    untuned = []
    for quant in ("a8w4", "a4w4"):
        nets += [{**net, "quant": quant} for net, _ in _BORROWED_TUNES.values()]
        for layout, shape in _ROUTED_LAYOUTS.items():
            inst = _routed_instance_kw(layout)
            world, epr = shape["world_size"], shape["experts_per_rank"]
            dims = {"model_dim": shape["model_dim"], "inter_dim": shape["inter_dim"]}
            nets.append(
                {
                    **V4_PRO,
                    **dims,
                    "quant": quant,
                    "world_size": world,
                    "experts": world * epr,
                    "topk": inst["topk"],
                    "swiglu_limit": inst["swiglu_limit"],
                    "act": inst.get("act", "silu"),
                }
            )
        untuned += [_untuned(*layout, quant) for layout in _UNTUNED_LAYOUTS]
    buckets = FUSED_TOKEN_BUCKETS
    edges = {
        *buckets,
        *((a + b) // 2 for a, b in pairwise(buckets)),
        LARGE_M_MIN_TOKENS,
    }
    for net in nets + untuned:
        shape = {
            k: net[k] for k in ("world_size", "model_dim", "inter_dim", "topk", "quant")
        }
        shape["experts_per_rank"] = net["experts"] // net["world_size"]
        for mtpr in _ALL_MTPRS:
            try:
                plan = instance_bundle_plan(mtpr, num_cu=256, **net)
            except ValueError:
                # The untuned refusals: test_untuned_layouts_take_the_fused_routes.
                if net in untuned:
                    continue
                raise
            small = plan.small_m_mtprs
            route_edges = (
                plan.small_m_max_tokens,
                plan.small_m_window.start,
                plan.small_m_window.stop,
            )
            probes = {
                e + d for e in (*edges, *small, *route_edges, mtpr) for d in (-1, 0, 1)
            }
            probes = sorted(p for p in probes if 0 <= p <= mtpr)
            launched = set()
            for t in probes:
                route = plan.route_for(t)
                if (
                    small
                    and t <= small[-1]
                    and (
                        t <= plan.small_m_max_tokens
                        or t in plan.small_m_window
                        or not plan.large_m
                    )
                ):
                    capacity = min(m for m in small if m >= t)
                    assert route == (ROUTE_SMALL_M, capacity), (net, mtpr, t)
                    launched.add((capacity, nearest_token_bucket(max(t, 1))))
                else:
                    assert plan.large_m, (net, mtpr, t)
                    assert route == (ROUTE_LARGE_M, plan.large_m_mtpr), (net, mtpr, t)
                    bucket = nearest_token_bucket(max(t, LARGE_M_MIN_TOKENS))
                    assert bucket in large_m_buckets(plan.large_m_mtpr), (net, mtpr, t)
                    launched.add((plan.large_m_mtpr, bucket))
            for capacity, bucket in launched:
                select_fused_config(bucket, capacity, **shape)
            for t in (-1, mtpr + 1):
                with pytest.raises(ValueError):
                    plan.route_for(t)
            no_small = instance_bundle_plan(mtpr, num_cu=256, small_m_mtprs=(), **net)
            assert no_small.small_m_mtprs == () and no_small.large_m
            assert {no_small.route_for(t) for t in probes} == {
                (ROUTE_LARGE_M, no_small.large_m_mtpr)
            }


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
    g2_spec, _ = large_m_kernel_specs(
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
    assert dict(g2_spec)["a_dtype"] == "fp8"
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
                assert not tuned.gemm1_knobs.wave_tasks, (quant, bucket)
    # The GEMM1 tiles copy whole 64-chunk waves of 16-byte A chunks (FP4 K-steps are 128 bytes).
    k1 = config.gemm1_knobs
    sbm = config.gemm1.sort_block_m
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


_EP4_PREFILL_GEMM1 = (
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
_EP4_PREFILL_GEMM2 = ("unit128", "unit128_a_look", "ret_merge")


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("shape", _FUSED_SHAPES)
def test_large_m_bucket_configs_share_the_runtime_knobs(shape, quant):
    """A large-input call launches the config of its EP-wide max_tokens; the runtime's buffers and the routes'
    shared storage follow the capacity's config, so every bucket keeps its runtime knobs. A8W4 runs one config
    per capacity but EP8 V4.1-Flash (below) and the EP4 / EP2 V4.1-Flash
    tunes, whose buckets up to 2048 tokens keep streamed W1 loads and GEMM2 claim groups of 8 (gemm1.b_nt,
    gemm2_knobs.m_group) and which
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
                    k1, k2 = capacity.gemm1_knobs, capacity.gemm2_knobs
                    same = replace(
                        config,
                        gemm1=replace(
                            config.gemm1,
                            b_nt=capacity.gemm1.b_nt,
                            num_dispatch_cu=capacity.gemm1.num_dispatch_cu,
                        ),
                        gemm1_knobs=replace(
                            config.gemm1_knobs,
                            **{name: getattr(k1, name) for name in _EP4_PREFILL_GEMM1},
                        ),
                        gemm2_knobs=replace(
                            config.gemm2_knobs,
                            m_group=k2.m_group,
                            early_p=k2.early_p,
                            **{name: getattr(k2, name) for name in _EP4_PREFILL_GEMM2},
                        ),
                    )
                    assert _no_fresh(same) == _no_fresh(capacity), (mtpr, bucket)
                    rows = 3 if shape == V41_FLASH_EP4_SHAPE else 5
                    assert config.gemm2_knobs.ret_merge == (
                        rows if bucket >= 4096 else 0
                    )
                    if shape == V41_FLASH_EP2_SHAPE:
                        assert config.gemm2_knobs.early_p == (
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
                    assert config.gemm1_knobs.shared_fused[:4] == (
                        128,
                        128,
                        256,
                        111 if free else 159,
                    )
                    assert config.gemm1_knobs.shared_fused_skew == (
                        (0, 0) if free else ()
                    )
                    assert config.gemm2_knobs.unit128_gate
                elif shape == V41_FLASH_EP8_SHAPE:
                    # shared_in: the kernel computes the shared expert at 2048 / 4096 / 8192 tokens (wide units).
                    prefill = True
                    plan = config.gemm1_knobs.shared_fused
                    assert bool(plan) == (bucket in (2048, 4096, 8192)), bucket
                    assert not plan or plan[:4] == (64, 256, 512, 96)
                    # At 8192 the dense launches compute 12/16 of the rows.
                    assert config.gemm1_knobs.shared_kernel_16ths == (
                        4 if bucket == 8192 else 16
                    )
                    reference = select_fused_config(
                        2048 if prefill else 1024, 16384, quant=quant, **shape
                    )
                    assert _no_fresh(
                        replace(
                            config,
                            gemm1_knobs=replace(
                                config.gemm1_knobs,
                                shared_fused=reference.gemm1_knobs.shared_fused,
                                shared_kernel_16ths=16,
                            ),
                        )
                    ) == _no_fresh(reference), (mtpr, bucket)
                    assert config.gemm1_knobs.plan_spread == prefill
                    assert config.gemm2_knobs.unit128 == (2 if prefill else 0)
                    assert not config.gemm2_knobs.ret_merge
                else:
                    assert config == capacity, (mtpr, bucket)


# The A4W4 fused configs (_tune_a4w4_small / _tune_a4w4_large on each layout's A8W4 tune), and both quants of EP8
# Kimi-K3 / K3.1 (one MoE): every small-input bucket at MTPR 256 and 512, and every large-input capacity pinned with them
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
    "v4_pro_ep8": "2954446fc96c0733332020bca2985bec111f014732c750aaa39fa1407cdb6a5c",
    "v41_flash_ep8": "f64cd56efd5dd097dceccb5a2951f2509786b9241e4f4137742e0648ee4a9597",
    "v41_flash_ep4": "aebc1fe88b47564327ea3e1d2178506121f2c86ede0a336ebf62d1f40df23867",
    "v41_flash_ep2": "5ff6e8072612a3581f794586e5f8b7b5e2c6b22cc4182c6558ee0b4fb7db1042",
    "r1_v3_ep8": "18125f3340b8904159fbc9b50168a3cc92ff1175e1339444e608e710b645f9dc",
    "kimi_k3_ep8": "b7292f9def905c8cbbed6eb8e63534079c0b11d4936683343581c36e7479892f",
}
_A8W4_FUSED_DIGESTS = {
    "kimi_k3_ep8": "1083afbbd77825f59cf027a86027921d6d6276bce46a04a549c8961d922f900d",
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


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_r1_v3_large_m_configs(quant):
    """EP8 R1 / V3 large-input kernels (both quants) send a token row to a destination once and take the 128-row
    GEMM2 units, K-half-major GEMM1 K-steps (khalf_pipe) and the leaner epilogues (epi_lean bit 4, epi_vec) at every
    capacity (32768 included: with unit128 GEMM2 skip_pad fits there).
    """
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant=quant, **R1_V3_SHAPE)
            k1, k2 = config.gemm1_knobs, config.gemm2_knobs
            assert k1.dedup_rows, (mtpr, bucket)
            assert k2.skip_pad and k2.unit128 == 1, (mtpr, bucket)
            assert k2.unit128_a_look == 1, (mtpr, bucket)
            assert k1.khalf_pipe, (mtpr, bucket)
            assert k1.epi_lean & 16 and k2.epi_vec, (mtpr, bucket)


# Muse Spark's large-input A4W4 configs at every capacity and bucket.
_MUSE_SPARK_FUSED_DIGESTS = {
    8: "1836a28b4a69754a9964050fd784ed019dea76b16c254a13035008eaf1cad94f",
    4: "7386a15a85998088c7471ada1e44168c1fb9656da4438e462d615800f0f4bb78",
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
    workgroups leave GEMM1 after 4/16 of it, after 5/16 on the base schedule, where GEMM2 claims walk groups of 2
    m-blocks. A8W4 and the larger capacities keep 5 / 16 and one group size.
    """
    shape = _ROUTED_LAYOUTS[layout]
    for bucket in large_m_buckets(1024):
        config = select_fused_config(bucket, 1024, quant="a4w4", **shape)
        k2 = config.gemm2_knobs
        assert (k2.early_p, k2.early_p_base, k2.m_group_base) == (4, 5, 2), bucket
        for quant, mtpr in (("a8w4", 1024), ("a4w4", 2048), ("a4w4", 16384)):
            k2 = select_fused_config(bucket, mtpr, quant=quant, **shape).gemm2_knobs
            assert (k2.early_p, k2.early_p_base, k2.m_group_base) == (5, 16, 0)


def test_v41ep8_a4w4_large_1024_only_decode_and_hand_over_changed():
    """Undoing the decode schedule and GEMM2 hand-over must reproduce the original A4W4 table."""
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
                assert config.gemm1_knobs.decode
                config = replace(
                    config,
                    gemm1_knobs=replace(config.gemm1_knobs, **_NO_DECODE),
                    gemm2_knobs=replace(
                        config.gemm2_knobs, early_p=3, early_p_base=16, m_group_base=0
                    ),
                )
            table[(mtpr, bucket)] = _knob_table(config)
    digest = hashlib.sha256(repr(sorted(table.items())).encode()).hexdigest()
    assert (
        digest == "6c385e5661d893e71f4a2ce08c78c03d956b6bc3619485729bff537f0bb24912"
    ), table


@pytest.mark.parametrize("mtpr", (1024, 16384))
def test_v41ep8_a4w4_small_buckets_skew_knobs(mtpr):
    """The EP8 V4.1-Flash A4W4 buckets up to 1024 tokens presend a skewed rank's rows and keep a hot expert's W1
    cached, and so do A8W4's at the capacity of 1024; the larger buckets and A8W4's other capacities do not.
    """
    for bucket in large_m_buckets(mtpr):
        a4 = select_fused_config(
            bucket, mtpr, quant="a4w4", **V41_FLASH_EP8_SHAPE
        ).gemm1_knobs
        expected = (1024, True) if bucket <= 1024 else (0, False)
        assert (a4.presend_all_tokens, a4.multi_tile_cached_w) == expected, bucket
        a8 = select_fused_config(
            bucket, mtpr, quant="a8w4", **V41_FLASH_EP8_SHAPE
        ).gemm1_knobs
        assert (a8.presend_all_tokens, a8.multi_tile_cached_w) == expected, bucket


# EP8 Kimi-K3: 896 experts (112 a rank), top-16, 3584x3072, SiTUv2 without a SwiGLU clamp.
KIMI_K3 = dict(
    V4_PRO, model_dim=3584, inter_dim=3072, experts=896, topk=16, swiglu_limit=0.0
)


def test_kimi_k3_fused_layout():
    """EP8 Kimi-K3 takes the fused routes on its tune with A8W4 and A4W4 (SiTUv2 without a clamp): the large-input
    route at every capacity past the small-input ones, one payload row a token and destination (dedup_rows), and
    GEMM2 with skip_pad.
    """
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
                config = select_fused_config(
                    bucket, mtpr, **shape, topk=16, quant=quant
                )
                assert config.gemm1_knobs.dedup_rows
                assert config.gemm2_knobs.skip_pad


# Layouts without a tune (world_size, experts, topk, model_dim, inter_dim): one a world size, top-1 .. top-16, model
# dims that end on a half 1024-column chunk (3584, 2560, 6656), and the refusal edges: 8 x 32768 FP8 token rows of
# 8192 bytes and the 512-token small-input payload pass 2^31 (8, 768, ...), and the large-input combine rows do at
# 32768 (8, 512, ...).
_UNTUNED_LAYOUTS = (
    (1, 64, 1, 4096, 1536),
    (2, 512, 16, 3584, 2560),
    (4, 256, 4, 2560, 768),
    (8, 512, 12, 6656, 3328),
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


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", _UNTUNED_LAYOUTS, ids=str)
def test_untuned_layouts_take_the_fused_routes(layout, quant):
    """A layout without a tune takes the fused routes at every power-of-two capacity on the default configs (its calls:
    test_every_call_takes_a_built_route); the small-input configs keep one launch protocol and tok_done up to top-8, the
    large-input ones send a token row to a destination once (dedup_rows: npes x mtpr payload rows at every capacity),
    without skip_pad or the top-k / expert-bound knobs, with token rows within the 32-bit buffer offsets; a capacity past
    them is refused naming the dispatched token rows. A capacity below LARGE_M_MTPRS past the small-input capacities
    whose payload fits builds the large-input kernel at its first capacity.
    """
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import LargeMRuntime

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
    fits = _small_fits(*layout, quant)
    for mtpr in _ALL_MTPRS:
        small = small_m_mtprs_for(mtpr, fits) if fits else ()
        if _token_rows_refused(world, model_dim, quant, mtpr):
            with pytest.raises(
                ValueError, match=f"max_tok_per_rank={mtpr}: the dispatched token rows"
            ):
                instance_bundle_plan(mtpr, num_cu=256, **net)
            continue
        plan = instance_bundle_plan(mtpr, num_cu=256, **net)
        large = mtpr
        if mtpr not in LARGE_M_MTPRS:
            large = 0 if max(small, default=0) >= mtpr else LARGE_M_MTPRS[0]
        assert plan.large_m_mtpr == large, mtpr
        assert plan.small_m_mtprs == small, mtpr
        for capacity in plan.small_m_mtprs:
            configs = [
                cfg.select_fused_config(b, capacity, **shape)
                for b in FUSED_TOKEN_BUCKETS
                if b <= capacity
            ]
            protocols = {
                (k.direct_done, k.tok_counters, k.bf16_head_tokens, k.local_counts)
                for k in (c.gemm1_knobs for c in configs)
            }
            assert len(protocols) == 1, (mtpr, capacity)
            for config in configs:
                gemm1 = config.gemm1
                assert topk <= 8 or not config.gemm1_knobs.tok_done
                assert gemm1.num_dispatch_cu % world == 0
                assert 0 < gemm1.num_dispatch_cu < 256 * gemm1.grid_mult - 1
        if not large:
            continue
        configs = [
            cfg.select_fused_config(b, large, **shape) for b in large_m_buckets(large)
        ]
        knobs = {cfg.large_m_runtime_knobs(c) for c in configs}
        assert len(knobs) == 1, mtpr
        _, payload_rows, row_bytes, _ = LargeMRuntime.payload_capacity(
            world_size=world,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            max_tok_per_rank=large,
            a_dtype="fp4" if quant == "a4w4" else "fp8",
        )
        assert payload_rows == world * large + 1, mtpr
        assert world * large * row_bytes < 1 << 31, mtpr
        for config in configs:
            k1, k2 = config.gemm1_knobs, config.gemm2_knobs
            assert k1.dedup_rows and k1.batch_rows, mtpr
            assert not (k2.skip_pad or k2.ret_merge or k1.early_counts), mtpr
            assert config.gemm1.num_dispatch_cu % world == 0, mtpr


@pytest.mark.parametrize("mtpr, refused", ((1024, False), (32768, True)))
def test_untuned_routed_instance(mtpr, refused):
    """An instance of an untuned layout, built offline as the AOT replay does, takes both fused routes (its calls:
    test_every_call_takes_a_built_route), or, where the default config's large-input combine rows pass the 32-bit
    buffer offsets, the capacity is refused at construction."""
    kw = {"topk": 12, "quant": "a8w4", "max_tok_per_rank": mtpr}
    if refused:
        with pytest.raises(ValueError, match="32-bit buffer-resource ABI"):
            _offline_moe(8, 64, 6656, 3328, **kw)
        return
    moe = _offline_moe(8, 64, 6656, 3328, **kw)
    assert moe._large_m is not None
    assert (
        moe._route(1, 1)[0] == ROUTE_SMALL_M and moe._route(1, 513)[0] == ROUTE_LARGE_M
    )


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
    """A norm instance builds the large-input route alone, with the norm and W1 order."""
    moe = _build_muse(dry)
    assert moe._bundle_plan.small_m_mtprs == ()
    assert moe._small_m_runtimes == []
    assert moe._bundle_plan.large_m and moe._large_m is not None
    assert moe._large_m.post_gemm2_rmsnorm and moe._large_m.w1_gate_up_separated


def test_norm_instance_takes_bf16_combine_rows(dry):
    """The norm takes each route's RMS over its BF16 row as over its FP8 one: combine_wire="bf16" builds."""
    moe = _build_muse(dry, combine_wire="bf16")
    assert moe._large_m.post_gemm2_rmsnorm
    assert {c.p2p_quant for c in moe._large_m._bucket_configs} == {"none"}


@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
@pytest.mark.parametrize("layout", sorted(_ROUTED_LAYOUTS))
def test_post_norm_configs_drop_ret_merge(layout, quant):
    """Under the norm a large-input config returns each route on its own row: the return merge of the V4.1-Flash EP4 /
    EP2 tunes goes, every other knob (a split Combine too) stays."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import large_m_post_norm

    shape = _ROUTED_LAYOUTS[layout]
    merged = False
    for mtpr in LARGE_M_MTPRS:
        for bucket in large_m_buckets(mtpr):
            config = select_fused_config(bucket, mtpr, quant=quant, **shape)
            k2 = config.gemm2_knobs
            merged |= bool(k2.ret_merge)
            normed = replace(config, gemm2_knobs=replace(k2, ret_merge=0))
            assert large_m_post_norm(config) == normed, (mtpr, bucket)
    assert merged == (shape["world_size"] < 8), layout


@pytest.mark.parametrize(
    "shape, mtpr",
    [
        (V41_FLASH_EP8_SHAPE, 8192),
        (V41_FLASH_EP4_SHAPE, 8192),
        (V41_FLASH_EP2_SHAPE, 8192),
    ],
    ids=["ep8", "ep4", "ep2"],
)
def test_norm_instance_builds_a_v41_flash_layout(dry, shape, mtpr):
    """A norm instance of a V4.1-Flash layout builds its tune's large-input configs without the return merge."""
    from aiter.aot.flydsl import mega_moe as aot
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import large_m_post_norm
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = next(
        job
        for job in aot.production_jobs(quants=("a4w4",))
        if job["mtpr"] == mtpr
        and not job["post_gemm2_rmsnorm"]
        and all(job[key] == value for key, value in shape.items())
    )
    kwargs = aot._moe_kwargs(job)
    norm = MegaMoEV2(**dict(kwargs, post_gemm2_rmsnorm=True), **aot._weights(job, dry))
    plain = MegaMoEV2(**kwargs, **aot._weights(job, dry))
    configs = plain._large_m._bucket_configs
    assert norm._large_m._bucket_configs == tuple(
        dict.fromkeys(large_m_post_norm(c) for c in configs)
    )


def _large_m_kernels(moe):
    """What the large-input kernels of an instance are compiled for: the runtime's capacity and payload, each bucket's
    config and its GEMM2 / Combine specs."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_large_m import large_m_kernel_specs

    rt = moe._large_m
    specs = [
        large_m_kernel_specs(
            config,
            model_dim=rt.model_dim,
            inter_dim=rt.inter_dim,
            topk=rt.topk,
            npes=rt.world_size,
            mtpr=rt.mtpr,
            experts_per_rank=rt.epr,
            num_valid_max=int(rt._g1_nvm),
            post_norm=rt.post_gemm2_rmsnorm,
            post_norm_zero_centered=rt.post_gemm2_rms_zero_centered,
        )
        for config in rt._bucket_configs
    ]
    return rt.mtpr, rt._g1_cap, rt._bucket_configs, specs


def test_v41_ep8_a4w4_short_decode():
    """R=8 adds one AOT variant, selected by the padded EP maximum, not this rank's rows."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import large_m_runtime_knobs

    moe = _offline_moe(8, 49, 5120, 2304, quant="a4w4", topk=6, max_tok_per_rank=1024)
    rt = moe._large_m
    normal = select_fused_config(
        LARGE_M_MIN_TOKENS, 1024, quant="a4w4", **_v41_flash_shape(8, 8)
    )
    short = rt.launch_config(408)
    assert short.gemm1_knobs.decode and short.gemm1_knobs.decode_short
    assert large_m_runtime_knobs(short) == large_m_runtime_knobs(normal)
    assert short.gemm1.num_dispatch_cu == 64
    assert short.gemm1_knobs.skew_min_tiles == 3
    assert (short.gemm2_knobs.m_group, short.gemm2_knobs.xcd_chunk) == (8, 16)
    assert short.gemm1_knobs.decode_shared[10] == 2
    _, _, configs, specs = _large_m_kernels(moe)
    assert configs == (normal, short)
    assert "decode_short" not in dict(specs[0][0])
    assert dict(specs[1][0])["decode_short"] == 1
    for maximum in (*range(256, 410), 512, 630, 648, 720, 1024):
        expected = (
            (ROUTE_SMALL_M, 512) if 256 < maximum <= 384 else (ROUTE_LARGE_M, 1024)
        )
        for local in (0, 256, maximum):
            assert moe._route(local, maximum) == expected
        # A large-only instance still needs the short kernel for the whole original window.
        assert rt.launch_config(maximum) == (short if 256 < maximum <= 408 else normal)


@pytest.mark.parametrize(
    "epr,quant,topk,mtpr,cus",
    [
        (48, "a4w4", 6, 1024, 256),
        (50, "a4w4", 6, 1024, 256),
        (49, "a8w4", 6, 1024, 256),
        (49, "a4w4", 8, 1024, 256),
        (49, "a4w4", 6, 2048, 256),
        (49, "a4w4", 6, 1024, 192),
    ],
)
def test_v41_ep8_short_decode_exclusions(epr, quant, topk, mtpr, cus):
    rt = _offline_moe(
        8, epr, 5120, 2304, quant=quant, topk=topk, max_tok_per_rank=mtpr, num_cu=cus
    )._large_m
    assert not any(c.gemm1_knobs.decode_short for c in rt._bucket_configs)
    assert rt.launch_config(320) == rt.launch_config(LARGE_M_MIN_TOKENS)


@pytest.mark.parametrize("epr", (48, 49, 50, 52, 56))
@pytest.mark.parametrize("wire", ("auto", "fp8", "bf16"))
@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_v41_ep8_decode_combine_wire(epr, wire, quant):
    """Both wires keep the decode schedule. Only blockwise returns need row scales."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import large_m_post_norm

    moe = _offline_moe(
        8,
        epr,
        5120,
        2304,
        topk=6,
        quant=quant,
        max_tok_per_rank=1024,
        swiglu_limit=10.0,
        combine_wire=wire,
    )
    _, _, configs, specs = _large_m_kernels(moe)
    blockwise = wire != "bf16"
    assert configs and all(c.gemm1_knobs.decode_shared for c in configs)
    for g2, combine in specs:
        spec = dict(g2)
        assert "decode" in spec and spec["g2_fold"] == 16
        assert spec["g2_u128"][0] == 2 and spec["g2_u128"][3]
        assert ("g2_scale_stage" in spec) == blockwise
        assert dict(combine)["blockwise"] == blockwise
        if not blockwise:
            assert spec["p2p_quant_type"] == "none"
            chunk = 8 if epr == 48 else 6
            assert (spec["g2_xcd_chunk"], spec["g2_m_group"]) == (chunk, 4 * chunk)
            assert spec["g2_early"] == (2, 2) and spec["sched_gate"][2] == 16
            assert configs[0].gemm1.num_dispatch_cu == 8 * ((epr + 7) // 8)
            front = 143 if epr == 48 else 127
            assert configs[0].gemm1_knobs.decode_shared[3:5] == (front, 1)
            assert configs[0].gemm1.num_dispatch_cu + front + 64 < 256
            for n in (0, 384, 512, 720, 768, 1024):
                assert moe._large_m.launch_config(n) is configs[0]
            with pytest.raises(ValueError, match="tokens"):
                moe._large_m.launch_config(1025)
            assert spec["comb_inp_nbytes"] == 1024 * 6 * 5120 * 2
            assert "route_i8" not in spec and "p2p_row_nbytes" not in spec
            # Three rows of a token merge, in an arena without scales ahead of it. The norm needs every route's row.
            assert spec["ret_merge"] == (0, 3)
            assert not large_m_post_norm(configs[0]).gemm2_knobs.ret_merge
        else:
            assert "ret_merge" not in spec


@pytest.mark.parametrize("num_cu", (64, 128))
@pytest.mark.parametrize("quant", ("a8w4", "a4w4"))
def test_v41_ep8_bf16_wire_on_partition(num_cu, quant):
    """A smaller grid cannot run the whole-GPU decode schedule or its folded BF16 units."""
    moe = _offline_moe(
        8,
        48,
        5120,
        2304,
        num_cu=num_cu,
        topk=6,
        quant=quant,
        max_tok_per_rank=1024,
        swiglu_limit=10.0,
        combine_wire="bf16",
    )
    for g2, combine in _large_m_kernels(moe)[-1]:
        assert not {"decode", "g2_fold", "g2_u128", "g2_scale_stage"}.intersection(
            dict(g2)
        )
        assert not dict(combine)["blockwise"]


@pytest.mark.parametrize("epr", (48, 49, 56))
def test_v41_ep8_a4w4_bf16_wire_cutoff(epr):
    """combine_wire="bf16" keeps the A4W4 calls of up to 384 rows on the small-input kernel. The A8W4 cutoff stays."""

    def plan(quant, wire, mtpr=1024):
        moe = _offline_moe(
            8,
            epr,
            5120,
            2304,
            topk=6,
            quant=quant,
            max_tok_per_rank=mtpr,
            combine_wire=wire,
        )
        return moe._bundle_plan

    bf16 = plan("a4w4", "bf16")
    for rows in range(1, 1025):
        capacity = 256 if rows <= 256 else 512
        expected = (ROUTE_SMALL_M, capacity) if rows <= 384 else (ROUTE_LARGE_M, 1024)
        assert bf16.route_for(rows) == expected
    assert plan("a4w4", "auto").route_for(256) == (ROUTE_LARGE_M, 1024)
    assert plan("a4w4", "fp8") == plan("a4w4", "auto")
    assert plan("a8w4", "bf16") == plan("a8w4", "auto")
    assert plan("a4w4", "bf16", 2048) == plan("a4w4", "auto", 2048)


def test_capacities_below_the_large_kernel_take_its_first_capacity(dry):
    """An instance whose small-input capacities (none with the norm or separated W1) end below its capacity builds the
    large-input kernel at the layout's first capacity: the kernels an instance of that capacity
    compiles."""
    from aiter.aot.flydsl import mega_moe as aot
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    muse = _build_muse(dry, max_tok_per_rank=256)
    assert muse._bundle_plan.large_m_mtpr == 1024 and muse._small_m_runtimes == []
    assert _large_m_kernels(muse) == _large_m_kernels(
        _build_muse(dry, max_tok_per_rank=1024)
    )
    job = next(
        job
        for job in aot.production_jobs(quants=("a8w4",))
        if (job["world_size"], job["experts_per_rank"], job["topk"]) == (8, 16, 3)
    )
    kwargs = dict(aot._moe_kwargs(job), post_gemm2_rmsnorm=True)
    drafts = [
        MegaMoEV2(**dict(kwargs, max_tok_per_rank=m), **aot._weights(job, dry))
        for m in (1024, 2048)
    ]
    assert _large_m_kernels(drafts[0]) == _large_m_kernels(drafts[1])


def _cu_fit_violations(config, num_cu, mtpr, shape):
    """What large_m_cu_fit breaks of the large-input ``config`` on a part of ``num_cu`` CUs: a knob that is not a
    count of workgroups, a runtime knob, or an assert on counts of workgroups of
    compile_mega_moe_large_m."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        large_m_cu_fit,
        large_m_runtime_knobs,
    )

    world_size, inter_dim = shape["world_size"], shape["inter_dim"]
    fit = large_m_cu_fit(
        config, num_cu=num_cu, world_size=world_size, inter_dim=inter_dim, mtpr=mtpr
    )
    g1, k1, k2 = fit.gemm1, fit.gemm1_knobs, fit.gemm2_knobs
    counts = ("ordered_senders", "presend_order", "shared_fused", "shared_fused_skew")
    # The decode schedule is laid out for a whole GPU: off on a part.
    counts += ("decode",)
    restored = replace(
        fit,
        gemm1=replace(g1, num_dispatch_cu=config.gemm1.num_dispatch_cu),
        gemm1_knobs=replace(k1, **{f: getattr(config.gemm1_knobs, f) for f in counts}),
    )
    grid, producers = num_cu * g1.grid_mult, g1.num_dispatch_cu
    consumers = grid - 1 - producers
    sh, skew = k1.shared_fused, k1.shared_fused_skew
    checks = {
        "counts only": restored == config,
        "decode": not k1.decode,
        "runtime knobs": large_m_runtime_knobs(fit) == large_m_runtime_knobs(config),
        "producers": 0 < producers < num_cu and not producers % world_size,
        "consumers": consumers > 0,
        "early_counts": not (k1.early_counts or k1.exact_chunks) or producers > 32,
        "early_xcd": not k2.early_xcd or not grid % (8 * k2.early_k * g1.work_shards),
        "team": not k1.team or grid == 256,
        "fast_gate": not k1.fast_gate
        or mtpr * shape["topk"] <= (producers - 1) * g1.num_waves * 64,
        "presend_order": not k1.presend_order
        or mtpr * world_size <= k1.presend_order[0] * g1.num_waves * 64
        and k1.presend_order[0] <= consumers,
        "ordered": not k1.ordered_rows or 0 < k1.ordered_senders < grid,
    }
    if sh:
        units = -(-k1.order_tokens_max // sh[0]) * (inter_dim // sh[1])
        checks["shared"] = (
            (not k1.fast_gate or sh[6] <= producers - 1)
            and (not skew or (skew[0] <= sh[6] and skew[1] <= sh[8]))
            and (sh[10] != 4 or units <= sh[3] * sh[4])
            and max(sh[3], sh[8]) <= consumers
        )
    return [name for name, ok in checks.items() if not ok]


def test_large_m_cu_fit():
    """On a gfx950 partition (128 or 64 CUs) an instance builds no small-input route, and the large-input configs of
    every layout, capacity and bucket keep every knob but their counts of workgroups (and an ordered presend the
    partition cannot hold), which fit the kernel's asserts. 32 CUs are too few."""
    from aiter.aot.flydsl import mega_moe as aot
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        large_m_bf16_wire,
        large_m_cu_fit,
    )

    for num_cu in (128, 64):
        for mtpr in (512, 4096):
            moe = _offline_moe(
                8, 48, 7168, 3072, num_cu=num_cu, topk=6, quant="a8w4",
                max_tok_per_rank=mtpr, swiglu_limit=10.0,
            )  # fmt: skip
            assert moe._small_m_runtimes == [] and moe._large_m._g1_num_cu == num_cu
        muse = _offline_moe(
            8, 32, 4096, 4096, num_cu=num_cu, topk=8, quant="a4w4", max_tok_per_rank=512,
            post_gemm2_rmsnorm=True, post_gemm2_rms_zero_centered=True, w1_gate_up="separated",
        )  # fmt: skip
        assert muse._bundle_plan.small_m_mtprs == () and muse._large_m.mtpr == 1024
    keys = ("world_size", "experts_per_rank", "model_dim", "inter_dim", "topk", "quant")
    layouts = {tuple(job[k] for k in keys) for job in aot.production_jobs()}
    layouts |= {
        (
            s["world_size"],
            s["experts_per_rank"],
            s["model_dim"],
            s["inter_dim"],
            _routed_instance_kw(name)["topk"],
            q,
        )
        for name, s in _ROUTED_LAYOUTS.items()
        for q in FUSED_QUANTS
    }
    for layout in sorted(layouts):
        shape = dict(zip(keys, layout))
        for mtpr in LARGE_M_MTPRS:
            if not large_m_layout_mtpr(mtpr, **{k: shape[k] for k in keys[:4]}):
                continue
            for bucket in large_m_buckets(mtpr):
                plain = select_fused_config(bucket, mtpr, **shape)
                bf16 = large_m_bf16_wire(plain, shape["experts_per_rank"])
                for config in (plain, bf16):
                    for num_cu in (128, 64):
                        violations = _cu_fit_violations(config, num_cu, mtpr, shape)
                        assert not violations, (layout, mtpr, bucket, num_cu)
                    with pytest.raises(ValueError, match="32 CUs"):
                        large_m_cu_fit(
                            config,
                            num_cu=32,
                            world_size=shape["world_size"],
                            inter_dim=shape["inter_dim"],
                            mtpr=mtpr,
                        )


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
    moe._bundle_plan = _plan(mtpr, small=())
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


class _Recorder:
    """Records the calls of the method it replaces."""

    def __init__(self, result="out"):
        self.calls, self.result = [], result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def test_norm_reaches_the_large_input_route(monkeypatch):
    """forward() hands (weight, eps) to the large-input route, with shared_in too; without a weight it refuses
    before any launch."""
    import contextlib

    import torch

    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2

    monkeypatch.setattr(mega_moe_v2, "torch_stream", lambda stream: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    moe = _norm_stub()
    weight = torch.ones(moe.model_dim, dtype=torch.bfloat16)
    rows = 5
    x = torch.zeros(rows, moe.model_dim, dtype=torch.bfloat16)
    wts = torch.rand(rows, moe.topk)
    ids = torch.zeros(rows, moe.topk, dtype=torch.int32)
    norm = {"post_gemm2_rms_weight": weight, "post_gemm2_rms_eps": 1e-5}

    # forward(): the route max_tokens picks, with _post_norm()'s tuple (and shared_in, whose rows the kernel's
    # combine adds to the normalized sum).
    moe._forward_route = forward_route = _Recorder()
    moe._large_m = types.SimpleNamespace(
        prepare_shared_in=lambda: None, shared_in_violation=lambda: None
    )
    shared = object()
    for shared_in in (None, shared):
        forward_route.calls.clear()
        out = moe.forward(x, wts, ids, max_tokens=2048, shared_in=shared_in, **norm)
        assert out == "out"
        ((args, kwargs),) = forward_route.calls
        assert args[0] == (ROUTE_LARGE_M, 2048)
        assert kwargs["post_norm"] == (weight, 1e-5)
        assert kwargs["shared_in"] is shared_in
    # A norm instance's calls need a weight; nothing launches without one.
    forward_route.calls.clear()
    with pytest.raises(ValueError, match="post_gemm2_rms_weight is required"):
        moe.forward(x, wts, ids, max_tokens=2048)
    assert not forward_route.calls
    del moe._forward_route

    # _forward_route(): the large-input route's keyword is there with the norm and absent without it.
    moe._large_m = large = types.SimpleNamespace(forward=_Recorder())
    route = (ROUTE_LARGE_M, 2048)
    moe._forward_route(route, x, wts, ids, max_tokens=2048, post_norm=(weight, 1e-5))
    moe._forward_route(route, x, wts, ids, max_tokens=2048)
    assert large.forward.calls[0][1]["post_norm"] == (weight, 1e-5)
    assert "post_norm" not in large.forward.calls[1][1]


def test_v4_pro_a4w4_takes_the_a8w4_tune():
    """EP8 V4-Pro A4W4 runs its A8W4 configs, the large-input ones with _with_v4_pro_a4w4_large on top."""
    import aiter.ops.flydsl.kernels.mega_moe.mega_moe_config as cfg

    shape = _ROUTED_LAYOUTS["v4_pro_ep8"]
    for mtpr in (256, 512, *LARGE_M_MTPRS):
        large = mtpr in LARGE_M_MTPRS
        assert large_m_layout_mtpr(mtpr, **shape) == large
        for bucket in (
            large_m_buckets(mtpr)
            if large
            else [b for b in FUSED_TOKEN_BUCKETS if b <= mtpr]
        ):
            expected = select_fused_config(bucket, mtpr, quant="a8w4", **shape)
            if large:
                expected = cfg._with_v4_pro_a4w4_large(expected, bucket)
            assert (
                select_fused_config(bucket, mtpr, quant="a4w4", **shape) == expected
            ), (mtpr, bucket)


class _Traced(Exception):
    """Raised where a kernel's traced and lowered IR would be compiled."""


@pytest.fixture
def trace_only(monkeypatch):
    """Tracing a kernel ends in _Traced instead of its compilation, so nothing enters the kernel caches."""
    import flydsl.compiler.jit_function as jit

    def compile_kernel(cls, asm, **kwargs):
        raise _Traced(jit._infer_kernel_names_from_asm(asm))

    # A kernel that an earlier process compiled would be loaded instead of traced.
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setattr(jit.MlirCompiler, "compile", classmethod(compile_kernel))


@pytest.mark.parametrize("quant", FUSED_QUANTS)
def test_v41_decode_kernel_builds_with_the_norm(dry, trace_only, quant):
    """The EP8 V4.1-Flash decode kernel reduces its FP8 combine rows under the post-GEMM2 RMSNorm too."""
    import flydsl.expr as fx
    import torch

    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = aot.default_jobs(
        (1024,),
        (48,),
        quants=(quant,),
        model_dim=5120,
        inter_dim=2304,
        swiglu_limit=10.0,
        post_gemm2_rmsnorm=True,
    )[0]
    moe = MegaMoEV2(**aot._moe_kwargs(job), **aot._weights(job, dry))
    config = moe._large_m._bucket_configs[0]
    assert config.gemm1_knobs.decode and config.p2p_quant != "none"
    x = torch.empty((2, 5120), dtype=torch.bfloat16, device=dry)
    scales = torch.empty((2, 160), dtype=torch.uint8, device=dry)
    wts = torch.empty((2, 6), dtype=torch.float32, device=dry)
    ids = torch.empty((2, 6), dtype=torch.int32, device=dry)
    stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
    with pytest.raises(_Traced, match="megamoe_large"):
        moe._large_m._run_fused(x, wts, scales, ids, stream, config, preload=True)


def test_ring_depth_follows_short_k_loops():
    """A K loop of fewer steps than the ring's stages runs a shallower ring whose waits still count its stages."""
    from aiter.ops.flydsl.kernels.mega_moe.gemm_ring import _Ring, ring_depth

    for asked in ((2, 6), (1, 6), (2, 4), (1, 4), (1, 3)):
        for kt in range(2, 40):
            pf, nbuf = ring_depth(kt, *asked)
            _Ring(kt=kt, mr=4, a_bytes=128, n_mma=4, nw=4, pf=pf, nbuf=nbuf)
            if kt >= asked[1]:
                assert (pf, nbuf) == asked
    assert ring_depth(2, 2, 6) == (1, 3)
    assert ring_depth(4, 2, 6) == (2, 4)


def test_small_m_gemm2_stages_fit_the_lds():
    """small_m_gemm2_stages: the most stages (up to six) whose kernel LDS fits the CTA's half of the CU."""
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_small_m as small
    from aiter.ops.flydsl.kernels.mega_moe.gemm_ring import gemm2_ring_lds_bytes
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
        SMALL_M_CTA_LDS_BYTES,
        SMALL_M_GEMM2_MIN_STAGES,
        SMALL_M_GEMM2_STAGES,
        small_m_gemm2_stages,
        small_m_plan_lds_bytes,
    )

    def kernel_bytes(stages, world, epr, inter_dim, rows, local):
        ring = gemm2_ring_lds_bytes(inter_dim=inter_dim, bm=rows, nw=4, nbuf=stages)
        end = small.g2_lds_layout(BM=rows, npes=world, compute_bytes=ring)["bytes"]
        # The scratch words (g2_steal's too), as compile_mega_moe_small_m sizes the pool.
        return (end + 20 + 15) // 16 * 16 + small_m_plan_lds_bytes(epr, world, local)

    for world, epr in ((8, 16), (8, 48), (8, 256), (4, 96), (2, 192), (1, 128)):
        for inter_dim in range(256, 33024, 256):
            for rows in (32, 64):
                for local in (False, True):
                    args = (world, epr, inter_dim, rows, local)
                    got = small_m_gemm2_stages(
                        world_size=world,
                        experts_per_rank=epr,
                        inter_dim=inter_dim,
                        rows=rows,
                        local_counts=local,
                    )
                    if got:
                        assert kernel_bytes(got, *args) <= SMALL_M_CTA_LDS_BYTES, args
                    if got < SMALL_M_GEMM2_STAGES:
                        more = got + 1 if got else SMALL_M_GEMM2_MIN_STAGES
                        assert kernel_bytes(more, *args) > SMALL_M_CTA_LDS_BYTES, args


def test_wide_inter_dim_leaves_the_small_input_route():
    """An intermediate dim whose scales do not fit the small-input kernel's LDS takes the large-input route for every
    call; pinned small-input capacities are refused when the instance is planned, not when its kernel compiles.
    """
    layout = dict(V4_PRO, model_dim=4096, experts=256, topk=8)
    for inter_dim in (256, 512, 3072, 16384):
        plan = _plan(1024, dict(layout, inter_dim=inter_dim))
        assert plan.small_m_mtprs == (256, 512), inter_dim
    wide = dict(layout, inter_dim=32768)
    plan = _plan(1024, wide)
    assert plan.small_m_mtprs == () and plan.route_for(1) == (ROUTE_LARGE_M, 1024)
    assert _plan(1024, wide, small=()) == plan
    with pytest.raises(ValueError, match="past the small-input kernel's LDS"):
        _plan(1024, wide, small=(256,))


@pytest.mark.parametrize("inter_dim", (256, 512, 16384))
def test_small_input_kernel_builds_at_the_ends_of_inter_dim(dry, trace_only, inter_dim):
    """The shortest GEMM2 K loops (2 and 4 steps) and a scale tile that leaves room for five stages."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = aot.default_jobs(
        (256,),
        (32,),
        quants=("a8w4",),
        topk=8,
        model_dim=4096,
        inter_dim=inter_dim,
        swiglu_limit=10.0,
    )[0]
    moe = MegaMoEV2(**aot._moe_kwargs(job), **aot._weights(job, dry))
    (runtime,) = moe._small_m_runtimes
    with pytest.raises(_Traced, match="megamoe_small"):
        runtime.preload_aot_bundle()


@pytest.mark.parametrize(
    "act, limit", (("silu", 7.0), ("silu", 0.0), ("swigluoai", 10.0))
)
def test_m31_full_a4w4_refuses_another_activation(dry, act, limit):
    """Its kernels run SwiGLU-OAI clamped at 7 only: another activation is refused by both constructors."""
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_small_m import SmallMRuntime
    from aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2 import MegaMoEV2

    job = aot.default_jobs(
        (256,),
        (16,),
        quants=("a4w4",),
        topk=4,
        model_dim=6144,
        inter_dim=3072,
        swiglu_limit=limit,
        act=act,
    )[0]
    kwargs = {**aot._moe_kwargs(job), **aot._weights(job, dry)}
    with pytest.raises(ValueError, match="m31_full_a4w4 requires act='swigluoai'"):
        MegaMoEV2(**kwargs, m31_full_a4w4=True)
    runtime_kw = {
        name: kwargs[name]
        for name in [
            "rank",
            "world_size",
            "model_dim",
            "inter_dim",
            "experts",
            "topk",
            "quant",
            "w1",
            "w1_scale",
            "w2",
            "w2_scale",
            "max_tok_per_rank",
            "swiglu_limit",
            "act",
        ]
    }
    with pytest.raises(ValueError, match="m31_full_a4w4 requires act='swigluoai'"):
        SmallMRuntime(**runtime_kw, m31_full_a4w4=True)
